"""The relay's rehearsal resolution (fugal_subnet/inference/relay/rehearsal.py).

A rehearsal points a mock-attestation relay at a stand-in upstream on this
machine by changing where a LISTED host resolves and which authority is
trusted, never which hosts the relay dials. These tests hold that: refused
for a real relay before anything is read or bound; a host the shipped list
does not name is refused; an unmapped listed host does not resolve at all; the
system's roots are not trusted; and a mapped host is reached with the same URL,
SNI, Host header and certificate check as in production.

No torch, no chain, no network: everything binds 127.0.0.1.
"""
from __future__ import annotations

import json
import ssl

import pytest
from cryptography.hazmat.primitives import serialization

from fugal_subnet.inference.relay import rehearsal, server
from tests import test_inference_relay_support as support
from tests.inference_upstreams_reference import load_reference, reference_upstreams

# Relay 2.0 ships three providers; these tests exercise the code with the
# reference list's providers (tests/inference_upstreams_reference.py).
pytestmark = pytest.mark.usefixtures(reference_upstreams.__name__)

LISTED = sorted(u.host for u in load_reference().values() if u.host)


def _ca_pem(authority: support.Authority) -> str:
    return authority._cert.public_bytes(serialization.Encoding.PEM).decode()


def _doc(ca_pem: str, ports: dict) -> dict:
    return {"schema": rehearsal.SCHEMA, "ca_pem": ca_pem, "ports": ports}


def _write(tmp_path, doc) -> str:
    path = tmp_path / "rehearsal-resolve.json"
    path.write_text(json.dumps(doc) if isinstance(doc, dict) else doc)
    return str(path)


@pytest.fixture
def authority():
    return support.Authority()


# --- refused before anything is read or bound ---------------------------------


def test_refused_without_mock_attestation_and_the_file_is_not_read(tmp_path, monkeypatch):
    read = []
    monkeypatch.setattr(rehearsal.Path, "read_bytes", lambda self: read.append(self) or b"")
    with pytest.raises(rehearsal.RehearsalError, match="mock-attestation"):
        rehearsal.load(str(tmp_path / "anything.json"), mock=False, listed_hosts=LISTED)
    assert read == []


def test_the_command_line_refuses_it_for_a_real_relay_before_binding(tmp_path, authority,
                                                                    monkeypatch):
    path = _write(tmp_path, _doc(_ca_pem(authority), {"api.openai.com": 18443}))
    started = []
    monkeypatch.setattr(server, "_serve", lambda *a: started.append(a))
    monkeypatch.setattr(server.asyncio, "run", lambda coro: started.append(coro))
    assert server.main(["--rehearsal-resolve", path, "--port", "0", "--provision-port", "0"]) == 2
    assert started == []


def test_without_the_flag_nothing_changes(monkeypatch):
    args = server.build_parser().parse_args(["--mock-attestation"])
    assert args.rehearsal_resolve == ""
    relay = server._relay_from_args(args)
    assert relay._resolver is None and relay._upstream_ssl is None


# --- what a file may say ------------------------------------------------------


def test_a_host_the_shipped_list_does_not_name_is_refused(authority):
    for host in ("evil.example", "127.0.0.1", "localhost", "api.openai.com.evil.example"):
        with pytest.raises(rehearsal.RehearsalError, match="cannot add one"):
            rehearsal.parse(json.dumps(_doc(_ca_pem(authority), {host: 18443})), LISTED)


@pytest.mark.parametrize("change", [
    {"schema": "fugal.inference.relay-rehearsal/2"},
    {"ports": {}},
    {"ports": {"api.openai.com": 0}},
    {"ports": {"api.openai.com": 65536}},
    {"ports": {"api.openai.com": "18443"}},
    {"ports": {"api.openai.com": True}},
    {"ca_pem": "not a certificate"},
    {"ca_pem": "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n"},
    {"address": "10.0.0.5"},
])
def test_a_malformed_file_is_refused(authority, change):
    doc = {**_doc(_ca_pem(authority), {"api.openai.com": 18443}), **change}
    with pytest.raises(rehearsal.RehearsalError):
        rehearsal.parse(json.dumps(doc), LISTED)


def test_the_context_trusts_only_the_files_authority(authority):
    plan = rehearsal.parse(json.dumps(_doc(_ca_pem(authority), {"api.openai.com": 1})), LISTED)
    context = plan.ssl_context()
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    assert len(context.get_ca_certs()) == 1, "the system's roots are not trusted"


def test_the_resolver_answers_only_mapped_hosts_and_only_with_loopback():
    resolver = rehearsal.RehearsalResolver({"api.openai.com": 18443})
    loop = support.Loop()
    try:
        (answer,) = loop.run(resolver.resolve("api.openai.com", 443))
        assert (answer["host"], answer["port"], answer["hostname"]) == \
            ("127.0.0.1", 18443, "api.openai.com")
        for other in ("api.anthropic.com", "evil.example"):
            with pytest.raises(OSError):
                loop.run(resolver.resolve(other, 443))
    finally:
        loop.close()


# --- end to end: the production path, pointed at a stand-in --------------------


def test_a_mock_relay_reaches_the_stand_in_through_the_listed_name(tmp_path, authority):
    from fugal_subnet.inference.relay.server import Relay

    loop = support.Loop()
    upstream = support.FakeUpstream()
    relay = None
    try:
        loop.run(upstream.start(authority.server_context("api.openai.com")))
        path = _write(tmp_path, _doc(_ca_pem(authority), {"api.openai.com": upstream.port}))
        args = server.build_parser().parse_args(["--mock-attestation", "--rehearsal-resolve",
                                                 path])
        relay = server._relay_from_args(args)
        assert isinstance(relay, Relay) and relay.identity.mock
        loop.run(relay.start(host="127.0.0.1", port=0, provision_port=0))

        world = support.World.__new__(support.World)      # the helpers, around this relay
        world.loop, world.relay, world.upstream, world.authority = loop, relay, upstream, authority
        world.relay_url = f"https://127.0.0.1:{relay.relay_port}"
        world.provision_url = f"http://127.0.0.1:{relay.provision_port}"
        world.provision()

        status, _h, _b = world.call("/v1/chat/completions",
                                    headers=world.gateway_headers("openai", "gpt-test-1"))
        assert status == 200
        sent = upstream.headers_of()
        assert sent["host"] == "api.openai.com"
        assert sent["authorization"] == "Bearer " + support.PROVIDER_KEYS["openai"][0]
        assert upstream.calls[-1]["target"] == "/v1/chat/completions"

        # A listed provider the file does not map: no resolution, no DNS, a 502.
        calls = len(upstream.calls)
        status, _h, body = world.call("/v1/messages",
                                      headers=world.gateway_headers("anthropic", "claude-test-1"))
        assert (status, json.loads(body)["error"]) == (502, "upstream_unreachable")
        assert len(upstream.calls) == calls
    finally:
        if relay is not None:
            loop.run(relay.stop())
        loop.run(upstream.stop())
        loop.close()


def test_a_stand_in_with_a_certificate_for_another_name_is_refused(tmp_path, authority):
    loop = support.Loop()
    upstream = support.FakeUpstream()
    relay = None
    try:
        loop.run(upstream.start(authority.server_context("evil.example")))
        path = _write(tmp_path, _doc(_ca_pem(authority), {"api.openai.com": upstream.port}))
        relay = server._relay_from_args(server.build_parser().parse_args(
            ["--mock-attestation", "--rehearsal-resolve", path]))
        loop.run(relay.start(host="127.0.0.1", port=0, provision_port=0))
        world = support.World.__new__(support.World)
        world.loop, world.relay, world.upstream, world.authority = loop, relay, upstream, authority
        world.relay_url = f"https://127.0.0.1:{relay.relay_port}"
        world.provision_url = f"http://127.0.0.1:{relay.provision_port}"
        world.provision()
        status, _h, body = world.call("/v1/chat/completions",
                                      headers=world.gateway_headers("openai", "gpt-test-1"))
        assert (status, json.loads(body)["error"]) == (502, "upstream_unreachable")
        assert upstream.calls == []
    finally:
        if relay is not None:
            loop.run(relay.stop())
        loop.run(upstream.stop())
        loop.close()
