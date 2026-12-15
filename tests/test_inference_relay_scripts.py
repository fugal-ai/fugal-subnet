"""The operator's two scripts: scripts/inference_provision.py against a relay in
mock-attestation mode, scripts/inference_miner.py against a fake registry.

Both servers bind 127.0.0.1 on a port the system picks. The signing key is the
well-known development key (//Alice); no wallet file, no chain, no real key.
"""
from __future__ import annotations

import json
import os
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fugal_subnet.inference.relay import contract
from tests import test_inference_relay_support as support
from tests.inference_upstreams_reference import reference_upstreams
from tests.test_inference_relay_support import ALICE, NODE_SECRET, PROVIDER_KEYS, load_script

# Relay 2.0 ships three providers; these tests exercise the code with the
# reference list's providers (tests/inference_upstreams_reference.py).
pytestmark = pytest.mark.usefixtures(reference_upstreams.__name__)

prov = load_script("inference_provision")
miner = load_script("inference_miner")

ALL_KEYS = [key for keys in PROVIDER_KEYS.values() for key in keys]


@pytest.fixture
def make_world():
    yield from support.worlds()


@pytest.fixture
def world(make_world):
    """A provisioned relay with its stand-in upstream."""
    w = make_world()
    w.provision()
    return w


def _no_secret_in(text: str, *more: str) -> None:
    for secret in (NODE_SECRET, *ALL_KEYS, *more):
        assert secret not in text, "a secret was printed"


def _private_file(path, text: str) -> str:
    path.write_text(text)
    path.chmod(0o600)
    return str(path)


def _key_args(tmp_path) -> list[str]:
    args = []
    for provider, keys in PROVIDER_KEYS.items():
        path = _private_file(tmp_path / (provider + ".keys"), "\n".join(keys) + "\n")
        args += ["--key-file", f"{provider}={path}"]
    return args


# --- scripts/inference_provision.py ----------------------------------------------


def test_provision_verifies_pushes_verifies_again_and_writes_a_public_record(
        make_world, registry, tmp_path, capsys):
    w = make_world()
    out = tmp_path / "worker.json"
    secret_file = _private_file(tmp_path / "node.secret", NODE_SECRET + "\n")
    rc = prov.main(["--mock", "--provision-address", w.provision_url, "--relay", w.relay_url,
                    "--hotkey-ss58", ALICE, "--node-secret-file", secret_file,
                    *_key_args(tmp_path), "--out", str(out), "--timeout", "10",
                    *_terms_args(registry, tmp_path, "--accept-terms", "2026-11-26")])
    printed = capsys.readouterr()
    assert rc == 0, printed.err
    assert "miner terms        version 2026-11-26" in printed.out
    _no_secret_in(printed.out + printed.err)
    assert "MOCK" in printed.out

    record = json.loads(out.read_text())
    _no_secret_in(out.read_text())
    assert record["hotkey"] == ALICE and record["relay"] == w.relay_url
    assert record["td_pubkey"] == w.relay.identity.td_pubkey.hex()
    assert record["tls_spki_sha256"] == w.relay.identity.tls_spki_sha256.hex()
    assert record["attested"] == {"kind": "mock"}
    assert record["providers"] == [
        {"provider": p, "slots": [w.slot(p, i) for i in range(len(PROVIDER_KEYS[p]))]}
        for p in sorted(PROVIDER_KEYS)]
    # each provider is shown with its supply class: all three here are makers
    for provider in PROVIDER_KEYS:
        assert f"{provider:<16} {'maker':<13} {len(PROVIDER_KEYS[provider])} key(s)" \
            in printed.out

    # and the relay now serves the gateway with exactly those keys
    assert w.call()[0] == 200
    assert w.upstream.headers_of()["x-api-key"] == PROVIDER_KEYS["anthropic"][0]


def test_the_node_secret_is_made_once_private_and_never_printed(tmp_path, capsys):
    path = tmp_path / "sub" / "node.secret"
    args = ["--mock", "--dry-run", "--provision-address", "http://127.0.0.1:9",
            "--relay", "https://127.0.0.1:9", "--hotkey-ss58", ALICE,
            "--node-secret-file", str(path), *_key_args(tmp_path)]
    assert prov.main(args) == 0
    made = path.read_text().strip()
    assert len(made) == 64 and int(made, 16) >= 0
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    first = capsys.readouterr()
    _no_secret_in(first.out + first.err, made)
    assert "dry run: nothing sent" in first.out
    assert prov.main(args) == 0 and path.read_text().strip() == made, "made once, then reused"
    _no_secret_in(capsys.readouterr().out, made)


def test_files_readable_by_others_are_refused(tmp_path, capsys):
    secret = tmp_path / "node.secret"
    secret.write_text(NODE_SECRET)
    secret.chmod(0o644)
    base = ["--mock", "--dry-run", "--provision-address", "http://127.0.0.1:9",
            "--relay", "https://127.0.0.1:9", "--hotkey-ss58", ALICE]
    assert prov.main([*base, "--node-secret-file", str(secret), *_key_args(tmp_path)]) == 1
    assert "chmod 600" in capsys.readouterr().err

    secret.chmod(0o600)
    loose = tmp_path / "loose.keys"
    loose.write_text(ALL_KEYS[0])
    loose.chmod(0o640)
    assert prov.main([*base, "--node-secret-file", str(secret),
                      "--key-file", f"anthropic={loose}"]) == 1
    err = capsys.readouterr().err
    assert "chmod 600" in err
    _no_secret_in(err)


def test_bad_inputs_are_refused_before_anything_is_contacted(tmp_path, capsys):
    secret = _private_file(tmp_path / "node.secret", NODE_SECRET)
    base = ["--provision-address", "http://127.0.0.1:9", "--relay", "https://127.0.0.1:9",
            "--node-secret-file", secret]
    nine = _private_file(tmp_path / "nine.keys", "\n".join(f"sk-key-number-{i}" for i in range(9)))
    one = _private_file(tmp_path / "one.keys", ALL_KEYS[0])
    cases = [
        # a real push needs the approved entry and the instance
        ([*base, "--hotkey-ss58", ALICE, "--key-file", f"anthropic={one}"], "--approved"),
        ([*base, "--hotkey-ss58", ALICE, "--key-file", f"anthropic={one}",
          "--approved", "ab" * 32], "--approved"),
        ([*base, "--hotkey-ss58", ALICE, "--key-file", f"anthropic={one}",
          "--approved", f"{'ab' * 32}:{'cd' * 32}"], "--instance-id"),
        ([*base, "--mock", "--hotkey-ss58", ALICE, "--key-file", f"anthropic={nine}"],
         "1 to 8 keys"),
        ([*base, "--mock", "--hotkey-ss58", ALICE, "--key-file", f"not-listed={one}"],
         "upstream list does not have"),
        ([*base, "--mock", "--hotkey-ss58", "5Fnot-an-address", "--key-file",
          f"anthropic={one}"], "not a Bittensor address"),
        ([*base, "--mock", "--hotkey-ss58", ALICE], "--key-file"),
    ]
    for args, expected in cases:
        assert prov.main(args) == 1
        err = capsys.readouterr().err
        assert "REFUSED" in err and expected in err, (expected, err)
        _no_secret_in(err)


def test_a_mock_relay_never_passes_a_real_check(make_world):
    """Without --mock the operator's checks are the hardware ones, and a
    synthetic quote fails them before any key is sent."""
    w = make_world()
    with pytest.raises(prov.Refusal, match="not the approved one"):
        prov.provision(w.provision_url, w.relay_url, w.payload(), approved_base="ab" * 32,
                       app_identity="cd" * 32, instance_id="ef" * 20, timeout=10)
    assert not w.relay.store.ready, "keys were pushed to a relay that failed its check"


def test_check_quote_holds_the_order_of_the_checks():
    from fugal_subnet.tee.attestation import measurement_id, parse_quote
    from fugal_subnet.tee.runtime import TEERuntime

    data = bytes(range(64))
    quote = TEERuntime(mock=True).generate_attestation(data)
    assert prov.check_quote(quote, data, mock=True) == {"kind": "mock"}
    with pytest.raises(prov.Refusal, match="not over our nonce"):
        prov.check_quote(quote, bytes(64), mock=True)
    # the real path: the nonce first, then the image, then the log
    with pytest.raises(prov.Refusal, match="not over our nonce"):
        prov.check_quote(quote, bytes(64), approved_base="ab" * 32, app_identity="cd" * 32)
    with pytest.raises(prov.Refusal, match="not the approved one"):
        prov.check_quote(quote, data, approved_base="ab" * 32, app_identity="cd" * 32)
    zero_base = measurement_id(parse_quote(quote))
    with pytest.raises(prov.Refusal, match="no event log"):
        prov.check_quote(quote, data, approved_base=zero_base, app_identity="cd" * 32)
    with pytest.raises(prov.Refusal, match="does not verify"):
        prov.check_quote(b"\x09\x00 not an attestation", data, approved_base=zero_base)


def test_provision_refuses_a_relay_someone_else_provisioned(make_world):
    w = make_world()
    w.provision(w.payload(hotkey_ss58=contract.ss58_encode(bytes(range(32)))))
    with pytest.raises(prov.Refusal, match="HTTP 409"):
        prov.provision(w.provision_url, w.relay_url, w.payload(), mock=True, timeout=10)


@pytest.mark.parametrize("change,expected", [
    (lambda doc, spki: ({**doc, "hotkey": contract.ss58_encode(bytes(32))}, spki),
     "another hotkey"),
    (lambda doc, spki: (doc, "00" * 32), "not the one it served"),
    (lambda doc, spki: ({**doc, "nonce": "ab" * 32}, spki), "not for our nonce"),
    (lambda doc, spki: ({**doc, "td_pubkey": "ab" * 32}, spki), "not what its own fields make"),
    (lambda doc, spki: ({**doc, "providers": doc["providers"][:1]}, spki), "other slots"),
    (lambda doc, spki: ({**doc, "extra": 1}, spki), "malformed"),
    (lambda doc, spki: ({**doc, "attestation": {"mode": "mock"}}, spki), "malformed"),
    (lambda doc, spki: ({**doc, "attestation": {"kind": "tdx", "quote": "00"}}, spki),
     "does not attest as a mock relay"),
])
def test_what_the_relay_attests_after_the_push_is_checked_field_by_field(
        make_world, monkeypatch, change, expected):
    w = make_world()
    real = prov.fetch_attestation_info
    monkeypatch.setattr(prov, "fetch_attestation_info",
                        lambda *a, **k: change(*real(*a, **k)))
    with pytest.raises(prov.Refusal, match=expected):
        prov.provision(w.provision_url, w.relay_url, w.payload(), mock=True, timeout=10)


def test_without_mock_a_relay_that_attests_as_mock_is_refused(make_world, monkeypatch):
    """Even if every hardware check of the provisioning answer passed, a
    relay whose own attestation says "mock" is not a relay to register."""
    w = make_world()
    monkeypatch.setattr(prov, "check_quote", lambda *a, **k: {"kind": "tdx"})
    with pytest.raises(prov.Refusal, match="attests as a mock relay"):
        prov.provision(w.provision_url, w.relay_url, w.payload(), approved_base="ab" * 32,
                       app_identity="cd" * 32, instance_id="ef" * 20, timeout=10)


def test_a_real_relays_quote_member_and_any_intermediates_reach_the_check(make_world,
                                                                          monkeypatch):
    """The whole attestation in `quote` is what is verified, against OUR
    report_data, with the intermediates the relay carried when the operator
    named none."""
    w = make_world()
    seen = []

    def check(blob, expected, **kw):
        seen.append((blob, expected, kw))
        return {"kind": "tdx", "base_measurement": "ab" * 32}

    real = prov.fetch_attestation_info
    docs = []

    def as_tdx(*a, **k):
        doc, spki = real(*a, **k)
        docs.append(doc)
        return {**doc, "attestation": {"kind": "tdx", "quote": "c0ffee",
                                       "tpm_intermediates": ["3082aa"]}}, spki

    monkeypatch.setattr(prov, "check_quote", check)
    monkeypatch.setattr(prov, "fetch_attestation_info", as_tdx)
    record = prov.provision(w.provision_url, w.relay_url, w.payload(), approved_base="ab" * 32,
                            app_identity="cd" * 32, instance_id="ef" * 20, timeout=10)
    assert record["attested"]["kind"] == "tdx"
    blob, expected, kw = seen[-1]
    assert blob == bytes.fromhex("c0ffee") and kw["tpm_intermediates"] == [bytes.fromhex("3082aa")]
    # the report_data it is held to is computed here, from our hotkey and our nonce
    assert expected == contract.report_data(
        contract.ss58_decode(ALICE), bytes.fromhex(record["td_pubkey"]),
        bytes.fromhex(record["tls_spki_sha256"]), bytes.fromhex(docs[-1]["nonce"]))
    assert (kw["approved_base"], kw["app_identity"], kw["instance_id"]) == (
        "ab" * 32, "cd" * 32, "ef" * 20)


def test_inspect_prints_what_the_relay_is_and_pushes_nothing(make_world, capsys):
    w = make_world()
    assert prov.main(["--inspect", "--provision-address", w.provision_url]) == 0
    out = capsys.readouterr().out
    assert "attestation kind   mock" in out and "base_measurement" in out
    assert "quote covers our nonce and the offered key: True" in out
    assert not w.relay.store.ready


# --- scripts/inference_miner.py ----------------------------------------------------


class FakeRegistry:
    """Just enough of the gateway's registry to see what a miner sends."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.terms = {"version": "2026-11-26", "url": "https://example.invalid/terms"}
        self.status = 200
        self.echo = False
        self.miner = {"hotkey": ALICE, "view": "detailed", "node_key": "REGISTRYSECRET",
                      "td_pubkey": "ab" * 32, "earned": {"input_tokens": 5},
                      "terms": {"accepted_version": "2026-11-26",
                                "current_version": "2026-11-26", "current": True},
                      "workers": [{"worker_id": "w1", "state": "active", "reason": ""}],
                      "offers": [{"provider": "anthropic", "model": "claude-test-1",
                                  "eligible": True}]}
        self.public = {"hotkey": ALICE, "view": "public", "registered": True, "active": True,
                       "workers": {"total": 1, "active": 1},
                       "offers": {"total": 1, "eligible": 1}}
        self.seen_status: list[dict] = []
        registry = self

        def status_reply(path: str, headers: dict):
            """The registry's rule: no credentials, the public view; credentials
            that verify for the path's hotkey, the detailed one; else 401/409."""
            from bittensor_wallet import Keypair

            hotkey = path.rsplit("/", 1)[1]
            names = ("x-fugal-timestamp", "x-fugal-nonce", "x-fugal-signature")
            got = [headers.get(n) for n in names]
            if not any(got):
                return 200, {**registry.public, "hotkey": hotkey}
            if not all(got):
                return 400, {"error": "bad_status_auth"}
            ts, nonce, sig = got
            doc = {"schema": "fugal.inference.miner_status_request/1", "hotkey": hotkey,
                   "nonce": nonce, "timestamp": int(ts)}
            message = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
            if nonce in [s["nonce"] for s in registry.seen_status]:
                return 409, {"error": "replay"}
            registry.seen_status.append(doc)
            if not Keypair(ss58_address=hotkey).verify(message, bytes.fromhex(sig)):
                return 401, {"error": "bad_signature"}
            return 200, registry.miner

        class Handler(BaseHTTPRequestHandler):
            def _answer(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                registry.requests.append({
                    "method": self.command, "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": json.loads(body) if body else None})
                if self.path == "/registry/v1/terms":
                    code, reply = 200, registry.terms
                elif self.path.startswith("/registry/v1/miners/"):
                    code, reply = status_reply(self.path, registry.requests[-1]["headers"])
                elif self.path in ("/registry/v1/workers", "/registry/v1/offers") \
                        or self.path.startswith("/registry/v1/offers/"):
                    code = registry.status
                    reply = {"status": "accepted"} if code == 200 else {"error": "refused"}
                    if registry.echo:
                        reply["detail"] = "refused: " + body.decode()
                        reply["received"] = json.loads(body)
                else:
                    code, reply = 404, {"error": "not found"}
                raw = json.dumps(reply).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = do_DELETE = _answer

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, args=(0.02,),
                         daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def posts(self, path: str) -> list[dict]:
        return [r for r in self.requests if r["method"] == "POST" and r["path"] == path]


@pytest.fixture
def registry():
    reg = FakeRegistry()
    yield reg
    reg.close()


@pytest.fixture
def alice(monkeypatch):
    from bittensor_wallet import Keypair

    keypair = Keypair.create_from_uri("//Alice")
    assert keypair.ss58_address == ALICE
    monkeypatch.setattr(miner, "load_keypair", lambda *a, **k: keypair)
    return keypair


def _signature_is_the_hotkeys(doc: dict) -> bool:
    from bittensor_wallet import Keypair

    body = {k: v for k, v in doc.items() if k != "signature"}
    message = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    assert message == contract.canonical_json(body)
    return Keypair(ss58_address=doc["hotkey"]).verify(message, bytes.fromhex(doc["signature"]))


def _worker_file(tmp_path, record: dict) -> str:
    path = tmp_path / "relay-worker.json"
    path.write_text(json.dumps(record))
    return str(path)


def _register_args(registry, tmp_path, record, *more, accepted: str | None = "2026-11-26"
                   ) -> list[str]:
    record_path = tmp_path / "terms.json"
    if accepted is not None:
        prov.record_terms(str(record_path), registry.url, record["hotkey"],
                          {"version": accepted, "text_sha256": ""})
    return ["register", "--registry", registry.url, "--insecure-registry",
            "--worker-file", _worker_file(tmp_path, record),
            "--node-secret-file", _private_file(tmp_path / "node.secret", NODE_SECRET + "\n"),
            "--terms-record", str(record_path), *more]


def test_register_sends_a_signed_worker_registration(world, registry, alice, tmp_path, capsys):
    rc = miner.main(_register_args(registry, tmp_path, world.record))
    printed = capsys.readouterr()
    assert rc == 0, printed.err
    assert [r["path"] for r in registry.requests] == ["/registry/v1/terms", "/registry/v1/workers"]
    sent = registry.posts("/registry/v1/workers")[0]
    doc = sent["body"]
    contract.validate(doc, contract.load_schema("worker_registration"))
    assert doc["schema"] == "fugal.inference.worker/1" and doc["hotkey"] == ALICE
    assert doc["endpoint"] == world.relay_url
    assert doc["td_pubkey"] == world.relay.identity.td_pubkey.hex()
    assert doc["tls_spki_sha256"] == world.relay.identity.tls_spki_sha256.hex()
    # the signed registration carries the record's rows; the relay's live
    # logging state is in its attestation document, not here
    assert doc["providers"] == world.record["providers"]
    assert not any("logging" in r for r in doc["providers"])
    assert doc["accepted_terms_version"] == "2026-11-26"
    assert _signature_is_the_hotkeys(doc)
    assert len(bytes.fromhex(doc["signature"])) == 64
    # a changed field no longer verifies
    assert not _signature_is_the_hotkeys({**doc, "endpoint": "https://evil.example"})
    # the node secret is inside the signed body, where the registry reads it
    assert doc["node_secret"] == NODE_SECRET
    assert not _signature_is_the_hotkeys({**doc, "node_secret": "0b" * 32})
    # and nowhere else: not in a header, not on the screen
    assert NODE_SECRET not in json.dumps(sent["headers"])
    _no_secret_in(printed.out + printed.err)
    for key in ALL_KEYS:
        assert key not in json.dumps(sent)


def test_register_sends_only_the_recorded_current_acceptance(world, registry, alice, tmp_path,
                                                             capsys):
    """The version a registration names is the one recorded when the terms
    were accepted before the push: none recorded, or one the registry no
    longer publishes, sends nothing."""
    rc = miner.main(_register_args(registry, tmp_path, world.record, accepted="2025-01-01"))
    err = capsys.readouterr().err
    assert rc == 1 and "now version '2026-11-26'" in err and "--terms-only" in err
    assert registry.posts("/registry/v1/workers") == []
    (tmp_path / "terms.json").unlink()
    rc = miner.main(_register_args(registry, tmp_path, world.record, accepted=None))
    err = capsys.readouterr().err
    assert rc == 1 and "no terms acceptance is recorded" in err
    assert registry.posts("/registry/v1/workers") == []
    # an acceptance of another hotkey, or at another registry, is not this one's
    prov.record_terms(str(tmp_path / "terms.json"), "https://other.invalid", ALICE,
                      {"version": "2026-11-26", "text_sha256": ""})
    assert miner.main(_register_args(registry, tmp_path, world.record, accepted=None)) == 1
    assert "no terms acceptance" in capsys.readouterr().err
    assert registry.posts("/registry/v1/workers") == []


def test_register_refuses_a_record_of_another_hotkey(world, registry, alice, tmp_path, capsys):
    record = {**world.record, "hotkey": contract.ss58_encode(bytes(range(32)))}
    rc = miner.main(_register_args(registry, tmp_path, record))
    assert rc == 1 and "not the hotkey this document names" in capsys.readouterr().err
    assert registry.posts("/registry/v1/workers") == []


def test_register_refuses_an_endpoint_that_is_not_https(world, registry, alice, tmp_path, capsys):
    rc = miner.main(_register_args(registry, tmp_path, world.record,
                                   "--endpoint", "http://198.51.100.7:8443"))
    assert rc == 1 and "malformed" in capsys.readouterr().err
    assert registry.posts("/registry/v1/workers") == []


def test_the_node_secret_is_not_sent_in_the_clear_and_never_shown(
        world, registry, alice, tmp_path, capsys):
    args = _register_args(registry, tmp_path, world.record)
    # plain http is refused for a secret unless the operator says it is a rehearsal
    assert miner.main([a for a in args if a != "--insecure-registry"]) == 1
    assert "plain http" in capsys.readouterr().err
    assert registry.posts("/registry/v1/workers") == []

    # a registry that echoes the body back in its answer still shows nothing
    registry.status = 400
    registry.echo = True
    assert miner.main(args) == 1
    sent = registry.posts("/registry/v1/workers")[0]
    assert sent["body"]["node_secret"] == NODE_SECRET
    printed = capsys.readouterr()
    assert "HTTP 400" in printed.out
    _no_secret_in(printed.out + printed.err)

    # a secret file others can read, or none, is refused before anything is sent
    loose = tmp_path / "loose.secret"
    loose.write_text(NODE_SECRET)
    loose.chmod(0o644)
    before = len(registry.posts("/registry/v1/workers"))
    swapped = [str(loose) if a.endswith("node.secret") else a for a in args]
    assert miner.main(swapped) == 1 and "chmod 600" in capsys.readouterr().err
    assert len(registry.posts("/registry/v1/workers")) == before
    with pytest.raises(SystemExit):
        miner.main(["register", "--registry", registry.url, "--worker-file", "x"])
    capsys.readouterr()


def test_offer_sends_a_signed_offer(registry, alice, capsys):
    rc = miner.main(["offer", "--registry", registry.url, "--provider", "anthropic",
                     "--model", "claude-test-1", "--discount-bp", "1500"])
    assert rc == 0, capsys.readouterr().err
    doc = registry.posts("/registry/v1/offers")[0]["body"]
    contract.validate(doc, contract.load_schema("offer"))
    assert {k: doc[k] for k in ("schema", "hotkey", "provider", "model", "discount_bp")} == {
        "schema": "fugal.inference.offer/1", "hotkey": ALICE, "provider": "anthropic",
        "model": "claude-test-1", "discount_bp": 1500}
    assert _signature_is_the_hotkeys(doc)
    assert not _signature_is_the_hotkeys({**doc, "discount_bp": 0})


def test_withdraw_sends_a_signed_withdrawal_with_delete(registry, alice, capsys):
    rc = miner.main(["withdraw", "--registry", registry.url, "--provider", "anthropic",
                     "--model", "anthropic/claude-test-1"])
    assert rc == 0, capsys.readouterr().err
    sent = registry.requests[-1]
    # a model id keeps its slash: the registry's route takes the rest of the path
    assert (sent["method"], sent["path"]) == (
        "DELETE", "/registry/v1/offers/anthropic/anthropic/claude-test-1")
    doc = sent["body"]
    contract.validate(doc, contract.load_schema("offer_withdrawal"))
    assert {k: doc[k] for k in ("schema", "hotkey", "provider", "model")} == {
        "schema": "fugal.inference.offer_withdrawal/1", "hotkey": ALICE,
        "provider": "anthropic", "model": "anthropic/claude-test-1"}
    assert _signature_is_the_hotkeys(doc)
    assert not _signature_is_the_hotkeys({**doc, "model": "another"})
    assert miner.withdrawal_path("a b", "x/y z") == "/registry/v1/offers/a%20b/x/y%20z"


@pytest.mark.parametrize("discount", ["-1", "9991", "10000"])
def test_an_offer_outside_the_schema_is_not_sent(registry, alice, capsys, discount):
    rc = miner.main(["offer", "--registry", registry.url, "--provider", "anthropic",
                     "--model", "claude-test-1", "--discount-bp", discount])
    assert rc == 1 and "REFUSED" in capsys.readouterr().err
    assert registry.requests == []


def test_a_refusal_by_the_registry_is_a_failed_run(registry, alice, capsys):
    registry.status = 403
    rc = miner.main(["offer", "--registry", registry.url, "--provider", "anthropic",
                     "--model", "claude-test-1", "--discount-bp", "100"])
    assert rc == 1 and "HTTP 403" in capsys.readouterr().out


def test_status_and_terms_read_the_registry_and_blank_anything_secret(registry, alice, capsys):
    assert miner.main(["status", "--registry", registry.url]) == 0     # the wallet's, signed
    out = capsys.readouterr().out
    assert registry.requests[-1]["path"] == f"/registry/v1/miners/{ALICE}"
    assert "view               detailed" in out
    assert "REGISTRYSECRET" not in out and "(not shown)" in out
    # public fields that merely contain the word stay readable
    assert ALICE in out and "ab" * 32 in out and '"input_tokens": 5' in out
    assert miner.main(["status", "--registry", registry.url, "--hotkey-ss58", ALICE]) == 0
    assert registry.requests[-1]["path"] == f"/registry/v1/miners/{ALICE}"
    assert "x-fugal-signature" not in registry.requests[-1]["headers"]
    assert "view               public" in capsys.readouterr().out

    assert miner.main(["terms", "--registry", registry.url]) == 0
    assert "2026-11-26" in capsys.readouterr().out
    assert miner.terms_version({"terms_version": "7"}) == "7"
    with pytest.raises(miner.Refusal):
        miner.terms_version({"text": "no version here"})


def test_status_is_signed_by_the_hotkey_with_a_fresh_nonce(registry, alice, capsys,
                                                            monkeypatch):
    """The detailed view needs X-Fugal-Timestamp, X-Fugal-Nonce and
    X-Fugal-Signature: the hotkey's sr25519 signature, hex, over the
    canonical JSON of the miner_status_request. Each request has a new nonce.
    Unsigned (--public, or another address), the public view is shown."""
    import time

    from bittensor_wallet import Keypair

    for _ in range(2):
        assert miner.main(["status", "--registry", registry.url]) == 0
    first, second = [r["headers"] for r in registry.requests[-2:]]
    for headers in (first, second):
        ts, nonce, sig = (headers[n] for n in ("x-fugal-timestamp", "x-fugal-nonce",
                                                "x-fugal-signature"))
        assert ts.isdigit() and abs(int(ts) - time.time()) < 60
        assert len(nonce) == 64 and int(nonce, 16) >= 0 and nonce == nonce.lower()
        body = {"schema": "fugal.inference.miner_status_request/1", "hotkey": ALICE,
                "nonce": nonce, "timestamp": int(ts)}
        message = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
        assert message == contract.canonical_json(body)
        assert Keypair(ss58_address=ALICE).verify(message, bytes.fromhex(sig))
        assert len(bytes.fromhex(sig)) == 64
    assert first["x-fugal-nonce"] != second["x-fugal-nonce"]
    assert [d["nonce"] for d in registry.seen_status] == [first["x-fugal-nonce"],
                                                           second["x-fugal-nonce"]]
    out = capsys.readouterr().out
    assert "terms              accepted 2026-11-26, current 2026-11-26" in out
    assert "worker             w1 active" in out

    headers = miner.status_headers(ALICE, alice, timestamp=1795000000, nonce="ab" * 16)
    assert headers["X-Fugal-Timestamp"] == "1795000000" and headers["X-Fugal-Nonce"] == "ab" * 16
    other = contract.ss58_encode(bytes(range(32)))
    with pytest.raises(miner.Refusal, match="not the hotkey"):
        miner.status_headers(other, alice)

    assert miner.main(["status", "--registry", registry.url, "--public"]) == 0
    assert "x-fugal-nonce" not in registry.requests[-1]["headers"]
    out = capsys.readouterr().out
    assert "view               public" in out and "workers            1 active of 1" in out
    assert "offers             1 eligible of 1" in out

    # a signature the registry refuses (another key's) is a failed run, with a hint
    bob = Keypair.create_from_uri("//Bob")
    impostor = type("Impostor", (), {"ss58_address": ALICE, "sign": staticmethod(bob.sign)})()
    monkeypatch.setattr(miner, "load_keypair", lambda *a, **k: impostor)
    assert miner.main(["status", "--registry", registry.url]) == 1
    out = capsys.readouterr().out
    assert "HTTP 401" in out and "refused the signature" in out


def test_status_summaries_read_either_shape():
    public = miner.status_summary({"view": "public", "registered": False, "active": False,
                                   "workers": {"total": 0, "active": 0},
                                   "offers": {"total": 0, "eligible": 0}})
    assert public[0].startswith("view               public")
    assert "registered         False   active False" in public
    detailed = miner.status_summary({"view": "detailed", "terms": {
        "accepted_version": "1", "current_version": "2", "current": False},
        "suspended_by_operator": True, "workers": [], "offers": []})
    assert any("not current" in line for line in detailed)
    assert "suspended          by the operator" in detailed
    assert miner.status_summary(None) == [] and miner.status_summary({"x": 1}) == []


def test_a_key_with_another_issuers_prefix_is_refused_before_anything_is_sent(tmp_path):
    # Seen on testnet (2026-11-27): an OpenRouter key in the openai key file was
    # pushed, and OpenAI refused it only after the one push a relay takes.
    def keyfile(name, text):
        p = tmp_path / name
        p.write_text(text)
        p.chmod(0o600)
        return str(p)

    router_key = "sk-or-v1-" + "0" * 64
    with pytest.raises(prov.Refusal) as e:
        mixed = keyfile("a", "sk-proj-fine\n" + router_key + "\n")
        prov.check_key_issuers(prov.keys_from([f"openai={mixed}"]))
    assert "line 2" in str(e.value) and "openrouter" in str(e.value)
    assert router_key not in str(e.value) and "0" * 16 not in str(e.value)
    with pytest.raises(prov.Refusal):
        prov.check_key_issuers(prov.keys_from([f"openai={keyfile('b', 'sk-ant-api03-x')}"]))
    prov.check_key_issuers(prov.keys_from([f"anthropic={keyfile('c', 'sk-ant-api03-x')}"]))
    prov.check_key_issuers(prov.keys_from([f"openai={keyfile('d', 'sk-proj-x')}"]))


def test_every_documented_key_prefix_is_refused_under_every_other_provider(tmp_path):
    """The prefixes the issuers document as their own (read 2026-11-28; see
    docs/INFERENCE_UPSTREAMS.md). Each names a provider id the reference list holds,
    none is a prefix of another, and a key of that shape is refused under
    any other provider and accepted under its own. A bare "sk-" names no one."""
    from tests.inference_upstreams_reference import load_reference

    # The reference list, so the guard is held against every provider the relay
    # code supports, not only the ones in the release image.
    listed = load_reference()
    pinned = {("sk-or-", "openrouter"), ("sk-ant-", "anthropic"), ("sk-engy-", "engy"),
              ("cpk_", "chutes"), ("ci_live_", "cheaperinference")}
    assert {(prefix, issuer) for prefix, issuer, _n in prov.KEY_ISSUER_PREFIXES} == pinned
    prefixes = [prefix for prefix, _i, _n in prov.KEY_ISSUER_PREFIXES]
    for a in prefixes:
        assert not [b for b in prefixes if b != a and b.startswith(a)], a
    for prefix, issuer, _name in prov.KEY_ISSUER_PREFIXES:
        assert issuer in listed
        key = prefix + "0" * 40
        assert prov.foreign_key_owner(issuer, key) is None
        for provider in listed:
            if provider != issuer:
                assert prov.foreign_key_owner(provider, key) == issuer, (prefix, provider)
    for unclaimed in ("sk-" + "0" * 40, "sk-proj-" + "0" * 40, "xai-" + "0" * 40,
                      "AIza" + "0" * 35, "0" * 40):
        assert all(prov.foreign_key_owner(p, unclaimed) is None for p in listed)


def test_the_detailed_summary_says_when_the_provider_refused_the_key():
    # The shape the registry answered on testnet (2026-11-27) for a relay whose
    # provider key was refused: the worker passes health checks, so its own
    # reason and hint read as healthy; only the provider check says otherwise.
    body = {"view": "detailed", "terms": {"accepted_version": "1", "current_version": "1",
                                          "current": True},
            "workers": [{"worker_id": "wk_1", "state": "pending", "reason": "health_probation",
                         "attestation": {"state": "ok", "reason": ""},
                         "health": {"state": "probation", "reason": ""},
                         "providers": [{"provider": "openai", "slots": ["abc"],
                                        "state": "provider_key_rejected"},
                                       {"provider": "anthropic", "state": "ok"}]}],
            "offers": [{"provider": "openai", "model": "openai/m", "eligible": False,
                        "reason": "no_active_worker"}]}
    lines = miner.status_summary(body)
    assert "  attestation      ok" in lines
    assert "  health           probation" in lines
    refused = [line for line in lines if "provider         openai" in line]
    assert refused and "refused your key" in refused[0]
    assert "  provider         anthropic ok" in lines
    assert "offer              openai openai/m eligible False (no_active_worker)" in lines


def test_an_offer_whose_provider_is_still_proving_does_not_read_as_a_failure():
    # Seen on testnet (2026-11-27): the worker is active, its provider has passed
    # one or two capability checks, and the registry calls the offer
    # provider_check_failing until the third.
    def body(provider_state):
        return {"view": "detailed", "terms": {"current": True},
                "workers": [{"worker_id": "wk_1", "state": "active", "reason": "",
                             "providers": [{"provider": "openai", "state": provider_state}]}],
                "offers": [{"provider": "openai", "model": "openai/m", "eligible": False,
                            "reason": "provider_check_failing"}]}

    proving = [line for line in miner.status_summary(body("probation"))
               if line.startswith("offer")]
    assert proving[0].startswith("offer              openai openai/m eligible False "
                                 "(provider_check_failing)")
    assert "still in progress" in proving[0] and "20 minutes" in proving[0]
    refused = [line for line in miner.status_summary(body("provider_key_rejected"))
               if line.startswith("offer")]
    assert "still in progress" not in refused[0] and "check above" in refused[0]
    eligible = miner.status_summary({**body("healthy"), "offers": [
        {"provider": "openai", "model": "openai/m", "eligible": True, "reason": "eligible"}]})
    assert "offer              openai openai/m eligible True (eligible)" in eligible


# --- the terms are accepted before keys are pushed ------------------------------


def _terms_args(registry, tmp_path, *more) -> list[str]:
    return ["--registry", registry.url, "--terms-record", str(tmp_path / "terms.json"), *more]


def _push_args(tmp_path, *more) -> list[str]:
    return ["--mock", "--provision-address", "http://127.0.0.1:9",
            "--relay", "https://127.0.0.1:9", "--hotkey-ss58", ALICE,
            "--node-secret-file", _private_file(tmp_path / "node.secret", NODE_SECRET + "\n"),
            *_key_args(tmp_path), "--out", str(tmp_path / "worker.json"), *more]


@pytest.fixture
def push_log(monkeypatch, tmp_path, registry):
    calls = []

    def push(provision_address, relay_url, payload, **kw):
        calls.append(prov.recorded_terms(str(tmp_path / "terms.json"), registry.url,
                                         payload["hotkey_ss58"]))
        return {"hotkey": payload["hotkey_ss58"], "td_pubkey": "ab" * 32,
                "tls_spki_sha256": "cd" * 32, "providers": [], "relay": relay_url,
                "relay_version": "x", "attested": {"kind": "mock"}}

    monkeypatch.setattr(prov, "provision", push)
    return calls


def test_keys_are_not_pushed_before_the_current_terms_are_accepted(registry, push_log,
                                                                    tmp_path, capsys,
                                                                    monkeypatch):
    # no registry, no push
    assert prov.main(_push_args(tmp_path)) == 1
    assert "--registry is required" in capsys.readouterr().err
    # no acceptance, and no terminal to ask at: refused before the relay
    monkeypatch.setattr(prov.sys.stdin, "isatty", lambda: False, raising=False)
    assert prov.main(_push_args(tmp_path, *_terms_args(registry, tmp_path))) == 1
    printed = capsys.readouterr()
    assert "--accept-terms 2026-11-26" in printed.err and "Nothing was pushed" in printed.err
    assert "miner terms        version 2026-11-26" in printed.out     # shown before asking
    # a version that is not the current one
    assert prov.main(_push_args(tmp_path, *_terms_args(registry, tmp_path, "--accept-terms",
                                                       "2025-01-01"))) == 1
    assert "says '2025-01-01'" in capsys.readouterr().err
    assert push_log == [] and not (tmp_path / "terms.json").exists()
    assert [r["path"] for r in registry.requests] == ["/registry/v1/terms"] * 2

    # accepted: recorded first, then pushed
    assert prov.main(_push_args(tmp_path, *_terms_args(registry, tmp_path, "--accept-terms",
                                                       "2026-11-26"))) == 0, \
        capsys.readouterr().err
    assert len(push_log) == 1 and push_log[0]["version"] == "2026-11-26"
    assert stat.S_IMODE(os.stat(tmp_path / "terms.json").st_mode) == 0o600
    _no_secret_in((tmp_path / "terms.json").read_text())
    # a later push of the same hotkey needs no second acceptance
    assert prov.main(_push_args(tmp_path, *_terms_args(registry, tmp_path))) == 0
    assert len(push_log) == 2 and "terms accepted" in capsys.readouterr().out
    # new terms: refused again until the new version is accepted
    registry.terms = {"version": "2026-12-01", "text_sha256": "ef" * 32}
    assert prov.main(_push_args(tmp_path, *_terms_args(registry, tmp_path))) == 1
    assert len(push_log) == 2 and "2026-12-01" in capsys.readouterr().err


def test_terms_are_accepted_at_a_terminal_or_with_terms_only(registry, push_log, tmp_path,
                                                             capsys):
    record = str(tmp_path / "terms.json")
    asked = []
    row = prov.accept_terms(registry.url, ALICE, record_path=record, interactive=True,
                            ask=lambda prompt: asked.append(prompt) or "2026-11-26")
    assert row["version"] == "2026-11-26" and "2026-11-26" in asked[0]
    assert prov.recorded_terms(record, registry.url + "/", ALICE)["version"] == "2026-11-26"
    with pytest.raises(prov.Refusal, match="not accepted"):
        prov.accept_terms(registry.url, ALICE, record_path=str(tmp_path / "other.json"),
                          interactive=True, ask=lambda prompt: "yes")
    capsys.readouterr()

    # --terms-only: a new version accepted without contacting a relay or pushing
    registry.terms = {"version": "2026-12-01", "text_sha256": "ef" * 32}
    assert prov.main(["--terms-only", "--hotkey-ss58", ALICE, "--accept-terms", "2026-12-01",
                      *_terms_args(registry, tmp_path)]) == 0
    assert prov.recorded_terms(record, registry.url, ALICE)["text_sha256"] == "ef" * 32
    assert push_log == []
    assert prov.main(["--terms-only", "--hotkey-ss58", "5Fnot-an-address",
                      *_terms_args(registry, tmp_path)]) == 1
    assert prov.main(["--terms-only", "--hotkey-ss58", ALICE]) == 1
    assert "--registry" in capsys.readouterr().err


def test_the_recorded_acceptance_is_what_register_reads(registry, tmp_path):
    record = str(tmp_path / "terms.json")
    prov.record_terms(record, registry.url, ALICE, {"version": "7", "text_sha256": ""})
    assert miner.terms_record(record, registry.url, ALICE)["version"] == "7"
    assert miner.terms_record(record, registry.url, "5Other") is None
    assert prov.TERMS_RECORD_SCHEMA == miner.TERMS_RECORD_SCHEMA
    assert prov.DEFAULT_TERMS_RECORD == miner.DEFAULT_TERMS_RECORD


def test_an_unreachable_registry_is_a_refusal_not_a_traceback(alice, capsys):
    rc = miner.main(["terms", "--registry", "http://127.0.0.1:9", "--timeout", "2"])
    assert rc == 1 and "could not reach the registry" in capsys.readouterr().err
    assert miner.main(["terms", "--registry", "ftp://example.invalid"]) == 1


def test_the_documents_are_signed_over_canonical_json_without_the_signature(alice):
    doc = miner.offer(hotkey=ALICE, provider="p", model="m", discount_bp=1, keypair=alice,
                      timestamp=1795000000)
    body = {k: v for k, v in doc.items() if k != "signature"}
    assert contract.canonical_json(body) == (
        b'{"discount_bp":1,"hotkey":"' + ALICE.encode() + b'","model":"m","provider":"p",'
        b'"schema":"fugal.inference.offer/1","timestamp":1795000000}')
    assert alice.verify(contract.canonical_json(body), bytes.fromhex(doc["signature"]))
    # signing again replaces an old signature instead of signing over it
    again = miner.signed({**doc, "signature": "stale"}, alice)
    assert alice.verify(contract.canonical_json(body), bytes.fromhex(again["signature"]))


def test_the_guides_put_the_terms_before_the_push():
    """docs/INFERENCE_MINING.md, docs/INFERENCE_MINER_TERMS.md and the relay's
    README describe the order the scripts enforce: the terms are accepted at
    provisioning, before any key is pushed, and registration sends the
    recorded version (it takes no version of its own)."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1]
    guide = (root / "docs" / "INFERENCE_MINING.md").read_text(encoding="utf-8")
    step3 = guide.split("### Step 3", 1)[1].split("### Step 4", 1)[0]
    step4 = guide.split("### Step 4", 1)[1].split("### Step 5", 1)[0]
    assert "--registry https://<gateway>" in step3 and "--accept-terms" in step3
    assert step3.index("The terms come first") < step3.index("Keys never go on the command line")
    assert "--accept-terms" not in step4 and "--terms-only" in step4
    assert "X-Fugal-Signature" in guide.split("### Step 5", 1)[1]
    terms = (root / "docs" / "INFERENCE_MINER_TERMS.md").read_text(encoding="utf-8")
    assert "before your provider API keys are first pushed into a\nrelay" in terms
    readme = (root / "deploy" / "relay" / "README.md").read_text(encoding="utf-8")
    assert readme.index("--registry https://<gateway> \\\n    --provision-address") < \
        readme.index("inference_miner.py register")
    for text in (guide, readme):
        for block in text.split("inference_miner.py register")[1:]:
            assert "--accept-terms" not in block.split("```")[0].split("python ")[0]
