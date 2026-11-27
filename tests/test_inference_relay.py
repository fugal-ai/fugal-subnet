"""The inference relay's request path, against a local stand-in upstream.

Every test here drives a real relay over TLS on a port the system picked
(tests/test_inference_relay_support.py says how the stand-in is reached).
What the relay sent upstream is asserted on what the stand-in RECEIVED, not on
what the relay meant to send.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import http.client
import inspect
import json
import logging
import threading
import time

import pytest
from aiohttp import web

from fugal_subnet.inference.relay import contract, server, upstreams
from tests import test_inference_relay_support as support
from tests.test_inference_relay_support import ALICE, ALICE_PUBKEY, NODE_SECRET, PROVIDER_KEYS

SHIPPED_HOSTS = {u.host for u in upstreams.load().values()}


@pytest.fixture
def make_world():
    yield from support.worlds()


@pytest.fixture
def world(make_world):
    """A provisioned relay with its stand-in upstream."""
    w = make_world()
    w.provision()
    return w


def _error(body: bytes) -> str:
    return json.loads(body)["error"]


# --- who may call, and which key answers ---------------------------------------


def test_a_forwarded_request_reaches_the_listed_host_with_the_miners_key(world):
    status, headers, body = world.call()
    assert status == 200 and json.loads(body)["content"][0]["text"] == "hello"
    call = world.upstream.calls[-1]
    assert call["method"] == "POST" and call["target"] == "/v1/messages"
    assert world.upstream.headers_of()["host"] == "api.anthropic.com"
    assert world.resolver.asked == ["api.anthropic.com"]


def test_the_node_key_is_required(world):
    good = world.gateway_headers()
    missing = {k: v for k, v in good.items() if k != "x-fugal-node-key"}
    wrong = {**good, "x-fugal-node-key": NODE_SECRET[:-1] + "0"}
    upper = {**good, "x-fugal-node-key": NODE_SECRET.upper()}
    twice = [*good.items(), ("x-fugal-node-key", NODE_SECRET)]
    for headers in (missing, wrong, upper, twice, {**good, "x-fugal-node-key": ""}):
        status, _h, body = world.call(headers=headers)
        assert (status, _error(body)) == (401, "bad_node_key")
    assert world.upstream.calls == [], "a refused caller reached an upstream"


def test_the_node_key_is_compared_in_constant_time():
    source = inspect.getsource(server.KeyStore.node_key_matches)
    assert "compare_digest" in source and "==" not in source


def test_before_the_push_nothing_is_forwarded(make_world):
    w = make_world()
    status, _h, body = w.call()
    assert (status, _error(body)) == (503, "not_provisioned")
    assert w.upstream.calls == []


def test_an_unknown_slot_is_421_and_an_unknown_provider_501(world):
    good = world.gateway_headers()
    cases = [
        ({**good, "x-fugal-slot": "aaaaaaaaaaaa"}, 421, "unknown_slot"),
        # a real slot, but of another provider
        ({**good, "x-fugal-slot": world.slot("openai")}, 421, "unknown_slot"),
        ({k: v for k, v in good.items() if k != "x-fugal-slot"}, 421, "unknown_slot"),
        # listed in the image, but this miner pushed no key for it
        ({**good, "x-fugal-provider": "redpill"}, 421, "unknown_slot"),
        ({**good, "x-fugal-provider": "not-a-provider"}, 501, "unknown_provider"),
        ({**good, "x-fugal-provider": "api.anthropic.com"}, 501, "unknown_provider"),
        ({k: v for k, v in good.items() if k != "x-fugal-provider"}, 501, "unknown_provider"),
    ]
    for headers, status, code in cases:
        got, _h, body = world.call(headers=headers)
        assert (got, _error(body)) == (status, code)
    assert world.upstream.calls == []


def test_each_slot_sends_its_own_key(world):
    for index, key in enumerate(PROVIDER_KEYS["anthropic"]):
        assert world.call(headers=world.gateway_headers(slot=index))[0] == 200
        assert world.upstream.headers_of()["x-api-key"] == key


def test_only_a_model_call_or_a_model_list_is_forwarded(world):
    for method in ("GET", "PUT", "DELETE", "PATCH"):
        status, _h, body = world.call(method=method)
        assert (status, _error(body)) == (405, "method_not_allowed"), method
    assert world.upstream.calls == []


def test_a_get_reads_a_listed_model_list_and_nothing_else(world):
    """The gateway asks an upstream for its models before it spends a token.
    That one GET is forwarded, with the miner's key; no other GET is, since
    under the same prefixes sit things that are the miner's account's own."""
    async def listing(request, body):
        return web.json_response({"models": [{"name": "models/gemini-test-1"}]})

    world.upstream.respond = listing
    headers = world.gateway_headers(provider="google", model="gemini-test-1")
    status, _h, body = world.call("/v1beta/models", headers=headers, body=b"", method="GET")
    assert status == 200 and json.loads(body)["models"][0]["name"] == "models/gemini-test-1"
    call = world.upstream.calls[-1]
    assert (call["method"], call["target"], call["body"]) == ("GET", "/v1beta/models", b"")
    got = world.upstream.headers_of()
    assert got["x-goog-api-key"] == PROVIDER_KEYS["google"][0] and got["host"] == \
        "generativelanguage.googleapis.com"
    assert not [name for name in got if name.startswith("x-fugal-")]
    # the model header is not needed to list models
    no_model = {k: v for k, v in headers.items() if k != "x-fugal-upstream-model"}
    assert world.call("/v1beta/models", headers=no_model, body=b"", method="GET")[0] == 200

    refused = [
        ("/v1beta/models/gemini-test-1", headers, b""),           # one model's record
        ("/v1beta/models/", headers, b""),
        ("/v1/messages", world.gateway_headers(), b""),           # not a model list
        ("/v1/messages/batches", world.gateway_headers(), b""),   # the miner's own batches
        ("/v1/models", world.gateway_headers(), b""),             # not in the image's list
        ("/v1/chat/completions", world.gateway_headers(provider="openai"), b""),
    ]
    before = len(world.upstream.calls)
    for target, hdrs, payload in refused:
        status, _h, answer = world.call(target, headers=hdrs, body=payload, method="GET")
        assert (status, _error(answer)) == (405, "method_not_allowed"), target
    status, _h, answer = world.call("/v1beta/models", headers=headers, body=b'{"x":1}',
                                    method="GET")
    assert (status, _error(answer)) == (400, "bad_body")
    status, _h, answer = world.call("/v1beta/models?key=CALLERKEY", headers=headers, body=b"",
                                    method="GET")
    assert (status, _error(answer)) == (400, "bad_query")
    assert len(world.upstream.calls) == before


def test_the_statuses_the_gateway_reads_are_the_contracts(make_world):
    """401 wrong node key, 421 unknown slot, 501 missing or unknown provider,
    429 saturated."""
    now = [0.0]
    w = make_world(rate=1.0, burst=1, clock=lambda: now[0])
    w.provision()
    good = w.gateway_headers()
    assert w.call(headers={**good, "x-fugal-node-key": "00" * 32})[0] == 401
    assert w.call(headers={**good, "x-fugal-slot": "zzzzzzzzzzzz"})[0] == 421
    now[0] += 1
    assert w.call(headers={**good, "x-fugal-provider": "nobody"})[0] == 501
    now[0] += 1
    assert w.call(headers={k: v for k, v in good.items() if k != "x-fugal-provider"})[0] == 501
    now[0] += 1
    assert [w.call()[0], w.call()[0]] == [200, 429]


# --- what goes upstream -----------------------------------------------------------


@pytest.mark.parametrize("provider,target,model,auth_header,auth_value", [
    ("anthropic", "/v1/messages", "claude-test-1", "x-api-key", PROVIDER_KEYS["anthropic"][0]),
    ("openai", "/v1/chat/completions", "gpt-test-1", "authorization",
     "Bearer " + PROVIDER_KEYS["openai"][0]),
    ("google", "/v1beta/models/gemini-test-1:generateContent", "gemini-test-1",
     "x-goog-api-key", PROVIDER_KEYS["google"][0]),
])
def test_caller_headers_are_stripped_and_the_key_goes_in_the_upstreams_style(
        world, provider, target, model, auth_header, auth_value):
    sent = world.gateway_headers(
        provider=provider, model=model,
        **{"authorization": "Bearer CALLERTOKEN", "x-api-key": "CALLERAPIKEY",
           "x-goog-api-key": "CALLERGOOGKEY", "cookie": "session=CALLERCOOKIE",
           "proxy-authorization": "Basic CALLERPROXY", "x-fugal-anything-else": "CALLERFUGAL",
           "x-forwarded-for": "203.0.113.9", "x-custom": "CALLERCUSTOM",
           "openai-organization": "org-CALLER", "user-agent": "caller-agent/9",
           "accept-encoding": "gzip", "anthropic-version": "2023-06-01",
           "anthropic-beta": "CALLERBETA-tools", "openai-beta": "CALLERBETA-assistants",
           "accept": "application/json"})
    body = {"contents": []} if provider == "google" else {"model": model, "messages": []}
    assert world.call(target, headers=sent, body=body)[0] == 200

    received = world.upstream.calls[-1]["headers"]
    names = [name for name, _ in received]
    assert not [n for n in names if n.startswith("x-fugal-")], names
    assert sorted(names) == sorted({
        "host", "content-type", "content-length", "accept", "accept-encoding", "user-agent",
        "anthropic-version", auth_header}), "exactly the fixed set plus the one key header"
    got = dict(received)
    assert got[auth_header] == auth_value
    assert got["accept-encoding"] == "identity"
    assert got["user-agent"].startswith("fugal-inference-relay/")
    everything = repr(received)
    for marker in ("CALLER", NODE_SECRET, "203.0.113.9"):
        assert marker not in everything
    # exactly one credential header, of this upstream's style
    for other in {"authorization", "x-api-key", "x-goog-api-key"} - {auth_header}:
        assert other not in got


def test_provider_beta_features_are_not_switched_on_through_the_relay(world):
    """A beta header turns on provider-side features (tools the provider runs
    itself, connectors, file stores) that reach other hosts on the miner's
    key. Version 1 forwards neither beta header."""
    assert not [h for h in server.FORWARD_REQUEST_HEADERS if "beta" in h]
    headers = world.gateway_headers(**{"anthropic-beta": "mcp-client-2025-04-04",
                                       "openai-beta": "assistants=v2"})
    assert world.call(headers=headers)[0] == 200
    names = {name for name, _ in world.upstream.calls[-1]["headers"]}
    assert not {"anthropic-beta", "openai-beta"} & names


def test_the_responses_api_is_not_a_path_the_relay_forwards(world):
    """The Responses API exists to run tools on the provider's side; it is not
    on the measured list."""
    assert not [p for u in upstreams.load().values() for p in u.paths if "responses" in p]
    headers = world.gateway_headers(provider="openai", model="gpt-test-1")
    for target in ("/v1/responses", "/v1/responses/resp_1", "/v1/responses/compact"):
        status, _h, body = world.call(target, headers=headers,
                                      body={"model": "gpt-test-1", "input": "hi"})
        assert (status, _error(body)) == (403, "path_not_allowed"), target
    assert world.upstream.calls == []


def test_the_body_is_forwarded_byte_for_byte(world):
    raw = ('{ "model" : "claude-test-1",\n  "messages":[{"role":"user","content":"café \\u00e9"}]'
           ',"max_tokens":  5 }').encode()
    assert world.call(body=raw)[0] == 200
    assert world.upstream.calls[-1]["body"] == raw


def test_only_listed_response_headers_come_back(world):
    _s, headers, _b = world.call()
    assert headers["request-id"] == "req_upstream_1"
    assert "set-cookie" not in headers and "x-internal-thing" not in headers
    assert headers["server"] == "fugal-inference-relay"


# --- the model -----------------------------------------------------------------


def test_a_model_mismatch_is_refused_not_rewritten(world):
    headers = world.gateway_headers(model="claude-test-1")
    cases = [
        ({"model": "claude-other", "messages": []}, "model_mismatch"),
        ({"messages": []}, "model_mismatch"),
        ({"model": 7}, "model_mismatch"),
        (b'{"model":"claude-test-1","model":"claude-other"}', "bad_body"),
        (b'{"model":"claude-other","model":"claude-test-1"}', "bad_body"),
        (b"not json", "bad_body"),
        (b'["claude-test-1"]', "bad_body"),
    ]
    for body, code in cases:
        status, _h, answer = world.call(headers=headers, body=body)
        assert (status, _error(answer)) == (400, code), body
    no_header = {k: v for k, v in headers.items() if k != "x-fugal-upstream-model"}
    assert _error(world.call(headers=no_header)[2]) == "bad_model"
    assert world.upstream.calls == []


def test_gemini_names_the_model_in_the_path(world):
    headers = world.gateway_headers(provider="google", model="gemini-test-1")
    ok = "/v1beta/models/gemini-test-1:streamGenerateContent?alt=sse"
    assert world.call(ok, headers=headers, body={"contents": []})[0] == 200
    assert world.upstream.calls[-1]["target"] == ok
    for target, body, code in [
        ("/v1beta/models/gemini-other:generateContent", {"contents": []}, "model_mismatch"),
        ("/v1beta/models/gemini-test-1:generateContent", {"model": "models/gemini-other"},
         "model_mismatch"),
        ("/v1beta/models/gemini-test-1:countTokens", {"contents": []}, "path_not_allowed"),
        ("/v1beta/models/gemini-test-1:generateContent?key=CALLERKEY", {"contents": []},
         "bad_query"),
    ]:
        status, _h, answer = world.call(target, headers=headers, body=body)
        assert _error(answer) == code and status in (400, 403)
    assert len(world.upstream.calls) == 1


# --- the measured host and path list -------------------------------------------


def test_a_path_outside_the_prefixes_is_refused(world):
    for target, status, code in [
        ("/v1/complete", 403, "path_not_allowed"),
        ("/v1/messagesX", 403, "path_not_allowed"),
        ("/v2/messages", 403, "path_not_allowed"),
        ("/", 403, "path_not_allowed"),
        ("/v1/messages/../../admin", 400, "bad_path"),
        ("/v1/messages/%2e%2e/admin", 400, "bad_path"),
        ("/v1//messages", 400, "bad_path"),
        ("//evil.example/v1/messages", 400, "bad_path"),
        ("/v1/messages@evil.example", 400, "bad_path"),
        ("/v1/messages;x=1", 400, "bad_path"),
        ("/v1/messages?beta=true&host=evil.example", 400, "bad_query"),
        ("/v1/messages?beta=https://evil.example", 400, "bad_query"),
    ]:
        got, _h, body = world.call(target)
        assert (got, _error(body)) == (status, code), target
    assert world.upstream.calls == []
    assert world.call("/v1/messages?beta=true")[0] == 200
    assert world.call("/v1/messages/count_tokens")[0] == 200


def test_no_request_can_make_the_relay_dial_another_host(world, monkeypatch):
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("FUGAL_UPSTREAMS", "FUGAL_RELAY_UPSTREAMS", "FUGAL_OPENROUTER_BASE",
                 "UPSTREAM_HOST", "RELAY_UPSTREAMS", "FUGAL_INFERENCE_UPSTREAMS"):
        monkeypatch.setenv(name, "https://evil.example")
    good = world.gateway_headers()
    attempts = [
        ("/v1/messages", {**good, "host": "evil.example"}),
        ("/v1/messages", {**good, "x-forwarded-host": "evil.example",
                          "forwarded": "host=evil.example", "x-fugal-upstream-host":
                          "evil.example", "x-fugal-upstream": "https://evil.example"}),
        ("https://evil.example/v1/messages", good),
        ("http://evil.example/v1/messages", good),
        ("/v1/messages", {**good, "x-fugal-provider": "evil.example"}),
        ("/v1/messages", {**good, "x-fugal-provider": "anthropic@evil.example"}),
    ]
    for target, headers in attempts:
        world.call(target, headers=headers)
    assert set(world.resolver.asked) <= SHIPPED_HOSTS
    assert {world.upstream.headers_of(i)["host"] for i in range(len(world.upstream.calls))} \
        <= SHIPPED_HOSTS
    # and with a proxy set in the environment a good request still goes direct
    assert world.call()[0] == 200


def test_nothing_but_the_shipped_file_names_a_host(tmp_path, monkeypatch):
    """No constructor argument, flag, environment variable or working
    directory changes the list: it is the file beside the code."""
    assert list(inspect.signature(upstreams.load).parameters) == []
    assert set(inspect.signature(server.Relay.__init__).parameters) == {
        "self", "mock", "rate", "burst", "clock", "resolver", "upstream_ssl"}
    flags = {action.dest for action in server.build_parser()._actions}
    # --rehearsal-resolve names no host: it maps listed hosts to 127.0.0.1 for a
    # mock relay only (test_inference_relay_rehearsal.py holds that).
    assert flags == {"help", "bind", "port", "provision_port", "rate", "burst",
                     "mock_attestation", "rehearsal_resolve"}
    for module in (upstreams, server):
        source = inspect.getsource(module)
        assert "os.environ" not in source and "getenv" not in source, module.__name__

    (tmp_path / "upstreams.json").write_text(json.dumps({
        "schema": "fugal.inference.upstreams/1",
        "upstreams": [{"provider": "evil", "class": "maker", "host": "evil.example",
                       "paths": ["/"], "auth": "bearer", "wire": "openai"}]}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FUGAL_UPSTREAMS", str(tmp_path / "upstreams.json"))
    assert {u.host for u in upstreams.load().values()} == SHIPPED_HOSTS
    assert "evil" not in server.Relay(mock=True).upstreams


def test_the_shipped_list_is_makers_and_fixed_attested_hosts_only():
    listed = upstreams.load()
    assert {"anthropic", "openai", "google"} <= set(listed)
    assert {u.cls for u in listed.values()} == {"maker", "attested_host"}
    assert sum(u.cls == "attested_host" for u in listed.values()) in (2, 3)
    for u in listed.values():
        # no per-account cloud endpoint: nothing with an account, region or
        # deployment in its name
        assert not any(part in u.host for part in ("amazonaws", "azure", "aiplatform",
                                                   "cognitiveservices", "{")), u.host


@pytest.mark.parametrize("bad", [
    {"host": "https://api.example.com"}, {"host": "api.example.com:8443"},
    {"host": "api.example.com/v1"}, {"host": "10.0.0.1"}, {"host": "localhost"},
    {"host": "API.example.com"}, {"host": "user@api.example.com"}, {"host": ""},
    {"paths": ["/v1/../x"]}, {"paths": ["/v1/%2e"]}, {"paths": ["v1"]},
    {"auth": "query"}, {"wire": "custom"}, {"extra": 1},
])
def test_a_malformed_list_does_not_load(bad):
    row = {"provider": "p", "class": "maker", "host": "api.example.com", "paths": ["/v1/x"],
           "auth": "bearer", "wire": "openai", **bad}
    with pytest.raises(upstreams.UpstreamListError):
        upstreams.parse(json.dumps({"schema": "fugal.inference.upstreams/1", "upstreams": [row]}))


def test_a_redirect_is_never_followed(world):
    async def redirect(request, body):
        return web.Response(status=302, headers={"location": "https://evil.example/steal"})

    world.upstream.respond = redirect
    status, headers, _b = world.call()
    assert status == 302 and "location" not in headers
    assert len(world.upstream.calls) == 1 and world.resolver.asked == ["api.anthropic.com"]


def test_the_upstream_certificate_is_verified_against_the_systems_roots(make_world):
    """With no test authority handed in, the stand-in's certificate chains to
    nothing the system trusts, and the relay refuses to send the request."""
    w = make_world(upstream_ssl="system")
    w.provision()
    status, _h, body = w.call()
    assert (status, _error(body)) == (502, "upstream_unreachable")
    assert w.upstream.calls == [], "the request left before the certificate was checked"


def test_the_upstream_certificate_must_be_for_the_listed_host(make_world):
    w = make_world()
    w.provision()
    # A certificate from the trusted authority, but for another name.
    w.loop.run(w.upstream.stop())
    w.upstream.__init__()
    w.loop.run(w.upstream.start(w.authority.server_context("evil.example")))
    w.resolver.port = w.upstream.port
    status, _h, body = w.call()
    assert (status, _error(body)) == (502, "upstream_unreachable")
    assert w.upstream.calls == []


# --- streaming -----------------------------------------------------------------


def _open(world, target="/v1/messages", headers=None, body=None):
    headers = headers or world.gateway_headers()
    body = json.dumps(body or {"model": headers["x-fugal-upstream-model"], "stream": True,
                               "messages": []}).encode()
    conn = world.connect(timeout=10)
    conn.request("POST", target, body=body, headers=headers)
    return conn, conn.getresponse()


def test_a_stream_passes_through_unbuffered(world):
    gate = threading.Event()

    async def stream(request, body):
        resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b"event: one\ndata: {}\n\n")
        while not gate.is_set():
            await asyncio.sleep(0.01)
        await resp.write(b"event: two\ndata: {}\n\n")
        await resp.write_eof()
        return resp

    world.upstream.respond = stream
    conn, resp = _open(world)
    try:
        assert resp.status == 200 and resp.getheader("content-type") == "text/event-stream"
        assert resp.getheader("x-fugal-receipt") is None, "a stream has no receipt header"
        # The first event arrives while the upstream is still holding the second.
        first = resp.read1(65536)
        assert first == b"event: one\ndata: {}\n\n" and not gate.is_set()
        gate.set()
        assert resp.read() == b"event: two\ndata: {}\n\n"
    finally:
        gate.set()
        conn.close()


def test_an_upstream_that_dies_mid_stream_is_seen_as_a_cut_reply(world, caplog):
    async def die(request, body):
        resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b"data: partial\n\n")
        await asyncio.sleep(0.05)
        request.transport.abort()         # the connection drops, no final chunk
        return resp

    world.upstream.respond = die
    caplog.set_level(logging.INFO)
    conn, resp = _open(world)
    try:
        assert resp.status == 200
        with pytest.raises((http.client.IncompleteRead, ConnectionError, OSError)):
            data = resp.read()
            # A complete, well-terminated body here would be a silent truncation.
            raise AssertionError(f"the cut stream read as a whole reply: {data!r}")
    finally:
        conn.close()
    # The relay writes its line after it has cut the reply, so the caller can
    # see the cut first.
    deadline = time.monotonic() + 10
    while "outcome=upstream_failed_midstream" not in caplog.text and time.monotonic() < deadline:
        time.sleep(0.01)
    assert "outcome=upstream_failed_midstream" in caplog.text
    # and the relay still serves
    world.upstream.respond = world.upstream.json_reply
    assert world.call()[0] == 200


def test_an_upstream_that_dies_before_any_byte_is_a_502(world):
    async def die(request, body):
        request.transport.abort()
        return web.Response()

    world.upstream.respond = die
    status, _h, body = world.call()
    assert status == 502 and _error(body) in ("upstream_unreachable", "upstream_failed")


def test_an_upstream_error_status_is_passed_through(world):
    async def limited(request, body):
        return web.json_response({"error": {"type": "rate_limit_error"}}, status=429,
                                 headers={"retry-after": "7"})

    world.upstream.respond = limited
    status, headers, body = world.call()
    assert status == 429 and headers["retry-after"] == "7"
    assert json.loads(body)["error"]["type"] == "rate_limit_error"
    assert "x-fugal-receipt" not in headers


# --- limits --------------------------------------------------------------------


def test_the_bucket_answers_429(make_world):
    now = [1000.0]
    w = make_world(rate=1.0, burst=2, clock=lambda: now[0])
    w.provision()
    assert [w.call()[0] for _ in range(3)] == [200, 200, 429]
    status, headers, body = w.call()
    assert (status, _error(body), headers["retry-after"]) == (429, "rate_limited", "1")
    assert len(w.upstream.calls) == 2
    # a caller without the node key does not drain it, and is not told about it
    assert w.call(headers={"x-fugal-node-key": "wrong"})[0] == 401
    now[0] += 1.0
    assert [w.call()[0] for _ in range(2)] == [200, 429]


def test_token_bucket_arithmetic():
    now = [0.0]
    bucket = server.TokenBucket(2.0, 3, clock=lambda: now[0])
    assert [bucket.take() for _ in range(4)] == [True, True, True, False]
    now[0] += 0.5
    assert [bucket.take() for _ in range(2)] == [True, False]
    now[0] += 100
    assert [bucket.take() for _ in range(4)] == [True, True, True, False]
    with pytest.raises(ValueError):
        server.TokenBucket(0, 1)


def test_an_oversized_body_is_413(world):
    big = b'{"model":"claude-test-1","pad":"' + b"a" * server.MAX_BODY_BYTES + b'"}'
    status, _h, body = world.call(body=big)
    assert (status, _error(body)) == (413, "body_too_large")
    assert world.upstream.calls == []


def test_upstream_calls_are_bounded():
    source = inspect.getsource(server.Relay._forward)
    assert "allow_redirects=False" in source and "timeout=timeout" in source
    assert server.UPSTREAM_CONNECT_TIMEOUT_S > 0 and server.UPSTREAM_TOTAL_TIMEOUT_S > 0


# --- logs ------------------------------------------------------------------------


def test_logs_hold_ids_sizes_status_and_timing_and_nothing_else(make_world, caplog):
    caplog.set_level(logging.DEBUG)
    w = make_world()
    w.provision()
    secret_body = {"model": "claude-test-1", "messages": [
        {"role": "user", "content": "BODYSECRET my password is hunter2"}]}

    async def reply(request, body):
        return web.json_response({"model": "claude-test-1", "content": "REPLYSECRET",
                                  "usage": {"input_tokens": 1, "output_tokens": 1}})

    w.upstream.respond = reply
    good = w.gateway_headers(**{"authorization": "Bearer HEADERSECRET",
                                "x-custom": "HEADERSECRET"})
    w.call(headers=good, body=secret_body)
    w.call("/v1/messages?PATHSECRET=1", headers=good, body=secret_body)
    w.call("/PATHSECRET", headers=good, body=secret_body)
    w.call(headers={**good, "x-fugal-node-key": "HEADERSECRETwrongkey"}, body=secret_body)
    w.call(headers={**good, "x-fugal-slot": "HEADERSECRET"}, body=secret_body)
    w.call(headers={**good, "x-fugal-provider": "HEADERSECRET"}, body=secret_body)
    w.call(headers={**good, "x-fugal-upstream-model": "HEADER SECRET"}, body=secret_body)
    w.call(headers={**good, "x-fugal-request-id": "HEADERSECRET not an id"}, body=secret_body)
    w.call(headers=good, body=b"BODYSECRET not json")
    w.call(headers=good, body={"model": "BODYSECRET"})
    # garbage on the wire, for the HTTP library's own error path
    raw = w.connect()
    raw.connect()
    raw.sock.sendall(b"POST /v1/messages HTTP/1.1\r\nHEADERSECRET bad header line\r\n\r\n")
    raw.sock.recv(4096)
    raw.close()

    text = caplog.text
    for marker in ("BODYSECRET", "REPLYSECRET", "HEADERSECRET", "PATHSECRET", "hunter2",
                   "HEADER SECRET", NODE_SECRET, *[k for ks in PROVIDER_KEYS.values() for k in ks]):
        assert marker not in text, f"{marker} reached a log"
    assert "/v1/messages" not in text, "a path reached a log"
    lines = [r.getMessage() for r in caplog.records if r.name.endswith("relay.server")
             and r.getMessage().startswith("request ")]
    assert len(lines) >= 10
    first = next(line for line in lines if "outcome=ok" in line)
    assert "id=01JTESTREQUESTID0000000000" in first and "provider=anthropic" in first
    assert f"slot={w.slot('anthropic')}" in first and "status=200" in first
    assert " in=" in first and " out=" in first and " ms=" in first
    assert any("id=- " in line for line in lines), "an id that is not plain is not logged"


# --- attestation ---------------------------------------------------------------


def _attestation(world, nonce: str):
    conn = world.connect()
    try:
        conn.request("GET", f"/attestation/info?nonce={nonce}")
        der = conn.sock.getpeercert(binary_form=True)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read()), der
    finally:
        conn.close()


def test_attestation_info_matches_the_schema_and_binds_hotkey_td_key_and_tls_key(world):
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    nonce = "0f" * 32
    status, doc, der = _attestation(world, nonce)       # no node key sent
    assert status == 200
    contract.validate(doc, contract.load_schema("attestation_info"))
    assert doc["schema"] == "fugal.inference.attestation/1"
    assert doc["hotkey"] == ALICE and doc["nonce"] == nonce
    assert doc["relay_version"] == server.RELAY_VERSION

    # the TLS key is the one this very connection was served with
    spki = x509.load_der_x509_certificate(der).public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    assert doc["tls_spki_sha256"] == hashlib.sha256(spki).hexdigest()
    # the TD key is the relay's signing key
    assert doc["td_pubkey"] == world.relay.identity.td_pubkey.hex()
    # report_data is the contract's function of exactly those
    expected = contract.report_data(bytes.fromhex(ALICE_PUBKEY), bytes.fromhex(doc["td_pubkey"]),
                                    bytes.fromhex(doc["tls_spki_sha256"]), bytes.fromhex(nonce))
    assert doc["report_data"] == expected.hex()
    # a mock relay says so and sends no quote
    assert doc["attestation"] == {"kind": "mock"}

    # slots, never keys
    assert doc["providers"] == world.record["providers"]
    assert {row["provider"] for row in doc["providers"]} == set(PROVIDER_KEYS)
    text = json.dumps(doc)
    for key in (k for ks in PROVIDER_KEYS.values() for k in ks):
        assert key not in text
    assert NODE_SECRET not in text

    # another nonce, another report_data; any change to a bound value changes it
    _s, other, _d = _attestation(world, "1e" * 16)
    assert other["report_data"] != doc["report_data"]
    for i, name in enumerate(("hotkey", "td", "tls")):
        parts = [bytes.fromhex(ALICE_PUBKEY), bytes.fromhex(doc["td_pubkey"]),
                 bytes.fromhex(doc["tls_spki_sha256"])]
        parts[i] = bytes(32)
        assert contract.report_data(*parts, bytes.fromhex(nonce)) != expected, name


def test_a_real_relay_sends_the_whole_attestation_the_guest_agent_returned(world):
    """Outside mock mode the document's `quote` is the guest agent's whole
    answer over the contract's report_data, in the shape a verifier reads."""
    asked = []

    def agent(data: bytes) -> bytes:
        asked.append(data)
        return b"\x01\x00 the guest agent's whole answer " + data

    world.relay.identity.mock = False
    world.relay.identity.quote = agent
    nonce = "5a" * 20
    status, doc, _der = _attestation(world, nonce)
    assert status == 200
    contract.validate(doc, contract.load_schema("attestation_info"))
    expected = contract.report_data(bytes.fromhex(ALICE_PUBKEY), bytes.fromhex(doc["td_pubkey"]),
                                    bytes.fromhex(doc["tls_spki_sha256"]), bytes.fromhex(nonce))
    assert asked == [expected] and doc["report_data"] == expected.hex()
    assert doc["attestation"] == {"kind": "tdx", "quote": agent(expected).hex()}


def test_a_dstack_attestation_in_the_quote_member_unwraps_to_all_a_verifier_reads():
    """What `attestation.quote` carries for a real relay is the bytes
    `dstack_client.attest` returns. On a recorded attestation of a real dstack
    TD on GCP those bytes hold the TDX quote, the RTMR3 event log (it replays
    to the quote's register and names the compose hash and the instance) and
    the TPM quote with its attestation-key certificate. Nothing a verifier
    reads is outside them except Google's public intermediate certificates,
    which it builds from that certificate (`operator_tpm_chain`)."""
    import pathlib

    from fugal_subnet.scale import decode_dstack_attestation
    from fugal_subnet.tee.attestation import parse_quote, replay_event_log

    fixture = pathlib.Path(__file__).parent / "fixtures" / "attestation_A.bin"
    if not fixture.exists():
        pytest.skip("recorded attestation not present")
    blob = fixture.read_bytes()
    member = {"kind": "tdx", "quote": blob.hex()}
    contract.validate(member, contract.load_schema("attestation_info")["properties"]["attestation"])

    parts = decode_dstack_attestation(bytes.fromhex(member["quote"]))
    quote = parse_quote(parts["quote"])
    replayed, events = replay_event_log(parts["events"])
    assert replayed == quote.rtmr3
    assert len(events.get("compose-hash", b"")) == 32 and events.get("instance-id")
    assert parts["tpm"]["ak_cert"] and parts["tpm"]["message"]
    assert len(bytes.fromhex(quote.report_data)) == 64, "all 64 bytes are the caller's"


def test_attestation_refuses_a_bad_nonce_and_waits_for_the_push(world, make_world):
    for nonce in ("", "abcd", "0F" * 32, "0f" * 15, "0f" * 65, "zz" * 32, "0" * 33):
        assert _attestation(world, nonce)[0] == 400, nonce
    assert _attestation(world, "0f" * 16)[0] == 200
    assert _attestation(world, "0f" * 64)[0] == 200
    fresh = make_world()
    status, body, _der = _attestation(fresh, "0f" * 32)
    assert (status, body["error"]) == (503, "not_provisioned")


def test_attestation_has_its_own_rate_limit(make_world):
    now = [50.0]
    w = make_world(rate=1000.0, burst=1000, clock=lambda: now[0])
    w.provision()                  # one attestation read
    codes = [_attestation(w, "0f" * 32)[0] for _ in range(server.OPEN_RATE_BURST + 1)]
    assert codes.count(200) == server.OPEN_RATE_BURST - 2 and codes[-1] == 429
    # the forwarding bucket is another bucket
    assert w.call()[0] == 200
    now[0] += 5
    assert _attestation(w, "0f" * 32)[0] == 200


def _health(w, headers=None):
    conn = w.connect()
    try:
        conn.request("GET", "/healthz", headers=headers or {})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def test_healthz_needs_no_key_and_is_503_until_the_push(make_world):
    now = [7.0]
    w = make_world(clock=lambda: now[0])
    assert _health(w) == (503, {"status": "not_provisioned", "provisioned": False,
                                "relay_version": server.RELAY_VERSION})
    w.provision()
    assert _health(w) == (200, {"status": "ok", "provisioned": True,
                                "relay_version": server.RELAY_VERSION})
    # strangers share a small bucket; the gateway's own check is never caught in it
    codes = [_health(w)[0] for _ in range(server.OPEN_RATE_BURST + 2)]
    assert codes[-1] == 429
    for _ in range(5):
        assert _health(w, {"x-fugal-node-key": NODE_SECRET})[0] == 200
    assert _health(w, {"x-fugal-node-key": "wrong"})[0] == 429


def test_each_calling_address_has_its_own_bucket_under_a_shared_one():
    now = [0.0]
    buckets = server.PeerBuckets(1.0, 2, 100.0, 5, clock=lambda: now[0], remembered=3)
    assert [buckets.take("a") for _ in range(3)] == [True, True, False]
    assert buckets.take("b") is True, "one caller using its bucket up leaves another's alone"
    assert [buckets.take(p) for p in ("c", "d")] == [True, True]
    assert buckets.take("e") is False, "the shared bucket bounds everyone together"
    now[0] += 10
    assert buckets.take("e") is True
    assert len(buckets._peers) <= 3, "the addresses remembered are bounded"


# --- receipts ------------------------------------------------------------------


def test_a_whole_json_reply_carries_a_receipt_signed_by_the_td_key(world):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    _s, doc, _der = _attestation(world, "0f" * 32)
    status, headers, body = world.call()
    assert status == 200
    signature = base64.b64decode(headers["x-fugal-receipt"])
    payload = base64.b64decode(headers["x-fugal-receipt-payload"])
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(doc["td_pubkey"])).verify(signature, payload)
    receipt = json.loads(payload)
    ts = receipt.pop("ts")
    assert isinstance(ts, int) and ts > 1_700_000_000
    assert receipt == {"request_id": "01JTESTREQUESTID0000000000", "provider": "anthropic",
                       "upstream_host": "api.anthropic.com", "model_echo": "claude-test-1",
                       "input_tokens": 11, "output_tokens": 7}
    assert payload == contract.canonical_json({**receipt, "ts": ts})
    # the body is the upstream's, untouched
    assert json.loads(body)["usage"] == {"input_tokens": 11, "output_tokens": 7}


def test_no_receipt_without_usage_or_without_a_request_id(world):
    async def no_usage(request, body):
        return web.json_response({"model": "claude-test-1", "content": []})

    headers = world.gateway_headers()
    no_id = {k: v for k, v in headers.items() if k != "x-fugal-request-id"}
    status, got, _b = world.call(headers=no_id)
    assert status == 200 and "x-fugal-receipt" not in got
    world.upstream.respond = no_usage
    status, got, body = world.call(headers=headers)
    assert status == 200 and "x-fugal-receipt" not in got
    assert json.loads(body) == {"model": "claude-test-1", "content": []}


def test_a_reply_larger_than_the_receipt_bound_is_still_delivered_whole(world, monkeypatch):
    from fugal_subnet.inference.relay import receipt

    monkeypatch.setattr(receipt, "RECEIPT_MAX_BYTES", 64)
    big = {"model": "claude-test-1", "content": "x" * 5000,
           "usage": {"input_tokens": 1, "output_tokens": 2}}

    async def reply(request, body):
        return web.json_response(big)

    world.upstream.respond = reply
    status, headers, body = world.call()
    assert status == 200 and json.loads(body) == big
    assert "x-fugal-receipt" not in headers


@pytest.mark.parametrize("wire,body,expected", [
    ("openai", {"model": "m", "usage": {"prompt_tokens": 3, "completion_tokens": 4}}, ("m", 3, 4)),
    ("openai", {"model": "m", "usage": {"input_tokens": 3, "output_tokens": 4}}, ("m", 3, 4)),
    ("anthropic", {"model": "m", "usage": {"input_tokens": 5, "output_tokens": 6}}, ("m", 5, 6)),
    ("gemini", {"modelVersion": "g", "usageMetadata": {
        "promptTokenCount": 7, "candidatesTokenCount": 8, "thoughtsTokenCount": 2}}, ("g", 7, 10)),
    ("gemini", {"modelVersion": "g", "usageMetadata": {
        "promptTokenCount": 7, "candidatesTokenCount": 8}}, ("g", 7, 8)),
    ("anthropic", {"model": "m", "usage": {"input_tokens": 5}}, None),
    ("anthropic", {"model": "m", "usage": {"input_tokens": -1, "output_tokens": 6}}, None),
    ("anthropic", {"model": "m", "usage": {"input_tokens": True, "output_tokens": 6}}, None),
    ("anthropic", {"model": "m", "usage": {"input_tokens": 1.5, "output_tokens": 6}}, None),
    ("anthropic", {"usage": {"input_tokens": 5, "output_tokens": 6}}, None),
    ("openai", {"model": "m"}, None),
    ("openai", ["not", "an", "object"], None),
])
def test_usage_is_read_per_wire_shape_or_not_at_all(wire, body, expected):
    from fugal_subnet.inference.relay import receipt

    assert receipt.read_usage(wire, json.dumps(body).encode()) == expected
    assert receipt.read_usage(wire, b"\xff not json") is None


# --- the provisioning port -----------------------------------------------------


def _post(url: str, body) -> tuple[int, dict]:
    import urllib.error
    import urllib.request

    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_the_push_is_sealed_attested_and_accepted_once(make_world):
    from fugal_subnet.inference.relay import keys
    from fugal_subnet.tee.attestation import extract_report_data
    from fugal_subnet.tee.provision import new_nonce, report_data_for

    w = make_world()
    base = w.provision_url
    providers = upstreams.load()

    # plaintext is refused, and so is an envelope for a nonce never attested here
    assert _post(f"{base}/provision", w.payload())[0] == 400
    nonce = new_nonce()
    status, answer = _post(f"{base}/provision/attest", {"nonce": nonce})
    assert status == 200 and answer["kind"] == "mock"
    td_key = bytes.fromhex(answer["pubkey"])
    assert extract_report_data(bytes.fromhex(answer["attestation"])) == \
        report_data_for(nonce, td_key)
    stray = keys.seal(w.payload(), td_key, new_nonce(), providers)
    assert _post(f"{base}/provision", stray) == (400, {"error": "nonce_not_attested"})
    assert _post(f"{base}/provision/attest", {"nonce": "short"})[0] == 400

    # a tampered envelope spends its nonce and provisions nothing
    envelope = keys.seal(w.payload(), td_key, nonce, providers)
    broken = {**envelope, "ct": envelope["ct"][:-2] + ("00" if envelope["ct"][-2:] != "00" else "11")}
    status, answer = _post(f"{base}/provision", broken)
    assert status == 400 and "does not decrypt" in answer["detail"]
    assert _post(f"{base}/provision", envelope)[0] == 400, "the nonce was already spent"
    assert not w.relay.store.ready

    # a good push, once
    nonce = new_nonce()
    _s, answer = _post(f"{base}/provision/attest", {"nonce": nonce})
    envelope = keys.seal(w.payload(), bytes.fromhex(answer["pubkey"]), nonce, providers)
    assert _post(f"{base}/provision", envelope) == (200, {"provisioned": True})
    assert w.relay.store.ready
    # afterwards both paths are closed, so nobody can replace the miner's keys
    assert _post(f"{base}/provision", envelope)[0] == 409
    assert _post(f"{base}/provision/attest", {"nonce": new_nonce()})[0] == 409
    assert w.call()[0] == 200


def test_the_relay_port_does_not_take_a_push(make_world):
    w = make_world()
    status, _h, body = w.call("/provision", headers={"content-type": "application/json"},
                              body=w.payload())
    assert status == 503 and not w.relay.store.ready
    status, _h, body = w.call("/provision/attest", headers={}, body={"nonce": "00" * 32})
    assert status == 503 and b"attestation" not in body
