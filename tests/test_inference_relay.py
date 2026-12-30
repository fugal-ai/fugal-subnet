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

from fugal_subnet.inference.relay import RELAY_VERSION, contract, server, upstreams
from tests import test_inference_relay_support as support
from tests.inference_upstreams_reference import load_reference, reference_upstreams
from tests.test_inference_relay_support import ALICE, ALICE_PUBKEY, NODE_SECRET, PROVIDER_KEYS

# Every relay and every `upstreams.load()` here reads the reference list (all
# the rows the code supports), not the release image's shorter one: see
# tests/inference_upstreams_reference.py.
pytestmark = pytest.mark.usefixtures(reference_upstreams.__name__)

# The fixed hosts. The templated cloud entries (Azure, Foundry, Vertex) have
# their own tests in tests/test_inference_relay_clouds.py.
SHIPPED_HOSTS = {u.host for u in load_reference().values() if u.template is None}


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
        "self", "mock", "rate", "burst", "clock", "resolver", "upstream_ssl", "clock_wall"}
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
    assert {u.host for u in upstreams.load().values() if u.host} == SHIPPED_HOSTS
    assert "evil" not in server.Relay(mock=True).upstreams


# The day-one list, pinned value for value: (class, host, paths, auth, wire,
# forced body fields). Every row is what a miner's keys may reach and the
# label buyers see on its routes, so each change here is made on purpose,
# with docs/INFERENCE_UPSTREAMS.md (sources, status) changed with it.
_OPENAI_CHAT = ("/v1/chat/completions",)
SHIPPED_LIST = {
    # makers, called directly
    "anthropic": ("maker", "api.anthropic.com", ("/v1/messages",), "x-api-key", "anthropic", ()),
    "openai": ("maker", "api.openai.com", _OPENAI_CHAT, "bearer", "openai",
               (("store", "false"),)),
    "google": ("maker", "generativelanguage.googleapis.com", ("/v1beta/models",),
               "x-goog-api-key", "gemini", ()),
    "deepseek": ("maker", "api.deepseek.com", ("/chat/completions",), "bearer", "openai", ()),
    "mistral": ("maker", "api.mistral.ai", _OPENAI_CHAT, "bearer", "openai", ()),
    "xai": ("maker", "api.x.ai", _OPENAI_CHAT, "bearer", "openai", ()),
    "zai": ("maker", "api.z.ai", ("/api/paas/v4/chat/completions",), "bearer", "openai", ()),
    "moonshot": ("maker", "api.moonshot.ai", _OPENAI_CHAT, "bearer", "openai", ()),
    "minimax": ("maker", "api.minimax.io", _OPENAI_CHAT, "bearer", "openai", ()),
    # a cloud platform's model service, one fixed region
    "bedrock": ("cloud", "bedrock-mantle.us-east-1.api.aws", ("/anthropic/v1/messages",),
                "x-api-key", "anthropic", ()),
    # a host that runs models under its own name, without attestation:
    # "DeepInfra runs on our own GPUs in secure US-based data centers"; its
    # customers' own models are refused by model id (REFUSED_PREFIXES)
    "deepinfra": ("host", "api.deepinfra.com", ("/v1/openai/chat/completions",),
                  "bearer", "openai", ()),
    # an attested host (untested; the relay does not check its attestation)
    "tinfoil": ("attested_host", "inference.tinfoil.sh", _OPENAI_CHAT, "bearer", "openai", ()),
    # aggregators: each request goes on to one of many upstreams. RedPill's
    # TEE gateway forwards to upstream providers; NEAR AI's gateway reaches
    # its own TEEs, third parties' TEEs and providers outside any TEE
    "redpill": ("aggregator", "tee.redpill.ai", _OPENAI_CHAT, "bearer", "openai", ()),
    "nearai": ("aggregator", "cloud-api.near.ai", _OPENAI_CHAT, "bearer", "openai", ()),

    # sold on: labelled, and only for buyers who chose them
    "otherreseller": ("reseller", "api.other-reseller.example", _OPENAI_CHAT, "bearer",
                      "openai", ()),
    "cheaperinference": ("reseller", "api.cheaperinference.com", _OPENAI_CHAT, "bearer",
                         "openai", (("zdr", "true"),)),
    # marketplaces: other people's keys, GPUs or endpoints behind one API
    # (Chutes user chutes on independent GPU operators, Engy's open GPU
    # network, SayGM miners' keys)
    "engy": ("marketplace", "api.engy.ai", _OPENAI_CHAT, "bearer", "openai",
             (("provider", '{"zdr":true}'),)),
    "chutes": ("marketplace", "llm.chutes.ai", _OPENAI_CHAT, "bearer", "openai", ()),
    # its operator is not named in its own documentation
    "moonmath": ("marketplace", "zro.moonmath.ai", _OPENAI_CHAT, "bearer", "openai", ()),
    # behind a miner: the miner's own keys and BYOK configuration behind one API
    "openrouter": ("marketplace", "openrouter.ai", ("/api/v1/chat/completions",), "bearer",
                   "openai", ()),
    "saygm": ("marketplace", "api.saygm.com", _OPENAI_CHAT, "bearer", "openai", ()),
    # SayGM's Gemini-shaped API on the same host (one service, disjoint paths:
    # upstreams._same_service_fixed)
    "saygm_gemini": ("marketplace", "api.saygm.com", ("/v1beta/models/",), "bearer", "gemini",
                     ()),
    # an aggregator whose default system prompt is turned off on every call
    "venice": ("aggregator", "api.venice.ai", ("/api/v1/chat/completions",), "bearer", "openai",
               (("venice_parameters", '{"include_venice_system_prompt":false}'),)),
}


# The templated cloud entries, pinned the same way: (class, template kind,
# suffix, regions, paths, auth, wire, token host, token scope, forced body
# fields). Added in v0.10.0 (Azure and Foundry built, reviewed and taken
# out); tests/test_inference_relay_clouds.py holds what a template can and
# cannot make.
_VERTEX_GEMINI_REGIONS = (
    "global", "us", "eu", "us-central1", "us-east1", "us-east4", "us-east5", "us-south1",
    "us-west1", "us-west4", "northamerica-northeast1", "southamerica-east1", "europe-central2",
    "europe-north1", "europe-southwest1", "europe-west1", "europe-west2", "europe-west3",
    "europe-west4", "europe-west6", "europe-west8", "europe-west9", "asia-east1", "asia-east2",
    "asia-northeast1", "asia-northeast3", "asia-south1", "asia-southeast1",
    "australia-southeast1", "me-central1", "me-central2", "me-west1")
_READ_ONLY = "https://www.googleapis.com/auth/cloud-platform.read-only"
CLOUD_LIST = {
    "vertex": ("cloud", "vertex_region", "googleapis.com", _VERTEX_GEMINI_REGIONS,
               ("/v1/projects/{project}/locations/{region}/publishers/google/models/",),
               "google-service-account", "gemini", "oauth2.googleapis.com", _READ_ONLY, ()),
    "vertex_anthropic": ("cloud", "vertex_region", "googleapis.com",
                         ("global", "us", "eu", "us-east5", "europe-west1", "asia-southeast1"),
                         ("/v1/projects/{project}/locations/{region}/publishers/anthropic/"
                          "models/",),
                         "google-service-account", "anthropic", "oauth2.googleapis.com",
                         _READ_ONLY, (("anthropic_version", '"vertex-2023-10-16"'),)),
}


def test_the_shipped_list_is_the_reviewed_one():
    listed = upstreams.load()
    assert {p: (u.cls, u.host, u.paths, u.auth, u.wire, u.force_body)
            for p, u in listed.items() if u.template is None} == SHIPPED_LIST
    assert {p: (u.cls, u.template.kind, u.template.suffix, u.template.regions, u.paths,
                u.auth, u.wire, u.token_host, u.token_scope, u.force_body)
            for p, u in listed.items() if u.template is not None} == CLOUD_LIST
    assert all(u.host == "" for u in listed.values() if u.template is not None)


def test_the_class_list_is_the_schemas_and_the_gateways():
    """Seven classes, in the order the schema and the gateway use. The gateway
    serves a "Direct only" buyer from the first five and a "Best price" buyer
    from all seven, so a class is a label buyers act on."""
    schema = contract.load_schema("upstreams")
    enum = schema["properties"]["upstreams"]["items"]["properties"]["class"]["enum"]
    assert tuple(enum) == upstreams.CLASSES == (
        "maker", "cloud", "host", "attested_host", "aggregator", "reseller", "marketplace")
    assert {u.cls for u in upstreams.load().values()} == set(upstreams.CLASSES)


def test_every_shipped_host_is_one_fixed_name_of_its_own():
    """No wildcard, no per-account or per-customer name, no host shared by two
    providers: a key pushed for one provider can reach only that provider's
    one host. The one sharing is one service's two APIs (SayGM's Chat
    Completions and generateContent): same class and auth, disjoint paths."""
    listed = {p: u for p, u in upstreams.load().items() if u.template is None}
    by_host: dict[str, list[str]] = {}
    for p, u in listed.items():
        by_host.setdefault(u.host, []).append(p)
    assert {h: ps for h, ps in by_host.items() if len(ps) > 1} == {
        "api.saygm.com": ["saygm", "saygm_gemini"]}
    assert upstreams._same_service_fixed(listed["saygm"], listed["saygm_gemini"])
    for u in listed.values():
        assert "*" not in u.host and "{" not in u.host, u.host
        # per-customer cloud endpoints (a resource, project or deployment in
        # the host name) cannot be fixed entries: they are templated ones,
        # tested in tests/test_inference_relay_clouds.py; the one fixed cloud
        # entry is a fixed regional service name
        assert not any(part in u.host for part in ("azure", "cognitiveservices", "aiplatform",
                                                   "amazonaws")), u.host
        assert upstreams._HOST.fullmatch(u.host)
    assert [u.host for u in listed.values() if u.cls == "cloud"] == \
        ["bedrock-mantle.us-east-1.api.aws"]


def test_the_retention_flags_the_providers_document_are_forced():
    """Engy restricts a request to zero-retention workers only with
    provider.zdr; Cheaper Inference retains content unless zdr is true. Both
    are forced on every request through the relay."""
    listed = upstreams.load()
    assert listed["engy"].force_body == (("provider", '{"zdr":true}'),)
    assert listed["cheaperinference"].force_body == (("zdr", "true"),)
    # Vertex's Anthropic entry forces the API version Vertex requires in the
    # body (not a retention flag; tests/test_inference_relay_clouds.py).
    assert [p for p, u in listed.items() if u.force_body] == [
        "openai", "vertex_anthropic", "engy", "cheaperinference", "venice"]
    # Venice's default system prompt is off on every call, the whole object
    # forced (a caller's own venice_parameters must be exactly it)
    assert listed["venice"].force_body == (
        ("venice_parameters", '{"include_venice_system_prompt":false}'),)
    # documented per-request no-store / no-collection switches
    assert listed["openai"].force_body == (("store", "false"),)
    # one key inside OpenRouter's routing object, its documented siblings kept
    assert [p for p, u in listed.items() if u.force_nested] == ["openrouter"]
    assert listed["openrouter"].force_nested == (("provider", "data_collection", '"deny"'),)
    # `only` and `ignore` are not allowed: with them the account could choose
    # where a public model id runs
    assert listed["openrouter"].force_siblings == (("provider", frozenset({
        "order", "allow_fallbacks", "require_parameters", "zdr", "enforce_distillable_text",
        "quantizations", "sort", "preferred_min_throughput", "preferred_max_latency",
        "max_price"})),)


def test_a_host_under_two_providers_does_not_load():
    row = {"class": "maker", "host": "api.example.com", "paths": ["/v1/x"], "auth": "bearer",
           "wire": "openai"}
    doc = {"schema": "fugal.inference.upstreams/1",
           "upstreams": [{**row, "provider": "a"}, {**row, "provider": "b"}]}
    with pytest.raises(upstreams.UpstreamListError):
        upstreams.parse(json.dumps(doc))


@pytest.mark.parametrize("bad", [
    {"host": "https://api.example.com"}, {"host": "api.example.com:8443"},
    {"host": "api.example.com/v1"}, {"host": "10.0.0.1"}, {"host": "localhost"},
    {"host": "API.example.com"}, {"host": "user@api.example.com"}, {"host": ""},
    {"paths": ["/v1/../x"]}, {"paths": ["/v1/%2e"]}, {"paths": ["v1"]},
    {"auth": "query"}, {"wire": "custom"}, {"extra": 1},
    {"class": "miner"}, {"class": "Maker"}, {"class": "direct"},
    {"force_body": {}}, {"force_body": [1]}, {"force_body": {"model": "other"}},
    {"force_body": {"stream": True}}, {"force_body": {"Zdr": True}},
    {"force_body": {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}},
    {"force_body": {"zdr": "x" * 600}}, {"force_body": {"zdr": float("nan")}},
    {"wire": "gemini", "force_body": {"zdr": True}},
    {"force_body": {"a.b.c": 1}}, {"force_body": {"a.": 1}}, {"force_body": {".b": 1}},
    {"force_body": {"Provider.x": 1}}, {"force_body": {"model.x": 1}},
    {"force_body": {"provider": {}, "provider.x": 1}},
    {"force_body_siblings": {"provider": ["order"]}},
    {"force_body": {"provider.x": 1}, "force_body_siblings": {"other": ["order"]}},
    {"force_body": {"provider.x": 1}, "force_body_siblings": {"provider": ["x"]}},
    {"force_body": {"provider.x": 1}, "force_body_siblings": {"provider": []}},
    {"force_body": {"provider.x": 1}, "force_body_siblings": {"provider": ["Order"]}},
    {"force_body": {"provider.x": 1}, "force_body_siblings": {"provider": ["a", "a"]}},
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
    # each row also carries the relay's live provider-side logging state
    assert [{k: v for k, v in r.items() if k != "logging"} for r in doc["providers"]] == \
        world.record["providers"]
    assert {r["logging"]["state"] for r in doc["providers"]} == {"not_verifiable"}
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
    import hashlib

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from fugal_subnet.inference.relay import receipt as receipts

    _s, doc, _der = _attestation(world, "0f" * 32)
    status, headers, body = world.call()
    assert status == 200
    signature = base64.b64decode(headers["x-fugal-receipt"])
    payload = base64.b64decode(headers["x-fugal-receipt-payload"])
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(doc["td_pubkey"])).verify(
        signature, b"fugal-inference-receipt/2\n" + payload)
    receipt = json.loads(payload)
    ts = receipt.pop("ts")
    assert isinstance(ts, int) and ts > 1_700_000_000
    assert receipt == {
        "schema": "fugal.inference.receipt/2", "relay_version": RELAY_VERSION,
        "hotkey": support.ALICE, "td_pubkey": doc["td_pubkey"], "epoch_index": 27050,
        "request_id": "01JTESTREQUESTID0000000000", "provider": "anthropic",
        "upstream_host": "api.anthropic.com", "model_requested": "claude-test-1",
        "model_echo": "claude-test-1", "streamed": False, "status": 200,
        "input_tokens": 11, "output_tokens": 7,
        "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
        "body_sha256": hashlib.sha256(body).hexdigest(), "body_bytes": len(body)}
    assert set(receipt) | {"ts"} == set(receipts.FIELDS)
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
    for epoch in (None, "", "-1", "+5", "1.0", "x", "1" * 17):
        bad = {k: v for k, v in headers.items() if k != "x-fugal-epoch"}
        if epoch is not None:
            bad["x-fugal-epoch"] = epoch
        status, got, _b = world.call(headers=bad)
        assert status == 200 and "x-fugal-receipt" not in got, epoch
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
    ("openai", {"model": "m", "usage": {"prompt_tokens": 3, "completion_tokens": 4}}, ("m", 3, 4, 0, 0)),
    ("openai", {"model": "m", "usage": {"input_tokens": 3, "output_tokens": 4}}, ("m", 3, 4, 0, 0)),
    ("anthropic", {"model": "m", "usage": {"input_tokens": 5, "output_tokens": 6}}, ("m", 5, 6, 0, 0)),
    ("gemini", {"modelVersion": "g", "usageMetadata": {
        "promptTokenCount": 7, "candidatesTokenCount": 8, "thoughtsTokenCount": 2}}, ("g", 7, 10, 0, 0)),
    ("gemini", {"modelVersion": "g", "usageMetadata": {
        "promptTokenCount": 7, "candidatesTokenCount": 8}}, ("g", 7, 8, 0, 0)),
    # Anthropic reports cached input outside input_tokens: it is added, and
    # each cache count is also reported on its own (read, then creation)
    ("anthropic", {"model": "m", "usage": {"input_tokens": 5, "output_tokens": 6,
                                           "cache_creation_input_tokens": 100,
                                           "cache_read_input_tokens": 1000}},
     ("m", 1105, 6, 1000, 100)),
    ("anthropic", {"model": "m", "usage": {"input_tokens": 5, "output_tokens": 6,
                                           "cache_read_input_tokens": -1}}, None),
    # Gemini's tool-use prompt tokens are billed input
    ("gemini", {"modelVersion": "g", "usageMetadata": {
        "promptTokenCount": 7, "candidatesTokenCount": 8, "toolUsePromptTokenCount": 30,
        "cachedContentTokenCount": 5}}, ("g", 37, 8, 5, 0)),
    # OpenAI's cached tokens are inside prompt_tokens: not added again, and
    # reported as the part of the input read from the cache
    ("openai", {"model": "m", "usage": {"prompt_tokens": 3, "completion_tokens": 4,
                                        "prompt_tokens_details": {"cached_tokens": 2}}},
     ("m", 3, 4, 2, 0)),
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


# --- every shipped upstream, end to end -------------------------------------------

# One test key per shipped provider. None of them is anyone's key.
ALL_KEYS = {p: [f"TESTKEY-{p}-0001"] for p in SHIPPED_LIST}


def _all_world(make_world):
    # a bucket large enough for every case below
    w = make_world(rate=1000.0, burst=1000)
    w.provision(w.payload(provider_keys={p: list(k) for p, k in ALL_KEYS.items()}))
    return w


# DeepInfra serves only ids under its public organisations.
_TEST_MODEL = {"deepinfra": "Qwen/m-test"}


def _headers_for(provider: str, model: str | None = None, key_of: str | None = None) -> dict:
    model = model or _TEST_MODEL.get(provider, "m-test")
    return {"x-fugal-node-key": NODE_SECRET, "x-fugal-provider": provider,
            "x-fugal-slot": contract.slot_id(bytes.fromhex(NODE_SECRET),
                                             ALL_KEYS[key_of or provider][0]),
            "x-fugal-upstream-model": model, "x-fugal-request-id": "01JTESTREQUESTID0000000000",
            "x-fugal-epoch": support.EPOCH, "content-type": "application/json",
            "anthropic-version": "2023-06-01"}


def _call_for(provider: str) -> tuple[str, dict]:
    u = upstreams.load()[provider]
    if u.wire == "gemini":
        return "/v1beta/models/m-test:generateContent", {"contents": []}
    return u.paths[0], {"model": _TEST_MODEL.get(provider, "m-test"), "max_tokens": 5,
                        "messages": []}


@pytest.mark.parametrize("provider", sorted(SHIPPED_LIST))
def test_each_upstream_gets_its_own_key_at_its_own_host_and_nowhere_else(make_world, provider):
    w = _all_world(make_world)
    u = upstreams.load()[provider]
    target, body = _call_for(provider)
    status, _h, _b = w.call(target, headers=_headers_for(provider), body=body)
    assert status == 200
    assert w.resolver.asked == [u.host]
    got = w.upstream.headers_of()
    assert got["host"] == u.host
    name, value = u.auth_header(ALL_KEYS[provider][0])
    assert got[name] == value
    for other in {"authorization", "x-api-key", "x-goog-api-key"} - {name}:
        assert other not in got
    assert not [k for k in got if k.startswith("x-fugal-")]
    sent = json.loads(w.upstream.calls[-1]["body"])
    for field, text in u.force_body:
        assert json.dumps(sent[field], sort_keys=True, separators=(",", ":")) == text
    # another provider's slot never unlocks this provider's host
    other = "openai" if provider != "openai" else "anthropic"
    status, _h, answer = w.call(target, headers=_headers_for(provider, key_of=other), body=body)
    assert (status, _error(answer)) == (421, "unknown_slot")
    assert len(w.upstream.calls) == 1


def test_no_shipped_prefix_lets_a_path_step_outside_it(make_world):
    w = _all_world(make_world)
    for provider, u in upstreams.load().items():
        if u.wire == "gemini" or u.template is not None:
            continue    # their path rules have their own tests
        prefix = u.paths[0]
        parent = prefix.rsplit("/", 1)[0] or "/"
        for target in (prefix + "x", parent, parent + "/other", "/v1/responses",
                       prefix + "/../../admin", prefix + "/%2e%2e/admin",
                       "//evil.example" + prefix, prefix + "?host=evil.example"):
            status, _h, answer = w.call(target, headers=_headers_for(provider),
                                        body={"model": "m-test", "messages": []})
            assert status in (400, 403), (provider, target)
            assert _error(answer) in ("path_not_allowed", "bad_path", "bad_query")
    assert w.upstream.calls == []
    assert set(w.resolver.asked) <= SHIPPED_HOSTS


# --- forced body fields -----------------------------------------------------------


def test_a_forced_field_is_added_and_the_rest_goes_on_byte_for_byte(make_world):
    w = _all_world(make_world)
    raw = b'  {"model" : "m-test",\n "messages":[{"role":"user","content":"caf\\u00e9"}]}'
    assert w.call("/v1/chat/completions", headers=_headers_for("engy"), body=raw)[0] == 200
    assert w.upstream.calls[-1]["body"] == \
        b'  {"provider":{"zdr":true},"model" : "m-test",\n "messages":[{"role":"user",' \
        b'"content":"caf\\u00e9"}]}'
    raw = b'{"model":"m-test","messages":[]}'
    assert w.call("/v1/chat/completions", headers=_headers_for("cheaperinference"),
                  body=raw)[0] == 200
    assert w.upstream.calls[-1]["body"] == b'{"zdr":true,"model":"m-test","messages":[]}'
    # a request that already carries the value goes on untouched
    raw = b'{"model":"m-test","zdr": true,"messages":[]}'
    assert w.call("/v1/chat/completions", headers=_headers_for("cheaperinference"),
                  body=raw)[0] == 200
    assert w.upstream.calls[-1]["body"] == raw
    raw = b'{"model":"m-test","provider":{ "zdr" : true }}'
    assert w.call("/v1/chat/completions", headers=_headers_for("engy"), body=raw)[0] == 200
    assert w.upstream.calls[-1]["body"] == raw
    # an upstream with no forced field gets the body exactly as it arrived
    raw = b'{"model":"m-test","zdr":false}'
    assert w.call("/v1/chat/completions", headers=_headers_for("xai"), body=raw)[0] == 200
    assert w.upstream.calls[-1]["body"] == raw


def test_a_request_that_sets_a_forced_field_otherwise_is_refused(make_world):
    w = _all_world(make_world)
    before = len(w.upstream.calls)
    for provider, raw in [
        ("cheaperinference", b'{"model":"m-test","zdr":false}'),
        ("cheaperinference", b'{"model":"m-test","zdr":1}'),
        ("cheaperinference", b'{"model":"m-test","zdr":"true"}'),
        ("cheaperinference", b'{"model":"m-test","zdr":null}'),
        ("engy", b'{"model":"m-test","provider":{"zdr":false}}'),
        ("engy", b'{"model":"m-test","provider":{"zdr":true,"order":["any"]}}'),
        ("engy", b'{"model":"m-test","provider":{}}'),
        ("engy", b'{"model":"m-test","provider":true}'),
    ]:
        status, _h, answer = w.call("/v1/chat/completions", headers=_headers_for(provider),
                                    body=raw)
        assert (status, _error(answer)) == (400, "forced_field"), raw
    for provider, raw in [
        ("engy", b'{"model":"m-test","provider":{"zdr":true},"provider":{"zdr":false}}'),
        ("engy", '﻿{"model":"m-test"}'.encode("utf-8")),
        ("engy", '{"model":"m-test"}'.encode("utf-16")),
    ]:
        status, _h, answer = w.call("/v1/chat/completions", headers=_headers_for(provider),
                                    body=raw)
        assert (status, _error(answer)) == (400, "bad_body"), raw
    assert len(w.upstream.calls) == before


def test_forcing_an_empty_object_and_reading_it_back():
    engy = upstreams.load()["engy"]
    assert upstreams.apply_forced_body(engy, b"{ }", {}) == b'{"provider":{"zdr":true} }'
    plain = upstreams.load()["xai"]
    assert upstreams.apply_forced_body(plain, b"{}", {}) == b"{}"


# --- names under another case, and customers' own models ---------------------------


def test_a_forced_field_under_another_case_is_refused(make_world):
    """An upstream that reads field names without regard to case would take a
    "ZDR": false sent next to the forced "zdr": true. Any top-level name that
    is a forced one only when case (or width) is ignored is refused, and so
    are two top-level names that differ only in case."""
    w = _all_world(make_world)
    before = len(w.upstream.calls)
    for provider, raw, code in [
        ("cheaperinference", b'{"model":"m-test","ZDR":false}', "forced_field"),
        ("cheaperinference", b'{"model":"m-test","Zdr":true}', "forced_field"),
        ("cheaperinference", b'{"model":"m-test","zdr":true,"ZDR":false}', "bad_body"),
        ("cheaperinference", '{"model":"m-test","ｚｄｒ":false}'.encode(),
         "forced_field"),
        ("cheaperinference", b'{"model":"m-test","\\u005aDR":false}', "forced_field"),
        ("engy", b'{"model":"m-test","Provider":{"zdr":false}}', "forced_field"),
        ("engy", b'{"model":"m-test","provider":{"zdr":true,"ZDR":false}}', "forced_field"),
        ("openai", b'{"model":"m-test","STORE":true}', "forced_field"),
        ("openai", b'{"model":"m-test","Model":"other"}', "bad_body"),
        ("openrouter", b'{"model":"m-test","PROVIDER":{"data_collection":"allow"}}',
         "forced_field"),
    ]:
        status, _h, answer = w.call(_call_for(provider)[0], headers=_headers_for(provider),
                                    body=raw)
        assert (status, _error(answer)) == (400, code), raw
    assert len(w.upstream.calls) == before
    # the reviewer's example, at the function: never spliced into a body
    cheaper = upstreams.load()["cheaperinference"]
    raw = b'{"model":"m","ZDR":false}'
    with pytest.raises(upstreams.Refused) as e:
        upstreams.apply_forced_body(cheaper, raw, upstreams.check_model(
            cheaper, "/v1/chat/completions", raw, "m"))
    assert e.value.code == "forced_field"


def test_the_documented_no_store_switches_are_forced(make_world):
    w = _all_world(make_world)
    assert w.call("/v1/chat/completions", headers=_headers_for("openai"),
                  body=b'{"model":"m-test"}')[0] == 200
    assert w.upstream.calls[-1]["body"] == b'{"store":false,"model":"m-test"}'
    status, _h, answer = w.call("/v1/chat/completions", headers=_headers_for("openai"),
                                body=b'{"model":"m-test","store":true}')
    assert (status, _error(answer)) == (400, "forced_field")
    assert w.call("/api/v1/chat/completions", headers=_headers_for("openrouter"),
                  body=b'{"model":"m-test"}')[0] == 200
    assert w.upstream.calls[-1]["body"] == \
        b'{"provider":{"data_collection":"deny"},"model":"m-test"}'


REFUSED_PREFIXES = {
    "openai": ("ft:",),           # fine-tuned models: ft:<base>:<org>::<id>
    "mistral": ("ft:",),          # fine-tuned models: ft:<base>:...
    "bedrock": ("arn:",),         # imported, custom, provisioned models, app profiles
    # a customer's own deployment; Anthropic and Gemini models, which DeepInfra
    # forwards to those companies' endpoints rather than running itself
    "deepinfra": ("deploy_id:", "anthropic/", "google/gemini"),
}


def test_the_refused_model_shapes_are_the_reviewed_ones():
    assert {p: u.refused_model_prefixes for p, u in upstreams.load().items()
            if u.refused_model_prefixes} == REFUSED_PREFIXES


@pytest.mark.parametrize("provider,model", [
    ("openai", "ft:gpt-4.1-nano-2025-04-14:openai::BTz2REMH"),
    ("openai", "FT:gpt-4o-mini:org::abc"),
    ("mistral", "ft:open-mistral-7b:587a6b29:20240514:7e773925"),
    ("bedrock", "arn:aws:bedrock:us-east-1:123456789012:imported-model/abc123"),
    ("bedrock", "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/x"),
    ("bedrock", "ARN:aws:bedrock:us-east-1:123456789012:provisioned-model/x"),
    ("deepinfra", "deploy_id:abc123"),
    ("deepinfra", "anthropic/claude-4-sonnet"),
    ("deepinfra", "google/gemini-2.5-pro"),
])
def test_a_model_the_provider_documents_as_a_customers_own_is_refused(make_world, provider,
                                                                     model):
    w = _all_world(make_world)
    target, body = _call_for(provider)
    status, _h, answer = w.call(target, headers=_headers_for(provider, model=model),
                                body={**body, "model": model})
    assert (status, _error(answer)) == (400, "model_not_public")
    assert w.upstream.calls == []


@pytest.mark.parametrize("provider,model", [
    ("openai", "gpt-4o-2024-08-06"), ("bedrock", "us.anthropic.claude-sonnet-4-5"),
    ("deepinfra", "meta-llama/Llama-3.3-70B-Instruct"), ("mistral", "mistral-large-latest"),
    ("deepinfra", "google/gemma-3-27b-it"),
])
def test_public_model_ids_still_pass(make_world, provider, model):
    w = _all_world(make_world)
    target, body = _call_for(provider)
    status, _h, _a = w.call(target, headers=_headers_for(provider, model=model),
                            body={**body, "model": model})
    assert status == 200


# --- a forced key inside an object (OpenRouter's provider.data_collection) ---------


def _openrouter(w, raw: bytes):
    return w.call("/api/v1/chat/completions", headers=_headers_for("openrouter"), body=raw)


def test_a_nested_forced_key_is_added_when_absent_and_siblings_are_kept(make_world):
    w = _all_world(make_world)
    for raw, sent in [
        # no provider object: one is added with the forced key
        (b'{"model":"m-test"}', b'{"provider":{"data_collection":"deny"},"model":"m-test"}'),
        # a provider object without it: the key is added first, siblings untouched
        (b'{"model":"m-test","provider":{"order":["deepinfra","together"],'
         b'"allow_fallbacks":false}}',
         b'{"model":"m-test","provider":{"data_collection":"deny","order":["deepinfra",'
         b'"together"],"allow_fallbacks":false}}'),
        (b'{"provider" : { } , "model":"m-test"}',
         b'{"provider" : {"data_collection":"deny" } , "model":"m-test"}'),
        (b'{"model":"m-test","provider":{"sort":{"by":"price","partition":"x}"},'
         b'"max_price":{"prompt":1.5e-6}}}',
         b'{"model":"m-test","provider":{"data_collection":"deny","sort":{"by":"price",'
         b'"partition":"x}"},"max_price":{"prompt":1.5e-6}}}'),
        (b'{"pro\\u0076ider":{"order":["a"]},"model":"m-test"}',
         b'{"pro\\u0076ider":{"data_collection":"deny","order":["a"]},"model":"m-test"}'),
    ]:
        status, _h, _b = _openrouter(w, raw)
        assert status == 200, raw
        assert w.upstream.calls[-1]["body"] == sent
    # already there with the forced value: sent exactly as it arrived
    raw = b'{"model":"m-test","provider":{"order":["a"],"data_collection": "deny"}}'
    assert _openrouter(w, raw)[0] == 200 and w.upstream.calls[-1]["body"] == raw


@pytest.mark.parametrize("raw,code", [
    (b'{"model":"m-test","provider":{"data_collection":"allow"}}', "forced_field"),
    (b'{"model":"m-test","provider":{"data_collection":null}}', "forced_field"),
    (b'{"model":"m-test","provider":{"data_collection":["deny"]}}', "forced_field"),
    (b'{"model":"m-test","provider":"deny"}', "forced_field"),
    (b'{"model":"m-test","provider":null}', "forced_field"),
    # another case, at either level
    (b'{"model":"m-test","Provider":{"order":["a"]}}', "forced_field"),
    (b'{"model":"m-test","provider":{"Data_Collection":"allow"}}', "forced_field"),
    (b'{"model":"m-test","provider":{"DATA_COLLECTION":"deny"}}', "forced_field"),
    ('{"model":"m-test","provider":{"ｄata_collection":"allow"}}'.encode(), "forced_field"),
    # duplicates, exact or by case, at either level
    (b'{"model":"m-test","provider":{},"PROVIDER":{}}', "bad_body"),
    (b'{"model":"m-test","provider":{},"provider":{}}', "bad_body"),
    (b'{"model":"m-test","provider":{"data_collection":"deny","data_collection":"allow"}}',
     "bad_body"),
    (b'{"model":"m-test","provider":{"order":["a"],"Order":["b"]}}', "bad_body"),
    # a sibling the list does not name
    (b'{"model":"m-test","provider":{"collect_everything":true}}', "forced_field"),
])
def test_a_nested_forced_key_set_otherwise_or_under_another_case_is_refused(make_world, raw,
                                                                           code):
    w = _all_world(make_world)
    status, _h, answer = _openrouter(w, raw)
    assert (status, _error(answer)) == (400, code)
    assert w.upstream.calls == []


def test_the_member_walker_finds_every_value_where_json_does():
    import random

    rng = random.Random(11)

    def value(depth):
        kind = rng.choice(["s", "n", "b", "o", "a"] if depth < 3 else ["s", "n", "b"])
        if kind == "s":
            return rng.choice(["", "x", "}", "{", "\\", '"', "a,b", "café", "]"])
        if kind == "n":
            return rng.choice([0, -1, 2.5, 1e-9, 10**12])
        if kind == "b":
            return rng.choice([True, False, None])
        if kind == "o":
            return {f"k{i}": value(depth + 1) for i in range(rng.randint(0, 3))}
        return [value(depth + 1) for _ in range(rng.randint(0, 3))]

    for _ in range(300):
        doc = {f"m{i}": value(0) for i in range(rng.randint(1, 5))}
        sep = rng.choice([(",", ":"), (", ", " : "), (" ,\n", ":\t")])
        text = json.dumps(doc, separators=sep, ensure_ascii=rng.choice([True, False]))
        raw = (" " * rng.randint(0, 2) + text).encode()
        offsets = upstreams._member_offsets(raw, raw.index(b"{"))
        assert set(offsets) == set(doc)
        for name, at in offsets.items():
            parsed, _end = json.JSONDecoder().raw_decode(raw.decode(), len(raw[:at].decode()))
            assert parsed == doc[name]


# --- reasoning settings -------------------------------------------------------------

_EFFORT7 = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
# Each entry's documented reasoning fields (docs/INFERENCE_UPSTREAMS.md,
# "Reasoning settings"). An entry absent here cannot carry a reasoning setting.
REASONING = {
    "anthropic": {"thinking.type", "thinking.budget_tokens", "output_config.effort"},
    "bedrock": {"thinking.type", "thinking.budget_tokens", "output_config.effort"},
    "vertex_anthropic": {"thinking.type", "thinking.budget_tokens"},
    "openai": {"reasoning_effort"},
    "google": {"generationConfig.thinkingConfig.thinkingLevel",
               "generationConfig.thinkingConfig.thinkingBudget",
               "generationConfig.thinkingConfig.includeThoughts"},
    "vertex": {"generationConfig.thinkingConfig.thinkingLevel",
               "generationConfig.thinkingConfig.thinkingBudget",
               "generationConfig.thinkingConfig.includeThoughts"},
    "deepseek": {"thinking.type", "reasoning_effort"},
    "mistral": {"reasoning_effort"}, "xai": {"reasoning_effort"},
    "zai": {"thinking.type", "thinking.clear_thinking"},
    "moonshot": {"reasoning_effort"}, "minimax": {"reasoning_effort"},
    "deepinfra": {"reasoning_effort", "reasoning.effort", "reasoning.enabled"},
    "engy": {"reasoning_effort", "reasoning.effort"},
    "redpill": {"reasoning_effort", "reasoning.effort", "reasoning.max_tokens",
                "reasoning.exclude"},
    "tinfoil": {"reasoning_effort"},
    "openrouter": {"reasoning.effort", "reasoning.max_tokens", "reasoning.exclude",
                   "reasoning.enabled"},
    "cheaperinference": {"reasoning_effort", "reasoning.effort", "reasoning.max_tokens"},
    # relay 2.1 (image 4): SayGM and Venice take the flat field (live probe
    # 2026-12-29: an unlisted value is a 400 at both; SayGM refuses the nested
    # `reasoning` object); SayGM's generateContent takes Gemini's own fields
    "saygm": {"reasoning_effort"}, "venice": {"reasoning_effort"},
    "saygm_gemini": {"generationConfig.thinkingConfig.thinkingLevel",
                     "generationConfig.thinkingConfig.thinkingBudget",
                     "generationConfig.thinkingConfig.includeThoughts"},
}
CANNOT_CARRY_REASONING = {"chutes", "moonmath", "nearai", "otherreseller"}


def test_the_reasoning_allowlists_are_the_reviewed_ones():
    listed = upstreams.load()
    assert {p: {".".join(path) for path, _ in u.reasoning} for p, u in listed.items()
            if u.reasoning} == REASONING
    assert {p for p, u in listed.items() if not u.reasoning} == CANNOT_CARRY_REASONING
    allowed = {p: dict(u.reasoning) for p, u in listed.items()}
    assert allowed["openai"][("reasoning_effort",)] == frozenset(json.dumps(v) for v in _EFFORT7)
    assert allowed["anthropic"][("thinking", "budget_tokens")] == (1024, 128000)
    # each maker's documented set (read 2026-11-29): OpenAI's reference lists
    # all seven ("Not all reasoning models support every value"); Mistral's
    # union over its models; MiniMax low to max
    values = {p: {json.loads(v) for v in dict(u.reasoning).get(("reasoning_effort",), ())}
              for p, u in listed.items()}
    assert values["mistral"] == {"none", "low", "medium", "high", "max"}
    assert values["minimax"] == {"low", "medium", "high", "xhigh", "max"}
    assert values["xai"] == {"none", "low", "medium", "high", "xhigh"}
    assert values["deepseek"] == {"none", "low", "high", "max"}
    assert values["moonshot"] == {"low", "high", "max"}
    assert values["saygm"] == values["venice"] == set(_EFFORT7)
    assert dict(allowed["saygm_gemini"]) == dict(allowed["google"])
    assert allowed["openrouter"][("reasoning", "effort")] == \
        frozenset(json.dumps(v) for v in _EFFORT7)


def _gemini_call(body: bytes):
    return "/v1beta/models/m-test:generateContent", body


@pytest.mark.parametrize("provider,raw", [
    ("openai", b'{"model":"m-test","store":false,"reasoning_effort":"high",'
               b'"max_completion_tokens":100}'),
    ("openai", b'{"store":false,"model":"m-test","reasoning_effort": "none"}'),
    ("anthropic", b'{"model":"m-test","max_tokens":4096,'
                  b'"thinking":{"type":"enabled","budget_tokens":2048}}'),
    ("anthropic", b'{"model":"m-test","max_tokens":4096,"thinking":{"type":"adaptive"},'
                  b'"output_config":{"effort":"max","format":{"type":"json_schema"}}}'),
    ("bedrock", b'{"model":"m-test","max_tokens":4096,"output_config":{"effort":"low"}}'),
    ("google", b'{"contents":[],"generationConfig":{"maxOutputTokens":512,'
               b'"thinkingConfig":{"thinkingLevel":"HIGH","includeThoughts":false}}}'),
    ("google", b'{"contents":[],"generationConfig":{"thinkingConfig":{"thinkingBudget":-1}}}'),
    ("deepseek", b'{"model":"m-test","thinking":{"type":"disabled"}}'),
    ("zai", b'{"model":"m-test","thinking":{"type":"enabled","clear_thinking":false}}'),
    ("xai", b'{"model":"m-test","reasoning_effort":"xhigh"}'),
    ("moonshot", b'{"model":"m-test","reasoning_effort":"max"}'),
    ("redpill", b'{"model":"m-test","reasoning":{"max_tokens":8192,"exclude":true}}'),
    ("deepinfra", b'{"model":"Qwen/m-test","reasoning":{"enabled":true}}'),
    # relay 2.1: a router pick's effort reaches SayGM and Venice in their own
    # flat field (Venice's forced object already set, so nothing is added)
    ("saygm", b'{"model":"m-test","max_tokens":131072,"reasoning_effort":"low"}'),
    ("saygm", b'{"model":"m-test","reasoning_effort":"max"}'),
    ("venice", b'{"venice_parameters":{"include_venice_system_prompt":false},'
               b'"model":"m-test","max_tokens":128000,"reasoning_effort":"medium"}'),
    ("saygm_gemini", b'{"contents":[],"generationConfig":{"maxOutputTokens":512,'
                     b'"thinkingConfig":{"thinkingLevel":"LOW"}}}'),
    ("saygm_gemini", b'{"contents":[],"generationConfig":{"thinkingConfig":'
                     b'{"thinkingBudget":-1,"includeThoughts":false}}}'),
])
def test_an_allowlisted_reasoning_field_goes_on_byte_for_byte(make_world, provider, raw):
    w = _all_world(make_world)
    target = "/v1beta/models/m-test:generateContent" if provider == "google" else \
        _call_for(provider)[0]
    status, _h, answer = w.call(target, headers=_headers_for(provider), body=raw)
    assert status == 200, answer
    assert w.upstream.calls[-1]["body"] == raw


def test_reasoning_and_forced_fields_go_together(make_world):
    w = _all_world(make_world)
    raw = b'{"model":"m-test","reasoning_effort":"high"}'
    assert w.call("/v1/chat/completions", headers=_headers_for("engy"), body=raw)[0] == 200
    assert w.upstream.calls[-1]["body"] == \
        b'{"provider":{"zdr":true},"model":"m-test","reasoning_effort":"high"}'
    # a router pick through OpenRouter: its effort, its provider pin and its
    # budget go on as sent; only the forced key is added inside `provider`
    raw = (b'{"model":"m-test","max_tokens":128000,"reasoning":{"effort":"xhigh"},'
           b'"provider":{"order":["openai"],"allow_fallbacks":false}}')
    assert w.call("/api/v1/chat/completions", headers=_headers_for("openrouter"),
                  body=raw)[0] == 200
    assert w.upstream.calls[-1]["body"] == (
        b'{"model":"m-test","max_tokens":128000,"reasoning":{"effort":"xhigh"},'
        b'"provider":{"data_collection":"deny","order":["openai"],"allow_fallbacks":false}}')
    raw = b'{"model":"m-test","store":false,"reasoning_effort":"low"}'
    assert w.call("/v1/chat/completions", headers=_headers_for("openai"), body=raw)[0] == 200
    assert w.upstream.calls[-1]["body"] == raw


@pytest.mark.parametrize("provider,raw,code", [
    # values outside the documented set or range
    ("openai", b'{"model":"m-test","reasoning_effort":"ultra"}', "reasoning_not_allowed"),
    ("openai", b'{"model":"m-test","reasoning_effort":"HIGH"}', "reasoning_not_allowed"),
    ("openai", b'{"model":"m-test","reasoning_effort":3}', "reasoning_not_allowed"),
    ("openai", b'{"model":"m-test","reasoning_effort":null}', "reasoning_not_allowed"),
    ("openai", b'{"model":"m-test","reasoning_effort":["high"]}', "reasoning_not_allowed"),
    ("xai", b'{"model":"m-test","reasoning_effort":"max"}', "reasoning_not_allowed"),
    ("anthropic", b'{"model":"m-test","thinking":{"type":"enabled","budget_tokens":512}}',
     "reasoning_not_allowed"),
    ("anthropic", b'{"model":"m-test","thinking":{"type":"enabled","budget_tokens":true}}',
     "reasoning_not_allowed"),
    ("anthropic", b'{"model":"m-test","thinking":{"type":"enabled",'
                  b'"budget_tokens":1000000000}}', "reasoning_not_allowed"),
    ("anthropic", b'{"model":"m-test","thinking":{"type":"on"}}', "reasoning_not_allowed"),
    ("openrouter", b'{"model":"m-test","reasoning":{"max_tokens":0}}', "reasoning_not_allowed"),
    # reasoning fields an entry does not document
    ("openai", b'{"model":"m-test","reasoning":{"effort":"high"}}', "reasoning_not_allowed"),
    ("openai", b'{"model":"m-test","thinking":{"type":"enabled"}}', "reasoning_not_allowed"),
    ("anthropic", b'{"model":"m-test","thinking":{"type":"enabled","display":"full"}}',
     "reasoning_not_allowed"),
    ("openrouter", b'{"model":"m-test","reasoning":{"effort":"high","summary":"auto"}}',
     "reasoning_not_allowed"),
    ("openrouter", b'{"model":"m-test","reasoning_effort":"high"}', "reasoning_not_allowed"),
    ("chutes", b'{"model":"m-test","reasoning_effort":"high"}', "reasoning_not_allowed"),
    ("saygm", b'{"model":"m-test","reasoning":{"effort":"high"}}', "reasoning_not_allowed"),
    ("saygm", b'{"model":"m-test","reasoning_effort":"ultra"}', "reasoning_not_allowed"),
    ("venice", b'{"model":"m-test","reasoning":{"effort":"high"}}', "reasoning_not_allowed"),
    ("venice", b'{"model":"m-test","reasoning_effort":"High"}', "reasoning_not_allowed"),
    ("saygm_gemini", b'{"contents":[],"generationConfig":{"thinkingConfig":'
                     b'{"thinkingLevel":"ULTRA"}}}', "reasoning_not_allowed"),
    ("nearai", b'{"model":"m-test","chat_template_kwargs":{"enable_thinking":true}}',
     "reasoning_not_allowed"),
    ("otherreseller", b'{"model":"m-test","include_reasoning":true}', "reasoning_not_allowed"),
    ("moonmath", b'{"model":"m-test","thinking":{"type":"enabled"}}', "reasoning_not_allowed"),
    # an empty reasoning object is a setting too (the provider's default)
    ("openrouter", b'{"model":"m-test","reasoning":{}}', "reasoning_not_allowed"),
    ("anthropic", b'{"model":"m-test","thinking":{}}', "reasoning_not_allowed"),
    # UTF-8 only: another encoding is not second-guessed
    ("openrouter", '{"model":"m-test","provider":{"data_collection":"deny"}}'.encode("utf-16"),
     "bad_body"),
    ("openai", b'\xef\xbb\xbf{"model":"m-test"}', "bad_body"),
    # another case, at any level of a reasoning name
    ("openai", b'{"model":"m-test","Reasoning_Effort":"high"}', "reasoning_not_allowed"),
    ("openrouter", b'{"model":"m-test","reasoning":{"Effort":"high"}}',
     "reasoning_not_allowed"),
    ("anthropic", b'{"model":"m-test","Thinking":{"type":"enabled","budget_tokens":2048}}',
     "reasoning_not_allowed"),
    ("anthropic", b'{"model":"m-test","output_config":{"Effort":"max"}}',
     "reasoning_not_allowed"),
    ("anthropic", b'{"model":"m-test","Output_Config":{"effort":"max"}}',
     "reasoning_not_allowed"),
    # duplicates, exact or by case
    ("openrouter", b'{"model":"m-test","reasoning":{"effort":"high","EFFORT":"low"}}',
     "bad_body"),
    ("openrouter", b'{"model":"m-test","reasoning":{"effort":"high","effort":"low"}}',
     "bad_body"),
    ("openai", b'{"model":"m-test","reasoning_effort":"high","reasoning_effort":"low"}',
     "bad_body"),
])
def test_a_reasoning_field_outside_the_allowlist_is_refused(make_world, provider, raw, code):
    w = _all_world(make_world)
    status, _h, answer = w.call(_call_for(provider)[0], headers=_headers_for(provider), body=raw)
    assert (status, _error(answer)) == (400, code), raw
    assert w.upstream.calls == []


@pytest.mark.parametrize("raw", [
    b'{"contents":[],"generationConfig":{"thinkingConfig":{"thinkingLevel":"ULTRA"}}}',
    b'{"contents":[],"generationConfig":{"thinkingConfig":{"thinkingBudget":99999}}}',
    b'{"contents":[],"generationConfig":{"thinkingConfig":{"thinkingBudget":true}}}',
    b'{"contents":[],"generationConfig":{"thinkingConfig":{"thinkingLevel":"high"}}}',
])
def test_a_gemini_reasoning_field_outside_the_allowlist_is_refused(make_world, raw):
    w = _all_world(make_world)
    status, _h, answer = w.call("/v1beta/models/m-test:generateContent",
                                headers=_headers_for("google"), body=raw)
    assert (status, _error(answer)) == (400, "reasoning_not_allowed"), raw
    assert w.upstream.calls == []


@pytest.mark.parametrize("raw", [
    # the reviewer's example: the same object under both spellings, two caps
    b'{"contents":[],"generationConfig":{"maxOutputTokens":64},'
    b'"generation_config":{"max_output_tokens":100000}}',
    b'{"contents":[],"generationConfig":{"maxOutputTokens":64,"max_output_tokens":100000}}',
    b'{"contents":[],"safetySettings":[{"category":"x","threshold":"y","Threshold":"z"}]}',
    b'{"contents":[],"toolConfig":{"functionCallingConfig":{"mode":"ANY","Mode":"NONE"}}}',
    b'{"contents":[],"tool_config":{},"toolConfig":{}}',
    # relied-on fields only under their documented camelCase names
    b'{"contents":[],"generation_config":{"maxOutputTokens":64}}',
    b'{"contents":[],"GenerationConfig":{"thinkingConfig":{"thinkingLevel":"HIGH"}}}',
    b'{"contents":[],"generationConfig":{"max_output_tokens":64}}',
    b'{"contents":[],"generationConfig":{"MaxOutputTokens":64}}',
    b'{"contents":[],"generationConfig":{"thinking_config":{"thinkingLevel":"HIGH"}}}',
    b'{"contents":[],"generationConfig":{"thinkingConfig":{"thinking_level":"HIGH"}}}',
])
def test_a_gemini_body_with_two_spellings_of_one_field_is_refused(make_world, raw):
    w = _all_world(make_world)
    status, _h, answer = w.call("/v1beta/models/m-test:generateContent",
                                headers=_headers_for("google"), body=raw)
    assert (status, _error(answer)) == (400, "bad_body"), raw
    assert w.upstream.calls == []


@pytest.mark.parametrize("wire,reply,expected", [
    # OpenAI: reasoning tokens are part of completion_tokens (billed as output)
    ("openai", {"model": "o-x", "usage": {"prompt_tokens": 10, "completion_tokens": 500,
                                          "completion_tokens_details": {"reasoning_tokens": 448}}},
     ("o-x", 10, 500, 0, 0)),
    # Anthropic: output_tokens is the inclusive total; thinking_tokens a subset
    ("anthropic", {"model": "claude-x", "usage": {"input_tokens": 12, "output_tokens": 900,
                                                  "output_tokens_details":
                                                      {"thinking_tokens": 850}}},
     ("claude-x", 12, 900, 0, 0)),
    # Gemini: thoughtsTokenCount is separate from candidatesTokenCount and billed
    # as output, so it is added
    ("gemini", {"modelVersion": "gemini-x", "usageMetadata": {
        "promptTokenCount": 7, "candidatesTokenCount": 30, "thoughtsTokenCount": 970,
        "totalTokenCount": 1007}}, ("gemini-x", 7, 1000, 0, 0)),
])
def test_reasoning_tokens_are_counted_once_where_the_provider_bills_them(wire, reply, expected):
    from fugal_subnet.inference.relay import receipt

    assert receipt.read_usage(wire, json.dumps(reply).encode()) == expected


@pytest.mark.parametrize("bad", [
    {"reasoning": {"temperature": [1]}},
    {"reasoning": {"reasoning_effort": []}},
    {"reasoning": {"reasoning_effort": [1]}},
    {"reasoning": {"reasoning_effort": ["a", "a"]}},
    {"reasoning": {"reasoning.max_tokens": {"min": 5, "max": 1}}},
    {"reasoning": {"reasoning.max_tokens": {"min": True, "max": 2}}},
    {"reasoning": {"reasoning.max_tokens": {"min": 1}}},
    {"reasoning": {"output_config.effort": ["high"]}},          # not an openai-wire name
    {"reasoning": {}},
    {"reasoning": {"reasoning..effort": ["high"]}},
])
def test_a_malformed_reasoning_allowlist_does_not_load(bad):
    row = {"provider": "p", "class": "maker", "host": "api.example.com", "paths": ["/v1/x"],
           "auth": "bearer", "wire": "openai", **bad}
    with pytest.raises(upstreams.UpstreamListError):
        upstreams.parse(json.dumps({"schema": "fugal.inference.upstreams/1", "upstreams": [row]}))


# --- OpenRouter: replies served with the account's own key (BYOK) ------------------


def _openrouter_reply(**extra):
    async def reply(request, body):
        doc = {"id": "gen-1", "model": json.loads(body)["model"],
               "choices": [{"message": {"role": "assistant", "content": "hello"}}],
               "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}
        doc.update(extra)
        return web.json_response(doc)
    return reply


@pytest.mark.parametrize("extra,expected", [
    ({"openrouter_metadata": {"is_byok": False}}, (200, None)),
    ({"usage": {"prompt_tokens": 5, "completion_tokens": 2, "is_byok": False}}, (200, None)),
    ({"openrouter_metadata": {"is_byok": True}}, (502, "own_key_reply_refused")),
    ({"usage": {"prompt_tokens": 5, "completion_tokens": 2, "is_byok": True}},
     (502, "own_key_reply_refused")),
    ({"openrouter_metadata": {"is_byok": False},
      "usage": {"prompt_tokens": 5, "completion_tokens": 2, "is_byok": True}},
     (502, "own_key_reply_refused")),
    ({}, (502, "own_key_unverified")),
    ({"openrouter_metadata": {"is_byok": "no"}}, (502, "own_key_unverified")),
])
def test_an_openrouter_reply_served_with_the_accounts_own_key_is_refused(make_world, extra,
                                                                         expected):
    w = _all_world(make_world)
    w.upstream.respond = _openrouter_reply(**extra)
    headers = {k: v for k, v in _headers_for("openrouter", model="openai/gpt-5").items()
               if k != "x-fugal-request-id"}
    status, _h, answer = w.call("/api/v1/chat/completions", headers=headers,
                                body=b'{"model":"openai/gpt-5"}')
    assert status == expected[0]
    if expected[1]:
        assert _error(answer) == expected[1] and b"hello" not in answer
    # the relay always asks OpenRouter to say how the request was served
    assert w.upstream.headers_of()["x-openrouter-metadata"] == "enabled"


def test_a_caller_cannot_turn_off_the_metadata_header(make_world):
    w = _all_world(make_world)
    headers = {**_headers_for("openrouter", model="openai/gpt-5"),
               "x-openrouter-metadata": "disabled"}
    assert w.call("/api/v1/chat/completions", headers=headers,
                  body=b'{"model":"openai/gpt-5"}')[0] == 200
    assert w.upstream.headers_of()["x-openrouter-metadata"] == "enabled"


def _openrouter_stream(*frames: bytes):
    """A stand-in stream that writes exactly these frames, in order."""
    async def stream(request, body):
        resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await resp.prepare(request)
        for frame in frames:
            await resp.write(frame)
            await asyncio.sleep(0.01)
        await resp.write_eof()
        return resp
    return stream


def _read_stream(w):
    conn, resp = _open(w, "/api/v1/chat/completions",
                       headers=_headers_for("openrouter", model="openai/gpt-5"),
                       body={"model": "openai/gpt-5", "stream": True})
    try:
        assert resp.status == 200
        assert resp.getheader("x-fugal-receipt") is None
        try:
            return resp.read(), True
        except (http.client.IncompleteRead, ConnectionError, OSError) as e:
            return getattr(e, "partial", b""), False
    finally:
        conn.close()


_TEXT1 = b'data: {"choices":[{"delta":{"content":"hel"}}]}\n\n'
_TEXT2 = b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
_FINISH = b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
_USAGE = b'data: {"choices":[{"delta":{}}],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n'
_NOT_BYOK = b'data: {"choices":[{"delta":{}}],"openrouter_metadata":{"is_byok":false}}\n\n'
_BYOK = b'data: {"choices":[{"delta":{}}],"openrouter_metadata":{"is_byok":true}}\n\n'
_DONE = b"data: [DONE]\n\n"


@pytest.mark.parametrize("frames", [
    (_TEXT1, _TEXT2, _FINISH, _USAGE, _NOT_BYOK, _DONE),           # one event per frame
    (_TEXT1 + _TEXT2, _FINISH + _USAGE + _NOT_BYOK + _DONE),       # coalesced
    (_TEXT1[:7], _TEXT1[7:] + _TEXT2[:30], _TEXT2[30:] + _FINISH[:12],
     _FINISH[12:] + _USAGE + _NOT_BYOK[:20], _NOT_BYOK[20:] + _DONE),  # split mid-line
])
def test_an_openrouter_stream_that_says_it_was_not_byok_arrives_byte_for_byte(make_world,
                                                                              frames):
    w = _all_world(make_world)
    w.upstream.respond = _openrouter_stream(*frames)
    data, whole = _read_stream(w)
    assert whole and data == b"".join(frames)


@pytest.mark.parametrize("frames", [
    # usage, or a finish reason, before the marker: never delivered when the
    # marker says BYOK
    (_TEXT1, _USAGE, _TEXT2, _BYOK, _DONE),
    (_TEXT1, _FINISH, _BYOK, _DONE),
    (_TEXT1 + _FINISH + _USAGE + _BYOK + _DONE,),
    (_TEXT1, _FINISH[:10], _FINISH[10:], _USAGE, _BYOK[:15], _BYOK[15:], _DONE),
    # the marker never comes
    (_TEXT1, _FINISH, _USAGE, _DONE),
    (_TEXT1, _TEXT2, _DONE),
    (b'data: {"choices":[{"delta":{}}],"usage":{"prompt_tokens":5,"is_byok":true}}\n\n',
     _DONE),
])
def test_an_openrouter_stream_that_is_byok_or_never_says_shows_no_end(make_world, frames):
    w = _all_world(make_world)
    w.upstream.respond = _openrouter_stream(*frames)
    data, whole = _read_stream(w)
    # a cut stream: no finish reason, no usage, no metadata, no [DONE]; the
    # relay's own cut event last, then the connection closes
    assert not whole
    reason = b"own_key_reply_refused" if any(b"true" in f for f in frames) \
        else b"own_key_unverified"
    event = b'event: fugal_relay_cut\ndata: {"reason": "' + reason + b'"}\n\n'
    assert data.endswith(event) and data.count(b"fugal_relay_cut") == 1
    text = data[:-len(event)]
    for withheld in (b"finish_reason", b"usage", b"is_byok", b"[DONE]"):
        assert withheld not in text
    # what went out before it is the text from before the first ending line
    assert text in (b"", _TEXT1, _TEXT1 + _TEXT2)


@pytest.mark.parametrize("frames,reason", [
    ((_TEXT1, _FINISH, _USAGE, _BYOK, _DONE), "own_key_reply_refused"),
    ((_TEXT1, _FINISH, _USAGE, _DONE), "own_key_unverified"),
])
def test_the_relays_cut_event_has_exactly_these_bytes(make_world, frames, reason):
    w = _all_world(make_world)
    w.upstream.respond = _openrouter_stream(*frames)
    data, whole = _read_stream(w)
    assert not whole
    assert data == _TEXT1 + (b'event: fugal_relay_cut\ndata: {"reason": "'
                             + reason.encode() + b'"}\n\n')


def test_a_cut_event_closes_an_unfinished_event_first(make_world):
    w = _all_world(make_world)
    w.upstream.respond = _openrouter_stream(b'data: {"choices":[{"delta":{"content":"x"}}]}\n',
                                            _BYOK)
    data, whole = _read_stream(w)
    assert data == (b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n'
                    b'event: fugal_relay_cut\ndata: {"reason": "own_key_reply_refused"}\n\n')


def test_no_cut_event_on_a_completed_stream_or_another_route(make_world):
    w = _all_world(make_world)
    w.upstream.respond = _openrouter_stream(_TEXT1, _FINISH, _NOT_BYOK, _DONE)
    data, whole = _read_stream(w)
    assert whole and b"fugal_relay_cut" not in data


@pytest.mark.parametrize("raw,code", [
    (b'{"model":"openai/gpt-5","preset":"@preset/mine"}', "field_not_allowed"),
    (b'{"model":"openai/gpt-5","models":["openai/gpt-5","x/cheap"]}', "field_not_allowed"),
    (b'{"model":"openai/gpt-5","route":"fallback"}', "field_not_allowed"),
    (b'{"model":"openai/gpt-5","Models":["x/cheap"]}', "field_not_allowed"),
    (b'{"model":"openai/gpt-5","provider":{"only":["azure"]}}', "forced_field"),
    (b'{"model":"openai/gpt-5","provider":{"ignore":["openai"]}}', "forced_field"),
])
def test_openrouter_fields_that_let_the_account_pick_the_model_are_refused(make_world, raw,
                                                                           code):
    w = _all_world(make_world)
    status, _h, answer = w.call("/api/v1/chat/completions",
                                headers=_headers_for("openrouter", model="openai/gpt-5"),
                                body=raw)
    assert (status, _error(answer)) == (400, code), raw
    assert w.upstream.calls == []


def test_an_openrouter_preset_model_id_is_refused(make_world):
    w = _all_world(make_world)
    for model, code in (("openai/gpt-4@preset/mine", "model_not_public"),
                        ("@preset/mine", "bad_model")):
        status, _h, answer = w.call("/api/v1/chat/completions",
                                    headers=_headers_for("openrouter", model=model),
                                    body={"model": model})
        assert (status, _error(answer)) == (400, code), model
    assert w.upstream.calls == []


@pytest.mark.parametrize("model,ok", [
    ("Qwen/Qwen3-235B-A22B-Instruct-2507", True), ("meta-llama/Llama-3.3-70B-Instruct", True),
    ("deepseek-ai/DeepSeek-V3.2", True), ("google/gemma-3-27b-it", True),
    ("someuser/my-private-model", False), ("qwen/Qwen3-235B", False),
    ("meta-llama/x/y", False), ("Llama-3.3-70B", False), ("meta-llama/", False),
])
def test_deepinfra_serves_only_ids_under_its_public_organisations(make_world, model, ok):
    w = _all_world(make_world)
    status, _h, answer = w.call("/v1/openai/chat/completions",
                                headers=_headers_for("deepinfra", model=model),
                                body={"model": model})
    if ok:
        assert status == 200
    else:
        assert (status, _error(answer)) == (400, "model_not_public")


@pytest.mark.parametrize("raw", [
    # the reviewer's examples: names the caller chooses, inside user content
    b'{"contents":[],"tools":[{"functionDeclarations":[{"name":"f","parameters":'
    b'{"type":"OBJECT","properties":{"userId":{"type":"STRING"},'
    b'"user_id":{"type":"STRING"}}}}]}]}',
    b'{"contents":[{"role":"user","parts":[{"functionResponse":{"name":"f",'
    b'"response":{"Name":"a","name":"b"}}}]}]}',
    b'{"contents":[{"role":"model","parts":[{"functionCall":{"name":"f",'
    b'"args":{"fooBar":1,"foo_bar":2}}}]}]}',
    b'{"contents":[],"generationConfig":{"responseMimeType":"application/json",'
    b'"responseSchema":{"type":"OBJECT","properties":{"aB":{"type":"STRING"},'
    b'"a_b":{"type":"STRING"}}}}}',
])
def test_user_defined_names_in_a_gemini_body_are_not_spelling_checked(make_world, raw):
    w = _all_world(make_world)
    status, _h, answer = w.call("/v1beta/models/m-test:generateContent",
                                headers=_headers_for("google"), body=raw)
    assert status == 200, answer
    assert w.upstream.calls[-1]["body"] == raw


# --- the relay's cut event name is reserved ---------------------------------------

_FAKE_CUTS = [
    b'event: fugal_relay_cut\ndata: {"reason": "own_key_unverified"}\n\n',
    b'event:fugal_relay_cut\ndata: {"reason": "own_key_reply_refused"}\n\n',
    b'data: {"reason": "x"}\nevent: fugal_relay_cut\n\n',
    b'event: fugal_relay_cut\r\ndata: {"reason": "x"}\r\n\r\n',
    b'event: fugal_relay_cut\rdata: {"reason": "x"}\r\r',
]
# not the reserved name after SSE parsing: passed on unchanged
_NOT_CUTS = [
    b'event:  fugal_relay_cut\ndata: {}\n\n',          # two spaces: value " fugal_..."
    b'event: fugal_relay_cut2\ndata: {}\n\n',
    b'Event: fugal_relay_cut\ndata: {}\n\n',           # field names are case-sensitive
    b'data: event: fugal_relay_cut\n\n',
]


@pytest.mark.parametrize("fake", _FAKE_CUTS)
def test_an_upstreams_own_cut_event_is_dropped_on_an_ordinary_route(world, fake):
    honest = [b'event: message_start\ndata: {"a":1}\n\n', b'data: {"b":2}\n\n',
              *_NOT_CUTS, b'event: message_stop\ndata: {}\n\n']
    frames = [honest[0], fake[:9], fake[9:] + honest[1]] + honest[2:]

    async def stream(request, body):
        resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await resp.prepare(request)
        for frame in frames:
            await resp.write(frame)
            await asyncio.sleep(0.005)
        await resp.write_eof()
        return resp

    world.upstream.respond = stream
    conn, resp = _open(world)
    try:
        assert resp.status == 200 and resp.read() == b"".join(honest)
    finally:
        conn.close()


@pytest.mark.parametrize("fake", _FAKE_CUTS[:3])
def test_an_upstreams_own_cut_event_is_dropped_on_the_verdict_route(make_world, fake):
    w = _all_world(make_world)
    # an honest stream with a forged cut inside: arrives whole without it
    w.upstream.respond = _openrouter_stream(_TEXT1, fake, _FINISH, _NOT_BYOK, _DONE)
    data, whole = _read_stream(w)
    assert whole and data == _TEXT1 + _FINISH + _NOT_BYOK + _DONE
    # a BYOK stream with a forged cut: only the relay's own cut event
    w.upstream.respond = _openrouter_stream(_TEXT1, fake, _BYOK, _DONE)
    data, whole = _read_stream(w)
    assert not whole and data == _TEXT1 + (
        b'event: fugal_relay_cut\ndata: {"reason": "own_key_reply_refused"}\n\n')


def test_the_reserved_event_filter_keeps_every_other_byte():
    from fugal_subnet.inference.relay.server import ReservedEventFilter

    stream = (b'data: one\r\n\r\nevent: fugal_relay_cut\rdata: x\r\rdata: two\n\n'
              b': comment\n\ndata: three')
    expected = b'data: one\r\n\r\ndata: two\n\n: comment\n\ndata: three'
    for size in (1, 2, 3, 7, len(stream)):
        f = ReservedEventFilter()
        out = b"".join(f.feed(stream[i:i + size]) for i in range(0, len(stream), size))
        assert out + f.flush() == expected, size


# --- one service's two APIs on one host (relay 2.1) -----------------------------------

def _two_on_one_host(a: dict, b: dict) -> str:
    base = {"class": "marketplace", "host": "api.example.com", "auth": "bearer"}
    return json.dumps({"schema": "fugal.inference.upstreams/1", "upstreams": [
        {"provider": "one", **base, "paths": ["/v1/chat/completions"], "wire": "openai", **a},
        {"provider": "two", **base, "paths": ["/v1beta/models/"], "wire": "gemini", **b}]})


def test_one_services_two_apis_may_share_its_host():
    listed = upstreams.parse(_two_on_one_host({}, {}))
    assert listed["one"].host == listed["two"].host == "api.example.com"


@pytest.mark.parametrize("a,b", [
    ({}, {"auth": "x-goog-api-key"}),                        # another kind of credential
    ({}, {"class": "aggregator"}),                           # another business
    ({}, {"paths": ["/v1beta/models/", "/v1/chat/completions"]}),   # one path, two entries
    ({"paths": ["/v1beta"]}, {}),                            # a prefix over the other's path
    ({"paths": ["/v1beta/models"]}, {}),                     # the same root, slash or not
    ({}, {"host": "api.example.org"}),                       # (control: two hosts)
])
def test_two_entries_on_one_host_must_be_one_service_on_disjoint_paths(a, b):
    text = _two_on_one_host(a, b)
    if b.get("host") == "api.example.org":
        assert set(upstreams.parse(text)) == {"one", "two"}
        return
    with pytest.raises(upstreams.UpstreamListError, match="two providers"):
        upstreams.parse(text)


@pytest.mark.parametrize("a,b,overlap", [
    ("/v1/chat/completions", "/v1beta/models/", False),
    ("/v1", "/v1beta/models/", False),
    ("/v1", "/v1/chat/completions", True),
    ("/v1beta/models", "/v1beta/models/", True),
    ("/v1beta/models/", "/v1beta/models/x", True),
    ("/api/v1/chat/completions", "/v1/chat/completions", False),
])
def test_path_prefixes_overlap_when_one_request_path_is_under_both(a, b, overlap):
    assert upstreams._prefixes_overlap(a, b) is overlap
    assert upstreams._prefixes_overlap(b, a) is overlap


def test_each_saygm_api_answers_only_on_its_own_paths(make_world):
    """SayGM's two entries share api.saygm.com; a path of one is never
    forwarded under the other, so each path keeps its own entry's rules."""
    w = _all_world(make_world)
    gemini = b'{"contents":[]}'
    status, _h, answer = w.call("/v1beta/models/m-test:generateContent",
                                headers=_headers_for("saygm"), body=gemini)
    assert (status, _error(answer)) == (403, "path_not_allowed")
    status, _h, answer = w.call("/v1/chat/completions", headers=_headers_for("saygm_gemini"),
                                body={"model": "m-test", "messages": []})
    assert status in (400, 403) and _error(answer) == "path_not_allowed"
    assert w.upstream.calls == []
    status, _h, _b = w.call("/v1beta/models/m-test:streamGenerateContent?alt=sse",
                            headers=_headers_for("saygm_gemini"), body=gemini)
    assert status == 200 and w.upstream.calls[-1]["body"] == gemini
