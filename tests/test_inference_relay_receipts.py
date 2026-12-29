"""Relay 2.0 receipts: the stream receipt event, the usage readers, the
signature domain and the shared test vector.

The whole-JSON receipt's own end-to-end test is in tests/test_inference_relay.py
(`test_a_whole_json_reply_carries_a_receipt_signed_by_the_td_key`).
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json

import pytest
from aiohttp import web

from fugal_subnet.inference.relay import RELAY_VERSION, contract, receipt
from tests import test_inference_relay_support as support
from tests.inference_upstreams_reference import reference_upstreams

pytestmark = pytest.mark.usefixtures(reference_upstreams.__name__)

KEYS = {p: [f"TESTKEY-{p}-0001"] for p in ("anthropic", "openai", "google", "openrouter",
                                            "venice", "saygm")}
RID = "01JTESTREQUESTID0000000000"


@pytest.fixture
def make_world():
    yield from support.worlds()


@pytest.fixture
def world(make_world):
    w = make_world(rate=1000.0, burst=1000)
    w.provision(w.payload(provider_keys={p: list(k) for p, k in KEYS.items()}))
    return w


def _headers(provider: str, **extra) -> dict:
    return {"x-fugal-node-key": support.NODE_SECRET, "x-fugal-provider": provider,
            "x-fugal-slot": contract.slot_id(bytes.fromhex(support.NODE_SECRET),
                                             KEYS[provider][0]),
            "x-fugal-upstream-model": "m-test", "x-fugal-request-id": RID,
            "x-fugal-epoch": support.EPOCH, "content-type": "application/json",
            "anthropic-version": "2023-06-01", **extra}


TARGET = {"openai": "/v1/chat/completions", "anthropic": "/v1/messages",
          "google": "/v1beta/models/m-test:streamGenerateContent",
          "openrouter": "/api/v1/chat/completions", "venice": "/api/v1/chat/completions",
          "saygm": "/v1/chat/completions"}


def _body(provider: str, stream: bool = True) -> dict:
    if provider == "google":
        return {"contents": []}
    body = {"model": "m-test", "messages": [{"role": "user", "content": "hi"}]}
    if provider == "anthropic":
        body["max_tokens"] = 5
    if stream:
        body["stream"] = True
    return body


def _streamer(chunks: list[bytes]):
    async def stream(request, body):
        resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await resp.prepare(request)
        for chunk in chunks:
            await resp.write(chunk)
            await asyncio.sleep(0)
        await resp.write_eof()
        return resp
    return stream


def _split_receipt(body: bytes) -> tuple[bytes, dict | None]:
    """(the stream before the receipt, the receipt event's data) — the way a
    gateway strips it."""
    marker = b"event: fugal_relay_receipt\ndata: "
    at = body.rfind(marker)
    if at < 0:
        return body, None
    assert body.endswith(b"\n\n"), "the receipt event is the last thing in the stream"
    data = json.loads(body[at + len(marker):-2])
    before = body[:at]
    if not before.endswith(b"\n\n") and before.endswith(b"\n"):
        # the one leading newline the relay adds when the stream did not end
        # with a blank line
        maybe = before[:-1]
        if not maybe.endswith(b"\n\n"):
            before = maybe
    return before, data


def _verified(world, data: dict) -> dict:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    payload = base64.b64decode(data["payload"])
    signature = base64.b64decode(data["signature"])
    Ed25519PublicKey.from_public_bytes(world.relay.identity.td_pubkey).verify(
        signature, receipt.RECEIPT_DOMAIN + payload)
    assert payload == contract.canonical_json(json.loads(payload))
    assert set(data) == {"payload", "signature"}
    return json.loads(payload)


OPENAI_STREAM = [
    b'data: {"id":"c1","model":"m-echo","choices":[{"delta":{"content":"he"}}]}\n\n',
    b'data: {"id":"c1","model":"m-echo","choices":[{"delta":{"content":"llo"},'
    b'"finish_reason":"stop"}]}\n\n',
    b'data: {"id":"c1","model":"m-echo","choices":[],"usage":{"prompt_tokens":120,'
    b'"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":100},'
    b'"is_byok":false}}\n\n',
    b"data: [DONE]\n\n",
]


@pytest.mark.parametrize("provider", ["openai", "openrouter", "venice", "saygm"])
def test_an_openai_wire_stream_ends_with_a_signed_receipt_event(world, provider):
    world.upstream.respond = _streamer(OPENAI_STREAM)
    status, headers, body = world.call(TARGET[provider], headers=_headers(provider),
                                       body=_body(provider))
    assert status == 200 and "x-fugal-receipt" not in headers
    before, data = _split_receipt(body)
    assert before == b"".join(OPENAI_STREAM), "the upstream stream is delivered unchanged"
    got = _verified(world, data)
    ts = got.pop("ts")
    assert isinstance(ts, int)
    upstream = __import__("fugal_subnet.inference.relay.upstreams", fromlist=["load"]).load()
    assert got == {
        "schema": "fugal.inference.receipt/2", "relay_version": RELAY_VERSION,
        "hotkey": support.ALICE, "td_pubkey": world.relay.identity.td_pubkey.hex(),
        "epoch_index": 27050, "request_id": RID, "provider": provider,
        "upstream_host": upstream[provider].host, "model_requested": "m-test",
        "model_echo": "m-echo", "streamed": True, "status": 200,
        "input_tokens": 120, "output_tokens": 9, "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 0,
        "body_sha256": hashlib.sha256(before).hexdigest(), "body_bytes": len(before)}


def test_a_streamed_chat_request_is_sent_asking_for_usage(world):
    world.upstream.respond = _streamer(OPENAI_STREAM)
    raw = json.dumps(_body("saygm")).encode()
    world.call(TARGET["saygm"], headers=_headers("saygm"), body=raw)
    sent = world.upstream.calls[-1]["body"]
    # added as the first member, every other byte as the caller sent it
    assert sent == b'{"stream_options":{"include_usage":true},' + raw[1:]
    # already asked for: unchanged; other stream options are kept
    raw = json.dumps({**_body("saygm"),
                      "stream_options": {"include_usage": True}}).encode()
    world.call(TARGET["saygm"], headers=_headers("saygm"), body=raw)
    assert world.upstream.calls[-1]["body"] == raw
    world.call(TARGET["openai"], headers=_headers("openai"),
               body={**_body("openai"), "stream_options": {"x_other": 1}})
    assert json.loads(world.upstream.calls[-1]["body"])["stream_options"] == {
        "include_usage": True, "x_other": 1}
    # not streamed: nothing added
    world.upstream.respond = world.upstream.json_reply
    world.call(TARGET["openai"], headers=_headers("openai"), body=_body("openai", stream=False))
    assert "stream_options" not in json.loads(world.upstream.calls[-1]["body"])


@pytest.mark.parametrize("options", [{"include_usage": False}, None, "yes"])
def test_a_streamed_request_that_turns_usage_off_is_refused(world, options):
    before = len(world.upstream.calls)
    status, _h, body = world.call(TARGET["openai"], headers=_headers("openai"),
                                  body={**_body("openai"), "stream_options": options})
    assert status == 400 and json.loads(body)["error"] in ("forced_field", "bad_body")
    assert len(world.upstream.calls) == before


def test_venice_is_always_sent_with_its_system_prompt_off(world):
    world.upstream.respond = world.upstream.json_reply
    status, _h, _b = world.call(TARGET["venice"], headers=_headers("venice"),
                                body=_body("venice", stream=False))
    assert status == 200
    sent = json.loads(world.upstream.calls[-1]["body"])
    assert sent["venice_parameters"] == {"include_venice_system_prompt": False}
    # the same object from the caller is fine; anything else is refused
    ok = {**_body("venice", stream=False),
          "venice_parameters": {"include_venice_system_prompt": False}}
    assert world.call(TARGET["venice"], headers=_headers("venice"), body=ok)[0] == 200
    for other in ({"include_venice_system_prompt": True},
                  {"include_venice_system_prompt": False, "enable_web_search": "on"}):
        before = len(world.upstream.calls)
        status, _h, body = world.call(TARGET["venice"], headers=_headers("venice"),
                                      body={**_body("venice", stream=False),
                                            "venice_parameters": other})
        assert status == 400 and json.loads(body)["error"] == "forced_field", other
        assert len(world.upstream.calls) == before


def test_an_anthropic_stream_reads_usage_from_start_and_last_delta(world):
    chunks = [
        b'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-x",'
        b'"usage":{"input_tokens":5,"cache_creation_input_tokens":100,'
        b'"cache_read_input_tokens":1000,"output_tokens":1}}}\n\n',
        b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":'
        b'{"type":"text_delta","text":"hi"}}\n\n',
        b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":3}}\n\n',
        b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":42}}\n\n',
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]
    world.upstream.respond = _streamer(chunks)
    status, _h, body = world.call(TARGET["anthropic"], headers=_headers("anthropic"),
                                  body=_body("anthropic"))
    before, data = _split_receipt(body)
    assert status == 200 and before == b"".join(chunks)
    got = _verified(world, data)
    assert (got["model_echo"], got["input_tokens"], got["output_tokens"],
            got["cache_read_input_tokens"], got["cache_creation_input_tokens"]) == (
        "claude-x", 1105, 42, 1000, 100)
    assert "stream_options" not in json.loads(world.upstream.calls[-1]["body"]), \
        "only the OpenAI wire is asked for a usage chunk"


def test_a_gemini_stream_reads_the_last_usage_metadata(world):
    chunks = [
        b'data: {"modelVersion":"g-1","candidates":[],"usageMetadata":'
        b'{"promptTokenCount":7,"candidatesTokenCount":1}}\r\n\r\n',
        b'data: {"modelVersion":"g-1","candidates":[],"usageMetadata":'
        b'{"promptTokenCount":7,"candidatesTokenCount":30,"thoughtsTokenCount":10,'
        b'"cachedContentTokenCount":4}}\r\n\r\n',
    ]
    world.upstream.respond = _streamer(chunks)
    status, _h, body = world.call(TARGET["google"] + "?alt=sse", headers=_headers("google"),
                                  body=_body("google"))
    assert status == 200
    marker = b"event: fugal_relay_receipt\ndata: "
    at = body.rfind(marker)
    # the stream ended with CRLF CRLF, not LF LF: one newline goes first
    assert body[:at] == b"".join(chunks) + b"\n"
    got = _verified(world, json.loads(body[at + len(marker):-2]))
    assert got["body_sha256"] == hashlib.sha256(b"".join(chunks)).hexdigest()
    assert (got["input_tokens"], got["output_tokens"], got["cache_read_input_tokens"]) == (
        7, 40, 4)


def test_a_stream_that_does_not_end_with_a_blank_line_gets_one_newline_first(world):
    chunks = OPENAI_STREAM[:3] + [b"data: [DONE]\n"]
    world.upstream.respond = _streamer(chunks)
    _s, _h, body = world.call(TARGET["openai"], headers=_headers("openai"), body=_body("openai"))
    sent = b"".join(chunks)
    assert body.startswith(sent + b"\nevent: fugal_relay_receipt\ndata: ")
    data = json.loads(body[len(sent) + len(b"\nevent: fugal_relay_receipt\ndata: "):-2])
    got = _verified(world, data)
    assert got["body_bytes"] == len(sent)
    assert got["body_sha256"] == hashlib.sha256(sent).hexdigest()


def test_an_upstream_receipt_event_is_dropped_and_only_the_relays_goes_out(world):
    forged = b'event: fugal_relay_receipt\ndata: {"payload":"AAAA","signature":"AAAA"}\n\n'
    chunks = [OPENAI_STREAM[0], forged, *OPENAI_STREAM[1:]]
    world.upstream.respond = _streamer(chunks)
    _s, _h, body = world.call(TARGET["openai"], headers=_headers("openai"), body=_body("openai"))
    assert body.count(b"fugal_relay_receipt") == 1
    before, data = _split_receipt(body)
    assert before == b"".join(OPENAI_STREAM)
    assert _verified(world, data)["body_bytes"] == len(before)


@pytest.mark.parametrize("drop", ["x-fugal-request-id", "x-fugal-epoch"])
def test_no_stream_receipt_without_the_request_id_or_the_epoch(world, drop):
    world.upstream.respond = _streamer(OPENAI_STREAM)
    headers = {k: v for k, v in _headers("openai").items() if k != drop}
    _s, _h, body = world.call(TARGET["openai"], headers=headers, body=_body("openai"))
    assert body == b"".join(OPENAI_STREAM)


def test_no_stream_receipt_without_usage(world):
    chunks = OPENAI_STREAM[:2] + [OPENAI_STREAM[3]]
    world.upstream.respond = _streamer(chunks)
    _s, _h, body = world.call(TARGET["openai"], headers=_headers("openai"), body=_body("openai"))
    assert body == b"".join(chunks)


def test_no_receipt_for_a_stream_with_an_error_status(world):
    async def failing(request, body):
        resp = web.StreamResponse(status=500, headers={"content-type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(OPENAI_STREAM[2])
        await resp.write_eof()
        return resp

    world.upstream.respond = failing
    status, _h, body = world.call(TARGET["openai"], headers=_headers("openai"),
                                  body=_body("openai"))
    assert status == 500 and b"fugal_relay_receipt" not in body


def test_no_receipt_when_the_upstream_dies_mid_stream(world):
    import http.client

    async def die(request, body):
        resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(OPENAI_STREAM[2])
        await asyncio.sleep(0.05)
        request.transport.abort()
        return resp

    world.upstream.respond = die
    conn = world.connect()
    try:
        conn.request("POST", TARGET["openai"], body=json.dumps(_body("openai")).encode(),
                     headers=_headers("openai"))
        resp = conn.getresponse()
        got = b""
        try:
            while True:
                part = resp.read1(65536)
                if not part:
                    break
                got += part
        except (http.client.IncompleteRead, ConnectionError, OSError):
            pass
    finally:
        conn.close()
    assert b"fugal_relay_receipt" not in got


def test_an_own_key_checked_stream_served_by_the_provider_carries_a_receipt(world):
    chunks = [
        b'data: {"id":"g1","model":"m-echo","choices":[{"delta":{"content":"hi"}}]}\n\n',
        b'data: {"id":"g1","model":"m-echo","choices":[{"delta":{},"finish_reason":"stop"}],'
        b'"usage":{"prompt_tokens":4,"completion_tokens":2,"is_byok":false}}\n\n',
        b"data: [DONE]\n\n",
    ]
    world.upstream.respond = _streamer(chunks)
    _s, _h, body = world.call(TARGET["openrouter"], headers=_headers("openrouter"),
                              body=_body("openrouter"))
    before, data = _split_receipt(body)
    assert before == b"".join(chunks)
    got = _verified(world, data)
    assert (got["input_tokens"], got["output_tokens"], got["streamed"]) == (4, 2, True)


def test_an_own_key_checked_stream_that_is_cut_has_no_receipt(world):
    chunks = [
        b'data: {"id":"g1","model":"m-echo","choices":[{"delta":{"content":"hi"}}]}\n\n',
        b'data: {"id":"g1","model":"m-echo","choices":[{"delta":{},"finish_reason":"stop"}],'
        b'"usage":{"prompt_tokens":4,"completion_tokens":2,"is_byok":true}}\n\n',
        b"data: [DONE]\n\n",
    ]
    world.upstream.respond = _streamer(chunks)
    conn = world.connect()
    try:
        conn.request("POST", TARGET["openrouter"], body=json.dumps(_body("openrouter")).encode(),
                     headers=_headers("openrouter"))
        resp = conn.getresponse()
        got = b""
        try:
            while True:
                part = resp.read1(65536)
                if not part:
                    break
                got += part
        except Exception:  # noqa: BLE001 - a cut stream ends without its final chunk
            pass
    finally:
        conn.close()
    assert b"fugal_relay_cut" in got and b"fugal_relay_receipt" not in got


# --- the readers, without a relay ------------------------------------------------


@pytest.mark.parametrize("wire,lines,expected", [
    ("openai", [OPENAI_STREAM[2], b"data: [DONE]\n\n"], ("m-echo", 120, 9, 100, 0)),
    # the last usage wins
    ("openai", [b'data: {"model":"a","usage":{"prompt_tokens":1,"completion_tokens":1}}\n\n',
                b'data: {"model":"b","usage":{"prompt_tokens":2,"completion_tokens":3}}\n\n'],
     ("b", 2, 3, 0, 0)),
    # a cache write reported in the prompt details
    ("openai", [b'data: {"model":"a","usage":{"prompt_tokens":50,"completion_tokens":1,'
                b'"prompt_tokens_details":{"cached_tokens":10,"cache_write_tokens":30}}}\n\n'],
     ("a", 50, 1, 10, 30)),
    # cache counts larger than the input are not a usage
    ("openai", [b'data: {"model":"a","usage":{"prompt_tokens":5,"completion_tokens":1,'
                b'"prompt_tokens_details":{"cached_tokens":10}}}\n\n'], None),
    ("openai", [b"data: not json\n\n", b"data: [DONE]\n\n"], None),
    # a message_delta that also carries the input counts replaces the start's
    ("anthropic", [b'data: {"type":"message_start","message":{"model":"c","usage":'
                   b'{"input_tokens":5,"output_tokens":1}}}\n\n',
                   b'data: {"type":"message_delta","usage":{"input_tokens":6,'
                   b'"cache_read_input_tokens":2,"output_tokens":9}}\n\n'],
     ("c", 8, 9, 2, 0)),
    ("anthropic", [b'data: {"type":"message_start","message":{"model":"c","usage":'
                   b'{"input_tokens":5,"output_tokens":1}}}\n\n'], None),
    ("gemini", [b'data: {"modelVersion":"g","usageMetadata":{"promptTokenCount":3,'
                b'"candidatesTokenCount":2,"toolUsePromptTokenCount":4}}\n\n'],
     ("g", 7, 2, 0, 0)),
])
def test_stream_usage_per_wire(wire, lines, expected):
    for split in (1, 7, 10**6):
        reader = receipt.StreamUsage(wire)
        data = b"".join(lines)
        for i in range(0, len(data), split):
            reader.feed(data[i:i + split])
        assert reader.result() == expected, split


def test_an_overlong_stream_line_is_skipped_not_read(monkeypatch):
    monkeypatch.setattr(receipt.StreamUsage, "MAX_LINE", 64)
    reader = receipt.StreamUsage("openai")
    long_usage = (b'data: {"model":"a","usage":{"prompt_tokens":1,"completion_tokens":1},'
                  b'"pad":"' + b"x" * 200 + b'"}\n\n')
    for i in range(0, len(long_usage), 16):
        reader.feed(long_usage[i:i + 16])
    assert reader.result() is None


@pytest.mark.parametrize("text,expected", [
    ("0", 0), ("27050", 27050), ("1" * 16, int("1" * 16)), ("", None), ("-1", None),
    ("+1", None), (" 1", None), ("1.0", None), ("1" * 17, None), (None, None), ("١", None)])
def test_the_epoch_header_is_decimal_digits_only(text, expected):
    assert receipt.parse_epoch(text) == expected


def test_the_receipt_constants_are_the_contracts():
    assert receipt.RECEIPT_DOMAIN == b"fugal-inference-receipt/2\n"
    assert contract.SCHEMA_RECEIPT == "fugal.inference.receipt/2"
    assert contract.RECEIPT_EVENT_NAME == b"fugal_relay_receipt"
    assert contract.H_EPOCH == "x-fugal-epoch"
    from fugal_subnet.inference.relay import server

    assert RELAY_VERSION == "2.1.0"
    assert server.RESERVED_EVENT_NAMES == {b"fugal_relay_cut", b"fugal_relay_receipt"}
    # the epoch header never goes upstream: only the listed headers do
    assert "x-fugal-epoch" not in server.FORWARD_REQUEST_HEADERS


def test_the_epoch_header_is_not_forwarded(world):
    world.upstream.respond = world.upstream.json_reply
    world.call(TARGET["openai"], headers=_headers("openai"), body=_body("openai", stream=False))
    assert not any(name.startswith("x-fugal") for name, _ in world.upstream.calls[-1]["headers"])
