"""A signed receipt of one reply: what the relay saw the upstream answer.

Relay 2.0 receipts (schema `fugal.inference.receipt/2`). The payload is the
canonical JSON of exactly these fields (FIELDS):

    schema, relay_version, hotkey, td_pubkey, epoch_index, request_id,
    provider, upstream_host, model_requested, model_echo, streamed, status,
    input_tokens, output_tokens, cache_read_input_tokens,
    cache_creation_input_tokens, body_sha256, body_bytes, ts

and the signature is ed25519 by the TD key over RECEIPT_DOMAIN + payload. The
TD key is the one bound into the relay's attestation, so a receipt can be
checked by anyone who holds that attestation, not only by the gateway that
asked for it.

How a receipt travels:

- a whole JSON reply (status 200, uncompressed, up to RECEIPT_MAX_BYTES):
  response headers `x-fugal-receipt` (the signature) and
  `x-fugal-receipt-payload` (the exact payload bytes), both base64;
- an SSE stream: one `event: fugal_relay_receipt` written after the
  upstream's last byte, whose data is the canonical JSON of
  {"payload": <base64>, "signature": <base64>} (`stream_event`).

`body_sha256` and `body_bytes` cover the reply body exactly as the relay sent
it, before the receipt. A reply with no usage, or a usage this file cannot
read as non-negative integers, has no receipt: the relay signs what the
upstream said or nothing.

Token counts mean the same on every wire: `input_tokens` is every billable
input token, cached reads and cache writes included;
`cache_read_input_tokens` and `cache_creation_input_tokens` are the parts of
it read from and written to the provider's cache (their sum is never more
than `input_tokens`); `output_tokens` is every billable output token,
reasoning included. Per wire:

    openai      model; usage.prompt_tokens / completion_tokens (or
                input_tokens / output_tokens); cache read =
                prompt_tokens_details.cached_tokens (or
                input_tokens_details.cached_tokens); cache write =
                prompt_tokens_details.cache_write_tokens
    anthropic   model; input = usage.input_tokens + cache_creation_input_tokens
                + cache_read_input_tokens; output = output_tokens
    gemini      modelVersion; input = promptTokenCount (+
                toolUsePromptTokenCount); cache read = cachedContentTokenCount;
                output = candidatesTokenCount (+ thoughtsTokenCount)

A stream is read as it passes (`StreamUsage`): openai's last chunk with a
usage object, anthropic's message_start then its last message_delta (a count
the delta carries replaces the start's), gemini's last usageMetadata.

Standard library only.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import time

from fugal_subnet.inference.relay.contract import (
    RECEIPT_EVENT_NAME,
    SCHEMA_RECEIPT,
    canonical_json,
)

# What the TD key signs: this prefix, then the payload bytes.
RECEIPT_DOMAIN = b"fugal-inference-receipt/2\n"

# The largest reply held whole for a receipt. A larger one is passed through
# as a stream, without one.
RECEIPT_MAX_BYTES = 4 * 1024 * 1024
_MAX_TOKENS = 10**12
_MAX_ECHO_CHARS = 256
_EPOCH = re.compile(r"[0-9]{1,16}")
_LINE_BREAK = re.compile(rb"\r\n|\r|\n")

FIELDS = ("schema", "relay_version", "hotkey", "td_pubkey", "epoch_index", "request_id",
          "provider", "upstream_host", "model_requested", "model_echo", "streamed", "status",
          "input_tokens", "output_tokens", "cache_read_input_tokens",
          "cache_creation_input_tokens", "body_sha256", "body_bytes", "ts")


def parse_epoch(text) -> int | None:
    """The `x-fugal-epoch` header as an epoch index: 1 to 16 decimal digits,
    nothing else. None for anything else (and then no receipt is made)."""
    if not isinstance(text, str) or not _EPOCH.fullmatch(text):
        return None
    return int(text)


def _count(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _MAX_TOKENS:
        return None
    return value


_BAD = object()


def _optional(obj, *path):
    """An optional count at `path` inside `obj`: 0 when absent (or null), the
    count when it is one, _BAD when it is there and not a count."""
    for name in path:
        if not isinstance(obj, dict):
            return 0
        obj = obj.get(name)
    if obj is None:
        return 0
    value = _count(obj)
    return _BAD if value is None else value


class Usage(tuple):
    """(model echo, input, output, cache read, cache creation)."""

    __slots__ = ()

    def __new__(cls, echo, tokens_in, tokens_out, cache_read, cache_created):
        return super().__new__(cls, (echo, tokens_in, tokens_out, cache_read, cache_created))

    echo = property(lambda self: self[0])
    input_tokens = property(lambda self: self[1])
    output_tokens = property(lambda self: self[2])
    cache_read = property(lambda self: self[3])
    cache_created = property(lambda self: self[4])


def _checked(echo, tokens_in, tokens_out, cache_read, cache_created) -> Usage | None:
    if tokens_in is None or tokens_out is None or cache_read is _BAD or cache_created is _BAD:
        return None
    if not isinstance(echo, str) or not 0 < len(echo) <= _MAX_ECHO_CHARS:
        return None
    if cache_read + cache_created > tokens_in or tokens_in > _MAX_TOKENS:
        return None
    return Usage(echo, tokens_in, tokens_out, cache_read, cache_created)


def _openai(echo, usage) -> Usage | None:
    if not isinstance(usage, dict):
        return None
    tokens_in = tokens_out = None
    for name_in, name_out in (("prompt_tokens", "completion_tokens"),
                              ("input_tokens", "output_tokens")):
        if name_in in usage or name_out in usage:
            tokens_in, tokens_out = _count(usage.get(name_in)), _count(usage.get(name_out))
            break
    details = "prompt_tokens_details" if usage.get("prompt_tokens_details") is not None \
        else "input_tokens_details"
    cache_read = _optional(usage, details, "cached_tokens")
    cache_created = _optional(usage, "prompt_tokens_details", "cache_write_tokens")
    return _checked(echo, tokens_in, tokens_out, cache_read, cache_created)


def _anthropic(echo, usage) -> Usage | None:
    if not isinstance(usage, dict):
        return None
    created = _optional(usage, "cache_creation_input_tokens")
    read = _optional(usage, "cache_read_input_tokens")
    tokens_in = _count(usage.get("input_tokens"))
    if tokens_in is not None and created is not _BAD and read is not _BAD:
        tokens_in += created + read
    return _checked(echo, tokens_in, _count(usage.get("output_tokens")), read, created)


def _gemini(echo, usage) -> Usage | None:
    if not isinstance(usage, dict):
        return None
    tokens_in = _count(usage.get("promptTokenCount"))
    tool_use = usage.get("toolUsePromptTokenCount")
    if tool_use is not None:
        tool_use = _count(tool_use)
        if tool_use is None or tokens_in is None:
            return None
        tokens_in += tool_use
    tokens_out = _count(usage.get("candidatesTokenCount"))
    thoughts = usage.get("thoughtsTokenCount")
    if thoughts is not None:
        thoughts = _count(thoughts)
        if thoughts is None or tokens_out is None:
            return None
        tokens_out += thoughts
    return _checked(echo, tokens_in, tokens_out, _optional(usage, "cachedContentTokenCount"), 0)


def usage_of(wire: str, doc) -> Usage | None:
    """The usage a whole reply document reports, or None."""
    if not isinstance(doc, dict):
        return None
    if wire == "gemini":
        return _gemini(doc.get("modelVersion"), doc.get("usageMetadata"))
    if wire == "anthropic":
        return _anthropic(doc.get("model"), doc.get("usage"))
    return _openai(doc.get("model"), doc.get("usage"))


def read_usage(wire: str, body: bytes) -> Usage | None:
    """(model echo, input tokens, output tokens, cache read tokens, cache
    creation tokens) of a whole JSON reply, or None when it does not report
    them."""
    try:
        doc = json.loads(body)
    except (ValueError, RecursionError):
        return None
    return usage_of(wire, doc)


class StreamUsage:
    """The usage of an SSE stream, read line by line as it passes.

    `feed` takes the bytes as sent, split anywhere; `result()` is the Usage
    once the stream has ended, or None when it reported none or one this
    class cannot read. Each `data:` line is parsed as JSON on its own;
    `[DONE]` and lines that are not JSON are skipped. A line longer than
    MAX_LINE is dropped unread."""

    MAX_LINE = 4 * 1024 * 1024

    def __init__(self, wire: str) -> None:
        self.wire = wire
        self._pending = b""
        self._skipping = False
        self._usage: Usage | None = None
        self._model = None
        self._start: dict | None = None     # anthropic: message_start's usage
        self._delta: dict | None = None     # anthropic: the counts deltas carried

    def feed(self, data: bytes) -> None:
        if not data:
            return
        lines = _LINE_BREAK.split(self._pending + data)
        self._pending = lines.pop()
        for line in lines:
            if self._skipping:
                self._skipping = False
                continue
            self._line(line)
        if len(self._pending) > self.MAX_LINE:
            self._pending, self._skipping = b"", True

    def _line(self, line: bytes) -> None:
        if not line.startswith(b"data:") or len(line) > self.MAX_LINE:
            return
        payload = line[5:].strip()
        if not payload or payload == b"[DONE]":
            return
        try:
            doc = json.loads(payload)
        except (ValueError, RecursionError):
            return
        if not isinstance(doc, dict):
            return
        if self.wire == "anthropic":
            kind = doc.get("type")
            if kind == "message_start" and isinstance(doc.get("message"), dict):
                self._model = doc["message"].get("model")
                usage = doc["message"].get("usage")
                self._start = dict(usage) if isinstance(usage, dict) else None
            elif kind == "message_delta" and isinstance(doc.get("usage"), dict):
                self._delta = {**(self._delta or {}),
                               **{k: v for k, v in doc["usage"].items() if v is not None}}
        elif self.wire == "gemini":
            if doc.get("usageMetadata") is not None:
                self._usage = _gemini(doc.get("modelVersion"), doc.get("usageMetadata"))
        elif doc.get("usage") is not None:
            self._usage = _openai(doc.get("model"), doc.get("usage"))

    def result(self) -> Usage | None:
        if self._pending and not self._skipping:
            self._line(self._pending)
        self._pending = b""
        if self.wire != "anthropic":
            return self._usage
        if self._start is None or self._delta is None or "output_tokens" not in self._delta:
            return None
        return _anthropic(self._model, {**self._start, **self._delta})


def build(*, hotkey: str, td_pubkey: str, epoch_index: int, request_id: str, provider: str,
          upstream_host: str, model_requested: str, model_echo: str, streamed: bool,
          input_tokens: int, output_tokens: int, cache_read_input_tokens: int,
          cache_creation_input_tokens: int, body_sha256: str, body_bytes: int,
          relay_version: str, status: int = 200, ts: int | None = None) -> bytes:
    """The payload bytes: what the signature covers after RECEIPT_DOMAIN."""
    return canonical_json({
        "schema": SCHEMA_RECEIPT,
        "relay_version": relay_version,
        "hotkey": hotkey,
        "td_pubkey": td_pubkey,
        "epoch_index": int(epoch_index),
        "request_id": request_id,
        "provider": provider,
        "upstream_host": upstream_host,
        "model_requested": model_requested,
        "model_echo": model_echo,
        "streamed": bool(streamed),
        "status": int(status),
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "cache_read_input_tokens": int(cache_read_input_tokens),
        "cache_creation_input_tokens": int(cache_creation_input_tokens),
        "body_sha256": body_sha256,
        "body_bytes": int(body_bytes),
        "ts": int(time.time()) if ts is None else int(ts),
    })


def message(payload: bytes) -> bytes:
    """What the TD key signs for `payload`."""
    return RECEIPT_DOMAIN + payload


def headers(payload: bytes, signature: bytes) -> tuple[str, str]:
    """(x-fugal-receipt, x-fugal-receipt-payload) values."""
    return base64.b64encode(signature).decode(), base64.b64encode(payload).decode()


def stream_event(payload: bytes, signature: bytes, sent_tail: bytes) -> bytes:
    """The SSE receipt event, with one leading newline when the bytes already
    sent (`sent_tail`: their last two, or fewer) do not end in a blank line."""
    data = canonical_json({"payload": base64.b64encode(payload).decode(),
                           "signature": base64.b64encode(signature).decode()})
    event = b"event: " + RECEIPT_EVENT_NAME + b"\ndata: " + data + b"\n\n"
    return event if sent_tail.endswith(b"\n\n") else b"\n" + event


class BodyHash:
    """sha256, length and last two bytes of a reply body as it is sent."""

    def __init__(self) -> None:
        self._h = hashlib.sha256()
        self.size = 0
        self.tail = b""

    def update(self, data: bytes) -> None:
        if data:
            self._h.update(data)
            self.size += len(data)
            self.tail = (self.tail + data)[-2:]

    def hexdigest(self) -> str:
        return self._h.hexdigest()
