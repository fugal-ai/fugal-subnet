"""A signed receipt of one reply: what the relay saw the upstream answer.

The receipt is the canonical JSON of

    {request_id, provider, upstream_host, model_echo, input_tokens,
     output_tokens, cache_creation_input_tokens, cache_read_input_tokens, ts}

signed by the TD's ed25519 key. The relay sends the signature in
`x-fugal-receipt` and the exact bytes it signed in `x-fugal-receipt-payload`,
both base64. `ts` is the relay's own clock in whole seconds.

A receipt is a response HEADER, so it exists only for a reply the relay holds
whole before it answers: an uncompressed JSON reply with status 200, up to
RECEIPT_MAX_BYTES. A streamed reply has none, since its token counts arrive
after the headers have gone. A reply that reports no usage, or reports one
this file cannot read as two non-negative integers, has none either: the
relay signs what the upstream said or nothing.

Which numbers are read, per wire shape. `input_tokens` is the whole billable
input and `output_tokens` the whole billable output, reasoning included;
the two cache counts are the parts of the input a provider reports outside
its own input count (zero where the provider counts cached input inside it):

    openai      model; usage.prompt_tokens and usage.completion_tokens, or
                usage.input_tokens and usage.output_tokens (reasoning and
                cached tokens are inside them)
    anthropic   model; input_tokens = usage.input_tokens
                + cache_creation_input_tokens + cache_read_input_tokens (the
                gateway's own Anthropic adapter's rule), each cache count
                also reported on its own; output_tokens (thinking inside)
    gemini      modelVersion; input = promptTokenCount (cached content
                inside) + toolUsePromptTokenCount when present; output =
                candidatesTokenCount + thoughtsTokenCount when present

Standard library only.
"""
from __future__ import annotations

import base64
import json
import time

from fugal_subnet.inference.relay.contract import canonical_json

# The largest reply held whole for a receipt. A larger one is passed through
# as a stream, without one.
RECEIPT_MAX_BYTES = 4 * 1024 * 1024
_MAX_TOKENS = 10**12
_MAX_ECHO_CHARS = 256


def _count(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= _MAX_TOKENS:
        return None
    return value


def read_usage(wire: str, body: bytes) -> tuple[str, int, int, int, int] | None:
    """(model echo, input tokens, output tokens, cache creation tokens, cache
    read tokens) of a whole JSON reply, or None when it does not report
    them."""
    try:
        doc = json.loads(body)
    except (ValueError, RecursionError):
        return None
    if not isinstance(doc, dict):
        return None
    if wire == "gemini":
        echo, usage = doc.get("modelVersion"), doc.get("usageMetadata")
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
    else:
        echo, usage = doc.get("model"), doc.get("usage")
        if not isinstance(usage, dict):
            return None
        names = [("input_tokens", "output_tokens")]
        if wire == "openai":
            names.insert(0, ("prompt_tokens", "completion_tokens"))
        tokens_in = tokens_out = None
        for name_in, name_out in names:
            if name_in in usage or name_out in usage:
                tokens_in, tokens_out = _count(usage.get(name_in)), _count(usage.get(name_out))
                break
    created = read = 0
    if wire == "anthropic":
        for name in ("cache_creation_input_tokens", "cache_read_input_tokens"):
            value = usage.get(name)
            if value is None:
                continue
            if _count(value) is None:
                return None
            if name.startswith("cache_creation"):
                created = value
            else:
                read = value
        if tokens_in is not None:
            tokens_in += created + read
    if tokens_in is None or tokens_out is None:
        return None
    if not isinstance(echo, str) or not 0 < len(echo) <= _MAX_ECHO_CHARS:
        return None
    return echo, tokens_in, tokens_out, created, read


def build(*, request_id: str, provider: str, upstream_host: str, model_echo: str,
          input_tokens: int, output_tokens: int, cache_creation_input_tokens: int = 0,
          cache_read_input_tokens: int = 0, ts: int | None = None) -> bytes:
    """The bytes a receipt's signature covers."""
    return canonical_json({
        "request_id": request_id,
        "provider": provider,
        "upstream_host": upstream_host,
        "model_echo": model_echo,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_creation_input_tokens": cache_creation_input_tokens,
        "cache_read_input_tokens": cache_read_input_tokens,
        "ts": int(time.time()) if ts is None else int(ts),
    })


def headers(payload: bytes, signature: bytes) -> tuple[str, str]:
    """(x-fugal-receipt, x-fugal-receipt-payload) values."""
    return base64.b64encode(signature).decode(), base64.b64encode(payload).decode()
