"""The canonical router input of protocol v6: one serializer, shared byte for byte with
fugal-core (both read tests/fixtures/v6_router_input_vectors.json).

A question (or a live request) is `messages` (OpenAI chat format, multi-turn allowed) and
`tools` (OpenAI function tool schemas). The router reads:

    [TOOLS: <name>, <name>, ...]
    <role>: <text>
    [CALL <name>] <arguments>          (one line per tool call an assistant turn made)
    <role>: <text>
    ...

lines joined by "\\n", in message order, tokenised with the pinned Qwen3.5-0.8B tokenizer
(tokenizer.json at the pinned revision; NFC; no special tokens added, and message text is
always encoded as text: a control-token string inside a message is split like any other
text). The ids the backbone reads are the window: all of them when there are at most W,
else ids[:W_HEAD_TOKENS] + ids[-(W - W_HEAD_TOKENS):], the setup at the start and the live
task at the end.

`in_tokens(q)` is the length of the whole tokenised PROMPT, untruncated and with every tool
schema in full (`prompt_text`: the canonical text followed by one `[SCHEMA] <canonical JSON>`
line per tool, in order). The window shows only the tools' names; the cost of a call is paid
on the whole prompt, schemas included, so the D21 per-question cost reads this count. It is
fixed at routing time and the same on every node.

The rules of `render`:
  - a tool's name is `tool["function"]["name"]` (OpenAI) or `tool["name"]`, in the order
    given; `[TOOLS: ]` when there are none;
  - a message's text is its `content`: a string; None (an assistant turn that only calls
    tools) is ""; a list of parts is the "\\n"-joined `text` of its {"type": "text"} parts
    (other parts carry nothing the router reads);
  - a tool call's name is `call["function"]["name"]` or `call["name"]`; its arguments are
    the string as given, or, when not a string, canonical JSON (sorted keys, no spaces,
    UTF-8);
  - anything else (a role that is not a string, a tool without a name, ...) is ValueError.

Pure and deterministic: no torch, no randomness, nothing read from the environment.
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from fugal_subnet.v6 import constants as K

SERIALIZER = "fugal-router-input-v6"
TOOLS_PREFIX = "[TOOLS: "
CALL_PREFIX = "[CALL "


def _canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _name_of(obj, what: str) -> str:
    if not isinstance(obj, dict):
        raise ValueError(f"a {what} must be an object")
    fn = obj.get("function")
    name = fn.get("name") if isinstance(fn, dict) else obj.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"a {what} must have a nonempty string name")
    return name


def tool_names(tools) -> list[str]:
    """The tools' names, in the order given."""
    if tools is None:
        return []
    if not isinstance(tools, (list, tuple)):
        raise ValueError("tools must be a list")
    return [_name_of(t, "tool") for t in tools]


def content_text(content) -> str:
    """A message's text (module docstring)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts = []
        for part in content:
            if not isinstance(part, dict):
                raise ValueError("a content part must be an object")
            if part.get("type") == "text":
                text = part.get("text")
                if not isinstance(text, str):
                    raise ValueError("a text part must carry a string")
                parts.append(text)
        return "\n".join(parts)
    raise ValueError("content must be a string, a list of parts or null")


def _call_line(call) -> str:
    name = _name_of(call, "tool call")
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    args = fn.get("arguments", "")
    if args is None:
        args = ""
    if not isinstance(args, str):
        args = _canonical_json(args)
    return f"{CALL_PREFIX}{name}] {args}"


def render(messages, tools=None) -> str:
    """The canonical text of a conversation (module docstring)."""
    if not isinstance(messages, (list, tuple)) or not messages:
        raise ValueError("messages must be a nonempty list")
    lines = [TOOLS_PREFIX + ", ".join(tool_names(tools)) + "]"]
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError("a message must be an object")
        role = m.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("a message must have a nonempty string role")
        lines.append(f"{role}: {content_text(m.get('content'))}")
        calls = m.get("tool_calls")
        if calls is not None:
            if not isinstance(calls, (list, tuple)):
                raise ValueError("tool_calls must be a list")
            lines.extend(_call_line(c) for c in calls)
    return "\n".join(lines)


def render_question(question: dict) -> str:
    """`render` of a question row (SCHEMA-v6 section 1) or a request: its `messages` and
    `tools`."""
    if not isinstance(question, dict):
        raise ValueError("a question must be an object")
    return render(question.get("messages"), question.get("tools"))


SCHEMA_PREFIX = "[SCHEMA] "


def prompt_text(question: dict) -> str:
    """The text `in_tokens` counts: `render_question`, then one `[SCHEMA] <canonical JSON>`
    line per tool in the order given (the full schema the call sends)."""
    text = render_question(question)
    tools = question.get("tools") or []
    tool_names(tools)                     # the same refusals as render
    return text + "".join("\n" + SCHEMA_PREFIX + _canonical_json(t) for t in tools)


# --- tokens --------------------------------------------------------------------------------


def load_tokenizer(path):
    """The pinned tokenizer (`tokenizers.Tokenizer` from tokenizer.json at `path`, a file or
    the backbone directory), set to encode message text as text, with no truncation or
    padding. The caller checks the file's hash (v6/backbone.check_files)."""
    from tokenizers import Tokenizer

    p = Path(path)
    if p.is_dir():
        p = p / "tokenizer.json"
    tok = Tokenizer.from_file(str(p))
    tok.no_truncation()
    tok.no_padding()
    tok.encode_special_tokens = True
    return tok


def token_ids(text: str, tokenizer) -> list[int]:
    """Every token id of `text` (no special tokens added; control-token strings split)."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if not getattr(tokenizer, "encode_special_tokens", False):
        raise ValueError("the tokenizer must encode special-token strings as text "
                         "(router_input.load_tokenizer)")
    return list(tokenizer.encode(text, add_special_tokens=False).ids)


def window(ids, w: int | None = None, head: int = K.W_HEAD_TOKENS) -> list[int]:
    """The ids the backbone reads: all of them when there are at most `w` (default
    W_TOKENS), else the first `head` and the last `w - head`."""
    w = K.W_TOKENS if w is None else int(w)
    if not 0 < head < w:
        raise ValueError("the window's head part must be shorter than the window")
    ids = list(ids)
    if len(ids) <= w:
        return ids
    return ids[:head] + ids[len(ids) - (w - head):]


def encode(question: dict, tokenizer, w: int | None = None) -> tuple[list[int], int]:
    """(the window's ids, in_tokens) of a question or request."""
    ids = token_ids(render_question(question), tokenizer)
    return window(ids, w), in_tokens(question, tokenizer)


def in_tokens(question: dict, tokenizer) -> int:
    """The length of the whole tokenised prompt, tool schemas included (`prompt_text`)."""
    return len(token_ids(prompt_text(question), tokenizer))


# --- the extra inputs (only when the pilot ships them) ---------------------------------------


def turns(question: dict) -> int:
    """The number of user turns in the conversation."""
    return sum(1 for m in question.get("messages") or () if isinstance(m, dict)
               and m.get("role") == "user")


def floor_log2_scaled(n: int, steps: int = K.LOG2_STEPS) -> int:
    """floor(steps * log2(n)) for n >= 1, exactly: the bit length of n^steps, minus one."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive integer")
    return (n ** steps).bit_length() - 1


def extra_inputs_exact(question: dict, n_tokens: int) -> tuple[Fraction, Fraction, Fraction]:
    """The three extra inputs as exact rationals in [0, 1]: log2(in_tokens) (to
    1/LOG2_STEPS) over LOG2_TOKENS_MAX, user turns over TURNS_MAX, tools over TOOLS_MAX,
    each capped at 1."""
    lg = Fraction(floor_log2_scaled(max(int(n_tokens), 1)), K.LOG2_STEPS * K.LOG2_TOKENS_MAX)
    tu = Fraction(min(turns(question), K.TURNS_MAX), K.TURNS_MAX)
    to = Fraction(min(len(tool_names(question.get("tools"))), K.TOOLS_MAX), K.TOOLS_MAX)
    return (min(lg, Fraction(1)), tu, to)


def extra_inputs(question: dict, n_tokens: int):
    """`extra_inputs_exact` as float32: each rational rounded to a double (Python's correctly
    rounded Fraction conversion), then to binary32 (IEEE round-to-nearest-even), so the
    same bits on every IEEE-754 host."""
    import numpy as np

    return np.array([float(x) for x in extra_inputs_exact(question, n_tokens)],
                    dtype=np.float32)
