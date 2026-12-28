"""Shared helpers for the v6 data tooling: canonical JSON, question ids, row checks.

Formats follow the v6 schema. Nothing here is consensus code; the validator's
own checks live in `fugal_subnet/v6/`. Where both compute the same thing (the
canonical row, the question id, the row hash) they must agree byte for byte,
and `tests/test_v6_data_common.py` pins golden values for that.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from fractions import Fraction

FAMILIES = ("tool", "patch", "chat", "code", "reason")
ROLES = ("system", "user", "assistant", "tool")
GRADER_KINDS = ("tool_call", "abstain", "patch", "code_io", "constraints", "exact")
CONSTRAINT_TYPES = ("json_schema", "max_words", "min_words", "contains", "not_contains",
                    "regex", "sections", "keeps_fact")

# D23's starting mix, in parts per million: ~35% tool turns, ~25% repo work,
# ~25% chat and structured output, ~15% standalone code and hard reasoning
# (split 9 / 6 here). A batch builder replaces these with the gateway's
# request shares (D16).
DEFAULT_FAMILY_PPM = {"tool": 350_000, "patch": 250_000, "chat": 250_000,
                      "code": 90_000, "reason": 60_000}

# Prompt length buckets (tokens). Requests on the gateway are counted in the
# same buckets, never by text. The last bucket ends at the batch prompt cap
# (D34: 80,000 by the pinned tokenizer; fugal_subnet.v6.constants.PROMPT_MAX_TOKENS).
PROMPT_TOKEN_CAP = 80_000
LENGTH_BUCKETS = (("short", 0, 2_000), ("medium", 2_000, 6_000),
                  ("long", 6_000, 20_000), ("xlong", 20_000, PROMPT_TOKEN_CAP))
# D34: a heavy-tailed chat + agent mix, not uniform padding. Each family has its own length
# weights (parts per million): chat turns and standalone code/reasoning are mostly short;
# agent work (tool turns, repo tasks) mostly 2k-6k with a 20k-80k tail. Within a bucket a
# length is drawn log-uniformly. A batch builder replaces these with the gateway's request
# shares per length bucket ({bucket: share} for every family, or {family: {bucket: share}}).
DEFAULT_BUCKET_PPM_BY_FAMILY = {
    "chat": {"short": 700_000, "medium": 200_000, "long": 70_000, "xlong": 30_000},
    "tool": {"short": 250_000, "medium": 450_000, "long": 180_000, "xlong": 120_000},
    "patch": {"short": 150_000, "medium": 450_000, "long": 230_000, "xlong": 170_000},
    "code": {"short": 600_000, "medium": 300_000, "long": 70_000, "xlong": 30_000},
    "reason": {"short": 700_000, "medium": 250_000, "long": 40_000, "xlong": 10_000},
}
# The whole batch's length mix at the default family mix (what the build record compares to).
DEFAULT_BUCKET_PPM = {b: sum(DEFAULT_FAMILY_PPM[f] * DEFAULT_BUCKET_PPM_BY_FAMILY[f][b]
                             for f in DEFAULT_FAMILY_PPM) // 1_000_000
                      for b, _lo, _hi in LENGTH_BUCKETS}

# D37 (board log 57): generators left out of batch 1 until their prompts are fixed. The pilot's
# grader audit found their prompts ambiguous (a fair model can reasonably answer otherwise), which
# no grader change can cure. This is build configuration, not deletion: the generators stay
# registered and self-tested, and `build_batch.py --include-held-out` puts them back.
BATCH1_HELD_OUT = ("tool.browser_click_row", "tool.write_pin_file")

# D16: public seeds only under these licences (SPDX ids).
ALLOWED_SPDX = ("Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0", "CC0-1.0")

_SOURCE_RE = re.compile(r"^(generated|public:[A-Za-z0-9._/@+-]{1,128})$")


def canonical(obj) -> str:
    """The schema's canonical JSON text."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_bytes(obj) -> bytes:
    return canonical(obj).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_qid(row: dict) -> str:
    """sha256 of the canonical row without `qid` and `in_tokens` (schema section 1)."""
    body = {k: v for k, v in row.items() if k not in ("qid", "in_tokens")}
    return sha256_hex(canonical_bytes(body))


def finalize_row(row: dict, in_tokens: int | None = None) -> dict:
    """A copy of `row` with its qid set (and in_tokens, when given)."""
    out = {k: v for k, v in row.items() if k not in ("qid", "in_tokens")}
    out["qid"] = compute_qid(out)
    if in_tokens is not None:
        out["in_tokens"] = int(in_tokens)
    return out


def row_hash(row: dict, emb_f32_le: bytes, salt: bytes) -> bytes:
    """H[i] = sha256(salt_i || qid || canonical_row || emb_f32_le) (schema section 3): the
    consensus function itself (fugal_subnet.v6.batch.row_hash), so builder and validators
    cannot drift apart."""
    from fugal_subnet.v6 import batch as B
    return B.row_hash(row, emb_f32_le, salt)


def row_salt(seed: bytes, index: int) -> bytes:
    """salt_i of the batch built from `seed` (fugal_subnet.v6.batch.row_salt)."""
    from fugal_subnet.v6 import batch as B
    return B.row_salt(seed, index)


def bucket_of(tokens: int) -> str:
    for name, lo, hi in LENGTH_BUCKETS:
        if lo <= tokens < hi:
            return name
    return LENGTH_BUCKETS[-1][0]


def split_counts(total: int, weights: dict) -> dict:
    """Largest-remainder apportionment of `total` by `weights` (exact, by Fraction)."""
    keys = sorted(weights)
    if total < 0 or any(weights[k] < 0 for k in keys):
        raise ValueError("negative count or weight")
    s = sum(Fraction(weights[k]) for k in keys)
    if s <= 0:
        raise ValueError("weights sum to zero")
    quotas = {k: Fraction(weights[k]) * total / s for k in keys}
    counts = {k: math.floor(q) for k, q in quotas.items()}
    left = total - sum(counts.values())
    for k in sorted(keys, key=lambda k: (-(quotas[k] - counts[k]), k))[:left]:
        counts[k] += 1
    return counts


def to_ppm(weights: dict) -> dict:
    """Normalise weights to integer parts per million that sum to exactly 1,000,000."""
    return split_counts(1_000_000, weights)


def check_answer(ans: dict) -> None:
    """The canonical answer shape: {"content": str, "tool_calls": [{"name", "arguments"}]}."""
    if not isinstance(ans, dict) or set(ans) != {"content", "tool_calls"}:
        raise ValueError("answer must be {content, tool_calls}")
    if not isinstance(ans["content"], str) or not isinstance(ans["tool_calls"], list):
        raise ValueError("bad answer types")
    for c in ans["tool_calls"]:
        if not isinstance(c, dict) or set(c) != {"name", "arguments"}:
            raise ValueError("tool call must be {name, arguments}")
        if not isinstance(c["name"], str) or not isinstance(c["arguments"], dict):
            raise ValueError("bad tool call types")


def answer(content: str = "", calls=()) -> dict:
    """Build a canonical answer."""
    return {"content": content, "tool_calls": [{"name": n, "arguments": a} for n, a in calls]}


def validate_row(row: dict, *, require_final: bool = True) -> None:
    """Raise ValueError unless `row` follows schema sections 1 and 2."""
    need = {"family", "source", "messages", "tools", "grader"}
    if require_final:
        need |= {"qid", "in_tokens"}
    missing = need - set(row)
    if missing:
        raise ValueError(f"row is missing {sorted(missing)}")
    extra = set(row) - need - {"qid", "in_tokens"}
    if extra:
        raise ValueError(f"row has unknown keys {sorted(extra)}")
    if row["family"] not in FAMILIES:
        raise ValueError(f"bad family {row['family']!r}")
    if not isinstance(row["source"], str) or not _SOURCE_RE.match(row["source"]):
        raise ValueError(f"bad source {row['source']!r}")
    msgs = row["messages"]
    if not isinstance(msgs, list) or not msgs:
        raise ValueError("messages must be a non-empty list")
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ROLES:
            raise ValueError("bad message role")
        if not isinstance(m.get("content"), str):
            raise ValueError("message content must be a string")
        allowed = {"role", "content"}
        if m["role"] == "assistant":
            allowed |= {"tool_calls"}
        if m["role"] == "tool":
            allowed |= {"tool_call_id"}
            if not isinstance(m.get("tool_call_id"), str):
                raise ValueError("tool message needs tool_call_id")
        if set(m) - allowed:
            raise ValueError(f"message has unknown keys {sorted(set(m) - allowed)}")
    if msgs[-1]["role"] not in ("user", "tool"):
        raise ValueError("the last message must be the turn the model answers (user or tool)")
    _check_tool_ids(msgs)
    tools = row["tools"]
    if not isinstance(tools, list):
        raise ValueError("tools must be a list")
    names = []
    for t in tools:
        if (not isinstance(t, dict) or t.get("type") != "function"
                or not isinstance(t.get("function"), dict)
                or not isinstance(t["function"].get("name"), str)
                or not isinstance(t["function"].get("parameters"), dict)):
            raise ValueError("tools must be OpenAI function tool schemas")
        names.append(t["function"]["name"])
    if len(set(names)) != len(names):
        raise ValueError("duplicate tool names")
    _check_grader(row["grader"], set(names))
    if require_final:
        if row["qid"] != compute_qid(row):
            raise ValueError("qid does not match the row")
        if not isinstance(row["in_tokens"], int) or not 0 < row["in_tokens"] <= PROMPT_TOKEN_CAP:
            raise ValueError("in_tokens out of range")


def _check_tool_ids(msgs) -> None:
    open_ids: set[str] = set()
    for m in msgs:
        if m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                if (not isinstance(c, dict) or c.get("type") != "function"
                        or not isinstance(c.get("id"), str)
                        or not isinstance(c.get("function", {}).get("name"), str)
                        or not isinstance(c["function"].get("arguments"), str)):
                    raise ValueError("assistant tool_calls must be OpenAI-format calls")
                json.loads(c["function"]["arguments"])
                open_ids.add(c["id"])
        elif m["role"] == "tool":
            if m["tool_call_id"] not in open_ids:
                raise ValueError("tool message answers no earlier call")


def _check_expectation(e, tool_names: set) -> None:
    """One tool_call expectation (an `expect` or a `forbid` entry)."""
    if e["name"] not in tool_names:
        raise ValueError(f"expected tool {e['name']!r} is not offered")
    if set(e["match"]) != set(e["arguments"]):
        raise ValueError("match keys must equal argument keys")
    for how in e["match"].values():
        if how not in ("exact", "normalized", "any") and not how.startswith("regex:"):
            raise ValueError(f"bad match {how!r}")
        if how.startswith("regex:"):
            re.compile(how[6:])


def _check_forbid(g, tool_names: set) -> None:
    """The optional `forbid` list of a tool_call or abstain grader: expectations in the
    `expect` shape; a call matching one grades the answer 0."""
    if "forbid" not in g:
        return
    if not isinstance(g["forbid"], list):
        raise ValueError("forbid must be a list")
    for e in g["forbid"]:
        _check_expectation(e, tool_names)


def _check_grader(g, tool_names: set) -> None:
    if not isinstance(g, dict) or g.get("kind") not in GRADER_KINDS:
        raise ValueError("bad grader kind")
    kind = g["kind"]
    if kind == "tool_call":
        if (set(g) - {"forbid"} != {"kind", "expect", "order", "allow_extra"}
                or g["order"] not in ("exact", "any")):
            raise ValueError("bad tool_call grader")
        if not g["expect"]:
            raise ValueError("tool_call grader expects nothing")
        for e in g["expect"]:
            _check_expectation(e, tool_names)
        _check_forbid(g, tool_names)
    elif kind == "abstain":
        if set(g) - {"forbid", "read_only_ok"} != {"kind", "forbid_tools", "require_regex"}:
            raise ValueError("bad abstain grader")
        if not isinstance(g.get("read_only_ok", False), bool):
            raise ValueError("read_only_ok must be a bool")
        _check_forbid(g, tool_names)
        if g["forbid_tools"] != "any" and not isinstance(g["forbid_tools"], list):
            raise ValueError("forbid_tools must be a list or 'any'")
        if g["require_regex"] is not None:
            re.compile(g["require_regex"])
    elif kind == "patch":
        if set(g) != {"kind", "files", "tests", "format"} or g["format"] not in ("unified_diff", "full_files"):
            raise ValueError("bad patch grader")
    elif kind == "code_io":
        if set(g) != {"kind", "entry", "tests"} or not g["tests"]:
            raise ValueError("bad code_io grader")
        if g["entry"] != "stdin" and not re.fullmatch(r"function:[A-Za-z_]\w*", g["entry"]):
            raise ValueError("bad code_io entry")
    elif kind == "constraints":
        if set(g) != {"kind", "checks"} or not g["checks"]:
            raise ValueError("bad constraints grader")
        for c in g["checks"]:
            if c.get("type") not in CONSTRAINT_TYPES:
                raise ValueError(f"bad check type {c.get('type')!r}")
            if c["type"] == "regex":
                re.compile(c["pattern"])
            if "until" in c:
                if not isinstance(c["until"], str):
                    raise ValueError("a check's until must be a regex")
                re.compile(c["until"])
    elif kind == "exact":
        if set(g) != {"kind", "answer", "normalize"} or g["normalize"] not in ("number", "text", "choice"):
            raise ValueError("bad exact grader")
