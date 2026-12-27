"""Every regular expression a generator puts in a grader must run in time linear in the
answer: the TD grades answers that come from an upstream, up to graders_v6's content bound.

`check(grader)` finds each regex the grader will run on an answer (tool-call and abstain
`regex:` matches in `expect` and `forbid`, an abstain `require_regex`, constraint `regex`
checks and `until` scopes, json_schema `pattern`s) and
times re.search on inputs built to make a backtracking pattern slow: long runs of one
character, and the pattern's own literal fragments repeated, at growing sizes. A pattern
whose search time grows faster than linearly in the input (GROWTH_MAX), or that is slow
outright (ABSOLUTE_S), is refused (SlowRegex). Patterns are
cached by shape (word and number literals collapsed), so a batch pays for each shape once.
"""
from __future__ import annotations

import re
import time

SIZES = (4_000, 16_000, 64_000)
# A probe is slow when its search time grows faster than its input: more than GROWTH_MAX
# times longer for an input four times as long (linear is ~4, quadratic ~16), once it takes
# over MEASURABLE_S; or when it takes over ABSOLUTE_S at all. Growth, not a fixed time, so a
# loaded machine does not refuse a linear pattern.
GROWTH_MAX = 8.0
MEASURABLE_S = 0.1
ABSOLUTE_S = 2.0
RUNS = (" ", "\t", "\n", "a", "0", "-", ".", '"', "*")
_SHAPE_OK: dict[str, bool] = {}


class SlowRegex(ValueError):
    """A grader regex whose search time grows faster than the answer."""


def grader_regexes(grader) -> list[str]:
    """Every regex `grader` (a schema section 2 grader) runs on an answer."""
    out: list[str] = []
    kind = grader.get("kind") if isinstance(grader, dict) else None
    if kind in ("tool_call", "abstain"):
        for exp in (grader.get("expect") or []) + (grader.get("forbid") or []):
            for how in (exp.get("match") or {}).values():
                if isinstance(how, str) and how.startswith("regex:"):
                    out.append(how[6:])
    if kind == "abstain":
        if isinstance(grader.get("require_regex"), str):
            out.append(grader["require_regex"])
    elif kind == "constraints":
        for c in grader.get("checks") or []:
            if isinstance(c.get("until"), str):
                out.append(c["until"])
            if c.get("type") == "regex":
                out.append(c["pattern"])
            elif c.get("type") == "json_schema":
                out.extend(_schema_patterns(c.get("schema")))
    return out


def _schema_patterns(schema) -> list[str]:
    out: list[str] = []
    if isinstance(schema, dict):
        if isinstance(schema.get("pattern"), str):
            out.append(schema["pattern"])
        for v in schema.values():
            if isinstance(v, (dict, list)):
                out.extend(_schema_patterns(v))
    elif isinstance(schema, list):
        for v in schema:
            out.extend(_schema_patterns(v))
    return out


def shape(pattern: str) -> str:
    """The pattern with word and number literals (two or more characters, not an escape)
    collapsed to one letter: patterns that differ only in names and values share a shape."""
    return re.sub(r"(?<!\\)\w{2,}", "w", pattern)


_META = re.compile(r"\(\?[a-zA-Z]+\)|\(\?(?:<?[=!]|:)|\\[sSdDwWbBAZ]|[\^$()\[\]{}*+?]")


def fragments(pattern: str) -> list[str]:
    """The pattern's literal text, alternative by alternative, with its syntax blanked out,
    and each prefix of it that ends where syntax was (an approximation that keeps quoted
    names, keys and words as an answer would hold them; a prefix is what makes a pattern
    start a match it then cannot finish)."""
    out: list[str] = []
    for alt in pattern.split("|"):
        text = re.sub(r"\\(.)", r"\1", _META.sub("\0", alt))
        parts = [x for x in text.split("\0") if x.strip()]
        for k in range(1, len(parts) + 1):
            frag = " ".join(x.strip() for x in parts[:k])
            if frag and frag not in out:
                out.append(frag)
    return out[:16]


def probes(pattern: str, size: int) -> list[str]:
    ps = [c * size for c in RUNS]
    for frag in fragments(pattern):
        for unit in (frag, frag + " ", frag + "\n", frag + ", "):
            ps.append((unit * (size // max(1, len(unit)) + 1))[:size])
    return ps


def _timed(rx, text: str, repeat: int = 1) -> float:
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        rx.search(text)
        best = min(best, time.perf_counter() - t0)
    return best


def check_pattern(pattern: str) -> None:
    """SlowRegex unless every probe search of `pattern` grows about linearly with its input
    (module docstring). A probe that looks slow is timed again, with the same probe at the
    previous size, before the pattern is refused: a busy machine is not a slow pattern."""
    key = shape(pattern)
    if _SHAPE_OK.get(key):
        return
    rx = re.compile(pattern)
    prev_size, prev = None, None
    for size in SIZES:
        texts = probes(pattern, size)
        times = []
        for j, text in enumerate(texts):
            took = _timed(rx, text)
            grew = prev is not None and prev[j] > 0 and took / prev[j] > GROWTH_MAX
            if took > ABSOLUTE_S or (took > MEASURABLE_S and grew):
                took = _timed(rx, text, 3)
                base = _timed(rx, probes(pattern, prev_size)[j], 3) if prev_size else 0.0
                grew = base > 0 and took / base > GROWTH_MAX
                if took > ABSOLUTE_S or (took > MEASURABLE_S and grew):
                    raise SlowRegex(f"regex {pattern!r:.120} took {took:.2f} s on a "
                                    f"{size}-character input, growing faster than the input: "
                                    "bound its repeats")
            times.append(took)
        prev_size, prev = size, times
    _SHAPE_OK[key] = True


def check(grader) -> None:
    for p in grader_regexes(grader):
        check_pattern(p)
