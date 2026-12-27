"""Grading for the v6 generator self-tests, the pilot and the batch builder.

NOT a second implementation. Every grade comes from the consensus grader
(`fugal_subnet/graders_v6.py`), so a key a generator proves here (the reference
answer grades 1, the planted wrong answers grade 0) grades the same on every TD.
The conventions of each grader kind are written down once, in graders_v6's module
docstring.

This module adds only what the generators need on top: `make_unified_diff` (to
write reference patches), and the `patch` helpers that compute the expected
outcome of each case from the reference solution and say which shown cases a
given version of the files fails.
"""
from __future__ import annotations

import difflib

from fugal_subnet import graders_v6

apply_unified_diff = graders_v6.apply_unified_diff
case_passed = graders_v6.case_passed
parse_full_files = graders_v6.parse_full_files
run_cases = graders_v6.run_cases
values_equal = graders_v6.values_equal


def grade(grader: dict, ans: dict, *, allow_exec: bool = True) -> int:
    """0 or 1 under the consensus grader; never raises."""
    return graders_v6.grade(grader, ans, allow_exec=allow_exec)


def make_unified_diff(old: dict, new: dict) -> str:
    """A unified diff from `old` to `new` (for reference answers), as git writes one: lines
    split on newlines, a final newline not counted as an empty line."""
    parts = []
    for path in sorted(new):
        if old.get(path) == new[path]:
            continue
        a = graders_v6._git_lines(old[path])[0]
        b = graders_v6._git_lines(new[path])[0]
        d = difflib.unified_diff(a, b, f"a/{path}", f"b/{path}", lineterm="", n=2)
        parts.append("\n".join(d))
    return "\n".join(parts) + "\n"


def expected_outcomes(files: dict, setup: str, cases: list) -> list:
    """The `expect` of each case, from running it against the reference `files`: the
    returned value, or {"raises": name} when the case names the exception it wants (the
    reference must raise it). Each case is {"setup", "call"} plus, optionally, "raises".
    RuntimeError when the reference run fails or disagrees with a case."""
    got = run_cases(files, setup, [{"setup": c["setup"], "call": c["call"]} for c in cases])
    if got is None:
        raise RuntimeError("the reference run failed")
    out = []
    for c, o in zip(cases, got):
        if c.get("raises"):
            want = {"raises": c["raises"]}
        elif "value" in o:
            want = {"value": o["value"]}
        else:
            raise RuntimeError(f"the reference gives no value for {c['call']!r}: {o}")
        if not case_passed(want, o):
            raise RuntimeError(f"the reference does not raise {c['raises']} for {c['call']!r}")
        out.append(want)
    return out


def case_detail(files: dict, tests: dict) -> list | None:
    """Pass/fail of each case of a patch grader's `tests` against `files`, in order;
    None when the run fails."""
    got = run_cases(files, tests["setup"], tests["cases"])
    if got is None:
        return None
    return [case_passed(c["expect"], o) for c, o in zip(tests["cases"], got)]
