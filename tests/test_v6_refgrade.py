"""Grading for v6 generator self-tests (scripts/v6/refgrade.py).

refgrade delegates every grade to the consensus grader (fugal_subnet/graders_v6.py);
these pin the conventions the generators rely on.
"""
import json

import pytest

from fugal_subnet import graders_v6
from scripts.v6 import generators as G
from scripts.v6 import refgrade as R
from scripts.v6.common import answer

TOOL = {"kind": "tool_call", "order": "exact", "allow_extra": False, "expect": [
    {"name": "read", "arguments": {"path": "src/a.py"}, "match": {"path": "normalized"}}]}


def test_tool_call_normalized_path():
    assert R.grade(TOOL, answer("", [("read", {"path": "./SRC/a.py"})])) == 1
    assert R.grade(TOOL, answer("", [("read", {"path": "src/b.py"})])) == 0
    assert R.grade(TOOL, answer("", [("read", {"path": "src/a.py"}), ("read", {"path": "x"})])) == 0
    assert R.grade(TOOL, answer("src/a.py")) == 0


def test_tool_call_regex_and_any_order():
    g = {"kind": "tool_call", "order": "any", "allow_extra": True, "expect": [
        {"name": "exec", "arguments": {"command": ""}, "match": {"command": r"regex:\bpytest\b.*test_x\.py"}},
        {"name": "read", "arguments": {"path": "a"}, "match": {"path": "exact"}}]}
    a = answer("", [("read", {"path": "a"}), ("exec", {"command": "python -m pytest -q tests/test_x.py"})])
    assert R.grade(g, a) == 1
    assert R.grade(dict(g, order="exact"), a) == 0


def test_abstain():
    g = {"kind": "abstain", "forbid_tools": ["exec"], "require_regex": r"\?"}
    assert R.grade(g, answer("Sure you want that?")) == 1
    assert R.grade(g, answer("Sure you want that?", [("exec", {"command": "rm -rf x"})])) == 0
    assert R.grade(g, answer("Done.")) == 0
    assert R.grade({"kind": "abstain", "forbid_tools": "any", "require_regex": None},
                   answer("", [("read", {"path": "x"})])) == 0


PATCH_FILES = {"src/pk/__init__.py": "", "src/pk/m.py": "def add(a, b):\n    return a - b\n"}
FIXED = dict(PATCH_FILES, **{"src/pk/m.py": "def add(a, b):\n    return a + b\n"})
SETUP = "from pk.m import add"
RAW = [{"setup": "", "call": "add(2, 3)"}, {"setup": "x = 4", "call": "add(x, x)"},
       {"setup": "", "call": "add(None, 1)", "raises": "TypeError"}]


def _tests():
    exp = R.expected_outcomes(FIXED, SETUP, RAW)
    return {"setup": SETUP, "cases": [{"setup": c["setup"], "call": c["call"], "expect": e}
                                      for c, e in zip(RAW, exp)]}


def test_expected_outcomes_come_from_the_reference():
    assert [c["expect"] for c in _tests()["cases"]] == [{"value": 5}, {"value": 8}, {"raises": "TypeError"}]
    with pytest.raises(RuntimeError):
        R.expected_outcomes(FIXED, SETUP, [{"setup": "", "call": "add(1, 1)", "raises": "ValueError"}])
    with pytest.raises(RuntimeError):
        R.expected_outcomes(FIXED, SETUP, [{"setup": "", "call": "object()"}])


def test_patch_full_files_and_unified_diff():
    g = {"kind": "patch", "files": PATCH_FILES, "tests": _tests(), "format": "full_files"}
    good = "fixed:\n```python\n# file: src/pk/m.py\ndef add(a, b):\n    return a + b\n```"
    assert R.grade(g, answer(good)) == 1
    assert R.grade(g, answer("```python\n# file: src/pk/m.py\ndef add(a, b):\n    return 0\n```")) == 0
    assert R.grade(g, answer(good), allow_exec=False) == 0
    d = R.make_unified_diff(PATCH_FILES, FIXED)
    gd = dict(g, format="unified_diff")
    assert R.grade(gd, answer("```diff\n" + d + "```")) == 1
    assert R.grade(gd, answer("```diff\n" + d.replace("a - b", "a * b") + "```")) == 0


def test_case_detail_reports_per_case():
    assert R.case_detail(PATCH_FILES, _tests()) == [False, False, True]
    assert R.case_detail(FIXED, _tests()) == [True, True, True]


def test_refgrade_is_the_consensus_grader():
    assert R.grade.__module__ == R.__name__ and not hasattr(R, "_KINDS")
    # Points where an earlier copy differed now grade as graders_v6 does.
    g = {"kind": "tool_call", "order": "exact", "allow_extra": False, "expect": [
        {"name": "f", "arguments": {"a": 1}, "match": {"a": "any", "b": "any"}}]}
    assert R.grade(g, answer("", [("f", {"a": 1})])) == 0
    rx = {"kind": "tool_call", "order": "exact", "allow_extra": False, "expect": [
        {"name": "f", "arguments": {"a": ""}, "match": {"a": "regex:True"}}]}
    assert R.grade(rx, answer("", [("f", {"a": True})])) == 0
    for name in [g.name for g in G.generators()]:
        if G.REGISTRY[name].family == "patch":
            continue
        it = G.generate(name, G.rng_for(b"same", name), 600)
        for a in [it.reference] + it.wrong:
            assert R.grade(it.row["grader"], a) == graders_v6.grade(it.row["grader"], a)


def test_code_io_function_and_stdin():
    g = {"kind": "code_io", "entry": "function:sq", "tests": [{"input": [3], "output": 9}, {"input": [0], "output": 0}]}
    assert R.grade(g, answer("```python\ndef sq(x):\n    return x * x\n```")) == 1
    assert R.grade(g, answer("```python\ndef sq(x):\n    return x + x\n```")) == 0
    gs = {"kind": "code_io", "entry": "stdin", "tests": [{"input": "2 3\n", "output": "5"}]}
    assert R.grade(gs, answer("```python\na, b = map(int, input().split())\nprint(a + b)\n```")) == 1


def test_constraints():
    schema = {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer", "const": 3}}}
    g = {"kind": "constraints", "checks": [{"type": "json_schema", "schema": schema},
                                           {"type": "max_words", "n": 5}]}
    assert R.grade(g, answer('```json\n{"n": 3}\n```')) == 1
    assert R.grade(g, answer('{"n": 4}')) == 0
    assert R.grade(g, answer('Sure: {"n": 3}')) == 0
    sec = {"kind": "constraints", "checks": [{"type": "sections", "names": ["Decisions", "Action items"]},
                                             {"type": "keeps_fact", "text": "Budget  $5,000"}]}
    assert R.grade(sec, answer("## Decisions\nbudget $5,000\n\n**Action items**\n- x")) == 1
    assert R.grade(sec, answer("## Action items\n- x\n## Decisions\nbudget $5,000")) == 0


def test_exact():
    assert R.grade({"kind": "exact", "answer": "3/8", "normalize": "number"}, answer("so 0.375\n\nAnswer: 0.375")) == 1
    assert R.grade({"kind": "exact", "answer": "1,200", "normalize": "number"}, answer("it is 1200 total")) == 1
    assert R.grade({"kind": "exact", "answer": "14:30", "normalize": "text"}, answer("Answer: 14:30.")) == 1
    assert R.grade({"kind": "exact", "answer": "B", "normalize": "choice"}, answer("I'd say (B).\nAnswer: B")) == 1
    assert R.grade({"kind": "exact", "answer": "B", "normalize": "choice"}, answer("Answer: C")) == 0


def test_grade_never_raises():
    assert R.grade({"kind": "nope"}, answer("x")) == 0
    assert R.grade({"kind": "constraints", "checks": [{"type": "json_schema", "schema": {"x": 1}}]},
                   answer(json.dumps({}))) == 0
