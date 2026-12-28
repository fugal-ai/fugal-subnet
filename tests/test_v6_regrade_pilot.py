"""scripts/v6/regrade_pilot.py: saved pilot answers move to the current graders only when
every redrawn prompt is the one the pilot asked."""
import copy
import json

import pytest

from scripts.v6 import regrade_pilot as RP
from scripts.v6.pilot import ANSWERS_FORMAT, draw_questions
from scripts.v6.tokens import TokenCounter

SEED = bytes.fromhex("7069" + "6c6f74")


@pytest.fixture(scope="module")
def drawn():
    return draw_questions(8, SEED, None, TokenCounter(estimate=True))


def _head(items, rows):
    return {"format": ANSWERS_FORMAT, "entries": [], "rows": copy.deepcopy(rows),
            "generators": [it.meta["generator"] for it in items], "tokens": {}}


def test_same_prompts_carry_the_new_graders(drawn):
    items, rows = drawn
    head = _head(items, rows)
    head["rows"][0]["grader"] = {"kind": "abstain", "forbid_tools": "any", "require_regex": None}
    head["rows"][0]["qid"] = "old"
    new, summary = RP.regraded_header(head, items, rows)
    assert new["rows"] == rows and new["format"] == ANSWERS_FORMAT
    assert summary["graders_changed"] == {items[0].meta["generator"]: 1}
    assert summary["qid_map"]["old"] == rows[0]["qid"]


def test_a_changed_prompt_is_refused(drawn):
    items, rows = drawn
    head = _head(items, rows)
    head["rows"][3]["messages"][-1]["content"] += " (edited)"
    with pytest.raises(SystemExit, match="prompt differs"):
        RP.regraded_header(head, items, rows)


def test_other_generators_or_counts_are_refused(drawn):
    items, rows = drawn
    head = _head(items, rows)
    head["generators"][1] = "chat.not_a_generator"
    with pytest.raises(SystemExit, match="generator"):
        RP.regraded_header(head, items, rows)
    with pytest.raises(SystemExit, match="redrew"):
        RP.regraded_header(_head(items, rows[:-1]), items, rows)


def test_main_writes_a_copy_and_never_the_original(drawn, tmp_path, monkeypatch):
    items, rows = drawn
    src = tmp_path / "a.jsonl"
    rec = {"i": "0", "j": "0", "status": "ok", "answer": {"content": "", "tool_calls": []}, "y": "0"}
    src.write_text(json.dumps(_head(items, rows)) + "\n" + json.dumps(rec) + "\n")
    before = src.read_bytes()
    monkeypatch.setattr(RP, "TokenCounter", lambda *a, **k: TokenCounter(estimate=True))
    monkeypatch.setattr(RP, "draw_questions", lambda n, seed, w, c: drawn)
    with pytest.raises(SystemExit, match="must not be"):
        RP.main(["--answers", str(src), "--out", str(src)])
    out = tmp_path / "r" / "a.jsonl"
    assert RP.main(["--answers", str(src), "--out", str(out)]) == 0
    assert src.read_bytes() == before
    lines = out.read_text().splitlines()
    assert json.loads(lines[0])["rows"] == rows and json.loads(lines[1]) == rec
