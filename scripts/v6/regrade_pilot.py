#!/usr/bin/env python3
"""Re-grade a pilot's saved answers under the current generators' graders ($0, no calls).

A grader fix changes a question's `grader`, never its prompt. This draws the pilot's
questions again from the same seed with the current generator code, checks that every
question's prompt (messages and tools) is byte-for-byte the one the pilot asked, and
writes a copy of the answers file whose header carries the new rows (new graders, and so
new qids). Then the pilot's own $0 path re-grades every saved answer with them:

    python scripts/v6/regrade_pilot.py --answers pilot-results.json.answers.jsonl \\
        --model-dir <pinned backbone dir> --out regraded/answers.jsonl
    python scripts/v6/pilot.py --labels-in regraded/answers.jsonl --model-dir <dir> \\
        --embedder qwen --device cuda --out regraded/pilot-results.json

It refuses (and writes nothing) when any prompt differs, when the generator names differ,
or when the question count differs: then the saved answers do not belong to these
questions. The original answers file is only read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.v6 import common  # noqa: E402
from scripts.v6.pilot import ANSWERS_FORMAT, draw_questions, read_answers  # noqa: E402
from scripts.v6.tokens import TokenCounter  # noqa: E402


def prompt_bytes(row: dict) -> bytes:
    return common.canonical_bytes({"messages": row["messages"], "tools": row["tools"]})


def regraded_header(head: dict, items, rows) -> tuple[dict, dict]:
    """(new header, summary). SystemExit when the redrawn questions are not the pilot's."""
    old_rows, old_names = head["rows"], head["generators"]
    names = [it.meta["generator"] for it in items]
    if len(rows) != len(old_rows):
        raise SystemExit(f"redrew {len(rows)} questions, the answers file has {len(old_rows)}")
    if names != old_names:
        bad = next(i for i, (a, b) in enumerate(zip(names, old_names)) if a != b)
        raise SystemExit(f"question {bad}: generator {names[bad]} != {old_names[bad]} (another seed "
                         "or weights?)")
    changed = {}
    for i, (new, old) in enumerate(zip(rows, old_rows)):
        if prompt_bytes(new) != prompt_bytes(old):
            raise SystemExit(f"question {i} ({names[i]}): the prompt differs from the one the pilot "
                             "asked; the saved answers cannot be re-graded under it")
        if new["in_tokens"] != old["in_tokens"]:
            raise SystemExit(f"question {i}: in_tokens {new['in_tokens']} != {old['in_tokens']}")
        if new["grader"] != old["grader"]:
            changed[names[i]] = changed.get(names[i], 0) + 1
    out = dict(head, rows=rows, generators=names, format=ANSWERS_FORMAT)
    return out, {"questions": len(rows), "graders_changed": dict(sorted(changed.items())),
                 "qid_map": {old["qid"]: new["qid"] for old, new in zip(old_rows, rows)}}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--answers", required=True, help="the pilot's answers file (read only)")
    p.add_argument("--out", required=True, help="the re-graded answers file to write")
    p.add_argument("--seed-hex", default="7069" + "6c6f74", help="the pilot's --seed-hex")
    p.add_argument("--weights", help="the pilot's --weights")
    p.add_argument("--model-dir", help="the pinned backbone's directory (its tokenizer)")
    p.add_argument("--tokenizer", help="the pinned tokenizer (default: --model-dir)")
    args = p.parse_args(argv)
    out = Path(args.out)
    if out.resolve() == Path(args.answers).resolve():
        raise SystemExit("--out must not be the original answers file")
    head, recs = read_answers(args.answers)
    counter = TokenCounter(args.tokenizer or args.model_dir)
    items, rows = draw_questions(len(head["rows"]), bytes.fromhex(args.seed_hex), args.weights, counter)
    new_head, summary = regraded_header(head, items, rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps(new_head, ensure_ascii=False) + "\n")
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary["records"] = len(recs)
    summary["out"] = str(out)
    Path(str(out) + ".summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "qid_map"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
