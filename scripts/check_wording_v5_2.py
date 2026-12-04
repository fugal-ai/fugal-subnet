#!/usr/bin/env python3
"""Offline checks of protocol v5.2's wording over a whole stored v5 pool (no network, no spend).

    uv run python scripts/check_wording_v5_2.py --pool <stored pool_v5.json.gz>

The stored pool is what scripts/build_pool_v5.py writes (every templated item keeps its row).
For every item it checks:

  1. route_text is the same in every era: the row's route_text is the item's (v5.1 and v5.2
     items share it), and so is a remixed variant's under both wordings.
  2. ids, golds, graders, benchmarks and the remix's stored rows are the same in the v5.1
     pool and the v5.2 view; only prompts (and metadata.wording) differ.
  3. The request and the parser agree under both wordings: the prompt asks for the answer
     format of its dataset (the template's `answer` code, FORMAT_PHRASES), and a reply giving
     the gold in that format grades as correct by graders_arena (METEOR datasets: the score of
     the gold against itself); a reply giving a wrong answer in the same format grades 0.
     Multiple-choice items are also checked as a remixed variant (the v5.2 wording, the gold
     remapped).
  4. The v5.1 and v5 views reproduce their pinned manifests, the v5.2 view its own.

Code items (LiveCodeBench) keep their v3 prompt in every era and are graded by the pinned
sandbox, so check 3 skips them. Exit status 1 on any failure; the counts are printed.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fugal_subnet import graders_arena as G  # noqa: E402
from fugal_subnet.benchmarks import arena_sets as A  # noqa: E402

# What each answer code's template must say (lower-cased substrings), in RouterArena's
# wording (v5.1) and in Fugal's (v5.2). Both ask for the answer inside \boxed{}.
FORMAT_PHRASES = {
    "letter": (("letter choice",), ("letter",)),
    "number": (("exact mathematical expression or number",), ("number or expression",)),
    "move": (("coordinate notation",), ("from-square", "to-square")),
    "text": (("\\boxed{",), ("\\boxed{}",)),
    "translation": (("translate the following sentence",), ("translation",)),
    "entailment": (("`0.0` for entailment, `1.0` for no entailment",),
                   ("0.0 if the premise entails", "1.0 if it does not")),
    "binary": (("correct",), ("put 1 inside", "or 0 if it")),
    "yesno": (('"yes" or "no"',), ("yes if", "no if")),
    "option_text": (("text of the correct option",),
                    ("exactly as it is listed", "without its letter")),
}
METEOR_DATASETS = frozenset(k for k, m in G.METRIC_BY_DATASET.items() if m == G.METEOR)


def answer_code(key: str) -> str:
    """The answer format template key `key` asks for (fugal_prompts_v5_2.json's `answer`)."""
    return A.prompts_v5_2()[key]["answer"]


_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def synthetic_reply(item: dict, code: str, n_options: int = 0, *,
                    wrong: bool = False) -> str | None:
    """A short reply giving `item`'s gold (or, `wrong`, another answer) in format `code`; None
    when no wrong answer of that format exists. `n_options`: the item's option count."""
    gold = str(item["gold"])
    if code == "letter":
        i = A._gold_index(A.dataset_key(item), gold)
        if wrong and n_options < 2:
            return None
        ans = _LETTERS[(i + 1) % n_options] if wrong else _LETTERS[i]
    elif code == "entailment":
        ans = {"0.0": "1.0", "1.0": "0.0"}[gold] if wrong else gold
    elif code == "binary":
        ans = {"0.0": "1", "1.0": "0"}[gold] if wrong else {"0.0": "0", "1.0": "1"}[gold]
    elif code == "yesno":
        ans = {"Yes": "No", "No": "Yes"}[gold] if wrong else gold
    elif code == "move":
        ans = ("a1a1" if gold != "a1a1" else "h8h8") if wrong else gold
    elif code == "number":
        ans = "zzz" if wrong else gold
    elif code in ("text", "translation", "option_text"):
        ans = "qqqq zzzz" if wrong else gold
    else:
        raise ValueError(f"no synthetic reply for answer code {code!r}")
    return f"Brief reasoning. \\boxed{{{ans}}}"


def best_score(item: dict) -> int:
    """The label a reply giving exactly the gold earns: Y_SCALE, or for METEOR datasets the
    gold scored against itself (METEOR's fragmentation penalty keeps a multi-word answer
    below 1)."""
    if A.dataset_key(item) in METEOR_DATASETS:
        return G.to_units(G.single_meteor(str(item["gold"]), str(item["gold"])))
    return G.Y_SCALE


def check_item(item: dict, row: dict, era: str, problems: Counter, examples: dict,
               known: Counter) -> None:
    """Check 3 for one item of era `era`, rendered from `row` (its stored row)."""
    n = len(row["Options"])
    key = A._template_key(item["metadata"]["ra_name"], bool(n))
    code = answer_code(key)
    old_new = 0 if era == A.ERA_V5_1 else 1
    prompt = item["prompt"].lower()
    for phrase in FORMAT_PHRASES[code][old_new]:
        if phrase not in prompt:
            problems[f"{era} {key}: prompt does not ask for {code} ({phrase!r})"] += 1
    if code == "number" and "=" in str(item["gold"]):
        # graders_arena.math_metric keeps only what follows the last "=" of the extracted
        # answer (RouterArena's rule), so an equation gold is never matched as written, in
        # either wording: a property of the grader, counted, not a disagreement.
        known[f"{era} {key}: equation gold (graded on its right-hand side)"] += 1
        return
    reply = synthetic_reply(item, code, n)
    want = best_score(item)
    got = G.grade(item, reply)
    if want <= 0:
        problems[f"{era} {key}: gold scores 0 against itself (empty after tokenising)"] += 1
    elif got != want:
        problems[f"{era} {key}: the gold in the requested format grades {got}, not {want}"] += 1
        examples.setdefault(f"{era} {key}", (item["question_id"], reply[:200], item["gold"]))
    bad = synthetic_reply(item, code, n, wrong=True)
    if bad is not None and G.grade(item, bad) == want and want == G.Y_SCALE:
        problems[f"{era} {key}: a wrong answer in the requested format grades as correct"] += 1
        examples.setdefault(f"{era} {key} wrong", (item["question_id"], bad[:200], item["gold"]))


def run(pool: list[dict], *, verbose: bool = True) -> dict:
    problems: Counter = Counter()
    known: Counter = Counter()
    examples: dict = {}
    stats: Counter = Counter()
    if not A.has_rows(pool):
        raise SystemExit("this pool keeps no rows on its non-multiple-choice items: it is a v5.1 "
                         "pool file, not the stored pool (scripts/build_pool_v5.py)")
    v51, v52 = A.view_v5_1(pool), A.view_v5_2(pool)
    for name, manifest_of, view in (("v5.1", A.manifest_v5_1, v51),
                                    ("v5", A.manifest, A.view_v5(v51)),
                                    ("v5.2", A.manifest_v5_2, v52)):
        want = manifest_of()
        got = A.content_hash(view)
        ok = len(view) == int(want["n_questions"]) and got == want["content_hash"]
        stats[f"manifest {name} reproduced"] += int(ok)
        if not ok:
            problems[f"the {name} view ({len(view)}, {got[:16]}) is not its manifest's pool"] += 1
    per_key: dict[str, Counter] = defaultdict(Counter)
    key = hashlib.sha256(b"check_wording_v5_2").digest()
    for stored, a, b in zip(pool, v51, v52):
        stats["items"] += 1
        for f in ("question_id", "gold", "grader_id", "benchmark", "route_text"):
            if a[f] != b[f]:
                problems[f"v5.1 and v5.2 differ in {f}"] += 1
        ma = a["metadata"]
        mb = {k: v for k, v in b["metadata"].items() if k != "wording"}
        if ma != mb:
            problems["v5.1 and v5.2 differ in metadata (besides wording)"] += 1
        if not A._renders(a):
            stats["code items (prompt kept)"] += 1
            if a["prompt"] != b["prompt"]:
                problems["a code item's prompt changed"] += 1
            continue
        row = A.stored_row(stored)
        if A.route_text(row) != a["route_text"]:
            problems["route_text is not the row's"] += 1
        if A.format_prompt(row, A.ERA_V5_1) != a["prompt"]:
            problems["the v5.1 prompt is not the row's in RouterArena's wording"] += 1
        if a["prompt"] == b["prompt"]:
            problems["a v5.2 prompt equals its v5.1 prompt"] += 1
        ds = A.dataset_key(a)
        per_key[ds]["items"] += 1
        per_key[ds]["chars_v5_1"] += len(a["prompt"])
        per_key[ds]["chars_v5_2"] += len(b["prompt"])
        check_item(a, row, A.ERA_V5_1, problems, examples, known)
        check_item(b, row, A.ERA_V5_2, problems, examples, known)
        if A.remixable(b):
            perm = A.remix_perm(key, b["question_id"], len(b["metadata"]["mc"]["options"]))
            ra, rb = A.remix_item(a, perm), A.remix_item(b, perm)
            stats["remixed"] += 1
            if ra["route_text"] != rb["route_text"] or ra["gold"] != rb["gold"]:
                problems["a remixed item's route_text or gold differs between wordings"] += 1
            if ra["prompt"] == rb["prompt"]:
                problems["a remixed v5.2 prompt is in RouterArena's wording"] += 1
            check_item(rb, row, A.ERA_V5_2, problems, examples, known)
    report = {"stats": dict(stats), "problems": dict(problems), "known": dict(known),
              "examples": examples,
              "per_dataset": {k: dict(v) for k, v in sorted(per_key.items())}}
    if verbose:
        print(json.dumps({"stats": report["stats"], "problems": report["problems"],
                          "known": report["known"], "examples": report["examples"]},
                         indent=1, sort_keys=True))
        print(f"{'dataset':28s} {'items':>7s} {'mean chars v5.1':>16s} {'v5.2':>8s}")
        for k, v in report["per_dataset"].items():
            print(f"{k:28s} {v['items']:7d} {v['chars_v5_1'] / v['items']:16.0f} "
                  f"{v['chars_v5_2'] / v['items']:8.0f}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pool", required=True, help="the stored v5 pool (gzip JSON list)")
    args = ap.parse_args()
    opener = gzip.open if args.pool.endswith(".gz") else open
    with opener(args.pool, "rt", encoding="utf-8") as f:
        pool = json.load(f)
    report = run(pool)
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
