#!/usr/bin/env python3
"""Simulate the v5.4 exam on the real pool: the family mix the specs actually examine.

Offline, given the files. Each simulated epoch does what the validator does from the v5.4
block (v5_epoch.spec_draft): the reserve (the v5.4 view's exam part less the published set
and the questions of the specs held, the last WINDOW_EPOCHS + 1), the reusable questions
(the exam part less the held specs), exam_v5.draw_exam_v54 at min(EXAM_QUESTIONS, ...)
candidates, and a spec of the first `--spec` of the order (build_spec examines a prefix,
cut by the referee budget). What a spec examines is published at once.

    python scripts/simulate_exam_v54.py --v52-pool pool_v5.json.gz \\
        --added pool_v5_4_added.json.gz --manifest pool_manifest_v5_4.json \\
        --reveals-cache <dir of *.compact.json: published ids and spec per epoch> \\
        --epochs 300 --spec 96

Prints, per family: RouterArena's share (the manifest's weights_ppm), the simulated share,
the epoch the family's unpublished questions ran out (from then on: reuse) and its reused
count.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v52-pool", required=True)
    ap.add_argument("--added", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--reveals-cache", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--spec", type=int, default=96)
    a = ap.parse_args(argv)

    from fugal_subnet import exam_v5, v5_epoch
    from fugal_subnet.benchmarks import arena_sets as A
    from fugal_subnet.benchmarks import loader

    m = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    stored = loader._read_pool_file(a.v52_pool)
    added = loader._read_pool_file(a.added)
    view = loader.verify_v5_4(stored, added, m)
    del stored, added
    weights = {k: int(v) for k, v in m["weights_ppm"].items()}
    subs = {f: {s: int(w) for s, w in ws.items()} for f, ws in m["sub_weights"].items()}
    exam, _cover = A.partition(view)
    fam_of = {q["question_id"]: A.dataset_key(q) for q in view}
    src_of = {q["question_id"]: A.source_of(q) for q in view}
    del view
    published: set[str] = set()
    recs = []
    for p in sorted(glob.glob(os.path.join(a.reveals_cache, "*.compact.json"))):
        recs.append(json.loads(Path(p).read_text(encoding="utf-8")))
    recs.sort(key=lambda r: r["epoch"])
    held: deque[list[str]] = deque(maxlen=v5_epoch.WINDOW_EPOCHS + 1)
    for r in recs:
        published.update(r["published"])
        published.update(r["spec"])
        held.append(list(r["spec"]))
    print(f"published through e{recs[-1]['epoch']:08d}: {len(published)} questions", flush=True)

    by_fam, reused, dry_at = Counter(), Counter(), {}
    total = 0
    for e in range(a.epochs):
        used = {q for s in held for q in s}
        fresh = v5_epoch.reserve(exam, lambda q: 0 if q in published else None, used)
        reusable = {d: [q for q in ids if q not in used] for d, ids in exam.items()}
        n = min(exam_v5.EXAM_QUESTIONS, sum(len(v) for v in reusable.values()))
        order = exam_v5.draw_exam_v54(f"sim-{e}".encode(), fresh, weights, n, subs, src_of,
                                      era_epoch=e, reusable=reusable)
        took = order[:a.spec]
        for q in took:
            by_fam[fam_of[q]] += 1
            if q in published:
                reused[fam_of[q]] += 1
        total += len(took)
        for f in weights:
            if f not in fresh and f not in dry_at:
                dry_at[f] = e
        published.update(took)
        held.append(took)
    print(f"{a.epochs} epochs, {total} examined questions (spec {a.spec})\n")
    print("| Family | RouterArena % | Simulated % | Diff (pp) | Unpublished ran out at epoch | "
          "Reused |")
    print("|---|---|---|---|---|---|")
    worst = 0.0
    for f, w in sorted(weights.items(), key=lambda x: -x[1]):
        sim = 100 * by_fam[f] / total
        worst = max(worst, abs(sim - w / 1e4))
        print(f"| {f} | {w / 1e4:.2f} | {sim:.2f} | {sim - w / 1e4:+.2f} | "
              f"{dry_at.get(f, '-')} | {reused[f]} |")
    print(f"\nworst family: {worst:.2f} percentage points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
