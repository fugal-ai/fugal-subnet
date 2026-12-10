#!/usr/bin/env python3
"""Build the protocol v5.3 refilled pool (SuperGPQA + full 57-subject MMLU, 0% RA overlap).

Extends the pinned v5.2 stored pool by adding fresh, non-overlapping SuperGPQA (in the
MMLUPro 10-option hard-MCQ stratum) and full 57-subject cais/mmlu rows, rendered in Fugal's
v5.2 wording. Every existing v5.2 question is preserved unchanged.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fugal_subnet import graders_arena  # noqa: E402
from fugal_subnet.benchmarks import arena_sets  # noqa: E402

PKG = os.path.join(os.path.dirname(__file__), "..", "fugal_subnet", "benchmarks")


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v52-pool", required=True, help="Pinned v5.2 stored pool .json.gz")
    ap.add_argument("--v5-embeddings", required=True, help="Pinned embeddings_v5.npz (for diffing new prompts)")
    ap.add_argument("--base-v5-only", action="store_true",
                    help="Keep only the 63,411 v5 questions already in --v5-embeddings as base")
    ap.add_argument("--cap-supergpqa", type=int, default=0, help="Cap new SuperGPQA rows (0=all)")
    ap.add_argument("--cap-mmlu", type=int, default=0, help="Cap new MMLU rows (0=all)")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out-pool", required=True, help="Output v5.3 pool .json.gz")
    ap.add_argument("--out-prompts-dir", required=True, help="Output dir for all.json.gz & new.json.gz")
    ap.add_argument("--write-manifest", action="store_true",
                    help="Write fugal_subnet/benchmarks/pool_manifest_v5_3.json")
    args = ap.parse_args()

    import numpy as np

    with gzip.open(args.v52_pool, "rt", encoding="utf-8") as f:
        stored = json.load(f)
    stored = stored["pool"] if isinstance(stored, dict) else stored
    v52 = arena_sets.view_v5_2(stored)
    m52 = arena_sets.manifest_v5_2()
    if len(v52) != int(m52["n_questions"]) or arena_sets.content_hash(v52) != m52["content_hash"]:
        raise SystemExit("Input --v52-pool does not match pinned pool_manifest_v5_2.json")

    with np.load(args.v5_embeddings, allow_pickle=False) as z:
        have_emb = {str(q) for q in z["question_ids"].tolist()}
    base_pool = [q for q in v52 if q["question_id"] in have_emb] if args.base_v5_only else v52

    fx = arena_sets.Fetcher(args.cache_dir)
    ra = arena_sets.routerarena_rows(fx)
    weights = arena_sets.shares(ra)
    excl = arena_sets.Exclusion(ra)

    existing_ids = {q["question_id"] for q in base_pool}
    added_by: dict[str, list[dict]] = {"SuperGPQA": [], "MMLU_full": []}
    stats = Counter()
    excl_counts = Counter()

    for name, conv in (("SuperGPQA", arena_sets.supergpqa_v5_3),
                       ("MMLU_full", arena_sets.mmlu_full_v5_3)):
        for row in conv(fx):
            if not row["Question"] or row["Answer"] in ("", "None"):
                continue
            stats[f"{name}_loaded"] += 1
            if excl.hit(row):
                excl_counts[name] += 1
                continue
            qid = arena_sets.question_id(row)
            if qid in existing_ids:
                stats[f"{name}_already_in_base"] += 1
                continue
            existing_ids.add(qid)
            item = arena_sets.to_item(row)
            v52_item = arena_sets.view_v5_2([item])[0]
            added_by[name].append(v52_item)

    caps = {"SuperGPQA": args.cap_supergpqa, "MMLU_full": args.cap_mmlu}
    added: list[dict] = []
    for name, items in added_by.items():
        items.sort(key=lambda q: arena_sets._order(q["question_id"]))
        if caps[name] > 0:
            items = items[:caps[name]]
        stats[f"{name}_added"] = len(items)
        added.extend(items)

    pool_v53 = sorted(base_pool + added, key=lambda q: q["question_id"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out_pool)), exist_ok=True)
    with gzip.open(args.out_pool, "wt", encoding="utf-8") as f:
        json.dump(pool_v53, f, ensure_ascii=False, separators=(",", ":"))

    all_rows = [{"question_id": q["question_id"], "prompt": q["route_text"],
                 "sha": hashlib.sha256(q["route_text"].encode("utf-8")).hexdigest()}
                for q in pool_v53]
    new_rows = [r for r in all_rows if r["question_id"] not in have_emb]

    os.makedirs(args.out_prompts_dir, exist_ok=True)
    for fname, rows in (("all.json.gz", all_rows), ("new.json.gz", new_rows)):
        with gzip.open(os.path.join(args.out_prompts_dir, fname), "wt", encoding="utf-8") as f:
            json.dump(rows, f)

    counts = Counter(q["metadata"]["ra_dataset"] for q in pool_v53)
    chash = arena_sets.content_hash(pool_v53)
    manifest = {
        "protocol": "5.3",
        "n_questions": len(pool_v53),
        "content_hash": chash,
        "per_dataset": dict(sorted(counts.items())),
        "weights_ppm": weights,
        "v5_2_base": {"n_questions": len(v52), "content_hash": m52["content_hash"]},
        "added_v5_3": {
            "total": len(added),
            "stats": dict(sorted(stats.items())),
            "excluded_routerarena": dict(sorted(excl_counts.items())),
        },
        "sources_v5_3": dict(sorted(arena_sets.SOURCES_V5_3.items())),
        "wording": m52["wording"],
        "grader_hash": graders_arena.grader_hash(),
        "routerarena_revision": arena_sets.ROUTERARENA[1],
    }
    if args.write_manifest:
        mpath = os.path.join(PKG, "pool_manifest_v5_3.json")
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1, sort_keys=True)
            f.write("\n")
        print(f"Wrote {mpath}")

    print(f"v5.3 pool: {len(pool_v53)} total ({len(v52)} v5.2 + {len(added)} new)")
    print(f"  content_hash: {chash}")
    print(f"  MMLUPro={counts['MMLUPro']}, MMLU={counts['MMLU']}")
    print(f"  stats: {dict(sorted(stats.items()))}")
    print(f"  excluded_RA: {dict(sorted(excl_counts.items()))}")
    print(f"  embeddings: {len(all_rows) - len(new_rows)} copied from v5, {len(new_rows)} to compute")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
