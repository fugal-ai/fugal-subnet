#!/usr/bin/env python3
"""Build the protocol v5 exam pool (fugal_subnet/benchmarks/arena_sets.py) from pinned inputs.

    uv run python scripts/build_pool_v5.py --v3-pool <pool_v3.json[.gz]> \
        --cache-dir <dir for downloads> --out <pool_v5.json.gz>

Since v5.2 the pool built is the stored pool (arena_sets.POOL_STORED): the v5.1 pool
(arena_sets.CAP_TOTAL_V5_1's caps, the source Ethics_justice gold) whose every templated item
keeps the row it is rendered from. Each era's pool is a view of it, and nothing is written
unless the v5.1 view (arena_sets.view_v5_1) is pool_manifest_v5_1.json's pool and the v5 view
(arena_sets.view_v5) pool_manifest_v5.json's, to the byte, and the RouterArena exclusions are
the pinned exclusions_routerarena.json: the epochs before the v5.2 block read those pools.

Writes the pool (gzip JSON list, not committed: it is large and rebuildable), and in the
package fugal_subnet/benchmarks/:
  - pool_manifest_v5_2.json    the v5.2 view (arena_sets.view_v5_2: the v5.1 pool in the v5.2
                               wording, fugal_prompts_v5_2.json): its count and content hash,
                               the wording file's sha256, and the views it was checked against
pool_manifest_v5.json, pool_manifest_v5_1.json and exclusions_routerarena.json are pinned and
never rewritten.
The v3 pool supplies the code questions; it is verified against pool_manifest_v3.json's
content hash first. Downloads are untrusted data: parquet/CSV/JSON only, never unpickled.
Needs Hugging Face access and ~3 GB of downloads (PubMedQA artificial, ChessInstruct train,
the geography set).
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
from fugal_subnet.benchmarks import arena_sets, loader  # noqa: E402

PKG = os.path.join(os.path.dirname(__file__), "..", "fugal_subnet", "benchmarks")


def _sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _read_pool(path: str) -> list[dict]:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        p = json.load(f)
    return p["pool"] if isinstance(p, dict) else p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v3-pool", required=True)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    v3 = _read_pool(args.v3_pool)
    want = json.load(open(loader.manifest_path_v3()))["content_hash"]
    got = loader.content_hash_v3(v3)
    if got != want:
        raise SystemExit(f"v3 pool content hash {got[:16]} != manifest {want[:16]}")

    report: dict = {}
    pool, excluded, weights = arena_sets.build_pool(arena_sets.Fetcher(args.cache_dir), v3, report,
                                                    era=arena_sets.POOL_STORED)
    if not arena_sets.has_rows(pool):
        raise SystemExit("the stored pool has items without their row: refused")
    views = {}
    for name, want_m, view in (
            ("v5.1", arena_sets.manifest_v5_1(), arena_sets.view_v5_1(pool)),
            ("v5", arena_sets.manifest(), arena_sets.view_v5(pool, weights))):
        got = arena_sets.content_hash(view)
        if len(view) != int(want_m["n_questions"]) or got != want_m["content_hash"]:
            raise SystemExit(f"the {name} view ({len(view)}, {got[:16]}) is not its pinned pool "
                             f"({want_m['n_questions']}, {want_m['content_hash'][:16]}): refused")
        views[name] = {"n_questions": len(view), "content_hash": got}

    excl_path = os.path.join(PKG, "exclusions_routerarena.json")
    excl_bytes = (json.dumps({"routerarena": {"repo": arena_sets.ROUTERARENA[0],
                                              "revision": arena_sets.ROUTERARENA[1],
                                              "rule": "same normalised context + question text, or "
                                                      "(long questions) a shared "
                                                      f"{arena_sets.SHINGLE_WORDS}-word shingle "
                                                      "with a RouterArena question of the same "
                                                      "dataset"},
                              "question_ids": excluded}, indent=1, sort_keys=True)
                  + "\n").encode("utf-8")
    with open(excl_path, "rb") as f:
        if f.read() != excl_bytes:
            raise SystemExit("the RouterArena exclusions differ from the pinned "
                             "exclusions_routerarena.json: refused")

    v52 = arena_sets.view_v5_2(pool)
    with gzip.open(args.out, "wt", encoding="utf-8") as f:
        json.dump(pool, f, ensure_ascii=False, separators=(",", ":"))

    counts = Counter(q["metadata"]["ra_dataset"] for q in v52)
    m51 = arena_sets.manifest_v5_1()
    manifest = {
        "protocol": "5.2",
        "n_questions": len(v52),
        "content_hash": arena_sets.content_hash(v52),
        "per_dataset": dict(sorted(counts.items())),
        "wording": {"file": arena_sets.PROMPTS_V5_2_NAME,
                    "sha256": _sha(os.path.join(PKG, arena_sets.PROMPTS_V5_2_NAME)),
                    "replaces": "arena_prompts.json (RouterArena's templates, the v5 and v5.1 "
                                "wording)",
                    "unchanged": "question ids, golds, graders, benchmarks, route_text, the "
                                 "remix's stored rows; code items keep their prompt"},
        "stored_pool": {"n_questions": len(pool),
                        "rows": sum(1 for q in pool if "row" in q["metadata"]),
                        "mc": sum(1 for q in pool if "mc" in q["metadata"])},
        "v5_1_view": {"manifest": arena_sets.MANIFEST_NAME_V5_1, **views["v5.1"]},
        "v5_view": {"manifest": arena_sets.MANIFEST_NAME, **views["v5"]},
        "weights_ppm": weights,
        "dataset_revisions": arena_sets.SOURCES,
        "routerarena_revision": arena_sets.ROUTERARENA[1],
        "v3_pool_content_hash": want,
        "grader_hash": graders_arena.grader_hash(),
        "exclusions_sha256": _sha(excl_path),
        "manifest_v5_1_sha256": _sha(os.path.join(PKG, arena_sets.MANIFEST_NAME_V5_1)),
        "build_report": report,
        "licences_to_review": m51.get("licences_to_review", {}),
    }
    with open(os.path.join(PKG, arena_sets.MANIFEST_NAME_V5_2), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"stored pool {len(pool)} questions; v5.2 view content hash "
          f"{manifest['content_hash'][:16]}; v5.1 view {views['v5.1']['content_hash'][:16]}; "
          f"v5 view {views['v5']['content_hash'][:16]}")
    for k, v in sorted(counts.items()):
        print(f"  {k:28s} {v:6d}  weight {weights.get(k, 0) / 1e4:.2f}%  "
              f"loaded {report['loaded'].get(k, 0)}  excluded {report['excluded'].get(k, 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
