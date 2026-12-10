#!/usr/bin/env python3
"""Set pool_manifest_v5_4.json's `sub_weights` from FRESH supply: inside every family with more
than one source, each source's weight (integer ppm, exact sum 1,000,000, largest remainder) is
proportional to its unpublished exam-part questions as of the newest reveal in the cache
(scripts/pool_reserve.py's compact records: published ids and spec questions). All sources of a
family then run out of fresh questions at about the same epoch, so reuse (draw_exam_v54) does
not start in a family that still has fresh questions. A source with no fresh question gets 0.
The pool file and the content hash do not change.

    python scripts/set_sub_weights_v5_4.py --v52-pool pool_v5_stored.json.gz \
        --added pool_v5_4_added.json.gz --reveals-cache REVEALS
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fugal_subnet.benchmarks import arena_sets as A  # noqa: E402
from fugal_subnet.benchmarks import loader  # noqa: E402

MANIFEST = os.path.join(os.path.dirname(__file__), "..", "fugal_subnet", "benchmarks",
                        "pool_manifest_v5_4.json")


def split(total: int, counts: dict[str, int]) -> dict[str, int]:
    n = sum(counts.values())
    if n == 0:
        out = dict.fromkeys(counts, 0)
        out[sorted(counts)[0]] = total
        return out
    out = {k: total * v // n for k, v in counts.items()}
    for k in sorted(counts, key=lambda k: (-(total * counts[k] % n), k))[:total - sum(out.values())]:
        out[k] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v52-pool", required=True)
    ap.add_argument("--added", required=True)
    ap.add_argument("--reveals-cache", required=True)
    ap.add_argument("--manifest", default=MANIFEST)
    a = ap.parse_args()
    with open(a.manifest, encoding="utf-8") as f:
        m = json.load(f)
    view = loader.verify_v5_4(loader._read_pool_file(a.v52_pool),
                              loader._read_pool_file(a.added), m)
    used, newest = set(), None
    for p in glob.glob(os.path.join(a.reveals_cache, "*.compact.json")):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        used.update(r["published"])
        used.update(r["spec"])
        newest = max(newest or 0, r["epoch"])
    sources: dict[str, Counter] = defaultdict(Counter)
    for q in view:
        fam, src = A.dataset_key(q), A.source_of(q)
        sources[fam][src] += 0
        if not A.in_coverage(q["question_id"]) and q["question_id"] not in used:
            sources[fam][src] += 1
    subs = {fam: dict(sorted(split(1_000_000, dict(c)).items()))
            for fam, c in sorted(sources.items()) if len(c) > 1}
    m["sub_weights"] = subs
    m["sub_weights_rule"] = ("every family with more than one source: each source in proportion "
                             "to its fresh (unpublished exam-part) questions as of reveal "
                             f"e{newest:08d}; 0 for a source with none")
    m["sub_weights_fresh"] = {fam: dict(sorted(c.items())) for fam, c in sorted(sources.items())
                              if len(c) > 1}
    with open(a.manifest, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1, sort_keys=True, ensure_ascii=False)
        f.write("\n")
    print(json.dumps(subs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
