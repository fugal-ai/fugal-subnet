#!/usr/bin/env python3
"""Build the v5.1 routing embeddings: the v5 file's rows copied, only the new questions computed.

The v5.1 pool (arena_sets.CAP_TOTAL_V5_1) holds every v5 pool question (its v5 view,
arena_sets.view_v5) and more. A pick before the v5.1 block must be the same on the v5.1 file
as on the v5 file, so the v5 questions' rows are COPIED from the pinned v5 file
(config.EMBEDDINGS_V5_SHA256), never recomputed; the new questions' rows are computed by
scripts/build_embeddings_v3.py's method (one route_text per row, batch 1, one torch thread,
the pinned dispatch), so `verify` can recompute any of them bit for bit.

    # 1. prompts: all.json.gz (every v5.1 question) and new.json.gz (only the new ones)
    python scripts/build_embeddings_v5_1.py prompts --pool pool_v5_1.json.gz --out-dir W/
    # 2. the copied rows as a chunk build_embeddings_v3's assemble reads
    python scripts/build_embeddings_v5_1.py seed --v5-file pool_v5.npz --prompts W/all.json.gz \
        --out W/seed/
    # 3. the new rows (resumable, shardable), as for v3
    python scripts/build_embeddings_v3.py run --prompts W/new.json.gz --shard 0/1 --workers 2 \
        --out W/chunks/
    # 4. assemble against every v5.1 question, then require the copied rows to be the v5 file's
    python scripts/build_embeddings_v3.py assemble --prompts W/all.json.gz \
        --chunks W/seed/ W/chunks/ --out pool_v5_1.npz
    python scripts/build_embeddings_v5_1.py check --v5-file pool_v5.npz --file pool_v5_1.npz
    python scripts/build_embeddings_v3.py verify --prompts W/new.json.gz --file pool_v5_1.npz

Every file here is untrusted data: .npz is read with allow_pickle=False, JSON with json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _rows(pool):
    return [{"question_id": q["question_id"], "prompt": q["route_text"],
             "sha": hashlib.sha256(q["route_text"].encode("utf-8")).hexdigest()} for q in pool]


def cmd_prompts(a):
    from fugal_subnet.benchmarks import arena_sets
    with gzip.open(a.pool, "rt", encoding="utf-8") as f:
        pool = json.load(f)
    pool = pool["pool"] if isinstance(pool, dict) else pool
    m = arena_sets.manifest_v5_1()
    if len(pool) != int(m["n_questions"]) or arena_sets.content_hash(pool) != m["content_hash"]:
        raise SystemExit("the pool given is not pool_manifest_v5_1.json's")
    old = {q["question_id"] for q in arena_sets.view_v5(pool)}
    os.makedirs(a.out_dir, exist_ok=True)
    rows = _rows(pool)
    new = [r for r in rows if r["question_id"] not in old]
    for name, rr in (("all.json.gz", rows), ("new.json.gz", new)):
        with gzip.open(os.path.join(a.out_dir, name), "wt", encoding="utf-8") as f:
            json.dump(rr, f)
    print(f"{len(rows)} questions; {len(rows) - len(new)} copied from v5, {len(new)} to compute")


def cmd_seed(a):
    import numpy as np
    from build_embeddings_v3 import _read_prompts, _write_npz

    from fugal_subnet import config
    if _sha_file(a.v5_file) != config.EMBEDDINGS_V5_SHA256:
        raise SystemExit("the v5 file is not config.EMBEDDINGS_V5_SHA256's")
    sha = {r["question_id"]: r["sha"] for r in _read_prompts(a.prompts)}
    with np.load(a.v5_file, allow_pickle=False) as z:
        ids = [str(q) for q in z["question_ids"].tolist()]
        H = np.array(z["H"], dtype=np.float32)
    missing = [q for q in ids if q not in sha]
    if missing:
        raise SystemExit(f"{len(missing)} v5 questions are not in the v5.1 prompts, e.g. "
                         f"{missing[0]}: the v5.1 pool must hold the v5 pool")
    os.makedirs(a.out, exist_ok=True)
    _write_npz(os.path.join(a.out, "chunk-v5-copied.npz"),
               {"question_ids": np.array(ids), "sha": np.array([sha[q] for q in ids]), "H": H})
    print(f"seed: {len(ids)} rows copied from the v5 file")


def cmd_check(a):
    import numpy as np

    from fugal_subnet import config
    if _sha_file(a.v5_file) != config.EMBEDDINGS_V5_SHA256:
        raise SystemExit("the v5 file is not config.EMBEDDINGS_V5_SHA256's")
    with np.load(a.v5_file, allow_pickle=False) as z5, np.load(a.file, allow_pickle=False) as z:
        row = {str(q): i for i, q in enumerate(z["question_ids"].tolist())}
        H, H5 = z["H"], z5["H"]
        bad = [str(q) for i, q in enumerate(z5["question_ids"].tolist())
               if str(q) not in row or H[row[str(q)]].tobytes() != H5[i].tobytes()]
    if bad:
        raise SystemExit(f"{len(bad)} v5 rows are not copied byte for byte, e.g. {bad[0]}")
    print(f"check: all {len(H5)} v5 rows are the v5 file's byte for byte; "
          f"{a.file} sha256 {_sha_file(a.file)}")


def main() -> int:
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompts")
    p.add_argument("--pool", required=True)
    p.add_argument("--out-dir", required=True)
    s = sub.add_parser("seed")
    s.add_argument("--v5-file", required=True)
    s.add_argument("--prompts", required=True)
    s.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("--v5-file", required=True)
    c.add_argument("--file", required=True)
    a = ap.parse_args()
    {"prompts": cmd_prompts, "seed": cmd_seed, "check": cmd_check}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
