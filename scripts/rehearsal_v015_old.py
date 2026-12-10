#!/usr/bin/env python3
"""Run by scripts/rehearsal_v015.py in a child process, against ANOTHER checkout (the last
release, e.g. v0.14.0 at 35233fd): the same world's root through that checkout's own
`neurons.validator._v5_score`, from A up to (not including) `--until`, with the v5.3 block
and no v5.4 block. Writes {epoch: {"reveal": ..., "weights": ...}} as JSON, the reveal
without the per-build fields (`environment`, `consensus_digest`), which are compared
separately. Uses only names that checkout already has.

    python scripts/rehearsal_v015_old.py <checkout> <out.json> --h-block N --until E
"""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tree")
    ap.add_argument("out")
    ap.add_argument("--h-block", type=int, required=True)
    ap.add_argument("--until", type=int, required=True)
    a = ap.parse_args(argv)
    sys.path[:0] = [a.tree, a.tree + "/scripts"]
    import rehearsal_v013 as R13

    from fugal_subnet import v5_epoch
    from neurons import validator

    out, digests = {}, set()
    t = R13.Table()
    saved = validator._v52_start_entries
    validator._v52_start_entries = lambda b: () if b is None else tuple(
        R13.ms.reseed_state(R13.v5_rules.first_epoch(b)).ids())
    try:
        with R13.shortened():
            w = R13.World(t, (R13.B_BLOCK, R13.B_BLOCK, R13.C_BLOCK))
            inputs = validator._v5_inputs_from_pool(
                w.stored, w.emb, v51_block=w.v51, v52_block=w.v52)._replace(
                    weights_ppm={"MMLUPro": 800_000, "QANTA": 200_000})
            for e in range(R13.A, a.until):
                spec = w.root.exam_for(e)
                proofs = w.proofs(e, spec[0], validator._v5_era(inputs, e).pool)
                served = w.miners
                scored, uids, weights, commit = validator._v5_score(
                    w.root, epoch_index=e, nonce=R13._nonce(e), exam=spec, state=w.menus(e),
                    verified_proofs=proofs, verified_heads={m.uid: m.raw for m in served},
                    head_hashes={m.uid: m.head for m in served},
                    coldkey_of={m.uid: m.coldkey for m in served},
                    commit_blocks={m.uid: m.commit_block for m in served},
                    raw_commit_blocks=True, v51_block=w.v51, v511_block=w.v511,
                    v52_block=w.v52, v53_block=a.h_block,
                    boundary_hash_of=R13._boundary_hash, head_fetch=w.root.head_bytes.get,
                    epoch_embedder=w.embedder(True), v5_inputs=inputs, burn_uid=0, pooled=(),
                    published=None)
                if scored.finish_spec is not None:
                    scored.finish_spec(w.menus(e + 1))
                reveal = json.loads(R13._canon(scored.reveal))
                commit()
                reveal.pop("consensus_digest", None)
                reveal.pop("environment", None)
                out[str(e)] = {"reveal": reveal,
                               "weights": {str(u): x for u, x in zip(uids, weights)},
                               "spec": R13._canon(w.root.specs.get(
                                   e + v5_epoch.SPEC_LAG, (None, {}))[0].to_json()
                                   if w.root.specs.get(e + v5_epoch.SPEC_LAG, (None, {}))[0]
                                   else None)}
    finally:
        validator._v52_start_entries = saved
    from fugal_subnet import fingerprint
    digests.add(fingerprint.consensus_digest(fingerprint.environment_fingerprint(5, v51=True)))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"epochs": out, "digests": sorted(digests)}, f, sort_keys=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
