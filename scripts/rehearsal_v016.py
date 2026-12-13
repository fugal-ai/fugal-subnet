#!/usr/bin/env python3
"""v0.16.0 rehearsal, in process: protocol v5.5 driven through the shipped code, on
scripts/rehearsal_v015.py's world (v5.1 to v5.4 live, as on mainnet). No Docker, no chain,
no network, no paid call, no backbone (the exam embeddings are the world's stand-in rows):

    python scripts/rehearsal_v016.py          # exit 1 on a FAIL (tests/test_rehearsal_v016.py)

Three validators run the validator's own epoch function, `neurons.validator._v5_score`, with
real `v5_node.V5Node`s, across v5.5's block (F):

- the ROOT and a FOLLOWER with the v5.5 block;
- a SHADOW without it (what v0.15.0 computes), up to the epoch whose reveal publishes the
  spec of F (F - SPEC_LAG), where it must part.

One miner ("lin") moves to a head on routing backbone v2 at F - 1 (the first epoch a v2 head
may prove); the others keep their v1 heads. It checks: until F - SPEC_LAG every reveal and
weight vector is the shadow's byte for byte; root and follower agree every epoch; at F the
seat is cleared; the B* table reads nothing from F and F + 1; specs built from F carry picks
only for the v2 head; every spec's per-hotkey load is within the epoch's budget (640 from
F's exam); the TD's session asks for 2,048 tokens from F and accepts a v2 head from F - 1,
as the validator's expectation does.

SHORTENED FOR THE REHEARSAL, in process only, and restored afterwards: rehearsal_v013's.
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import rehearsal_v013 as R13  # noqa: E402
import rehearsal_v015 as R15  # noqa: E402

from fugal_subnet import exam_v5, head_eval, head_v2, v5_epoch, v5_node  # noqa: E402
from fugal_subnet.vendor import success_contract as contract  # noqa: E402

A, BPE = R13.A, R13.BPE
H, D = R15.H, R15.D                # v5.3's and v5.4's first epochs
F = D + 6                          # v5.5's first epoch
H_BLOCK, D_BLOCK, F_BLOCK = H * BPE, D * BPE, F * BPE
SHADOW_TO = F - v5_epoch.SPEC_LAG
LAST = F + 10
MOVER = "lin"
# The doubled exam (640 calls) uses questions up about twice as fast as v0.15.0's world
# allowed for: enough added questions that specs past F still have unused ones to draw.
R15.N_ADDED = 12_000


def _as_v2(raw: bytes) -> bytes:
    """The same head's arrays, naming routing backbone v2."""
    z = dict(np.load(io.BytesIO(raw), allow_pickle=False))
    z["profile_id"] = np.asarray(contract.BACKBONE_V2.profile_id)
    z["backbone_revision"] = np.asarray(contract.BACKBONE_V2.revision)
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


def _score(w, node, name, e, spec_exam, proofs, inputs, embedder, v55):
    v = w.validator
    served = w.miners
    scored, uids, weights, commit = v._v5_score(
        node, epoch_index=e, nonce=R13._nonce(e), exam=spec_exam, state=w.menus(e),
        verified_proofs=proofs, verified_heads={m.uid: m.raw for m in served},
        head_hashes={m.uid: m.head for m in served},
        coldkey_of={m.uid: m.coldkey for m in served},
        commit_blocks={m.uid: m.commit_block for m in served}, raw_commit_blocks=True,
        v51_block=w.v51, v511_block=w.v511, v52_block=w.v52, v53_block=H_BLOCK,
        v54_block=D_BLOCK, v55_block=v55,
        boundary_hash_of=R13._boundary_hash, head_fetch=w.root.head_bytes.get,
        epoch_embedder=embedder, v5_inputs=inputs, burn_uid=0, pooled=(), published=None)
    if scored.finish_spec is not None:
        scored.finish_spec(w.menus(e + 1))
    reveal = json.loads(R13._canon(scored.reveal))
    commit()
    w.log[name][e] = dict(weights=dict(zip(uids, weights)), reveal=reveal,
                          spec=node.specs.get(e + v5_epoch.SPEC_LAG, (None, {}))[0])
    return reveal


def run(t) -> None:
    from fugal_subnet.tee import td_v5, verify
    from neurons import validator

    blocks = (R13.B_BLOCK, R13.B_BLOCK, R13.C_BLOCK)
    saved = validator._v52_start_entries
    validator._v52_start_entries = lambda b: () if b is None else tuple(
        R13.ms.reseed_state(R13.v5_rules.first_epoch(b)).ids())
    t0 = time.time()
    try:
        w = R13.World(t, blocks)
        added = R15._added(w.oracle)
        with R15._Pinned(w.stored, added):
            inputs = validator._v5_inputs_from_pool(
                w.stored, w.emb, v51_block=w.v51, v52_block=w.v52, v54_block=D_BLOCK,
                added_v5_4=added)._replace(weights_ppm=dict(R15.WEIGHTS))
            w.emb.row.update({q["question_id"]: 0 for q in added})
            w.shadow = v5_node.V5Node(None, root=True)
            from types import SimpleNamespace
            v4 = SimpleNamespace(inputs_for=lambda e: SimpleNamespace(challenge=None),
                                 menu=lambda: w.menus(F))
            td = td_v5.V5Session(v4_session=v4, exam=None, first_epoch=0, pool=w.stored,
                                 v51_block=w.v51, v511_block=w.v511, v52_block=w.v52,
                                 v53_block=H_BLOCK, v54_block=D_BLOCK, added_v5_4=added,
                                 v55_block=F_BLOCK)
            mover = w.by[MOVER]
            v1_raw, v2_raw = mover.raw, _as_v2(mover.raw)
            v1_head = mover.head
            for e in range(A, LAST + 1):
                if e == F - 1:              # the first epoch a v2 head proves
                    mover.raw = v2_raw
                    mover.head = R13.hashlib.sha256(v2_raw).hexdigest()
                    mover.commit_block = (F - 1) * BPE + 5
                pool_e = validator._v5_era(inputs, e).pool
                spec_root = w.root.exam_for(e)
                proofs = w.proofs(e, spec_root[0], pool_e)
                w.root_reveals[e] = _score(w, w.root, "root", e, spec_root, proofs, inputs,
                                           w.embedder(True), F_BLOCK)
                _score(w, w.follower, "follower", e, w.follower.exam_for(e), proofs, inputs,
                       w.embedder(False), F_BLOCK)
                if e < SHADOW_TO:
                    _score(w, w.shadow, "shadow", e, w.shadow.exam_for(e), proofs, inputs,
                           w.embedder(False), None)
    finally:
        validator._v52_start_entries = saved
    Rl, Fo, S = w.log["root"], w.log["follower"], w.log["shadow"]
    t.check("world", True, f"A={A}, v5.4 at D=A+{D - A}, v5.5 at F=D+{F - D}, to "
            f"F+{LAST - F}; {time.time() - t0:.0f} s")
    same = [e for e in range(A, SHADOW_TO)
            if R13._canon(Rl[e]["reveal"]) == R13._canon(S[e]["reveal"])
            and Rl[e]["weights"] == S[e]["weights"]]
    t.check("up to F - SPEC_LAG - 1 every reveal and weight vector is this code's with the "
            "v5.5 block unset, byte for byte", len(same) == SHADOW_TO - A,
            f"{len(same)}/{SHADOW_TO - A} epochs")
    agree = all(R13._canon(Rl[e]["reveal"]) == R13._canon(Fo[e]["reveal"])
                and Rl[e]["weights"] == Fo[e]["weights"] for e in range(A, LAST + 1))
    t.check("root and follower: identical reveals and weights every epoch", agree)
    st = Rl[F]["reveal"]["seat_v5"]["state"]
    t.check("at F the seat is cleared (no holder, fallback or reverted heads)",
            st.get("holder") is None and "fallback" not in st and "reverted" not in st,
            json.dumps(st)[:200])
    tables = {e: Rl[e]["reveal"]["baseline_v5"]["table"] for e in (F, F + 1, F + 2)}
    t.check("the B* table reads nothing from F and F + 1, and F + 2's exam from F + 2",
            tables[F] == {} and tables[F + 1] == {} and bool(tables[F + 2]),
            f"entries: {[len(x) for x in tables.values()]}")
    v2_head = mover.head
    late = [Rl[e]["spec"] for e in range(F, LAST - 1) if Rl[e]["spec"] is not None]
    early = [Rl[e]["spec"] for e in range(A, F - 1) if Rl[e]["spec"] is not None]
    t.check("specs built from F carry picks only for the v2 head; before, for v1 heads",
            bool(late) and all(set(s.picks) <= {v2_head} for s in late)
            and any(v2_head in s.picks for s in late)
            and all(v2_head not in s.picks for s in early)
            and any(v1_head in s.picks for s in early),
            f"{len(late)} specs from F, {len(early)} before; v2 {v2_head[:8]} v1 {v1_head[:8]}; "
            f"late picks {[sorted(h[:8] for h in s.picks) for s in late]}; "
            f"late questions {[len(s.questions) for s in late]}; "
            f"early has v1 {sum(v1_head in s.picks for s in early)}")

    def max_load(s):
        load = {}
        for hks in s.assignment.values():
            for h in hks:
                load[h] = load.get(h, 0) + 1
        return max(load.values(), default=0)
    budgets = {e: (640 if e + v5_epoch.SPEC_LAG >= F else exam_v5.EXAM_CALLS_PER_HOTKEY)
               for e in range(A, LAST - 1) if Rl[e]["spec"] is not None}
    t.check("every spec's per-hotkey load is within its exam's budget (640 from F's exam)",
            all(max_load(Rl[e]["spec"]) <= b for e, b in budgets.items()),
            f"max loads {[max_load(Rl[e]['spec']) for e in budgets]}")
    menu = w.menus(F)
    td.exam = lambda e: None
    budgets_td = {e: td.inputs_for(e).answer_budget for e in (F - 1, F, F + 3)}
    t.check("the TD asks for 2,048 tokens from F, each entry's own limit before",
            budgets_td == {F - 1: None, F: 2048, F + 3: 2048}, str(budgets_td))
    ok = {}
    for e in (F - 2, F - 1, F):
        tdb = td.inputs_for(e).head_backbones
        exp = verify.expected_v5(w.menus(e), epoch=e, nonce=R13._nonce(e), pool=[],
                                 hotkey="hk", v511_block=w.v511, v53_block=H_BLOCK,
                                 v55_block=F_BLOCK)
        for name, raw in (("v1", v1_raw), ("v2", v2_raw)):
            a = head_eval.v4_head_verdict(raw, menu, v2_rules=True, backbones=tdb) is None
            b = head_eval.v4_head_verdict(raw, menu, v2_rules=True,
                                          backbones=exp.v4.head_backbones) is None
            ok[(e, name)] = (a, b)
    want = {(F - 2, "v1"): (True, True), (F - 2, "v2"): (False, False),
            (F - 1, "v1"): (True, True), (F - 1, "v2"): (True, True),
            (F, "v1"): (True, True), (F, "v2"): (True, True)}
    t.check("the TD and the validator accept the same heads: v2 from F - 1, v1 throughout",
            ok == want, str(ok))
    t.check("the pick backbone is v2 from F, v1 before",
            head_v2.pick_backbone(F - 1, F_BLOCK) is contract.BACKBONE_V1
            and head_v2.pick_backbone(F, F_BLOCK) is contract.BACKBONE_V2)


def main(argv=None) -> int:
    t0, t = time.time(), R13.Table()
    with R13.shortened():
        run(t)
    t.print(t0)
    return 1 if t.fails else 0


if __name__ == "__main__":
    sys.exit(main())
