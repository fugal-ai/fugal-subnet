#!/usr/bin/env python3
"""v0.15.0 rehearsal, in process: protocol v5.3 and v5.4 driven through the shipped code,
on scripts/rehearsal_v013.py's world. No Docker, no chain, no network, no paid call:

    python scripts/rehearsal_v015.py          # exit 1 on a FAIL (tests/test_rehearsal_v015.py)

Three validators run the validator's own epoch function, `neurons.validator._v5_score`, with
real `v5_node.V5Node`s from A (v5.1, v5.1.1 and v5.2 live, as on mainnet), across v5.3's
block (H) and v5.4's (D):

- the ROOT and a FOLLOWER with both blocks and the v5.4 pool (a synthetic stored pool plus
  added questions from a named substitute source, pinned by a manifest built here, loaded
  through `validator._v5_inputs_from_pool`);
- a SHADOW with the v5.3 block and no v5.4 block (what v0.14.0 computes), up to the epoch
  whose reveal publishes the spec of D (D - SPEC_LAG), where it must part.

It checks: until then every reveal and weight vector of the root is the shadow's byte for
byte (v5.2 before H, v5.2 plus the head limit from H); root and follower agree every epoch; from
D the specs draw from the v5.4 view, its substitutes included, and the TD's own session
(td_v5.V5Session with the v5.3 and v5.4 blocks) has every spec question; a 128-unit head is
refused before H and accepted from it, by the validator and the TD alike.

SHORTENED FOR THE REHEARSAL, in process only, and restored afterwards: rehearsal_v013's.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import rehearsal_v013 as R13  # noqa: E402

from fugal_subnet import head_v2, v5_epoch, v5_node  # noqa: E402
from fugal_subnet.benchmarks import arena_sets as AS  # noqa: E402

A, C, BPE = R13.A, R13.C, R13.BPE
H = C + 4                        # v5.3's first epoch
D = C + 10                       # v5.4's first epoch
H_BLOCK, D_BLOCK = H * BPE, D * BPE
# The last epoch a node without the v5.4 block agrees with: the reveal of D - SPEC_LAG
# publishes the spec of D, drawn from the v5.4 view (a validator must run v0.15.0 at least
# SPEC_LAG epochs before the block, as for v5.1 and v5.2).
SHADOW_TO = D - v5_epoch.SPEC_LAG
LAST = D + 8
N_ADDED = 1500
WEIGHTS = {"MMLUPro": 800_000, "QANTA": 200_000}
SUBS = {"MMLUPro": {"MMLUPro": 300_000, "SuperGPQA": 700_000}}


def _added(oracle) -> list[dict]:
    out = []
    for k in range(N_ADDED):
        i = R13.POOL_N + k
        r = AS._row("MMLUPro_physics", "SuperGPQA", f"g{i}", f"Q{i}# Hard question?", i % 4,
                    options=[f"o{i}{c}" for c in "abcd"])
        it = AS.to_item(r)
        it["metadata"]["source_dataset"] = "SuperGPQA"
        oracle.idx[it["question_id"]] = i
        out.append(it)
    return out


class _Pinned:
    """The v5.4 manifest pinned to this world's pool (restored afterwards)."""

    def __init__(self, stored, added):
        view = AS.view_v5_4(stored, added)
        v52 = AS.view_v5_2(stored)
        blob = gzip.compress(json.dumps(added).encode(), mtime=0)
        self.manifest = {
            "content_hash": AS.content_hash(view), "n_questions": len(view),
            "n_added": len(added), "added_sha256": hashlib.sha256(blob).hexdigest(),
            "v5_2_base": {"content_hash": AS.content_hash(v52), "n_questions": len(v52)},
            "excluded_from_v5_4": [], "weights_ppm": WEIGHTS, "sub_weights": SUBS}

    def __enter__(self):
        self.saved = AS.manifest_v5_4
        AS.manifest_v5_4 = lambda: self.manifest
        return self

    def __exit__(self, *exc):
        AS.manifest_v5_4 = self.saved


def _score(w, node, name, e, spec_exam, proofs, inputs, embedder, v54):
    v = w.validator
    served = w.miners
    scored, uids, weights, commit = v._v5_score(
        node, epoch_index=e, nonce=R13._nonce(e), exam=spec_exam, state=w.menus(e),
        verified_proofs=proofs, verified_heads={m.uid: m.raw for m in served},
        head_hashes={m.uid: m.head for m in served},
        coldkey_of={m.uid: m.coldkey for m in served},
        commit_blocks={m.uid: m.commit_block for m in served}, raw_commit_blocks=True,
        v51_block=w.v51, v511_block=w.v511, v52_block=w.v52, v53_block=H_BLOCK, v54_block=v54,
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
    from fugal_subnet.tee import td_v5
    from neurons import validator

    blocks = (R13.B_BLOCK, R13.B_BLOCK, R13.C_BLOCK)
    saved = validator._v52_start_entries
    validator._v52_start_entries = lambda b: () if b is None else tuple(
        R13.ms.reseed_state(R13.v5_rules.first_epoch(b)).ids())
    t0 = time.time()
    try:
        w = R13.World(t, blocks)
        added = _added(w.oracle)
        with _Pinned(w.stored, added):
            inputs54 = validator._v5_inputs_from_pool(
                w.stored, w.emb, v51_block=w.v51, v52_block=w.v52, v54_block=D_BLOCK,
                added_v5_4=added)._replace(weights_ppm=dict(WEIGHTS))
            inputs53 = validator._v5_inputs_from_pool(
                w.stored, w.emb, v51_block=w.v51, v52_block=w.v52)._replace(
                    weights_ppm=dict(WEIGHTS))
            w.emb.row.update({q["question_id"]: 0 for q in added})
            w.shadow = v5_node.V5Node(None, root=True)
            td = td_v5.V5Session(v4_session=None, exam=None, first_epoch=0, pool=w.stored,
                                 v51_block=w.v51, v52_block=w.v52, v53_block=H_BLOCK,
                                 v54_block=D_BLOCK, added_v5_4=added)
            same_spec, td_has = {}, {}
            for e in range(A, LAST + 1):
                pool_e = validator._v5_era(inputs54, e).pool
                spec_root = w.root.exam_for(e)
                proofs = w.proofs(e, spec_root[0], pool_e)
                w.root_reveals[e] = _score(w, w.root, "root", e, spec_root, proofs, inputs54,
                                           w.embedder(True), D_BLOCK)
                _score(w, w.follower, "follower", e, w.follower.exam_for(e), proofs, inputs54,
                       w.embedder(False), D_BLOCK)
                if spec_root[0] is not None:
                    have = {q["question_id"] for q in td.pool_for(e)}
                    td_has[e] = set(spec_root[0].questions) <= have
                if e < SHADOW_TO:
                    spec_s = w.shadow.exam_for(e)
                    same_spec[e] = (R13._canon(spec_s[0].to_json() if spec_s[0] else None)
                                    == R13._canon(spec_root[0].to_json() if spec_root[0] else None))
                    _score(w, w.shadow, "shadow", e, spec_s, proofs, inputs53,
                           w.embedder(False), None)
    finally:
        validator._v52_start_entries = saved
    Rl, F, S = w.log["root"], w.log["follower"], w.log["shadow"]
    t.check("world", True, f"A={A}, v5.2 at C=A+{C - A}, v5.3 at H=C+{H - C}, v5.4 at "
            f"D=C+{D - C}, to D+{LAST - D}; {time.time() - t0:.0f} s")
    same = [e for e in range(A, SHADOW_TO)
            if R13._canon(Rl[e]["reveal"]) == R13._canon(S[e]["reveal"])
            and Rl[e]["weights"] == S[e]["weights"]]
    t.check("up to D - SPEC_LAG - 1 every reveal and weight vector is this code's with the v5.4 block unset, byte "
            "for byte (v5.2, and from H v5.2 plus the head limit)", len(same) == SHADOW_TO - A,
            f"{len(same)}/{SHADOW_TO - A} epochs")
    t.check("before then the specs the shadow answers are the root's", all(same_spec.values()),
            f"{len(same_spec)} epochs")
    agree = all(R13._canon(Rl[e]["reveal"]) == R13._canon(F[e]["reveal"])
                and Rl[e]["weights"] == F[e]["weights"] for e in range(A, LAST + 1))
    t.check("root and follower: identical reveals and weights every epoch", agree)
    added_ids = {q["question_id"] for q in added}
    specs_after = [Rl[e]["spec"] for e in range(D - v5_epoch.SPEC_LAG, LAST - 1)
                   if Rl[e]["spec"] is not None]
    specs_before = [Rl[e]["spec"] for e in range(A, D - v5_epoch.SPEC_LAG)
                    if Rl[e]["spec"] is not None]
    # (this world's 1,500 substitutes are all in held specs after a few large exams, so
    # later specs have none left to draw or reuse: only the first specs are checked)
    t.check("from D the exam draws the v5.4 view's substitutes; before D never",
            bool(specs_after) and all(set(s.questions) & added_ids for s in specs_after[:3])
            and not any(set(s.questions) & added_ids for s in specs_before),
            f"{[len(set(s.questions) & added_ids) for s in specs_after]} of "
            f"{[len(s.questions) for s in specs_after]}; before {sum(len(set(s.questions) & added_ids) for s in specs_before)} "
            f"questions in {len(specs_after)} specs")
    t.check("the TD's session (v5.3 and v5.4 blocks, the added questions) holds every "
            "question of every spec", bool(td_has) and all(td_has.values()),
            f"{sum(td_has.values())}/{len(td_has)} epochs")
    lims = {e: head_v2.max_hidden(e, td.v53_block)
            for e in (H - 1, H, D)}
    t.check("the TD's head limit is the validator's: 64 before H, 128 from H",
            lims == {H - 1: 64, H: 128, D: 128}, str(lims))
    return Rl


# The last release: the old node of section 2 runs its own code, in a child process.
OLD_REF = "35233fd"          # validator-v0.14.0


def _old_tree(ref: str, into: str) -> str | None:
    """`ref` of this repository extracted into `into` (git archive: no worktree, no
    metadata), or None when the checkout does not have it (a shallow CI clone)."""
    try:
        arch = subprocess.run(["git", "-C", str(ROOT), "archive", ref], capture_output=True,
                              check=True, timeout=300).stdout
        subprocess.run(["tar", "-x", "-C", into], input=arch, check=True, timeout=300)
        return into
    except (subprocess.SubprocessError, OSError):
        return None


def section_old_code(t, root_log, tree: str) -> None:
    """The root's reveals, weights and next specs on this tree against the last release's
    own code (scripts/rehearsal_v015_old.py run with that tree first on the path), up to
    the epoch whose reveal publishes the spec of D. The consensus digest is compared too: it
    differs by design between releases (the registered names change) and is shown, not
    required to match; no score, weight, spec or re-anchor reads it."""
    from fugal_subnet import fingerprint

    with tempfile.TemporaryDirectory(prefix="rehearsal-v015-old-",
                                     dir=os.getenv("FUGAL_REHEARSAL_TMP") or None) as tmp:
        out = Path(tmp) / "old.json"
        env = {**os.environ, "PYTHONPATH": tree}
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "rehearsal_v015_old.py"),
                            tree, str(out), "--h-block", str(H_BLOCK), "--until",
                            str(SHADOW_TO)], cwd=tree, env=env, capture_output=True,
                           text=True, timeout=3600)
        if r.returncode != 0:
            t.check("the last release's own code ran the world", False, r.stderr[-400:])
            return
        old = json.loads(out.read_text(encoding="utf-8"))
    same = []
    for e in range(A, SHADOW_TO):
        o = old["epochs"].get(str(e))
        n = root_log.get(e)
        if o is None or n is None:
            continue
        nr = dict(n["reveal"])
        nr.pop("consensus_digest", None)
        nr.pop("environment", None)
        nw = {str(u): x for u, x in n["weights"].items()}
        ns = R13._canon(n["spec"].to_json() if n["spec"] is not None else None)
        if R13._canon(nr) == R13._canon(o["reveal"]) and nw == o["weights"] and ns == o["spec"]:
            same.append(e)
    t.check(f"against the last release's own code ({OLD_REF}, in a child process): every "
            "reveal, weight vector and next spec is the same until the spec of D",
            len(same) == SHADOW_TO - A, f"{len(same)}/{SHADOW_TO - A} epochs")
    new_d = fingerprint.consensus_digest(fingerprint.environment_fingerprint(5, v51=True))
    t.check("the consensus digest differs from the last release's, as every release's does "
            "(display only: read by no score, weight, spec or re-anchor path)", True,
            f"old {','.join(d[:16] for d in old['digests'])}, this {new_d[:16]}")


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--old-tree", help=f"a checkout of the last release ({OLD_REF}); default: "
                                       "extracted from this repository's history")
    ap.add_argument("--skip-old", action="store_true", help="leave out the old-code section")
    a = ap.parse_args(argv)
    t0, t = time.time(), R13.Table()
    with R13.shortened():
        root_log = run(t)
    if not a.skip_old:
        if a.old_tree:
            section_old_code(t, root_log, a.old_tree)
        else:
            with tempfile.TemporaryDirectory(prefix="rehearsal-v015-tree-",
                                             dir=os.getenv("FUGAL_REHEARSAL_TMP") or None) as d:
                tree = _old_tree(OLD_REF, d)
                if tree is None:
                    print(f"SKIP  the old-code section: {OLD_REF} is not in this checkout",
                          flush=True)
                else:
                    section_old_code(t, root_log, tree)
    t.print(t0)
    return 1 if t.fails else 0


if __name__ == "__main__":
    sys.exit(main())
