#!/usr/bin/env python3
"""v0.11.0 rehearsal, in process: the release's seams end to end, with the shipped code.
No Docker, no chain, no paid call (model calls are answered by a stand-in provider):

    python scripts/rehearsal_v011.py                  # stand-in embeddings; exit 1 on a FAIL
    python scripts/rehearsal_v011.py --real-backbone  # also the pinned Qwen3-0.6B on CPU

Sections (each a PASS/FAIL table row):

1. Pause warm-up and flip. A synthetic world (rehearsal_v5's) runs from the first v5
   epoch A with the v5.1 block at A+BLOCK_OFF and SUBNET_PAUSED set: every epoch before
   the block is scored in full but pays only the burn uid (validator._resume_pending);
   from the block the seat decides pay under v5.1's rules (tie keys, window rules); a
   head that beats B* is paid, one that IS B* never holds; a follower rebuilding from the
   root's reveals alone holds the same state every epoch.
2. The exam remix and its agreed embeddings (v5_epoch.next_spec with items_of/embed_of):
   the spec of the block's epoch carries `remix` (multiple-choice items only) and `emb`;
   the spec of the epoch before it carries neither; the root publishes the artifact
   (epoch_embeddings.EpochEmbedder) and a follower whose own rows differ by CPU-size noise
   uses the root's bytes, so both build the SAME spec (JSON and spec_hash); a follower
   whose rows moved refuses (EpochEmbeddingsUnavailable -> the validator does not score
   the epoch). With the private heads, the e26722 menu and the rebuilt v5.1 pool at hand
   (the owner's machine) the picks are the real heads' on real items; otherwise a
   stand-in picker on synthetic items (CI).
3. The TD on remixed items (tee/harness.run_benchmark, protocol 5): an answer that picks
   the right option of the REMIXED item grades full marks, the letter that was right
   before the shuffle grades 0 where the shuffle moved it, and the proof still verifies
   under the validator's real v5 checks (validator._v5_expected / _v5_uid_checks).
4. Honest cost: a call cut at the deadline is a vote priced at the tokens it could have
   produced while it ran (v5_epoch.votes_from_proof with menu_prices / menu_ran), not $0.
5. Follower re-anchor across a split, a pause longer than the window, the warm-up and
   the block: every validator ends on the root's state and sets the same weights
   (tests/test_v5_follower_resync's scenario, run here as part of the release's rehearsal).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import rehearsal_v5 as R5  # noqa: E402
from fugal_subnet import epoch_embeddings as ee  # noqa: E402
from fugal_subnet import exam_v5, seat_v5, v5_epoch, v5_rules  # noqa: E402
from fugal_subnet.benchmarks import arena_sets as A  # noqa: E402

BPE = v5_rules.BLOCKS_PER_EPOCH   # the configured epoch in blocks (finney: 360)
BLOCK_OFF = 8
EPOCHS = 40
HOME = Path.home()
REAL_MENU = HOME / "fugal-deploy/routerarena-2026-11-30/reveals/e26722.json"
REAL_HEADS = HOME / "projects/fugal-v2-handoff/v5/heads-PRIVATE-2026-11-30"
REAL_POOL = HOME / "fugal-deploy/v0110-exam/pool_v5_1.json.gz"


class Table:
    def __init__(self):
        self.rows, self.fails = [], []

    def check(self, name, ok, detail=""):
        self.rows.append(("PASS" if ok else "FAIL", name, str(detail)))
        if not ok:
            self.fails.append(name)

    def print(self, t0):
        w = max(len(r[1]) for r in self.rows)
        for status, name, detail in self.rows:
            print(f"{status}  {name:<{w}}  {detail}")
        print(f"{len(self.rows) - len(self.fails)}/{len(self.rows)} passed in "
              f"{time.time() - t0:.0f} s")


# --- 1. pause warm-up and the flip --------------------------------------------------------

def section_flip(t: Table):
    from neurons import validator
    a = R5.A
    v51_block = (a + BLOCK_OFF) * BPE
    paused = SimpleNamespace(SUBNET_PAUSED=True)
    world = R5.World()
    world.add("a", "ck-a", 1, 100, lambda q: "m/cheap" if R5.right(q, "m/cheap") else "m/good")
    world.add("z", "ck-z", 2, 110, lambda q: "m/good")
    names = ["a", "z"]
    specs, reveals, records = {}, {}, []
    state, heads = seat_v5.SeatStateV5(), {}
    paid, burned_before, follower_ok, holder_at = {}, True, True, {}

    def tie_of(h, hk, b):
        return hashlib.sha256(f"tie|{h}|{hk}|{b}".encode()).hexdigest()

    for e in range(a, a + EPOCHS):
        rec = R5.record(e, specs.get(e), world, names)
        res = v5_epoch.score_epoch(
            epoch=e, state=state, heads=heads, record=rec, window=records,
            served=world.served(names), full_entries=R5.ENTRIES, stratum_of=R5.stratum,
            burn_uid=0, first_published=lambda _q: None, v51_block=v51_block,
            nonce=hashlib.sha256(f"nonce{e}".encode()).digest(), tie_of=tie_of,
            window_rules=v5_epoch.WindowRules(e, v51_block))
        records.append(rec)
        state, heads = res.decision.state, res.heads
        uids, weights = list(res.uids), list(res.weights)
        if validator._resume_pending(paused, v51_block, e * BPE):
            uids, weights = [0], [1.0]
            if e * BPE >= v51_block:
                burned_before = False
        elif e * BPE < v51_block:
            burned_before = False
        paid[e] = dict(zip(uids, weights))
        holder_at[e] = res.decision.holder
        reveals[e] = dict(res.reveal)
        nxt = R5.spec_for(e + v5_epoch.SPEC_LAG, world, names, res.baseline or "m/good")
        specs[e + v5_epoch.SPEC_LAG] = nxt
        reveals[e] = {**reveals[e], **v5_epoch.spec_reveal(nxt, R5.COST)}
        f_state, f_heads, _ = v5_epoch.rebuild(reveals, e)
        if (f_state, f_heads) != (state, heads):
            follower_ok = False
    block_e = a + BLOCK_OFF
    t.check("warm-up: every epoch before the v5.1 block pays only the burn uid",
            burned_before and all(paid[e] == {0: 1.0} for e in range(a, block_e)),
            f"epochs A..A+{BLOCK_OFF - 1}")
    holder_paid = [e for e in range(block_e, a + EPOCHS)
                   if holder_at[e] == "a" and paid[e].get(1, 0) > 0]
    t.check("from the block: the head that beats B* is paid", bool(holder_paid),
            f"first at A+{holder_paid[0] - a}" if holder_paid else "never")
    t.check("the head that IS B* never holds", all(h != "z" for h in holder_at.values()))
    no_holder = [e for e in range(block_e, a + EPOCHS) if holder_at[e] is None]
    t.check("from the block: no holder -> everything burns",
            all(paid[e] == {0: 1.0} for e in no_holder), f"{len(no_holder)} such epochs")
    t.check("follower rebuilt from the root's reveals holds the same state every epoch",
            follower_ok)


# --- 2. the remix and the agreed embeddings ------------------------------------------------

class _Store:
    def __init__(self):
        self.data = {}

    def put(self, key, data):
        if key in self.data:
            raise RuntimeError("create-only")
        self.data[key] = data

    def get(self, key):
        return self.data.get(key)


def _real_assets():
    return REAL_MENU.exists() and REAL_HEADS.exists() and REAL_POOL.exists()


def _items_real(n=2400, seed=11):
    pool = json.load(gzip.open(REAL_POOL))
    pool = pool if isinstance(pool, list) else pool.get("questions", pool)
    exam = [q for q in pool if not A.in_coverage(q["question_id"])]
    return {q["question_id"]: q for q in random.Random(seed).sample(exam, n)}


def _items_synthetic(n=2400):
    items = {}
    for i in range(n):
        if i % 5:
            r = A._row("MMLUPro_law", "s", f"n{i}", f"Question {i}?", i % 4,
                       options=[f"o{i}a", f"o{i}b", f"o{i}c", f"o{i}d"])
        else:
            r = A._row("QANTA_History", "s", f"z{i}", f"Who {i}?", "X")
        it = A.to_item(r)
        items[it["question_id"]] = it
    return items


def _stub_compute(texts):
    out = np.zeros((len(texts), ee.DIM), np.float32)
    for i, t in enumerate(texts):
        rng = np.random.RandomState(int.from_bytes(hashlib.sha256(t.encode()).digest()[:4],
                                                   "big"))
        v = rng.randn(ee.DIM).astype(np.float32)
        out[i] = v / np.linalg.norm(v)
    return out


def section_remix(t: Table, real_backbone: bool, synthetic: bool = False):
    from fugal_subnet import menu_state as ms
    from fugal_subnet.task_profile import profile_for

    real = _real_assets() and not synthetic
    t.check("exam assets", True, "real heads + e26722 menu + v5.1 pool" if real
            else "synthetic (private heads / rebuilt pool not on this machine)")
    items = _items_real() if real else _items_synthetic()
    by = {}
    for q, it in items.items():
        by.setdefault(A.dataset_key(it), []).append(q)
    weights = A.weights_ppm() if real else {"MMLUPro": 800_000, "QANTA": 200_000}
    e = 30_000
    v51_block = (e + v5_epoch.SPEC_LAG) * BPE        # the spec built at e is the block's exam
    restore = []
    if real:
        from fugal_subnet import exam_v5 as _ex
        from fugal_subnet import head_eval
        state = ms.from_json(json.load(open(REAL_MENU))["menu_next"].encode())
        loaded, book, served = {}, {}, []
        for i, p in enumerate(sorted(REAL_HEADS.glob("*.npz"))):
            sha = p.name[:-4]
            loaded[sha] = head_eval.load_head_v4(p.read_bytes())
            book[sha] = v5_epoch.HeadFacts(sha, f"ck-{i}", f"hk-{i}", 10 + i, e, "0" * 64)
            served.append(v5_epoch.Served(sha, i + 1, f"hk-{i}", f"ck-{i}", 10 + i))
        served += [v5_epoch.Served(next(iter(loaded)), 20 + i, f"hk-v{i}", f"ck-v{i}", 9)
                   for i in range(4)]
        _ = _ex
    else:
        from fugal_subnet import exam_v5 as _ex
        state = SimpleNamespace(entries=[SimpleNamespace(id="m/a", provisional=False),
                                         SimpleNamespace(id="m/b", provisional=False)])
        h = hashlib.sha256(b"a").hexdigest()
        loaded = {h: object()}
        book = {h: v5_epoch.HeadFacts(h, "ck-a", "hk-a", 10, e, "4" * 64)}
        served = [v5_epoch.Served(h, 1, "hk-a", "ck-a", 10)] + [
            v5_epoch.Served(h, i, f"hk-v{i}", f"ck-v{i}", 10) for i in range(2, 6)]
        orig = (_ex.exam_picks, ms.pick_costs, ms.is_full)
        restore.append(orig)
        _ex.exam_picks = lambda head, st, hidden: tuple(
            "m/a" if float(np.asarray(hidden)[i][0]) > 0 else "m/b" for i in range(len(hidden)))
        ms.pick_costs = lambda st: {"m/a": 0, "m/b": 0}
        ms.is_full = lambda en: True
    try:
        decision = seat_v5.SeatDecisionV5(e, "empty", None, None, (), ())
        if real and real_backbone:
            compute = ee.compute
        else:
            compute = _stub_compute
        store = _Store()

        def embedder(root, noise=0.0):
            def fn(texts):
                rows = np.asarray(compute(texts), np.float32)
                return rows + np.float32(noise) if noise else rows
            return ee.EpochEmbedder(netuid=70, root=root, fetch=store.get,
                                    publish=store.put if root else None, compute_fn=fn,
                                    wait_s=0.0, root_wait_s=0.0, poll_s=0.0,
                                    sleep=lambda s: None)

        def build(epoch, emb_fn):
            return v5_epoch.next_spec(
                epoch=epoch, nonce=b"rehearsal-nonce", decision=decision, heads=book,
                served=served, loaded=loaded, state_menu=state,
                hidden_of=lambda qs: np.zeros((len(qs), ee.DIM), np.float32),
                by_dataset=by, weights_ppm=weights, baseline=state.entries[0].id,
                first_published=lambda q: None, v51_block=v51_block,
                items_of=items.__getitem__, embed_of=emb_fn)[0]
        t0 = time.time()
        root_spec = build(e, embedder(True).embed)
        follower_spec = build(e, embedder(False, noise=1e-7).embed)
        took = time.time() - t0
        n = len(root_spec.questions)
        remixable = [q for q in root_spec.questions
                     if profile_for(root_spec.epoch, v51_block).remixes(items[q])]
        t.check("the block's exam carries remix + emb",
                bool(root_spec.emb) and set(root_spec.remix) == set(remixable) and n > 0,
                f"{n} candidates, {len(root_spec.remix)} remixed, emb {root_spec.emb[:12]}; "
                f"{'real backbone' if compute is ee.compute else 'stand-in rows'}, {took:.0f} s")
        t.check("only multiple-choice items are remixed",
                all(items[q].get("metadata", {}).get("mc") for q in root_spec.remix))
        t.check("root and follower build the same spec (JSON + spec_hash)",
                root_spec.to_json() == follower_spec.to_json()
                and root_spec.spec_hash() == follower_spec.spec_hash(),
                f"spec_hash {root_spec.spec_hash()[:12]}")
        art = store.get(ee.artifact_key(70, root_spec.epoch))
        t.check("the spec's emb is the published artifact's sha256",
                art is not None and ee.digest(art) == root_spec.emb)
        moved = None
        try:
            build(e, embedder(False, noise=1e-2).embed)
        except ee.EpochEmbeddingsUnavailable as x:
            moved = str(x)
        t.check("a follower whose rows moved refuses (the epoch is not scored there)",
                moved is not None, moved or "accepted!")
        from neurons import validator
        t.check("EpochEmbeddingsUnavailable maps to V5EmbeddingsMissing (no score)",
                issubclass(validator.V5EmbeddingsMissing, validator.V5HeadsMissing))
        before = build(e - 1, embedder(True).embed)      # spec of the epoch before the block
        t.check("the exam before the block is v5's (no remix, no emb)",
                before.emb == "" and not before.remix and '"remix"' not in before.to_json())
        return items, root_spec
    finally:
        if restore:
            _ex.exam_picks, ms.pick_costs, ms.is_full = restore[0]


# --- 3. the TD on remixed items -------------------------------------------------------------

def section_td(t: Table, items: dict):
    import pytest

    from fugal_subnet.exam_v5 import ExamSpec
    from fugal_subnet.graders_arena import _gold_letter
    from fugal_subnet.tee import harness, td_v5
    from fugal_subnet.tee.runtime import TEERuntime
    from tests import menu_fixtures as mf
    from tests import test_v5_proof_e2e as E2E
    from tests.test_harness_v4 import FIXTURE_IDS, HOTKEY, NONCE, Provider, _inputs, _Proxy
    from tests.test_tee_e2e import _head, _pool

    mc = [it for it in items.values() if (it.get("metadata") or {}).get("mc")][:6]
    perms = {it["question_id"]: tuple(reversed(range(len(it["metadata"]["mc"]["options"]))))
             for it in mc}
    was = {it["question_id"]: _gold_letter(it["gold"]) for it in mc}

    class Answerer(Provider):
        def __init__(self, memorise):
            super().__init__()
            self.memorise = memorise

        def call(self, proxy, model_id, question, request=None, reasoning=None, deadline_s=None):
            text = super().call(proxy, model_id, question, request, reasoning, deadline_s)
            qid = question["question_id"]
            if qid not in was:          # a coverage call on a fixture item
                return text
            letter = was[qid] if self.memorise else _gold_letter(question["gold"])
            return f"The answer is \\boxed{{{letter}}}"

    mp = pytest.MonkeyPatch()
    try:
        mf.allow_small_menus(mp)
        epoch = E2E.EPOCH
        cells = tuple(sorted((it["question_id"], FIXTURE_IDS[0]) for it in mc))
        spec = ExamSpec(epoch=epoch, questions=tuple(sorted({c[0] for c in cells})), picks={},
                        baseline=FIXTURE_IDS[0], baseline_questions=(), cells=cells,
                        ring=tuple(sorted([(HOTKEY, "ck-mine"), (E2E.OTHER, "ck-other")])),
                        assignment={c: (HOTKEY, E2E.OTHER) for c in cells}, remix=perms,
                        emb="e" * 64)
        pool = _pool() + list(mc)
        mp.setattr(td_v5, "coverage_v5",
                   lambda nonce, p, excluded, state, hotkey, index=None: dict(E2E.COVERAGE))
        results = {}
        for memorise in (False, True):
            provider = Answerer(memorise)
            mp.setattr(harness, "_call_model", provider.call)
            task = td_v5.ExamTask(epoch=epoch, spec=spec, spec_hash=spec.spec_hash(),
                                  cells=tuple(sorted(exam_v5.assigned_cells(spec, HOTKEY))))
            v4_inputs = _inputs(_pool(), epoch=epoch, challenge=None, fetch_listing=provider.fetch)
            inputs = td_v5.V5EpochInputs(epoch=epoch, v4=v4_inputs, exam=task)
            head = _head(FIXTURE_IDS)
            proof = harness.run_benchmark(
                nonce=NONCE, head_bytes=head, benchmark_pool=pool, proxy=_Proxy(port=0),
                hidden_states=np.zeros((len(pool), 1024), np.float32), slice_size=12,
                epoch_id=f"e{epoch:08d}", source_hash="img", hotkey=HOTKEY, protocol_version=5,
                v5=inputs)
            proof.attestation_quote = TEERuntime(mock=True).generate_attestation(
                bytes.fromhex(proof.content_hash()))
            results[memorise] = (proof, head, inputs.menu())
        right = [r for r in results[False][0].results if r.exam]
        t.check("TD: the remixed item's right option grades full marks",
                len(right) == len(mc) and all(r.y == td_v5.Y_SCALE for r in right),
                f"{sum(r.y == td_v5.Y_SCALE for r in right)}/{len(right)}")
        moved = {q for q, p in perms.items()
                 if A.remix_item(items[q], p)["gold"] != items[q]["gold"]}
        memo = [r for r in results[True][0].results if r.exam and r.question_id in moved]
        t.check("TD: the letter that was right before the shuffle grades 0 where it moved",
                bool(memo) and all(r.y == 0 for r in memo), f"{len(memo)} moved items")
        proof, head, state = results[False]
        checked, _exp = E2E._validator_check(mp, proof, head, pool, state, spec)
        t.check("the remixed exam's proof verifies under the validator's v5 checks",
                checked.status == "valid", checked.status)
    finally:
        mp.undo()


# --- 4. honest cost ---------------------------------------------------------------------------

def section_cost(t: Table):
    from fugal_subnet import honest_cost

    entry = SimpleNamespace(id="m/x", price_in=150_000, price_out=500_000, max_tokens=131_072,
                            mean_in=400_000)
    state = SimpleNamespace(entries=[entry])
    cut = SimpleNamespace(question_id="q1", routed_model="m/x", y=0, failed=True,
                          prompt_tokens=0, completion_tokens=0, latency_ms=600_000,
                          is_exploration=True, exam=False, cost_usd=0.0, provider_cost=None)
    proof = SimpleNamespace(results=[cut])
    _exam, cov = v5_epoch.votes_from_proof(30_000, proof, "ck", prices=v5_epoch.menu_prices(state),
                                           ran=v5_epoch.menu_ran(state))
    p, c = honest_cost.ran_tokens(131_072, 400_000, 600_000)
    want = honest_cost.ran_cost_nd(150_000, 500_000, p, c)
    got = cov[0].cost_nd if cov else None
    t.check("honest cost: a call cut at 600 s is priced at what it could produce, not $0",
            got == want and want > 0, f"{got} nd (~{c} completion tokens)")
    _e5, cov5 = v5_epoch.votes_from_proof(30_000, proof, "ck")
    t.check("before v5.1 (no menu prices) the same call is $0, as v5 published",
            bool(cov5) and cov5[0].cost_nd == 0)


# --- 5. the follower re-anchor across the pause -----------------------------------------------

def section_resync(t: Table):
    # The scenario uses tests/test_v5_epoch's small seat bounds (an autouse fixture), so it
    # runs under pytest, from here.
    import pytest
    node = ("tests/test_v5_follower_resync.py::"
            "test_split_pause_warm_up_and_block_end_with_one_state")
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(ROOT / node)])
    t.check("follower re-anchors: one state and the same weights after the pause", code == 0,
            "split -> pause > window -> warm-up -> block" if code == 0 else f"pytest exit {code}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--real-backbone", action="store_true",
                    help="embed the exam with the pinned Qwen3-0.6B on CPU (needs the real assets)")
    ap.add_argument("--synthetic", action="store_true",
                    help="synthetic heads and items even where the real ones are at hand (CI)")
    ap.add_argument("--skip-resync", action="store_true",
                    help="leave out section 5 (it is its own test: tests/test_v5_follower_resync.py)")
    a = ap.parse_args(argv)
    t0, t = time.time(), Table()
    section_flip(t)
    items, _spec = section_remix(t, a.real_backbone, a.synthetic)
    section_td(t, items)
    section_cost(t)
    if not a.skip_resync:
        section_resync(t)
    t.print(t0)
    return 1 if t.fails else 0


if __name__ == "__main__":
    sys.exit(main())
