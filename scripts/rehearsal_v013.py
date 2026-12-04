#!/usr/bin/env python3
"""v0.13.0 rehearsal, in process: protocol v5.2 (the timeout rule, the bar, pay, our own
wording, the re-seeded menu and its rules) driven through the shipped code, with the v5.2
block SET through the environment of a non-finney chain. No Docker, no chain, no network, no
paid call:

    python scripts/rehearsal_v013.py          # exit 1 on a FAIL (tests/test_rehearsal_v013.py)

SECTION 1, the blocks. FUGAL_V5_1_BLOCK, FUGAL_V5_1_1_BLOCK and FUGAL_V5_2_BLOCK are set in a
child process on a local chain's genesis and read back through config.v5_1_block /
v5_1_1_block / v5_2_block, the readers both neurons use; the world below runs on those values.

SECTION 2, the world (scripts/rehearsal_v012.py's, moved past the v5.1 switch). Three
validators run the validator's own epoch function, `neurons.validator._v5_score`, with real
`v5_node.V5Node`s: the ROOT and a FOLLOWER with the v5.2 block (R = C), and a SHADOW without
it (what v0.12.x computes) up to R - 1. The menu is a real MenuState: the fixture menu before
R, the pinned v5.2 seed from R (menu_state.reseed_state, the reader rule every node and TD
applies), carried after it. The pool is a synthetic STORED pool (every templated item keeps
its row) through `validator._v5_inputs_from_pool`, the validator's own loading path, so the
exam of an epoch from R is drawn and remixed on the v5.2 view. Proofs are the TD's cells
(td_v5.coverage_plan and the spec's assignment) with labels from a fixed oracle, and three
behaviours of failed calls: a coldkey whose calls to one entry are REFUSED (fast), one whose
calls to another entry TIME OUT alone (not corroborated), and a majority whose calls to a
third entry TIME OUT (corroborated). The starting menu's ids come from
`validator._v52_start_entries`, the one place every validator path reads them.

SECTION 3, the wording: what the TD calls from R (td_v5.V5Session.pool_for, the harness's
remix) is the v5.2 wording, route_text unchanged; the validator's era views agree.

SECTION 4, the menu (lane M's parts): the seed at R for the root's node, a follower's node and
the TD (and an old-software reader failing safe), no join at R, health (a model most coldkeys
refuse stays while one answers it, leaves when nobody does), the join gate (one coldkey that
answers reliably), rule prices published with their listing document and the follower's audit
agreeing, and cost estimates ignoring refusals.

SHORTENED FOR THE REHEARSAL, in process only, and restored afterwards: the seat's N_MIN,
N_MIN_V5_1 and N0 (150) and the exam's reserve pace (FRESH_RESERVE_EPOCHS 20). Every v5.2
rule and constant is the shipped one.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import rehearsal_v011 as R11  # noqa: E402
import rehearsal_v012 as R12  # noqa: E402

from fugal_subnet import call_outcome, seat_v5, v5_epoch, v5_node, v5_rules  # noqa: E402
from fugal_subnet import epoch_embeddings as ee  # noqa: E402
from fugal_subnet import menu_state as ms  # noqa: E402
from fugal_subnet.benchmarks import arena_sets as AS  # noqa: E402

Table = R11.Table
BPE = v5_rules.BLOCKS_PER_EPOCH
A = 30_000                    # the first epoch of the world (v5.1 and v5.1.1 since A - 10)
B_BLOCK = (A - 10) * BPE      # the v5.1 = v5.1.1 block (already live)
C = A + 16                    # R: v5.2's first epoch
C_BLOCK = C * BPE
LAST = C + 26
POOL_N = 6000
Y = 10_000
TOKENS = (1000, 2000)
NETUID = 70
LOCAL_GENESIS = "0x" + "ab" * 32

_nonce, _boundary_hash, _canon = R12._nonce, R12._boundary_hash, R12._canon


@contextmanager
def shortened():
    saved = [(seat_v5, "N_MIN"), (seat_v5, "N_MIN_V5_1"), (seat_v5, "N0"),
             (v5_epoch, "FRESH_RESERVE_EPOCHS")]
    old = [(m, n, getattr(m, n)) for m, n in saved]
    seat_v5.N_MIN = seat_v5.N_MIN_V5_1 = seat_v5.N0 = 150
    v5_epoch.FRESH_RESERVE_EPOCHS = 20
    try:
        yield
    finally:
        for m, n, v in old:
            setattr(m, n, v)


# --- section 1: the blocks through the environment --------------------------------------------


def section_env(t: Table) -> tuple[int, int, int]:
    """(v5.1, v5.1.1, v5.2 blocks) as a neuron on a local chain reads them from its env."""
    env = {**os.environ, "FUGAL_V5_1_BLOCK": str(B_BLOCK), "FUGAL_V5_1_1_BLOCK": str(B_BLOCK),
           "FUGAL_V5_2_BLOCK": str(C_BLOCK)}
    code = ("import json; from fugal_subnet import config as c; g=%r\n"
            "try:\n    f = c.v5_2_block(c.FINNEY_GENESIS_HASH)\n"
            "except ValueError:\n    f = 'refused'\n"
            "print(json.dumps([c.v5_1_block(g), c.v5_1_1_block(g), c.v5_2_block(g), f]))"
            % LOCAL_GENESIS)
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=str(ROOT),
                         capture_output=True, text=True, timeout=300)
    got = json.loads(out.stdout.strip().splitlines()[-1]) if out.returncode == 0 else None
    t.check("env: a local chain's neuron reads the v5.1, v5.1.1 and v5.2 blocks from its "
            "environment; on finney the variable is refused (the block is compiled)",
            got == [B_BLOCK, B_BLOCK, C_BLOCK, "refused"], got or out.stderr[-300:])
    t.check("env: R = v5_rules.first_epoch(the v5.2 block) is the world's C",
            v5_rules.first_epoch(C_BLOCK) == C, f"R = {v5_rules.first_epoch(C_BLOCK)}")
    if got is None:
        return B_BLOCK, B_BLOCK, C_BLOCK
    return got[0], got[1], got[2]


# --- the world's menus ---------------------------------------------------------------------------


class Menus:
    """MenuState(e): the fixture menu before C; from C the pinned v5.2 seed
    (menu_state.reseed_state, the reader rule), carried after it.

    TODO(menu pass, done in section 4): the menus here are not derived by the root's
    step; section 4 drives the step, the publisher and the audit across C."""

    def __init__(self):
        from tests import menu_fixtures as fx

        self.pre = fx.wide_state(epoch=A)
        self.seed = ms.reseed_state(C)
        self.cache: dict[int, ms.MenuState] = {}

    def __call__(self, e: int) -> ms.MenuState:
        if e not in self.cache:
            if e < C:
                s = dataclasses.replace(self.pre, epoch=e)
            else:
                s = dataclasses.replace(self.seed, epoch=e)
            self.cache[e] = s
        return self.cache[e]

    def order(self) -> tuple[list[str], int]:
        """(every id the heads have a row for, how many of them, from the start, are
        ever a question's right entry): the fixture menu's ids, then the cheaper half of
        the seed's (by price), then the rest of the seed's. A router that reads the right
        entry then routes to cheap correct entries, so it beats the bar by a margin that
        does not depend on the shipped seed's size or prices (with every seed entry
        answerable, a seed of dear models left the holder's lead over the bar inside the
        bound: the 28-entry seed of 2026-12-04)."""
        pre = sorted(self.pre.ids())
        seed = sorted(self.seed.entries, key=lambda e: (e.price_in + e.price_out, e.id))
        cheap = [e.id for e in seed[:max(1, len(seed) // 2)]]
        dear = [e.id for e in seed if e.id not in cheap]
        return pre + cheap + dear, len(pre) + len(cheap)


class Oracle(R12.Oracle):
    """rehearsal_v012's oracle, the right entry of each question drawn among the first
    `answerable` ids only (Menus.order)."""

    def __init__(self, order, answerable: int):
        super().__init__(order)
        self.m = int(answerable)

    def d(self, i: int) -> int:
        return R12._h("d", i) % self.m


# --- the world --------------------------------------------------------------------------------


class Miner(R12.Miner):
    pass


class World:
    """The root, a follower and a shadow on the validator's own epoch function."""

    def __init__(self, t: Table, blocks):
        from neurons import validator

        self.t, self.validator = t, validator
        self.v51, self.v511, self.v52 = blocks
        self.menus = Menus()
        order, answerable = self.menus.order()
        self.oracle = Oracle(order, answerable)
        self.items = R12.make_pool(self.oracle, POOL_N)
        self.stored = list(self.items.values())
        self.emb = SimpleNamespace(aligned=self.oracle.rows_of_qids,
                                   covers=lambda qids: [], row={q: 0 for q in self.items})
        # the validator's own loading path: the stored pool -> EraPools -> _V5Inputs
        self.inputs = validator._v5_inputs_from_pool(self.stored, self.emb, v51_block=self.v51,
                                                     v52_block=self.v52)
        self.inputs = self.inputs._replace(weights_ppm={"MMLUPro": 800_000, "QANTA": 200_000})
        self.inputs_shadow = validator._v5_inputs_from_pool(
            [dict(q, metadata={k: v for k, v in q["metadata"].items() if k != "row"})
             for q in self.stored], self.emb, v51_block=self.v51, v52_block=None)
        self.inputs_shadow = self.inputs_shadow._replace(
            weights_ppm={"MMLUPro": 800_000, "QANTA": 200_000})
        raws = R12.head_bytes(order)
        uids = {"lin": 1, **{f"v{v}": 10 + v for v in range(5)}}
        self.miners = [Miner(n, uids[n], raws[n]) for n in uids]
        self.by = {m.name: m for m in self.miners}
        seed_ids = sorted(self.menus.seed.ids())
        pre_ids = sorted(self.menus.pre.ids())
        # failed-call behaviours (by coldkey and entry), in force before and after C
        self.refused = (self.by["v0"].coldkey, seed_ids[0], pre_ids[0])
        self.lone = (self.by["v1"].coldkey, seed_ids[1], pre_ids[1])
        self.majority = ({self.by[n].coldkey for n in ("v1", "v2", "v3", "v4")},
                         seed_ids[2], pre_ids[2])
        self.store = R12._Store()
        self.root = v5_node.V5Node(None, root=True)
        self.root_reveals: dict[int, dict] = {}
        self.follower = v5_node.V5Node(
            None, root=False,
            read_published=lambda e: v5_epoch.spec_from_reveal(
                self.root_reveals.get(e - v5_epoch.SPEC_LAG) or {}))
        self.shadow = v5_node.V5Node(None, root=True)
        self.log: dict[str, dict[int, dict]] = {"root": {}, "follower": {}, "shadow": {},
                                                "late": {}}
        self.late = None

    def embedder(self, root: bool):
        def fn(texts):
            rows = self.oracle.rows_of_texts(texts)
            return rows if root else rows + np.float32(1e-7)
        return ee.EpochEmbedder(netuid=NETUID, root=root, fetch=self.store.get,
                                publish=self.store.put if root else None, compute_fn=fn,
                                wait_s=0.0, root_wait_s=0.0, poll_s=0.0, sleep=lambda s: None)

    def how(self, ck: str, entry: str) -> str:
        if ck == self.refused[0] and entry in self.refused[1:]:
            return "refuse"
        if ck == self.lone[0] and entry in self.lone[1:]:
            return "timeout"
        if ck in self.majority[0] and entry in self.majority[1:]:
            return "timeout"
        return "answer"

    def _result(self, m: Miner, q, entry, exam):
        how = self.how(m.coldkey, entry)
        failed = how != "answer"
        return SimpleNamespace(
            question_id=q, routed_model=entry, exam=exam, failed=failed,
            y=0 if failed else self.oracle.y(q, entry),
            prompt_tokens=0 if failed else TOKENS[0], completion_tokens=0 if failed else TOKENS[1],
            latency_ms={"answer": 900, "refuse": 1_200, "timeout": 600_000}[how],
            not_started=None, provider_cost=None, cost_usd=0.0)

    def proofs(self, e: int, spec, pool):
        from fugal_subnet.tee import td_v5

        menu = self.menus(e)
        excluded = set(spec.questions) if spec is not None else set()
        on_menu = set(menu.ids())
        out = {}
        for m in self.miners:
            results = []
            if spec is not None:
                for (q, ent), hks in sorted(spec.assignment.items()):
                    if m.hotkey in hks and ent in on_menu:
                        results.append(self._result(m, q, ent, True))
            dense, scattered = td_v5.coverage_plan(_nonce(e), pool, excluded, menu, m.hotkey,
                                                   spec=spec)
            for q, ent in sorted(set(dense) | set(scattered.items())):
                results.append(self._result(m, q, ent, False))
            out[m.uid] = SimpleNamespace(hotkey=m.hotkey, weights_hash=m.head, results=results)
        return out

    def score(self, node, name, e, spec_exam, proofs, v52, inputs, embedder):
        v = self.validator
        served = self.miners
        scored, uids, weights, commit = v._v5_score(
            node, epoch_index=e, nonce=_nonce(e), exam=spec_exam, state=self.menus(e),
            verified_proofs=proofs, verified_heads={m.uid: m.raw for m in served},
            head_hashes={m.uid: m.head for m in served},
            coldkey_of={m.uid: m.coldkey for m in served},
            commit_blocks={m.uid: m.commit_block for m in served}, raw_commit_blocks=True,
            v51_block=self.v51, v511_block=self.v511, v52_block=v52,
            boundary_hash_of=_boundary_hash, head_fetch=self.root.head_bytes.get,
            epoch_embedder=embedder, v5_inputs=inputs, burn_uid=0, pooled=(), published=None)
        if scored.finish_spec is not None:
            scored.finish_spec(self.menus(e + 1))
        reveal = json.loads(_canon(scored.reveal))
        commit()
        self.log[name][e] = dict(
            decision=scored.decision, weights=dict(zip(uids, weights)), reveal=reveal,
            spec=node.specs.get(e + v5_epoch.SPEC_LAG, (None, {}))[0], void=spec_exam[2],
            record=node.records[-1], bar=node.seat.bar)
        return reveal

    def run(self, last: int, late_from: int):
        v = self.validator
        for e in range(A, last + 1):
            if e == late_from:
                # a validator that starts here: its state rebuilt from the root's reveals alone
                self.late = v5_node.V5Node(None, root=False,
                                           read_published=self.follower.read_published)
                self.log["late_resync"] = self.late.resync(self.root_reveals, e)
                self.late.head_bytes = dict(self.root.head_bytes)
            pool_e = v._v5_era(self.inputs, e).pool
            spec_root = self.root.exam_for(e)
            proofs = self.proofs(e, spec_root[0], pool_e)
            self.root_reveals[e] = self.score(self.root, "root", e, spec_root, proofs, self.v52,
                                              self.inputs, self.embedder(True))
            self.score(self.follower, "follower", e, self.follower.exam_for(e), proofs, self.v52,
                       self.inputs, self.embedder(False))
            if self.late is not None:
                self.score(self.late, "late", e, self.late.exam_for(e), proofs, self.v52,
                           self.inputs, self.embedder(False))
            if e < C:
                spec_s = self.shadow.exam_for(e)
                self.log["shadow"].setdefault("same_spec", {})[e] = (
                    _canon(spec_s[0].to_json() if spec_s[0] else None)
                    == _canon(spec_root[0].to_json() if spec_root[0] else None))
                self.score(self.shadow, "shadow", e, spec_s, proofs, None, self.inputs_shadow,
                           self.embedder(False))
        return self


# --- section 2: the world's checks -------------------------------------------------------------


def _paid(weights: dict) -> dict:
    return {u: w for u, w in weights.items() if u != 0 and w > 0}


def section_world(t: Table, blocks, start_ids=None):
    from neurons import validator

    saved = validator._v52_start_entries
    w_holder: dict = {}
    try:
        def start(v52_block):
            return () if v52_block is None else tuple(start_ids or ms.reseed_state(
                v5_rules.first_epoch(v52_block)).ids())
        validator._v52_start_entries = start
        t0 = time.time()
        late_from = C + 18
        w = World(t, blocks).run(LAST, late_from)
        w_holder["w"] = w
    finally:
        validator._v52_start_entries = saved
    R, F, S, L = w.log["root"], w.log["follower"], w.log["shadow"], w.log["late"]
    lin = w.by["lin"]
    t.check("world", True, f"A={A}, R=C=A+{C - A} (v5.2 block {C_BLOCK}), epochs A..C+{LAST - C}; "
            f"{time.time() - t0:.0f} s")

    # before R: today's bytes
    same = [e for e in range(A, C) if _canon(R[e]["reveal"]) == _canon(S[e]["reveal"])
            and R[e]["weights"] == S[e]["weights"]]
    t.check("before R every reveal and weight vector is the v5.1 node's byte for byte "
            "(a node without the block, the v5.1 pool)", len(same) == C - A,
            f"{len(same)}/{C - A} epochs")
    t.check("before R the specs the shadow answers are the root's (the specs of R and R+1 too: "
            "route_text is the same in every era)", all(S["same_spec"].values()),
            f"{len(S['same_spec'])} epochs")
    # votes from R
    rec = R[C + 2]["record"]
    ref_ck, ref_seed, ref_pre = w.refused
    t.check("from R a refused call is no vote (before R it was a failed vote)",
            not any(v.coldkey == ref_ck and v.entry == ref_seed for v in rec.coverage + rec.votes)
            and any(v.coldkey == ref_ck and v.entry == ref_pre and v.failed
                    for e in range(C - 3, C) for r in [R[e]["record"]]
                    for v in r.coverage + r.votes),
            f"refusing coldkey {ref_ck}, entry {ref_seed}")
    lone_ck, lone_seed, _ = w.lone
    maj_cks, maj_seed, _ = w.majority
    rules = v5_epoch.WindowRules(deciding_epoch=C + 2, v51_block=w.v51, v511_block=w.v511,
                                 v52_block=w.v52)
    kept_ex, kept_cov = v5_epoch.counted(rec, rules)
    kept = kept_ex + kept_cov
    lone_in_rec = [v for v in rec.coverage + rec.votes if v.coldkey == lone_ck
                   and v.entry == lone_seed and v.failed]
    maj_in_rec = [v for v in rec.coverage + rec.votes if v.coldkey in maj_cks
                  and v.entry == maj_seed and v.failed]
    t.check("a timed-out call is a vote in the record (row unchanged) ...",
            bool(lone_in_rec) and bool(maj_in_rec),
            f"{len(lone_in_rec)} lone, {len(maj_in_rec)} majority timeouts at C+2")
    t.check("... a lone timeout is not corroborated and does not count",
            not any(v.entry == lone_seed and v.failed for v in kept),
            f"callers of {lone_seed}: {len({v.coldkey for v in rec.coverage + rec.votes if v.entry == lone_seed})}")
    t.check("... timeouts by at least half the callers count (a wrong answer)",
            any(v.entry == maj_seed and v.failed for v in kept),
            f"callers of {maj_seed}: {len({v.coldkey for v in rec.coverage + rec.votes if v.entry == maj_seed})}, "
            f"timing out {len({v.coldkey for v in maj_in_rec})}")

    # warm-up, the bar, pay
    ev = {e: R[e]["decision"].event for e in range(C, LAST + 1)}
    bar = {e: R[e]["bar"] for e in range(C, LAST + 1)}
    warm = [e for e in range(C, LAST + 1) if ev[e] == "warmup"]
    set_at = next((e for e in range(C, LAST + 1) if bar[e] is not None), None)
    t.check("from R: warm-up (event 'warmup', nobody paid, the whole vector burns) until the "
            "bar is set", bool(warm) and warm[0] == C and all(
                R[e]["weights"] == {0: 1.0} for e in warm)
            and set_at is not None and warm == list(range(C, set_at)),
            f"warm-up C..C+{set_at - C - 1}" if set_at else "no bar")
    bdoc = R[set_at]["reveal"][v5_epoch.BASELINE_KEY]["bar"] if set_at else {}
    t.check("the bar latches once every starting entry still on the menu has 100 grades "
            "(or after 16 epochs), and is published (seat state and baseline_v5.bar)",
            set_at is not None and bdoc.get("event") == "set"
            and R[set_at]["reveal"][v5_epoch.SEAT_KEY]["state"].get("bar") == bar[set_at]
            and (bdoc.get("waiting") == [] or set_at - C >= v5_epoch.BAR_READY_MAX_EPOCHS_V5_2),
            f"set at C+{set_at - C} to {bar[set_at]}" if set_at else "never")
    t.check("the bar is never unset once set", set_at is not None and all(
        bar[e] is not None for e in range(set_at, LAST + 1)))
    paid_post = [e for e in range(C, LAST + 1) if _paid(R[e]["weights"])]
    t.check("pay resumes only after the bar is set, once the holder is proven against it",
            bool(paid_post) and set_at is not None and paid_post[0] > set_at,
            f"first paid at C+{paid_post[0] - C}" if paid_post else "never paid")
    burn_ok = [e for e in paid_post if
               abs(R[e]["weights"].get(lin.uid, 0) - float(seat_v5.PAID_FRACTION
                                                           * Fraction(str(seat_v5.SEAT_SHARES[0]))))
               < 1e-9 and abs(sum(R[e]["weights"].values()) - 1) < 1e-9]
    if paid_post:
        d = R[paid_post[0]]["decision"]
        u51, w51 = seat_v5.weights(d, {lin.head: lin.uid}, burn_uid=0, empty_to_champion=True)
        v51_lin = dict(zip(u51, w51)).get(lin.uid, 0)
    else:
        v51_lin = None
    t.check("from R an empty seat's share burns: the holder alone gets 85% of the paid "
            "fraction, the rest burns (v5.1's rule would give it the whole paid fraction, "
            f"{v51_lin})", bool(paid_post) and burn_ok == paid_post
            and v51_lin is not None and abs(v51_lin - float(seat_v5.PAID_FRACTION)) < 1e-9,
            f"lin {R[paid_post[0]]['weights'].get(lin.uid):.4f}, burn "
            f"{R[paid_post[0]]['weights'].get(0):.4f}" if paid_post else "")
    specs_bar = [R[e]["spec"] for e in range(set_at, LAST - 1) if R[e]["spec"] is not None] \
        if set_at else []
    t.check("specs built from the bar's epoch are graded against the bar",
            bool(specs_bar) and all(s.baseline == bar[set_at] for s in specs_bar))

    # two validators and a late one
    same_all = all(_canon(R[e]["reveal"]) == _canon(F[e]["reveal"])
                   and R[e]["weights"] == F[e]["weights"] for e in range(A, LAST + 1))
    voids = [e for e in range(A + v5_epoch.SPEC_LAG, LAST + 1) if F[e]["void"] is not None]
    t.check("root and follower: identical reveals (seat, bar, B*) and weights every epoch, "
            "no void exam", same_all and not voids, f"void at {voids[:4]}")
    late = sorted(L)
    t.check("a validator that starts after the bar latched rebuilds from the root's reveals "
            "and agrees on seat, bar and weights",
            w.log.get("late_resync") is True and bool(late) and all(
                _canon(L[e]["reveal"]) == _canon(R[e]["reveal"])
                and L[e]["weights"] == R[e]["weights"] and L[e]["bar"] == R[e]["bar"]
                for e in late), f"from C+{late[0] - C}: {len(late)} epochs" if late else "")
    return w_holder["w"]


# --- section 3: the wording ---------------------------------------------------------------------


def section_wording(t: Table, w: World):
    from fugal_subnet.tee import td_v5
    from neurons import validator

    sess = td_v5.V5Session(v4_session=None, exam=None, first_epoch=A, pool=w.stored,
                           v51_block=w.v51, v511_block=w.v511, v52_block=w.v52)
    before, after = sess.pool_for(C - 1), sess.pool_for(C)
    by_b = {q["question_id"]: q for q in before}
    ok_route = all(q["route_text"] == by_b[q["question_id"]]["route_text"] for q in after)
    rows = {q["question_id"]: AS.stored_row(q) for q in w.stored}
    v52_prompts = all(q["prompt"] == AS.format_prompt(rows[q["question_id"]], AS.ERA_V5_2)
                      for q in after)
    old_prompts = all(q["prompt"] == AS.format_prompt(rows[q["question_id"]], AS.ERA_V5_1)
                      for q in before)
    changed = sum(q["prompt"] != by_b[q["question_id"]]["prompt"] for q in after)
    t.check("TD: from R the calls are prompted in the v5.2 wording, before R in RouterArena's; "
            "route_text is unchanged", ok_route and v52_prompts and old_prompts
            and changed == len(after), f"{changed}/{len(after)} prompts reworded")
    mc = next(q for q in after if AS.remixable(q))
    perm = AS.remix_perm(b"k" * 32, mc["question_id"], len(mc["metadata"]["mc"]["options"]))
    rx = AS.remix_item(mc, perm)
    rx_old = AS.remix_item(by_b[mc["question_id"]], perm)
    t.check("TD: a remixed exam item from R is asked in the v5.2 wording, same route text and "
            "gold as the old wording's remix", AS.wording_era(mc) == AS.ERA_V5_2
            and rx["route_text"] == rx_old["route_text"] and rx["gold"] == rx_old["gold"]
            and rx["prompt"] != rx_old["prompt"])
    va, vb = validator._v5_era(w.inputs, C), validator._v5_era(w.inputs, C - 1)
    t.check("validator: its era view from R is the TD's pool (prompts, gold), before R the v5.1 "
            "pool; its own inputs keep the v5.1 pool (no stored rows held)",
            [q["prompt"] for q in va.pool] == [q["prompt"] for q in after]
            and [q["prompt"] for q in vb.pool] == [q["prompt"] for q in before]
            and not any("row" in q["metadata"] for q in w.inputs.pool))
    from fugal_subnet import task_profile
    t.check("deadline: the profile of R holds a call to what the timeout rule reads",
            1000 * task_profile.profile_for(C, w.v51, w.v52).deadline_s
            == call_outcome.deadline_ms(False))


# --- section 4: the menu across R (lane M's parts, through the validator's menu epoch) -------------


class _Patch:
    """setattr with undo, for the in-process fixtures of section 4."""

    def __init__(self):
        self.undo = []

    def set(self, obj, name, value):
        self.undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def restore(self):
        for obj, name, value in reversed(self.undo):
            setattr(obj, name, value)


def section_menu(t: Table, tmp: Path):
    """The root's and a follower's menu work across R, each through
    validator._v4_menu_epoch (real summaries of synthetic proofs, real step, the root's
    publisher and the follower's audit), on the menu fixtures' signed list and a
    fixture seed (the shipped seed names the shipped list, which this world's signer
    did not sign); the TD's read and an old-software reader at R."""
    import tempfile
    import urllib.error  # noqa: F401 - the harness's opener raises it

    from fugal_subnet import chain_proposals as cp
    from fugal_subnet import menu_inputs as mi
    from fugal_subnet import menu_publish as mp
    from fugal_subnet import menu_rules as mr
    from fugal_subnet.benchmarks.slicer import epoch_id_for_block
    from fugal_subnet.routing_protocol import identity_v4
    from fugal_subnet.tee import td_v4, verify
    from fugal_subnet.tee.proof import BenchmarkProof, QuestionResult
    from neurons import validator
    from tests import menu_fixtures as fx
    from tests import test_menu_publish as TMP
    from tests import test_menu_reseed as TMR
    from tests.signed_list_fixtures import Signer

    R4 = TMR.R                                     # 102: the fixture world's R
    KEEP, DROP = "lab-a/model-one@high", "lab-b/model-two"
    p = _Patch()
    try:
        tmp = Path(tempfile.mkdtemp(dir=tmp))
        signer = Signer(tmp, "release")
        p.set(mr, "list_signers", lambda: signer.signers_line().encode())
        # a refresh every 5 epochs (the step writing the menu of 105 refreshes; R + 1 = 103
        # does not, set_v5_2_block's rule at this cadence), on every reader and the step
        p.set(ms, "READER_PARAMS", dataclasses.replace(ms.READER_PARAMS, min_entries=1,
                                                       refresh_epochs=5))
        base = fx.wide_state(epoch=99)
        # the seed as the builder writes it: the fixture menu less one entry, at new prices
        seed_doc = dataclasses.replace(
            TMR.seed_doc(), entries=tuple(
                dataclasses.replace(e, joined_epoch=0, scored_from=0, proposer="",
                                    price_in=e.price_in * 2, explore_pairs=0)
                for e in base.entries if e.id != TMR.CUT))
        seed_path = tmp / "menu_v5_2_seed.json"
        seed_path.write_bytes(ms.canonical_json(seed_doc))
        p.set(ms, "RESEED_PATH", seed_path)
        reader = mr.reseed_params(ms.READER_PARAMS, R4)
        step = mr.v52_step_params(dataclasses.replace(fx.PARAMS, refresh_epochs=5), R4)
        w = TMP.World(tmp, signer, base=base, step_params=step, reader_params=reader)
        import fugal_subnet.commit_reveal as cr
        p.set(cr, "EPOCH_DIR", str(w.epoch_dir))
        # the root's publisher as the validator builds it: the reader's params and the
        # rule listings its step kept (listing_bytes)
        w.publisher = mp.MenuPublisher(netuid=TMP.NETUID, store=w.store, held=w.root.book.held,
                                       lists=w.root.lists, params=reader, clock=w.clock,
                                       listing_bytes=w.root.book.bytes_of)
        bare = mp.MenuPublisher(netuid=TMP.NETUID, store=w.store, held=w.root.book.held,
                                lists=w.root.lists, params=reader, clock=w.clock)
        f = w.node("follower")
        sha = {}
        f.read_reveal_sha = lambda k: sha.get(int(k))
        f.root_rule_listing = validator._v4_root_rule_listing(f, reference_dir=str(w.epoch_dir))
        f.fetch_listing = lambda h: mp.fetch_rule_listing(h, bucket=TMP.BUCKET, netuid=TMP.NETUID,
                                                          opener=w.store.opener)
        w.step_params, w.reader_params = fx.PARAMS, None
        old = w.node("follower-old")                  # a node on the old rules (no block)
        listing_reads = []

        def fetch_listing(model):
            listing_reads.append(model)
            return TMR._page(model, "0.000002", "0.000008")

        cats = {f"q{k}-{i}": "arena" for k in range(95, R4 + 8) for i in range(60)}

        def proofs(k, menu):
            """Each coldkey calls every entry three times. ck1 answers every call; ck2 and
            ck3 are refused on KEEP (fast) and one of ck2's calls to KEEP times out; from
            R every coldkey's calls to DROP are refused. Every other call is answered (no
            coldkey fails more than the outage share, so every epoch counts)."""
            out, ck = {}, {}
            ids = sorted(menu.ids())
            for u, c in enumerate(("ck1", "ck2", "ck3"), start=1):
                res = []
                for i in range(3 * len(ids)):
                    ent = ids[i % len(ids)]
                    refused = (ent == DROP and k >= R4) or (ent == KEEP and c != "ck1")
                    timeout = ent == KEEP and c == "ck2" and i < len(ids)
                    failed = refused or timeout
                    res.append(QuestionResult(
                        f"q{k}-{i}", ent, not failed, 0.0,
                        hashlib.sha256(b"").hexdigest() if failed else "ab" * 32,
                        0 if failed else 100, 0 if failed else 200, is_exploration=True,
                        failed=failed, latency_ms=(call_outcome.deadline_ms(False) if timeout
                                                   else 900 if refused else 3_000)))
                out[u] = BenchmarkProof(
                    epoch_id=epoch_id_for_block(k), nonce="00" * 32, questions_hash="",
                    weights_hash="1f" * 32, source_hash="", results=res, total_cost_usd=0.0,
                    per_model_costs={}, attestation_quote=b"", timestamp=0.0, hotkey=f"hk{u}",
                    routing_protocol="x", menu_hash="cd" * 32, endpoint_reads=())
                ck[u] = c
            return out, ck

        reads, root_fields, foll_fields, summaries = {}, {}, {}, {}
        for k in range(100, R4 + 6):
            w.chain.block = k * TMP.BPE
            read_f, read_o = f.at_boundary(k), old.at_boundary(k)
            w.chain.block = k * TMP.BPE + 5
            read_r = w.root.at_boundary(k)
            vp, ck = proofs(k, read_r.state)
            fields, _pub, _d = validator._v4_menu_epoch(
                w.root, w.publisher, read_r, epoch_index=k, nonce=bytes(32), verified_proofs=vp,
                coldkey_of=ck, pooled=(), category_of=cats, counted_heads=(), window_epochs=12,
                root=True, uploader=TMP.Uploader(w.store), reveal_delay=1, netuid=TMP.NETUID,
                commit=w.chain.commit, ran_cost=True, timeouts_from=R4,
                fetch_listing=fetch_listing)
            folder = w.epoch_dir / epoch_id_for_block(k)
            folder.mkdir()
            raw = json.dumps({"epoch_id": epoch_id_for_block(k), "protocol_version": 5,
                              **fields}).encode()
            (folder / "reveal.json").write_bytes(raw)
            sha[k] = hashlib.sha256(raw).hexdigest()
            root_fields[k] = fields
            summaries[k] = mi.summary_from_dict(fields[mp.REVEAL_SUMMARY])
            foll_fields[k], _p, _d = validator._v4_menu_epoch(
                f, None, read_f, epoch_index=k, nonce=bytes(32), verified_proofs=vp,
                coldkey_of=ck, pooled=(), category_of=cats, counted_heads=(), window_epochs=12,
                root=False, uploader=None, reveal_delay=1, netuid=TMP.NETUID, commit=None,
                ran_cost=True, timeouts_from=R4)
            reads[k] = {"root": read_r, "new": read_f, "old": read_o}
        seed = ms.reseed_state(R4)
        held = {e: w.root.book.held(e) for e in range(R4 - 1, R4 + 6)}
        t.check("menu: at R the root, a follower and the TD run on the pinned v5.2 seed "
                "(the root committed its hash; the follower's audit says re-seed)",
                held[R4] == seed and w.chain.read(R4) == ms.menu_hash(seed)
                and reads[R4]["new"].status == "reseed" and reads[R4]["new"].state == seed
                and "re-seed" in foll_fields[R4][mp.REVEAL_AUDIT]["why"]
                and td_v4.epoch_menu(R4, previous=held[R4 - 1], committed_hash=w.chain.read(R4),
                                     published=None, allowlist=fx.ALLOW, params=reader) == seed,
                f"seed {ms.menu_hash(seed)[:12]}, {len(seed.entries)} entries")
        prev = held[R4 - 1]
        old_td = td_v4.epoch_menu(R4, previous=prev, committed_hash=w.chain.read(R4),
                                  published=ms.canonical_json(seed), allowlist=fx.ALLOW,
                                  params=None)
        why = verify._v4_menu_check(
            SimpleNamespace(menu_hash=ms.menu_hash(old_td),
                            routing_protocol=identity_v4(ms.menu_hash(old_td)),
                            endpoint_reads=()), SimpleNamespace(menu_hash=ms.menu_hash(seed)))
        t.check("menu: an old-software reader refuses the seed at R and carries its own menu; "
                "a proof made on it is refused by the verifier",
                reads[R4]["old"].status == "refused" and old_td == ms.carry(prev)
                and why is not None, (why or "verified!")[:60])
        doc, raw_doc = fx.document(proposer="5Fprop")
        ph = cp.proposal_hash(raw_doc)
        read_r = TMR._read(R4, [("5Fprop", ph)])
        at_r = cp.admit(seed, read_r, {ph: raw_doc}, {ph: fx.listing()}, fx.ALLOW, reader)
        t.check("menu: no join is admitted for R (a proposal waits for the next boundary)",
                [c.verdict for c in at_r.considered] == ["no_place"],
                [c.verdict for c in at_r.considered])
        later = [e for e in range(R4 + 1, R4 + 6) if held[e] is not None]
        kept = all(KEEP in held[e].ids() for e in later)
        gone = next((e for e in later if DROP not in held[e].ids()), None)
        rec = {r.id: r.reason for r in (held[gone].retired if gone else ())}
        t.check("menu: a model most coldkeys are refused on stays while one coldkey answers it",
                bool(later) and kept, f"{KEEP} on the menu through {later[-1]}" if later else "")
        t.check("menu: a model nobody answers leaves as failing (from the menu of R + 1 on)",
                gone is not None and rec.get(DROP) == ms.REASON_FAILING,
                f"retired at {gone}: {rec}" if gone else "never")
        ran_r = [c for k in range(R4, R4 + 4) for c in summaries[k].ran]
        ran_pre = [c for c in summaries[R4 - 1].ran]
        t.check("menu: from R the cost estimates count only timed-out calls (refusals are no "
                "run); before R every failed call counted",
                bool(ran_r) and all(c.entry_id == KEEP and c.cells == 1 for c in ran_r)
                and sum(c.cells for c in ran_pre) > 1,
                f"R..R+3: {[(c.entry_id, c.cells) for c in ran_r][:2]}; R-1: "
                f"{sum(c.cells for c in ran_pre)} cells")
        named = {k: mp.rule_listing_of_reveal({mp.REVEAL_EVENTS: root_fields[k].get(
            mp.REVEAL_EVENTS)}) for k in root_fields}
        priced = [k for k, h in named.items() if h]
        stored = [k for k in priced if w.store.objects.get(mp.listing_object(TMP.NETUID,
                                                                            named[k]))]
        t.check("menu: the root reads the public listing only when its step needs rule prices, "
                "names the document in its reveal and stores it by sha256",
                bool(priced) and stored == priced and all(k >= R4 - 1 for k in priced)
                and bool(listing_reads), f"steps {priced}, {len(listing_reads)} model reads")
        audits = [k for k in priced if k + 2 in foll_fields]
        t.check("menu: the follower's audit recomputes the rule prices from the root's document "
                "and agrees (no difference)", bool(audits) and all(
                    foll_fields[k + 2][mp.REVEAL_AUDIT].get("rule_listing") == named[k]
                    and foll_fields[k + 2][mp.REVEAL_AUDIT]["differences"] == []
                    for k in audits), f"audited {audits}")
        committed = [k for k in priced if w.chain.read(k + 2) is not None]
        reveal_k = json.loads((w.epoch_dir / epoch_id_for_block(priced[0]) / "reveal.json")
                              .read_text()) if priced else {}
        t.check("menu: a rule-priced menu is committed; a publisher without the listing bytes "
                "would not commit it", bool(committed) and committed == priced
                and bare(epoch_id_for_block(priced[0]), reveal_k) is None,
                f"committed {committed}")
        g_one = fx.gate("x", coldkeys=(("ck-1", 20, 0), ("ck-2", 20, 20), ("ck-3", 20, 20)))
        g_few = fx.gate("x", coldkeys=(("ck-1", 19, 0), ("ck-2", 20, 20), ("ck-3", 20, 20)))
        t.check("menu: the join gate passes when one coldkey answers 95% of at least 20 calls "
                "(and not on fewer calls)", ms.answered_by_one(g_one, step)
                and not ms.answered_by_one(g_few, step))
        t.check("menu: TODO(next pass) the shipped seed, RouterArena prices on the live listing "
                "and joins through the root's proposal reads on the local chain belong to "
                "dress_rehearsal (Docker); here the fixture seed and list stand in", True)
    finally:
        p.restore()


# --- section 5: a follower that missed an epoch is back in step within one ----------------------


def section_catch_up(t: Table, w: World, tmp: Path):
    """A follower that did not run epoch k - 1 (stopped, restarted at k): at k its state
    is stale and the root's reveal of k - 1 is not yet on its disk. It collects and
    verifies, then waits (validator._v5_catch_up) while the reveal is published, rebuilds
    from it and scores k exactly as the root did. The mechanism-1 step of a failed epoch
    is aimed at the epoch the chain is in (validator._inference_after_failure)."""
    import shutil
    import tempfile

    from fugal_subnet.benchmarks.slicer import epoch_id_for_block
    from neurons import validator

    k = C + 20
    ref = Path(tempfile.mkdtemp(dir=tmp))
    for e, rv in w.root_reveals.items():
        if e < k - 1:
            (ref / epoch_id_for_block(e)).mkdir()
            (ref / epoch_id_for_block(e) / "reveal.json").write_text(_canon(rv))
    node = v5_node.V5Node(None, root=False, read_published=w.follower.read_published)
    node.resync({e: json.loads(_canon(rv)) for e, rv in w.root_reveals.items() if e < k - 1},
                k - 1)                                 # it ran k - 2, stopped for k - 1
    node.head_bytes = dict(w.root.head_bytes)
    start = validator._v5_resync(node, epoch_index=k, first_epoch=A, reference_dir=str(ref),
                                 v51_block=w.v51)
    polls, blocks = [], iter(range(k * BPE + 185, k * BPE + 400, 3))

    def sync():                    # the root's reveal of k - 1 is published at the third poll
        polls.append(1)
        if len(polls) == 3:
            (ref / epoch_id_for_block(k - 1)).mkdir()
            (ref / epoch_id_for_block(k - 1) / "reveal.json").write_text(
                _canon(w.root_reveals[k - 1]))
    t0 = time.time()
    caught = validator._v5_catch_up(
        node, epoch_index=k, first_epoch=A, reference_dir=str(ref), v51_block=w.v51, sync=sync,
        current_block=lambda: next(blocks),
        until_block=validator._v5_catch_up_until(k * BPE, BPE), sleep=lambda s: None)
    validator._v5_refuse_stale(node, epoch_index=k, first_epoch=A, remix=True)
    spec = w.log["root"][k - v5_epoch.SPEC_LAG]["spec"]
    proofs = w.proofs(k, w.log["root"][k - v5_epoch.SPEC_LAG]["spec"],
                      validator._v5_era(w.inputs, k).pool)
    scored, uids, weights, commit = validator._v5_score(
        node, epoch_index=k, nonce=_nonce(k), exam=node.exam_for(k), state=w.menus(k),
        verified_proofs=proofs, verified_heads={m.uid: m.raw for m in w.miners},
        head_hashes={m.uid: m.head for m in w.miners},
        coldkey_of={m.uid: m.coldkey for m in w.miners},
        commit_blocks={m.uid: m.commit_block for m in w.miners}, raw_commit_blocks=True,
        v51_block=w.v51, v511_block=w.v511, v52_block=w.v52, boundary_hash_of=_boundary_hash,
        head_fetch=w.root.head_bytes.get, epoch_embedder=w.embedder(False), v5_inputs=w.inputs,
        burn_uid=0, pooled=(), published=None)
    if scored.finish_spec is not None:
        scored.finish_spec(w.menus(k + 1))
    same = (_canon(json.loads(_canon(scored.reveal))) == _canon(w.log["root"][k]["reveal"])
            and dict(zip(uids, weights)) == w.log["root"][k]["weights"])
    t.check("catch-up: a follower stopped for one epoch is stale at its restart and the "
            "root's reveal of that epoch is not yet held", start is False and spec is not None)
    t.check("catch-up: it waits after collecting, rebuilds when the reveal is published and "
            "scores the epoch as the root did (mechanism-0 weights set in that epoch)",
            caught is True and same, f"{len(polls)} polls, {time.time() - t0:.1f} s here")
    shutil.rmtree(ref, ignore_errors=True)
    late = SimpleNamespace(get_current_block=lambda: k * BPE + BPE + 10)
    t.check("catch-up: a router epoch that fails after its deadline still steps mechanism 1, "
            "for the epoch the chain is in",
            validator._inference_after_failure(True, (k, k * BPE), late, BPE)
            == (k + 1, (k + 1) * BPE))


# --- main ----------------------------------------------------------------------------------------


def main(argv=None) -> int:

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skip-menu", action="store_true", help="leave out section 4 (the menu)")
    a = ap.parse_args(argv)
    import shutil
    import tempfile

    t0, t = time.time(), Table()
    tmp = Path(tempfile.mkdtemp(prefix="rehearsal-v013-"))
    try:
        blocks = section_env(t)
        with shortened():
            w = section_world(t, blocks)
            section_wording(t, w)
            section_catch_up(t, w, tmp)
        if not a.skip_menu:
            section_menu(t, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    t.print(t0)
    return 1 if t.fails else 0


if __name__ == "__main__":
    sys.exit(main())
