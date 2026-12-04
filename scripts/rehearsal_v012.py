#!/usr/bin/env python3
"""v0.12.0 rehearsal, in process: the one switch (v5.1 + v5.1.1 at the SAME block B) driven
through the shipped consensus code. No Docker, no chain, no network, no paid call:

    python scripts/rehearsal_v012.py                  # stand-in embeddings; exit 1 on a FAIL
    python scripts/rehearsal_v012.py --synthetic      # what CI runs (tests/test_rehearsal_v012.py)
    python scripts/rehearsal_v012.py --real-backbone  # also v0.11.0's remix section on the
                                                      # pinned Qwen3-0.6B (needs the real assets)

THE WORLD (section 1). Three validators run the validator's own epoch function,
`neurons.validator._v5_score`, with real `v5_node.V5Node`s, every epoch from the first v5
epoch A: the ROOT and a FOLLOWER (v0.12.0, v5.1 block = v5.1.1 block = B), and a v5 SHADOW
(no block: what v0.10.x computes) up to B. Each epoch:

- the menu is a real menu_state.MenuState (tests/menu_fixtures.wide_state); at J = B + 2 the
  model miner auto-proposes (fugal_subnet/auto_propose.choose on a stand-in listing) is
  admitted by the root (chain_proposals.admit), re-checked by every node (check_delta) and
  joins provisional (apply_joins); at J + 1 a re-pin of it is refused while another proposal
  joins; at G = J + 3 it is newly full, at P = G + 3 it has 100 exploration pairs;
- heads are real .npz bytes under the real readers (head_eval.load_head_v4, head_v2): "lin"
  (capped linear, the holder), "mlp" (format 2, better than lin), "over" (linear over the
  row-norm cap) and five voters (constant linear heads, so the ring is full). A head counts
  as verified only when tee/verify's own head check (expected_v5 + _v4_head_check) passes
  under that epoch's rules;
- proofs are the TD's cells: the exam cells the spec assigns the hotkey and the coverage
  cells td_v5.coverage_plan gives it (dense from the block, drawn otherwise); labels come from
  a fixed oracle (each question has one right entry, readable in its embedding), costs from
  attested tokens;
- the next spec goes through spec_draft / spec_on_menu as the loop does: from B's spec on it
  is finished on MenuState(k + 1) (`finish_spec`), the reveal written only after it, as
  every v0.12.0 node does after k + 1's boundary; the exam remix's embeddings are agreed
  root -> follower through epoch_embeddings.EpochEmbedder (a stand-in compute);
- weights are the epoch's, then the pause (validator._resume_pending) before B.

SHORTENED FOR THE REHEARSAL, in process only, and restored afterwards: the seat's N_MIN,
N_MIN_V5_1 and N0 (150), the exam's reserve pace (FRESH_RESERVE_EPOCHS 20, so ~250-question
exams from a 6,000-question synthetic pool) and HEAD_V2_TRIAL_EPOCHS (8; there is no env
override for it; v0.12.0 ships 0, and `--trial-8` exercises the mechanism). Every rule is the shipped one.

Other sections: 2, the one switch (both rule sets from B with equal blocks; the startup
block check; no `v511 > v51` assumption left in the code); 3, the head rules at the
verifier and the TD; 4, re-pin of a provisional entry and auto-propose against the rules;
5, honest cost and the TD on remixed items (v0.11.0's sections, reused).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import rehearsal_v011 as R11  # noqa: E402

from fugal_subnet import chain_proposals as cp  # noqa: E402
from fugal_subnet import (  # noqa: E402
    dense_coverage,
    head_eval,
    head_v2,
    seat_v5,
    v5_epoch,
    v5_node,
    v5_rules,
)
from fugal_subnet import epoch_embeddings as ee  # noqa: E402
from fugal_subnet import menu_rules as mr  # noqa: E402
from fugal_subnet import menu_state as ms  # noqa: E402
from fugal_subnet.benchmarks import arena_sets as AS  # noqa: E402

Table = R11.Table
BPE = v5_rules.BLOCKS_PER_EPOCH
A = 30_000                    # the first v5 epoch of the world
B = A + 8                     # the one switch: v5.1 and v5.1.1 from this epoch
B_BLOCK = B * BPE
J = B + 2                     # the auto-proposed model is admitted for J
G = J + 3                     # it passes its gates: newly full
P = G + 3                     # its exploration pairs reach PROPOSAL_USEFUL_MIN_PAIRS
TRIAL = 8                     # --trial-8: a shortened trial, to exercise the mechanism
POOL_N = 6000
Y = 10_000
TOKENS = (1000, 2000)         # every call's attested (prompt, completion) tokens
BILLED_ND = 1                 # what a provider "billed": v5 reads it, v5.1 must not
NETUID = 70
NOW_HK = "5Fauto-hotkey"
NOW_CK = "5Fauto-coldkey"


# --- the in-process shortenings ------------------------------------------------------------


@contextmanager
def shortened(trial: int):
    saved = [(seat_v5, "N_MIN"), (seat_v5, "N_MIN_V5_1"), (seat_v5, "N0"),
             (v5_epoch, "FRESH_RESERVE_EPOCHS"), (head_v2, "TRIAL_EPOCHS")]
    old = [(m, n, getattr(m, n)) for m, n in saved]
    seat_v5.N_MIN = seat_v5.N_MIN_V5_1 = seat_v5.N0 = 150
    v5_epoch.FRESH_RESERVE_EPOCHS = 20
    head_v2.TRIAL_EPOCHS = int(trial)
    try:
        yield
    finally:
        for m, n, v in old:
            setattr(m, n, v)


# --- the world's questions, embeddings and oracle -------------------------------------------


def _h(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "big")


class Oracle:
    """Each question i has one right entry ORDER[d(i)] (every other entry is right on 35%
    of questions, by hash). Its embedding row is 0.8 e_d + 0.6 e_(N + d2): the format-2
    head reads d (always the right entry), the linear head reads d2 (= d on 85%)."""

    def __init__(self, order):
        self.order = list(order)
        self.n = len(self.order)
        self.idx: dict[str, int] = {}

    def d(self, i: int) -> int:
        return _h("d", i) % self.n

    def d2(self, i: int) -> int:
        if _h("lin", i) % 100 < 85:
            return self.d(i)
        return (self.d(i) + 1 + _h("off", i) % (self.n - 1)) % self.n

    def row(self, i: int) -> np.ndarray:
        r = np.zeros(ee.DIM, np.float32)
        r[self.d(i)] = 0.8
        r[self.n + self.d2(i)] = 0.6
        return r

    def rows_of_texts(self, texts) -> np.ndarray:
        out = np.zeros((len(texts), ee.DIM), np.float32)
        for k, t in enumerate(texts):
            out[k] = self.row(int(re.match(r"Q(\d+)#", t).group(1)))
        return out

    def rows_of_qids(self, qids) -> np.ndarray:
        return np.stack([self.row(self.idx[q]) for q in qids]) if qids else np.zeros(
            (0, ee.DIM), np.float32)

    def y(self, q: str, entry: str) -> int:
        if entry == self.order[self.d(self.idx[q])]:
            return Y
        return Y if _h("y", q, entry) % 100 < 35 else 0


def make_pool(oracle: Oracle, n: int = POOL_N):
    items = {}
    for i in range(n):
        if i % 5:
            r = AS._row("MMLUPro_law", "s", f"n{i}", f"Q{i}# Question?", i % 4,
                        options=[f"o{i}a", f"o{i}b", f"o{i}c", f"o{i}d"])
        else:
            r = AS._row("QANTA_History", "s", f"z{i}", f"Q{i}# Who?", "X")
        it = AS.to_item(r)
        items[it["question_id"]] = it
        oracle.idx[it["question_id"]] = i
    return items


# --- heads -----------------------------------------------------------------------------------


def _npz(z) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


def head_bytes(order):
    """{name: bytes}: lin (capped linear, reads d2), mlp (format 2, reads d), over (linear
    over the cap), and five voters (constant picks, distinct bytes)."""
    n = len(order)
    W = np.zeros((n, ee.DIM))
    for j in range(n):
        W[j, n + j] = 9.0                                   # norm 9 <= 10
    out = {"lin": _npz(head_v2.make_head_linear(W, np.zeros(n), order, "lin", 1.0))}
    W1 = np.zeros((n, ee.DIM))
    for j in range(n):
        W1[j, j] = 3.0                                      # norm 3 <= 3
    out["mlp"] = _npz(head_v2.make_head_v2(W1, np.zeros(n), 3.0 * np.eye(n), np.zeros(n),
                                           order, "mlp", 1.0))
    # over the linear cap (row norm 12 > 10): written by hand, as an old trainer would
    Wo = np.zeros((n, ee.DIM), np.float32)
    for j in range(n):
        Wo[j, n + j] = 12.0
    z = dict(np.load(io.BytesIO(out["lin"]), allow_pickle=False))
    z.update(W=Wo, provenance=np.asarray("over"))
    out["over"] = _npz(z)
    for v in range(5):
        b = np.full(n, -5.0)
        b[0] = 5.0
        out[f"v{v}"] = _npz(head_v2.make_head_linear(np.zeros((n, ee.DIM)), b, order,
                                                     f"voter-{v}", 1.0))
    return out


# --- menus -------------------------------------------------------------------------------------


def auto_proposal(base: ms.MenuState):
    """The model a miner auto-proposes on `base` (auto_propose.choose on a stand-in listing:
    tests/test_auto_propose's catalog and pages), its document and the admission listing."""
    from fugal_subnet import auto_propose as ap
    from tests import menu_fixtures as fx
    from tests import test_auto_propose as TAP

    got, notes = ap.choose(ap.parse_catalog(TAP.CATALOG), base, fx.ALLOW, epoch=base.epoch,
                           fetch_listing=TAP.Fetch())
    if got is None:
        return None, None, None, notes
    raw = got.document(NOW_HK)
    listing = cp.listing_from_page(got.model, TAP.PAGES[got.model], list(got.provider_order))
    return got, raw, listing, notes


def admit(base: ms.MenuState, proposals, listings, params):
    """The root's admission on `base` (cp.admit) and the delta every node re-checks."""
    from tests import menu_fixtures as fx

    read = cp.ChainRead(epoch=base.epoch, block=base.epoch * 360 - cp.JOIN_READ_MARGIN_BLOCKS,
                        block_hash="ab" * 32,
                        proposals=tuple(sorted((hk, cp.proposal_hash(raw))
                                               for hk, raw in proposals)),
                        coldkey_of={hk: f"ck-{hk}" for hk, _ in proposals},
                        serving=frozenset(hk for hk, _ in proposals),
                        reveal=("e00000099", "cd" * 32))
    docs = {cp.proposal_hash(raw): raw for _hk, raw in proposals}
    d = cp.admit(base, read, docs, listings, fx.ALLOW, params)
    return d, cp.delta_bytes(d)


class Menus:
    """MenuState(e) for every epoch of the world, with the joins of J and J + 1 applied the
    way every node applies them (check_delta on the delta's own bytes, then apply_joins)."""

    def __init__(self, t: Table):
        from tests import menu_fixtures as fx
        from tests import test_v4_chain_proposals as TCP

        self.base = fx.wide_state(epoch=A)
        self.params = mr.repin_params(fx.PARAMS, B_BLOCK)
        self.cache: dict[int, ms.MenuState] = {}
        pre = dataclasses.replace(self.base, epoch=J)
        got, raw, listing, notes = auto_proposal(pre)
        t.check("auto-propose: the newest admissible model on the listing is chosen",
                got is not None and got.model == "lab-c/newest", got.id if got else notes)
        self.new_id = got.id
        d, delta = admit(pre, [(NOW_HK, raw)], {cp.proposal_hash(raw): listing}, self.params)
        t.check("auto-propose: the root admits it (cp.admit under the rules in force)",
                [c.verdict for c in d.considered] == [cp.JOINED],
                [c.verdict for c in d.considered])
        per_node = [cp.check_delta(pre, delta, fx.ALLOW, params=self.params) for _ in (0, 1)]
        joined = [ms.apply_joins(pre, j, self.params) for j in per_node]
        t.check("every node re-checks the delta and runs on one menu at J",
                ms.menu_hash(joined[0]) == ms.menu_hash(joined[1])
                and self.new_id in joined[0].ids(), ms.menu_hash(joined[0])[:16])
        self.at_j = joined[0]
        # J + 1: a re-pin of the provisional entry (refused) beside another proposal (joins)
        nxt = ms.carry(self.at_j)
        grief = TCP._proposal("hk-grief", model="lab-c/newest", effort="medium",
                              hosts=("host-c/fp8",))
        other = TCP._proposal("hk-other", model="lab-c/model-other")
        props = [grief, other]
        d2, delta2 = admit(nxt, props, TCP._listings(props), self.params)
        verdicts = {c.hotkey: c.verdict for c in d2.considered}
        t.check("J+1: a re-pin of the provisional entry is refused, the other join applies",
                verdicts == {"hk-grief": "refused:provisional_repin", "hk-other": cp.JOINED},
                verdicts)
        try:
            joins = cp.check_delta(nxt, delta2, fx.ALLOW, params=self.params)
            self.at_j1 = ms.apply_joins(nxt, joins, self.params)
            ok = ("lab-c/model-other@high" in self.at_j1.ids()
                  and {e.id: e for e in self.at_j1.entries}[self.new_id].rev == 1)
        except Exception as e:  # noqa: BLE001 - reported as the FAIL
            self.at_j1, ok = nxt, False
            verdicts = f"{type(e).__name__}: {e}"
        t.check("J+1: every node accepts that delta (the epoch's joins are not lost)", ok)
        # the same re-pin before the block (request updates closed): v5's verdict
        closed, _ = admit(dataclasses.replace(nxt, epoch=B - 1), [grief], TCP._listings([grief]),
                          self.params)
        t.check("before the block the same re-pin is v5's 'already on the menu'",
                [c.verdict for c in closed.considered] == ["refused:already_on_menu"],
                [c.verdict for c in closed.considered])

    def __call__(self, e: int) -> ms.MenuState:
        if e not in self.cache:
            if e < J:
                s = dataclasses.replace(self.base, epoch=e)
            elif e == J:
                s = self.at_j
            else:
                s = dataclasses.replace(self.at_j1, epoch=e)
                if e >= G:
                    pairs = 10 if e < P else ms.PROPOSAL_USEFUL_MIN_PAIRS
                    # the gates passed at G: full, its provisional record gone
                    s = dataclasses.replace(s, entries=tuple(
                        dataclasses.replace(x, scored_from=G, explore_pairs=pairs)
                        if x.id == self.new_id else x for x in s.entries),
                        provisional=tuple(r for r in s.provisional if r.id != self.new_id))
                    ms.validate(s)
            self.cache[e] = s
        return self.cache[e]


# --- the world ----------------------------------------------------------------------------------


class Miner:
    def __init__(self, name, uid, raw):
        self.name, self.uid, self.raw = name, uid, raw
        self.hotkey, self.coldkey = f"hk-{name}", f"ck-{name}"
        self.head = hashlib.sha256(raw).hexdigest()
        self.commit_block = (A - 10) * BPE + uid


class _Store(R11._Store):
    pass


def _nonce(e: int) -> bytes:
    return hashlib.sha256(f"nonce:{e}".encode()).digest()


def _boundary_hash(e: int) -> str:
    return hashlib.sha256(f"bh:{e}".encode()).hexdigest()


def _canon(x) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), default=str)


class World:
    def __init__(self, t: Table, trial: int):
        from neurons import validator

        self.t, self.validator, self.trial = t, validator, trial
        self.menus = Menus(t)
        order = sorted(self.menus.base.ids()) + [self.menus.new_id]
        self.oracle = Oracle(order)
        self.items = make_pool(self.oracle)
        self.pool = list(self.items.values())
        exam_part, _cover = AS.partition(self.pool)
        self.inputs = validator._V5Inputs(
            pool=self.pool, gold=self.items,
            embeddings=SimpleNamespace(aligned=self.oracle.rows_of_qids),
            exam_by_dataset=exam_part, weights_ppm={"MMLUPro": 800_000, "QANTA": 200_000})
        raws = head_bytes(order)
        uids = {"lin": 1, "mlp": 2, "over": 3, **{f"v{v}": 10 + v for v in range(5)}}
        self.miners = [Miner(n, uids[n], raws[n]) for n in uids]
        self.by = {m.name: m for m in self.miners}
        self.store = _Store()
        self.paused = SimpleNamespace(SUBNET_PAUSED=True)
        self.root = v5_node.V5Node(None, root=True)
        self.root_reveals: dict[int, dict] = {}
        self.follower = v5_node.V5Node(
            None, root=False,
            read_published=lambda e: v5_epoch.spec_from_reveal(
                self.root_reveals.get(e - v5_epoch.SPEC_LAG) or {}))
        self.shadow = v5_node.V5Node(None, root=True)
        self.log: dict[str, dict[int, dict]] = {"root": {}, "follower": {}, "shadow": {}}

    # the epoch embedder (root publishes; follower agrees within tolerance)
    def embedder(self, root: bool):
        def fn(texts):
            rows = self.oracle.rows_of_texts(texts)
            return rows if root else rows + np.float32(1e-7)
        return ee.EpochEmbedder(netuid=NETUID, root=root, fetch=self.store.get,
                                publish=self.store.put if root else None, compute_fn=fn,
                                wait_s=0.0, root_wait_s=0.0, poll_s=0.0, sleep=lambda s: None)

    def verified(self, m: Miner, e: int, v511_block) -> str | None:
        """tee/verify's head check under epoch e's rules: None when accepted."""
        from fugal_subnet.tee import verify

        exp = verify.expected_v5(self.menus(e), epoch=e, nonce=_nonce(e), pool=[],
                                 hotkey=m.hotkey, v511_block=v511_block)
        return verify._v4_head_check(m.raw, exp.v4)

    def proofs(self, e: int, spec, served):
        """The proofs the TDs serve at e: the spec's exam cells and td_v5.coverage_plan's
        coverage cells for each hotkey; labels from the oracle; one failed call (uid 10)."""
        from fugal_subnet.tee import td_v5

        menu = self.menus(e)
        excluded = set(spec.questions) if spec is not None else set()
        out = {}
        for m in served:
            results = []
            if spec is not None:
                for (q, ent), hks in sorted(spec.assignment.items()):
                    if m.hotkey in hks:
                        results.append(self._result(q, ent, True))
            dense, scattered = td_v5.coverage_plan(_nonce(e), self.pool, excluded, menu,
                                                   m.hotkey, spec=spec)
            cells = sorted(set(dense) | set(scattered.items()))
            for k, (q, ent) in enumerate(cells):
                results.append(self._result(q, ent, False, failed=(m.uid == 10 and k == 0)))
            out[m.uid] = SimpleNamespace(hotkey=m.hotkey, weights_hash=m.head, results=results)
        return out

    def _result(self, q, entry, exam, failed=False):
        return SimpleNamespace(
            question_id=q, routed_model=entry, exam=exam, failed=failed,
            y=0 if failed else self.oracle.y(q, entry), prompt_tokens=0 if failed else TOKENS[0],
            completion_tokens=0 if failed else TOKENS[1], latency_ms=600_000 if failed else 900,
            provider_cost=None if failed else BILLED_ND, cost_usd=0.0)

    def score(self, node, name, e, spec_exam, proofs, served, v51, v511, embedder):
        v = self.validator
        scored, uids, weights, commit = v._v5_score(
            node, epoch_index=e, nonce=_nonce(e), exam=spec_exam, state=self.menus(e),
            verified_proofs=proofs, verified_heads={m.uid: m.raw for m in served},
            head_hashes={m.uid: m.head for m in served},
            coldkey_of={m.uid: m.coldkey for m in served},
            commit_blocks={m.uid: m.commit_block for m in served}, raw_commit_blocks=True,
            v51_block=v51, v511_block=v511, v52_block=None, boundary_hash_of=_boundary_hash,
            head_fetch=self.root.head_bytes.get, epoch_embedder=embedder,
            v5_inputs=self.inputs, burn_uid=0, pooled=(), published=None)
        early = dict(scored.reveal)
        deferred = scored.finish_spec is not None
        if deferred:
            # every v0.12.0 node: MenuState(e + 1) read at its boundary, then the reveal
            scored.finish_spec(self.menus(e + 1))
        raw_w = dict(zip(uids, weights))
        paid = raw_w
        if v._resume_pending(self.paused, v51, e * BPE):
            paid = {0: 1.0}
        reveal = json.loads(_canon(scored.reveal))
        commit()
        spec = node.specs.get(e + v5_epoch.SPEC_LAG, (None, {}))[0]
        self.log[name][e] = dict(
            decision=scored.decision, raw_weights=raw_w, paid=paid, reveal=reveal,
            early_has_spec=v5_epoch.SPEC_KEY in early, deferred=deferred, spec=spec,
            void=spec_exam[2], heads=dict(node.heads), record=node.records[-1])
        return reveal

    def run(self, last: int):
        for e in range(A, last + 1):
            served_root = [m for m in self.miners if self.verified(m, e, B_BLOCK) is None]
            spec_root = self.root.exam_for(e)
            proofs = self.proofs(e, spec_root[0], served_root)
            self.root_reveals[e] = self.score(self.root, "root", e, spec_root, proofs,
                                              served_root, B_BLOCK, B_BLOCK, self.embedder(True))
            self.score(self.follower, "follower", e, self.follower.exam_for(e), proofs,
                       served_root, B_BLOCK, B_BLOCK, self.embedder(False))
            if e < B:
                served_v5 = [m for m in self.miners if self.verified(m, e, None) is None]
                spec_v5 = self.shadow.exam_for(e)
                same_in = ([m.name for m in served_v5] == [m.name for m in served_root]
                           and _canon(spec_v5[0].to_json() if spec_v5[0] else None)
                           == _canon(spec_root[0].to_json() if spec_root[0] else None))
                self.log["shadow"].setdefault("inputs_same", {})[e] = same_in
                self.score(self.shadow, "shadow", e, spec_v5, proofs, served_v5, None, None,
                           None)
        return self


# --- section 1: the world's checks ---------------------------------------------------------------


def section_world(t: Table, trial: int):
    last = B + max(trial, 8) + 4   # at least B+12: the new-model section needs the epochs
    t0 = time.time()
    w = World(t, trial).run(last)
    R, F, S = w.log["root"], w.log["follower"], w.log["shadow"]
    lin, mlp, over = w.by["lin"], w.by["mlp"], w.by["over"]
    t.check("world", True, f"A={A}, B=A+{B - A} (v5.1 = v5.1.1 = {B_BLOCK}), epochs A..B+"
            f"{last - B}, trial {trial}; {time.time() - t0:.0f} s")

    # 1. the pause, and v5's bytes before the block
    t.check("pause: every epoch before B burns the whole miner weight",
            all(R[e]["paid"] == {0: 1.0} for e in range(A, B)))
    held_pre = [e for e in range(A, B) if R[e]["decision"].holder == lin.head]
    t.check("pause: the seat is decided before B (lin fills while paused, unpaid)",
            bool(held_pre), f"lin holds from A+{held_pre[0] - A}" if held_pre else "never")
    t.check("shadow v5 node gets the same inputs before B",
            all(S["inputs_same"].values()), f"{len(S['inputs_same'])} epochs")
    same_reveal = []
    for e in range(A, B):
        r, s = dict(R[e]["reveal"]), dict(S[e]["reveal"])
        if e + v5_epoch.SPEC_LAG >= B:            # the spec of B and B+1 is v5.1.1's
            for k in (v5_epoch.SPEC_KEY, v5_epoch.COSTS_KEY):
                r.pop(k, None)
                s.pop(k, None)
        same_reveal.append(_canon(r) == _canon(s)
                           and R[e]["raw_weights"] == S[e]["raw_weights"])
    t.check("before B every reveal and weight vector is v5's byte for byte",
            all(same_reveal), f"{sum(same_reveal)}/{len(same_reveal)} epochs")
    pre_specs = [R[e]["spec"] for e in range(A, B - v5_epoch.SPEC_LAG) if R[e]["spec"]]
    t.check("specs of epochs before B carry no remix/emb/coverage field",
            bool(pre_specs) and all('"remix"' not in s.to_json() and '"emb"' not in s.to_json()
                                    and '"coverage"' not in s.to_json() for s in pre_specs),
            f"{len(pre_specs)} specs")
    pre_heads = [R[e]["reveal"][v5_epoch.HEADS_KEY] for e in range(A, B)]
    t.check("before B the head book has v5's 4-field rows", all(
        len(row) == 4 for book in pre_heads for row in book.values()))

    # 1. from the block
    post = [R[e]["spec"] for e in range(B - v5_epoch.SPEC_LAG, last - 1)]
    mc = {q for q, it in w.items.items() if (it.get("metadata") or {}).get("mc")}
    t.check("from B every spec carries remix (multiple-choice only) and emb",
            all(s is not None and s.remix and set(s.remix) <= mc and s.emb for s in post),
            f"{len(post)} specs, B's: {len(post[0].remix)} remixed of "
            f"{len(post[0].questions)}")
    t.check("from B the spec's emb is the root's published artifact",
            all(ee.digest(w.store.get(ee.artifact_key(NETUID, s.epoch))) == s.emb
                for s in post))
    dense_ok = []
    for s in post:
        full = {x.id for x in w.menus(s.epoch - 1).entries if ms.is_full(x)}
        per_hk: dict[str, int] = {}
        for _q, ent, hk in s.coverage or ():
            per_hk[hk] = per_hk.get(hk, 0) + 1
        dense_ok.append(bool(s.coverage) and {c[1] for c in s.coverage} == full
                        and max(per_hk.values()) <= dense_coverage.COVERAGE_CALLS)
    t.check("from B every spec carries the dense coverage layout over menu(k+1)'s full entries",
            all(dense_ok), f"B's: {len(post[0].coverage)} cells")
    rec_b = R[B]["record"]
    priced = [v for v in rec_b.votes if not v.failed]
    menu_b = w.menus(B)
    p = {x.id: (x.price_in, x.price_out) for x in menu_b.entries}
    t.check("from B a vote costs the menu price of its attested tokens (not the bill)",
            priced and all(v.cost_nd == (TOKENS[0] * p[v.entry][0] + TOKENS[1] * p[v.entry][1])
                           * 10**9 // 10**12 for v in priced)
            and all(v.cost_nd == BILLED_ND for v in R[B - 1]["record"].votes if not v.failed),
            f"e.g. {priced[0].entry}: {priced[0].cost_nd} nd (bill {BILLED_ND})")
    failed_b = [v for v in rec_b.coverage if v.failed]
    failed_a = [v for v in R[B - 1]["record"].coverage if v.failed]
    t.check("from B a call cut at 600 s costs its run (honest cost); before B, 0",
            failed_b and all(v.cost_nd > 0 for v in failed_b)
            and failed_a and all(v.cost_nd == 0 for v in failed_a),
            f"{failed_b[0].cost_nd if failed_b else None} nd")
    paid_b = [e for e in range(B, last + 1) if R[e]["paid"].get(lin.uid, 0) > 0]
    t.check("from B pay resumes: the holder lin is paid", paid_b and paid_b[0] == B,
            f"first at B+{paid_b[0] - B}" if paid_b else "never")

    # 3. heads in the world
    t.check("over-cap linear head: verified before B, refused from B",
            w.verified(over, B - 1, B_BLOCK) is None
            and "cap" in (w.verified(over, B, B_BLOCK) or ""),
            (w.verified(over, B, B_BLOCK) or "accepted!")[:60])
    t.check("format-2 head: refused before B, verified from B",
            w.verified(mlp, B - 1, B_BLOCK) is not None and w.verified(mlp, B, B_BLOCK) is None)
    in_spec = [e for e in range(B, last + 1)
               if R[e]["spec"] is not None and mlp.head in R[e]["spec"].picks]
    t.check("format-2 head: examined from B (its picks in the spec built at B)",
            bool(in_spec) and in_spec[0] == B,
            f"first in the spec built at B+{in_spec[0] - B}" if in_spec else "never")
    row = R[B]["reveal"][v5_epoch.HEADS_KEY].get(mlp.head)
    t.check("format-2 head: published in heads_v5 with the sixth field 2 from B",
            row is not None and len(row) == 6 and row[5] == 2, row)
    trial_end = B + w.trial
    in_trial = range(B, trial_end)
    held_trial = all(R[e]["decision"].holder == lin.head for e in in_trial)
    if w.trial:
        reasons = [r for e in in_trial for r in
                   R[e]["decision"].evidence.get("heads", {}).get(mlp.head, {}).get("reasons", [])]
        t.check("format-2 head: cannot hold or take during the trial",
                all(R[e]["decision"].holder != mlp.head for e in in_trial)
                and any(f"on trial until epoch {trial_end}" in r for r in reasons),
                f"{len(in_trial)} epochs")
        compared = [e for e in in_trial if "vs_holder" in R[e]["decision"].evidence.get(
            "heads", {}).get(mlp.head, {})]
        t.check("format-2 head: its comparisons are made and published during the trial",
                bool(compared), f"vs_holder from B+{compared[0] - B}" if compared else "none")
        t.check("linear holder unaffected by the trial: holds and is paid throughout",
                held_trial and all(R[e]["paid"].get(lin.uid, 0) > 0 for e in in_trial))
    else:
        reasons = [r for e in range(B, last + 1) for r in
                   R[e]["decision"].evidence.get("heads", {}).get(mlp.head, {}).get("reasons", [])]
        t.check("no trial (shipped HEAD_V2_TRIAL_EPOCHS = 0): no format-2 head is held back",
                not any("on trial" in r for r in reasons), f"{len(reasons)} reasons logged")
    took = [e for e in range(trial_end, last + 1) if R[e]["decision"].holder == mlp.head]
    t.check("format-2 head: takes the seat once its evidence suffices (it is better)"
            + (" and not before the trial ends" if w.trial else ""),
            bool(took) and (took[0] == trial_end or not w.trial)
            and R[took[0]]["decision"].event == "take",
            f"B+{took[0] - B} ({R[took[0]]['decision'].event})" if took else "never")
    # what the product serves (site_leader): the evidence from B, never before
    from fugal_subnet import site_leader
    seat_of = {e: R[e]["reveal"][v5_epoch.SEAT_KEY] for e in range(A, last + 1)}
    t.check("site evidence: absent before B, published from B (holder, B*, every contender)",
            all("site" not in seat_of[e]["evidence"] for e in range(A, B))
            and all(seat_of[e]["evidence"]["site"]["holder"] == R[e]["decision"].holder
                    for e in range(B, last + 1)))
    serve = {e: site_leader.serve_choice(seat_of[e], min_pairs=seat_v5.N_MIN_V5_1)
             for e in range(B, last + 1)}
    # The site serves the better head on the point estimate, the seat waits for the
    # bound: the site follows it no later than the epoch it takes the seat (earlier when
    # the estimate leads first; with a trial, during it).
    followed = [e for e in range(B, last + 1) if serve[e] == ("head", mlp.head)]
    seat_at = took[0] if took else None
    t.check("site: follows the better format-2 head no later than it takes the seat",
            bool(followed) and seat_at is not None and followed[0] <= seat_at,
            f"site from B+{followed[0] - B}, seat from B+{seat_at - B}" if followed and seat_at
            else str({e - B: serve[e] for e in range(B, min(last, B + 12) + 1)}))

    # 4. new models
    new = w.menus.new_id
    t.check("spec_menu_epoch: the spec of J+1 is built on menu(J) (one switch at B)",
            v5_epoch.spec_menu_epoch(J + 1, B_BLOCK) == J
            and v5_epoch.spec_menu_epoch(J + 1, None) == J - 1)
    s_j1, s_j = R[J - 1]["spec"], R[J - 2]["spec"]
    t.check("a model admitted for J is examined at J+1 (holder's row, spec of J+1)",
            s_j1 is not None and any(ent == new for _q, ent in s_j1.cells)
            and new in set(s_j1.picks.get(lin.head, ()))
            and not any(ent == new for _q, ent in s_j.cells),
            f"{sum(ent == new for _q, ent in s_j1.cells)} cells at J+1, 0 at J")
    t.check("...and labelled at J+1 (exam votes on it in the record of J+1)",
            any(v.entry == new for v in R[J + 1]["record"].votes))
    from fugal_subnet.tee import td_v5
    kept, dropped, seed_kept = {}, {}, 0
    for e in range(G, last + 1):
        spec = R[e - v5_epoch.SPEC_LAG]["spec"]
        menu = w.menus(e)
        n = 0
        for m in w.miners:
            _d, scattered = td_v5.coverage_plan(_nonce(e), w.pool, set(spec.questions), menu,
                                                m.hotkey, spec=spec)
            n += sum(ent == new for ent in scattered.values())
            ents = {x.id: x for x in menu.entries}
            # a drawn cell on any other entry must be a provisional one's (lab-c/model-other,
            # joined at J+1 and never gated here): a seed entry keeps none beside dense cells
            seed_kept += sum(not dense_coverage.keeps_drawn(ents[ent])
                             for ent in scattered.values())
        (kept if e < P else dropped)[e] = n
    entry = {x.id: x for x in w.menus(G).entries}[new]
    t.check("newly full: keeps its drawn coverage cells until 100 pairs",
            ms.is_full(entry) and dense_coverage.keeps_drawn(entry)
            and not dense_coverage.keeps_drawn({x.id: x for x in w.menus(P).entries}[new])
            and sum(kept.values()) > 0 and sum(dropped.values()) == 0 and seed_kept == 0,
            f"drawn cells on it {kept} then {dropped}; on seed entries {seed_kept}")
    in_dense = [e for e in range(B, last - 1)
                if R[e]["spec"] is not None and new in {c[1] for c in R[e]["spec"].coverage}]
    t.check("...and is in the dense layout once full (spec built on menu(G))",
            bool(in_dense) and in_dense[0] == G - 1,
            f"first in the spec built at {in_dense[0] - B:+d} from B" if in_dense else "never")

    # 6. two validators
    same_spec = all(_canon(R[e]["spec"].to_json() if R[e]["spec"] else None)
                    == _canon(F[e]["spec"].to_json() if F[e]["spec"] else None)
                    for e in range(A, last + 1))
    same_seat = all(R[e]["decision"].state == F[e]["decision"].state
                    and R[e]["decision"].event == F[e]["decision"].event
                    for e in range(A, last + 1))
    same_w = all(R[e]["paid"] == F[e]["paid"] for e in range(A, last + 1))
    same_rev = [e for e in range(A, last + 1) if _canon(R[e]["reveal"]) != _canon(F[e]["reveal"])]
    voids = [e for e in range(A, last + 1) if F[e]["void"] is not None
             and e >= A + v5_epoch.SPEC_LAG]
    t.check("root and follower: identical specs every epoch", same_spec)
    t.check("root and follower: identical seat decisions and weights every epoch",
            same_seat and same_w)
    t.check("root and follower: identical reveals, no void exam at the follower",
            not same_rev and not voids, f"differ at {same_rev[:5]}, void {voids[:5]}")
    deferred = [e for e in range(A, last + 1) if R[e]["deferred"]]
    t.check("from the spec of B on, every node finishes the spec after k+1's boundary and "
            "writes reveal k after it",
            deferred == list(range(B - v5_epoch.SPEC_LAG, last + 1))
            and all(not R[e]["early_has_spec"] and not F[e]["early_has_spec"] for e in deferred)
            and all(R[e]["spec"] is not None for e in deferred),
            f"deferred from B{deferred[0] - B:+d}" if deferred else "none")
    return w


def section_menu_read_fails(t: Table, w: World):
    """A follower whose read of MenuState(k + 1) at k + 1's boundary fails (`_v5_spec_menu`
    gives None after its three tries; `finish_spec(None)`) keeps no spec for k + 2. The spec
    of k + 3, drawn at k + 1, leaves out the questions of every spec the node holds
    (`used`): without k + 2's it draws other candidates than the root. From B the agreed
    embeddings catch that (V5EmbeddingsMissing: k + 1 is not scored here); the node is
    then stale at k + 2 and resyncs from the root's reveals."""
    v = w.validator
    k = B + 1
    node = v5_node.V5Node(None, root=False, read_published=w.follower.read_published)
    node.resync(w.root_reveals, k)                  # the state after k - 1: the root's
    node.head_bytes = dict(w.root.head_bytes)

    def score(e, menu_next):
        served = [m for m in w.miners if w.verified(m, e, B_BLOCK) is None]
        proofs = w.proofs(e, w.log["root"][e - v5_epoch.SPEC_LAG]["spec"], served)
        scored, _u, _w, commit = v._v5_score(
            node, epoch_index=e, nonce=_nonce(e), exam=node.exam_for(e), state=w.menus(e),
            verified_proofs=proofs, verified_heads={m.uid: m.raw for m in served},
            head_hashes={m.uid: m.head for m in served},
            coldkey_of={m.uid: m.coldkey for m in served},
            commit_blocks={m.uid: m.commit_block for m in served}, raw_commit_blocks=True,
            v51_block=B_BLOCK, v511_block=B_BLOCK, v52_block=None,
            boundary_hash_of=_boundary_hash,
            head_fetch=w.root.head_bytes.get, epoch_embedder=w.embedder(False),
            v5_inputs=w.inputs, burn_uid=0, pooled=(), published=None)
        if scored.finish_spec is not None:
            scored.finish_spec(menu_next)
        reveal = json.loads(_canon(scored.reveal))
        commit()
        return reveal

    score(k, None)
    t.check("menu(k+1) unread at the boundary: the follower keeps no spec for k+2",
            k + 2 not in node.specs, f"k = B+{k - B}")
    why = None
    try:
        score(k + 1, w.menus(k + 2))
    except v.V5EmbeddingsMissing as e:
        why = str(e)
    t.check("DIVERGENCE (reported): ...at k+1 it draws other candidates for k+3 (k+2's "
            "questions not in `used`); the agreed embeddings refuse, k+1 is not scored here",
            why is not None and "other questions" in why, (why or "scored!")[:70])
    stale = node.stale(k + 2, A)
    done = node.resync(w.root_reveals, k + 2) if stale else False
    rv = score(k + 2, w.menus(k + 3))
    same = _canon(rv) == _canon(w.log["root"][k + 2]["reveal"])
    t.check("...it is stale at k+2, resyncs from the root's reveals and scores k+2 as the "
            "root did (needs the root's reveal of k+1 held by then)", stale and done and same)


# --- section 2: the one switch ----------------------------------------------------------------


def section_switch(t: Table):
    import inspect

    from neurons import validator

    src = inspect.getsource(validator.main.callback)
    conds = [ln.strip()[3:-1] for ln in src.splitlines()
             if ln.strip().startswith("if v511_block") and "v51_block" in ln]
    run = [eval(c, {}, {"v511_block": b, "v51_block": B_BLOCK})  # noqa: S307 - our source
           for c in conds for b in (B_BLOCK, B_BLOCK - BPE)]
    t.check("startup (validator.main) accepts v5.1.1 block == v5.1 block, refuses an earlier",
            len(conds) == 1 and run == [False, True],
            f"`if {conds[0]}`" if conds else "check not found")
    gates = {
        "v5_rules (v5.1)": [v5_rules.active(e, B_BLOCK) for e in (B - 1, B)],
        "dense_coverage": [dense_coverage.active(e, B_BLOCK) for e in (B - 1, B)],
        "head_v2 rules": [head_v2.active(e, B_BLOCK) for e in (B - 1, B)],
        "head_v2 trial": [head_v2.trial(e, B_BLOCK) for e in (B - 1, B)],
        "repin": [mr.repin_active(e, B_BLOCK) for e in (B - 1, B)],
        "host tiers": [mr.tier_active(e, B_BLOCK) for e in (B - 1, B)],
        "seat rules v51": [seat_v5.rules_for(e, B_BLOCK, B_BLOCK).v51 for e in (B - 1, B)],
        "seat trial": [seat_v5.rules_for(e, B_BLOCK, B_BLOCK).v2_trial_until is not None
                       for e in (B - 1, B)],
        "spec menu k+1": [v5_epoch.spec_menu_epoch(e, B_BLOCK) == e - 1 for e in (B - 1, B)],
    }
    # the trial gates open at B only when the shipped trial is not 0 (v0.12.0 ships 0)
    def want(k):
        return [False, bool(head_v2.TRIAL_EPOCHS)] if "trial" in k else [False, True]
    t.check("every v5.1 and v5.1.1 gate opens at B and none before",
            all(g == want(k) for k, g in gates.items()),
            ", ".join(k for k, g in gates.items() if g != want(k)) or "9 gates")
    pat = re.compile(r"v511_block\s*<=\s*v51_block|v51_block\s*>=\s*v511_block|"
                     r"v511_block\s*>\s*v51_block|v51_block\s*<\s*v511_block|"
                     r"v5_1_1_block\s*<=\s*v5_1_block|V5_1_1_BLOCK\s*<=")
    hits = []
    for p in [*ROOT.glob("fugal_subnet/**/*.py"), *ROOT.glob("neurons/*.py"),
              *ROOT.glob("scripts/*.py")]:
        if p.name == Path(__file__).name:
            continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if pat.search(line):
                hits.append(f"{p.relative_to(ROOT)}:{i}")
    t.check("no 'v5.1.1 after v5.1' assumption left in the code", not hits,
            ", ".join(hits) or "none (validator.main had 'v511_block <= v51_block' until "
            "34079f7)")


# --- section 3: the head rules at the verifier and the TD ---------------------------------------


def section_heads(t: Table):
    from fugal_subnet.tee import td_v5, verify
    from tests import menu_fixtures as fx

    menu = fx.wide_state(epoch=B)
    order = list(menu.ids())
    raws = head_bytes(order)
    pre = verify.expected_v5(fx.wide_state(epoch=B - 1), epoch=B - 1, nonce=b"n" * 32, pool=[], hotkey="hk",
                             v511_block=B_BLOCK)
    post = verify.expected_v5(menu, epoch=B, nonce=b"n" * 32, pool=[], hotkey="hk",
                              v511_block=B_BLOCK)
    t.check("verify: linear over the cap accepted before B, refused from B",
            verify._v4_head_check(raws["over"], pre.v4) is None
            and "cap" in (verify._v4_head_check(raws["over"], post.v4) or ""))
    t.check("verify: format 2 refused before B, accepted from B; capped linear both",
            verify._v4_head_check(raws["mlp"], pre.v4) is not None
            and verify._v4_head_check(raws["mlp"], post.v4) is None
            and verify._v4_head_check(raws["lin"], pre.v4) is None
            and verify._v4_head_check(raws["lin"], post.v4) is None)
    try:
        head_eval.load_head_v4(raws["over"])
        before = True
    except ValueError:
        before = False
    t.check("head_eval: the over-cap linear head loads exactly as today before B", before)
    sess = td_v5.V5EpochInputs(epoch=B, v4=None, exam=None)
    t.check("TD: the head rules are off unless the epoch is at or after the block",
            sess.head_v2_rules is False)


# --- main ----------------------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--synthetic", action="store_true",
                    help="synthetic heads and items in the reused v0.11.0 sections (CI)")
    ap.add_argument("--real-backbone", action="store_true",
                    help="also run v0.11.0's remix section on the pinned Qwen3-0.6B (CPU)")
    ap.add_argument("--trial-8", action="store_true",
                    help=f"exercise the trial mechanism with a {TRIAL}-epoch trial instead of "
                         f"the shipped HEAD_V2_TRIAL_EPOCHS ({head_v2.TRIAL_EPOCHS})")
    ap.add_argument("--skip-td", action="store_true",
                    help="leave out the TD-on-remixed-items section (v0.11.0's)")
    a = ap.parse_args(argv)
    trial = TRIAL if a.trial_8 else head_v2.TRIAL_EPOCHS
    t0, t = time.time(), Table()
    section_switch(t)
    section_heads(t)
    with shortened(trial):
        w = section_world(t, trial)
        section_menu_read_fails(t, w)
    R11.section_cost(t)
    if not a.skip_td or a.real_backbone:
        items, _spec = R11.section_remix(t, a.real_backbone, a.synthetic)
        if not a.skip_td:
            R11.section_td(t, items)
    t.print(t0)
    return 1 if t.fails else 0


if __name__ == "__main__":
    sys.exit(main())
