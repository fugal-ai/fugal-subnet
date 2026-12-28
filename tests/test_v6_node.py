"""Protocol v6's node: the state a validator carries between v6 epochs, the root's plan at the
cutoff and a follower's audit of it, run against the fake world (no chain, no network), and
the wire forms of a proof and the miner's side of an epoch."""
from __future__ import annotations

import hashlib
from fractions import Fraction

import pytest

from fugal_subnet.v6 import batch as B
from fugal_subnet.v6 import epoch as EP
from fugal_subnet.v6 import miner_epoch as ME
from fugal_subnet.v6 import node as N
from fugal_subnet.v6 import plan as P
from fugal_subnet.v6 import wiring as Wi
from tests import v6_sim as sim
from tests.test_v6_epoch_sim import B_, H1, A, make_world


class FakeTable:
    """A table that accepts every released row (the sim's rows are not in a signed batch;
    test_v6_batch holds the real check)."""

    def __init__(self, count):
        self.manifest = type("Mf", (), {"count": count})()


class IO:
    """The node's IO over a sim.World: the root publishes into a dict store."""

    def __init__(self, world):
        self.w = world
        self.store = {}
        self.fields = {}
        self.weights = []
        self.reveals = {}
        self.published = []
        self.verify_quote = sim.fake_quote_check

    # IO
    def plan_sha_at(self, epoch):
        return self.fields.get(epoch)

    def cutoff_hash(self, epoch):
        r = self.w.read(epoch)
        return r.block, r.block_hash

    def plan_at(self, epoch):
        sha = self.fields.get(epoch)
        if sha is None:
            return None
        raw = self.store[sha]
        import json
        return raw, self.store[json.loads(raw)["release_sha256"]]

    def table(self, batch_id):
        return FakeTable(self.w.n_rows)

    def collect_proofs(self, epoch, plan):
        built = type("Bt", (), {"spec": plan.spec, "menu": plan.menu, "doc": plan.doc,
                                "plan_hash": plan.plan_hash})()
        return self.w.proofs(built, epoch)

    def uids(self, epoch):
        return {hk: i + 1 for i, (hk, _c) in enumerate(sorted(self.w.operators))}, 0

    def epoch_start_unix(self, epoch):
        return sim.epoch_start(epoch)

    def set_weights(self, uids, weights):
        self.weights.append((uids, weights))
        return True

    def publish_reveal(self, epoch, data):
        self.reveals[epoch] = data

    def publish_heads(self, heads):
        self.published.append(tuple(heads))

    # RootIO
    def cutoff_read(self, epoch):
        return self.w.read(epoch)

    def listing(self, models):
        return {m: r for m, r in self.w.listing.items()}

    def rows(self, idx):
        return self.w.rows_of(idx)

    def head_known(self, head):
        h = self.w.heads.get(head)
        return ((h[0], h[1]) if h else None, h[2] if h else None, h is not None)

    def is_copy(self, coldkey, head, hotkey):
        return head in self.w.heads and self.w.heads[head][0] != coldkey

    def picks(self, head, rows, menu):
        return self.w.picks(head, rows, menu)

    def publish_plan(self, epoch, plan, release):
        self.store[hashlib.sha256(plan).hexdigest()] = plan
        self.store[hashlib.sha256(release).hexdigest()] = release

    def commit_plan(self, epoch, field):
        self.fields[epoch] = P.parse_plan_field(field, epoch)
        return True


def _patch_release_check(monkeypatch):
    monkeypatch.setattr(B, "check_release", lambda table, rows, drawn: None)


def test_root_and_follower_run_three_epochs_through_the_node(monkeypatch, tmp_path):
    _patch_release_check(monkeypatch)
    w = make_world()
    w.heads[H1] = ("ck1", "hk1", 10, {"tool": B_, "chat": A})
    w.recipe_for.add(H1)
    io = IO(w)
    ring = w.ring()
    state = N.first_state(1, w.menu, sim.pilot_labels(w, [A, B_]))
    follower = N.first_state(1, w.menu, sim.pilot_labels(w, [A, B_]))
    path = str(tmp_path / "state.v6")
    built = N.cutoff(state, io, 1, ring, batch_id="sim", batch_count=w.n_rows)
    assert N.audit(follower, io, 1, ring, batch_count=w.n_rows) == []
    for epoch in (1, 2, 3):
        state, res = N.run_epoch(state, io, epoch)
        follower, fres = N.run_epoch(follower, io, epoch)
        assert res.reveal == fres.reveal                 # every node scores the same
        N.save(path, state)
        assert N.load(path) == state
        if epoch < 3:
            built = N.cutoff(state, io, epoch + 1, ring, batch_id="sim",
                             batch_count=w.n_rows)
            assert N.audit(follower, io, epoch + 1, ring, batch_count=w.n_rows) == []
    assert state.carry.seat.holder.head == H1
    assert io.weights[-1][0] == [0, 2]                   # burn and hk1's uid
    assert built.spec.epoch == 3 and len(state.specs) == 3
    with pytest.raises(ValueError):
        N.run_epoch(state, io, 3)


def test_released_embeddings_that_do_not_check_make_the_epoch_void(monkeypatch):
    """The batch's embedding check: a node whose CPU re-embedding of the sampled rows does not
    match refuses the epoch (void: nobody examined, every share burns)."""
    _patch_release_check(monkeypatch)
    w = make_world()
    w.heads[H1] = ("ck1", "hk1", 10, {"tool": B_, "chat": A})
    io = IO(w)
    state = N.first_state(1, w.menu, sim.pilot_labels(w, [A, B_]))
    N.cutoff(state, io, 1, w.ring(), batch_id="sim", batch_count=w.n_rows)
    seen = []

    def check_rows(epoch, rows):
        seen.append((epoch, len(rows)))
        return "rows [3]: max abs diff 0.5"
    io.check_rows = check_rows
    _state, res = N.run_epoch(state, io, 1)
    assert seen and seen[0][0] == 1 and seen[0][1] > 0
    assert res.void and res.weights == {0: Fraction(1)}
    assert "embeddings" in res.reveal["void_reason"]


def test_no_plan_is_a_void_epoch_that_burns_and_keeps_the_seat(monkeypatch):
    _patch_release_check(monkeypatch)
    w = make_world()
    io = IO(w)
    state = N.first_state(1, w.menu, None)
    new, res = N.run_epoch(state, io, 1)
    assert res.void and res.weights == {0: 1}
    assert new.carry.seat.epoch == 1 and new.last_epoch == 1
    assert io.weights == [([0], [1.0])]
    assert res.reveal["void"] is True and res.reveal["void_reason"] == "no plan field for the epoch"


def test_the_miner_answers_its_cells_and_the_validator_counts_the_proof(monkeypatch):
    _patch_release_check(monkeypatch)
    w = make_world()
    w.heads[H1] = ("ck1", "hk1", 10, {"tool": B_, "chat": A})
    io = IO(w)
    state = N.first_state(1, w.menu, None)
    built = N.cutoff(state, io, 1, w.ring(), batch_id="sim", batch_count=w.n_rows)
    raw, release = io.plan_at(1)
    plan = P.parse(raw)
    fam = {r.qid: r.row["family"] for r in w.rows_of(built.doc["drawn"])}

    def run_cells(items, epoch, prices):
        out = []
        for row, e in items:
            pi, po = prices[e]
            ct = plan.menu.get(e).out_mean // 1000
            out.append({"qid": row["qid"], "entry": e, "failed": False,
                        "y": w.answer(row["qid"], e, fam[row["qid"]]),
                        "answer_sha256": "0" * 64, "prompt_tokens": sim.TOKENS,
                        "completion_tokens": ct, "cost_pd": sim.TOKENS * pi + ct * po,
                        "upstream": "gateway", "latency_ms": 3})
        return out

    def attest(rd):
        return b"QUOTE" + rd
    text = ME.run(epoch=1, hotkey="hk3", plan_bytes=raw, plan_sha256=plan.plan_hash(),
                  release=release, table=FakeTable(w.n_rows), head_sha256="f" * 64,
                  run_cells=run_cells, attest=attest)
    p = EP.unwrap_proof(text, sim.fake_quote_check, coldkey="ck3")
    EP.check_proof(p, plan.spec, plan.menu, plan.plan_hash())
    assert len(p.cells) == sum(len(x) for x in EP.X.assigned_cells(plan.spec, "hk3"))
    # a proof quoted over other bytes, or for another plan, does not count
    with pytest.raises(EP.ProofRefused):
        EP.unwrap_proof(text.replace('"hk3"', '"hk4"'), sim.fake_quote_check, coldkey="ck3")
    bad = EP.ProofV6(**{**p.__dict__, "plan_sha256": "0" * 64})
    with pytest.raises(EP.ProofRefused):
        EP.check_proof(bad, plan.spec, plan.menu, plan.plan_hash())
    if p.cells:
        c0 = p.cells[0]
        cheat = EP.Cell(**{**c0.__dict__, "cost_pd": c0.cost_pd + 1})
        bad2 = EP.ProofV6(**{**p.__dict__, "cells": (cheat,) + p.cells[1:]})
        with pytest.raises(EP.ProofRefused):
            EP.check_proof(bad2, plan.spec, plan.menu, plan.plan_hash())
        short = EP.ProofV6(**{**p.__dict__, "cells": p.cells[1:]})
        with pytest.raises(EP.ProofRefused):
            EP.check_proof(short, plan.spec, plan.menu, plan.plan_hash())


def test_store_keys_fields_and_the_listing_page():
    assert Wi.plan_key(70, "a" * 64) == "70/v6/plans/" + "a" * 64 + ".json"
    with pytest.raises(ValueError):
        Wi.batch_key(70, "../x", "manifest.json")
    assert Wi.root_plan_field({"root": ("ptr", P.plan_field(5, "b" * 64))}, "root", 5) == "b" * 64
    assert Wi.root_plan_field({"root": ("ptr",)}, "root", 5) is None
    assert Wi.active(None, 10) is False and Wi.active(10, 10) and not Wi.active(11, 10)
    page = (b'{"data":[{"id":"lab/x","context_length":200000,'
            b'"pricing":{"prompt":"0.000003","completion":"0.000015"},'
            b'"supported_parameters":["tools","reasoning"]},'
            b'{"id":"lab/y","context_length":8000,"pricing":{"prompt":"0","completion":"0"},'
            b'"supported_parameters":[]}]}')
    up = (b'{"data":{"id":"lab/x","endpoints":[{"status":-2,"pricing":{"prompt":"0.000003",'
          b'"completion":"0.000015"},"tag":"host-a"},{"status":0,"pricing":{"prompt":"0.000003",'
          b'"completion":"0.000015"},"tag":"host-b/fp8"}]}}')
    down = (b'{"data":{"id":"lab/x","endpoints":[{"status":-2,"pricing":{"prompt":"0.000003",'
            b'"completion":"0.000015"}},{"pricing":{"prompt":"0","completion":"0"}}]}}')
    got = Wi.listing_from_pages(page, {"lab/x", "lab/y", "lab/z"}, {"lab/x": up})
    assert got["lab/x"].price_in == 3_000_000 and got["lab/x"].price_out == 15_000_000
    assert got["lab/x"].tools and got["lab/x"].reasoning and got["lab/x"].live
    assert "lab/z" not in got
    from fugal_subnet.v6 import menu as M
    assert M.entry_rule("lab/x", "high", got) is None
    assert M.entry_rule("lab/y", "high", got) is not None
    # live means an available endpoint with a price in the endpoints listing (not the page)
    assert not Wi.listing_from_pages(page, {"lab/x"}, {"lab/x": down})["lab/x"].live
    assert not Wi.listing_from_pages(page, {"lab/x"}, {})["lab/x"].live
    # sub-picodollar list prices round half up
    assert Wi._pico("0.0000000000375") == 38 and Wi._pico("0.0000000000374") == 37
