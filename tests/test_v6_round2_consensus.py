"""Protocol v6, the consensus side's second review: the ring is open and carried, slot heads
stay placeable, a head file that does not load is left out, budget shares are per serving
owner, a follower catches up from the root's reveals and enforces what it can check of a
plan exactly, a refused recipe leaves its proof counted, and the root's plan has a bounded
time. Run against the fake world (no chain, no network)."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from fugal_subnet import consensus_v6
from fugal_subnet.v6 import batch as B
from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import epoch as EP
from fugal_subnet.v6 import exam as X
from fugal_subnet.v6 import head as H
from fugal_subnet.v6 import node as N
from fugal_subnet.v6 import plan as P
from fugal_subnet.v6 import seat as S
from fugal_subnet.v6 import wiring as Wi
from tests import v6_sim as sim
from tests.test_v6_epoch_sim import B_, H1, A, make_world
from tests.test_v6_node import IO


@pytest.fixture(autouse=True)
def _no_table_rows(monkeypatch):
    # the sim's rows are not in a signed batch (test_v6_batch holds the real check)
    monkeypatch.setattr(B, "check_release", lambda table, rows, drawn: None)


class PresenceIO(IO):
    """The node's IO where every operator outside the plan's ring answers with a presence
    proof (no cells) over the plan."""

    def __init__(self, world, absent=()):
        super().__init__(world)
        self.absent = set(absent)            # hotkeys that send nothing at all

    def collect_proofs(self, epoch, plan):
        out = [p for p in super().collect_proofs(epoch, plan) if p.hotkey not in self.absent]
        ring = dict(plan.spec.ring)
        for hk, ck in self.w.operators:
            if hk in ring or hk in self.absent or ck in self.w.drop:
                continue
            out.append(EP.ProofV6(epoch=epoch, plan_sha256=plan.plan_hash(), hotkey=hk,
                                  head_sha256="0" * 64, cells=(),
                                  results_sha256=EP.results_sha256(()), coldkey=ck))
        return out


def _world():
    w = make_world()
    w.heads[H1] = ("ck1", "hk1", 10, {"tool": B_, "chat": A})
    w.recipe_for.add(H1)
    return w


def _first(w):
    return N.first_state(1, w.menu, sim.pilot_labels(w, [A, B_]))


def _cut(state, io, epoch, ring=None):
    return N.cutoff(state, io, epoch, ring, batch_id="sim", batch_count=io.w.n_rows)


# --- 1. the ring ---------------------------------------------------------------------------------


def test_a_hotkey_outside_the_ring_counts_as_presence_and_joins_the_next_ring():
    w = _world()
    io = PresenceIO(w)
    state = _first(w)
    ring = [r for r in w.ring() if r[0] != "hk5"]
    _cut(state, io, 1, ring)
    state, res = N.run_epoch(state, io, 1)
    rec = {p["hotkey"]: p for p in res.reveal["proofs"]}
    assert rec["hk5"]["counted"] is True and rec["hk5"]["refused"] is None
    assert ("hk5", "ck5") in state.ring()
    built = _cut(state, io, 2)
    assert ("hk5", "ck5") in built.spec.ring


def test_a_presence_proof_with_cells_from_outside_the_ring_is_refused():
    w = _world()
    built, *_ = w.plan_for(1)
    cell = EP.Cell(qid="q", entry=A, failed=False, y=1, answer_sha256="0" * 64,
                   prompt_tokens=1, completion_tokens=1, cost_pd=1, upstream="x", latency_ms=1)
    p = EP.ProofV6(epoch=1, plan_sha256=built.plan_hash(), hotkey="hk_new",
                   head_sha256="0" * 64, cells=(cell,),
                   results_sha256=EP.results_sha256((cell,)), coldkey="ck_new")
    with pytest.raises(EP.ProofRefused, match="outside the epoch's ring"):
        EP.check_proof(p, built.spec, built.menu, built.plan_hash())


def test_a_void_epoch_keeps_the_ring():
    w = _world()
    io = PresenceIO(w)
    state = _first(w)
    _cut(state, io, 1, w.ring())
    state, _r = N.run_epoch(state, io, 1)
    before = state.ring()
    assert before == w.ring()
    state, res = N.run_epoch(state, io, 2)              # nobody committed plan 2
    assert res.void and state.ring() == before
    built = _cut(state, io, 3)
    assert built.spec.ring == before


def test_a_ring_hotkey_that_misses_one_epoch_stays_in_the_ring_and_two_drops_it():
    w = _world()
    io = PresenceIO(w)
    state = _first(w)
    _cut(state, io, 1, w.ring())
    state, _r = N.run_epoch(state, io, 1)
    io.absent = {"hk3"}
    _cut(state, io, 2)
    state, _r = N.run_epoch(state, io, 2)
    assert ("hk3", "ck3") in state.ring()
    _cut(state, io, 3)
    state, _r = N.run_epoch(state, io, 3)
    assert ("hk3", "ck3") not in state.ring()


def test_the_ring_survives_a_restart(tmp_path):
    w = _world()
    io = PresenceIO(w)
    state = _first(w)
    _cut(state, io, 1, w.ring())
    state, _r = N.run_epoch(state, io, 1)
    path = str(tmp_path / "s.v6")
    N.save(path, state)
    assert N.load(path).ring() == state.ring() == w.ring()


def test_a_hotkey_no_longer_registered_under_its_coldkey_leaves_the_ring():
    w = _world()
    io = PresenceIO(w)
    state = _first(w)
    _cut(state, io, 1, w.ring())
    state, _r = N.run_epoch(state, io, 1)
    read = replace(w.read(2), registered=tuple(r for r in w.ring() if r[0] != "hk2")
                   + (("hk2", "someone-else"),))
    assert ("hk2", "ck2") not in N.ring_for(state, read)
    assert len(N.ring_for(state, read)) == len(w.ring()) - 1


def test_an_empty_ring_plan_lets_the_ring_form_again():
    w = _world()
    io = PresenceIO(w)
    state = _first(w)
    built = _cut(state, io, 1, [])
    assert built.spec.ring == () and built.doc["needed"] == 0
    state, res = N.run_epoch(state, io, 1)
    assert not res.void and state.ring() == w.ring()


# --- 2. slot heads stay placeable ---------------------------------------------------------------


def test_a_slot_head_stays_in_the_plan_after_its_copy_record_retires():
    seat = S.SeatState(epoch=4, holder=S.Slot("a" * 64, "ckH"), holder_since=1)
    read = P.CutoffRead(epoch=5, block=1000, block_hash="00" * 32, commits=())
    heads = P.contenders(read, seat, owner_of=lambda h: None, first_block_of=lambda h: None,
                         is_copy=lambda *a: False, have=lambda h: True,
                         known={"a" * 64: ("hkH", 7)})
    assert [(h.head, h.hotkey, h.first_commit_block, h.role) for h in heads] == \
        [("a" * 64, "hkH", 7, X.ROLE_HOLDER)]


def test_the_node_records_the_facts_of_its_slot_heads():
    w = _world()
    io = PresenceIO(w)
    state = _first(w)
    _cut(state, io, 1, w.ring())
    state, res = N.run_epoch(state, io, 1)
    assert res.carry.seat.holder.head == H1
    assert state.slot_facts == {H1: ("hk1", 10)}


def _ok_head_bytes():
    rng = np.random.default_rng(0)
    z = H.make_head(rng.standard_normal((4, K.D_IN)) * 0.01, np.zeros(4),
                    rng.standard_normal((2, 4)) * 0.1, np.zeros(2), [A, B_], 1.0, "test")
    return H.to_bytes(z)


def _validator(tmp_path, store=None, subtensor=None):
    return Wi.ValidatorV6(
        subtensor=subtensor, wallet=None, netuid=70, dendrite=None,
        store=store or Wi.Store(fetch=lambda key, limit, check: None), root_hotkey="root",
        is_root=False, state_path=str(tmp_path / "state.v6"), epoch_dir=str(tmp_path),
        blocks_per_epoch=360, v6_block=3600, seed_menu=lambda e: None,
        verify_quote=lambda q: b"", burn_uid=lambda b, mg: 0)


def test_head_files_survive_a_restart_and_fall_back_to_the_published_copy(tmp_path):
    data = _ok_head_bytes()
    sha = hashlib.sha256(data).hexdigest()
    v = _validator(tmp_path)
    assert v.keep_head(data) == sha
    assert _validator(tmp_path).head_bytes(sha) == data            # a new process: disk
    published = {f"heads/70/{sha}.npz": data}
    store = Wi.Store(fetch=lambda key, limit, check: published.get(key)
                     if published.get(key) is not None and check(published[key]) else None)
    other = tmp_path / "other"
    other.mkdir()
    assert _validator(other, store=store).head_bytes(sha) == data   # the published copy


# --- 3. a head file that does not load ---------------------------------------------------------


def test_a_head_file_that_does_not_load_is_left_out_not_the_whole_plan():
    w = _world()
    bad = sim.head_hash("BAD")
    w.heads[bad] = ("ck2", "hk2", 11, {"tool": A, "chat": A})
    real = w.picks

    def picks(head, rows, menu):
        if head == bad:
            return Wi.head_picks(b"PK\x03\x04 not an npz", rows, menu)
        return real(head, rows, menu)
    w.picks = picks
    built, *_ = w.plan_for(1)
    listed = {h[0] for h in built.doc["heads"]}
    assert H1 in listed and bad not in listed


def test_head_bytes_that_do_not_load_are_never_held(tmp_path):
    v = _validator(tmp_path)
    assert v.keep_head(b"PK\x03\x04 not an npz") is None and v.heads == {}


# --- 4. contenders and shares ------------------------------------------------------------------


def test_challengers_come_only_from_owners_that_serve_in_the_ring():
    read = P.CutoffRead(epoch=5, block=1000, block_hash="00" * 32, commits=(
        P.Commit("hkA", "ckA", 10, "a" * 64), P.Commit("hkB", "ckB", 11, "b" * 64)))
    own = {"a" * 64: ("ckA", "hkA"), "b" * 64: ("ckB", "hkB")}
    heads = P.contenders(read, S.SeatState(epoch=4), owner_of=own.get,
                         first_block_of=lambda h: 10, is_copy=lambda *a: False,
                         have=lambda h: True, ring=[("hkA", "ckA"), ("hkX", "ckX")])
    assert [h.head for h in heads] == ["a" * 64]


# --- 5. catch-up --------------------------------------------------------------------------------


def test_a_follower_that_missed_an_epoch_catches_up_from_the_roots_reveal():
    w = _world()
    io = PresenceIO(w)
    root, follower = _first(w), _first(w)
    _cut(root, io, 1, w.ring())
    root, _r = N.run_epoch(root, io, 1)
    follower, _f = N.run_epoch(follower, io, 1)
    _cut(root, io, 2)
    root, _r = N.run_epoch(root, io, 2)                 # the follower misses epoch 2
    _cut(root, io, 3)
    caught = N.caught_up(follower, json.loads(io.reveals[2]), 3)
    assert caught.carry == root.carry and caught.ring() == root.ring()
    root, r3 = N.run_epoch(root, io, 3)
    caught, f3 = N.run_epoch(caught, io, 3)
    assert f3.reveal == r3.reveal and f3.weights == r3.weights
    assert (caught.batch_key, caught.cursor) == (root.batch_key, root.cursor)


def test_catch_up_refuses_another_epochs_reveal():
    w = _world()
    io = PresenceIO(w)
    state = _first(w)
    _cut(state, io, 1, w.ring())
    state, _r = N.run_epoch(state, io, 1)
    with pytest.raises(ValueError):
        N.caught_up(_first(w), json.loads(io.reveals[1]), 3)


def test_uids_are_read_at_the_scored_epochs_boundary(tmp_path):
    seen = []

    class Sub:
        def metagraph(self, netuid, block=None):
            seen.append(block)
            return type("Mg", (), {"hotkeys": ["a", "b"]})()

    v = _validator(tmp_path, subtensor=Sub())
    v._metagraph = lambda block: Sub().metagraph(70, block=block)
    uid_of, burn = v.uids(12)
    assert seen == [12 * 360] and uid_of == {"a": 0, "b": 1} and burn == 0


# --- 6. the plan's checks are enforced -----------------------------------------------------------


def _republish(io, epoch, doc):
    raw = P.canonical(doc)
    sha = hashlib.sha256(raw).hexdigest()
    io.store[sha] = raw
    io.fields[epoch] = sha


def test_a_plan_whose_cutoff_is_not_the_chains_makes_the_epoch_void():
    w = _world()
    io = PresenceIO(w)
    state = _first(w)
    _cut(state, io, 1, w.ring())
    io.cutoff_hash = lambda epoch: (P.cutoff_block(epoch, sim.BPE), "ff" * 32)
    _s, res = N.run_epoch(state, io, 1)
    assert res.void and "cutoff" in res.reveal["void_reason"]


def test_a_plan_that_replays_rows_makes_the_epoch_void_and_keeps_the_place():
    w = _world()
    io = PresenceIO(w)
    root, follower = _first(w), _first(w)
    _cut(root, io, 1, w.ring())
    root, _r = N.run_epoch(root, io, 1)
    follower, _f = N.run_epoch(follower, io, 1)
    _cut(replace(root, cursor=0), io, 2)               # plan 2 starts the batch again
    after, res = N.run_epoch(follower, io, 2)
    assert res.void and "continue" in res.reveal["void_reason"]
    assert (after.batch_key, after.cursor) == (follower.batch_key, follower.cursor)


def test_a_plan_whose_exam_is_not_the_exam_of_its_inputs_makes_the_epoch_void():
    w = _world()
    io = PresenceIO(w)
    state = _first(w)
    built = _cut(state, io, 1, w.ring())
    doc = json.loads(built.plan_bytes())
    doc["exam"]["bstar"] = A if doc["exam"]["bstar"] != A else B_
    _republish(io, 1, doc)
    after, res = N.run_epoch(state, io, 1)
    assert res.void and "exam" in res.reveal["void_reason"]
    # the rows it released are spent: the place moves past them
    assert after.cursor == len(doc["drawn"])


def test_a_follower_that_could_not_read_a_plan_rejoins_on_the_next_one():
    w = _world()
    io = PresenceIO(w)
    root, follower = _first(w), _first(w)
    _cut(root, io, 1, w.ring())
    root, _r = N.run_epoch(root, io, 1)
    follower, _f = N.run_epoch(follower, io, 1)
    _cut(root, io, 2)
    root, _r = N.run_epoch(root, io, 2)
    real = io.plan_at
    io.plan_at = lambda e: None if e == 2 else real(e)
    follower, f2 = N.run_epoch(follower, io, 2)
    assert f2.void and follower.plan_epoch == 1         # the place is not known past 1
    io.plan_at = real
    _cut(root, io, 3)
    follower, f3 = N.run_epoch(follower, io, 3)
    assert not f3.void and (follower.batch_key, follower.cursor) == \
        P.next_place(P.parse(real(3)[0]))


def test_an_unread_boundary_time_makes_the_epoch_void():
    w = _world()
    io = PresenceIO(w)
    state = _first(w)
    _cut(state, io, 1, w.ring())
    io.epoch_start_unix = lambda epoch: 0
    _s, res = N.run_epoch(state, io, 1)
    assert res.void and "time" in res.reveal["void_reason"]


def test_the_boundary_time_is_read_again_before_it_is_given_up(tmp_path):
    calls = []

    class Q:
        value = 1_800_000_000_000

    class Substrate:
        def query(self, *a, **k):
            calls.append(1)
            if len(calls) < 3:
                raise ConnectionError("down")
            return Q()

    class Sub:
        substrate = Substrate()

        def get_block_hash(self, block):
            return "0x00"

    v = _validator(tmp_path, subtensor=Sub())
    assert v.epoch_start_unix(5, sleep=lambda s: None) == 1_800_000_000
    assert len(calls) == 3
    calls.clear()
    Substrate.query = lambda self, *a, **k: (_ for _ in ()).throw(ConnectionError("down"))
    assert v.epoch_start_unix(5, sleep=lambda s: None) == 0


def test_a_follower_audits_from_its_saved_state_after_a_restart(tmp_path):
    w = _world()
    io = PresenceIO(w)
    root, follower = _first(w), _first(w)
    _cut(root, io, 1, w.ring())
    root, _r = N.run_epoch(root, io, 1)
    follower, _f = N.run_epoch(follower, io, 1)
    path = str(tmp_path / "f.v6")
    N.save(path, follower)
    _cut(root, io, 2)
    assert N.audit(N.load(path), io, 2, batch_count=w.n_rows) == []


# --- 9. a refused recipe ----------------------------------------------------------------------


def test_a_refused_recipe_leaves_the_proof_counted_and_its_votes_in():
    w = _world()
    built, *_ = w.plan_for(1)
    plan = P.parse(built.plan_bytes())
    proofs = w.proofs(built, 1)

    def refuse(_q):
        raise ValueError("no")
    res = EP.score(w.carry, EP.EpochInputs(
        epoch=1, plan=plan, plan_sha256=built.plan_hash(), rows=w.rows_of(built.doc["drawn"]),
        proofs=proofs, uid_of_hotkey={hk: i + 1 for i, (hk, _c) in enumerate(w.operators)},
        burn_uid=0, epoch_start_unix=sim.epoch_start(1), verify_quote=refuse))
    rec = {p["hotkey"]: p for p in res.reveal["proofs"]}
    assert rec["hk1"]["counted"] is True and rec["hk1"]["refused"] is None
    assert rec["hk1"]["recipe_refused"]
    assert any(v.hotkey == "hk1" for v, _o in res.votes)
    assert res.carry.seat.holder is None                # D31: no take without a recipe


# --- 10. the plan's time -------------------------------------------------------------------------


def test_the_listing_read_is_bounded_and_a_late_endpoint_is_not_live():
    page = json.dumps({"data": [
        {"id": m, "pricing": {"prompt": "0.000001", "completion": "0.000002"},
         "supported_parameters": ["tools", "reasoning"], "context_length": 200_000}
        for m in ("lab/fast", "lab/slow")]}).encode()
    ep = json.dumps({"data": {"endpoints": [
        {"status": 0, "tag": "host-a",
         "pricing": {"prompt": "0.000001", "completion": "0.000002"}}]}}).encode()

    def fetch(url):
        if "lab/slow" in url:
            time.sleep(2.0)
        return ep if url.endswith("/endpoints") else page
    t = time.monotonic()
    got = Wi.openrouter_listing({"lab/fast", "lab/slow"}, fetch=fetch, deadline_s=0.5)
    assert time.monotonic() - t < 1.8
    assert got["lab/fast"].live is True and got["lab/slow"].live is False


def test_the_root_builds_no_plan_once_the_boundary_has_passed(tmp_path):
    class Sub:
        def get_current_block(self):
            return 10 * 360

    v = _validator(tmp_path, subtensor=Sub())
    v.is_root = True
    v.batch = type("Bt", (), {"batch_id": "b", "count": 10})()
    assert v.cutoff(10, None) is None
    assert v.plan_due(9, P.cutoff_block(10, 360)) and not v.plan_due(9, P.cutoff_block(10, 360) - 1)


# --- 11, 12, 16. pins, removed code, the displacement window -----------------------------------


def test_the_v6_digest_pins_the_node_the_adapters_and_the_shared_scoring_code():
    for role in ("v6_node", "v6_wiring", "seat_bound", "head_v2", "head_odds", "copy_rule",
                 "epoch_embeddings", "graders_code", "success_contract"):
        assert role in consensus_v6.PINNED_FILES
    assert "BOUND_A_ALPHA_V4" in consensus_v6.REGISTERED["fugal_subnet.config"]
    assert consensus_v6.problems() == []


def test_code_no_rule_reads_is_gone():
    assert not hasattr(K, "BOUND_ALPHA") and not hasattr(K, "SECONDS_PER_BLOCK")
    assert not hasattr(X, "exam_charges") and not hasattr(S, "state_hash")
    assert not hasattr(P, "roles") and not hasattr(P, "holder_picks_window")
    assert not hasattr(N, "Clock") and not hasattr(EP, "Callback")


def test_the_displacement_window_counts_epochs_not_specs():
    w = _world()
    io = PresenceIO(w)
    state = _first(w)
    _cut(state, io, 1, w.ring())
    state, _r = N.run_epoch(state, io, 1)
    assert [s.epoch for s in state.specs] == [1]
    for e in range(2, 2 + K.DISPLACE_WINDOW_EPOCHS):     # void epochs: no plan
        state, _r = N.run_epoch(state, io, e)
    assert state.specs == []


def test_weights_still_sum_to_one_with_presence_proofs():
    w = _world()
    io = PresenceIO(w)
    state = _first(w)
    _cut(state, io, 1, [r for r in w.ring() if r[0] not in ("hk4", "hk5")])
    _s, res = N.run_epoch(state, io, 1)
    assert sum(res.weights.values()) == Fraction(1)
