"""Protocol v6: a follower checks the plan's holder and history roles against the revealed seat
state, which every node holds. A plan that leaves out a slot head this node can place, or lists
a head in a role the revealed state does not give it, makes the epoch void. Run against the
fake world (no chain, no network)."""
from __future__ import annotations

from dataclasses import replace

import pytest

from fugal_subnet.v6 import batch as B
from fugal_subnet.v6 import node as N
from fugal_subnet.v6 import seat as S
from tests import v6_sim as sim
from tests.test_v6_epoch_sim import B_, H1, A, make_world
from tests.test_v6_round2_consensus import PresenceIO


@pytest.fixture(autouse=True)
def _no_table_rows(monkeypatch):
    # the sim's rows are not in a signed batch (test_v6_batch holds the real check)
    monkeypatch.setattr(B, "check_release", lambda table, rows, drawn: None)


def _world():
    w = make_world()
    w.heads[H1] = ("ck1", "hk1", 10, {"tool": B_, "chat": A})
    w.recipe_for.add(H1)
    return w


def _cut(state, io, epoch, ring=None):
    return N.cutoff(state, io, epoch, ring, batch_id="sim", batch_count=io.w.n_rows)


def _two_epochs():
    """Root and follower after epochs 1 and 2: H1 holds the seat in the revealed state the
    plan of epoch 3 takes its roles from."""
    w = _world()
    io = PresenceIO(w)
    root = N.first_state(1, w.menu, sim.pilot_labels(w, [A, B_]))
    follower = N.first_state(1, w.menu, sim.pilot_labels(w, [A, B_]))
    _cut(root, io, 1, w.ring())
    for epoch in (1, 2):
        root, _r = N.run_epoch(root, io, epoch)
        follower, _f = N.run_epoch(follower, io, epoch)
        if epoch == 1:
            _cut(root, io, 2)
    assert root.revealed.seat.holder.head == H1 == follower.revealed.seat.holder.head
    return w, io, root, follower


def _without_holder(state):
    seat = replace(state.revealed.seat, holder=None, holder_since=None)
    return replace(state, revealed=replace(state.revealed, seat=seat))


def _cut_leaving_out_h1(root, io, epoch):
    """The root's plan built as if it held no file of H1: H1 is in no role."""
    real = io.head_known
    io.head_known = lambda h: (real(h)[0], real(h)[1], False) if h == H1 else real(h)
    try:
        return _cut(root, io, epoch)
    finally:
        io.head_known = real


def test_an_honest_plan_lists_the_revealed_holder_and_is_not_void():
    _w, io, root, follower = _two_epochs()
    built = _cut(root, io, 3)
    assert any(h[0] == H1 and h[4] == "holder" for h in built.doc["heads"])
    _s, res = N.run_epoch(follower, io, 3)
    assert not res.void


def test_a_plan_that_leaves_out_a_placeable_holder_makes_the_epoch_void():
    _w, io, root, follower = _two_epochs()
    built = _cut_leaving_out_h1(root, io, 3)
    assert H1 not in {h[0] for h in built.doc["heads"]}
    _s, res = N.run_epoch(follower, io, 3)
    assert res.void and "leaves out the holder head" in res.reveal["void_reason"]


def test_a_holder_this_node_holds_no_file_of_is_not_judged():
    w, io, root, follower = _two_epochs()
    _cut_leaving_out_h1(root, io, 3)
    real = w.picks

    def picks(head, rows, menu):
        if head == H1:
            raise KeyError(head)
        return real(head, rows, menu)
    io.picks = picks
    _s, res = N.run_epoch(follower, io, 3)
    assert "holder" not in res.reveal.get("void_reason", "")


def test_a_holder_whose_file_does_not_load_may_be_left_out():
    w, io, root, follower = _two_epochs()
    _cut_leaving_out_h1(root, io, 3)
    real = w.picks

    def picks(head, rows, menu):
        if head == H1:
            raise ValueError("does not load")
        return real(head, rows, menu)
    io.picks = picks
    _s, res = N.run_epoch(follower, io, 3)
    assert "holder" not in res.reveal.get("void_reason", "")


def test_a_plan_that_demotes_the_holder_to_a_challenger_makes_the_epoch_void():
    _w, io, root, follower = _two_epochs()
    built = _cut(_without_holder(root), io, 3)
    assert any(h[0] == H1 and h[4] == "challenger" for h in built.doc["heads"])
    _s, res = N.run_epoch(follower, io, 3)
    assert res.void and "in another role" in res.reveal["void_reason"]


def test_a_plan_that_lists_a_head_in_a_role_the_revealed_state_does_not_give_is_void():
    _w, io, root, follower = _two_epochs()
    _cut(root, io, 3)                                    # lists H1 as holder
    _s, res = N.run_epoch(_without_holder(follower), io, 3)
    assert res.void and "not its revealed role" in res.reveal["void_reason"]


def test_after_a_catch_up_the_roles_are_not_checked_and_the_flag_is_saved(tmp_path):
    _w, io, root, follower = _two_epochs()
    reveal = __import__("json").loads(io.reveals[2])
    caught = N.caught_up(replace(follower, last_epoch=1), reveal, 3)
    assert caught.revealed_known is False
    path = str(tmp_path / "s.v6")
    N.save(path, caught)
    assert N.load(path) == caught
    built = _cut(_without_holder(root), io, 3)
    assert N.slot_roles_why(caught, N.P.parse(built.plan_bytes()), [], io.picks, 3) is None
    after, _res = N.run_epoch(caught, io, 3)
    assert after.revealed_known is True                  # the next plan's roles are known


def test_the_check_reads_the_revealed_seat_not_the_latest_one():
    _w, io, root, follower = _two_epochs()
    _cut(root, io, 3)
    # a seat change decided in the last epoch is not public in the plan yet
    moved = replace(follower, carry=replace(follower.carry, seat=S.SeatState(
        epoch=follower.carry.seat.epoch)))
    _s, res = N.run_epoch(moved, io, 3)
    assert "role" not in res.reveal.get("void_reason", "")
