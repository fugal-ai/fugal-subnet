"""Protocol v6's seat: takes under the anytime bound, pair resets, one slot per coldkey, the
owner-liveness and M_B pay gates, all of the miner emission paid or burned, and B* (with the
day-1 seed from the pilot's labels)."""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction

import pytest

from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import seat as S

P = K.UNITS_PER_POINT            # one point in item units


def ev(epoch, pairs=None, bstar=None, live=(), recipe=None, examined=None, placed=None):
    """EpochEvidence with constant items: pairs {(x, y): (n, value)}, bstar {x: (n, value)}.
    `recipe` None: every examined head has a valid recipe quote."""
    pairs = pairs or {}
    bstar = bstar or {}

    def pair(x, y):
        n, v = pairs.get((x, y), (0, 0))
        return {"tool": [v] * n} if n else {}

    def vs_b(x):
        n, v = bstar.get(x, (0, 0))
        return {"tool": [v] * n} if n else {}
    ex = set(examined) if examined is not None else (
        {a for a, _b in pairs} | {b for _a, b in pairs} | set(bstar))
    return S.EpochEvidence(epoch=epoch, pair=pair, vs_bstar=vs_b, live_owners=frozenset(live),
                           recipe_ok=frozenset(ex if recipe is None else recipe),
                           examined=frozenset(ex),
                           placed=None if placed is None else frozenset(placed))


def noisy(n, mean, spread):
    """n items averaging `mean`, alternating +-spread around it (a real variance)."""
    return [mean + (spread if i % 2 else -spread) for i in range(n)]


def held(holder="H", owner="ckH", since=0, history=(), epoch=0, pay=()):
    return S.SeatState(epoch=epoch, holder=S.Slot(holder, owner), holder_since=since,
                       history=tuple(S.Slot(h, o) for h, o in history), pay=tuple(pay))


def C(head, owner, block=1):
    return S.Contender(head=head, owner=owner, first_commit_block=block)


# --- takes ---------------------------------------------------------------------------------------


def test_a_big_gain_takes_in_one_epoch_with_n_min():
    st = held()
    e = ev(1, pairs={("X", "H"): (K.N_MIN, 5 * P)}, live={"ckH", "ckX"})
    # constant items: zero variance, the bound is the mean
    d = S.decide(st, e, [C("X", "ckX")])
    assert d.event == S.EVENT_TAKE and d.state.holder == S.Slot("X", "ckX")
    assert d.state.history == (S.Slot("H", "ckH"),) and d.state.holder_since == 1


def test_below_n_min_nothing_is_taken_however_big():
    st = held()
    e = ev(1, pairs={("X", "H"): (K.N_MIN - 1, 50 * P)}, live={"ckH", "ckX"})
    d = S.decide(st, e, [C("X", "ckX")])
    assert d.event == S.EVENT_HOLD and d.state.holder.head == "H"


def test_the_take_margin_is_strict():
    st = held()
    at = ev(1, pairs={("X", "H"): (K.N_MIN, K.TAKE_MARGIN_UNITS)}, live={"ckH", "ckX"})
    assert S.decide(st, at, [C("X", "ckX")]).event == S.EVENT_HOLD
    over = ev(1, pairs={("X", "H"): (K.N_MIN, K.TAKE_MARGIN_UNITS + 1)}, live={"ckH", "ckX"})
    assert S.decide(st, over, [C("X", "ckX")]).event == S.EVENT_TAKE


def test_small_gains_accumulate_across_epochs_and_the_pair_is_stored():
    st = held()
    live = {"ckH", "ckX"}
    items = noisy(250, P // 2, 3 * P)

    def e(epoch):
        return S.EpochEvidence(epoch=epoch, pair=lambda x, y: {"tool": items} if
                               (x, y) == ("X", "H") else {}, vs_bstar=lambda x: {},
                               live_owners=frozenset(live), examined=frozenset({"X", "H"}),
                               recipe_ok=frozenset({"X", "H"}))
    d1 = S.decide(st, e(1), [C("X", "ckX")])
    assert d1.event == S.EVENT_HOLD
    (pair,) = d1.state.pairs
    assert (pair.challenger, pair.holder, pair.start) == ("X", "H", 1)
    assert pair.strata[0][1] == 250
    # keep adding the same evidence until it takes: it must take eventually, never earlier
    # than N_MIN items, and the stored count grows by 250 an epoch
    state, took = d1.state, None
    for k in range(2, 20):
        d = S.decide(state, e(k), [C("X", "ckX")])
        if d.event == S.EVENT_TAKE:
            took = k
            break
        assert d.state.pairs[0].strata[0][1] == 250 * k
        state = d.state
    assert took is not None and 250 * took >= K.N_MIN


def test_pair_evidence_resets_after_twenty_epochs_without_a_decision():
    v = P // 10
    p = S.Pair("X", "H", 1, (("tool", 300, 300 * v, 300 * v * v),))
    st = S.SeatState(epoch=20, holder=S.Slot("H", "ckH"), holder_since=0, pairs=(p,))
    e = ev(21, pairs={("X", "H"): (150, P // 10)}, live={"ckH", "ckX"})
    d = S.decide(st, e, [C("X", "ckX")])
    (q,) = d.state.pairs
    assert q.start == 21 and q.strata[0][1] == 150          # 21 - 1 >= 20: started again
    e2 = ev(20, pairs={("X", "H"): (150, P // 10)}, live={"ckH", "ckX"})
    st2 = S.SeatState(epoch=19, holder=S.Slot("H", "ckH"), holder_since=0, pairs=(p,))
    (q2,) = S.decide(st2, e2, [C("X", "ckX")]).state.pairs
    assert q2.start == 1 and q2.strata[0][1] == 450         # 20 - 1 < 20: carried


def test_a_new_holder_starts_every_pair_again():
    p = S.Pair("Y", "H", 1, (("tool", 300, 0, 0),))
    st = S.SeatState(epoch=1, holder=S.Slot("H", "ckH"), holder_since=0, pairs=(p,))
    e = ev(2, pairs={("X", "H"): (K.N_MIN, 5 * P), ("Y", "X"): (10, P)},
           live={"ckH", "ckX", "ckY"})
    d = S.decide(st, e, [C("X", "ckX", 1), C("Y", "ckY", 2)])
    assert d.state.holder.head == "X"
    assert {(q.challenger, q.holder, q.start) for q in d.state.pairs} == {("Y", "X", 2)}


def test_challengers_walk_in_first_commit_order_and_beat_the_seat_at_their_turn():
    st = held()
    live = {"ckH", "ckX", "ckY"}
    # Y beats H by much, X beats H by much, Y does not beat X: X (earlier) takes, Y cannot
    e = ev(1, pairs={("X", "H"): (K.N_MIN, 5 * P), ("Y", "H"): (K.N_MIN, 6 * P),
                     ("Y", "X"): (K.N_MIN, 0)}, live=live)
    d = S.decide(st, e, [C("Y", "ckY", 20), C("X", "ckX", 10)])
    assert d.state.holder.head == "X"
    assert d.evidence["order"] == ["X", "Y"]
    # later commit beats the new holder too: it takes from X inside the same walk
    e2 = ev(1, pairs={("X", "H"): (K.N_MIN, 5 * P), ("Y", "X"): (K.N_MIN, 2 * P)}, live=live)
    d2 = S.decide(st, e2, [C("Y", "ckY", 20), C("X", "ckX", 10)])
    assert d2.state.holder.head == "Y"
    assert [s.head for s in d2.state.history] == ["X", "H"]


# --- one slot per coldkey -----------------------------------------------------------------------


def test_self_replacement_does_not_fill_the_history():
    st = held("H", "ckA", history=[("P", "ckP")])
    e = ev(1, pairs={("H2", "H"): (K.N_MIN, 5 * P)}, live={"ckA", "ckP"})
    d = S.decide(st, e, [C("H2", "ckA")])
    assert d.event == S.EVENT_TAKE and d.state.holder == S.Slot("H2", "ckA")
    assert d.state.history == (S.Slot("P", "ckP"),)          # H is not pushed in
    # beating itself twice more never takes a second or third slot
    st2 = d.state
    for k, (old, new) in enumerate([("H2", "H3"), ("H3", "H4")], start=2):
        st2 = S.decide(st2, ev(k, pairs={(new, old): (K.N_MIN, 5 * P)}, live={"ckA", "ckP"}),
                       [C(new, "ckA")]).state
    assert [s.owner for s in (st2.holder, *st2.history)] == ["ckA", "ckP"]


def test_a_taker_removes_its_owners_older_history_slot():
    st = held("H", "ckH", history=[("A1", "ckA"), ("P", "ckP")])
    e = ev(1, pairs={("A2", "H"): (K.N_MIN, 5 * P)}, live={"ckH", "ckA", "ckP"})
    d = S.decide(st, e, [C("A2", "ckA")])
    assert d.state.holder == S.Slot("A2", "ckA")
    assert d.state.history == (S.Slot("H", "ckH"), S.Slot("P", "ckP"))
    with pytest.raises(ValueError):
        S.validate(S.SeatState(epoch=1, holder=S.Slot("A", "ck"), holder_since=1,
                               history=(S.Slot("B", "ck"),)))


# --- liveness, fill and pay -----------------------------------------------------------------------


def buf(head, *epochs):
    return S.PayBuffer(head, tuple(epochs))


def test_a_holder_whose_owner_did_not_serve_keeps_the_seat_unpaid():
    st = held("H", "ckH", pay=[buf("H", (0, 10, 10 * K.PAY_FLOOR_UNITS))])
    e = ev(1, bstar={"X": (K.N_MIN, 10 * P), "H": (10, 10 * P)}, live={"ckX"},
           examined={"X", "H"}, recipe={"H"})
    d = S.decide(st, e, [C("X", "ckX")])
    assert d.event == S.EVENT_HOLD and d.state.holder == S.Slot("H", "ckH")
    assert d.paid[0] is False                                 # its share burns this epoch
    # its owner serves again: paid again, nothing lost
    d2 = S.decide(d.state, ev(2, bstar={"H": (10, 10 * P)}, live={"ckH"}, recipe={"H"}), [])
    assert d2.state.holder.head == "H" and d2.paid[0] is True
    # a challenger still takes from an absent holder under the bound
    take = ev(1, pairs={("X", "H"): (K.N_MIN, 5 * P)}, live={"ckX"})
    assert S.decide(st, take, [C("X", "ckX")]).event == S.EVENT_TAKE


def test_an_empty_seat_is_filled_by_the_pay_test_on_one_epoch():
    """D11: mean(head - B*) >= +0.20 pt on the epoch fills an empty seat; no item minimum
    (B* is graded on every exam question, so n is the exam size)."""
    st = S.SeatState(epoch=0)
    below = ev(1, bstar={"X": (30, K.PAY_FLOOR_UNITS - 1)}, live={"ckX"})
    assert S.decide(st, below, [C("X", "ckX")]).event == S.EVENT_EMPTY
    at = ev(1, bstar={"X": (30, K.PAY_FLOOR_UNITS)}, live={"ckX"})
    d = S.decide(st, at, [C("X", "ckX")])
    assert d.event == S.EVENT_FILL and d.state.holder == S.Slot("X", "ckX")
    assert d.state.holder_since == 1
    dead = ev(1, bstar={"X": (30, 10 * P)}, live=set())
    assert S.decide(st, dead, [C("X", "ckX")]).event == S.EVENT_EMPTY
    none = ev(1, bstar={}, live={"ckX"}, examined={"X"})
    assert S.decide(st, none, [C("X", "ckX")]).event == S.EVENT_EMPTY


def test_an_empty_seat_keeps_no_evidence_between_epochs():
    st = S.SeatState(epoch=0)
    d1 = S.decide(st, ev(1, bstar={"X": (30, K.PAY_FLOOR_UNITS - 1)}, live={"ckX"}),
                  [C("X", "ckX")])
    assert d1.event == S.EVENT_EMPTY and d1.state.pairs == ()
    # each epoch is judged on its own items
    d2 = S.decide(d1.state, ev(2, bstar={"X": (5, K.PAY_FLOOR_UNITS)}, live={"ckX"}),
                  [C("X", "ckX")])
    assert d2.event == S.EVENT_FILL


def test_the_first_head_in_commit_order_that_passes_fills_and_later_ones_must_take():
    st = S.SeatState(epoch=0)
    e = ev(1, bstar={"X": (30, 2 * K.PAY_FLOOR_UNITS), "Y": (30, 9 * K.PAY_FLOOR_UNITS)},
           pairs={("Y", "X"): (10, 5 * P)}, live={"ckX", "ckY"})
    d = S.decide(st, e, [C("Y", "ckY", block=5), C("X", "ckX", block=2)])
    assert d.event == S.EVENT_FILL and d.state.holder.head == "X"    # Y: below N_MIN vs X


def test_only_a_head_with_a_valid_recipe_quote_takes_or_fills_a_seat():
    """D31: a head its miner's TD did not train cannot hold a seat."""
    fill = ev(1, bstar={"X": (30, 10 * P)}, live={"ckX"}, recipe=set())
    d = S.decide(S.SeatState(epoch=0), fill, [C("X", "ckX")])
    assert d.event == S.EVENT_EMPTY and d.state.holder is None
    assert "no valid recipe quote (D31)" in d.evidence["heads"]["X"]["reasons"]
    take = ev(1, pairs={("X", "H"): (K.N_MIN, 5 * P)}, live={"ckH", "ckX"}, recipe={"H"})
    d2 = S.decide(held(), take, [C("X", "ckX")])
    assert d2.event == S.EVENT_HOLD and d2.state.holder.head == "H"
    ok = ev(1, pairs={("X", "H"): (K.N_MIN, 5 * P)}, live={"ckH", "ckX"}, recipe={"H", "X"})
    assert S.decide(held(), ok, [C("X", "ckX")]).event == S.EVENT_TAKE


def test_a_slot_is_paid_only_in_an_epoch_its_head_was_examined():
    good = buf("H", (5, 500, 500 * 10 * K.PAY_FLOOR_UNITS))
    st = held(pay=[good], epoch=5)
    for k in range(6, 12):
        e = ev(k, pairs={("C", "H"): (600, 5 * P)}, live={"ckH", "ckC"}, recipe={"H", "C"},
               examined={"C"}, placed={"H", "C"})
        d = S.decide(st, e, [C("C", "ckC")])
        assert d.paid[0] is False
        assert "unpaid: not examined this epoch" in d.evidence["heads"]["H"]["reasons"]
        st = d.state
    assert st.holder.head == "H"                  # placed: it keeps the seat, unpaid


def test_a_holder_the_plan_cannot_place_leaves_the_seat_for_the_history():
    st = held("H", "ckH", history=[("P1", "ck1")], pay=[buf("H", (0, 10, 10 * P))])
    e = ev(1, bstar={"C": (30, 10 * P)}, live={"ckH", "ckC", "ck1"}, recipe={"C"},
           examined={"C"}, placed={"C", "P1"})
    d = S.decide(st, e, [C("C", "ckC")])
    assert d.event == S.EVENT_FILL and d.state.holder == S.Slot("C", "ckC")
    assert d.state.history == (S.Slot("H", "ckH"), S.Slot("P1", "ck1"))
    assert d.paid == (True, False, False)
    # nobody passes: the seat is empty and the old holder waits in the history
    e2 = ev(1, bstar={"C": (30, 0)}, live={"ckH", "ckC"}, recipe={"C"}, examined={"C"},
            placed={"C"})
    d2 = S.decide(held(), e2, [C("C", "ckC")])
    assert d2.event == S.EVENT_EMPTY and d2.state.history == (S.Slot("H", "ckH"),)


def test_pay_needs_owner_live_recipe_and_the_floor_over_min_k_4_epochs():
    st = held("H", "ckH", history=[("P1", "ck1"), ("P2", "ck2")],
              pay=[buf("H", (0, 10, 10 * K.PAY_FLOOR_UNITS))])
    e = ev(1, bstar={"H": (10, K.PAY_FLOOR_UNITS), "P1": (10, K.PAY_FLOOR_UNITS),
                     "P2": (10, K.PAY_FLOOR_UNITS - 1)},
           live={"ckH", "ck1", "ck2"}, recipe={"H", "P1", "P2"})
    d = S.decide(st, e, [])
    assert d.paid == (True, True, False)
    w = S.weights(d, lambda s: {"H": 1, "P1": 2, "P2": 3}[s.head], burn_uid=0)
    assert w == {0: Fraction(5, 100), 1: Fraction(85, 100), 2: Fraction(10, 100)}
    assert sum(w.values()) == 1                               # 100% of the miner emission
    # no recipe quote: unpaid
    e2 = ev(1, bstar={"H": (10, K.PAY_FLOOR_UNITS)}, live={"ckH"}, recipe=set())
    assert S.decide(held(), e2, []).paid[0] is False
    # owner not serving: unpaid
    e3 = ev(1, bstar={"P1": (10, K.PAY_FLOOR_UNITS)}, live={"ckH"}, recipe={"P1"})
    d3 = S.decide(held(history=[("P1", "ck1")]), e3, [])
    assert d3.paid[1] is False


def test_the_pay_buffer_keeps_the_last_four_examined_epochs():
    st = held(pay=[buf("H", (1, 10, 0), (2, 10, 0), (3, 10, 0), (4, 10, 0))], epoch=4)
    hi = 10 * K.PAY_FLOOR_UNITS
    d = S.decide(st, ev(5, bstar={"H": (10, hi)}, live={"ckH"}, recipe={"H"}), [])
    b = d.state.buffer("H")
    assert [x[0] for x in b.epochs] == [2, 3, 4, 5]
    # mean over 40 items: (0 + 0 + 0 + 10 * hi) / 40 = hi / 4 >= floor
    assert d.paid[0] is True
    # an epoch where the head was not examined does not count (or push out the old ones)
    d2 = S.decide(d.state, ev(6, live={"ckH"}, recipe={"H"}, examined=set()), [])
    assert d2.state.buffer("H").epochs == b.epochs
    # a young head is judged on the epochs it has (min(k, 4))
    young = S.decide(S.SeatState(epoch=0), ev(1, bstar={"X": (K.N_MIN, K.PAY_FLOOR_UNITS)},
                                             live={"ckX"}, recipe={"X"}), [C("X", "ckX")])
    assert young.event == S.EVENT_FILL and young.paid[0] is True


def test_a_change_of_bstar_does_not_wipe_the_buffers():
    st = held(pay=[buf("H", (1, 10, 30 * K.PAY_FLOOR_UNITS))], epoch=1)
    # this epoch's items are against a different B* (the spec's): they are added, not reset
    d = S.decide(st, ev(2, bstar={"H": (10, 0)}, live={"ckH"}, recipe={"H"}), [])
    assert d.state.buffer("H").epochs == ((1, 10, 30 * K.PAY_FLOOR_UNITS), (2, 10, 0))
    assert d.paid[0] is True


def test_an_empty_or_unpaid_seat_burns_everything():
    d = S.decide(S.SeatState(epoch=0), ev(1), [])
    assert d.event == S.EVENT_EMPTY
    assert S.weights(d, lambda s: 1, burn_uid=7) == {7: Fraction(1)}


def test_state_round_trips_canonically():
    st = S.SeatState(epoch=3, holder=S.Slot("H", "ckH"), holder_since=2,
                     history=(S.Slot("P", "ckP"),),
                     pairs=(S.Pair("X", "H", 2, (("chat", 2, 3, 5), ("tool", 1, -1, 1))),),
                     pay=(buf("H", (2, 4, 8)),))
    raw = S.canonical_json(st)
    assert S.from_json(raw) == st
    with pytest.raises(ValueError):
        S.from_json(raw.replace(b'"epoch":3', b'"epoch":3.0'))


# --- B* -----------------------------------------------------------------------------------------


def lab(y, c):
    return (y * K.Y_SCALE, c)


def test_bstar_best_mean_u_with_enough_labels_ties_to_the_cheaper():
    cov = S.Coverage()
    labels = {}
    for i in range(K.BSTAR_MIN_LABELS):
        labels[(f"q{i}", "a@high")] = lab(1, 1000)
        labels[(f"q{i}", "b@high")] = lab(1, 10)
        labels[(f"q{i}", "c@high")] = lab(1, 0)
    for i in range(K.BSTAR_MIN_LABELS - 1):
        labels[(f"r{i}", "d@high")] = lab(1, 0)              # too few labels
    cov = S.add_coverage(cov, 5, labels)
    # u floors each cell's cost term: b (10 nd) and c (0 nd) tie on u; c is cheaper
    assert S.bstar(cov, ["a@high", "b@high", "c@high", "d@high"], 5) == "c@high"
    assert S.bstar(cov, ["a@high", "b@high"], 5) == "b@high"
    assert S.bstar(cov, ["d@high"], 5) == ""
    # only menu entries count
    assert S.bstar(cov, ["zz@high"], 5) == ""


def test_bstar_window_is_forty_epochs():
    labels = {(f"q{i}", "a@high"): lab(1, 0) for i in range(K.BSTAR_MIN_LABELS)}
    cov = S.add_coverage(S.Coverage(), 1, labels)
    assert S.bstar(cov, ["a@high"], 1 + K.BSTAR_WINDOW_EPOCHS - 1) == "a@high"
    assert S.bstar(cov, ["a@high"], 1 + K.BSTAR_WINDOW_EPOCHS) == ""
    cov2 = S.add_coverage(cov, 1 + K.BSTAR_WINDOW_EPOCHS, {})
    assert cov2.epochs() == ()                                # epoch 1 fell out


def test_day_one_bstar_from_the_pinned_pilot_labels():
    rows = [[f"q{i}", e, K.Y_SCALE if e == "a@high" else 0, 100]
            for i in range(K.BSTAR_MIN_LABELS) for e in ("a@high", "b@high")]
    raw = json.dumps({"format": S.PILOT_FORMAT, "labels": rows},
                     separators=(",", ":")).encode()
    sha = hashlib.sha256(raw).hexdigest()
    pilot = S.parse_pilot_labels(raw, sha256=sha)
    cov = S.seeded_coverage(10, pilot)
    assert cov.epochs() == (9,)
    assert S.bstar(cov, ["a@high", "b@high"], 9) == "a@high"   # exists at the first epoch
    with pytest.raises(ValueError):
        S.parse_pilot_labels(raw, sha256="0" * 64)            # not the pinned file
    with pytest.raises(ValueError):
        S.parse_pilot_labels(raw)                             # nothing pinned yet
    assert S.seeded_coverage(10, {}) == S.Coverage()
