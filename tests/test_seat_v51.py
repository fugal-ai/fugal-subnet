"""Protocol v5.1's seat (fugal_subnet/seat_v5.py, SeatRules; the owner's
decisions of 2026-11-29): the seat follows the file, the holder's update
takes the seat at once with its proven predecessor kept as the fallback,
N_MIN_V5_1, and the tie key order. On the synthetic world
(fugal_subnet/attacks/seat_v5_world.py): every verdict set by construction."""
from __future__ import annotations

from fugal_subnet import seat_v5
from fugal_subnet.attacks.seat_v5_world import Head, World

S = seat_v5.SeatStateV5
V51 = seat_v5.RULES_V5_1


def reasons(d, head):
    return d.evidence["heads"][head.hash]["reasons"]


def test_v5_rules_are_the_default_and_v51_is_from_its_block():
    assert seat_v5.rules_for(10, None) is seat_v5.RULES_V5
    bpe = seat_v5_rules_bpe()
    assert seat_v5.rules_for(9, 10 * bpe) is seat_v5.RULES_V5
    assert seat_v5.rules_for(10, 10 * bpe) is seat_v5.RULES_V5_1
    assert seat_v5.N_MIN_V5_1 == 1000


def seat_v5_rules_bpe():
    from fugal_subnet import v5_rules
    return v5_rules.BLOCKS_PER_EPOCH


def test_an_offline_holder_keeps_the_seat_unpaid():
    w = World()
    h = w.add(Head("holder", "ck-h", 10, 0.88, standing=False, live=False))
    w.add(Head("weaker", "ck-c", 50, 0.80))
    v5 = w.decide(S(h.hash, 90, ()))
    assert v5.holder != h.hash                         # v5: it stops standing and leaves
    d = w.decide(S(h.hash, 90, ()), rules=V51)
    assert d.event == "burn" and d.holder == h.hash and d.holder_since == 90
    assert d.payable == ()                             # not live: its share burns
    uids, weights = seat_v5.weights(d, {}, burn_uid=0)
    assert uids == [0] and weights == [1.0]


def test_an_offline_holder_is_still_taken_by_a_better_router():
    w = World()
    h = w.add(Head("holder", "ck-h", 10, 0.80, standing=False, live=False))
    c = w.add(Head("challenger", "ck-c", 50, 0.93))
    d = w.decide(S(h.hash, 90, ()), rules=V51)
    assert d.event == "take" and d.holder == c.hash and d.history == (h.hash,)


def test_a_fresh_update_takes_the_seat_when_first_verified():
    w = World()
    h = w.add(Head("v1", "ck-h", 10, 0.85))
    u = w.add(Head("v2", "ck-h", 40, 0.88, questions=0))    # no items yet
    v5 = w.decide(S(h.hash, 90, ()))
    assert v5.holder == h.hash                         # v5: waits for N_MIN baseline items
    d = w.decide(S(h.hash, 90, ()), rules=V51)
    assert d.event == "upgrade" and d.holder == u.hash and d.holder_since == 90
    assert d.fallback == h.hash and d.state.fallback == h.hash
    assert h.hash not in d.history
    # unproven, it is paid through its proven fallback
    assert d.payable == (u.hash,)
    assert "paid_through_fallback" in d.evidence["heads"][u.hash]


def test_an_update_that_is_not_served_does_not_take_the_seat():
    w = World()
    h = w.add(Head("v1", "ck-h", 10, 0.85))
    u = w.add(Head("v2", "ck-h", 40, 0.88, questions=0, live=False))
    d = w.decide(S(h.hash, 90, ()), rules=V51)
    assert d.holder == h.hash
    assert "upgrade refused: not served this epoch" in reasons(d, u)


def test_a_worse_update_reverts_to_the_fallback_and_cannot_come_back():
    w = World()
    f = w.add(Head("proven", "ck-h", 10, 0.88))
    bad = w.add(Head("bad", "ck-h", 40, 0.74))
    d = w.decide(S(bad.hash, 90, (), f.hash), rules=V51)
    assert d.event == "revert" and d.holder == f.hash and d.holder_since == 90
    assert d.fallback is None and d.reverted == (bad.hash,)
    assert bad.hash not in d.history
    # next epoch: the reverted head is still its coldkey's newest, and refused
    d2 = w.decide(d.state, epoch=101, rules=V51)
    assert d2.holder == f.hash
    assert "upgrade refused: the seat reverted from it" in reasons(d2, bad)


def test_an_update_shown_worse_than_the_best_single_model_reverts():
    w = World(baseline_accuracy=0.80)
    f = w.add(Head("proven", "ck-h", 10, 0.90))
    bad = w.add(Head("bad", "ck-h", 40, 0.60))
    d = w.decide(S(bad.hash, 90, (), f.hash), rules=V51)
    assert d.event == "revert" and d.holder == f.hash and d.reverted == (bad.hash,)


def test_an_update_of_an_unproven_update_keeps_the_proven_fallback():
    w = World()
    f = w.add(Head("proven", "ck-h", 10, 0.86))
    u1 = w.add(Head("u1", "ck-h", 40, 0.87, questions=200))     # below N_MIN: unproven
    u2 = w.add(Head("u2", "ck-h", 60, 0.88, questions=0))
    d = w.decide(S(u1.hash, 90, (), f.hash), rules=V51)
    assert d.event == "upgrade" and d.holder == u2.hash and d.fallback == f.hash


def test_a_proven_update_drops_its_fallback():
    w = World()
    f = w.add(Head("proven", "ck-h", 10, 0.86))
    u = w.add(Head("u", "ck-h", 40, 0.88))                  # all questions: proven
    d = w.decide(S(u.hash, 90, (), f.hash), rules=V51)
    assert d.event == "hold" and d.holder == u.hash and d.fallback is None
    assert d.payable == (u.hash,)


def test_a_challenger_may_take_by_beating_the_fallback():
    # A holder that keeps updating has no items yet; the fallback has.
    w = World()
    f = w.add(Head("proven", "ck-h", 10, 0.82))
    u = w.add(Head("fresh", "ck-h", 40, 0.83, questions=0))
    c = w.add(Head("challenger", "ck-c", 30, 0.93))
    d = w.decide(S(u.hash, 90, (), f.hash), rules=V51)
    assert d.event == "take" and d.holder == c.hash and d.fallback is None
    assert "vs_fallback" in d.evidence["heads"][c.hash]
    assert d.history == (u.hash,)


def test_v51_decides_on_n_min_v5_1_paired_questions():
    w = World()
    h = w.add(Head("holder", "ck-h", 10, 0.80, questions=1500))
    c = w.add(Head("challenger", "ck-c", 50, 0.95, questions=1500))
    v5 = w.decide(S(h.hash, 90, ()))
    assert v5.holder == h.hash                         # 1,500 < N_MIN (2,000): nothing shown
    d = w.decide(S(h.hash, 90, ()), rules=V51)
    assert d.event == "take" and d.holder == c.hash
    assert d.evidence["constants"]["n_min"] == 1000


def test_same_block_heads_are_ordered_by_the_tie_key_not_the_hash():
    w = World()
    a, b = Head("a", "ck-a", 10, 0.88), Head("b", "ck-b", 10, 0.88)
    first_hash, second_hash = sorted((a, b), key=lambda h: h.hash)
    first_hash.tie, second_hash.tie = "f" * 64, "0" * 64
    w.add(first_hash)
    w.add(second_hash)
    # v5 orders by head hash; v5.1 by the tie key: the lower key fills
    assert w.decide(S()).holder == first_hash.hash
    assert w.decide(S(), rules=V51).holder == second_hash.hash


def test_v5_state_and_reveal_carry_no_v51_fields():
    st = S("a" * 64, 5, ("b" * 64,))
    assert st.to_reveal() == {"holder": "a" * 64, "holder_since": 5, "history": ["b" * 64]}
    st51 = S("a" * 64, 5, (), "c" * 64, ("d" * 64,))
    doc = st51.to_reveal()
    assert doc["fallback"] == "c" * 64 and doc["reverted"] == ["d" * 64]
    assert S.from_reveal(doc) == st51


def test_the_v51_seat_attack_cases_hold():
    from fugal_subnet.attacks import run_miner_attacks as suite

    for name, fn, _gain, _inv in suite.SEAT_V51_ATTACKS:
        held, detail = fn()
        assert held, f"{name}: {detail}"
