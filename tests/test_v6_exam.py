"""Protocol v6's exam: cells where picks differ plus B*, the dollar budget with each challenger
paying its own share, votes on distinct coldkeys, the coverage slice bounded by the ring's
total, and the items read from votes."""
from __future__ import annotations

import hashlib
import random
from fractions import Fraction

import numpy as np
import pytest

from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import exam as X
from fugal_subnet.v6 import items as I
from fugal_subnet.v6.head import EntryPrice


def exam_charges(spec: X.ExamSpec) -> dict[str, Fraction]:
    """What each paying owner's heads were charged on the spec (step 2's split, read back
    from the spec): a check that no owner passed its share."""
    holder = spec.holder
    owner = {h: o for h, o, _r in spec.contenders}
    out: dict[str, Fraction] = {}
    for i, (q, _n) in enumerate(spec.questions):
        act = [h for h, p in spec.picks.items() if len(p) > i]
        field_e = {spec.bstar} if spec.bstar else set()
        if holder in act:
            field_e.add(spec.picks[holder][i])
        for e in {spec.picks[h][i] for h in act} - field_e:
            ps = [h for h in act if h != holder and spec.picks[h][i] == e]
            for h in ps:
                out[owner[h]] = out.get(owner[h], Fraction(0)) + Fraction(
                    spec.votes * spec.cost[(q, e)], len(ps))
    return out


CHEAP = EntryPrice("lab/cheap@low", 100_000, 400_000, 1_000_000)
MID = EntryPrice("lab/mid@high", 1_000_000, 4_000_000, 1_000_000)
DEAR = EntryPrice("lab/dear@max", 5_000_000, 25_000_000, 1_000_000)
MENU = [CHEAP, DEAR, MID]
KEY = b"\x11" * 32


def ring(n, per_coldkey=1):
    return [(f"hk{i:03d}", f"ck{i // per_coldkey:03d}") for i in range(n)]


def questions(n, tokens=1000, prefix="q"):
    return [(f"{prefix}{i:04d}", tokens) for i in range(n)]


def con(head, owner, role, picks):
    return X.Contender(head=head, owner=owner, role=role, picks=tuple(picks))


def total_budget(r):
    return K.EXAM_BUDGET_ND_PER_HOTKEY * len(r)


# --- costs and cells ---------------------------------------------------------------------------


def test_cost_nd_is_the_pick_cost_rounded_up():
    assert X.cost_nd(1000, CHEAP) == 500_000
    assert X.cost_nd(1000, DEAR) == 30_000_000
    assert X.cost_nd(1, EntryPrice("a@low", 1, 0, 0)) == 1           # 0.001 nd -> 1


@pytest.mark.parametrize("picks,bstar,want", [
    (["a", "a"], "a", {"a"}),
    (["a", "a"], "b", {"a", "b"}),
    (["a", "c"], "b", {"a", "b", "c"}),
    (["a", "c"], "", {"a", "c"}),
    (["a", "a"], "", set()),
    ([], "b", {"b"}),
])
def test_needed_cells(picks, bstar, want):
    assert X.needed_cells(picks, bstar) == want


def test_cells_only_where_picks_differ_plus_bstar_on_every_question():
    r = ring(6)
    qs = questions(4)
    h = con("H", "ck000", X.ROLE_HOLDER, [MID.id, MID.id, CHEAP.id, MID.id])
    c = con("C", "ck001", X.ROLE_CHALLENGER, [MID.id, DEAR.id, CHEAP.id, CHEAP.id])
    s = X.build_spec(1, KEY, MENU, qs, [h, c], CHEAP.id, r)
    assert len(s.questions) == 4
    assert set(s.cells) == {("q0000", CHEAP.id), ("q0000", MID.id),
                            ("q0001", CHEAP.id), ("q0001", MID.id), ("q0001", DEAR.id),
                            ("q0002", CHEAP.id),
                            ("q0003", CHEAP.id), ("q0003", MID.id)}


def test_every_cell_gets_one_vote_within_caps():
    r = ring(12, per_coldkey=2)              # 6 coldkeys, 2 hotkeys each
    qs = questions(60)
    rnd = random.Random(3)
    heads = [con(f"C{i}", f"ck00{i}", X.ROLE_CHALLENGER,
                 [rnd.choice(MENU).id for _ in qs]) for i in range(3)]
    s = X.build_spec(1, KEY, MENU, qs, heads, CHEAP.id, r)
    ck = dict(s.ring)
    spend, calls = {}, {}
    for cell in s.cells:
        hks = s.assignment[cell]
        assert len(hks) == K.VOTES == s.votes
        assert len({ck[h] for h in hks}) == K.VOTES
        for h in hks:
            spend[h] = spend.get(h, 0) + s.cost[cell]
            calls[h] = calls.get(h, 0) + 1
    assert max(spend.values()) <= K.EXAM_BUDGET_ND_PER_HOTKEY
    assert max(calls.values()) <= K.EXAM_MAX_CALLS_PER_HOTKEY


def test_votes_come_first_from_coldkeys_with_no_head_in_the_exam():
    r = ring(10)
    qs = questions(5)
    h = con("H", "ck000", X.ROLE_HOLDER, [MID.id] * 5)
    c = con("C", "ck001", X.ROLE_CHALLENGER, [DEAR.id] * 5)
    s = X.build_spec(1, KEY, MENU, qs, [h, c], CHEAP.id, r)
    ck = dict(s.ring)
    for cell in s.cells:
        assert not {ck[x] for x in s.assignment[cell]} & {"ck000", "ck001"}


def test_a_small_ring_never_bills_a_vote_its_comparisons_would_throw_away():
    # D32: with no coldkey outside the exam, the holder's cell and B*'s may be voted by the
    # challenger's coldkey, but the challenger's own cell has no voter (its picker and the
    # holder's owner never vote on it): no paid vote, the challenger stops, and the holder
    # alone is examined against B*
    r = ring(2)
    h = con("H", "ck000", X.ROLE_HOLDER, [MID.id] * 3)
    c = con("C", "ck001", X.ROLE_CHALLENGER, [DEAR.id] * 3)
    s = X.build_spec(1, KEY, MENU, questions(3), [h, c], CHEAP.id, r)
    ck = dict(s.ring)
    assert len(s.questions) == 3 and s.picks["C"] == () and len(s.picks["H"]) == 3
    assert all(e != DEAR.id for _q, e in s.cells)
    for (q, e), (hk,) in s.assignment.items():
        assert ck[hk] == "ck001" and e in (MID.id, CHEAP.id)
    # the holder's owner is never the voter on any cell of a question the holder is in
    s3 = X.build_spec(1, KEY, MENU, questions(3), [h, c], CHEAP.id, ring(3))
    assert all(dict(s3.ring)[v[0]] == "ck002" for v in s3.assignment.values())


def test_a_cell_only_its_pickers_coldkey_could_vote_on_gets_no_vote():
    # one coldkey, the challenger's own: it may vote B*'s cell, never its own pick's, so the
    # challenger's cell has no voter and the head stops
    s = X.build_spec(1, KEY, MENU, questions(2), [con("C", "ck0", X.ROLE_CHALLENGER,
                                                      [DEAR.id] * 2)], CHEAP.id,
                     ring(4, per_coldkey=2))
    assert s.votes == 1 and s.questions == () and s.cells == ()


def test_one_vote_per_cell_never_from_a_picker_of_the_entry():
    rnd = random.Random(11)
    qs = questions(120)
    heads = [con("H", "ck000", X.ROLE_HOLDER, [rnd.choice(MENU).id for _ in qs])]
    heads += [con(f"C{i}", f"ck00{i + 1}", X.ROLE_CHALLENGER, [rnd.choice(MENU).id for _ in qs])
              for i in range(3)]
    for n_hk in (4, 6, 9):                   # no neutral coldkey; then some
        s = X.build_spec(1, KEY, MENU, qs, heads, CHEAP.id, ring(n_hk))
        assert s.votes == K.VOTES == 1 and s.questions
        ck = dict(s.ring)
        owners = {h: o for h, o, _r in s.contenders}
        neutral = set(ck.values()) - set(owners.values())
        for (q, e), hks in s.assignment.items():
            assert len(hks) == 1
            i = [x for x, _n in s.questions].index(q)
            pickers = {owners[h] for h, p in s.picks.items() if len(p) > i and p[i] == e}
            assert ck[hks[0]] not in pickers and ck[hks[0]] != "ck000"   # nor the holder's
            if neutral and q == s.questions[0][0]:
                assert ck[hks[0]] in neutral         # a coldkey with no head in the exam first


# --- the spec ---------------------------------------------------------------------------------


def _spec(seed=0, n_q=80, n_hk=10):
    rnd = random.Random(seed)
    qs = [(f"q{i:04d}", rnd.randrange(50, 60_000)) for i in range(n_q)]
    cov = [(f"c{i:04d}", rnd.randrange(50, 20_000)) for i in range(20)]
    heads = [con("H", "ck000", X.ROLE_HOLDER, [rnd.choice(MENU).id for _ in qs]),
             con("P1", "ck001", X.ROLE_HISTORY, [rnd.choice(MENU).id for _ in qs])]
    heads += [con(f"C{i}", f"ck00{i % 4 + 1}", X.ROLE_CHALLENGER,
                  [rnd.choice(MENU).id for _ in qs]) for i in range(4)]
    return X.build_spec(9, KEY, MENU, qs, heads, MID.id, ring(n_hk), cov)


def test_the_spec_is_deterministic_and_canonical():
    a, b = _spec(), _spec()
    assert a.to_json() == b.to_json() and a.spec_hash() == b.spec_hash()
    back = X.ExamSpec.from_json(a.to_json())
    assert back.to_json() == a.to_json()
    with pytest.raises(ValueError):
        X.ExamSpec.from_json(a.to_json().replace('"epoch":9', '"epoch": 9'))
    assert _spec(seed=1).spec_hash() != a.spec_hash()


def test_contender_order_does_not_change_the_spec():
    rnd = random.Random(5)
    qs = questions(30)
    heads = [con(f"C{i}", f"ck{i}", X.ROLE_CHALLENGER, [rnd.choice(MENU).id for _ in qs])
             for i in range(5)]
    a = X.build_spec(1, KEY, MENU, qs, heads, CHEAP.id, ring(8))
    b = X.build_spec(1, KEY, MENU, qs, list(reversed(heads)), CHEAP.id, list(reversed(ring(8))))
    assert a.to_json() == b.to_json()


def test_a_head_with_no_menu_row_is_not_a_contender_and_off_menu_picks_are_refused():
    qs = questions(3)
    s = X.build_spec(1, KEY, MENU, qs, [con("N", "ck1", X.ROLE_CHALLENGER, ["", "", ""]),
                                        con("C", "ck2", X.ROLE_CHALLENGER, [DEAR.id] * 3)],
                     CHEAP.id, ring(5))
    assert set(s.picks) == {"C"}
    with pytest.raises(ValueError, match="off the menu"):
        X.build_spec(1, KEY, MENU, qs, [con("C", "ck2", X.ROLE_CHALLENGER, ["zz@low"] * 3)],
                     CHEAP.id, ring(5))
    with pytest.raises(ValueError):
        X.build_spec(1, KEY, MENU, qs, [], "zz@low", ring(5))


def test_the_exam_ends_when_no_contender_is_left_and_has_no_question_ceiling():
    assert X.build_spec(1, KEY, MENU, questions(50), [], CHEAP.id, ring(5)).questions == ()
    # no ceiling but the budget and the calls: a long cheap exam runs to the last candidate
    n = 2000
    s = X.build_spec(1, KEY, MENU, questions(n, tokens=10),
                     [con("C", "ck001", X.ROLE_CHALLENGER, [MID.id] * n)], CHEAP.id, ring(40))
    assert len(s.questions) == n


def test_the_call_ceiling_bounds_the_exam():
    n = 400
    s = X.build_spec(1, KEY, MENU, questions(n, tokens=10),
                     [con("C", "ck001", X.ROLE_CHALLENGER, [MID.id] * n)], CHEAP.id, ring(3),
                     calls_per_hotkey=50)
    # two cells of one vote a question; the challenger's own coldkey never votes on its
    # pick, so its cell runs out when the other two hotkeys' 50 calls are spent: 50 questions
    assert len(s.questions) == 50


# --- the budget: each challenger pays its own share ----------------------------------------------


def _field(n):
    rnd = random.Random(1)
    honest = [rnd.choice([CHEAP.id, MID.id]) for _ in range(n)]
    return honest


def test_a_dear_head_spends_only_its_own_share_and_the_rest_continue():
    r = ring(10)
    n = 200
    qs = questions(n)
    holder = con("H", "ck000", X.ROLE_HOLDER, [MID.id] * n)
    honest = con("C1", "ck001", X.ROLE_CHALLENGER, _field(n))
    base = X.build_spec(1, KEY, MENU, qs, [holder, honest], CHEAP.id, r)
    assert len(base.questions) == n
    dear = con("G", "ck002", X.ROLE_CHALLENGER, [DEAR.id] * n)
    s = X.build_spec(1, KEY, MENU, qs, [holder, honest, dear], CHEAP.id, r)
    assert len(s.questions) == n                          # the exam is not cut short
    assert len(s.picks["H"]) == n and len(s.picks["C1"]) == n
    assert s.picks["C1"] == base.picks["C1"]              # the honest comparison is untouched
    assert 0 < len(s.picks["G"]) < n
    charges = exam_charges(s)
    share = Fraction(total_budget(r), 2)                  # K = 2 paying owners
    assert charges["ck002"] <= share
    # it stopped where one more question would have passed its share
    nxt = Fraction(K.VOTES * X.cost_nd(1000, DEAR))
    assert charges["ck002"] + nxt > share
    assert "ck001" not in charges                         # its cells were all the field's


def test_heads_picking_the_same_dear_entry_split_it_and_spend_only_their_shares():
    r = ring(13)
    n = 300
    qs = questions(n)
    holder = con("H", "ck000", X.ROLE_HOLDER, [MID.id] * n)
    honest = con("C1", "ck001", X.ROLE_CHALLENGER, _field(n))
    same = [con(f"S{i}", f"ck01{i}", X.ROLE_CHALLENGER, [DEAR.id] * n) for i in range(3)]
    s = X.build_spec(1, KEY, MENU, qs, [holder, honest] + same, CHEAP.id, r)
    charges = exam_charges(s)
    k_total = 4
    for i in range(3):
        assert charges[f"ck01{i}"] <= Fraction(total_budget(r), k_total)
    assert sum(charges[f"ck01{i}"] for i in range(3)) <= Fraction(3 * total_budget(r), k_total)
    # the honest challenger and the holder are examined on every question the exam holds
    assert len(s.picks["C1"]) == len(s.questions) == len(s.picks["H"])
    # a shared cell is split: each of the three is charged a third of it per question
    t = len(s.picks["S0"])
    assert charges["ck010"] == Fraction(K.VOTES * X.cost_nd(1000, DEAR) * t, 3)


def test_no_owner_passes_its_share_on_random_fields():
    for seed in range(6):
        rnd = random.Random(seed)
        n = 150
        qs = [(f"q{i}", rnd.randrange(100, 90_000)) for i in range(n)]
        heads = [con("H", "ckH", X.ROLE_HOLDER, [rnd.choice(MENU).id for _ in qs])]
        heads += [con(f"C{i}", f"ck{i % 3}", X.ROLE_CHALLENGER,
                      [rnd.choice(MENU).id for _ in qs]) for i in range(5)]
        heads += [con("P", "ck9", X.ROLE_HISTORY, [rnd.choice(MENU).id for _ in qs])]
        r = [(f"hk{i}", f"ck{i}") for i in range(rnd.randrange(4, 15))]
        s = X.build_spec(1, KEY, MENU, qs, heads, rnd.choice(MENU).id, r)
        shares = X._shares(heads, total_budget(r), frozenset(c for _h, c in r))
        for o, c in exam_charges(s).items():
            assert c <= shares[o], (seed, o)


def test_shares_are_one_per_serving_owner_however_many_heads_it_commits():
    heads = [con("H", "ckH", X.ROLE_HOLDER, []), con("A1", "ckA", X.ROLE_CHALLENGER, []),
             con("A2", "ckA", X.ROLE_CHALLENGER, []), con("B1", "ckB", X.ROLE_CHALLENGER, []),
             con("PA", "ckA", X.ROLE_HISTORY, []), con("PC", "ckC", X.ROLE_HISTORY, []),
             con("D1", "ckD", X.ROLE_CHALLENGER, [])]
    # ckD serves no hotkey: it holds nothing; ckA's three heads hold one share between them
    sh = X._shares(heads, 3000, frozenset({"ckH", "ckA", "ckB", "ckC"}))
    assert sh == {"ckA": 1000, "ckB": 1000, "ckC": 1000, "ckD": 0}


def test_free_copies_and_unserved_owners_do_not_shrink_an_honest_challengers_share():
    cheap = EntryPrice("lab/cheap@high", 40_000, 160_000, 200_000)
    dear = EntryPrice("lab/dear@high", 3_000_000, 15_000_000, 2_000_000)
    qs = [(f"{i:064x}", 2_000) for i in range(400)]
    r = [(f"hk{i}", f"ck{i}") for i in range(6)]
    holder = con("h" * 64, "ck0", X.ROLE_HOLDER, [cheap.id] * len(qs))
    honest = con("c" * 64, "ck5", X.ROLE_CHALLENGER, [dear.id] * len(qs))

    def examined(extra):
        spec = X.build_spec(1, KEY, [cheap, dear], qs, [holder, honest] + extra, cheap.id, r)
        return len(spec.picks[honest.head])
    alone = examined([])
    # nine heads of one serving owner that copy the holder's picks: one share, not nine
    same_owner = [con(f"{j:064x}", "ck0", X.ROLE_CHALLENGER, holder.picks) for j in range(9)]
    assert examined(same_owner) * 2 >= alone
    # heads whose owners serve no hotkey hold no share at all
    unserved = [con(f"{j:064x}", f"ckx{j}", X.ROLE_CHALLENGER, holder.picks) for j in range(9)]
    assert examined(unserved) == alone


def test_a_history_heads_cells_count_against_its_owners_share():
    r = ring(10) + [("hkA", "ckA"), ("hkB", "ckB")]
    n = 200
    qs = questions(n)
    holder = con("H", "ck000", X.ROLE_HOLDER, [MID.id] * n)
    chal = con("A", "ckA", X.ROLE_CHALLENGER, [DEAR.id] * n)
    hist = con("PA", "ckA", X.ROLE_HISTORY, [DEAR.id] * n)
    other = con("B", "ckB", X.ROLE_CHALLENGER, [CHEAP.id] * n)
    s = X.build_spec(1, KEY, MENU, qs, [holder, chal, hist, other], CHEAP.id, r)
    assert len(s.picks["A"]) == len(s.picks["PA"]) < n
    assert exam_charges(s)["ckA"] <= Fraction(total_budget(r), 2)


def test_a_challengers_cell_that_cannot_be_voted_stops_only_its_pickers():
    r = ring(30)
    n = 10
    holder = con("H", "ck000", X.ROLE_HOLDER, [MID.id] * n)
    dear = con("G", "ck001", X.ROLE_CHALLENGER, [MID.id] * 3 + [DEAR.id] * (n - 3))
    other = con("C", "ck002", X.ROLE_CHALLENGER, [CHEAP.id] * n)
    cap = X.cost_nd(1000, DEAR) - 1                        # no hotkey can pay for one DEAR call
    s = X.build_spec(1, KEY, MENU, questions(n), [holder, dear, other], CHEAP.id, r,
                     spend_cap_nd=cap * 100)
    s2 = X.build_spec(1, KEY, MENU, questions(n), [holder, dear, other], CHEAP.id, r,
                      spend_cap_nd=cap)
    assert len(s.picks["G"]) == n
    assert len(s2.picks["G"]) == 3 and len(s2.picks["C"]) == n == len(s2.questions)


def test_a_field_cell_that_cannot_be_voted_ends_the_exam():
    n = 10
    holder = con("H", "ck000", X.ROLE_HOLDER, [MID.id] * 4 + [DEAR.id] * (n - 4))
    c = con("C", "ck001", X.ROLE_CHALLENGER, [CHEAP.id] * n)
    s = X.build_spec(1, KEY, MENU, questions(n), [holder, c], CHEAP.id, ring(6),
                     spend_cap_nd=X.cost_nd(1000, DEAR) - 1)
    assert len(s.questions) == 4


def test_holder_and_bstar_cells_are_the_fields():
    n = 50
    holder = con("H", "ck000", X.ROLE_HOLDER, [DEAR.id] * n)
    c = con("C", "ck001", X.ROLE_CHALLENGER, [DEAR.id] * 25 + [CHEAP.id] * 25)
    s = X.build_spec(1, KEY, MENU, questions(n), [holder, c], CHEAP.id, ring(8))
    assert exam_charges(s) == {}


# --- coverage --------------------------------------------------------------------------------


def test_coverage_puts_every_entry_on_the_same_questions():
    s = X.build_spec(1, KEY, MENU, [], [], CHEAP.id, ring(8), questions(30, prefix="c"))
    assert len(s.coverage_questions) == 30
    cells = {(q, e) for q, e, _h in s.coverage}
    assert cells == {(q, e.id) for q, _n in s.coverage_questions for e in MENU}


def test_one_dear_coverage_cell_does_not_empty_the_slice():
    r = ring(10)
    dear_q = [("c-long", 90_000)]                          # one DEAR call ~ $0.475 > $0.15
    assert X.cost_nd(90_000, DEAR) > K.COVERAGE_BUDGET_ND_PER_HOTKEY
    qs, where, cost = X.place_coverage(KEY, dear_q + questions(5, prefix="c"), MENU, r)
    assert qs[0] == ("c-long", 90_000) and len(qs) == 6
    spend = {}
    for cell, h in where.items():
        spend[h] = spend.get(h, 0) + cost[cell]
    assert sum(spend.values()) <= K.COVERAGE_BUDGET_ND_PER_HOTKEY * len(r)


def test_coverage_is_bounded_by_the_rings_total_and_balanced():
    r = ring(10)
    rnd = random.Random(2)
    cands = [(f"c{i}", rnd.randrange(100, 99_000)) for i in range(200)]
    qs, where, cost = X.place_coverage(KEY, cands, MENU, r)
    total = sum(cost.values())
    assert total <= K.COVERAGE_BUDGET_ND_PER_HOTKEY * len(r)
    nxt = cands[len(qs)]
    assert total + sum(X.cost_nd(nxt[1], e) for e in MENU) > K.COVERAGE_BUDGET_ND_PER_HOTKEY * len(r)
    spend = dict.fromkeys((h for h, _c in r), 0)
    for cell, h in where.items():
        spend[h] += cost[cell]
    assert max(spend.values()) - min(spend.values()) <= max(cost.values())
    assert qs == tuple(cands[:len(qs)])


def test_coverage_respects_each_hotkeys_calls():
    qs, where, _c = X.place_coverage(KEY, questions(100, tokens=10, prefix="c"), MENU, ring(4),
                                     calls_per_hotkey=7)
    assert len(qs) == (4 * 7) // len(MENU)
    calls = {}
    for _cell, h in where.items():
        calls[h] = calls.get(h, 0) + 1
    assert max(calls.values()) <= 7


# --- votes and items -------------------------------------------------------------------------


def _votes(spec, label, cost=lambda q, e: 1000):
    out = []
    ck = dict(spec.ring)
    for (q, e), hks in spec.assignment.items():
        for h in hks:
            out.append(X.Vote(spec.epoch, q, e, h, ck[h], label(q, e, h), cost(q, e)))
    return out


def test_items_are_antisymmetric_and_zero_on_equal_picks():
    s = _spec()
    rnd = random.Random(7)
    votes = _votes(s, lambda q, e, h: rnd.choice([0, K.Y_SCALE]), lambda q, e: rnd.randrange(10**7))
    idx = X.index_votes(s, votes)
    for x, y in (("C0", "H"), ("C1", "C2"), ("P1", "H")):
        a = X.pair_items(s, votes, x, y, index=idx)
        b = X.pair_items(s, votes, y, x, index=idx)
        assert a == [-v for v in b]
    px, ph = s.picks["C0"], s.picks["H"]
    zeros = sum(1 for i in range(min(len(px), len(ph))) if px[i] == ph[i])
    assert X.pair_items(s, votes, "C0", "H").count(0) >= zeros


def test_the_compared_operators_votes_never_count():
    r = ring(3)
    h = con("H", "ck000", X.ROLE_HOLDER, [MID.id])
    c = con("C", "ck001", X.ROLE_CHALLENGER, [DEAR.id])
    s = X.build_spec(1, KEY, MENU, questions(1), [h, c], CHEAP.id, r)
    # the holder's and challenger's operators vote that their own picks are right; the
    # third operator votes both wrong at the same cost: only its votes decide
    def label(q, e, hk):
        return K.Y_SCALE if hk in ("hk000", "hk001") else 0
    votes = _votes(s, label)
    assert X.pair_items(s, votes, "C", "H") == [I.item_of_cells(0, 1000, 0, 1000)] == [0]
    assert X.bstar_items(s, votes, "C") == [0]


def test_cell_label_medians():
    def v(y, c, ck):
        return X.Vote(1, "q", "e", "h" + ck, ck, y, c)
    three = [v(0, 30, "a"), v(K.Y_SCALE, 10, "b"), v(K.Y_SCALE, 20, "c")]
    assert X.cell_label(three, frozenset()) == (K.Y_SCALE, 20)
    assert X.cell_label(three, frozenset({"c"})) == (0, 30)       # even: lower label, upper cost
    assert X.cell_label(three, frozenset({"a", "b", "c"})) is None
    with pytest.raises(ValueError):
        X.cell_label([v(5, 1, "a")], frozenset())


def test_only_assigned_answered_single_votes_count():
    r = ring(5)
    c = con("C", "ck001", X.ROLE_CHALLENGER, [DEAR.id] * 4)
    s = X.build_spec(1, KEY, MENU, questions(4), [c], CHEAP.id, r)
    ck = dict(s.ring)
    cells = [(f"q{i:04d}", DEAR.id) for i in range(4)]
    hk = [s.assignment[cell][0] for cell in cells]
    outsider = next(h for h, _c in s.ring if h != hk[3])
    votes = [X.Vote(1, *cells[0], hk[0], ck[hk[0]], K.Y_SCALE, 5),           # counts
             X.Vote(1, *cells[1], hk[1], ck[hk[1]], 0, 5, failed=True),        # no answer
             X.Vote(1, *cells[2], hk[2], ck[hk[2]], 0, 5),                     # two votes of
             X.Vote(1, *cells[2], hk[2], ck[hk[2]], 0, 5),                     # one hotkey
             X.Vote(1, *cells[3], outsider, ck[outsider], 0, 5),               # not assigned
             X.Vote(2, *cells[3], hk[3], ck[hk[3]], 0, 5)]                     # another epoch
    idx = X.index_votes(s, votes)
    assert {cell: [v.hotkey for v in vs] for cell, vs in idx.items()} == {cells[0]: [hk[0]]}


def test_a_vote_from_a_compared_coldkey_gives_no_item():
    # two operators and nobody else: the holder's pick is voted by the challenger's coldkey,
    # so the challenger-vs-holder comparison has no item; a third coldkey restores it
    h = con("H", "ck000", X.ROLE_HOLDER, [MID.id])
    c = con("C", "ck001", X.ROLE_CHALLENGER, [DEAR.id])
    for n, want in ((2, 0), (3, 1)):
        s = X.build_spec(1, KEY, MENU, questions(1), [h, c], CHEAP.id, ring(n))
        votes = _votes(s, lambda q, e, hk: K.Y_SCALE)
        assert len(X.pair_items(s, votes, "C", "H")) == want


def test_a_question_without_usable_votes_gives_no_item():
    r = ring(5)
    h = con("H", "ck000", X.ROLE_HOLDER, [MID.id] * 2)
    c = con("C", "ck001", X.ROLE_CHALLENGER, [DEAR.id] * 2)
    s = X.build_spec(1, KEY, MENU, questions(2), [h, c], CHEAP.id, r)
    votes = [v for v in _votes(s, lambda q, e, hk: K.Y_SCALE) if v.qid == "q0000"]
    assert len(X.pair_items(s, votes, "C", "H")) == 1


def test_items_use_the_integer_utility():
    r = ring(4)
    h = con("H", "ck000", X.ROLE_HOLDER, [MID.id])
    c = con("C", "ck001", X.ROLE_CHALLENGER, [DEAR.id])
    s = X.build_spec(1, KEY, MENU, questions(1), [h, c], CHEAP.id, r)
    votes = _votes(s, lambda q, e, hk: K.Y_SCALE if e == DEAR.id else 0,
                   lambda q, e: 123_456_789 if e == DEAR.id else 7)
    assert X.pair_items(s, votes, "C", "H") == [I.cell_u(K.Y_SCALE, 123_456_789) - I.cell_u(0, 7)]


def test_items_stop_at_the_shorter_prefix():
    r = ring(10)
    n = 200
    holder = con("H", "ck000", X.ROLE_HOLDER, [MID.id] * n)
    honest = con("C1", "ck001", X.ROLE_CHALLENGER, _field(n))
    dear = con("G", "ck002", X.ROLE_CHALLENGER, [DEAR.id] * n)
    s = X.build_spec(1, KEY, MENU, questions(n), [holder, honest, dear], CHEAP.id, r)
    votes = _votes(s, lambda q, e, hk: K.Y_SCALE)
    assert len(X.pair_items(s, votes, "G", "H")) == len(s.picks["G"]) < n
    assert len(X.pair_items(s, votes, "G", "C1")) == len(s.picks["G"])
    assert len(X.bstar_items(s, votes, "H")) == len(X.pair_items(s, votes, "C1", "H")) == n


def test_coverage_labels_read_the_one_assigned_vote():
    s = X.build_spec(3, KEY, MENU, [], [], CHEAP.id, ring(4), questions(2, prefix="c"))
    ck = dict(s.ring)
    votes = [X.Vote(3, q, e, h, ck[h], K.Y_SCALE, 9) for q, e, h in s.coverage]
    q, e, h = s.coverage[0]
    votes.append(X.Vote(3, q, e, "hk-other", "x", 0, 1))
    labels = X.coverage_labels(s, votes)
    assert len(labels) == len(s.coverage) and labels[(q, e)] == (K.Y_SCALE, 9)


def test_holder_pick_counts():
    s = _spec()
    got = X.holder_pick_counts([s, s])
    assert sum(got.values()) == 2 * len(s.picks["H"])
    assert X.holder_pick_counts([]) == {}


def test_assigned_cells_list_a_hotkeys_work():
    s = _spec()
    for h, _c in s.ring:
        exam, cov = X.assigned_cells(s, h)
        assert all(h in s.assignment[c] for c in exam)
        assert all((q, e, h) in s.coverage for q, e in cov)


def _epoch_inputs(n_rows, seed=0):
    rnd = random.Random(seed)
    rows = [(f"r{i:05d}", rnd.randrange(100, 40_000)) for i in range(n_rows)]

    def picks(rows, j):
        # a head's pick depends on the question alone, as a real head's does
        return tuple(MENU[hashlib.sha256(f"{q}:{j}".encode()).digest()[0] % 3].id if j
                     else MID.id for q, _n in rows)
    return rows, picks


def _contenders(rows, picks):
    return [con("H", "ck000", X.ROLE_HOLDER, picks(rows, 0))] + [
        con(f"C{j}", f"ck00{j}", X.ROLE_CHALLENGER, picks(rows, j)) for j in (1, 2, 3)]


def test_the_root_releases_the_prefix_the_epoch_uses_and_followers_agree():
    from fugal_subnet.v6.batch import draw_size
    r = ring(6)
    n = draw_size(len(r), len(MENU))
    rows, picks = _epoch_inputs(n)
    root = X.build_epoch(4, KEY, MENU, rows, _contenders(rows, picks), CHEAP.id, r)
    assert not root.starved and root.needed < n
    rel = rows[:root.needed]
    follower = X.build_epoch(4, KEY, MENU, rel, _contenders(rel, picks), CHEAP.id, r)
    assert follower.spec.spec_hash() == root.spec.spec_hash()
    assert X.release_ok(follower, len(rel), available=10**6) is None
    used = {q for q, _n in root.spec.questions} | {q for q, _n in root.spec.coverage_questions}
    assert used <= {q for q, _n in rel} and len(rel) - len(used) <= 2


def test_a_release_with_rows_withheld_or_added_is_refused():
    from fugal_subnet.v6.batch import draw_size
    r = ring(6)
    rows, picks = _epoch_inputs(draw_size(len(r), len(MENU)))
    root = X.build_epoch(4, KEY, MENU, rows, _contenders(rows, picks), CHEAP.id, r)
    short = rows[:root.needed - 1]
    f = X.build_epoch(4, KEY, MENU, short, _contenders(short, picks), CHEAP.id, r)
    assert X.release_ok(f, len(short), available=10**6) is not None
    # unless the batch had no more rows to give
    assert X.release_ok(f, len(short), available=len(short)) is None
    long = rows[:root.needed + 1]
    f = X.build_epoch(4, KEY, MENU, long, _contenders(long, picks), CHEAP.id, r)
    assert X.release_ok(f, len(long), available=10**6) is not None


def test_a_coverage_row_over_the_whole_budget_is_skipped_not_the_slice():
    r = ring(4)
    rows = [("big", 99_000)] + [(f"r{i}", 50) for i in range(40)]
    budget = sum(X.cost_nd(99_000, e) for e in MENU) - 1
    ep = X.build_epoch(1, KEY, MENU, rows, [con("C", "ck001", X.ROLE_CHALLENGER,
                                                [DEAR.id] * len(rows))], CHEAP.id, r,
                       coverage_budget_nd=budget)
    cov = [q for q, _n in ep.spec.coverage_questions]
    assert cov and cov[0] == "r0" and "big" not in cov
    assert "big" not in {q for q, _n in ep.spec.questions}
    assert X.place_coverage(KEY, rows[:3], MENU, r, budget_nd=budget)[0] == tuple(rows[1:3])


def test_the_row_that_ends_the_coverage_slice_is_asked_of_no_one():
    r = ring(4)
    small = sum(X.cost_nd(50, e) for e in MENU)
    rows = [("r0", 50), ("mid", 5_000)] + [(f"r{i}", 50) for i in range(1, 40)]
    # r0 fits, "mid" fits an empty budget but not what r0 left: it ends the slice
    budget = max(small, sum(X.cost_nd(5_000, e) for e in MENU)) + small - 1
    ep = X.build_epoch(1, KEY, MENU, rows, [con("C", "ck001", X.ROLE_CHALLENGER,
                                                [DEAR.id] * len(rows))], CHEAP.id, r,
                       coverage_budget_nd=budget)
    assert ep.spec.coverage_questions == (("r0", 50),)
    assert ep.spec.questions[0] == ("r1", 50)
    assert "mid" not in {q for q, _n in ep.spec.questions}


def test_epoch_sizes_follow_the_call_ceiling():
    from fugal_subnet.v6.batch import draw_size, release_sizes
    cov, exam = release_sizes(4, 24)
    assert draw_size(4, 24) == cov + 1 + exam
    assert draw_size(0, 24) == 0


# --- with real heads --------------------------------------------------------------------------


def test_picks_from_v6_heads_feed_the_exam():
    from fugal_subnet.v6 import head as H
    rnd = np.random.default_rng(0)
    n = 40
    Xin = rnd.standard_normal((n, K.D_IN)).astype(np.float32)
    Xin /= np.linalg.norm(Xin, axis=1, keepdims=True)
    toks = [int(t) for t in rnd.integers(100, 50_000, n)]
    heads = []
    for i in range(3):
        W1 = rnd.standard_normal((8, K.D_IN)).astype(np.float32) * 0.05
        W2 = rnd.standard_normal((3, 8)).astype(np.float32) * 0.3
        z = H.make_head(W1, np.zeros(8), W2, np.zeros(3), [e.id for e in MENU], 1.0 + i, "test")
        heads.append(H.load(H.to_bytes(z)))
    contenders = []
    for i, hd in enumerate(heads):
        p = H.picks(hd, MENU, Xin, toks)
        contenders.append(con(f"h{i}", f"ck{i}", X.ROLE_HOLDER if i == 0 else X.ROLE_CHALLENGER,
                              [x or "" for x in p.picks]))
    qs = [(f"q{i}", toks[i]) for i in range(n)]
    s = X.build_spec(1, KEY, MENU, qs, contenders, CHEAP.id, ring(8))
    assert len(s.questions) == n
    assert X.ExamSpec.from_json(s.to_json()).spec_hash() == s.spec_hash()


def test_an_empty_ring_draws_nothing_and_withholds_nothing():
    ep = X.build_epoch(4, KEY, MENU, [], [], CHEAP.id, [])
    assert ep.needed == 0 and ep.starved is False and ep.spec.questions == ()
    assert X.release_ok(ep, 0, 1_000) is None
