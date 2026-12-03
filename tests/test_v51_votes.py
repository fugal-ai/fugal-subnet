"""Protocol v5.1's exam and votes (exam_v5, v5_epoch; v5_rules keys each rule
on the vote's or exam's epoch): sizing by referees, referees off their own
picks, the all-failed cell, the cost of a vote, the plausibility check's
noise floor and partial drop, and how a v5.1 epoch reads earlier records."""
from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import pytest

from fugal_subnet import exam_v5, v5_epoch, v5_rules
from fugal_subnet.exam_v5 import Vote, build_spec

NONCE = bytes(range(32))
MENU = ["m/a", "m/b", "m/c", "m/d"]
BPE = v5_rules.BLOCKS_PER_EPOCH
V51_BLOCK = 200 * BPE                      # v5.1 from epoch 200


# --- sizing by referees ----------------------------------------------------------------------


def test_v51_never_holds_a_cell_short_of_referees(monkeypatch):
    """Four hotkeys of one coldkey and one each of two others: v5's hotkey
    budget admits cells only one coldkey could still referee; v5.1 stops
    before the first cell that would be short."""
    monkeypatch.setattr(exam_v5, "EXAM_CALLS_PER_HOTKEY", 2)
    ring = [("h0", "big"), ("h1", "big"), ("h2", "big"), ("h3", "big"), ("h4", "c1"), ("h5", "c2")]
    picks = {"x": ["m/a"] * 6, "y": ["m/b"] * 6}
    pool = [f"q{i}" for i in range(6)]
    v5 = build_spec(9, NONCE, picks, MENU, pool, ring, "")
    v51 = build_spec(9, NONCE, picks, MENU, pool, ring, "", v51=True)
    assert any(len(h) < 3 for h in v5.assignment.values())
    assert v51.cells and all(len(h) == 3 for h in v51.assignment.values())
    assert len(v51.questions) < len(v5.questions)


def test_v51_off_is_v5s_spec_byte_for_byte():
    ring = [(f"hk{i}", f"ck{i % 5}") for i in range(10)]
    picks = {"x": ["m/a", "m/b"] * 20, "y": ["m/b", "m/c"] * 20}
    pool = [f"q{i}" for i in range(40)]
    a = build_spec(9, NONCE, picks, MENU, pool, ring, "m/d")
    b = build_spec(9, NONCE, picks, MENU, pool, ring, "m/d", owners={"x": "ck0"}, v51=False)
    assert a.to_json() == b.to_json()


# --- referees off their own picks ------------------------------------------------------------


def test_v51_prefers_referees_whose_router_did_not_pick_the_cell():
    ring = [(f"hk{i}", f"ck{i}") for i in range(7)]
    owners = {"x": "ck0", "y": "ck1", "z": "ck2"}
    picks = {"x": ["m/a"] * 30, "y": ["m/b"] * 30, "z": ["m/a"] * 30}
    pool = [f"q{i}" for i in range(30)]
    spec = build_spec(9, NONCE, picks, MENU, pool, ring, "", owners=owners, v51=True)
    ck = dict(spec.ring)
    for (q, e), hks in spec.assignment.items():
        own = {"m/a": {"ck0", "ck2"}, "m/b": {"ck1"}}[e]
        assert len(hks) == 3 and not own & {ck[h] for h in hks}


def test_v51_falls_back_to_pickers_rather_than_shrinking_the_exam():
    """Three coldkeys, two of them pickers: the cell still gets three
    referees (I4 keeps a picker's vote out of its own comparisons anyway)."""
    ring = [("hk0", "ck0"), ("hk1", "ck1"), ("hk2", "ck2")]
    owners = {"x": "ck0", "y": "ck1"}
    picks = {"x": ["m/a"] * 10, "y": ["m/b"] * 10}
    pool = [f"q{i}" for i in range(10)]
    v5 = build_spec(9, NONCE, picks, MENU, pool, ring, "")
    v51 = build_spec(9, NONCE, picks, MENU, pool, ring, "", owners=owners, v51=True)
    assert v51.questions == v5.questions
    assert all(len(h) == 3 for h in v51.assignment.values())


# --- the all-failed cell ---------------------------------------------------------------------


def _vote(hk, ck, failed, y=0, cost=0, epoch=5, q="q", e="m/a"):
    return Vote(epoch, q, e, hk, ck, y, cost, failed)


def test_v51_all_failed_needs_every_assigned_referee():
    two = [_vote("h1", "c1", True), _vote("h2", "c2", True)]
    assigned = frozenset({"c1", "c2", "c3"})
    assert exam_v5._cell_label(two, frozenset()) == (0, 0)                  # v5
    assert exam_v5._cell_label(two, frozenset(), assigned) is None          # c3 sent nothing
    three = two + [_vote("h3", "c3", True)]
    assert exam_v5._cell_label(three, frozenset(), assigned) == (0, 0)
    # the compared operator's own referee is left out, then the rest decide
    assert exam_v5._cell_label(two, frozenset({"c3"}), assigned) == (0, 0)
    # one usable referee alone never makes a wrong answer
    assert exam_v5._cell_label(two[:1], frozenset({"c2", "c3"}), assigned) is None


def test_v51_all_failed_applies_only_to_v51_exam_epochs():
    ring = [(f"hk{i}", f"ck{i}") for i in range(3)]
    spec = build_spec(150, NONCE, {"x": ["m/a"], "y": ["m/b"]}, MENU, ["q0"], ring, "")
    hks = spec.assignment[("q0", "m/b")]
    ck = dict(ring)
    votes = [Vote(150, "q0", "m/b", h, ck[h], 0, 0, True) for h in hks[:2]]
    votes += [Vote(150, "q0", "m/a", h, ck[h], 10000, 5, False) for h in spec.assignment[("q0", "m/a")]]
    costs = {"x": 5, "y": 5}
    def items(v51_block):
        rules = v5_epoch.WindowRules(300, v51_block)
        fn = rules.v51 if v51_block is not None else None
        return exam_v5.comparison_items([spec], votes, "x", "y", frozenset(), costs,
                                        lambda q: "s", None, fn)
    assert items(None) == items(300 * BPE) and items(None)["s"]   # epoch 150 is v5 either way
    assert items(100 * BPE) == {}                                  # epoch 150 under v5.1: no item


# --- the cost of a vote ----------------------------------------------------------------------


def _result(**k):
    base = dict(question_id="q1", routed_model="m/a", y=10000, failed=False, provider_cost=0,
                cost_usd=0.0, prompt_tokens=1000, completion_tokens=250, exam=True)
    base.update(k)
    return SimpleNamespace(**base)


def test_v51_prices_a_vote_from_its_attested_tokens_not_its_bill():
    proof = SimpleNamespace(hotkey="hk", results=[
        _result(), _result(exam=False, provider_cost=999_999),
        _result(routed_model="m/unpriced", provider_cost=42)])
    prices = {"m/a": (2_000_000, 8_000_000)}           # picodollars per token
    exam, cover = v5_epoch.votes_from_proof(201, proof, "ck", prices=prices)
    want = (1000 * 2_000_000 + 250 * 8_000_000) * 10**9 // 10**12
    assert exam[0].cost_nd == want == 4_000_000 and cover[0].cost_nd == want
    assert exam[1].cost_nd == 42                        # an entry the menu does not price
    exam5, _ = v5_epoch.votes_from_proof(201, proof, "ck")
    assert exam5[0].cost_nd == 0                         # v5 read the $0 bill


def test_menu_prices_reads_each_entry():
    state = SimpleNamespace(entries=[SimpleNamespace(id="m/a", price_in=3, price_out=7)])
    assert v5_epoch.menu_prices(state) == {"m/a": (3, 7)}


# --- the plausibility check ------------------------------------------------------------------


def _cells(n, liar_flips):
    """Cells two coldkeys answer alike; ck-x says right on the first
    `liar_flips` cells the others both call wrong."""
    votes = []
    for i in range(n):
        y = 10000 if i % 2 else 0
        for ck in ("ck-a", "ck-b"):
            votes.append(Vote(201, f"q{i}", "m/a", "h" + ck, ck, y, 1, False))
        yx = 10000 if (i % 2 == 0 and i < 2 * liar_flips) else y
        votes.append(Vote(201, f"q{i}", "m/a", "h-x", "ck-x", yx, 1, False))
    return votes


def test_the_noise_floor_spares_a_coldkey_v5_would_flag():
    """The others split on every cell (p = 1/2): ck-x calling 34 of 40 right
    is 4.4 sd at v5's variance, 2.8 at v5.1's."""
    votes = []
    for i in range(40):
        votes.append(Vote(201, f"q{i}", "m/a", "h-a", "ck-a", 10000, 1, False))
        votes.append(Vote(201, f"q{i}", "m/a", "h-b", "ck-b", 0, 1, False))
        votes.append(Vote(201, f"q{i}", "m/a", "h-x", "ck-x", 10000 if i < 34 else 0, 1, False))
    assert "ck-x" in v5_epoch.implausible(votes, z=4, min_samples=8)
    assert "ck-x" not in v5_epoch.implausible(
        votes, z=4, min_samples=8, var_factor=v5_epoch.IMPLAUSIBLE_VAR_FACTOR_V5_1)
    assert v5_epoch.IMPLAUSIBLE_VAR_FACTOR_V5_1 == Fraction(5, 2)


def test_a_v51_flag_drops_only_the_disagreeing_votes():
    votes = _cells(40, liar_flips=6)
    rec = v5_epoch.EpochRecord(epoch=201, spec=None, costs_nd={}, votes=tuple(votes),
                               coverage=(), flagged=frozenset({"ck-x"}))
    v5 = rec.counted_votes()
    v51 = rec.counted_votes(v5_epoch.WindowRules(201, V51_BLOCK))
    assert all(v.coldkey != "ck-x" for v in v5)
    kept = [v for v in v51 if v.coldkey == "ck-x"]
    assert "ck-x" in v5_epoch.implausible(votes, z=4, min_samples=8)
    flipped = {f"q{i}" for i in range(0, 12, 2)}
    assert len(kept) == 34 and not flipped & {v.qid for v in kept}
    # a v5 record keeps v5's reading under a v5.1 deciding epoch
    old = v5_epoch.EpochRecord(epoch=150, spec=None, costs_nd={},
                               votes=tuple(v.__class__(150, *list(v.__dict__.values())[1:])
                                           for v in votes), coverage=(), flagged=frozenset({"ck-x"}))
    assert all(v.coldkey != "ck-x" for v in old.counted_votes(v5_epoch.WindowRules(201, V51_BLOCK)))


# --- a v5.1 epoch's reading of earlier records -----------------------------------------------


def test_from_the_switch_earlier_free_votes_and_regraded_questions_drop():
    old = [_vote("h1", "c1", False, y=10000, cost=0, epoch=150, q="q-free"),
           _vote("h2", "c2", False, y=10000, cost=7, epoch=150, q="q-paid"),
           _vote("h3", "c3", True, cost=0, epoch=150, q="q-failed"),
           _vote("h4", "c4", False, y=10000, cost=7, epoch=150, q="q-justice")]
    new = [_vote("h1", "c1", False, y=10000, cost=0, epoch=201, q="q-free-new")]
    rec_old = v5_epoch.EpochRecord(150, None, {}, tuple(old), tuple(old))
    rec_new = v5_epoch.EpochRecord(201, None, {}, tuple(new), ())
    rules = v5_epoch.WindowRules(201, V51_BLOCK, frozenset({"q-justice"}))
    assert {v.qid for v in rec_old.counted_votes(rules)} == {"q-paid", "q-failed"}
    assert {v.qid for v in rec_old.counted_coverage(rules)} == {"q-paid", "q-failed"}
    assert [v.qid for v in rec_new.counted_votes(rules)] == ["q-free-new"]
    before = v5_epoch.WindowRules(199, V51_BLOCK, frozenset({"q-justice"}))
    assert len(rec_old.counted_votes(before)) == 4
    assert len(rec_old.counted_votes(v5_epoch.WindowRules(201, None))) == 4


def test_b_star_reads_the_window_with_the_same_rules():
    cover = [Vote(150, f"q{i}", "m/a", "h", "c", 10000, 0, False) for i in range(4)]
    cover += [Vote(150, f"p{i}", "m/a", "h", "c", 0, 9, False) for i in range(4)]
    rec = v5_epoch.EpochRecord(150, None, {}, (), tuple(cover))
    t5 = v5_epoch.baseline_table([rec], ["m/a"])
    t51 = v5_epoch.baseline_table([rec], ["m/a"], v5_epoch.WindowRules(201, V51_BLOCK))
    assert t5["m/a"]["n"] == 8 and t51["m/a"]["n"] == 4 and t51["m/a"]["accuracy"] == 0


def test_the_validator_names_the_regraded_questions_by_subset():
    from neurons.validator import _v5_old_gold

    gold = {"a": {"metadata": {"ra_name": "Ethics_justice"}},
            "b": {"metadata": {"ra_name": "Ethics_commonsense"}}, "c": {}}
    assert _v5_old_gold(SimpleNamespace(gold=gold)) == frozenset({"a"})
    assert _v5_old_gold(SimpleNamespace(gold=None)) == frozenset()


@pytest.mark.parametrize("epoch,on", [(199, False), (200, True)])
def test_window_rules_key_on_the_epoch(epoch, on):
    assert v5_epoch.WindowRules(epoch, V51_BLOCK).v51(epoch) is on
