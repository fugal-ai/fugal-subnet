"""Protocol v5.1: a failed call is priced at the tokens it could have produced while it
ran (fugal_subnet/honest_cost.py; INVARIANTS.md). Before the block, every record, vote
and summary is v5's byte for byte."""
from __future__ import annotations

import dataclasses
from fractions import Fraction
from types import SimpleNamespace

import pytest

from fugal_subnet import exam_v5, honest_cost, v5_epoch
from fugal_subnet import menu_inputs as mi
from fugal_subnet.exam_v5 import Vote
from fugal_subnet.tee.proof import BenchmarkProof, QuestionResult
from tests import menu_fixtures as mf

EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
HIGH = "lab-a/model-one@high"
CATS = {f"q{i:03d}": "arena" for i in range(50)}


def test_ran_tokens_is_time_at_the_floor_rate_capped_at_the_limit():
    rate = honest_cost.RAN_RATE_TOKENS_PER_S
    assert honest_cost.ran_tokens(131072, 250_400, 600_000) == (250, 600 * rate)
    assert honest_cost.ran_tokens(131072, 250_500, 1_000) == (251, rate)       # a 1 s refusal
    assert honest_cost.ran_tokens(10_000, 0, 600_000) == (0, 10_000)            # the entry's limit
    assert honest_cost.ran_tokens(131072, 0, 0) == (0, 0)
    for bad in ((-1, 0, 0), (1, 0, -5), (1, 0.5, 0)):
        with pytest.raises(ValueError):
            honest_cost.ran_tokens(*bad)


def test_ran_cost_is_the_menu_price_of_those_tokens():
    # $0.28 per M out, 24,000 tokens: 6,720,000 nanodollars ($0.00672)
    assert honest_cost.ran_cost_nd(140_000, 280_000, 0, 24_000) == 6_720_000
    assert honest_cost.ran_cost_nd(140_000, 280_000, 250, 0) == 35_000


# --- votes -----------------------------------------------------------------------------------


def _res(qid, entry, *, failed, latency_ms, pt=0, ct=0, exam=True, y=0):
    return SimpleNamespace(question_id=qid, routed_model=entry, failed=failed, latency_ms=latency_ms,
                           prompt_tokens=pt, completion_tokens=ct, exam=exam, y=y,
                           provider_cost=None, cost_usd=0.0)


def test_v51_prices_a_failed_vote_at_its_run_and_v5_does_not():
    state = mf.state()
    proof = SimpleNamespace(hotkey="hk", results=[
        _res("q1", HIGH, failed=True, latency_ms=600_000),
        _res("q2", HIGH, failed=False, latency_ms=4_000, pt=200, ct=100, y=10000)])
    prices = v5_epoch.menu_prices(state)
    ex_v5, _ = v5_epoch.votes_from_proof(7, proof, "ck")
    ex_v51, _ = v5_epoch.votes_from_proof(7, proof, "ck", prices=prices)
    ex_ran, _ = v5_epoch.votes_from_proof(7, proof, "ck", prices=prices,
                                          ran=v5_epoch.menu_ran(state))
    e = {x.id: x for x in state.entries}[HIGH]
    t_in, t_out = honest_cost.ran_tokens(e.max_tokens, e.mean_in, 600_000)
    assert ex_v5[0].cost_nd == 0 and ex_v51[0].cost_nd == 0
    assert ex_ran[0].cost_nd == honest_cost.ran_cost_nd(e.price_in, e.price_out, t_in, t_out) > 0
    assert ex_ran[0].failed and ex_ran[0].y == 0
    assert ex_ran[1] == ex_v51[1]                         # an answered call is priced as v5.1


def _vote(ck, failed, y=0, cost=0):
    return Vote(5, "q", "m/a", f"hk-{ck}", ck, y, cost, failed)


def test_v51_cell_cost_counts_failed_votes_and_its_label_does_not():
    assigned = frozenset({"c1", "c2", "c3"})
    votes = [_vote("c1", False, 10000, 100), _vote("c2", True, 0, 9000), _vote("c3", True, 0, 8000)]
    assert exam_v5._cell_label(votes, frozenset()) == (Fraction(10000), Fraction(100))   # v5
    assert exam_v5._cell_label(votes, frozenset(), assigned) == (Fraction(10000), Fraction(8000))


def test_v51_all_failed_cell_costs_its_runs_not_zero():
    assigned = frozenset({"c1", "c2", "c3"})
    votes = [_vote("c1", True, 0, 7000), _vote("c2", True, 0, 9000), _vote("c3", True, 0, 8000)]
    assert exam_v5._cell_label(votes, frozenset()) == (0, 0)                             # v5
    assert exam_v5._cell_label(votes, frozenset(), assigned) == (0, Fraction(8000))


# --- the menu summary: token means and pick costs ------------------------------------------


def _qr(qid, entry, *, failed, explore, latency_ms, p_tok=100, c_tok=200):
    return QuestionResult(qid, entry, not failed, 0.0, EMPTY if failed else "ab" * 32,
                          0 if failed else p_tok, 0 if failed else c_tok,
                          is_exploration=explore, failed=failed, latency_ms=latency_ms)


def _vp(hotkey, coldkey, results):
    proof = BenchmarkProof(
        epoch_id="e00000101", nonce="00" * 32, questions_hash="", weights_hash="1f" * 32,
        source_hash="", results=list(results), total_cost_usd=0.0, per_model_costs={},
        attestation_quote=b"", timestamp=0.0, hotkey=hotkey, routing_protocol="x",
        menu_hash="cd" * 32, endpoint_reads=())
    return mi.VerifiedProof(proof, coldkey)


def _summaries(ran_cost):
    state = mf.state()
    proofs = [_vp("hk1", "ck1", [
        _qr("q001", HIGH, failed=True, explore=True, latency_ms=600_000),
        _qr("q002", HIGH, failed=False, explore=True, latency_ms=3_000),
        _qr("q003", HIGH, failed=True, explore=False, latency_ms=600_000),
        _qr("q004", HIGH, failed=False, explore=False, latency_ms=3_000)])]
    s = mi.summarize_epoch(101, state, proofs, pooled=(), category_of=CATS, counted_heads=(),
                           ran_cost=ran_cost)
    return state, s


def test_summary_before_the_block_is_unchanged_byte_for_byte():
    _state, s = _summaries(False)
    d = mi.summary_to_dict(s)
    assert "ran" not in d and "ran_graded" not in d
    assert mi.summary_from_dict(d) == s


def test_summary_from_the_block_carries_failed_runs_and_round_trips():
    state, s = _summaries(True)
    e = {x.id: x for x in state.entries}[HIGH]
    t_in, t_out = honest_cost.ran_tokens(e.max_tokens, e.mean_in, 600_000)
    assert s.ran == (mi.GradedCell(HIGH, 1, "arena", 1, t_in, t_out),)
    assert s.ran_graded == (mi.GradedCell(HIGH, 1, "arena", 1, t_in, t_out),)
    d = mi.summary_to_dict(s)
    assert mi.summary_from_dict(d) == s
    with pytest.raises(ValueError):
        mi.summary_from_dict({**d, "ran": []})


def test_token_means_and_pick_costs_read_the_runs_and_accuracy_does_not():
    state, s = _summaries(True)
    pair = mi.PairCell(HIGH, 1, "arena", False, 1, 10000, 100, 200)
    with_pairs = dataclasses.replace(s, pairs=(pair,))
    base = dataclasses.replace(with_pairs, ran=(), ran_graded=())
    tok = {t.entry_id: t for t in mi.token_stats(state, [with_pairs], through=101)}[HIGH]
    tok0 = {t.entry_id: t for t in mi.token_stats(state, [base], through=101)}[HIGH]
    assert tok.cells[0].pairs == tok0.cells[0].pairs + 1
    assert tok.cells[0].tokens_out == tok0.cells[0].tokens_out + s.ran[0].tokens_out
    pick = {p.entry_id: p for p in mi.pick_stats(state, [with_pairs], through=101)}[HIGH]
    pick0 = {p.entry_id: p for p in mi.pick_stats(state, [base], through=101)}[HIGH]
    assert pick.cells[0].cells == pick0.cells[0].cells + 1
    acc = mi.accuracy_stats(state, [with_pairs], through=101, mix=(("arena", 1),))
    acc0 = mi.accuracy_stats(state, [base], through=101, mix=(("arena", 1),))
    assert acc == acc0


# --- B*: failed coverage calls count at their run under v5.1 ---------------------------------


def test_b_star_counts_a_v51_failed_coverage_call_as_wrong_at_its_run():
    from fugal_subnet import v5_rules

    v51 = 200 * v5_rules.BLOCKS_PER_EPOCH
    rules = v5_epoch.WindowRules(201, v51)
    ok = [Vote(201, f"q{i}", "m/a", "h", "c", 10000, 100, False) for i in range(3)]
    ran = [Vote(201, "q-cut", "m/a", "h", "c", 0, 9000, True)]
    old_fail = [Vote(150, "q-old", "m/a", "h", "c", 0, 0, True)]
    recs = [v5_epoch.EpochRecord(201, None, {}, (), tuple(ok + ran)),
            v5_epoch.EpochRecord(150, None, {}, (), tuple(old_fail))]
    v5 = v5_epoch.baseline_table(recs, ["m/a"])["m/a"]
    t = v5_epoch.baseline_table(recs, ["m/a"], rules)["m/a"]
    assert (v5["n"], v5["accuracy"], v5["cost_nd"]) == (3, 1, 100)          # v5: failures out
    assert (t["n"], t["accuracy"], t["cost_nd"]) == (4, Fraction(3, 4), (300 + 9000) // 4)
