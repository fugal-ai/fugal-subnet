"""v5.2's menu step rules besides health (tests/test_menu_health_hold.py):

- the cost estimates count a failed call only when it timed out
  (menu_inputs.ran_cells, `summarize_epoch(timeouts_from=R)`);
- the answered gate passes when one coldkey with enough calls answered
  PROPOSAL_MIN_ANSWERED_BP of them (menu_state.answered_by_one);
- the step reads no epoch summary from before R (menu_inputs.step_inputs).

Each is off unless its gate says so, and then every output is today's byte
for byte.
"""
from __future__ import annotations

import dataclasses

import pytest

from fugal_subnet import call_outcome, honest_cost
from fugal_subnet import menu_inputs as mi
from fugal_subnet import menu_rules as mr
from fugal_subnet import menu_state as ms
from fugal_subnet.tee.proof import BenchmarkProof, QuestionResult
from tests import menu_fixtures as fx

EMPTY = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
HIGH = "lab-a/model-one@high"
CATS = {f"q{i:03d}": "arena" for i in range(50)}
FULL_MS = call_outcome.deadline_ms(False)
PROV_MS = call_outcome.deadline_ms(True)


# --- part 2: the cost estimates count timeouts only ---------------------------------------


def _qr(qid, entry, *, failed, explore, latency_ms):
    return QuestionResult(qid, entry, not failed, 0.0, EMPTY if failed else "ab" * 32,
                          0 if failed else 100, 0 if failed else 200,
                          is_exploration=explore, failed=failed, latency_ms=latency_ms)


def _vp(hotkey, coldkey, results):
    proof = BenchmarkProof(
        epoch_id="e00000101", nonce="00" * 32, questions_hash="", weights_hash="1f" * 32,
        source_hash="", results=list(results), total_cost_usd=0.0, per_model_costs={},
        attestation_quote=b"", timestamp=0.0, hotkey=hotkey, routing_protocol="x",
        menu_hash="cd" * 32, endpoint_reads=())
    return mi.VerifiedProof(proof, coldkey)


def _proofs():
    """Exploration and scored calls to HIGH: a timeout, a refusal (fast), a
    call that failed just short of the deadline, and an answered call."""
    out = []
    for explore in (True, False):
        out += [_qr("q001" if explore else "q011", HIGH, failed=True, explore=explore,
                    latency_ms=FULL_MS),
                _qr("q002" if explore else "q012", HIGH, failed=True, explore=explore,
                    latency_ms=70),
                _qr("q003" if explore else "q013", HIGH, failed=True, explore=explore,
                    latency_ms=FULL_MS - call_outcome.TIMEOUT_SLACK_MS_V5_2 - 1),
                _qr("q004" if explore else "q014", HIGH, failed=False, explore=explore,
                    latency_ms=3_000)]
    return [_vp("hk1", "ck1", out)]


def _summary(epoch=101, **kw):
    state = fx.state(epoch=epoch)
    return state, mi.summarize_epoch(epoch, state, _proofs(), pooled=(), category_of=CATS,
                                     counted_heads=(), ran_cost=True, **kw)


def test_from_the_block_only_a_timed_out_call_is_a_ran_cell():
    state, s = _summary(timeouts_from=101)
    e = state.entry(HIGH)
    t_in, t_out = honest_cost.ran_tokens(e.max_tokens, e.mean_in, FULL_MS)
    assert s.ran == (mi.GradedCell(HIGH, 1, "arena", 1, t_in, t_out),)
    assert s.ran_graded == (mi.GradedCell(HIGH, 1, "arena", 1, t_in, t_out),)
    # Every failed call counts before the block, and with the gate unset.
    _state, old = _summary()
    assert old.ran[0].cells == old.ran_graded[0].cells == 3
    for kw in (dict(timeouts_from=None), dict(timeouts_from=102)):
        assert _summary(**kw)[1] == old
    assert mi.summary_to_dict(_summary(timeouts_from=102)[1]) == mi.summary_to_dict(old)


def test_a_refusal_no_longer_pulls_the_token_means_down():
    """The answered call is 100/200 tokens; three failures counted as
    near-empty cells pull the entry's mean far below it, a refusal alone
    does not move it."""
    state, old = _summary()
    _state, new = _summary(timeouts_from=101)
    pair = mi.PairCell(HIGH, 1, "arena", False, 1, 10000, 100, 200)
    means = {}
    for name, s in (("old", old), ("new", new)):
        tok = {t.entry_id: t for t in mi.token_stats(state, [dataclasses.replace(s, pairs=(pair,))],
                                                      through=101)}[HIGH]
        cells = {c.category: c for c in tok.cells}["arena"]
        means[name] = (cells.pairs, cells.tokens_out)
    assert means["old"][0] == 4 and means["new"][0] == 2


def test_a_provisional_entry_times_out_at_its_own_deadline():
    base = fx.state(epoch=101)
    state = fx.provisional(base, "lab-c/model-new", "high")
    pid = "lab-c/model-new@high"
    results = [_qr("q001", pid, failed=True, explore=True, latency_ms=PROV_MS),
               _qr("q002", pid, failed=True, explore=True, latency_ms=PROV_MS - 5_000)]
    s = mi.summarize_epoch(101, state, [_vp("hk1", "ck1", results)], pooled=(), category_of=CATS,
                           counted_heads=(), ran_cost=True, timeouts_from=0)
    assert [c.cells for c in s.ran] == [1]


# --- part 3: the answered gate passes when one coldkey calls the entry reliably ------------

PID = "lab-c/model-new@high"
GATE_V52 = mr.v52_step_params(fx.PARAMS, 102)        # the step writing 102 is under v5.2


def _gated(params, coldkeys):
    start = ms.carry(fx.provisional(fx.state(epoch=100)))         # joined at 100, menu of 101
    inputs = fx.inputs(epoch=100, gates=(fx.gate(PID, coldkeys=coldkeys),))
    return ms.step_detail(start, inputs, params)


def _verdict(params, coldkeys):
    out = _gated(params, coldkeys)
    if PID in out.state.ids():
        assert not out.state.entry(PID).provisional
        return "full"
    return {r.id: r.reason for r in out.state.retired}[PID]


# The live shape of a model some accounts are refused: two coldkeys fail
# nearly every call, one answers all of them.
REFUSED_BY_TWO = (("ck-1", 48, 48), ("ck-2", 48, 47), ("ck-3", 48, 0))


def test_one_coldkey_answering_reliably_passes_the_answered_gate_from_the_block():
    assert _verdict(GATE_V52, REFUSED_BY_TWO) == "full"
    assert _verdict(fx.PARAMS, REFUSED_BY_TWO) == ms.REASON_GATE_ANSWERED
    assert _verdict(mr.v52_step_params(fx.PARAMS, 103), REFUSED_BY_TWO) == ms.REASON_GATE_ANSWERED


@pytest.mark.parametrize("coldkeys, verdict", [
    ((("ck-1", 20, 1),), "full"),                         # 95% of twenty
    ((("ck-1", 20, 2),), ms.REASON_GATE_ANSWERED),        # 90%
    ((("ck-1", 19, 0),), ms.REASON_GATE_ANSWERED),        # too few calls to say
    ((("ck-1", 19, 0), ("ck-2", 19, 0), ("ck-3", 19, 0)), ms.REASON_GATE_ANSWERED),
    ((("ck-1", 300, 15), ("ck-2", 5, 5)), "full"),
    ((), ms.REASON_GATE_ANSWERED),
])
def test_enough_calls_is_twenty_at_ninety_five_percent(coldkeys, verdict):
    assert ms.PROPOSAL_MIN_CALLS_V5_2 == 20
    assert _verdict(GATE_V52, coldkeys) == verdict


def test_the_other_gates_are_unchanged_and_a_failed_gate_still_cools_its_coldkey():
    start = ms.carry(fx.provisional(fx.state(epoch=100)))
    bad = fx.gate(PID, coldkeys=REFUSED_BY_TWO, correct=0)      # every label wrong
    out = ms.step(start, fx.inputs(epoch=100, gates=(bad,)), GATE_V52)
    assert {r.id: r.reason for r in out.retired}[PID] == ms.REASON_GATE_CATEGORY
    assert out.cooldowns() == {fx.COLDKEY: 102 + ms.PROPOSAL_COOLDOWN_EPOCHS}


def test_the_gate_unset_is_byte_for_byte_todays():
    for coldkeys in (REFUSED_BY_TWO, (("ck-1", 20, 1),), (("ck-1", 60, 0),) * 1):
        today = _gated(fx.PARAMS, coldkeys)
        for params in (mr.v52_step_params(fx.PARAMS, None), mr.reseed_params(fx.PARAMS, 102),
                       mr.v52_step_params(fx.PARAMS, 103)):
            got = _gated(params, coldkeys)
            assert ms.canonical_json(got.state) == ms.canonical_json(today.state)
            assert got.events == today.events
