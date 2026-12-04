"""Protocol v5.2's labels (v5_epoch, exam_v5; keyed on the vote's epoch): a
failed call is a vote only when it timed out, a timed-out vote counts only
when corroborated (the same rule for B*'s table and the exam's cells), and
v5.2 off is today's reading byte for byte."""
from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import pytest

from fugal_subnet import call_outcome, exam_v5, v5_epoch, v5_rules
from fugal_subnet.exam_v5 import Vote, build_spec

BPE = v5_rules.BLOCKS_PER_EPOCH
V51 = 100 * BPE
R = 200
V52 = R * BPE
FULL_MS = call_outcome.deadline_ms(False)
PROV_MS = call_outcome.deadline_ms(True)
NONCE = bytes(range(32))


def _r(**k):
    base = dict(question_id="q1", routed_model="m/a", y=10000, failed=False, provider_cost=None,
                cost_usd=0.0, prompt_tokens=1000, completion_tokens=100, exam=True,
                latency_ms=20_000, not_started=None)
    base.update(k)
    return SimpleNamespace(**base)


def _fail(latency, **k):
    return _r(failed=True, y=0, prompt_tokens=0, completion_tokens=0, latency_ms=latency, **k)


PRICES = {"m/a": (1000, 2000), "m/p": (1000, 2000)}
RAN = {"m/a": (4000, 1_000_000), "m/p": (4000, 1_000_000)}


def _votes(epoch, results, **kw):
    proof = SimpleNamespace(hotkey="hk", results=results)
    return v5_epoch.votes_from_proof(epoch, proof, "ck", prices=PRICES, ran=RAN, **kw)


# --- 1. the timeout rule in votes_from_proof -------------------------------------------------


def test_only_a_timed_out_failure_is_a_vote_from_the_block():
    results = [
        _r(),                                                     # answered
        _fail(900, question_id="q-refused"),                       # refused after ~1 s
        _fail(FULL_MS - 1000, question_id="q-timeout"),            # at the deadline (slack)
        _fail(FULL_MS - 1001, question_id="q-just-short"),         # just short of it
        _fail(None, question_id="q-no-time"),                      # no attested wall time
        _fail(FULL_MS, question_id="q-never", not_started=True),   # never started
        _fail(FULL_MS, question_id="q-cover", exam=False),         # a timed-out coverage call
    ]
    exam, cover = _votes(R, results, v52_block=V52)
    assert [v.qid for v in exam] == ["q1", "q-timeout"]
    assert [v.qid for v in cover] == ["q-cover"]
    assert exam[1].failed and exam[1].y == 0 and cover[0].failed


def test_the_timed_out_vote_is_exactly_todays_failed_vote():
    r = [_fail(FULL_MS + 400)]
    assert _votes(R, r, v52_block=V52) == _votes(R, r)
    row = v5_epoch._vote_row(_votes(R, r, v52_block=V52)[0][0])
    assert len(row) == 7 and row[6] == 1                          # the reveal row is unchanged


def test_a_provisional_entry_times_out_at_its_own_deadline():
    r = [_fail(PROV_MS - 500, routed_model="m/p")]
    assert _votes(R, r, v52_block=V52, provisional={"m/p"})[0]          # timed out
    assert not _votes(R, r, v52_block=V52, provisional=())[0]           # full entry: 600 s
    assert not _votes(R, r, v52_block=V52, provisional={"m/a"})[0]


def test_the_timeout_rule_is_keyed_on_the_votes_epoch():
    r = [_fail(900)]
    assert len(_votes(R - 1, r, v52_block=V52)[0]) == 1                 # before R: today's vote
    assert _votes(R, r, v52_block=V52)[0] == []
    assert _votes(R, r, v52_block=None) == _votes(R, r)                 # off: today's reading


# --- 2. corroboration ------------------------------------------------------------------------


def _v(ck, failed, epoch=R, entry="m/a", q="q", hk=None, y=None, cost=100):
    return Vote(epoch, q, entry, hk or f"hk-{ck}", ck,
                0 if failed else (10000 if y is None else y), cost, failed)


@pytest.mark.parametrize("callers, timed, counts", [
    (1, 1, True),       # one caller: its timeout counts (1 of 1 is half)
    (2, 1, True),       # two callers: one timeout is half
    (3, 1, False),      # three callers: two are needed
    (3, 2, True),
    (4, 2, True),
    (9, 4, False),
    (9, 5, True),
])
def test_half_of_the_callers_must_have_timed_out(callers, timed, counts):
    votes = [_v(f"c{i}", i < timed) for i in range(callers)]
    assert ((R, "m/a") in exam_v5.timeouts_that_count(votes)) is counts


def test_a_coldkey_that_answered_and_timed_out_counts_as_timed_out_once():
    votes = [_v("c0", True), _v("c0", False, q="q2"), _v("c1", False), _v("c2", False)]
    assert exam_v5.timeouts_that_count(votes) == frozenset()     # 1 of 3
    votes.append(_v("c1", True, q="q3"))
    assert exam_v5.timeouts_that_count(votes) == {(R, "m/a")}    # 2 of 3


def test_the_rule_is_per_epoch_and_entry():
    votes = [_v("c0", True), _v("c1", False), _v("c2", False),
             _v("c0", True, entry="m/b"), _v("c1", False, epoch=R + 1)]
    assert exam_v5.timeouts_that_count(votes) == {(R, "m/b")}


def _record(votes=(), cover=(), epoch=R, spec=None):
    return v5_epoch.EpochRecord(epoch, spec, {}, tuple(votes), tuple(cover))


def test_counted_pools_exam_and_coverage_and_drops_lone_timeouts():
    exam = [_v("c0", True, hk="h0")]
    cover = [_v("c1", False, q="cq1", hk="h1"), _v("c2", False, q="cq2", hk="h2"),
             _v("c0", True, q="cq3", hk="h0")]
    rules = v5_epoch.WindowRules(R, V51, v52_block=V52)
    ex, co = v5_epoch.counted(_record(exam, cover), rules)
    assert ex == [] and [v.qid for v in co] == ["cq1", "cq2"]    # 1 of 3 coldkeys timed out
    cover.append(_v("c1", True, q="cq4", hk="h1"))
    ex, co = v5_epoch.counted(_record(exam, cover), rules)
    assert len(ex) == 1 and len(co) == 4                         # 2 of 3: they count


def test_counted_is_todays_reading_before_the_block_and_when_off():
    rec = _record([_v("c0", True, epoch=R - 1)], [_v("c1", False, epoch=R - 1)], epoch=R - 1)
    on = v5_epoch.WindowRules(R, V51, v52_block=V52)
    assert v5_epoch.counted(rec, on) == (rec.counted_votes(on), rec.counted_coverage(on))
    rec2 = _record([_v("c0", True)], [_v("c1", False), _v("c2", False)])
    off = v5_epoch.WindowRules(R, V51)
    assert v5_epoch.counted(rec2, off) == (rec2.counted_votes(off), rec2.counted_coverage(off))
    assert v5_epoch.counted(rec2, None) == (rec2.counted_votes(None), rec2.counted_coverage(None))


def test_bstar_table_drops_an_uncorroborated_timeout_and_counts_a_corroborated_one():
    honest = [_v(f"c{i}", False, q=f"cq{i}", y=10000 * (i % 2)) for i in range(1, 5)]
    lone = honest + [_v("c0", True, q="cq0", cost=777)]
    on = v5_epoch.WindowRules(R, V51, v52_block=V52)
    off = v5_epoch.WindowRules(R, V51)
    t_on = v5_epoch.baseline_table([_record(cover=lone)], ["m/a"], on)["m/a"]
    t_off = v5_epoch.baseline_table([_record(cover=lone)], ["m/a"], off)["m/a"]
    assert t_on["n"] == 4 and t_on["accuracy"] == Fraction(1, 2)          # neither wrong nor cost
    assert t_off["n"] == 5 and t_off["accuracy"] == Fraction(2, 5)        # v5.1: a wrong answer
    many = honest[:2] + [_v(f"t{i}", True, q=f"tq{i}") for i in range(2)]
    t = v5_epoch.baseline_table([_record(cover=many)], ["m/a"], on)["m/a"]
    assert t["n"] == 4 and t["accuracy"] == Fraction(1, 4)                # 2 of 4 timed out


# --- 2b. the exam's cells --------------------------------------------------------------------


def _cell_world(timed_referees: int, other_answering: int):
    """One spec with heads x (m/a) and y (m/b); every referee of x's cell
    times out on m/a when `timed_referees` is 3; `other_answering` other
    coldkeys answered m/a elsewhere that epoch (coverage)."""
    ring = [(f"hk{i}", f"ck{i}") for i in range(6)]
    spec = build_spec(R, NONCE, {"x": ["m/a"], "y": ["m/b"]}, ["m/a", "m/b"], ["q0"], ring, "",
                      v51=True, owners={"x": "ck-x", "y": "ck-y"})
    ck = dict(ring)
    votes = []
    for i, h in enumerate(spec.assignment[("q0", "m/a")]):
        votes.append(Vote(R, "q0", "m/a", h, ck[h], 0, 50, i < timed_referees))
        if i >= timed_referees:
            votes[-1] = Vote(R, "q0", "m/a", h, ck[h], 10000, 50, False)
    for h in spec.assignment[("q0", "m/b")]:
        votes.append(Vote(R, "q0", "m/b", h, ck[h], 10000, 50, False))
    cover = [Vote(R, f"cq{i}", "m/a", f"hk-o{i}", f"ck-o{i}", 10000, 50, False)
             for i in range(other_answering)]
    return spec, votes, cover


def _items(spec, votes, cover, v52_block):
    rec = v5_epoch.EpochRecord(R, spec, {"m/a": 50, "m/b": 50}, tuple(votes), tuple(cover))
    heads = {h: v5_epoch.HeadFacts(h, f"ck-{h}", f"hk-{h}", 10, R) for h in ("x", "y")}
    rules = v5_epoch.WindowRules(R, V51, v52_block=v52_block)
    items, _base = v5_epoch.item_sources([rec], heads, lambda q: "s", lambda q: None,
                                         rules=rules, v52=v52_block is not None)
    return items("x", "y")


def test_an_all_timed_out_cell_is_wrong_only_when_corroborated():
    spec, votes, cover = _cell_world(3, 0)             # three of three callers timed out
    assert _items(spec, votes, cover, V52)["s"][0] < 0                 # x's cell: wrong
    spec, votes, cover = _cell_world(3, 4)             # three of seven: not corroborated
    assert _items(spec, votes, cover, V52) == {}                         # no item, not wrong
    assert _items(spec, votes, cover, None)["s"][0] < 0                  # v5.1: wrong


def test_a_refused_referee_leaves_the_cell_with_no_item():
    """A refusal is no vote under v5.2: with two referees timed out and the
    third refused, not every remaining referee timed out."""
    spec, votes, cover = _cell_world(3, 0)
    refused = [v for v in votes if not (v.entry == "m/a" and v.hotkey == votes[0].hotkey)]
    assert _items(spec, refused, cover, V52) == {}


def test_answers_label_the_cell_whatever_the_timeouts():
    spec, votes, cover = _cell_world(1, 0)             # one timeout, two answers
    assert _items(spec, votes, cover, V52) == _items(spec, votes, cover, None)
