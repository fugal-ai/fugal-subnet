"""What the product serves (fugal_subnet/site_leader.py) and the seat
evidence it reads (seat_v5 `SeatRules.site`, from protocol v5.1.1's block):
the rule on hand-built sections, the evidence on the synthetic seat world,
and that the evidence decides nothing and is absent before the block."""
from __future__ import annotations

import dataclasses
import hashlib
import json

import pytest

from fugal_subnet import seat_v5, site_leader, v5_epoch, v5_rules
from fugal_subnet.attacks.seat_v5_world import Head, World

S = seat_v5.SeatStateV5
SITE = dataclasses.replace(seat_v5.RULES_V5_1, site=True)
BPE = v5_rules.BLOCKS_PER_EPOCH
HOLDER, CH1, CH2 = "a" * 64, "b" * 64, "c" * 64


def bound(n, mean):
    return {"n": n, "lower": None if mean is None else mean - 5, "passes": False, "mean": mean}


def section(holder=HOLDER, baseline="m/best", holder_mean=10, challengers=None):
    return {"state": {"holder": holder, "holder_since": 1, "history": []},
            "evidence": {"site": {
                "holder": holder, "baseline": baseline,
                "holder_vs_baseline": None if holder is None else bound(3000, holder_mean),
                "challengers": challengers or {}}}}


# --- the rule ---------------------------------------------------------------------------------

def test_the_holder_is_served_when_it_beats_bstar_and_no_challenger_leads():
    s = section(challengers={CH1: {"vs_holder": bound(5000, -3), "vs_baseline": bound(5000, 7)}})
    assert site_leader.serve_choice(s) == ("head", HOLDER)


def test_a_challenger_ahead_of_the_holder_and_bstar_is_served():
    s = section(challengers={CH1: {"vs_holder": bound(1000, 1), "vs_baseline": bound(4000, 2)}})
    assert site_leader.serve_choice(s) == ("head", CH1)
    # also when the holder itself does not beat B*
    s = section(holder_mean=-4,
                challengers={CH1: {"vs_holder": bound(1000, 1), "vs_baseline": bound(4000, 2)}})
    assert site_leader.serve_choice(s) == ("head", CH1)


def test_a_challenger_with_fewer_than_1000_pairs_is_not_served():
    s = section(challengers={CH1: {"vs_holder": bound(999, 50), "vs_baseline": bound(4000, 60)}})
    assert site_leader.serve_choice(s) == ("head", HOLDER)
    assert site_leader.serve_choice(s, min_pairs=999) == ("head", CH1)


def test_a_challenger_must_lead_bstar_too():
    for vb in (bound(4000, 0), bound(4000, -1), bound(0, None), None):
        s = section(challengers={CH1: {"vs_holder": bound(2000, 9), "vs_baseline": vb}})
        assert site_leader.serve_choice(s) == ("head", HOLDER)


def test_nobody_beats_bstar_serves_bstar_itself():
    s = section(holder_mean=0,
                challengers={CH1: {"vs_holder": bound(2000, -1), "vs_baseline": bound(2000, 3)}})
    assert site_leader.serve_choice(s) == ("entry", "m/best")
    assert site_leader.serve_choice(section(holder_mean=-2)) == ("entry", "m/best")


def test_no_holder_serves_bstar():
    assert site_leader.serve_choice(section(holder=None)) == ("entry", "m/best")
    assert site_leader.serve_choice(section(holder=None, baseline="")) is None


def test_no_bstar_keeps_the_holder():
    assert site_leader.serve_choice(section(baseline="", holder_mean=None)) == ("head", HOLDER)


def test_the_largest_lead_over_the_holder_wins_then_over_bstar_then_the_lower_hash():
    a = {"vs_holder": bound(2000, 5), "vs_baseline": bound(2000, 3)}
    b = {"vs_holder": bound(2000, 6), "vs_baseline": bound(2000, 1)}
    assert site_leader.serve_choice(section(challengers={CH1: a, CH2: b})) == ("head", CH2)
    b = {"vs_holder": bound(2000, 5), "vs_baseline": bound(2000, 4)}
    assert site_leader.serve_choice(section(challengers={CH1: a, CH2: b})) == ("head", CH2)
    assert site_leader.serve_choice(section(challengers={CH2: a, CH1: a})) == ("head", CH1)


def test_a_reveal_without_the_site_section_gives_none():
    assert site_leader.serve_choice({"state": {}, "evidence": {"heads": {}}}) is None
    assert site_leader.serve_choice({}) is None


@pytest.mark.parametrize("bad", [
    {"evidence": {"site": []}},
    {"evidence": {"site": {"holder": 3}}},
    section(challengers={CH1: {"vs_holder": {"n": True, "mean": 1}, "vs_baseline": bound(1, 1)}}),
    section(challengers={CH1: {"vs_holder": bound(2000, 1.5), "vs_baseline": bound(1, 1)}}),
    section(challengers={CH1: {"vs_holder": bound(-1, 1), "vs_baseline": bound(1, 1)}}),
])
def test_a_malformed_section_is_refused(bad):
    with pytest.raises(ValueError):
        site_leader.serve_choice(bad)


# --- the evidence on the seat world -----------------------------------------------------------

def _strip(x):
    """The evidence with the site additions removed."""
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in ("mean", "site")}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def _world():
    w = World()
    h = w.add(Head("holder", "ck-h", 10, 0.850))
    c = w.add(Head("slightly-better", "ck-c", 50, 0.857))   # ahead, not proven
    w.add(Head("worse", "ck-w", 60, 0.80))
    return w, h, c


def test_the_site_evidence_decides_nothing():
    w, h, _c = _world()
    for state in (S(h.hash, 90, ()), S()):
        heads = [x.contender() for x in w.heads.values()]
        a = seat_v5.decide(state, 100, heads, w.items, w.baseline_items, rules=seat_v5.RULES_V5_1)
        b = seat_v5.decide(state, 100, heads, w.items, w.baseline_items, rules=SITE,
                           baseline="m/best")
        assert (a.event, a.holder, a.holder_since, a.history, a.payable, a.fallback,
                a.reverted) == (b.event, b.holder, b.holder_since, b.history, b.payable,
                                b.fallback, b.reverted)
        assert "site" not in a.evidence and '"mean"' not in json.dumps(a.evidence)
        assert _strip(b.evidence) == a.evidence


def test_the_site_follows_an_unproven_leader_while_pay_stays_with_the_holder():
    w, h, c = _world()
    d = seat_v5.decide(S(h.hash, 90, ()), 100, [x.contender() for x in w.heads.values()],
                       w.items, w.baseline_items, rules=SITE, baseline="m/best")
    assert d.holder == h.hash and d.event == "hold"          # pay: the holder still
    site = d.evidence["site"]
    assert site["holder"] == h.hash and site["baseline"] == "m/best"
    vh = site["challengers"][c.hash]["vs_holder"]
    assert vh["n"] >= 1000 and vh["mean"] > 0 and not vh["passes"]
    assert vh["mean"] == seat_v5.mean_units(seat_v5.seat_bound.lower_bound(
        w.items(c.hash, h.hash), margin_units=0, n_min=0, n0=1))
    assert set(site["challengers"]) == set(w.heads) - {h.hash}
    assert site_leader.serve_choice({"state": d.state.to_reveal(), "evidence": d.evidence}) \
        == ("head", c.hash)
    # every published bound carries its point estimate
    for doc in d.evidence["heads"].values():
        for k, v in doc.items():
            if isinstance(v, dict) and "lower" in v:
                assert "mean" in v


def test_a_weak_field_serves_bstar():
    w = World(baseline_accuracy=0.90)
    h = w.add(Head("holder", "ck-h", 10, 0.85))
    w.add(Head("other", "ck-o", 20, 0.86))
    d = seat_v5.decide(S(h.hash, 90, ()), 100, [x.contender() for x in w.heads.values()],
                       w.items, w.baseline_items, rules=SITE, baseline="m/best")
    assert site_leader.serve_choice({"evidence": d.evidence}) == ("entry", "m/best")


def test_mean_units_rounds_down_and_is_none_without_items():
    from fugal_subnet import seat_bound
    b = seat_bound.lower_bound({"s": [3, -4]}, margin_units=0, n_min=0, n0=1)
    assert seat_v5.mean_units(b) == -1
    assert seat_v5.mean_units(seat_bound.lower_bound({}, margin_units=0, n_min=0, n0=1)) is None


# --- in the epoch: only from protocol v5.1.1's block ------------------------------------------

def _score(e, v511_block):
    h = hashlib.sha256(b"a").hexdigest()
    book = {h: v5_epoch.HeadFacts(h, "ck-a", "hk-a", 10, e - 1, "3" * 64)}
    return v5_epoch.score_epoch(
        epoch=e, state=S(h, e - 10, ()), heads=book, record=v5_epoch.EpochRecord(e, None, {}, (), ()),
        window=[], served=[v5_epoch.Served(h, 1, "hk-a", "ck-a", 10)], full_entries=["m/x"],
        stratum_of=lambda q: "s", burn_uid=0, first_published=lambda q: None,
        v51_block=(e - 50) * BPE, nonce=b"n", tie_of=lambda hh, hk, b: "0" * 64,
        v511_block=v511_block)


def test_the_epoch_publishes_the_site_section_only_from_the_v511_block():
    e = 300
    before = _score(e, (e + 1) * BPE).reveal[v5_epoch.SEAT_KEY]
    never = _score(e, None).reveal[v5_epoch.SEAT_KEY]
    assert json.dumps(before, sort_keys=True) == json.dumps(never, sort_keys=True)
    assert "site" not in before["evidence"] and '"mean"' not in json.dumps(before)
    after = _score(e, e * BPE).reveal[v5_epoch.SEAT_KEY]
    site = after["evidence"]["site"]
    assert site["baseline"] == "" and site["holder"] == before["state"]["holder"]
    assert _strip(after) == before
    assert site_leader.serve_choice(after) == ("head", site["holder"])   # no B*: keep it
