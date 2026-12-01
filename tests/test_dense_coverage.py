"""Protocol v5.1: dense coverage (fugal_subnet/dense_coverage.py; INVARIANTS.md
"v5.1: dense coverage"). The spec carries K coverage questions x every full
entry, each cell to one hotkey of the ring; the TD calls its cells, the
validator checks them as a set, B* counts a cell once. Before v5.1 nothing of
this exists and the spec is v5's byte for byte."""
from __future__ import annotations

import hashlib
from fractions import Fraction
from types import SimpleNamespace

import pytest

from fugal_subnet import dense_coverage as dc
from fugal_subnet import exam_v5, seat_v5, v5_epoch, v5_rules
from fugal_subnet.exam_v5 import ExamSpec

BPE = v5_rules.BLOCKS_PER_EPOCH
KEY = hashlib.sha256(b"spec-key").digest()
COVER = {"A": [f"a{i}" for i in range(400)], "B": [f"b{i}" for i in range(400)]}
MIX = {"A": 600_000, "B": 400_000}


def _ring(n=8, coldkeys=None):
    return [(f"hk{i}", f"ck{i if coldkeys is None else coldkeys[i]}") for i in range(n)]


def _entries(m=60):
    return [f"lab/e{j:02d}" for j in range(m)]


def _costs(entries, dear=None):
    # nanodollars per call: a spread like the live menu's (0.03 .. 2.4 $/1k calls)
    out = {e: 30_000 + 40_000 * j for j, e in enumerate(entries)}
    if dear:
        out.update(dear)
    return out


# --- the build ---------------------------------------------------------------------------------

def test_dense_set_is_k_questions_times_every_entry_within_each_hotkeys_budget():
    ents = _entries()
    cells = dc.build(KEY, COVER, MIX, ents, _ring(), _costs(ents))
    qs = dc.questions(cells)
    assert len(qs) == (48 * 8) // 60 == 6
    assert len(cells) == 6 * 60
    for q in qs:                                            # every full entry on every question
        assert sorted(e for qq, e, _h in cells if qq == q) == sorted(ents)
    load = {}
    for _q, _e, h in cells:
        load[h] = load.get(h, 0) + 1
    assert max(load.values()) <= dc.COVERAGE_CALLS and set(load) == {h for h, _c in _ring()}
    assert all(q[0] in "ab" for q in qs)                    # drawn from the coverage part only


def test_the_build_is_deterministic_and_keyed():
    ents = _entries()
    a = dc.build(KEY, COVER, MIX, ents, _ring(), _costs(ents))
    assert a == dc.build(KEY, COVER, MIX, list(reversed(ents)), list(reversed(_ring())),
                         _costs(ents))
    b = dc.build(hashlib.sha256(b"other").digest(), COVER, MIX, ents, _ring(), _costs(ents))
    assert dc.questions(a) != dc.questions(b)


def test_who_pays_for_the_dearest_entry_rotates_across_questions():
    ents = _entries()
    costs = _costs(ents)
    dearest = max(ents, key=lambda e: costs[e])
    cells = dc.build(KEY, COVER, MIX, ents, _ring(), costs)
    payers = {h for _q, e, h in cells if e == dearest}
    assert len(payers) >= 3                                 # not always the same hotkey


def test_the_spend_cap_shrinks_the_set_never_breaks_it():
    ents = _entries()
    # every call 5 cents: 48 calls would be $2.40 per hotkey, over the $1.10 cap
    costs = {e: 50_000_000 for e in ents}
    cells = dc.build(KEY, COVER, MIX, ents, _ring(), costs)
    spend = {}
    for _q, e, h in cells:
        spend[h] = spend.get(h, 0) + costs[e]
    assert cells and max(spend.values()) <= dc.SPEND_CAP_ND
    assert len(dc.questions(cells)) < 6


@pytest.mark.parametrize("ring,ents", [([], _entries()), (_ring(), []), (_ring(1), _entries(60))])
def test_no_ring_no_entries_or_no_budget_is_no_dense_set(ring, ents):
    assert dc.build(KEY, COVER, MIX, ents, ring, _costs(ents)) == ()


def test_cells_for_a_hotkey():
    cells = (("q1", "e1", "hk0"), ("q1", "e2", "hk1"), ("q2", "e1", "hk0"))
    assert dc.cells_for(cells, "hk0") == [("q1", "e1"), ("q2", "e1")]
    assert dc.cells_for(None, "hk0") == []


# --- the spec field ----------------------------------------------------------------------------

def _spec(coverage=None):
    return ExamSpec(epoch=7, questions=("q1",), picks={"h": ("e1",)}, baseline="e1",
                    baseline_questions=(), cells=(), ring=(("hk0", "ck0"), ("hk1", "ck1")),
                    assignment={}, coverage=coverage)


def test_a_spec_without_dense_coverage_is_v5s_json_byte_for_byte():
    s = _spec()
    assert "coverage" not in s.to_json()
    assert ExamSpec.from_json(s.to_json()) == s


def test_a_spec_with_dense_coverage_round_trips():
    s = _spec(coverage=(("c1", "e1", "hk0"), ("c1", "e2", "hk1")))
    back = ExamSpec.from_json(s.to_json())
    assert back == s and back.spec_hash() == s.spec_hash() != _spec().spec_hash()


@pytest.mark.parametrize("cov", [(("c1", "e1", "hk0"), ("c1", "e1", "hk1")),   # a cell twice
                                 (("c1", "e1", "hk9"),)])                      # not in the ring
def test_a_malformed_dense_coverage_is_refused(cov):
    with pytest.raises(ValueError):
        ExamSpec.from_json(_spec(coverage=cov).to_json())


def test_an_empty_dense_set_is_still_a_v51_spec():
    s = _spec(coverage=())
    assert '"coverage":[]' in s.to_json() and ExamSpec.from_json(s.to_json()).coverage == ()


# --- next_spec gating ---------------------------------------------------------------------------

def _next_spec(monkeypatch, v51_block, cover=COVER, v511_block=None):
    e = 300
    menu = SimpleNamespace(entries=[SimpleNamespace(id=f"m/f{i}", provisional=False)
                                    for i in range(6)]
                           + [SimpleNamespace(id="m/new", provisional=True)])
    from fugal_subnet import menu_state
    monkeypatch.setattr(menu_state, "pick_costs",
                        lambda st: {en.id: Fraction(1, 1000) for en in st.entries})
    monkeypatch.setattr(menu_state, "is_full", lambda en: not en.provisional)
    served = [v5_epoch.Served("h" * 64, i, f"hk{i}", f"ck{i}", 10) for i in range(4)]
    decision = seat_v5.SeatDecisionV5(e, "empty", None, None, (), ())
    spec, _c = v5_epoch.next_spec(
        epoch=e, nonce=b"n", decision=decision, heads={}, served=served, loaded={},
        state_menu=menu, hidden_of=lambda qs: list(qs),
        by_dataset={"d": [f"q{i}" for i in range(600)]}, weights_ppm={"A": 1, "B": 1, "d": 1},
        baseline="m/f0", first_published=lambda q: None, v51_block=v51_block,
        cover_by_dataset=cover, v511_block=v511_block)
    return spec


def test_next_spec_carries_dense_coverage_only_from_v511(monkeypatch):
    assert _next_spec(monkeypatch, None).coverage is None            # v5: none
    # v5.1 alone (v0.11.0): none, byte for byte v0.11.0's spec
    assert _next_spec(monkeypatch, 300 * BPE).coverage is None
    # the v5.1.1 block after the spec's epoch: still none
    assert _next_spec(monkeypatch, 300 * BPE, v511_block=400 * BPE).coverage is None
    spec = _next_spec(monkeypatch, 300 * BPE, v511_block=301 * BPE)   # v5.1.1 for the spec's epoch
    assert spec.coverage
    assert {e for _q, e, _h in spec.coverage} == {f"m/f{i}" for i in range(6)}  # full only
    assert len(dc.questions(spec.coverage)) == (48 * 4) // 6


def test_next_spec_without_the_coverage_part_builds_no_dense_set(monkeypatch):
    assert _next_spec(monkeypatch, 300 * BPE, cover=None, v511_block=300 * BPE).coverage is None


# --- B*: one vote per cell from v5.1 -------------------------------------------------------------

def _rec(epoch, coverage):
    return v5_epoch.EpochRecord(epoch=epoch, spec=None, costs_nd={}, votes=(),
                                coverage=tuple(coverage))


def _v(epoch, q, e, ck, y, cost=1000):
    return exam_v5.Vote(epoch=epoch, qid=q, entry=e, hotkey=f"hk-{ck}", coldkey=ck, y=y,
                        cost_nd=cost, failed=False)


def test_baseline_counts_a_v511_cell_once_at_its_coldkeys_median():
    e = 300
    recs = [_rec(e, [_v(e, "q", "m", "ck1", 10000, 1000), _v(e, "q", "m", "ck2", 0, 3000),
                     _v(e, "q", "m", "ck3", 10000, 2000)])]
    rules = v5_epoch.WindowRules(deciding_epoch=e, v51_block=e * BPE, v511_block=e * BPE)
    t = v5_epoch.baseline_table(recs, ["m"], rules)["m"]
    assert t["n"] == 1 and t["accuracy"] == 1 and t["cost_nd"] == 2000
    # v5.1 alone (v0.11.0's reading): one vote per coldkey, as before
    t51 = v5_epoch.baseline_table(
        recs, ["m"], v5_epoch.WindowRules(deciding_epoch=e, v51_block=e * BPE))["m"]
    assert t51["n"] == 3
    # v5's reading (before the block): one vote per coldkey
    t5 = v5_epoch.baseline_table(recs, ["m"], v5_epoch.WindowRules(deciding_epoch=e))["m"]
    assert t5["n"] == 3 and t5["accuracy"] == Fraction(2, 3) and t5["cost_nd"] == 2000


def test_baseline_before_v51_is_unchanged():
    recs = [_rec(10, [_v(10, "q", "m", "ck1", 10000), _v(10, "q2", "m", "ck1", 0)])]
    assert v5_epoch.baseline_table(recs, ["m"]) == v5_epoch.baseline_table(recs, ["m"], None)
    assert v5_epoch.baseline_table(recs, ["m"])["m"]["n"] == 2


# --- sizing (the numbers in INVARIANTS.md) --------------------------------------------------------

@pytest.mark.parametrize("hotkeys,entries", [(8, 60), (6, 60), (12, 60), (8, 72)])
def test_every_full_entry_reaches_b_star_min_pairs_within_the_window(hotkeys, entries):
    k = (dc.COVERAGE_CALLS * hotkeys) // entries
    per_window = k * v5_epoch.WINDOW_EPOCHS        # labels per entry in the window
    assert per_window >= v5_epoch.BASELINE_MIN_PAIRS
    # epochs to B*'s minimum from an empty window (cold start)
    assert -(-v5_epoch.BASELINE_MIN_PAIRS // k) <= v5_epoch.WINDOW_EPOCHS


def test_one_helper_gates_dense_coverage_everywhere(monkeypatch):
    # v0.11.1 re-gates dense coverage to its own block by changing only
    # dense_coverage.active: with it off, a v5.1 epoch builds no dense set and
    # B* reads per coldkey, as before.
    monkeypatch.setattr(dc, "active", lambda epoch, block: False)
    assert _next_spec(monkeypatch, 300 * BPE).coverage is None
    e = 300
    recs = [_rec(e, [_v(e, "q", "m", "ck1", 10000), _v(e, "q", "m", "ck2", 0)])]
    rules = v5_epoch.WindowRules(deciding_epoch=e, v51_block=e * BPE)
    assert v5_epoch.baseline_table(recs, ["m"], rules)["m"]["n"] == 2


def test_the_gate_today_is_v51s_block():
    assert dc.active(300, 300 * BPE) and not dc.active(299, 300 * BPE)
    assert not dc.active(300, None)
