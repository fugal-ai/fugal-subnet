"""v0.12.0 fast joins (docs/INVARIANTS.md, "v0.12.0: a new entry is examined the epoch
after it joins"): the drawn coverage a newly full entry keeps until it has
PROPOSAL_USEFUL_MIN_PAIRS pairs (dense_coverage.keeps_drawn, td_v5.coverage_plan), held
exact on both sides (the real TD path and the validator's real check). No network, no
spend: fake model calls, a mock attestation."""
from __future__ import annotations

import dataclasses

import pytest

from fugal_subnet import dense_coverage
from fugal_subnet import menu_state as ms
from fugal_subnet.tee import td_v5
from tests import menu_fixtures as mf
from tests import test_v5_proof_e2e as e2e
from tests.test_harness_v4 import FIXTURE_IDS, HOTKEY

YOUNG = FIXTURE_IDS[2]               # lab-b/model-two: the e2e draw sends q10 to it


@pytest.fixture(autouse=True)
def _small_menus(monkeypatch):
    mf.allow_small_menus(monkeypatch)


# --- which entries keep their drawn coverage ---------------------------------------------


def test_keeps_drawn_is_provisional_or_newly_full_under_the_useful_pairs():
    n = ms.PROPOSAL_USEFUL_MIN_PAIRS
    seed = mf.entry(joined_epoch=50, scored_from=50, explore_pairs=0)
    young = mf.entry(joined_epoch=90, scored_from=92, explore_pairs=n - 1)
    grown = dataclasses.replace(young, explore_pairs=n)
    repinned = dataclasses.replace(young, rev=2)
    prov = mf.entry(joined_epoch=90, scored_from=ms.PROVISIONAL, explore_pairs=0)
    assert dense_coverage.keeps_drawn(prov)
    assert dense_coverage.keeps_drawn(young)
    assert not dense_coverage.keeps_drawn(grown)          # reached the useful pairs
    assert not dense_coverage.keeps_drawn(seed)           # never joined by a proposal
    assert not dense_coverage.keeps_drawn(repinned)       # a re-pin is not a new entry


def _young_state(explore_pairs=10):
    base = mf.state()
    entries = tuple(dataclasses.replace(e, joined_epoch=90, scored_from=92,
                                        explore_pairs=explore_pairs) if e.id == YOUNG else e
                    for e in base.entries)
    return dataclasses.replace(base, entries=entries)


def _with_previous(monkeypatch, previous):
    real = e2e._inputs
    monkeypatch.setattr(e2e, "_inputs", lambda pool, **over: real(pool, previous=previous, **over))


def _dense_spec(coverage):
    return dataclasses.replace(e2e._spec(), coverage=tuple(sorted(coverage)))


def test_a_newly_full_entry_keeps_its_drawn_cells_and_the_validator_expects_them(monkeypatch):
    _with_previous(monkeypatch, _young_state())
    dense = (("q11", FIXTURE_IDS[0], HOTKEY), ("q11", FIXTURE_IDS[1], HOTKEY))
    spec = _dense_spec(dense)
    proof, head, pool, state = e2e._td_proof(monkeypatch, spec)
    got = sorted((r.question_id, r.routed_model) for r in proof.exploration_results)
    # q11's drawn cell is on a seed entry (dropped); q10's on the young one (kept)
    assert got == sorted([("q11", FIXTURE_IDS[0]), ("q11", FIXTURE_IDS[1]), ("q10", YOUNG)])
    checked, exp = e2e._validator_check(monkeypatch, proof, head, pool, state, spec)
    assert exp.v4.coverage == {"q10": YOUNG}
    assert checked.status == "valid", checked


def test_a_grown_entry_is_back_to_dense_cells_only(monkeypatch):
    _with_previous(monkeypatch, _young_state(explore_pairs=ms.PROPOSAL_USEFUL_MIN_PAIRS))
    spec = _dense_spec((("q11", FIXTURE_IDS[0], HOTKEY),))
    proof, head, pool, state = e2e._td_proof(monkeypatch, spec)
    got = sorted((r.question_id, r.routed_model) for r in proof.exploration_results)
    assert got == [("q11", FIXTURE_IDS[0])]
    checked, _exp = e2e._validator_check(monkeypatch, proof, head, pool, state, spec)
    assert checked.status == "valid", checked


def test_a_drawn_cell_that_is_also_a_dense_cell_is_answered_once(monkeypatch):
    _with_previous(monkeypatch, _young_state())
    spec = _dense_spec((("q10", YOUNG, HOTKEY), ("q11", FIXTURE_IDS[0], HOTKEY)))
    proof, head, pool, state = e2e._td_proof(monkeypatch, spec)
    got = [(r.question_id, r.routed_model) for r in proof.exploration_results]
    assert sorted(got) == sorted([("q10", YOUNG), ("q11", FIXTURE_IDS[0])])
    checked, exp = e2e._validator_check(monkeypatch, proof, head, pool, state, spec)
    assert exp.v4.coverage == {}
    assert checked.status == "valid", checked


def test_without_a_dense_spec_the_drawn_coverage_is_unchanged(monkeypatch):
    """Before the v5.1.1 block a spec has no dense set: the whole draw, as before."""
    _with_previous(monkeypatch, _young_state())
    spec = e2e._spec()
    proof, head, pool, state = e2e._td_proof(monkeypatch, spec)
    assert sorted((r.question_id, r.routed_model) for r in proof.exploration_results) == \
        sorted(e2e.COVERAGE.items())
    dense, scattered = td_v5.coverage_plan(b"n", pool, set(), state, HOTKEY, spec=spec)
    assert dense == []
