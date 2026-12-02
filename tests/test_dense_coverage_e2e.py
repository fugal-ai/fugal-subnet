"""v5.1 dense coverage end to end: the real TD path (tee/harness, td_v5.coverage_plan)
calls the dense cells the spec assigns this hotkey, and the validator's real
checks (validator._v5_expected -> tee/verify._v5_coverage_check) accept exactly
those cells as a set, several entries on one question included. No network,
no spend: fake model calls, a mock attestation."""
from __future__ import annotations

import dataclasses

import pytest

from fugal_subnet.tee import td_v5
from tests import menu_fixtures as mf
from tests import test_v5_proof_e2e as e2e
from tests.test_harness_v4 import FIXTURE_IDS, HOTKEY

OTHER = e2e.OTHER
DENSE = (("q10", FIXTURE_IDS[0], HOTKEY), ("q10", FIXTURE_IDS[1], HOTKEY),
         ("q11", FIXTURE_IDS[0], HOTKEY), ("q11", FIXTURE_IDS[2], OTHER))


@pytest.fixture(autouse=True)
def _small_menus(monkeypatch):
    mf.allow_small_menus(monkeypatch)


def _dense_spec(coverage=DENSE):
    return dataclasses.replace(e2e._spec(), coverage=tuple(sorted(coverage)))


def test_the_td_calls_its_dense_cells_and_the_validator_accepts_them(monkeypatch):
    spec = _dense_spec()
    proof, head, pool, state = e2e._td_proof(monkeypatch, spec)
    got = sorted((r.question_id, r.routed_model) for r in proof.exploration_results)
    mine = sorted((q, e) for q, e, h in DENSE if h == HOTKEY)
    provisional = {e.id for e in state.entries if e.provisional}
    scattered = sorted((q, e) for q, e in e2e.COVERAGE.items() if e in provisional)
    assert got == sorted(mine + scattered)
    assert ("q11", FIXTURE_IDS[2]) not in got                 # another hotkey's dense cell
    checked, exp = e2e._validator_check(monkeypatch, proof, head, pool, state, spec)
    assert exp.dense_cells == frozenset(mine)
    assert checked.status == "valid", checked


def test_dense_cells_of_another_assignment_are_refused(monkeypatch):
    proof, head, pool, state = e2e._td_proof(monkeypatch, _dense_spec())
    other = _dense_spec(coverage=[(q, e, OTHER if h == HOTKEY else HOTKEY) for q, e, h in DENSE])
    checked, _exp = e2e._validator_check(monkeypatch, proof, head, pool, state, other)
    assert checked.status == "invalid"


def test_a_spec_without_dense_coverage_keeps_the_scattered_draw(monkeypatch):
    spec = e2e._spec()
    proof, head, pool, state = e2e._td_proof(monkeypatch, spec)
    assert sorted((r.question_id, r.routed_model) for r in proof.exploration_results) == \
        sorted(e2e.COVERAGE.items())
    checked, exp = e2e._validator_check(monkeypatch, proof, head, pool, state, spec)
    assert exp.dense_cells is None and checked.status == "valid"


def test_coverage_plan_keeps_only_pool_and_menu_cells_and_provisional_scattered():
    state = type("S", (), {})()
    E = dataclasses.make_dataclass(
        "E", ["id", "provisional", ("rev", int, 1), ("joined_epoch", int, 0),
              ("scored_from", int, 0), ("explore_pairs", int, 500)])
    state.entries = [E("m/a", False), E("m/p", True)]
    state.ids = lambda: ("m/a", "m/p")
    spec = type("Sp", (), {})()
    spec.coverage = (("c1", "m/a", "hk"), ("c1", "m/gone", "hk"), ("cX", "m/a", "hk"),
                     ("c2", "m/a", "other"))
    pool = [{"question_id": "c1"}, {"question_id": "c2"}, {"question_id": "s1"},
            {"question_id": "s2"}]
    import fugal_subnet.tee.td_v5 as t
    orig = t.coverage_v5
    try:
        t.coverage_v5 = lambda *a, **k: {"s1": "m/a", "s2": "m/p"}
        dense, scattered = td_v5.coverage_plan(b"n", pool, set(), state, "hk", spec=spec)
        assert dense == [("c1", "m/a")]                   # not cX (off pool) nor m/gone
        assert scattered == {"s2": "m/p"}                  # provisional only
        dense, scattered = td_v5.coverage_plan(b"n", pool, set(), state, "hk", spec=None)
        assert dense == [] and scattered == {"s1": "m/a", "s2": "m/p"}
    finally:
        t.coverage_v5 = orig
