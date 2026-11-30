"""Protocol v5.1's pool (v0.11.0): the v5.1 pool, its v5 view and the era each epoch reads.

The v5 pool is the v5.1 pool cut back to CAP_TOTAL's caps in the pool's order, with v5's
Ethics_justice gold (arena_sets.view_v5); an epoch before the v5.1 block reads that view
everywhere (coverage draw, exam reserve, gold), so a node on this release agrees with one
on v5's until the block. No network."""
from __future__ import annotations

import pytest

from fugal_subnet import v5_rules
from fugal_subnet.benchmarks import arena_sets, loader


def _item(key, i, *, ra_name=None, gold="1"):
    return {"question_id": f"arena_{key}_{i:05d}", "benchmark": f"arena_{key}",
            "prompt": f"p{i}", "route_text": f"r{i}", "gold": gold, "grader_id": "arena",
            "metadata": {"ra_dataset": key, "ra_name": ra_name or key}}


def test_caps_scale_with_the_total_and_keep_the_floor():
    w = {"A": 500_000, "B": 1_000}
    assert arena_sets.caps_for(w, 90_000) == {"A": 45_000, "B": arena_sets.CAP_FLOOR}
    assert arena_sets.caps_for(w, 150_000) == {"A": 75_000, "B": arena_sets.CAP_FLOOR}
    assert arena_sets.CAP_TOTAL_V5_1 > arena_sets.CAP_TOTAL


def test_the_v5_view_takes_the_first_cap_in_pool_order_per_dataset():
    w = {"A": 1_000_000}
    cap = arena_sets.caps_for(w, arena_sets.CAP_TOTAL)["A"]
    pool = [_item("A", i) for i in range(cap + 40)]
    view = arena_sets.view_v5(pool, w)
    want = sorted(pool, key=lambda q: arena_sets._order(q["question_id"]))[:cap]
    assert [q["question_id"] for q in view] == sorted(q["question_id"] for q in want)


def test_the_v5_view_restores_v5s_ethics_justice_gold_and_nothing_else():
    w = {"Ethics": 1_000_000}
    pool = [_item("Ethics", 0, ra_name="Ethics_justice", gold="1"),
            _item("Ethics", 1, ra_name="Ethics_justice", gold="0"),
            _item("Ethics", 2, ra_name="Ethics_commonsense", gold="1"),
            _item("Ethics", 3, ra_name="Ethics_virtue", gold="3")]
    got = {q["question_id"]: q["gold"] for q in arena_sets.view_v5(pool, w)}
    assert got == {pool[0]["question_id"]: "0", pool[1]["question_id"]: "1",
                   pool[2]["question_id"]: "1", pool[3]["question_id"]: "3"}
    assert pool[0]["gold"] == "1"            # the v5.1 pool itself is not changed


def test_a_justice_gold_that_is_not_true_false_is_refused():
    with pytest.raises(ValueError, match="Ethics_justice"):
        arena_sets.view_v5([_item("Ethics", 0, ra_name="Ethics_justice", gold="A")],
                           {"Ethics": 1_000_000})


def test_era_follows_the_v5_1_block():
    b = 26750 * v5_rules.BLOCKS_PER_EPOCH
    assert arena_sets.era_of(26749, b) == arena_sets.ERA_V5
    assert arena_sets.era_of(26750, b) == arena_sets.ERA_V5_1
    assert arena_sets.era_of(10**9, None) == arena_sets.ERA_V5


def test_era_pools_serve_each_epoch_its_eras_pool_and_exam_part():
    w = arena_sets.weights_ppm()
    key = sorted(w)[0]
    cap = arena_sets.caps_for(w, arena_sets.CAP_TOTAL)[key]
    pool = [_item(key, i) for i in range(cap + 25)]
    b = 26750 * v5_rules.BLOCKS_PER_EPOCH
    eras = arena_sets.EraPools(pool, b)
    before, after = eras.view(26749), eras.view(26750)
    assert len(before[0]) == cap and len(after[0]) == cap + 25
    assert set(before[1]) <= set(after[1])
    exam_before = {q for ids in before[2].values() for q in ids}
    assert exam_before and all(not arena_sets.in_coverage(q) for q in exam_before)
    assert exam_before <= {q for ids in after[2].values() for q in ids}


def test_the_td_session_reads_each_epochs_era_pool():
    from fugal_subnet.tee import td_v5
    w = arena_sets.weights_ppm()
    key = sorted(w)[0]
    cap = arena_sets.caps_for(w, arena_sets.CAP_TOTAL)[key]
    pool = [_item(key, i) for i in range(cap + 10)]
    b = 26750 * v5_rules.BLOCKS_PER_EPOCH
    s = td_v5.V5Session(v4_session=None, exam=None, first_epoch=0, pool=pool, v51_block=b)
    assert len(s.pool_for(26749)) == cap
    assert len(s.pool_for(26750)) == cap + 10
    off = td_v5.V5Session(v4_session=None, exam=None, first_epoch=0, pool=pool)
    assert len(off.pool_for(10**9)) == cap


def test_the_loader_checks_the_v5_1_pool_and_its_v5_view(monkeypatch):
    w = arena_sets.weights_ppm()
    key = sorted(w)[0]
    cap = arena_sets.caps_for(w, arena_sets.CAP_TOTAL)[key]
    pool = [_item(key, i) for i in range(cap + 5)]
    view = arena_sets.view_v5(pool)
    good51 = {"n_questions": len(pool), "content_hash": arena_sets.content_hash(pool)}
    good5 = {"n_questions": len(view), "content_hash": arena_sets.content_hash(view)}
    monkeypatch.setattr(arena_sets, "manifest_v5_1", lambda: good51)
    real_weights = arena_sets.weights_ppm()
    monkeypatch.setattr(arena_sets, "weights_ppm", lambda: real_weights)
    monkeypatch.setattr(arena_sets, "manifest", lambda: good5)
    loader._verify_against_manifest_v5(pool)
    with pytest.raises(ValueError, match="v5 view"):
        monkeypatch.setattr(arena_sets, "manifest", lambda: {**good5, "content_hash": "0" * 64})
        loader._verify_against_manifest_v5(pool)
    monkeypatch.setattr(arena_sets, "manifest", lambda: good5)
    with pytest.raises(ValueError, match="v5.1 pool"):
        loader._verify_against_manifest_v5(pool[1:])


def test_the_pinned_v5_1_manifest_records_its_v5_view_as_the_pinned_v5_pool():
    m51, m5 = arena_sets.manifest_v5_1(), arena_sets.manifest()
    assert m51["v5_view"]["content_hash"] == m5["content_hash"]
    assert m51["v5_view"]["n_questions"] == m5["n_questions"]
    assert m51["caps"]["total"] == arena_sets.CAP_TOTAL_V5_1
    assert m51["weights_ppm"] == m5["weights_ppm"]
    assert m51["n_questions"] > m5["n_questions"]
    for key, n in m5["per_dataset"].items():
        assert m51["per_dataset"][key] >= n
