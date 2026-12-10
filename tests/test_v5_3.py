"""Protocol v5.3 unit tests: H=128 gating, v5.3 is not a pool era (v0.15.0), reserve
depletion alarm, watch timing."""
from __future__ import annotations

from fugal_subnet import config, exam_v5, head_v2, task_profile, v5_rules
from fugal_subnet.benchmarks import arena_sets


def test_v53_head_max_hidden_gating():
    b = 30_000 * v5_rules.BLOCKS_PER_EPOCH
    assert head_v2.HIDDEN_MAX == 64
    assert head_v2.HIDDEN_MAX_V5_3 == 128
    assert head_v2.max_hidden(29_999, b) == 64
    assert head_v2.max_hidden(30_000, b) == 128
    assert head_v2.max_hidden(30_000, None) == 64


def test_v53_is_not_a_pool_era():
    """v0.15.0: v5.3 changed only the head limit. Its epochs read the v5.2 pool and profile
    (as they ran on mainnet), and the next pool era is v5.4's, from its own block."""
    b51 = 26_784 * v5_rules.BLOCKS_PER_EPOCH
    b52 = 26_815 * v5_rules.BLOCKS_PER_EPOCH
    b54 = 27_000 * v5_rules.BLOCKS_PER_EPOCH
    assert arena_sets.era_of(26_999, b51, b52) == arena_sets.ERA_V5_2
    assert arena_sets.era_of(27_000, b51, b52) == arena_sets.ERA_V5_2
    assert arena_sets.era_of(26_999, b51, b52, b54) == arena_sets.ERA_V5_2
    assert arena_sets.era_of(27_000, b51, b52, b54) == arena_sets.ERA_V5_4
    assert task_profile.profile_for(26_999, b51, b52, b54) is task_profile.ARENA_V5_2
    assert task_profile.profile_for(27_000, b51, b52, b54) is task_profile.ARENA_V5_4
    assert arena_sets.WORDING_OF_ERA[arena_sets.ERA_V5_4] == arena_sets.WORDING_V5_2
    assert not hasattr(arena_sets, "ERA_V5_3") and not hasattr(task_profile, "ARENA_V5_3")


def test_reserve_days_remaining_detects_depletion():
    by_ds = {
        "MMLUPro": [f"q{i}" for i in range(1000)],
        "OpenTDB": [f"t{i}" for i in range(5000)],
    }
    used = {f"q{i}" for i in range(950)}  # 50 left
    weights = {"MMLUPro": 300_000, "OpenTDB": 100_000}
    res = exam_v5.reserve_days_remaining(by_ds, used, weights, exam_questions=500, epochs_per_day=20)
    # v0.15.0: the weights are shares of the live strata (0.75 / 0.25).
    # MMLUPro: 500 * 0.75 * 20 = 7500/day -> 50 / 7500 = 0.0 days
    assert res["MMLUPro"]["remaining"] == 50
    assert res["MMLUPro"]["days_left"] < 1.0
    # OpenTDB: 500 * 0.25 * 20 = 2500/day -> 5000 / 2500 = 2.0 days
    assert res["OpenTDB"]["remaining"] == 5000
    assert res["OpenTDB"]["days_left"] == 2.0
    # The burn is the mean spec size given, not the exam's candidate count.
    res = exam_v5.reserve_days_remaining(by_ds, used, weights, spec_sizes=[100, 100])
    assert res["OpenTDB"]["days_left"] == 10.0


def test_v53_block_compiled_on_finney():
    assert config.FINNEY_V5_3_BLOCK == 9689760
    assert config.FINNEY_V5_3_BLOCK % 360 == 0
    assert "FUGAL_V5_3_BLOCK" in config.CONSENSUS_ENV_INPUTS_V5
