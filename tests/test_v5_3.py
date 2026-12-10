"""Protocol v5.3 unit tests: H=128 gating, pool era v5.3, reserve depletion alarm, watch timing."""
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


def test_v53_pool_era_and_task_profile():
    b51 = 26_784 * v5_rules.BLOCKS_PER_EPOCH
    b52 = 26_815 * v5_rules.BLOCKS_PER_EPOCH
    b53 = 27_000 * v5_rules.BLOCKS_PER_EPOCH
    assert arena_sets.era_of(26_999, b51, b52, b53) == arena_sets.ERA_V5_2
    assert arena_sets.era_of(27_000, b51, b52, b53) == arena_sets.ERA_V5_3
    assert task_profile.profile_for(26_999, b51, b52, b53) is task_profile.ARENA_V5_2
    assert task_profile.profile_for(27_000, b51, b52, b53) is task_profile.ARENA_V5_3
    assert arena_sets.WORDING_OF_ERA[arena_sets.ERA_V5_3] == arena_sets.WORDING_V5_2
    assert "m-a-p/SuperGPQA" in arena_sets.SOURCES_V5_3
    assert arena_sets.supergpqa_v5_3 in arena_sets.CONVERTERS_V5_3
    assert arena_sets.mmlu_full_v5_3 in arena_sets.CONVERTERS_V5_3


def test_reserve_days_remaining_detects_depletion():
    by_ds = {
        "MMLUPro": [f"q{i}" for i in range(1000)],
        "OpenTDB": [f"t{i}" for i in range(5000)],
    }
    used = {f"q{i}" for i in range(950)}  # 50 left
    weights = {"MMLUPro": 300_000, "OpenTDB": 100_000}
    res = exam_v5.reserve_days_remaining(by_ds, used, weights, exam_questions=500, epochs_per_day=20)
    # Daily burn for MMLUPro = 500 * 0.3 * 20 = 3000/day -> 50 / 3000 = 0.0 days
    assert res["MMLUPro"]["remaining"] == 50
    assert res["MMLUPro"]["days_left"] < 1.0
    # Daily burn for OpenTDB = 500 * 0.1 * 20 = 1000/day -> 5000 / 1000 = 5.0 days
    assert res["OpenTDB"]["remaining"] == 5000
    assert res["OpenTDB"]["days_left"] == 5.0


def test_v53_block_compiled_on_finney():
    assert config.FINNEY_V5_3_BLOCK == 9689760
    assert config.FINNEY_V5_3_BLOCK % 360 == 0
    assert "FUGAL_V5_3_BLOCK" in config.CONSENSUS_ENV_INPUTS_V5
