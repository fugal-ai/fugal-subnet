"""Protocol v5.1's switch (fugal_subnet/v5_rules.py, config.v5_1_block)."""
import pytest

from fugal_subnet import config, v5_rules


def test_off_until_a_block_is_given():
    assert v5_rules.first_epoch(None) is None
    assert not v5_rules.active(10**9, None)


def test_first_epoch_is_the_boundary_epoch():
    bpe = v5_rules.BLOCKS_PER_EPOCH
    b = 26750 * bpe
    assert v5_rules.first_epoch(b) == 26750
    assert not v5_rules.active(26749, b)
    assert v5_rules.active(26750, b)
    assert v5_rules.active(26751, b)


@pytest.mark.parametrize("bad", [1, -360, "9630000", 9630000.0])
def test_a_block_that_is_not_a_boundary_int_is_refused(bad):
    with pytest.raises(ValueError):
        v5_rules.first_epoch(bad)


def test_finney_compiles_the_v5_1_block_and_the_variable_may_not_move_it(monkeypatch):
    assert config.FINNEY_V5_1_BLOCK == 9_642_240          # v0.12.0's one switch
    assert config.v5_1_block(config.FINNEY_GENESIS_HASH) == 9_642_240
    monkeypatch.setattr(config, "V5_1_BLOCK_ENV", 360)
    with pytest.raises(ValueError):
        config.v5_1_block(config.FINNEY_GENESIS_HASH)
    assert config.v5_1_block("0x" + "ab" * 32) == 360


def test_a_malformed_variable_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(config, "V5_1_BLOCK_MALFORMED", "soon")
    with pytest.raises(ValueError, match="FUGAL_V5_1_BLOCK"):
        config.v5_1_block("0x" + "ab" * 32)


# v0.11.1: protocol v5.1.1's block (dense coverage, request updates, host tiers).
def test_finney_compiles_the_v5_1_1_block_and_the_variable_may_not_move_it(monkeypatch):
    assert config.FINNEY_V5_1_1_BLOCK == config.FINNEY_V5_1_BLOCK == 9_642_240
    assert config.v5_1_1_block(config.FINNEY_GENESIS_HASH) == 9_642_240
    monkeypatch.setattr(config, "V5_1_1_BLOCK_ENV", 720)
    with pytest.raises(ValueError):
        config.v5_1_1_block(config.FINNEY_GENESIS_HASH)
    assert config.v5_1_1_block("0x" + "ab" * 32) == 720


def test_a_malformed_v5_1_1_variable_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(config, "V5_1_1_BLOCK_MALFORMED", "soon")
    with pytest.raises(ValueError, match="FUGAL_V5_1_1_BLOCK"):
        config.v5_1_1_block("0x" + "ab" * 32)


def test_the_v5_1_1_gates_follow_their_own_block_not_v5_1s():
    from fugal_subnet import dense_coverage
    from fugal_subnet import menu_rules as mr

    bpe = v5_rules.BLOCKS_PER_EPOCH
    # v5.1 at epoch 100, v5.1.1 at epoch 200: between them every v0.11.1 rule is off.
    for epoch in (100, 150, 199):
        assert v5_rules.active(epoch, 100 * bpe)
        assert not dense_coverage.active(epoch, 200 * bpe)
        assert not mr.repin_active(epoch, 200 * bpe)
        assert not mr.tier_active(epoch, 200 * bpe)
    assert dense_coverage.active(200, 200 * bpe)
    assert mr.repin_active(200, 200 * bpe) and mr.tier_active(200, 200 * bpe)
    # unset: off for good
    assert not dense_coverage.active(10**6, None)
    from fugal_subnet import menu_state as ms
    assert mr.menu_params_v51(ms.READER_PARAMS, None) is ms.READER_PARAMS


def test_the_validator_refuses_a_v5_1_1_block_before_v5_1s():
    """v0.12.0 ships v5.1 and v5.1.1 as one switch: equal blocks are allowed, earlier is refused."""
    import inspect

    import neurons.validator as v
    src = inspect.getsource(v)
    assert "if v511_block < v51_block:" in src
    assert "v511_block = (v511_fn(genesis) if callable(v511_fn) and v51_block is not None" in src
