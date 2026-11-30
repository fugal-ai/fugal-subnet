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


def test_finney_compiles_no_v5_1_block_yet_and_the_variable_may_not_move_it(monkeypatch):
    assert config.FINNEY_V5_1_BLOCK is None
    assert config.v5_1_block(config.FINNEY_GENESIS_HASH) is None
    monkeypatch.setattr(config, "V5_1_BLOCK_ENV", 360)
    with pytest.raises(ValueError):
        config.v5_1_block(config.FINNEY_GENESIS_HASH)
    assert config.v5_1_block("0x" + "ab" * 32) == 360


def test_a_malformed_variable_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(config, "V5_1_BLOCK_MALFORMED", "soon")
    with pytest.raises(ValueError, match="FUGAL_V5_1_BLOCK"):
        config.v5_1_block("0x" + "ab" * 32)
