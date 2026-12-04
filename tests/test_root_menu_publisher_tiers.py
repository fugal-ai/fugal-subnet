"""v0.12.4: the root's MenuPublisher checks its own menu under the gated v5.1.1 rules.

Without them (READER_PARAMS: tiers closed) the root refused its own menu adopting the
tiered lab and host list serial 2 at e00026788 (2026-12-03), and the menu stopped there."""
import inspect

from fugal_subnet import menu_rules as mr
from fugal_subnet import menu_state as ms


def test_the_root_publisher_gets_the_gated_reader_params():
    import neurons.validator as v
    src = inspect.getsource(v)
    i = src.index("publisher = (mp.MenuPublisher(")
    block = src[i:i + 400]
    # v0.13.0: the publisher reads the node's own reader params, the gated v5.1.1 rules
    # with the v5.2 re-seed (menu_rules.reseed_params; unchanged while v5.2 is off)
    assert "params=reader_params" in block
    j = src.index("    reader_params = mr.reseed_params(")
    assert "mr.menu_params_v51(ms.READER_PARAMS, v511_block)" in src[j:j + 200]
    assert src.count("reader_params=reader_params,") == 1      # the node's own reader


def test_the_gated_params_open_tiers_from_the_v511_block_and_defaults_do_not():
    from fugal_subnet import v5_rules
    block = 26_784 * v5_rules.BLOCKS_PER_EPOCH
    gated = mr.menu_params_v51(ms.READER_PARAMS, block)
    first = v5_rules.first_epoch(block)
    assert gated.tiers(first) and gated.tiers(first + 10) and not gated.tiers(first - 1)
    assert not ms.READER_PARAMS.tiers(first + 10)   # the default the publisher used to get
