"""v0.13.0 wiring on the miner: with a v5.2 block on its chain, the TD's menu reader
re-seeds at R (as every validator's) and the startup head check reads the v5.2 seed, the
menu from R; without one both are as before."""
import io

import click
import numpy as np
import pytest

from fugal_subnet import config, head_v2, v5_rules
from fugal_subnet import menu_rules as mr
from fugal_subnet import menu_state as ms

GENESIS = "0x" + "cd" * 32
BPE = v5_rules.BLOCKS_PER_EPOCH


@pytest.fixture
def blocks(monkeypatch):
    def set_(v52):
        monkeypatch.setattr(config, "V5_1_BLOCK_ENV", 100 * BPE)
        monkeypatch.setattr(config, "V5_1_1_BLOCK_ENV", 100 * BPE)
        monkeypatch.setattr(config, "V5_2_BLOCK_ENV", v52)
    return set_


def _head(ids) -> bytes:
    n = len(ids)
    from fugal_subnet import epoch_embeddings as ee
    z = head_v2.make_head_linear(np.zeros((n, ee.DIM)), np.zeros(n), list(ids), "t", 1.0)
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


def test_the_td_reader_re_seeds_at_R_only_with_the_block(blocks):
    from neurons import miner

    blocks(None)
    off = miner._v4_reader_params(GENESIS)
    assert off == mr.menu_params_v51(ms.READER_PARAMS, 100 * BPE)
    blocks(200 * BPE)
    on = miner._v4_reader_params(GENESIS)
    assert on.reseeds(200) and not on.reseeds(201)


def test_the_startup_head_check_reads_the_v5_2_seed_with_the_block():
    from neurons import miner

    seed_ids = list(ms.reseed_state(1).ids())
    v4_ids = list(ms.load_seed().ids())
    only_v4 = [i for i in v4_ids if i not in seed_ids][:3]
    good, old = _head(seed_ids[:3]), _head(only_v4)
    miner._startup_head_check(good, 5, mock=True, menu_b_block=None, v52_block=200 * BPE)
    with pytest.raises(click.ClickException, match="no row for any entry"):
        miner._startup_head_check(old, 5, mock=True, menu_b_block=None, v52_block=200 * BPE)
    miner._startup_head_check(old, 5, mock=True, menu_b_block=None, v52_block=None)


def test_a_head_needs_a_row_for_one_seed_entry_not_for_every_one():
    """The start-up check refuses a head only when it has no row for ANY entry of the
    v5.2 seed (head_eval.v4_head_verdict): a head trained on the published menu, with no
    row for the entries new in the seed, starts; those entries are just never picked."""
    from neurons import miner

    seed = ms.reseed_state(1)
    published = {e.id for e in seed.entries if e.pick is not None}
    new = [i for i in seed.ids() if i not in published]
    assert new                                                # the shipped seed has some
    old_only = _head(sorted(published)[:4])
    miner._startup_head_check(old_only, 5, mock=True, menu_b_block=None, v52_block=200 * BPE)
    miner._startup_head_check(_head(new[:1]), 5, mock=True, menu_b_block=None,
                              v52_block=200 * BPE)
