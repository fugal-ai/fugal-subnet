"""Regression tests: a finney miner (where protocol_for_chain is 4 and v5 runs via
activation blocks) accepts format-2 hidden-layer heads up to 128 units at startup."""
import io

import click
import numpy as np
import pytest

from fugal_subnet import config, epoch_embeddings, head_v2
from fugal_subnet import menu_state as ms
from neurons import miner


def _mlp_head(ids, hidden: int) -> bytes:
    n = len(ids)
    d = epoch_embeddings.DIM
    z = head_v2.make_head_v2(
        np.zeros((hidden, d), dtype=np.float32),
        np.zeros(hidden, dtype=np.float32),
        np.zeros((n, hidden), dtype=np.float32),
        np.zeros(n, dtype=np.float32),
        list(ids),
        "test-mlp",
        10.0,
        hidden_max=max(hidden, head_v2.HIDDEN_MAX),
    )
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


def test_finney_protocol4_with_v5_blocks_accepts_format2_up_to_128(tmp_path):
    genesis = config.FINNEY_GENESIS_HASH
    protocol = config.protocol_for_chain(genesis)
    assert protocol == 4
    v5_active = miner._v5_activation_block(genesis) is not None
    assert v5_active
    v52 = miner._v5_2_block(genesis)
    v53 = miner._v5_3_block(genesis)
    assert v52 is not None and v53 is not None

    seed_ids = list(ms.reseed_state(1).ids())[:4]

    for hidden in (64, 128):
        raw = _mlp_head(seed_ids, hidden)
        p = tmp_path / f"h{hidden}.npz"
        p.write_bytes(raw)
        assert miner._load_head_file(str(p), protocol, v53_block=v53,
                                     v5_rules_active=v5_active) == raw
        miner._startup_head_check(raw, protocol, mock=True, menu_b_block=None,
                                  v52_block=v52, v53_block=v53,
                                  v5_rules_active=v5_active)

    too_big = _mlp_head(seed_ids, 129)
    p129 = tmp_path / "h129.npz"
    p129.write_bytes(too_big)
    with pytest.raises(click.ClickException):
        miner._load_head_file(str(p129), protocol, v53_block=v53,
                              v5_rules_active=v5_active)
    with pytest.raises(click.ClickException):
        miner._startup_head_check(too_big, protocol, mock=True, menu_b_block=None,
                                  v52_block=v52, v53_block=v53,
                                  v5_rules_active=v5_active)


def test_format2_128_refused_without_v53_block_and_refused_on_pure_v4():
    seed_ids = list(ms.reseed_state(1).ids())[:4]
    h64 = _mlp_head(seed_ids, 64)
    h128 = _mlp_head(seed_ids, 128)

    # With v5 active but no v5.3 block, limit is 64.
    miner._startup_head_check(h64, 4, mock=True, menu_b_block=None,
                              v52_block=None, v53_block=None, v5_rules_active=True)
    with pytest.raises(click.ClickException):
        miner._startup_head_check(h128, 4, mock=True, menu_b_block=None,
                                  v52_block=None, v53_block=None, v5_rules_active=True)

    # On pure v4 (no v5 activation), format-2 heads are still refused.
    with pytest.raises(click.ClickException):
        miner._startup_head_check(h64, 4, mock=True, menu_b_block=None,
                                  v52_block=None, v53_block=None, v5_rules_active=False)
