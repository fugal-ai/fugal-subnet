"""v0.12.0: a miner whose linear head is over the row-norm cap is warned at startup
(validators refuse it from the v5.1.1 block), not refused before the block."""
import click
from click.testing import CliRunner

from fugal_subnet import head_v2, menu_state


def _head(scale):
    import io

    import numpy as np

    from tests import v4_world
    ids = [e.id for e in menu_state.load_seed().entries]
    coord = {e: i for i, e in enumerate(ids)}
    data = v4_world.seat_head_bytes({e: 0.9 for e in coord}, coord, "t")
    if scale is None:
        return data
    import zipfile
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        arrays = {n[:-4]: np.load(io.BytesIO(z.read(n)), allow_pickle=False) for n in z.namelist()}
    W = arrays["W"].astype(np.float64)
    W *= scale / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-30)
    arrays["W"] = W.astype(arrays["W"].dtype)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _run(data):
    import neurons.miner as m

    @click.command()
    def c():
        m._startup_head_check(data, 5, mock=True, menu_b_block=None)
    return CliRunner().invoke(c)


def test_an_over_cap_head_is_warned_not_refused():
    r = _run(_head(float(head_v2.ROW_NORM_CAP_LINEAR) * 3))
    assert r.exit_code == 0, r.output
    assert "above the cap" in r.output and "train_head.py --v5" in r.output


def test_a_capped_head_gets_no_warning():
    r = _run(_head(float(head_v2.ROW_NORM_CAP_LINEAR) * 0.5))
    assert r.exit_code == 0, r.output
    assert "above the cap" not in r.output
