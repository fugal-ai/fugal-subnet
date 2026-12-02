"""The reference trainer for capped heads (v0.12.0; success_training.fit_capped,
scripts/train_head.py --v5): projected gradient keeps every row within its cap
in float32, and the heads it writes load as validators read them from the
v5.1.1 block. Synthetic, no spend."""
from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fugal_subnet import head_eval, head_v2
from fugal_subnet.success_training import fit_capped, grouped_split

ROOT = Path(__file__).resolve().parents[1]


def _task(n=400, m=3, seed=0):
    rng = np.random.default_rng(seed)
    h = rng.normal(size=(n, 1024)).astype(np.float32)
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    w = rng.normal(size=(m, 1024)) * 40                    # a loud truth: the cap must bind
    y = (h @ w.T > 0).astype(float)
    return h, y, [f"q{i}" for i in range(n)]


@pytest.mark.parametrize("hidden_units", [0, 8])
def test_rows_stay_within_their_caps_and_the_head_loads(hidden_units):
    h, y, qs = _task()
    train, val, _ = grouped_split(qs, 1)
    cap_lin, cap_hid = 2.0, 1.5
    arrays, _e, _hist = fit_capped(h, y, train, val, hidden_units=hidden_units,
                                   cap_linear=cap_lin, cap_hidden=cap_hid, epochs=60, lr=.05)
    from fractions import Fraction
    for name, cap in (("W", cap_lin), ("W1", cap_hid), ("W2", cap_hid)):
        if name in arrays:
            assert head_v2.row_over_cap(arrays[name], Fraction(cap)) is None
            assert np.linalg.norm(arrays[name].astype(np.float64), axis=1).max() > cap * .9
    if hidden_units:
        z = head_v2.make_head_v2(arrays["W1"], arrays["b1"], arrays["W2"], arrays["b2"],
                                 ["a", "b", "c"], "t", 1.0)
    else:
        z = head_v2.make_head_linear(arrays["W"], arrays["b"], ["a", "b", "c"], "t", 1.0)
    buf = io.BytesIO()
    np.savez(buf, **z)
    head = head_eval.load_head_v4(buf.getvalue(), v2_rules=True)
    assert (head.mlp is not None) == bool(hidden_units)


def test_the_cli_writes_a_format_2_head(tmp_path):
    out = tmp_path / "h.npz"
    subprocess.run([sys.executable, str(ROOT / "scripts/train_head.py"), "--synthetic", "--v5",
                    "--models", "a/x", "b/y", "--hidden-units", "4", "--epochs", "3",
                    "--n-questions", "60", "--output", str(out)], check=True, cwd=ROOT,
                   capture_output=True)
    assert head_eval.head_format(out.read_bytes()) == 2
