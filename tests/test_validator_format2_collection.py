"""Regression (2026-12-11): the validator's collection check (_head_within_bounds)
read every head as linear, so each format-2 (hidden-layer) proof was rejected at
collection on finney, where heads are read under the v2 rules from v5.1.1's block
and H may be 128 from v5.3's. The check now reads heads as every other v5 reader."""
import ast
import io
from pathlib import Path

import numpy as np

from fugal_subnet import epoch_embeddings, head_v2
from fugal_subnet import menu_state as ms
from neurons import validator


def _mlp_head(ids, hidden: int) -> bytes:
    d = epoch_embeddings.DIM
    z = head_v2.make_head_v2(
        np.zeros((hidden, d), dtype=np.float32), np.zeros(hidden, dtype=np.float32),
        np.zeros((len(ids), hidden), dtype=np.float32), np.zeros(len(ids), dtype=np.float32),
        list(ids), "test-mlp", 10.0, hidden_max=max(hidden, head_v2.HIDDEN_MAX))
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


def test_a_format2_head_up_to_128_passes_collection_under_the_v5_3_rules():
    # What finney's epochs read now (v5.1.1 and v5.3 active): v2 rules, H up to 128.
    rules, hmax = True, head_v2.HIDDEN_MAX_V5_3
    ids = list(ms.reseed_state(1).ids())[:4]
    for hidden in (64, 128):
        assert validator._head_within_bounds(_mlp_head(ids, hidden), 4,
                                             v2_rules=rules, hidden_max=hmax) is None
    assert validator._head_within_bounds(_mlp_head(ids, 129), 4,
                                         v2_rules=rules, hidden_max=hmax) is not None


def test_without_the_v2_rules_a_format2_head_is_still_refused():
    ids = list(ms.reseed_state(1).ids())[:4]
    assert validator._head_within_bounds(_mlp_head(ids, 64), 4) is not None


def test_the_collection_call_passes_the_epochs_head_rules():
    """The bug was the call site, not the loader: every call of _head_within_bounds in
    the validator must pass v2_rules and hidden_max."""
    tree = ast.parse(Path(validator.__file__).read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", None) == "_head_within_bounds"]
    assert calls
    for call in calls:
        assert {"v2_rules", "hidden_max"} <= {k.arg for k in call.keywords}
