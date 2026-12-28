"""The v6 starter-trainer pieces, for the offline tools (pilot, train_head.py --v6).

The library itself ships in the image as `fugal_subnet/v6/trainlib.py` (a miner's train.py
imports it there, D31); this module re-exports it under the names the offline tools use.
"""
from __future__ import annotations

from fugal_subnet.v6 import constants as K
from fugal_subnet.v6.trainlib import (  # noqa: F401
    EXTRA_DIM,
    UNBIASED_ORIGINS,
    Data,
    calibrate_on_coverage,
    caps,
    data_from_rows,
    extra_inputs,
    fit_v6,
    grouped_folds,
    init_params,
    input_spec,
    label01,
    load_dataset,
    load_head,
    logits,
    paired_loss,
    route,
    sigmoid,
    train,
    write_head,
)

HIDDEN_MAX = K.HEAD_HIDDEN_MAX
ROWS_MAX = K.HEAD_ROWS_MAX
DIM = K.EMB_DIM


def lam_max() -> float:
    return float(K.HEAD_LAM_MAX)


def write_head_v6(path, arrays, models, lam, *, spec, backbone_revision, provenance) -> dict:
    """`trainlib.write_head`, refusing a backbone revision other than the pinned one."""
    from fugal_subnet.v6 import backbone
    if str(backbone_revision) != backbone.REVISION:
        raise ValueError(f"a v6 head names the pinned backbone revision {backbone.REVISION}")
    return write_head(path, arrays, models, lam, provenance=provenance, spec=spec)


def load_head_v6(path) -> dict:
    return load_head(path)
