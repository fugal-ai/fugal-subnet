"""The v6 training library shipped in the image (design D31, the starter trainer).

A miner's train.py may import any library the image ships; this is the one the starter
`scripts/v6/train.py` imports, so the starter fits the script limit (<= 16 KB, <= 4 KB after
zlib) and a fork changes only what it means to change. Not consensus code: no score, weight
or reveal reads it. The trainer runs it with fixed seeds and deterministic algorithms, so a
published recipe reproduces its head.

- `Data`: labels as a question x entry matrix with each cell's origin, from D28 rows
  (schema section 5: y in {0, 1}) and an embeddings table keyed by qid. "coverage" and
  "day0" cells are unbiased (drawn without regard to picks); "exam" cells are drawn toward
  disagreements.
- `fit_v6`: one hidden layer (H <= HEAD_HIDDEN_MAX) under the row-norm caps, masked BCE on
  unbiased cells plus a same-question paired loss on exam cells (exam cells add no absolute
  BCE by default: their base rates are biased by selection). Optional warm start from a
  published head (`--init`).
- `calibrate_on_coverage`: a per-entry affine correction of the output logit, fitted on
  unbiased cells only.
- `write_head` / `load_head`: the schema section 4 head file, checked by v6/head.validate.
- `train`: the whole starter recipe (load, fit, calibrate, write) in one call.
- `route`: float picks for offline evaluation only (consensus picks are v6/head's exact
  integer arithmetic).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

# isort: off
import fugal_subnet.determinism  # noqa: F401  (pins CPU dispatch before numpy / torch)
import numpy as np
import torch
import torch.nn.functional as F
# isort: on

from fugal_subnet.v6 import constants as K

UNBIASED_ORIGINS = ("coverage", "day0")
EXTRA_DIM = 3


def caps() -> float:
    from fugal_subnet import head_v2
    return float(head_v2.ROW_NORM_CAP_HIDDEN)


def label01(y) -> int:
    """A D28 label: 0 or 1 (schema section 5); ValueError for anything else."""
    if type(y) is not int or y not in (0, 1):
        raise ValueError(f"a D28 label is 0 or 1, got {y!r}")
    return y


def extra_inputs(row: dict) -> np.ndarray:
    """The three extra inputs of a question row (router_input.extra_inputs on its in_tokens)."""
    from fugal_subnet.v6 import router_input
    return np.asarray(router_input.extra_inputs(row, int(row["in_tokens"])), dtype=np.float32)


# ---------- data ----------
@dataclass
class Data:
    qids: list
    entries: list
    X: np.ndarray            # (nq, D) float32
    Y: np.ndarray            # (nq, M) float32, NaN = no label
    coverage: np.ndarray     # (nq, M) bool: the cell's label came from coverage
    cost: np.ndarray         # (nq, M) float64 dollars, NaN = unknown

    @property
    def exam(self):
        return np.isfinite(self.Y) & ~self.coverage


def data_from_rows(rows: list[dict], emb: dict, entries: list | None = None) -> Data:
    """From D28 rows ({qid, entry, y, cost_nd, origin, ...}; y in {0, 1}, schema section 5)
    and {qid: vector}. Rows of origin "coverage" or "day0" (drawn without regard to picks)
    train as unbiased cells; "exam" rows only through the paired loss."""
    qids = sorted({r["qid"] for r in rows if r["qid"] in emb})
    entries = entries or sorted({r["entry"] for r in rows})
    qi = {q: i for i, q in enumerate(qids)}
    ei = {e: j for j, e in enumerate(entries)}
    Y = np.full((len(qids), len(entries)), np.nan, np.float32)
    C = np.full_like(Y, np.nan, dtype=np.float64)
    cov = np.zeros(Y.shape, bool)
    for r in rows:
        if r["qid"] not in qi or r["entry"] not in ei:
            continue
        i, j = qi[r["qid"]], ei[r["entry"]]
        Y[i, j] = float(label01(r["y"]))
        C[i, j] = float(r["cost_nd"]) / 1e9
        cov[i, j] = r.get("origin") in UNBIASED_ORIGINS
    X = np.stack([np.asarray(emb[q], np.float32) for q in qids]) if qids else np.zeros((0, K.EMB_DIM), np.float32)
    return Data(qids, entries, X, Y, cov, C)


def grouped_folds(qids: list, k: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    order = np.arange(len(qids))
    rng.shuffle(order)
    return [np.sort(order[f::k]) for f in range(k)]


# ---------- model ----------
def _forward(p, x):
    a = torch.relu(x @ p["W1"].T + p["b1"])
    return a @ p["W2"].T + p["b2"]


def _project(p, cap):
    with torch.no_grad():
        for k in ("W1", "W2"):
            n = p[k].norm(dim=1, keepdim=True)
            p[k].mul_(torch.clamp(cap * (1 - 2 ** -20) / torch.clamp(n, min=1e-30), max=1.0))


def paired_loss(z, y, mask):
    """Mean softplus(-(z_a - z_b)) over same-question pairs with y_a = 1, y_b = 0,
    both labelled (mask). z, y, mask: (n, M)."""
    yy = torch.where(mask, y, torch.zeros_like(y))
    pos = (mask & (yy == 1)).float()
    neg = (mask & (yy == 0)).float()
    pair = pos[:, :, None] * neg[:, None, :]               # (n, M, M): a right, b wrong
    cnt = pair.sum()
    if cnt == 0:
        return z.sum() * 0
    d = z[:, :, None] - z[:, None, :]
    return (F.softplus(-d) * pair).sum() / cnt


def _bce(z, y, mask):
    if not mask.any():
        return z.sum() * 0
    return F.binary_cross_entropy_with_logits(z[mask], y[mask])


def init_params(d_in, m, hidden, seed, init: dict | None = None, entries=None):
    g = torch.Generator().manual_seed(seed)
    p = {"W1": torch.randn(hidden, d_in, generator=g) / np.sqrt(d_in),
         "b1": torch.zeros(hidden),
         "W2": torch.randn(m, hidden, generator=g) * 0.05,
         "b2": torch.zeros(m)}
    if init is not None:
        W1 = np.asarray(init["W1"], np.float32)
        if W1.shape != (hidden, d_in):
            raise ValueError(f"--init head has W1 {W1.shape}, need {(hidden, d_in)}")
        p["W1"] = torch.tensor(W1)
        p["b1"] = torch.tensor(np.asarray(init["b1"], np.float32))
        rows = {str(e): k for k, e in enumerate(init["models"])}
        for j, e in enumerate(entries or []):
            if e in rows:
                p["W2"][j] = torch.tensor(np.asarray(init["W2"], np.float32)[rows[e]])
                p["b2"][j] = float(np.asarray(init["b2"], np.float32)[rows[e]])
    return {k: torch.nn.Parameter(v.clone().float()) for k, v in p.items()}


def fit_v6(data: Data, train, val, *, hidden=64, epochs=200, lr=0.01, seed=42, pair_weight=1.0,
           exam_bce_weight=0.0, init: dict | None = None, cap: float | None = None):
    """Returns ({W1, b1, W2, b2} float32 arrays, selected epoch, history)."""
    if not 1 <= hidden <= K.HEAD_HIDDEN_MAX:
        raise ValueError(f"hidden units must be 1..{K.HEAD_HIDDEN_MAX}")
    if len(data.entries) > K.HEAD_ROWS_MAX:
        raise ValueError(f"at most {K.HEAD_ROWS_MAX} rows")
    if np.intersect1d(train, val).size:
        raise ValueError("train and validation overlap")
    cap = caps() if cap is None else cap
    torch.manual_seed(seed)
    X = torch.tensor(data.X)
    Y = torch.tensor(np.nan_to_num(data.Y, nan=0.0))
    lab = torch.tensor(np.isfinite(data.Y))
    cov = torch.tensor(data.coverage) & lab
    exam = lab & ~cov
    p = init_params(data.X.shape[1], len(data.entries), hidden, seed, init, data.entries)
    _project(p, cap)
    opt = torch.optim.Adam(list(p.values()), lr=lr)

    def loss_on(idx):
        z = _forward(p, X[idx])
        loss = _bce(z, Y[idx], cov[idx]) + pair_weight * paired_loss(z, Y[idx], exam[idx])
        if exam_bce_weight:
            loss = loss + exam_bce_weight * _bce(z, Y[idx], exam[idx])
        return loss

    tr, va = torch.tensor(train), torch.tensor(val)
    best, ckpt, hist = float("inf"), None, []
    for ep in range(epochs):
        loss = loss_on(tr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        _project(p, cap)
        with torch.no_grad():
            v = loss_on(va).item() if len(val) else loss.item()
        hist.append({"epoch": ep + 1, "train_loss": loss.item(), "validation_loss": v})
        if v < best:
            best, ckpt = v, ({k: t.detach().numpy().astype(np.float32).copy() for k, t in p.items()}, ep + 1)
    arrays, chosen = ckpt
    return _cap_f32(arrays, cap), chosen, hist


def _cap_f32(arrays, cap):
    for k in ("W1", "W2"):
        a = arrays[k].astype(np.float64)
        n = np.linalg.norm(a, axis=1, keepdims=True)
        arrays[k] = np.where(n > cap * (1 - 2 ** -21), a * (cap * (1 - 2 ** -20) / np.maximum(n, 1e-30)),
                             a).astype(np.float32)
    return arrays


def logits(arrays, X) -> np.ndarray:
    a = np.maximum(X.astype(np.float64) @ arrays["W1"].T.astype(np.float64) + arrays["b1"], 0)
    return a @ arrays["W2"].T.astype(np.float64) + arrays["b2"]


def calibrate_on_coverage(arrays, data: Data, idx, *, min_labels=20, cap=None, iters=200):
    """Per entry, logit' = a * logit + c fitted by BCE on coverage cells in `idx`;
    folded into W2 / b2 (a clipped so the W2 row stays within the cap). Entries
    with fewer than `min_labels` coverage labels are left as they are."""
    cap = caps() if cap is None else cap
    z = logits(arrays, data.X[idx])
    out = {k: v.copy() for k, v in arrays.items()}
    report = {}
    for j, e in enumerate(data.entries):
        m = data.coverage[idx, j] & np.isfinite(data.Y[idx, j])
        if m.sum() < min_labels:
            continue
        zj = torch.tensor(z[m, j])
        yj = torch.tensor(data.Y[idx, j][m].astype(np.float64))
        a = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        c = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([a, c], max_iter=iters, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(a * zj + c, yj)
            loss.backward()
            return loss
        opt.step(closure)
        av, cv = float(a.detach()), float(c.detach())
        norm = float(np.linalg.norm(out["W2"][j].astype(np.float64)))
        clipped = min(max(av, 0.0), cap * (1 - 2 ** -20) / norm) if norm > 0 else av
        if clipped != av:                       # the scale hit a bound: refit the shift alone
            av = clipped
            c2 = torch.tensor(cv, dtype=torch.float64, requires_grad=True)
            opt2 = torch.optim.LBFGS([c2], max_iter=iters, line_search_fn="strong_wolfe")

            def closure2():
                opt2.zero_grad()
                loss = F.binary_cross_entropy_with_logits(av * zj + c2, yj)
                loss.backward()
                return loss
            opt2.step(closure2)
            cv = float(c2.detach())
        out["W2"][j] = (out["W2"][j].astype(np.float64) * av).astype(np.float32)
        out["b2"][j] = np.float32(out["b2"][j] * av + cv)
        report[e] = {"scale": av, "shift": cv, "labels": int(m.sum())}
    return _cap_f32(out, cap), report


# ---------- head file (schema section 4) ----------
def input_spec(w: int = K.W_TOKENS, pool: str = K.POOLING, extra: int = K.EXTRA_INPUTS) -> str:
    return f"v6:W={w}:pool={pool}:extra={extra}"


def write_head(path, arrays, models, lam, *, provenance, spec: str | None = None) -> dict:
    """Write a v6 head (v6/head.make_head checks it: shape, row caps, lam, spec)."""
    from fugal_subnet.v6 import head as V6H

    spec = input_spec() if spec is None else spec
    d_in = int(np.asarray(arrays["W1"]).shape[1])
    z = V6H.make_head(arrays["W1"], arrays["b1"], arrays["W2"], arrays["b2"], list(models),
                      float(lam), provenance, input_spec=spec, d_in=d_in)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.savez(f, **z)
    return z


def load_head(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    from fugal_subnet.v6 import head as V6H
    if set(d) != V6H.FIELDS:
        raise ValueError(f"not a v6 head: keys {sorted(d)}")
    return d


# ---------- the dataset and day-0 labels ----------
def load_dataset(path, extra: int | None = None):
    """(rows, {qid: vector}, manifest) of a D28 dataset directory (scripts/v6/build_dataset.py).
    With `extra` 3 (default: the v6 constants' EXTRA_INPUTS) each vector is the embedding
    followed by the question's three extra inputs (embeddings.npz `extra`), the head's input
    as the input spec names it; ValueError when the dataset does not carry them."""
    extra = K.EXTRA_INPUTS if extra is None else int(extra)
    p = Path(path)
    if p.is_dir():
        p = p / "dataset_manifest.json"
    man = json.loads(p.read_text())
    base = p.parent
    rows = [json.loads(ln) for ln in (base / man["rows_file"]).read_text(encoding="utf-8").splitlines()
            if ln.strip()]
    with np.load(base / man["embeddings_file"], allow_pickle=False) as z:
        qids = [str(q) for q in z["qid"]]
        vecs = z["emb"].astype(np.float32)
        if extra:
            if "extra" not in z.files or z["extra"].shape != (len(qids), EXTRA_DIM) \
                    or not np.isfinite(z["extra"]).all():
                raise ValueError("the dataset carries no extra inputs for every question; the "
                                 "input spec needs them")
            vecs = np.concatenate([vecs, z["extra"].astype(np.float32)], axis=1)
    emb = dict(zip(qids, vecs))
    return rows, emb, man


def load_rows(path) -> list[dict]:
    """D28-format rows from a JSONL file (day-0 labels)."""
    return [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def train(matrix, output, *, init=None, day0=None, seed: int = 0, hidden: int = 64,
          epochs: int = 200, lr: float = 0.01, lam: float = 1.0, models=None,
          pair_weight: float = 1.0, exam_bce_weight: float = 0.0, calibrate: bool = True) -> dict:
    """The starter recipe: D28 rows (+ day-0 labels), a 5-fold validation split, fit_v6,
    coverage calibration, the head written to `output`. Returns a report."""
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    rows, emb, man = load_dataset(matrix)
    if day0:
        rows = rows + load_rows(day0)
    init_z = load_head(init) if init else None
    if models is None:
        models = sorted({r["entry"] for r in rows})
        if init_z is not None:
            models = sorted(set(models) | {str(m) for m in init_z["models"].tolist()})
    models = list(models)[:K.HEAD_ROWS_MAX]
    data = data_from_rows(rows, emb, models)
    if len(data.qids) < 5:
        raise ValueError("need at least five questions with embeddings")
    folds = grouped_folds(data.qids, 5, seed)
    val = folds[0]
    tr = np.setdiff1d(np.arange(len(data.qids)), val)
    arrays, epoch, hist = fit_v6(data, tr, val, hidden=hidden, epochs=epochs, lr=lr, seed=seed,
                                 pair_weight=pair_weight, exam_bce_weight=exam_bce_weight,
                                 init=init_z)
    calib = {}
    if calibrate:
        arrays, calib = calibrate_on_coverage(arrays, data, tr)
    prov = {"dataset_manifest_sha256": hashlib.sha256(
                (Path(matrix) / "dataset_manifest.json" if Path(matrix).is_dir()
                 else Path(matrix)).read_bytes()).hexdigest(),
            "seed": seed, "hidden_units": hidden, "epochs": epochs,
            "init": hashlib.sha256(Path(init).read_bytes()).hexdigest() if init else "",
            "day0": hashlib.sha256(Path(day0).read_bytes()).hexdigest() if day0 else ""}
    write_head(output, arrays, models, lam, provenance=json.dumps(prov, sort_keys=True))
    return {"rows": len(models), "questions": len(data.qids), "selected_epoch": epoch,
            "calibration": calib, "provenance": prov,
            "head_sha256": hashlib.sha256(Path(output).read_bytes()).hexdigest()}


# ---------- routing (float, offline only) ----------
def route(p_solve: np.ndarray, pick_cost: np.ndarray, lam: float) -> np.ndarray:
    """argmax_e p - lam * cost per question; ties to the lower index."""
    return np.argmax(p_solve - lam * pick_cost, axis=1)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def dumps(o) -> str:
    return json.dumps(o, indent=2, sort_keys=True)
