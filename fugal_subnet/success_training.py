"""Masked success training and duplicate-grouped held-out splits."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def grouped_split(questions, seed=42):
    groups = sorted(set(questions))
    if len(groups) < 5:
        raise ValueError("need at least five distinct prompts for 60/20/20 splits")
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    a, b = int(len(groups) * .6), int(len(groups) * .8)
    membership = {q: i for i, part in enumerate((groups[:a], groups[a:b], groups[b:])) for q in part}
    return tuple(np.array([i for i, q in enumerate(questions) if membership[q] == s]) for s in range(3))


def masked_bce(logits, labels):
    mask = torch.isfinite(labels)
    if not mask.any():
        raise ValueError("split/batch has no observed success labels")
    observed = labels[mask]
    if not ((observed == 0) | (observed == 1)).all():
        raise ValueError("success labels must be 0, 1, or NaN (missing)")
    return F.binary_cross_entropy_with_logits(logits[mask], observed)


def fit(hidden, labels, train, validation, epochs=100, lr=.01, seed=42):
    if hidden.shape != (len(labels), 1024) or not np.isfinite(hidden).all():
        raise ValueError("invalid aligned embeddings")
    if labels.ndim != 2 or not np.isfinite(labels[train]).any(axis=0).all():
        raise ValueError("each model needs observed training labels")
    if not np.isfinite(labels[validation]).any(axis=0).all():
        raise ValueError("each model needs observed validation labels")
    if np.intersect1d(train, validation).size or epochs < 1:
        raise ValueError("invalid training/validation split or epochs")
    torch.manual_seed(seed)
    h = torch.tensor(hidden, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    W = torch.zeros((labels.shape[1], 1024), requires_grad=True)
    b = torch.zeros(labels.shape[1], requires_grad=True)
    optimizer = torch.optim.AdamW([W, b], lr=lr, weight_decay=1e-4)
    best, checkpoint, history = float("inf"), None, []
    for epoch in range(epochs):
        loss = masked_bce(h[train] @ W.T + b, y[train])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            val = masked_bce(h[validation] @ W.T + b, y[validation]).item()
        history.append({"epoch": epoch + 1, "train_bce": loss.item(), "validation_bce": val})
        if val < best:
            best = val
            checkpoint = (W.detach().numpy().copy(), b.detach().numpy().copy(), epoch + 1)
    return (*checkpoint, history)


# --- v0.12.0: capped heads for protocol v5 (head_v2) -------------------------------------------


def _project_rows(p, cap: float) -> None:
    """Scale every row of `p` whose L2 norm exceeds `cap` back onto it (in place)."""
    with torch.no_grad():
        norms = p.norm(dim=-1, keepdim=True) if p.dim() > 1 else p.abs()
        p.mul_(torch.clamp(cap / torch.clamp(norms, min=1e-30), max=1.0))


def _masked_mse(pred, target):
    mask = torch.isfinite(target)
    if not mask.any():
        return pred.sum() * 0
    return ((pred[mask] - target[mask]) ** 2).mean()


def fit_capped(hidden, labels, train, validation, *, hidden_units=0, log2_tokens=None,
               cap_linear=10.0, cap_hidden=4.0, epochs=300, lr=.01, seed=42,
               token_weight=.1):
    """A head under the v0.12.0 row-norm caps, by projected gradient: after
    every step each capped row is scaled back onto its cap (W rows within
    `cap_linear` for a linear head; W1, W2 and T2 rows within `cap_hidden`
    for a hidden-layer head). `hidden_units` 0 trains a linear head; H > 0 a
    format-2 head with H ReLU units. `log2_tokens` (questions x models,
    NaN where unobserved: log2 of a graded cell's output tokens) trains the
    format-2 token output T2, t2 by squared error (weight `token_weight`).

    Returns ({array name: float32 array}, selected epoch, history): W, b for
    a linear head; W1, b1, W2, b2 (and T2, t2) for a format-2 head. The
    checkpoint is the epoch with the lowest validation loss. Every row is
    within its cap in float32 too (the caller's writer checks it exactly)."""
    if hidden.shape != (len(labels), 1024) or not np.isfinite(hidden).all():
        raise ValueError("invalid aligned embeddings")
    if labels.ndim != 2 or epochs < 1 or np.intersect1d(train, validation).size:
        raise ValueError("invalid labels, epochs or split")
    torch.manual_seed(seed)
    h = torch.tensor(hidden, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    n_models = labels.shape[1]
    tok = None
    if log2_tokens is not None:
        if hidden_units <= 0:
            raise ValueError("a token output needs a hidden layer (format 2)")
        tok = torch.tensor(log2_tokens, dtype=torch.float32)
    if hidden_units > 0:
        W1 = torch.nn.Parameter(torch.randn(hidden_units, 1024) * (1.0 / 32))
        b1 = torch.nn.Parameter(torch.zeros(hidden_units))
        W2 = torch.nn.Parameter(torch.randn(n_models, hidden_units) * .1)
        b2 = torch.nn.Parameter(torch.zeros(n_models))
        params = {"W1": W1, "b1": b1, "W2": W2, "b2": b2}
        capped = {"W1": cap_hidden, "W2": cap_hidden}
        if tok is not None:
            params["T2"] = torch.nn.Parameter(torch.zeros(n_models, hidden_units))
            start = float(np.nanmean(log2_tokens)) if np.isfinite(log2_tokens).any() else 8.0
            params["t2"] = torch.nn.Parameter(torch.full((n_models,), start))
            capped["T2"] = cap_hidden

        def forward(x):
            a = torch.relu(x @ params["W1"].T + params["b1"])
            z = a @ params["W2"].T + params["b2"]
            t = a @ params["T2"].T + params["t2"] if "T2" in params else None
            return z, t
    else:
        params = {"W": torch.nn.Parameter(torch.zeros(n_models, 1024)),
                  "b": torch.nn.Parameter(torch.zeros(n_models))}
        capped = {"W": cap_linear}

        def forward(x):
            return x @ params["W"].T + params["b"], None

    optimizer = torch.optim.Adam(list(params.values()), lr=lr)

    def loss_of(idx):
        z, t = forward(h[idx])
        loss = masked_bce(z, y[idx])
        if t is not None:
            loss = loss + token_weight * _masked_mse(t, tok[idx])
        return loss

    best, checkpoint, history = float("inf"), None, []
    for epoch in range(epochs):
        loss = loss_of(train)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        for name, cap in capped.items():
            _project_rows(params[name], cap * (1 - 2 ** -20))
        with torch.no_grad():
            val = loss_of(validation).item()
        history.append({"epoch": epoch + 1, "train_loss": loss.item(), "validation_loss": val})
        if val < best:
            best = val
            checkpoint = ({k: v.detach().numpy().astype(np.float32).copy()
                           for k, v in params.items()}, epoch + 1)
    arrays, chosen = checkpoint
    for name, cap in capped.items():           # float32 rounding: stay inside the cap
        a = arrays[name].astype(np.float64)
        norms = np.linalg.norm(a, axis=1, keepdims=True)
        over = norms > cap * (1 - 2 ** -21)
        arrays[name] = np.where(over, a * (cap * (1 - 2 ** -20) / np.maximum(norms, 1e-30)),
                                a).astype(np.float32)
    return arrays, chosen, history
