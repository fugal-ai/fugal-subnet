#!/usr/bin/env python3
"""Train independent success heads. Missing labels are NaN, never failures.

Real matrices require explicit model column IDs and either questions or a profile
cache. Export is offline; live admission additionally requires the reviewed
benchmark manifest. --synthetic is test-only and cannot produce a deployable bundle.

--v5 (v0.12.0) writes a protocol v5 head instead: rows keyed by menu entry id
(--models), the head's own --lam, no token manifest, every row within the
row-norm caps validators enforce from the v5.1.1 block (projected gradient,
success_training.fit_capped). --hidden-units 0 is a linear head (format 1);
H in 1..64 a hidden-layer head (format 2, head_v2). --tokens FILE.npz (key
`out_tokens`, questions x models, NaN where no graded cell) adds format 2's
per-question token output, trained on log2 of the output tokens; the pick then
prices each entry on each question at its predicted tokens. This is the
reference trainer miners start from.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# isort: off
import fugal_subnet.determinism  # noqa: E402,F401
import numpy as np  # noqa: E402

# isort: on
from fugal_subnet.success_training import fit, grouped_split  # noqa: E402
from fugal_subnet.vendor import success_contract as contract  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--matrix")
    src.add_argument("--synthetic", action="store_true")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--manifest", help="Token observation manifest")
    p.add_argument("--hidden-states", help="Profile-tagged .npz cache")
    p.add_argument("--prices", default=str(Path(__file__).resolve().parents[1] / "data/models.json"))
    p.add_argument("--output", default="data/head.npz")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-questions", type=int, default=300)
    p.add_argument("--v5", action="store_true",
                   help="Write a capped protocol v5 head (rows by entry id; v0.12.0 caps)")
    p.add_argument("--hidden-units", type=int, default=0,
                   help="--v5: 0 for a linear head, 1..64 for a hidden-layer head (format 2)")
    p.add_argument("--tokens", help="--v5 with --hidden-units: .npz with out_tokens "
                                    "(questions x models, NaN unobserved)")
    p.add_argument("--lam", type=float, default=1.0, help="--v5: the head's own lam")
    p.add_argument("--lr", type=float, default=.01)
    args = p.parse_args()
    if args.v5:
        return main_v5(p, args)
    if args.synthetic and args.manifest:
        # It used to be silently ignored, which made the documented commands
        # look like they built a v2-scoreable test head. They never did.
        p.error("--synthetic heads carry a test-only token manifest by design and can "
                "never be scored or deployed; drop --manifest (it is for --matrix)")
    # Before the expensive part (embedding every question): a model the price
    # table does not name used to surface as a bare KeyError after training.
    priced = {r["id"] for r in json.loads(Path(args.prices).read_text())}
    unpriced = [m for m in args.models if m not in priced]
    if unpriced:
        p.error(f"{', '.join(unpriced)} not in --prices {args.prices}; protocol v2 models "
                "need --prices data/models_v2.json")
    if args.synthetic:
        rng = np.random.default_rng(args.seed)
        questions = [f"test-only-{i}" for i in range(args.n_questions)]
        h = rng.normal(size=(len(questions), 1024)).astype(np.float32)
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        y = rng.integers(0, 2, (len(h), len(args.models))).astype(float)
        manifest = {"version": "fugal-token-statistics-v1", "profile_id": contract.PROFILE_ID,
                    "status": "synthetic-test-only", "sources": ["synthetic"],
                    "worker_profile": "synthetic; no worker calls",
                    "models": [{"id": m, "samples": len(h), "mean_in_tokens": 10.,
                                "mean_out_tokens": 10.} for m in args.models]}
        provenance = "synthetic-test-only"
    else:
        if not args.manifest:
            p.error("--manifest is required; missing token observations block export")
        with np.load(args.matrix, allow_pickle=False) as z:
            if list(z["models"]) != args.models:
                p.error("matrix model-column alignment mismatch")
            questions = list(z["questions"].astype(str))
            y = z["matrix"].astype(float)
        if args.hidden_states:
            h = contract.load_cache(args.hidden_states, questions)
        else:
            from fugal_subnet.backbone import compute_hidden_states
            h = compute_hidden_states(questions)
        manifest = json.loads(Path(args.manifest).read_text())
        contract.validate_manifest(manifest)
        provenance = json.dumps({"matrix_sha256": contract.file_hash(args.matrix), "seed": args.seed})
    train, val, test = grouped_split(questions, args.seed)
    W, b, epoch, history = fit(h, y, train, val, epochs=args.epochs, seed=args.seed)
    z = contract.make_head(W, b, args.models, manifest, provenance)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **z)
    contract.check_manifest(contract.load(path.read_bytes()), manifest)
    prices = {r["id"]: (r["in"] / 1e6, r["out"] / 1e6) for r in json.loads(Path(args.prices).read_text())}
    cost = contract.estimated_cost(z, prices)
    picked = contract.rank(contract.predictions(W, b, h[test]), cost, 1.0)[:, 0]
    chosen = y[test][np.arange(len(test)), picked]
    report = {"selected_epoch": epoch,
              "routing_lambda": 1.0, "price_sha256": contract.file_hash(args.prices),
              "routed_observed_labels": int(np.isfinite(chosen).sum()),
              "routed_accuracy": float(np.nanmean(chosen)) if np.isfinite(chosen).any() else None,
              "routed_estimated_cost": float(cost[picked].mean()), "history": history,
              "splits": {k: v.tolist() for k, v in zip(("train", "validation", "test"), (train, val, test))},
              "test_brier": float(np.nanmean((contract.predictions(W, b, h[test]) - y[test]) ** 2)),
              "provenance": provenance, "head_sha256": contract.file_hash(path)}
    path.with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    path.with_suffix(".tokens.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved {path}; selected epoch {epoch} by validation BCE. Test Brier {report['test_brier']:.6f}")


def main_v5(p, args):
    """A capped protocol v5 head (format 1 or 2), validated as validators read it
    from the v5.1.1 block (head_eval.load_head_v4(v2_rules=True))."""
    from fugal_subnet import head_eval, head_v2
    from fugal_subnet.success_training import fit_capped

    if not 0 <= args.hidden_units <= head_v2.HIDDEN_MAX:
        p.error(f"--hidden-units must be 0..{head_v2.HIDDEN_MAX}")
    if args.tokens and args.hidden_units == 0:
        p.error("--tokens needs a hidden layer (--hidden-units 1..64): format 2 carries it")
    log2_tokens = None
    if args.synthetic:
        rng = np.random.default_rng(args.seed)
        questions = [f"test-only-{i}" for i in range(args.n_questions)]
        h = rng.normal(size=(len(questions), 1024)).astype(np.float32)
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        y = rng.integers(0, 2, (len(h), len(args.models))).astype(float)
        if args.hidden_units:
            log2_tokens = rng.uniform(4, 12, (len(h), len(args.models)))
        provenance = "synthetic-test-only"
    else:
        with np.load(args.matrix, allow_pickle=False) as z:
            if list(z["models"]) != args.models:
                p.error("matrix model-column alignment mismatch")
            questions = list(z["questions"].astype(str))
            y = z["matrix"].astype(float)
        if args.hidden_states:
            h = contract.load_cache(args.hidden_states, questions)
        else:
            from fugal_subnet.backbone import compute_hidden_states
            h = compute_hidden_states(questions)
        if args.tokens:
            with np.load(args.tokens, allow_pickle=False) as z:
                out = z["out_tokens"].astype(float)
            if out.shape != y.shape:
                p.error("--tokens out_tokens must be aligned with the matrix")
            with np.errstate(invalid="ignore", divide="ignore"):
                log2_tokens = np.where(np.isfinite(out), np.log2(np.maximum(out, 1.0)), np.nan)
        provenance = json.dumps({"matrix_sha256": contract.file_hash(args.matrix),
                                 "seed": args.seed, "hidden_units": args.hidden_units})
    train, val, _test = grouped_split(questions, args.seed)
    arrays, epoch, history = fit_capped(
        h, y, train, val, hidden_units=args.hidden_units, log2_tokens=log2_tokens,
        cap_linear=float(head_v2.ROW_NORM_CAP_LINEAR),
        cap_hidden=float(head_v2.ROW_NORM_CAP_HIDDEN),
        epochs=args.epochs, lr=args.lr, seed=args.seed)
    if args.hidden_units:
        z = head_v2.make_head_v2(arrays["W1"], arrays["b1"], arrays["W2"], arrays["b2"],
                                 args.models, provenance, args.lam,
                                 T2=arrays.get("T2"), t2=arrays.get("t2"))
    else:
        z = head_v2.make_head_linear(arrays["W"], arrays["b"], args.models, provenance, args.lam)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **z)
    head_eval.load_head_v4(path.read_bytes(), v2_rules=True)      # as validators read it
    report = {"format": 2 if args.hidden_units else 1, "hidden_units": args.hidden_units,
              "tokens": log2_tokens is not None, "selected_epoch": epoch, "lam": args.lam,
              "caps": {"linear": str(head_v2.ROW_NORM_CAP_LINEAR),
                       "hidden": str(head_v2.ROW_NORM_CAP_HIDDEN)},
              "history": history, "provenance": provenance,
              "head_sha256": contract.file_hash(path)}
    path.with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved {path} (format {report['format']}); selected epoch {epoch} by validation loss")


if __name__ == "__main__":
    main()
