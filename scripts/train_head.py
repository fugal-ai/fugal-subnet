#!/usr/bin/env python3
"""Train independent success heads. Missing labels are NaN, never failures.

Real matrices require explicit model column IDs and either questions or a profile
cache. Export is offline; live admission additionally requires the reviewed
benchmark manifest. --synthetic is test-only and cannot produce a deployable bundle.

--v5 (v0.12.0) writes a protocol v5 head instead: rows keyed by menu entry id
(--models), the head's own --lam, no token manifest, every row within the
row-norm caps validators enforce from the v5.1.1 block (projected gradient,
success_training.fit_capped). --hidden-units 0 is a linear head (format 1);
H in 1..64 a hidden-layer head (format 2, head_v2). Picks are priced at each
entry's pick cost on the epoch's menu either way. This is the reference
trainer miners start from.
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
    p.add_argument("--models", nargs="+", help="model ids (required except with --v6, "
                   "where the default is every entry in the dataset)")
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
                   help="--v5: 0 for a linear head, 1..128 for a hidden-layer head (format 2)")
    p.add_argument("--lam", type=float, default=1.0, help="--v5: the head's own lam")
    p.add_argument("--backbone", choices=("v1", "v2"), default="v1",
                   help="--v5: the routing backbone to embed on and name in the head. v2 "
                        "(protocol v5.5) is the merged routing LoRA: from the v5.5 block only "
                        "a v2 head is loaded for picks, so only a v2 head can contend")
    p.add_argument("--lr", type=float, default=.01)
    v6 = p.add_argument_group("protocol v6 (--v6)")
    v6.add_argument("--v6", action="store_true", help="write a protocol v6 head")
    v6.add_argument("--init", help="--v6: warm-start from this v6 head (.npz)")
    v6.add_argument("--pilot-out", help="--v6: the pilot's results JSON (pilot.py --out); its "
                    "frozen input spec (W, pooling, extra inputs) is the head's")
    v6.add_argument("--window", type=int, default=None,
                    help="--v6: router window W in the input spec (default: the v6 constant, "
                         "or the pilot's with --pilot-out)")
    v6.add_argument("--pool", choices=("mean", "tail"), default=None,
                    help="--v6: pooling (default: the v6 constant, or the pilot's)")
    v6.add_argument("--extra-inputs", action=argparse.BooleanOptionalAction, default=None,
                    help="--v6: append log2(in_tokens), turns, tool_count (default: the v6 "
                         "constant, or the pilot's); read from the dataset's embeddings.npz "
                         "`extra`, else from --questions")
    v6.add_argument("--questions", help="--v6: released question rows (JSONL) for --extra-inputs "
                    "when the dataset carries no `extra`")
    v6.add_argument("--pair-weight", type=float, default=1.0)
    v6.add_argument("--exam-bce-weight", type=float, default=0.0)
    v6.add_argument("--no-calibrate", action="store_true")
    v6.add_argument("--backbone-revision", default=None)
    args = p.parse_args()
    if not args.v6 and not args.models:
        p.error("--models is required")
    if args.v6:
        return main_v6(p, args)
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

    max_h = head_v2.HIDDEN_MAX_V5_3
    if not 0 <= args.hidden_units <= max_h:
        p.error(f"--hidden-units must be 0..{max_h}")
    if args.hidden_units > head_v2.HIDDEN_MAX:
        # Tell the truth about where such a head is accepted (head_v2.max_hidden).
        from fugal_subnet import config
        block = config.FINNEY_V5_3_BLOCK
        print(f"WARNING: {args.hidden_units} hidden units is over {head_v2.HIDDEN_MAX}. "
              f"Validators accept it only from protocol v5.3's first epoch (finney block "
              f"{block if block is not None else 'not set'}), and a miner proves it only on an "
              "image whose TD is given that block (the image released with validator-v0.15.0 "
              f"or later); an older image refuses it. Keep --hidden-units <= {head_v2.HIDDEN_MAX} "
              "on an older image.", file=sys.stderr)
    from fugal_subnet import backbones
    bb = backbones.BACKBONE_V2 if args.backbone == "v2" else backbones.BACKBONE_V1
    if args.synthetic:
        rng = np.random.default_rng(args.seed)
        questions = [f"test-only-{i}" for i in range(args.n_questions)]
        h = rng.normal(size=(len(questions), 1024)).astype(np.float32)
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        y = rng.integers(0, 2, (len(h), len(args.models))).astype(float)
        provenance = "synthetic-test-only"
    else:
        with np.load(args.matrix, allow_pickle=False) as z:
            if list(z["models"]) != args.models:
                p.error("matrix model-column alignment mismatch")
            questions = list(z["questions"].astype(str))
            y = z["matrix"].astype(float)
        if args.hidden_states:
            h = contract.load_cache(args.hidden_states, questions, profile_id=bb.profile_id)
        else:
            from fugal_subnet.backbone import compute_hidden_states
            h = compute_hidden_states(questions, backbone=bb)
        provenance = json.dumps({"matrix_sha256": contract.file_hash(args.matrix),
                                 "seed": args.seed, "hidden_units": args.hidden_units,
                                 "backbone": args.backbone})
    train, val, _test = grouped_split(questions, args.seed)
    arrays, epoch, history = fit_capped(
        h, y, train, val, hidden_units=args.hidden_units,
        cap_linear=float(head_v2.ROW_NORM_CAP_LINEAR),
        cap_hidden=float(head_v2.ROW_NORM_CAP_HIDDEN),
        epochs=args.epochs, lr=args.lr, seed=args.seed)
    if args.hidden_units:
        z = head_v2.make_head_v2(arrays["W1"], arrays["b1"], arrays["W2"], arrays["b2"],
                                 args.models, provenance, args.lam, hidden_max=max_h, backbone=bb)
    else:
        z = head_v2.make_head_linear(arrays["W"], arrays["b"], args.models, provenance, args.lam,
                                     backbone=bb)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **z)
    head_eval.load_head_v4(path.read_bytes(), v2_rules=True, hidden_max=max_h,
                           backbones=(bb,))      # as validators read it
    report = {"format": 2 if args.hidden_units else 1, "hidden_units": args.hidden_units,
              "backbone": args.backbone,
              "selected_epoch": epoch, "lam": args.lam,
              "caps": {"linear": str(head_v2.ROW_NORM_CAP_LINEAR),
                       "hidden": str(head_v2.ROW_NORM_CAP_HIDDEN)},
              "history": history, "provenance": provenance,
              "head_sha256": contract.file_hash(path)}
    path.with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved {path} (format {report['format']}); selected epoch {epoch} by validation loss")


def v6_input_spec(p, args) -> tuple[int, str, bool]:
    """(W, pooling, extra inputs) of the head: the pilot's frozen spec (--pilot-out) or the
    v6 constants, each overridable by its own flag; a flag that contradicts --pilot-out is an
    error. Warns when the result differs from the constants (validators check the spec
    strictly against them)."""
    from fugal_subnet.v6 import constants as K
    w, pool, extra = K.W_TOKENS, K.POOLING, K.EXTRA_INPUTS == 3
    if args.pilot_out:
        res = json.loads(Path(args.pilot_out).read_text())
        spec = res["head_inputs"]["input_spec"]
        try:
            _, ws, ps, es = spec.split(":")
            w, pool, extra = int(ws.split("=")[1]), ps.split("=")[1], es.split("=")[1] == "3"
        except (ValueError, IndexError):
            p.error(f"--pilot-out: unreadable input spec {spec!r}")
        for flag, given, have in (("--window", args.window, w), ("--pool", args.pool, pool),
                                  ("--extra-inputs", args.extra_inputs, extra)):
            if given is not None and given != have:
                p.error(f"{flag} {given} contradicts the pilot's frozen input spec {spec}")
    w = args.window if args.window is not None else w
    pool = args.pool if args.pool is not None else pool
    extra = args.extra_inputs if args.extra_inputs is not None else extra
    if (w, pool, 3 if extra else 0) != (K.W_TOKENS, K.POOLING, K.EXTRA_INPUTS):
        print(f"WARNING: input spec W={w} pool={pool} extra={3 if extra else 0} differs from the "
              f"v6 constants ({K.INPUT_SPEC}); validators refuse it until the constants match",
              file=sys.stderr)
    return w, pool, extra


def main_v6(p, args):
    """A protocol v6 head (schema section 4) from the public training dataset."""
    import hashlib

    from fugal_subnet.v6 import backbone
    from scripts.v6 import train_lib as tl
    window, pool, extra_inputs = v6_input_spec(p, args)
    if args.synthetic:
        rng = np.random.default_rng(args.seed)
        models = args.models or [f"test/model-{i}@low" for i in range(4)]
        rows, emb = [], {}
        for i in range(args.n_questions):
            q = f"{i:064x}"
            v = rng.normal(size=1024).astype(np.float32)
            emb[q] = v / np.linalg.norm(v)
            for m in models:
                rows.append({"qid": q, "entry": m, "y": int(rng.integers(0, 2)), "cost_nd": 1000,
                             "origin": "coverage" if i % 3 == 0 else "exam"})
        provenance = {"synthetic": "test-only", "seed": args.seed}
    else:
        rows, emb, man = load_dataset_v6(args.matrix)
        if extra_inputs and not args.questions:
            try:
                rows, emb, man = load_dataset_v6(args.matrix, extra=3)
            except ValueError as e:
                p.error(f"--extra-inputs: {e}; pass --questions")
            extra_inputs = "loaded"
        models = args.models or sorted({r["entry"] for r in rows})
        provenance = {"dataset_sha256": man.get("rows_sha256"), "dataset_date": man.get("date"),
                      "seed": args.seed}
    if len(models) > tl.ROWS_MAX:
        p.error(f"at most {tl.ROWS_MAX} rows; pass --models to choose")
    if extra_inputs is True:
        if not args.questions:
            p.error("--extra-inputs needs --questions (the released question rows)")
        qrows = {}
        with open(args.questions, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    qrows[r["qid"]] = r
        emb = {q: np.concatenate([v, tl.extra_inputs(qrows[q])]) for q, v in emb.items() if q in qrows}
    data = tl.data_from_rows(rows, emb, list(models))
    if len(data.qids) < 5:
        p.error("need at least five questions with embeddings")
    folds = tl.grouped_folds(data.qids, 5, args.seed)
    val = folds[0]
    train = np.setdiff1d(np.arange(len(data.qids)), val)
    init = tl.load_head_v6(args.init) if args.init else None
    hidden = args.hidden_units or 64
    arrays, epoch, history = tl.fit_v6(data, train, val, hidden=hidden, epochs=args.epochs, lr=args.lr,
                                       seed=args.seed, pair_weight=args.pair_weight,
                                       exam_bce_weight=args.exam_bce_weight, init=init)
    calib = {}
    if not args.no_calibrate:
        arrays, calib = tl.calibrate_on_coverage(arrays, data, train)
    spec = tl.input_spec(window, pool, 3 if extra_inputs else 0)
    rev = args.backbone_revision or backbone.REVISION
    provenance.update({"hidden_units": hidden, "init": args.init and hashlib.sha256(
        Path(args.init).read_bytes()).hexdigest(), "pair_weight": args.pair_weight,
        "exam_bce_weight": args.exam_bce_weight, "calibrated": not args.no_calibrate})
    path = Path(args.output)
    tl.write_head_v6(path, arrays, list(models), args.lam, spec=spec, backbone_revision=rev,
                     provenance=json.dumps(provenance, sort_keys=True))
    tl.load_head_v6(path)
    z = tl.logits(arrays, data.X[val])
    lab = np.isfinite(data.Y[val])
    cov = lab & data.coverage[val]
    pv = tl.sigmoid(z)
    report = {"format": "v6", "input_spec": spec, "hidden_units": hidden, "rows": len(models),
              "selected_epoch": epoch, "lam": args.lam, "calibration": calib,
              "validation": {"questions": int(len(val)), "coverage_cells": int(cov.sum()),
                             "coverage_brier": float(np.mean((pv[cov] - data.Y[val][cov]) ** 2)) if cov.any() else None},
              "history": history[-5:], "provenance": provenance,
              "head_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    print(f"Saved {path} (v6, {len(models)} rows, H={hidden}); selected epoch {epoch}")


def load_dataset_v6(path, extra: int = 0):
    """(rows, {qid: vector}, manifest) from a scripts/v6/build_dataset.py output; with `extra`
    3 each vector carries the dataset's three extra inputs."""
    from fugal_subnet.v6.trainlib import load_dataset
    return load_dataset(path, extra=extra)


if __name__ == "__main__":
    main()
