#!/usr/bin/env python3
"""The one public v6 training dataset (D28; schema section 5). $0, no model calls.

Reads public v6 epoch reveals after their hold and writes one dataset: per question x
entry, the median-vote label and cost, prompt and completion tokens, where the label came
from (`coverage` = unbiased, every entry on the same questions; `exam` = drawn toward
questions where picks differ), the batch and epoch, plus each question's released
embedding. `scripts/train_head.py --v6 --matrix <out>` reads it.

    python scripts/v6/build_dataset.py --reveals-dir reveals/ --out dataset/ --hold 1

Reveal input (one JSON file per epoch, as the v6 validator publishes it):
  {"format": "fugal-reveal-v6", "epoch": int, "batch_id": str, "void": bool,
   "flagged": [coldkey, ...],
   "questions": [{"row": <question row>, "emb_f32_b64": <base64 of 1024 little-endian float32>}],
   "votes": [{"qid", "entry", "coldkey", "y", "cost_nd", "prompt_tokens", "completion_tokens",
              "failed", "origin"}]}
Rows are fugal_subnet.v6.dataset's (schema section 5): per cell the label scoring used
(the median of its answered votes, as 0 or 1), the median cost and tokens; flagged
coldkeys' votes and void epochs are skipped, a cell with no answered vote gives no row.
Writes into --out: rows.jsonl, embeddings.npz (qid, emb float32), questions.jsonl (the
released question row of every qid in the rows, one canonical row per line, sorted by qid:
what a TD draws day-0 labels from), dataset_manifest.json (sha256 of all three, date,
epochs; signed with --sign-key by a pinned batch signer, which a seat recipe's TD requires,
D31). With --store-dir and --netuid it also lays the files out as a miner's TD reads them
from the public store (fugal_subnet/tee/train_v6.py):

    <store-dir>/<netuid>/v6/dataset/dataset_manifest.json
    <store-dir>/<netuid>/v6/dataset/<sha256>.jsonl / <sha256>.npz

No network: point --reveals-dir at downloaded reveals; uploading the folder is a separate
step.

THE DAY-ONE DATASET (before any v6 reveal exists). The pilot's labels seed it:

    python scripts/v6/build_dataset.py --pilot-raw pilot.json.labels.json \
        --pilot-emb pilot-emb.npz --out dataset/ --sign-key <batch signer key> \
        --store-dir store/ --netuid 70

reads the pilot's saved labels (pilot.py --labels-raw, or its answers file re-graded with
pilot.py --labels-in first) and the embeddings it wrote at the window and pooling it froze
(pilot.py --emb-out), and writes the same four files: every labelled cell as a coverage row
(every entry answered the same questions: unbiased), batch "pilot", epoch 0. The embeddings
must be at the v6 constants' W and pooling and the pinned backbone revision (refused
otherwise), so a TD can train on it from the first v6 epoch.

embeddings.npz also carries `extra`: each question's three extra inputs
(router_input.extra_inputs on its in_tokens), aligned with `qid`, for a recipe whose input
spec uses them.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from scripts.v6 import common  # noqa: E402

FORMAT = "fugal-reveal-v6"
DIM = 1024
# The newest epochs kept (about twelve days): the dataset is staged into the TD's 4 GiB
# staging tmpfs and read whole by the trainer, so it is windowed, not cumulative forever.
WINDOW_EPOCHS = 240


def read_reveals(d: Path) -> list[dict]:
    docs = []
    for p in sorted(list(d.glob("*.json")) + list(d.glob("*.json.gz"))):
        try:
            doc = json.loads(gzip.open(p, "rt", encoding="utf-8").read() if p.suffix == ".gz"
                             else p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(doc, dict) and doc.get("format") == FORMAT:
            docs.append(doc)
    return sorted(docs, key=lambda x: x["epoch"])


def decode_emb(b64: str) -> np.ndarray:
    v = np.frombuffer(base64.b64decode(b64), dtype="<f4")
    if v.shape != (DIM,) or not np.isfinite(v).all():
        raise ValueError("bad embedding")
    return v.astype(np.float32)


def build(reveals: list[dict], *, max_epoch: int | None = None) -> tuple[list, dict, dict]:
    """(rows, {qid: embedding}, stats): the rows of fugal_subnet.v6.dataset (one definition
    of a D28 row: the cell's scoring label as 0 or 1, the median cost and tokens)."""
    from fugal_subnet.v6 import dataset as D6
    docs = [d for d in reveals if max_epoch is None or int(d["epoch"]) <= max_epoch]
    rows, emb = D6.build(docs)
    stats = {"epochs": sorted({int(d["epoch"]) for d in docs if not d.get("void")}),
             "skipped": {"void": sum(1 for d in docs if d.get("void"))},
             "rows": len(rows), "questions": len({r["qid"] for r in rows}),
             "coverage_rows": sum(r["origin"] == "coverage" for r in rows),
             "exam_rows": sum(r["origin"] == "exam" for r in rows)}
    return rows, emb, stats


def question_rows(reveals: list[dict], qids) -> list[dict]:
    """The released question row of each qid (the first reveal that carries it), by qid."""
    want, out = set(qids), {}
    for d in reveals:
        for q in d.get("questions") or []:
            row = q.get("row") if isinstance(q, dict) else None
            if isinstance(row, dict) and row.get("qid") in want and row["qid"] not in out:
                out[row["qid"]] = row
    return [out[q] for q in sorted(out)]


def extra_of(questions) -> dict:
    """{qid: the three extra inputs} of the question rows (router_input.extra_inputs)."""
    from fugal_subnet.v6 import router_input
    return {q["qid"]: np.asarray(router_input.extra_inputs(q, int(q["in_tokens"])), "<f4")
            for q in questions or []}


def write(out: Path, rows, emb, stats, date: str, sign_key=None, questions=None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    text = "".join(common.canonical(r) + "\n" for r in rows)
    (out / "rows.jsonl").write_text(text, encoding="utf-8")
    qtext = "".join(common.canonical(r) + "\n" for r in (questions or []))
    (out / "questions.jsonl").write_text(qtext, encoding="utf-8")
    qids = sorted(emb)
    extra = extra_of(questions)
    with open(out / "embeddings.npz", "wb") as f:
        np.savez(f, qid=np.asarray(qids), emb=np.stack([emb[q] for q in qids]).astype("<f4")
                 if qids else np.zeros((0, DIM), "<f4"),
                 extra=np.stack([extra.get(q, np.full(3, np.nan, "<f4")) for q in qids]).astype("<f4")
                 if qids else np.zeros((0, 3), "<f4"))
    man = {"format": "fugal-dataset-v6", "date": date, "rows_file": "rows.jsonl",
           "embeddings_file": "embeddings.npz",
           "rows_sha256": hashlib.sha256(text.encode()).hexdigest(),
           "embeddings_sha256": hashlib.sha256((out / "embeddings.npz").read_bytes()).hexdigest(),
           "questions_file": "questions.jsonl",
           "questions_sha256": hashlib.sha256(qtext.encode()).hexdigest(),
           **stats}
    if sign_key is not None:
        from fugal_subnet.v6 import dataset as D6
        man = D6.sign_manifest(man, sign_key)
    (out / "dataset_manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True) + "\n")
    return man


PILOT_RAW_FORMAT = "fugal-v6-pilot-raw-labels"


def from_pilot(raw_path: Path, emb_path: Path) -> tuple[list, dict, dict, list]:
    """(rows, {qid: embedding}, stats, question rows) of the day-one dataset from the pilot's
    saved labels and embeddings (module docstring). ValueError when the embeddings are not at
    the v6 constants' window and pooling or the pinned backbone, or do not cover the labels."""
    from fugal_subnet.v6 import backbone
    from fugal_subnet.v6 import constants as K
    raw = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    if raw.get("format") != PILOT_RAW_FORMAT:
        raise ValueError(f"{raw_path} is not a {PILOT_RAW_FORMAT} file (pilot.py --labels-raw)")
    with np.load(emb_path, allow_pickle=False) as z:
        w, pool, rev = int(z["w_tokens"]), str(z["pooling"]), str(z["backbone_revision"])
        emb = {str(q): v.astype("<f4") for q, v in zip(z["qid"], z["emb"])}
    if (w, pool) != (K.W_TOKENS, K.POOLING):
        raise ValueError(f"the pilot embeddings are at W={w} pool={pool}; the v6 constants say "
                         f"W={K.W_TOKENS} pool={K.POOLING} (set the constants from the pilot first)")
    if rev != backbone.REVISION:
        raise ValueError(f"the pilot embeddings name backbone {rev}, not the pinned {backbone.REVISION}")
    questions, entries = raw["rows"], raw["entries"]
    Y, C, OUT = raw["Y"], raw["C"], raw["OUT"]
    PT = raw.get("PT") or [[q["in_tokens"]] * len(entries) for q in questions]
    rows = []
    for i, q in enumerate(questions):
        for j, e in enumerate(entries):
            if Y[i][j] is None or C[i][j] is None:
                continue
            if q["qid"] not in emb:
                raise ValueError(f"no pilot embedding for question {q['qid'][:16]}")
            if not np.isfinite(emb[q["qid"]]).all() or emb[q["qid"]].shape != (DIM,):
                raise ValueError(f"the pilot embedding of {q['qid'][:16]} is not 1024 finite floats")
            rows.append({"qid": q["qid"], "family": q["family"], "source": q["source"],
                         "entry": e["id"], "y": int(Y[i][j]),
                         "cost_nd": int(math.ceil(float(C[i][j]) * 1e9 - 1e-9)),
                         "prompt_tokens": int(PT[i][j] if PT[i][j] is not None else q["in_tokens"]),
                         "completion_tokens": int(OUT[i][j] or 0),
                         "origin": "coverage", "batch_id": "pilot", "epoch": 0})
    rows.sort(key=lambda r: (r["epoch"], r["qid"], r["entry"], r["origin"]))
    keep = {r["qid"] for r in rows}
    stats = {"epochs": [0], "source": "pilot", "pilot_w_tokens": w, "pilot_pooling": pool,
             "rows": len(rows), "questions": len(keep), "coverage_rows": len(rows), "exam_rows": 0}
    qrows = sorted((q for q in questions if q["qid"] in keep), key=lambda q: q["qid"])
    return rows, {q: emb[q] for q in keep}, stats, qrows


def store_layout(out: Path, store_dir: Path, netuid: int) -> Path:
    """Copy the written dataset into the public store's layout (module docstring)."""
    man = json.loads((out / "dataset_manifest.json").read_text())
    dest = Path(store_dir) / str(int(netuid)) / "v6" / "dataset"
    dest.mkdir(parents=True, exist_ok=True)
    for name, field, ext in (("rows.jsonl", "rows_sha256", "jsonl"),
                             ("embeddings.npz", "embeddings_sha256", "npz"),
                             ("questions.jsonl", "questions_sha256", "jsonl")):
        (dest / f"{man[field]}.{ext}").write_bytes((out / name).read_bytes())
    (dest / "dataset_manifest.json").write_bytes((out / "dataset_manifest.json").read_bytes())
    return dest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--reveals-dir", help="downloaded v6 reveals")
    src.add_argument("--pilot-raw", help="the day-one dataset: the pilot's saved labels "
                     "(pilot.py --labels-raw); needs --pilot-emb")
    p.add_argument("--pilot-emb", help="the pilot's embeddings at its chosen W and pooling "
                   "(pilot.py --emb-out)")
    p.add_argument("--out", required=True)
    p.add_argument("--hold", type=int, default=1, help="skip the newest N epochs (the reveal hold)")
    p.add_argument("--window-epochs", type=int, default=WINDOW_EPOCHS,
                   help="keep only the newest N epochs (0: all); bounds the file a TD stages "
                        "and the trainer reads")
    p.add_argument("--date", default=None)
    p.add_argument("--sign-key", help="Ed25519 key file of a pinned batch signer: a seat recipe "
                   "may train only on a signed dataset (D31)")
    p.add_argument("--store-dir", help="also lay the files out as the public store holds them")
    p.add_argument("--netuid", type=int, default=70, help="the store layout's netuid")
    args = p.parse_args(argv)
    if args.pilot_raw:
        if not args.pilot_emb:
            p.error("--pilot-raw needs --pilot-emb (pilot.py --emb-out)")
        try:
            rows, emb, stats, questions = from_pilot(Path(args.pilot_raw), Path(args.pilot_emb))
        except ValueError as e:
            raise SystemExit(f"refused: {e}") from None
    else:
        reveals = read_reveals(Path(args.reveals_dir))
        max_ep = (reveals[-1]["epoch"] - args.hold) if reveals and args.hold > 0 else None
        if args.window_epochs and reveals:
            newest = max_ep if max_ep is not None else reveals[-1]["epoch"]
            reveals = [d for d in reveals if int(d["epoch"]) > newest - args.window_epochs]
        rows, emb, stats = build(reveals, max_epoch=max_ep)
        used = [d for d in reveals if max_ep is None or int(d["epoch"]) <= max_ep]
        questions = question_rows(used, {r["qid"] for r in rows})
    key = None
    if args.sign_key:
        from scripts.v6.build_batch import load_signing_key
        key = load_signing_key(args.sign_key)
    man = write(Path(args.out), rows, emb, stats,
                args.date or dt.datetime.now(dt.timezone.utc).date().isoformat(), key,
                questions=questions)
    if args.store_dir:
        store_layout(Path(args.out), Path(args.store_dir), args.netuid)
    print(json.dumps(man, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
