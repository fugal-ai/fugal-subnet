"""Protocol v6's public training rows (D28; SCHEMA-v6 section 5), read from v6 reveals.

Per question x entry of each non-void reveal, one row:

    {qid, family, source, entry, y, cost_nd, prompt_tokens, completion_tokens,
     origin: "exam" | "coverage", batch_id, epoch}

y in {0, 1} is the cell's label as scoring reads it (exam.cell_label over the answered votes:
the median, the lower one of an even count) divided by Y_SCALE; cost_nd and the token counts
are the medians of the same votes (the upper one of an even count, as scoring's cost). A
cell with no answered vote gives no row. `coverage` rows are unbiased (every entry on the
same questions); `exam` rows are drawn toward questions where picks differ. Each question's
released embedding goes beside the rows, keyed by qid (float32, little-endian).

This is the format scripts/v6/build_dataset.py publishes (its rows.jsonl and embeddings
file); the script is the daily job, this module is the function both it and the tests share.
Not consensus code: no score, weight or reveal reads it.
"""
from __future__ import annotations

import base64
from collections.abc import Iterable, Mapping

import numpy as np

from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import exam as X

ROW_KEYS = ("qid", "family", "source", "entry", "y", "cost_nd", "prompt_tokens",
            "completion_tokens", "origin", "batch_id", "epoch")


def _median_upper(xs: list[int]) -> int:
    xs = sorted(xs)
    return xs[len(xs) // 2]


def rows_from_reveal(doc: Mapping) -> tuple[list[dict], dict[str, np.ndarray]]:
    """(rows, {qid: embedding}) of one v6 reveal ([] for a void one)."""
    if doc.get("format") != "fugal-reveal-v6" or doc.get("void"):
        return [], {}
    epoch = int(doc["epoch"])
    batch = str(doc.get("batch_id") or "")
    meta, emb = {}, {}
    for q in doc.get("questions") or []:
        row = q["row"]
        meta[row["qid"]] = (str(row.get("family", "")), str(row.get("source", "")))
        v = np.frombuffer(base64.b64decode(q["emb_f32_b64"]), dtype="<f4")
        if v.shape == (K.EMB_DIM,) and np.isfinite(v).all():
            emb[row["qid"]] = v.astype(np.float32)
    flagged = set(doc.get("flagged") or [])
    cells: dict[tuple[str, str, str], dict[str, dict]] = {}
    for v in doc.get("votes") or []:
        if v["coldkey"] in flagged or v["qid"] not in meta:
            continue
        # one vote per hotkey per cell; a hotkey listed twice on a cell has neither
        k = (v["qid"], v["entry"], v.get("origin", "exam"))
        by_hk = cells.setdefault(k, {})
        by_hk[v["hotkey"]] = None if v["hotkey"] in by_hk else v
    rows = []
    for (qid, entry, origin), by_hk in sorted(cells.items()):
        ok = [v for v in by_hk.values() if v is not None and not v.get("failed")]
        if not ok:
            continue
        votes = [X.Vote(epoch=epoch, qid=qid, entry=entry, hotkey=v["hotkey"],
                        coldkey=v["coldkey"], y=int(v["y"]), cost_nd=int(v["cost_nd"]))
                 for v in ok]
        lab = X.cell_label(votes, frozenset())
        if lab is None:
            continue
        fam, src = meta[qid]
        rows.append({"qid": qid, "family": fam, "source": src, "entry": entry,
                     "y": lab[0] // K.Y_SCALE, "cost_nd": lab[1],
                     "prompt_tokens": _median_upper([int(v.get("prompt_tokens", 0)) for v in ok]),
                     "completion_tokens": _median_upper(
                         [int(v.get("completion_tokens", 0)) for v in ok]),
                     "origin": origin, "batch_id": batch, "epoch": epoch})
    keep = {r["qid"] for r in rows}
    return rows, {q: e for q, e in emb.items() if q in keep}


def build(reveals: Iterable[Mapping], *, max_epoch: int | None = None
          ) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Every reveal's rows up to `max_epoch` (the newest past the hold), sorted."""
    rows, emb = [], {}
    for doc in sorted(reveals, key=lambda d: int(d.get("epoch", -1))):
        if max_epoch is not None and int(doc.get("epoch", -1)) > max_epoch:
            continue
        r, e = rows_from_reveal(doc)
        rows += r
        emb.update(e)
    rows.sort(key=lambda r: (r["epoch"], r["qid"], r["entry"], r["origin"]))
    return rows, emb


# --- the signed dataset manifest (D31: a seat recipe trains on public data only) ---------------


def manifest_signed_bytes(man: Mapping) -> bytes:
    """The bytes a dataset manifest's signature covers: the canonical manifest without
    `signature` (sorted keys, no whitespace, UTF-8), as a batch manifest's (batch.signed_bytes)."""
    from fugal_subnet.v6 import batch as B
    return B.signed_bytes(dict(man))


def sign_manifest(man: Mapping, key) -> dict:
    """The manifest signed by an Ed25519 private key (a pinned batch signer's)."""
    from cryptography.hazmat.primitives import serialization
    pub = key.public_key().public_bytes(serialization.Encoding.Raw,
                                        serialization.PublicFormat.Raw).hex()
    out = dict(man, signer=pub, signature="")
    out["signature"] = key.sign(manifest_signed_bytes(out)).hex()
    return out


def check_manifest_signature(man: Mapping, signers=None) -> None:
    """ValueError unless the dataset manifest is signed by one of `signers` (default
    constants.BATCH_SIGNERS, the keys that sign question batches)."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    allowed = K.BATCH_SIGNERS if signers is None else tuple(signers)
    signer, sig = man.get("signer"), man.get("signature")
    if not isinstance(signer, str) or signer not in allowed:
        raise ValueError("the dataset is not signed by a pinned signer")
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(signer)).verify(
            bytes.fromhex(str(sig)), manifest_signed_bytes(man))
    except (InvalidSignature, ValueError):
        raise ValueError("the dataset's signature does not verify") from None
