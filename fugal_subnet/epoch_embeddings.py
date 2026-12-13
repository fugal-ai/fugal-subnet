"""Protocol v5.1: an exam's routing embeddings, computed for its epoch and shared by the root.

From the v5.1 block an exam asks remixed items (arena_sets.remix_item): their text exists
only once the spec key does, so no file pinned in advance can hold their embeddings. They
are computed when the spec is built, with the pinned backbone (backbone.compute_hidden_states,
the success profile, batch 1, one thread, the pinned CPU dispatch), for every candidate
question of the exam, remixed or not.

A forward pass is not identical on every CPU (x86_64 and aarch64 differ in the last bits of
float32, docs/INVARIANTS.md), and an exact pick (head_odds) can turn on those bits. So one
set of bytes is used by everyone:

1. The root computes the embeddings, writes them once to its public bucket under the exam
   epoch's key (`artifact_key`; create-only, the bucket keeps the first bytes), reads them
   back and uses the bytes readers get.
2. Every other validator computes them too, fetches the root's bytes (waiting at most
   `wait_s` for them to appear), checks they are the same questions and within `TOLERANCE`
   of its own rows, and uses the ROOT's bytes. Picks are then identical everywhere.
3. When the root's bytes cannot be had in time, or are not close to this validator's own,
   the epoch is not scored here (EpochEmbeddingsUnavailable): never a spec built on other
   rows than the root's.

The artifact's sha256 goes into the spec (`emb`), so a replay reads the rows by hash and
never runs the backbone. The format (`encode`) is canonical: one JSON header line, then the
float32 rows little-endian.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

FORMAT = "fugal-epoch-embeddings-v1"
DIM = 1024
# A follower accepts the root's rows when every element is within MAX_ABS of its own and
# every row's cosine with its own is at least MIN_COSINE. The cross-CPU difference of the
# pinned forward pass is ~2e-9 per element (INVARIANTS.md); these leave >10^4 of margin
# while refusing any row a root could move toward a different pick by more than noise.
TOLERANCE_MAX_ABS = 1e-4
TOLERANCE_MIN_COSINE = 0.99999
# The most bytes an artifact may have: EXAM_QUESTIONS_V5 rows of DIM float32 and a header.
MAX_ARTIFACT_BYTES = 500 * DIM * 4 + 2_000_000


class EpochEmbeddingsUnavailable(RuntimeError):
    """The exam's embeddings could not be agreed with the root: this epoch is not scored
    here (the validator's loop retries; a node that stays behind resyncs)."""


def artifact_key(netuid: int, exam_epoch: int) -> str:
    """The artifact's object name: <netuid>/emb/<exam epoch id>.bin (slicer.epoch_id_for_block,
    the one source of an epoch id)."""
    from fugal_subnet.benchmarks.slicer import epoch_id_for_block
    return f"{int(netuid)}/emb/{epoch_id_for_block(int(exam_epoch))}.bin"


def encode(qids: Sequence[str], rows) -> bytes:
    """The canonical bytes of (qids, rows): a JSON header line, then the float32 rows."""
    h = np.ascontiguousarray(np.asarray(rows, dtype="<f4"))
    qids = [str(q) for q in qids]
    if h.ndim != 2 or h.shape != (len(qids), DIM):
        raise ValueError(f"rows of shape {h.shape} for {len(qids)} questions")
    if not np.isfinite(h).all():
        raise ValueError("embeddings must be finite")
    header = json.dumps({"format": FORMAT, "qids": qids, "dim": DIM, "dtype": "<f4"},
                        sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return header.encode("ascii") + b"\n" + h.tobytes(order="C")


def decode(data: bytes) -> tuple[list[str], np.ndarray]:
    """(qids, rows) from canonical bytes; ValueError for anything else."""
    if not isinstance(data, (bytes, bytearray)) or len(data) > MAX_ARTIFACT_BYTES:
        raise ValueError("not an epoch embeddings artifact")
    data = bytes(data)
    nl = data.find(b"\n")
    if nl < 0:
        raise ValueError("an epoch embeddings artifact starts with a header line")
    head = json.loads(data[:nl].decode("ascii"))
    if (not isinstance(head, dict) or head.get("format") != FORMAT or head.get("dim") != DIM
            or head.get("dtype") != "<f4" or not isinstance(head.get("qids"), list)):
        raise ValueError("not an epoch embeddings artifact header")
    qids = [str(q) for q in head["qids"]]
    body = data[nl + 1:]
    if len(body) != len(qids) * DIM * 4:
        raise ValueError("the artifact's rows are not its header's size")
    rows = np.frombuffer(body, dtype="<f4").reshape(len(qids), DIM).astype(np.float32)
    if not np.isfinite(rows).all():
        raise ValueError("embeddings must be finite")
    if encode(qids, rows) != data:
        raise ValueError("the artifact is not in its canonical form")
    return qids, rows


def digest(data: bytes) -> str:
    return hashlib.sha256(bytes(data)).hexdigest()


def close(local, published) -> str | None:
    """Why `published` rows are not `local` ones within the tolerance, or None."""
    a = np.asarray(local, dtype=np.float64)
    b = np.asarray(published, dtype=np.float64)
    if a.shape != b.shape:
        return f"shape {b.shape} is not {a.shape}"
    if a.size == 0:
        return None
    d = float(np.max(np.abs(a - b)))
    if d > TOLERANCE_MAX_ABS:
        return f"max |difference| {d:.3g} > {TOLERANCE_MAX_ABS}"
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    cos = np.sum(a * b, axis=1) / np.maximum(na * nb, 1e-30)
    if float(np.min(cos)) < TOLERANCE_MIN_COSINE:
        return f"min cosine {float(np.min(cos)):.9f} < {TOLERANCE_MIN_COSINE}"
    return None


COMPUTE_THREADS_MAX = 4


def resolve_model_dir(backbone=None) -> str:
    """The pinned backbone's local directory, resolved ONCE per exam (snapshot_download at
    the pinned revision; served from the local cache when it is complete). Passing the
    directory to backbone.compute_hidden_states keeps it from resolving the hub repository
    again for every text, which made one network round trip per exam text and failed the
    exam on a network blip. backbone.get_backbone checks the files' hashes either way."""
    from huggingface_hub import snapshot_download

    from fugal_subnet.vendor import success_contract as contract

    if backbone is not None and backbone.version != 1:
        # v5.5: backbone v2 (FUGAL_BACKBONE_V2 or its hub snapshot, backbone_mod resolves it)
        from fugal_subnet import backbone as backbone_mod
        return backbone_mod.resolve_backbone_dir(backbone=backbone)
    from fugal_subnet import backbone as backbone_mod
    if backbone_mod.BACKBONE_MODEL != contract.MODEL_ID:
        return backbone_mod.BACKBONE_MODEL
    return snapshot_download(contract.MODEL_ID, revision=contract.REVISION)


def compute(texts: Sequence[str], model_name: str | None = None,
            backbone_v=None) -> np.ndarray:
    """The pinned success-profile embeddings of `texts` (backbone.compute_hidden_states, batch
    1, float32 (n, DIM)), on up to COMPUTE_THREADS_MAX intra-op threads (never more than the
    host's CPUs, whatever FUGAL_BACKBONE_THREADS says).

    Several threads are safe here although they are not bit-identical to one thread: only
    the root's published bytes are used for picks, and every other validator checks its own
    rows against them within `close`'s tolerance (1e-4), about a thousand times the
    thread-order rounding (~1e-7). Measured 2026-12-01: ~3 s per exam text on one busy x86
    thread (~11 minutes for a ~212-text exam); on 2 CPUs 1.81 s per text (6.4 minutes),
    peak RSS 4.1 GB."""
    import os

    import torch

    from fugal_subnet import backbone

    backbone.configure_determinism()
    if model_name is None:
        model_name = resolve_model_dir() if backbone_v is None else resolve_model_dir(backbone_v)
    before = torch.get_num_threads()
    # The CPUs this process may run on (a container's or taskset's limit), not the host's.
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    torch.set_num_threads(max(1, min(COMPUTE_THREADS_MAX, cpus or 1)))
    try:
        kw = {"model_name": model_name}
        if backbone_v is not None:
            kw["backbone"] = backbone_v
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i] = backbone.compute_hidden_states([str(t)], batch_size=1, **kw)[0]
        return out
    finally:
        torch.set_num_threads(before)


@dataclass
class EpochEmbedder:
    """An exam's rows for this validator: `embed(exam_epoch, qids, texts) -> (rows, sha256)`.

    `root`: this validator publishes (`publish(key, bytes)`, create-only) and reads back
    (`fetch(key) -> bytes | None`); otherwise it only fetches, polling every `poll_s` for at
    most `wait_s` (a root reads its own back for at most `root_wait_s`). `compute_fn(texts)`
    is the backbone (None: `compute` above; a test's stand-in otherwise).
    Raises EpochEmbeddingsUnavailable when no agreed rows can be had."""

    netuid: int
    root: bool
    fetch: Callable[[str], bytes | None] | None = None
    publish: Callable[[str, bytes], None] | None = None
    compute_fn: Callable[[Sequence[str]], np.ndarray] | None = None
    wait_s: float = 1500.0
    root_wait_s: float = 120.0
    # A validator with no root and no reference (a chain where it runs alone) uses its own
    # rows: there is nobody to agree with.
    solo: bool = False
    poll_s: float = 20.0
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    # v5.5: exam epoch -> the success_contract.Backbone its rows are computed on
    # (head_v2.pick_backbone of the epoch the spec is built at); None: v1, as before.
    backbone_of: Callable[[int], object] | None = None

    def _agreed(self, data: bytes | None, qids, local) -> tuple[np.ndarray, str] | None:
        if data is None:
            return None
        try:
            got_q, rows = decode(data)
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as e:
            raise EpochEmbeddingsUnavailable(f"the root's artifact is malformed ({e})") from None
        if got_q != list(qids):
            raise EpochEmbeddingsUnavailable("the root's artifact is for other questions")
        why = close(local, rows)
        if why:
            raise EpochEmbeddingsUnavailable(f"the root's rows are not this node's ({why})")
        return rows, digest(data)

    def embed(self, exam_epoch: int, qids: Sequence[str], texts: Sequence[str]
              ) -> tuple[np.ndarray, str]:
        qids = [str(q) for q in qids]
        if len(qids) != len(texts):
            raise ValueError("one text per question")
        key = artifact_key(self.netuid, exam_epoch)
        if self.compute_fn is not None:
            local = np.asarray(self.compute_fn(list(texts)), dtype=np.float32)
        else:
            bb = self.backbone_of(int(exam_epoch)) if self.backbone_of is not None else None
            local = np.asarray(compute(list(texts), backbone_v=bb), dtype=np.float32)
        if self.solo:
            data = encode(qids, local)
            return decode(data)[1], digest(data)
        if self.fetch is None:
            raise EpochEmbeddingsUnavailable("no store to read the root's embeddings from")
        if self.root:
            if self.publish is None:
                raise EpochEmbeddingsUnavailable("this root has no bucket to publish to")
            mine = encode(qids, local)
            try:
                self.publish(key, mine)
            except Exception as e:  # noqa: BLE001 - the read-back below decides
                logger.warning("Publishing %s failed (%s); reading back what is there", key,
                               type(e).__name__)
        deadline = self.clock() + float(self.root_wait_s if self.root else self.wait_s)
        while True:
            try:
                data = self.fetch(key)
            except Exception:  # noqa: BLE001 - a failed read is a missing one
                data = None
            got = self._agreed(data, qids, local)
            if got is not None:
                logger.info("Exam %d: %d embeddings agreed (%s), artifact %s", int(exam_epoch),
                            len(qids), "published by this root" if self.root else "the root's",
                            got[1][:16])
                return got
            if self.clock() >= deadline:
                raise EpochEmbeddingsUnavailable(
                    f"no root embeddings for exam {int(exam_epoch)} at {key} "
                    + ("after publishing" if self.root else f"within {self.wait_s:.0f}s"))
            self.sleep(self.poll_s)
