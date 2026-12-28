"""Protocol v6's question supply (D16, D17): signed batches, the hash table, the epoch's draw,
the released rows and the 4-row embedding check.

A BATCH is built offline (scripts/v6/build_batch.py) and published as two public files:

    manifest.json   {format, batch_id, created, count, families, w_tokens, pooling,
                     backbone_revision, table_sha256, seed_commitment, signature, signer}
    table.bin       count x 32 bytes: H[i] = sha256(salt_i (32 bytes) || qid_i (32 raw bytes)
                    || canonical_row_i || emb_i as little-endian float32), in index order

`signature` is Ed25519 by `signer` over the canonical manifest without the `signature` key
(sorted keys, no whitespace, UTF-8); the signer must be one of constants.BATCH_SIGNERS.
`table_sha256` is the sha256 of table.bin. `w_tokens`, `pooling` and `backbone_revision` must
be the release's (the embeddings were made with them). The rows, their embeddings and their
salts stay private until drawn; the table commits to every one of them before any is used.
`salt_i` = HMAC-SHA256(batch seed, ROW_SALT_DOMAIN || i as 8 bytes big-endian): a secret per
row, released with the row, so a table entry says nothing about a row until it is drawn.

THE DRAW. A batch is used in one keyed order: a permutation of its indices keyed by the
block hash of the cutoff read of the first plan that used it (`batch_key`, recorded in every
plan on the batch), so nobody chooses the order and nobody knew it when the batch was signed.
Each plan records a `cursor`: how many rows of the batch earlier plans released. Epoch E's
draw is `draw(batch_key, count, cursor, n)` = positions cursor .. cursor + n - 1 of the
permutation (a keyed Feistel network over the indices with cycle walking: exact, O(1) per
index); a shorter draw is a prefix of a longer one. The epoch's release is a prefix of that
draw whose length the exam itself decides, and the next plan's cursor is this one's plus the
released count, so the root has no choice of which rows appear, and a node needs only the
last plan, not every earlier release, to know the next draw.

THE RELEASE. The root draws batch.draw_size rows, builds the epoch on them and publishes
the prefix the epoch uses (exam.build_epoch: through the row that ended the exam), with
their embeddings (`release_bytes`, one
canonical JSON document named by sha256 in plan); every node checks each row against its
table entry (`check_release`): the same indices in the same order as the draw, each row's
qid its own hash, each H[i] recomputed from the row and its embedding. A row is then public
for good.

THE EMBEDDING CHECK. Rows are embedded once on a GPU; a CPU forward pass is not
bit-identical to it. Each validator recomputes EMBED_CHECK_ROWS rows of each epoch's release
on CPU, chosen by a key only it holds (so the root cannot tell which), and refuses the epoch
when any is not within epoch_embeddings.close's tolerance. That tolerance was measured for
CPU-vs-CPU differences; GPU-vs-CPU NEEDS A MEASUREMENT before batch 1.

Exact and deterministic: hashes, sorted orders, integers. Nothing on the v1-v5 path imports
this module.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from fugal_subnet.v6 import constants as K

MANIFEST_KEYS = frozenset({"format", "batch_id", "created", "count", "families", "w_tokens",
                           "pooling", "backbone_revision", "table_sha256", "seed_commitment",
                           "signature", "signer"})
ROW_KEYS = frozenset({"qid", "family", "source", "messages", "tools", "grader", "in_tokens"})
FAMILIES = ("tool", "patch", "chat", "code", "reason")
ROLES = frozenset({"system", "user", "assistant", "tool"})
ANSWER_ROLES = ("user", "tool")          # the last message is the turn the model answers
HASH_LEN = 32
SALT_LEN = 32
ROW_SALT_DOMAIN = b"fugal-v6-row-salt"
MAX_COUNT = 4_000_000                   # rows a batch may hold (the table is 32 B a row)
MAX_MANIFEST_BYTES = 65_536
RELEASE_FORMAT = "fugal-batch-release-v6"
DRAW_DOMAIN = b"fugal-v6-draw"
FEISTEL_ROUNDS = 8
CHECK_DOMAIN = b"fugal-v6-embed-check"
_HEX64 = re.compile(r"[0-9a-f]{64}")
_HEX128 = re.compile(r"[0-9a-f]{128}")


class BatchRefused(ValueError):
    """A manifest, table or release that does not verify: the epoch is not scored on it."""


def canonical(obj) -> bytes:
    """The schema's canonical JSON bytes (sorted keys, no whitespace, UTF-8, non-ASCII kept)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


# --- the manifest ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Manifest:
    batch_id: str
    count: int
    families: Mapping[str, int]
    w_tokens: int
    pooling: str
    backbone_revision: str
    table_sha256: str
    seed_commitment: str
    signer: str
    doc: Mapping                       # the manifest as published


def signed_bytes(doc: Mapping) -> bytes:
    """The bytes the manifest's signature covers."""
    return canonical({k: v for k, v in doc.items() if k != "signature"})


def _no_float(text: str):
    raise BatchRefused(f"a manifest holds no float ({text})")


def parse_manifest(raw: bytes | Mapping, *, signers: Sequence[str] | None = None,
                   w_tokens: int | None = None, backbone_revision: str | None = None,
                   pooling: str | None = None) -> Manifest:
    """The manifest, verified (module docstring); BatchRefused otherwise. `signers`,
    `w_tokens`, `pooling` and `backbone_revision` default to the release's constants (tests
    pass others)."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    if isinstance(raw, (bytes, bytearray)):
        if len(raw) > MAX_MANIFEST_BYTES:
            raise BatchRefused("the manifest is too large")
        try:
            doc = json.loads(bytes(raw).decode("utf-8"), parse_float=_no_float,
                             parse_constant=_no_float)
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise BatchRefused(f"the manifest is not JSON ({e})") from None
    else:
        doc = dict(raw)
    if not isinstance(doc, dict) or set(doc) != MANIFEST_KEYS:
        raise BatchRefused(f"a manifest has exactly the keys {sorted(MANIFEST_KEYS)}")
    if doc["format"] != K.BATCH_FORMAT:
        raise BatchRefused(f"not a {K.BATCH_FORMAT} manifest")
    for k in ("batch_id", "created", "backbone_revision", "pooling"):
        if not isinstance(doc[k], str) or not doc[k] or len(doc[k]) > 128:
            raise BatchRefused(f"manifest {k} must be a short nonempty string")
    count = doc["count"]
    if type(count) is not int or not 1 <= count <= MAX_COUNT:
        raise BatchRefused(f"manifest count must be an integer in [1, {MAX_COUNT}]")
    fams = doc["families"]
    if (not isinstance(fams, dict) or not fams or set(fams) - set(FAMILIES)
            or any(type(v) is not int or v < 0 for v in fams.values())
            or sum(fams.values()) != K.PPM):
        raise BatchRefused("manifest families are weights in ppm summing to 1,000,000")
    for k in ("table_sha256", "seed_commitment", "signer"):
        if not isinstance(doc[k], str) or not _HEX64.fullmatch(doc[k]):
            raise BatchRefused(f"manifest {k} must be 64 lowercase hex digits")
    if not isinstance(doc["signature"], str) or not _HEX128.fullmatch(doc["signature"]):
        raise BatchRefused("manifest signature must be 128 lowercase hex digits")
    allowed = K.BATCH_SIGNERS if signers is None else tuple(signers)
    if doc["signer"] not in allowed:
        raise BatchRefused("the manifest's signer is not a pinned batch signer")
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(doc["signer"])).verify(
            bytes.fromhex(doc["signature"]), signed_bytes(doc))
    except (InvalidSignature, ValueError):
        raise BatchRefused("the manifest's signature does not verify") from None
    want_w = K.W_TOKENS if w_tokens is None else int(w_tokens)
    if doc["w_tokens"] != want_w or type(doc["w_tokens"]) is not int:
        raise BatchRefused(f"the batch was embedded at W={doc['w_tokens']}, not {want_w}")
    want_pool = K.POOLING if pooling is None else str(pooling)
    if doc["pooling"] != want_pool:
        raise BatchRefused(f"the batch was embedded with {doc['pooling']!r} pooling, not "
                           f"{want_pool!r}")
    if backbone_revision is None:
        from fugal_subnet.v6 import backbone
        backbone_revision = backbone.REVISION
    if doc["backbone_revision"] != backbone_revision:
        raise BatchRefused("the batch was embedded with another backbone revision")
    return Manifest(batch_id=doc["batch_id"], count=count, families=dict(fams),
                    w_tokens=doc["w_tokens"], pooling=doc["pooling"],
                    backbone_revision=doc["backbone_revision"],
                    table_sha256=doc["table_sha256"], seed_commitment=doc["seed_commitment"],
                    signer=doc["signer"], doc=doc)


# --- the table ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Table:
    """The batch's H[i] table, checked against its manifest."""

    manifest: Manifest
    data: bytes

    def h(self, i: int) -> bytes:
        if type(i) is not int or not 0 <= i < self.manifest.count:
            raise BatchRefused(f"index {i!r} is not in the batch")
        return self.data[HASH_LEN * i: HASH_LEN * (i + 1)]


def load_table(manifest: Manifest, data: bytes) -> Table:
    """The table, BatchRefused unless it has `count` entries and hashes to table_sha256."""
    data = bytes(data)
    if len(data) != HASH_LEN * manifest.count:
        raise BatchRefused(f"the table holds {len(data)} bytes, not {HASH_LEN} x "
                           f"{manifest.count}")
    if hashlib.sha256(data).hexdigest() != manifest.table_sha256:
        raise BatchRefused("the table does not hash to the manifest's table_sha256")
    return Table(manifest=manifest, data=data)


def question_id(row: Mapping) -> str:
    """sha256 of the canonical row without `qid` and `in_tokens` (schema section 1)."""
    return hashlib.sha256(canonical({k: v for k, v in row.items()
                                     if k not in ("qid", "in_tokens")})).hexdigest()


def row_salt(seed: bytes, index: int) -> bytes:
    """salt_i of a batch built from `seed` (module docstring): the builder's; released with
    the row."""
    return hmac.new(bytes(seed), ROW_SALT_DOMAIN + int(index).to_bytes(8, "big"),
                    hashlib.sha256).digest()


def row_hash(row: Mapping, emb_f32_le: bytes, salt: bytes) -> bytes:
    """H[i] of a row, its embedding bytes and its salt."""
    qid = row.get("qid")
    if not isinstance(qid, str) or not _HEX64.fullmatch(qid):
        raise BatchRefused("a row's qid is 64 lowercase hex digits")
    salt = bytes(salt)
    if len(salt) != SALT_LEN:
        raise BatchRefused(f"a row's salt is {SALT_LEN} bytes")
    return hashlib.sha256(salt + bytes.fromhex(qid) + canonical(row)
                          + bytes(emb_f32_le)).digest()


def check_row(row) -> None:
    """The one row grammar (schema section 1): the shape a released row must have to be
    asked, priced and graded. The TD harness asks only rows this accepts
    (harness_v6.check_question calls it), so a row the batch admits is a row every TD asks;
    the graders check their own part. BatchRefused otherwise."""
    if not isinstance(row, dict) or set(row) != ROW_KEYS:
        raise BatchRefused(f"a row has exactly the keys {sorted(ROW_KEYS)}")
    if row["qid"] != question_id(row):
        raise BatchRefused("a row's qid is not its hash")
    if row["family"] not in FAMILIES:
        raise BatchRefused(f"unknown family {row['family']!r}")
    if not isinstance(row["source"], str) or not (row["source"] == "generated"
                                                  or row["source"].startswith("public:")):
        raise BatchRefused("a row's source is generated or public:<id>")
    msgs = row["messages"]
    if (not isinstance(msgs, list) or not msgs
            or not all(isinstance(m, dict) and m.get("role") in ROLES for m in msgs)):
        raise BatchRefused("a row's messages are a nonempty list of messages with a role of "
                           f"{sorted(ROLES)}")
    if msgs[-1]["role"] not in ANSWER_ROLES:
        raise BatchRefused("a row's last message is the turn to answer (user or tool)")
    if not isinstance(row["tools"], list) or not all(isinstance(t, dict) for t in row["tools"]):
        raise BatchRefused("a row's tools are a list of tool schemas")
    from fugal_subnet import graders_v6
    if not isinstance(row["grader"], dict) or row["grader"].get("kind") not in graders_v6.KINDS:
        raise BatchRefused("a row's grader names one of the v6 grader kinds")
    try:
        from fugal_subnet.v6 import router_input
        router_input.render_question(row)
    except ValueError as e:
        raise BatchRefused(f"a row the router cannot read ({e})") from None
    n = row["in_tokens"]
    if type(n) is not int or not 1 <= n <= K.PROMPT_MAX_TOKENS:
        raise BatchRefused(f"a row's in_tokens must be in [1, {K.PROMPT_MAX_TOKENS}]")


# --- the draw ----------------------------------------------------------------------------------


def _feistel(key: bytes, bits: int, x: int) -> int:
    """One keyed bijection of [0, 2**bits) (bits even, >= 2): FEISTEL_ROUNDS balanced rounds,
    the round function HMAC-SHA256(key, round || right half)."""
    half = bits // 2
    mask = (1 << half) - 1
    left, right = x >> half, x & mask
    for r in range(FEISTEL_ROUNDS):
        f = hmac.new(key, bytes([r]) + right.to_bytes(8, "big"), hashlib.sha256).digest()
        left, right = right, left ^ (int.from_bytes(f[:8], "big") & mask)
    return (left << half) | right


def permuted(batch_key: bytes, count: int, position: int) -> int:
    """The index at `position` of the batch's keyed order (module docstring): the Feistel
    bijection on the smallest even-bit domain holding `count`, cycle-walked into
    [0, count)."""
    if type(count) is not int or count < 1 or type(position) is not int \
            or not 0 <= position < count:
        raise ValueError("a position is an integer in [0, count)")
    key = hashlib.sha256(DRAW_DOMAIN + bytes(batch_key)).digest()
    bits = max(2, (count - 1).bit_length())
    bits += bits % 2
    x = position
    while True:
        x = _feistel(key, bits, x)
        if x < count:
            return x


def draw(batch_key: bytes, count: int, cursor: int, n: int) -> list[int]:
    """`n` indices of a batch of `count` rows: positions cursor .. cursor + n - 1 of its keyed
    order (module docstring); all that remain when fewer than `n` do."""
    if type(count) is not int or count < 0 or type(n) is not int or n < 0:
        raise ValueError("count and n are non-negative integers")
    if type(cursor) is not int or not 0 <= cursor <= count:
        raise ValueError(f"the cursor {cursor!r} is not in [0, {count}]")
    return [permuted(batch_key, count, p) for p in range(cursor, min(count, cursor + n))]


# --- the release -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Released:
    """One drawn row as released: its batch index, the row, its embedding and its salt."""

    index: int
    row: Mapping
    emb: np.ndarray            # (EMB_DIM,) float32
    salt: bytes = b""          # SALT_LEN bytes (module docstring)

    @property
    def qid(self) -> str:
        return str(self.row["qid"])

    @property
    def in_tokens(self) -> int:
        return int(self.row["in_tokens"])


def _emb_bytes(emb) -> bytes:
    a = np.ascontiguousarray(np.asarray(emb, dtype="<f4"))
    if a.shape != (K.EMB_DIM,) or not np.isfinite(a).all():
        raise BatchRefused(f"an embedding is ({K.EMB_DIM},) finite float32")
    return a.tobytes()


def release_bytes(batch_id: str, epoch: int, rows: Sequence[Released]) -> bytes:
    """The canonical release document: {format, batch_id, epoch, rows: [{i, row, emb, salt}]}
    with each embedding the base64 of its little-endian float32 bytes and each salt in hex,
    rows in draw order."""
    for r in rows:
        if len(bytes(r.salt)) != SALT_LEN:
            raise BatchRefused(f"a released row carries its {SALT_LEN}-byte salt")
    doc = {"format": RELEASE_FORMAT, "batch_id": str(batch_id), "epoch": int(epoch),
           "rows": [{"i": int(r.index), "row": r.row,
                     "emb": base64.b64encode(_emb_bytes(r.emb)).decode("ascii"),
                     "salt": bytes(r.salt).hex()}
                    for r in rows]}
    return canonical(doc)


def parse_release(raw: bytes) -> tuple[str, int, list[Released]]:
    """(batch_id, epoch, rows) of canonical release bytes; BatchRefused otherwise."""
    try:
        doc = json.loads(bytes(raw).decode("utf-8"), parse_float=None)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise BatchRefused(f"the release is not JSON ({e})") from None
    if not isinstance(doc, dict) or set(doc) != {"format", "batch_id", "epoch", "rows"} \
            or doc["format"] != RELEASE_FORMAT:
        raise BatchRefused(f"not a {RELEASE_FORMAT} document")
    if type(doc["epoch"]) is not int or not isinstance(doc["batch_id"], str) \
            or not isinstance(doc["rows"], list):
        raise BatchRefused("a release names its batch and epoch and lists rows")
    rows = []
    for r in doc["rows"]:
        if not isinstance(r, dict) or set(r) != {"i", "row", "emb", "salt"} \
                or type(r["i"]) is not int or not isinstance(r["emb"], str) \
                or not isinstance(r["salt"], str) or not _HEX64.fullmatch(r["salt"]):
            raise BatchRefused("a released row is {i, row, emb, salt}")
        try:
            b = base64.b64decode(r["emb"].encode("ascii"), validate=True)
        except (ValueError, UnicodeEncodeError):
            raise BatchRefused("a released embedding is base64") from None
        if len(b) != 4 * K.EMB_DIM:
            raise BatchRefused(f"a released embedding is {4 * K.EMB_DIM} bytes")
        rows.append(Released(index=r["i"], row=r["row"],
                             emb=np.frombuffer(b, dtype="<f4").copy(),
                             salt=bytes.fromhex(r["salt"])))
    if canonical(doc) != bytes(raw):
        raise BatchRefused("the release is not in its canonical form")
    return doc["batch_id"], doc["epoch"], rows


def check_release(table: Table, rows: Sequence[Released], drawn: Sequence[int]) -> None:
    """BatchRefused unless `rows` are exactly the `drawn` indices, in order, each row well
    formed with its embedding hashing to its table entry."""
    if [r.index for r in rows] != list(drawn):
        raise BatchRefused("the released rows are not the epoch's draw")
    qids = set()
    for r in rows:
        check_row(r.row)
        if r.qid in qids:
            raise BatchRefused("a question appears twice in the release")
        qids.add(r.qid)
        if row_hash(r.row, _emb_bytes(r.emb), r.salt) != table.h(r.index):
            raise BatchRefused(f"row {r.index} does not match its table entry")


def release_sizes(hotkeys: int, menu_entries: int) -> tuple[int, int]:
    """(coverage rows, exam rows) an epoch can use at most: as many coverage questions as
    the coverage call ceiling could fill with every entry, and as many exam questions as the
    exam call ceiling could hold with B*'s VOTES calls on each (B* is graded on every exam
    question, so no exam can take more). exam.build_epoch uses a prefix of the draw within
    these bounds."""
    if hotkeys <= 0 or menu_entries <= 0:
        return 0, 0
    return ((K.COVERAGE_MAX_CALLS_PER_HOTKEY * hotkeys) // menu_entries,
            (K.EXAM_MAX_CALLS_PER_HOTKEY * hotkeys) // K.VOTES)


def draw_size(hotkeys: int, menu_entries: int) -> int:
    """How many rows the root draws to build an epoch: both bounds and the one row that may
    end the coverage slice. It releases only the prefix the epoch uses (exam.build_epoch)."""
    cov, exam = release_sizes(hotkeys, menu_entries)
    return cov + 1 + exam if cov + exam else 0


# --- the embedding check ------------------------------------------------------------------------


def check_sample(key: bytes, epoch: int, rows: Sequence[Released],
                 k: int = K.EMBED_CHECK_ROWS) -> list[Released]:
    """The `k` released rows this validator recomputes: the lowest HMAC(key, epoch, index),
    `key` a secret of this validator alone."""
    if not key:
        raise ValueError("the check's key is this validator's own secret")
    ranked = sorted(rows, key=lambda r: hmac.new(
        bytes(key), CHECK_DOMAIN + int(epoch).to_bytes(8, "big") + int(r.index).to_bytes(8, "big"),
        hashlib.sha256).digest())
    return ranked[:max(0, int(k))]


def check_embeddings(sample: Sequence[Released],
                     compute: Callable[[Mapping], np.ndarray]) -> str | None:
    """Why the released embeddings of `sample` are not this node's own (`compute(row)`, the
    CPU embedding, e.g. `cpu_embedder()`), within epoch_embeddings.close, or None."""
    from fugal_subnet.epoch_embeddings import close

    if not sample:
        return None
    local = np.stack([np.asarray(compute(r.row), dtype=np.float32) for r in sample])
    published = np.stack([np.asarray(r.emb, dtype=np.float32) for r in sample])
    why = close(local, published)
    return None if why is None else f"rows {[r.index for r in sample]}: {why}"


def cpu_embedder(directory=None) -> Callable[[Mapping], np.ndarray]:
    """The CPU embedding of a row: the pinned tokenizer and backbone over the router window
    (router_input.encode, backbone.embed_ids). Loads the backbone on first use; a load that
    fails holds nothing, so the next call loads again."""
    from fugal_subnet.v6 import backbone, router_input

    state: dict = {}

    def compute(row: Mapping) -> np.ndarray:
        if "model" not in state:
            tok = backbone.load_tokenizer(directory)
            model = backbone.load_model(directory)
            state.update(tok=tok, model=model)
        ids, _n = router_input.encode(dict(row), state["tok"])
        return backbone.embed_ids(state["model"], ids)

    return compute
