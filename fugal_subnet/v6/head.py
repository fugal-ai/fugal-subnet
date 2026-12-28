"""Protocol v6's head: one shape, its loader, and the pick with a per-question cost.

THE FILE (.npz; SCHEMA-v6 section 4). Exactly these members:

    W1 (H, D_IN)  b1 (H,)  W2 (M, H)  b2 (M,)    little-endian float32 or float64
    models  (M,)  unicode ids `model@effort`, unique, nonempty, at most 256 characters
    lam     ()    the head's own lambda, finite, in (0, HEAD_LAM_MAX]
    input_spec, backbone_revision, provenance    unicode scalars

with 1 <= H <= HEAD_HIDDEN_MAX, 1 <= M <= HEAD_ROWS_MAX, D_IN = 1024 (or 1027 when the
pilot ships the three extra inputs), `input_spec` == constants.INPUT_SPEC and
`backbone_revision` == v6/backbone.REVISION. Every value finite and within
head_odds.HEAD_MAX_ABS_PARAM; every row of W1 and W2 within head_v2.ROW_NORM_CAP_HIDDEN (the
existing caps, exact). Read under the existing archive bounds (config.HEAD_MAX_BYTES, the
declared decompressed size, success_contract.read_archive: no pickle, bounded members).

THE ODDS. P(entry right | q) is the logistic of z_m = W2_m . relu(rn32(W1 x + b1)) + b2_m,
as an integer in 0..ODDS_SCALE, evaluated exactly as head_v2 does it (`forward` here is
head_v2.forward with the input width read from W1: the exact path's integers by
construction, whatever the BLAS). Only rows whose id is on the epoch's menu are evaluated;
a row for any other id is never read (head_odds.menu_rows matches rows by id).

THE PICK (D21). For each question q, over the menu entries e the head has a row for:

    pick(q) = argmax_e  odds(q, e) / ODDS_SCALE - lam * cost(q, e)
    cost(q, e) = (in_tokens(q) * price_in(e) + out_mean(e) * price_out(e))  dollars

with prices in picodollars per token and out_mean in milli-tokens (menu_state's units), so
cost(q, e) = (in_tokens * 1000 * price_in + out_mean * price_out) / 10^15. lam is the head's
own value read exactly (a Fraction of its stored double). Both sides are scaled by the common
denominator, so the comparison is between Python integers: exact, the same on every node.
Ties go to the earlier entry in the menu's order. A question with no entry the head has a
row for has no pick (None).
"""
from __future__ import annotations

import io
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from fugal_subnet.v6 import constants as K

FIELDS = frozenset({"W1", "b1", "W2", "b2", "models", "lam", "input_spec",
                    "backbone_revision", "provenance"})
PARAM_FIELDS = ("W1", "b1", "W2", "b2")
PARAM_DTYPES = ("<f4", "<f8")
MAX_ID_LEN = 256
PICO = 10**12            # picodollars in a dollar (menu_state.PICO)
MILLI = 1000             # milli-tokens in a token (menu_state.MILLI)


@dataclass(frozen=True)
class Head:
    """A loaded v6 head."""

    mlp: object                    # head_v2.Mlp: W1, b1, W2, b2 as stored
    models: tuple[str, ...]
    lam: Fraction                  # the stored double, exactly
    input_spec: str
    backbone_revision: str
    provenance: str

    @property
    def hidden(self) -> int:
        return int(self.mlp.W1.shape[0])


def _scalar(z: dict, key: str) -> str:
    a = z[key]
    if a.shape != () or a.dtype.kind != "U":
        raise ValueError(f"{key} must be a unicode scalar")
    return str(a)


def validate(z: dict, *, input_spec: str | None = None, d_in: int | None = None) -> Head:
    """The v6 acceptance of a head's arrays (module docstring), or ValueError.
    `input_spec` / `d_in` default to the compiled constants (tests pass others)."""
    from fugal_subnet import head_v2
    from fugal_subnet.head_odds import HEAD_MAX_ABS_PARAM
    from fugal_subnet.v6 import backbone

    spec = K.INPUT_SPEC if input_spec is None else input_spec
    width = K.D_IN if d_in is None else int(d_in)
    fields = set(z)
    if fields != FIELDS:
        raise ValueError(f"unsupported head fields: {sorted(fields ^ FIELDS)}")
    if _scalar(z, "input_spec") != spec:
        raise ValueError(f"unsupported input_spec (this release reads {spec!r})")
    if _scalar(z, "backbone_revision") != backbone.REVISION:
        raise ValueError("unsupported backbone_revision")
    provenance = _scalar(z, "provenance")
    if not provenance.strip():
        raise ValueError("missing provenance")
    models = z["models"]
    if models.ndim != 1 or models.dtype.kind != "U" or not 1 <= len(models) <= K.HEAD_ROWS_MAX:
        raise ValueError(f"a v6 head carries 1 to {K.HEAD_ROWS_MAX} rows, keyed by entry id")
    ids = [str(m) for m in models.tolist()]
    if len(set(ids)) != len(ids) or any(not m.strip() or len(m) > MAX_ID_LEN for m in ids):
        raise ValueError("row ids must be unique, nonempty and bounded")
    lam = z["lam"]
    if lam.shape != () or lam.dtype.kind != "f" or not np.isfinite(lam):
        raise ValueError("lam must be a finite float scalar")
    lam_q = Fraction(float(lam))
    if not 0 < lam_q <= K.HEAD_LAM_MAX:
        raise ValueError(f"lam must be in (0, {K.HEAD_LAM_MAX}]")
    W1 = z["W1"]
    if W1.ndim != 2 or not 1 <= W1.shape[0] <= K.HEAD_HIDDEN_MAX or W1.shape[1] != width:
        raise ValueError(f"W1 must be (H, {width}) with 1 <= H <= {K.HEAD_HIDDEN_MAX}")
    H, M = int(W1.shape[0]), len(ids)
    shapes = {"W1": (H, width), "b1": (H,), "W2": (M, H), "b2": (M,)}
    for key in PARAM_FIELDS:
        a = z[key]
        if np.dtype(a.dtype).str not in PARAM_DTYPES:
            raise ValueError(f"{key} must be little-endian float32 or float64, not "
                             f"{np.dtype(a.dtype).str}")
        if a.shape != shapes[key]:
            raise ValueError(f"{key} must have shape {shapes[key]}, not {a.shape}")
        if not np.isfinite(a).all():
            raise ValueError(f"head {key} holds a value that is not finite")
        if a.size and float(np.abs(a).max()) > HEAD_MAX_ABS_PARAM:
            raise ValueError(f"head {key} holds a value larger than {HEAD_MAX_ABS_PARAM:g} "
                             "in magnitude")
    for key in ("W1", "W2"):
        head_v2.check_row_norms(key, z[key], head_v2.ROW_NORM_CAP_HIDDEN)
    return Head(mlp=head_v2.mlp_of(z), models=tuple(ids), lam=lam_q,
                input_spec=_scalar(z, "input_spec"),
                backbone_revision=_scalar(z, "backbone_revision"), provenance=provenance)


def read_archive(data: bytes) -> dict:
    """A head file's arrays, read under the existing bounds before any array is parsed."""
    from fugal_subnet.config import HEAD_MAX_BYTES, HEAD_MAX_DECOMPRESSED_BYTES
    from fugal_subnet.vendor import success_contract as contract

    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("a head is bytes")
    data = bytes(data)
    if len(data) > HEAD_MAX_BYTES:
        raise ValueError(f"Head too large: {len(data)} bytes (max {HEAD_MAX_BYTES})")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            total = sum(info.file_size for info in zf.infolist())
    except Exception as e:  # noqa: BLE001 - miner bytes: a refusal with its reason
        raise ValueError(f"Head is not a valid .npz archive ({type(e).__name__})") from e
    if total > HEAD_MAX_DECOMPRESSED_BYTES:
        raise ValueError(f"Head decompresses to {total} bytes (max {HEAD_MAX_DECOMPRESSED_BYTES})")
    try:
        return contract.read_archive(data)
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001 - e.g. a compression method zipfile cannot unpack
        raise ValueError(f"Head is not a readable .npz archive ({type(e).__name__})") from e


def load(data: bytes, **kw) -> Head:
    """Load a v6 head from raw .npz bytes (`read_archive`, then `validate`)."""
    return validate(read_archive(data), **kw)


def make_head(W1, b1, W2, b2, models, lam, provenance, *, input_spec: str | None = None,
              d_in: int | None = None) -> dict:
    """A v6 head's arrays (float32 parameters), checked by `validate`."""
    from fugal_subnet.v6 import backbone

    z = dict(W1=np.asarray(W1, dtype="<f4"), b1=np.asarray(b1, dtype="<f4"),
             W2=np.asarray(W2, dtype="<f4"), b2=np.asarray(b2, dtype="<f4"),
             models=np.asarray([str(m) for m in models]),
             lam=np.asarray(float(lam), dtype="<f8"),
             input_spec=np.asarray(K.INPUT_SPEC if input_spec is None else input_spec),
             backbone_revision=np.asarray(backbone.REVISION),
             provenance=np.asarray(str(provenance)))
    validate(z, input_spec=input_spec, d_in=d_in)
    return z


def to_bytes(z: dict) -> bytes:
    """A head's arrays as .npz bytes (uncompressed, no pickle)."""
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


# --- the odds ----------------------------------------------------------------------------------


def forward(mlp, X, rows) -> np.ndarray:
    """(Q, len(rows)) int16: the exact odds of head rows `rows` on every question (row of
    X, (Q, D_IN)). head_v2.forward's computation, with the input width read from W1."""
    from fugal_subnet import head_v2
    from fugal_subnet.head_odds import _band, _settle, odds_of_logit

    head_v2._check_rounding()
    rows = [int(r) for r in rows]
    X = np.asarray(X)
    W1 = np.asarray(mlp.W1, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != W1.shape[1]:
        raise ValueError(f"inputs {X.shape} do not align with W1 {W1.shape}")
    q_n = X.shape[0]
    odds = np.empty((q_n, len(rows)), dtype=np.int16)
    if not rows or q_n == 0:
        return odds
    X64 = np.asarray(X, dtype=np.float64)
    b1 = np.asarray(mlp.b1, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        u = X64 @ W1.T + b1[None, :]
        e1 = _band(u, np.abs(W1).sum(axis=1), np.abs(X64).max(axis=1), b1, X64.shape[1])
        lo = (u - e1).astype(np.float32)
        hi = (u + e1).astype(np.float32)
        settled = ((lo == hi) | (hi <= 0)) & np.isfinite(u) & np.isfinite(e1)
    a = np.where(hi <= 0, 0.0, lo.astype(np.float64))
    a = np.where(a > 0, a, 0.0)
    for q, j in zip(*np.nonzero(~settled)):
        a[q, j] = head_v2._unit_exact(W1[j], b1[j], X64[q])
    W = np.asarray(mlp.W2, dtype=np.float64)[rows]
    bb = np.array([float(mlp.b2[r]) for r in rows], dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        z = a @ W.T + bb[None, :]
        e = _band(z, np.abs(W).sum(axis=1), np.abs(a).max(axis=1), bb, max(W1.shape[0], 5))
    got, ok = _settle(z, e)
    odds[:] = got
    for q in np.flatnonzero((~ok).any(axis=1)).tolist():
        ax = head_v2.activations_exact(mlp, X64[q])
        for j in np.flatnonzero(~ok[q]).tolist():
            odds[q, j] = odds_of_logit(head_v2.logit_exact(mlp, rows[j], ax))
    return odds


def forward_exact(mlp, X, rows) -> np.ndarray:
    """`forward`'s result by the exact path alone (tests, the determinism check)."""
    from fugal_subnet import head_v2

    return head_v2.forward_exact(mlp, X, rows)


# --- the pick ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class EntryPrice:
    """What a pick reads of one menu entry: its id and list prices, and its mean answer
    length (menu_state's units)."""

    id: str
    price_in: int            # picodollars per prompt token
    price_out: int           # picodollars per completion token
    out_mean: int            # milli-tokens: the entry's mean completion length

    def __post_init__(self):
        for f in ("price_in", "price_out", "out_mean"):
            v = getattr(self, f)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"{f} must be a non-negative integer, got {v!r}")
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("an entry id is a nonempty string")


def cost(in_tokens: int, entry: EntryPrice) -> Fraction:
    """cost(q, e) in dollars, exactly (D21)."""
    n = _tokens(in_tokens)
    return Fraction(n * MILLI * entry.price_in + entry.out_mean * entry.price_out, PICO * MILLI)


def _tokens(n) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 0:
        raise ValueError(f"in_tokens must be a non-negative integer, got {n!r}")
    return int(n)


@dataclass(frozen=True)
class Picks:
    """A head's odds and picks on one epoch's menu."""

    entries: tuple[str, ...]          # the menu's entry ids, in its order
    odds: np.ndarray                  # (questions, entries) int16; -1 where the head has no row
    picks: tuple[str | None, ...]     # per question; None when the head has no row on the menu


def pick_rows(odds: np.ndarray, have: Sequence[int], entries: Sequence[EntryPrice],
              in_tokens: Sequence[int], lam: Fraction) -> np.ndarray:
    """Per question, the index of the entry maximising odds / ODDS_SCALE - lam * cost(q, e)
    over the entries in `have`, ties to the earlier; -1 where `have` is empty. Integer
    arithmetic: with lam = n / d, utility * ODDS_SCALE * 10^15 * d is
    odds * 10^15 * d - ODDS_SCALE * n * (in_tokens * 1000 * price_in + out_mean * price_out)."""
    from fugal_subnet.head_odds import ODDS_SCALE

    lam = Fraction(lam)
    if lam < 0:
        raise ValueError("lam must be non-negative")
    n_l, d_l = lam.numerator, lam.denominator
    have = [int(j) for j in have]
    q_n = odds.shape[0]
    out = np.full(q_n, -1, dtype=np.int64)
    if not have or q_n == 0:
        return out
    if len(in_tokens) != q_n:
        raise ValueError("one in_tokens per question is required")
    scale = PICO * MILLI * d_l
    a = {j: ODDS_SCALE * n_l * MILLI * entries[j].price_in for j in have}
    b = {j: ODDS_SCALE * n_l * entries[j].out_mean * entries[j].price_out for j in have}
    rows = odds.tolist()
    for q in range(q_n):
        t = _tokens(in_tokens[q])
        row = rows[q]
        best, best_s = -1, None
        for j in have:
            s = int(row[j]) * scale - (t * a[j] + b[j])
            if best_s is None or s > best_s:
                best, best_s = j, s
        out[q] = best
    return out


def picks(head: Head, entries: Sequence[EntryPrice], X, in_tokens: Sequence[int]) -> Picks:
    """A v6 head's odds and picks on the epoch's menu (`entries`, in the menu's order), for
    questions with head inputs X (Q, D_IN) and router-input lengths `in_tokens` (module
    docstring, THE PICK)."""
    from fugal_subnet.head_odds import menu_rows

    entries = list(entries)
    ids = tuple(e.id for e in entries)
    if len(set(ids)) != len(ids):
        raise ValueError("menu entry ids must be unique")
    rows = menu_rows(head.models, ids)
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"inputs {X.shape} are not one row per question")
    out = np.full((X.shape[0], len(ids)), -1, dtype=np.int16)
    have = [j for j, r in enumerate(rows) if r is not None]
    if have:
        out[:, have] = forward(head.mlp, X, [rows[j] for j in have])
    best = pick_rows(out, have, entries, list(in_tokens), head.lam)
    return Picks(entries=ids, odds=out,
                 picks=tuple(None if j < 0 else ids[j] for j in best.tolist()))


def pick_exact(odds_row, have, entries, in_tokens: int, lam) -> int:
    """One question's pick by Fractions (the reference `pick_rows` is held to in tests)."""
    from fugal_subnet.head_odds import ODDS_SCALE

    best, best_u = -1, None
    for j in have:
        u = Fraction(int(odds_row[j]), ODDS_SCALE) - Fraction(lam) * cost(in_tokens, entries[j])
        if best_u is None or u > best_u:
            best, best_u = j, u
    return best

