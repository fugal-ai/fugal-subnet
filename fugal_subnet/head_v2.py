"""Head format 2: an optional hidden layer, a per-question token prediction,
row-norm caps and a trial (v0.12.0; from protocol v5.1.1's block).

The router's formula is pick = argmax over menu entries e of
P(right | q, e) - lam x cost(q, e). Format 1 (head_eval.load_head_v4) gives
P by a linear layer on the pinned 1024-wide question embedding h and prices
every pick of an entry at one number (menu_state.pick_costs). Format 2 adds:

(a) **A hidden layer.** `W1` (H, 1024), `b1` (H,), `W2` (rows, H), `b2`
    (rows,), 1 <= H <= HIDDEN_MAX, and the marker `head_format` = 2 (an
    integer scalar). A head carries either `W, b` or these, never both.
    z_m = W2_m . relu(rn32(W1 h + b1)) + b2_m, evaluated EXACTLY
    (`activations_exact`, `logit_exact`):

    1. u_j = fsum(W1_ji * h_i, b1_j): each product one IEEE-754 double
       multiply of the stored values (float32 x float32 is exact in a
       double), the sum `math.fsum`, correctly rounded and independent of
       order. No BLAS, no reduction whose order a kernel chooses.
    2. rn32(u_j): u_j rounded to binary32, round-to-nearest, ties to even
       (IEEE-754's default), subnormals kept, by `struct.pack('<f')`
       (`round_f32`; the host's conversion is checked against IEEE on first
       use, `_check_rounding`, as head_odds checks its threshold table).
       |u_j| <= 1024 x 1e6 x 1.001 + 1e6, far inside binary32's range.
    3. a_j = max(rn32(u_j), 0) (ReLU), a binary32 value held in a double.
    4. z_m = fsum(W2_mj * a_j, b2_m): products of binary32 values are exact
       in a double again; then the odds are head_odds' pinned threshold
       table (no exponential anywhere).

(b) **Tokens per question.** Optional `T2` (rows, H) and `t2` (rows,), both
    or neither: y_m = fsum(T2_mj * a_j, t2_m) is the head's predicted
    log2(output tokens) of entry m on the question. It is quantised exactly:
    k = floor(64 y) computed from the double as a Fraction, clamped to
    [0, TOKENS_K_MAX] (TOKENS_K_MAX = ceil(64 log2 MAX_ANSWER_TOKENS), exact
    in integers), and the tokens are TOKENS[k] = round-half-up(2^(k/64)), a
    table built with `decimal` and pinned by its sha256 (TOKENS_SHA256), like
    the logit thresholds. The pick prices entry m on that question at
    price_in x (its pick mean_in) + price_out x TOKENS[k] (head_odds), in the
    exact Fractions of menu_state._cost. Predicted cost enters the PICK only:
    nothing is scored on it (LIVE_MENU_V4.md 11.2, constraint 5).

(c) **Row-norm caps** (every head from the block, format 1 and 2): each row
    of W within ROW_NORM_CAP_LINEAR; each row of W1, W2 and T2 within
    ROW_NORM_CAP_HIDDEN (`check_row_norms`: the exact sum of squares against
    cap^2, both rationals).

(d) **The trial** (`trial`): a format-2 head is examined and published from
    the block but cannot hold or take the seat for TRIAL_EPOCHS epochs
    (seat_v5.SeatRules.v2_trial). Linear heads are unaffected.

THE FAST PATH (`forward`) gives the same integers by construction, in the
manner of head_odds.odds_matrix:

    Stage 1. u = H W1^T + b1 in float64 (any BLAS, any order, FMA or not).
    head_odds._band(u, |W1_j|_1, |h|_inf, b1, 1024) is a half-width E1 with
    the exact u_j in [fl(u - E1), fl(u + E1)] (head_odds' derivation: the
    exact path's own roundings, the fast path's gamma_n bound, subnormal
    flushing, and the rounding of u +- E1 itself are all inside it). rn32 is
    monotone non-decreasing, so rn32(lo) <= rn32(exact u_j) <= rn32(hi).
    A unit is SETTLED when rn32(lo) == rn32(hi) (its binary32 value is that
    one) or rn32(hi) <= 0 (ReLU gives 0 whatever the value); both cases fix
    a_j exactly, bit for bit. (A band of ~1e-11 against binary32's spacing
    of ~1e-8 leaves about one unit in a thousand unsettled.) numpy's float64 -> float32 cast is the same
    IEEE round-to-nearest-even conversion as struct's (`_check_rounding`
    holds both to the same answers on ties and subnormals).
    Stage 2. On a question whose every unit is settled the activations ARE
    the exact ones, so the output layer is a linear head on a binary32 input
    of width H: z = A W2^T + b2 in float64 and head_odds._band(z, |W2_m|_1,
    |a|_inf, b2, max(H, 5)) bounds |z - exact z|; the threshold decision is
    head_odds._settle's (the exact odds lie between the counts at z -+ E2;
    equal counts ARE the odds). The token output is the same with the edges
    j/64 (j = 1..TOKENS_K_MAX, exact doubles) in place of the thresholds: the
    clamped floor of 64 y is the number of edges at or below y.
    Fallback. An unsettled unit is computed by the exact path (that unit
    alone: the question's activations are then all exact), and any
    (question, row) whose stage-2 band holds a threshold or an edge is
    computed by the exact path. So every odds and token step returned is the
    exact path's.

DETERMINISM. Exact doubles, `math.fsum`, binary32 rounding, Fractions and
integers; no exponential, no logarithm at run time, no BLAS on the exact
path; the result is independent of row order, question order and host.
"""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction

import numpy as np

from fugal_subnet import config
from fugal_subnet.menu_rules import MAX_ANSWER_TOKENS

HEAD_FORMAT = 2
# The widest hidden layer a format-2 head may have.
HIDDEN_MAX = 64
_DIM = 1024                         # the pinned embedding's width (head_eval._V4_DIM)
# Token predictions are quantised to 1/TOKEN_STEPS of a binary log.
TOKEN_STEPS = 64
# ceil(TOKEN_STEPS x log2(MAX_ANSWER_TOKENS)), in integers: the least k with
# 2^k >= MAX_ANSWER_TOKENS^TOKEN_STEPS.
TOKENS_K_MAX = (int(MAX_ANSWER_TOKENS) ** TOKEN_STEPS - 1).bit_length()
# sha256 of the token table's integers, each as 8 big-endian bytes, in order.
TOKENS_SHA256 = "744f86740e03ac02b39e71765338486026866b14c31b46c9fdda4d4ae20c0139"

# The fields of a format-2 head file (head_eval.validate_head_v4 with the v2
# rules). Everything else a format-1 head may carry optionally, it may too.
V2_REQUIRED_FIELDS = frozenset({"W1", "b1", "W2", "b2", "head_format", "models", "contract",
                                "profile_id", "backbone_revision", "provenance", "lam"})
V2_TOKEN_FIELDS = frozenset({"T2", "t2"})
V2_PARAM_FIELDS = ("W1", "b1", "W2", "b2", "T2", "t2")

ROW_NORM_CAP_LINEAR = Fraction(str(config.HEAD_ROW_NORM_CAP_LINEAR))
ROW_NORM_CAP_HIDDEN = Fraction(str(config.HEAD_ROW_NORM_CAP_HIDDEN))
TRIAL_EPOCHS = int(config.HEAD_V2_TRIAL_EPOCHS)
if ROW_NORM_CAP_LINEAR <= 0 or ROW_NORM_CAP_HIDDEN <= 0 or TRIAL_EPOCHS < 0:
    raise ValueError("head row-norm caps must be positive and the trial non-negative")


# --- the gate ---------------------------------------------------------------------------------


def active(epoch: int, v511_block: int | None) -> bool:
    """Whether epoch `epoch` reads heads under the v0.12.0 rules (format 2
    accepted, every head's rows capped): from the first epoch at or after
    protocol v5.1.1's block (config.v5_1_1_block); off while it is unset.
    The one gate of these rules."""
    from fugal_subnet import v5_rules

    return v5_rules.active(int(epoch), v511_block)


def trial(epoch: int, v511_block: int | None) -> bool:
    """Whether deciding epoch `epoch` is in format 2's trial: the
    TRIAL_EPOCHS epochs from the block's first epoch."""
    from fugal_subnet import v5_rules

    first = v5_rules.first_epoch(v511_block)
    return first is not None and first <= int(epoch) < first + TRIAL_EPOCHS


def trial_end(v511_block: int | None) -> int | None:
    """The first epoch a format-2 head may hold or take the seat, or None."""
    from fugal_subnet import v5_rules

    first = v5_rules.first_epoch(v511_block)
    return None if first is None else first + TRIAL_EPOCHS


# --- binary32 rounding ------------------------------------------------------------------------


def round_f32(x: float) -> float:
    """x rounded to IEEE-754 binary32, round-to-nearest, ties to even,
    subnormals kept (struct's 'f' conversion, checked by `_check_rounding`)."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


# (input, the binary32 value IEEE-754 rounding to nearest-even gives it)
_ROUNDING_CASES = (
    (1.0 + 2.0 ** -24, 1.0),                              # a tie: to the even neighbour
    (1.0 + 3 * 2.0 ** -24, 1.0 + 2.0 ** -22),             # a tie: up to the even neighbour
    (1.0 + 2.0 ** -24 + 2.0 ** -40, 1.0 + 2.0 ** -23),    # just past a tie: up
    (2.0 ** -149, 2.0 ** -149),                           # the least subnormal
    (2.0 ** -150, 0.0),                                   # a tie with zero: to zero
    (3 * 2.0 ** -150, 2.0 ** -148),                       # a subnormal tie: to even
    (1e-40, 9.99994610111476e-41),                        # a subnormal is kept
    (-(1.0 + 2.0 ** -24), -1.0),
    (16777217.0, 16777216.0),                             # 2^24 + 1: a tie, to even
    (0.1, 0.10000000149011612),
)
_ROUNDING_OK = False


def _check_rounding() -> None:
    """Refuse to evaluate a hidden layer on a host whose binary32 conversion
    (struct's or numpy's) is not IEEE round-to-nearest-even with subnormals:
    it would compute activations differently from every other validator."""
    global _ROUNDING_OK
    if _ROUNDING_OK:
        return
    xs = np.array([c[0] for c in _ROUNDING_CASES], dtype=np.float64)
    want = [c[1] for c in _ROUNDING_CASES]
    got_struct = [round_f32(x) for x in xs.tolist()]
    got_numpy = xs.astype(np.float32).astype(np.float64).tolist()
    if got_struct != want or got_numpy != want:
        raise RuntimeError("head_v2: this host's binary32 rounding is not IEEE-754 "
                           "round-to-nearest-even with subnormals; it would compute hidden "
                           "activations differently from every other validator")
    _ROUNDING_OK = True


# --- the token table --------------------------------------------------------------------------


def _build_tokens(prec: int = 40) -> tuple[int, ...]:
    out = []
    with localcontext() as ctx:
        # The table is the same at 40, 60 and 100 digits (tests/test_head_v2.py).
        ctx.prec = prec
        steps = Decimal(TOKEN_STEPS)
        for k in range(TOKENS_K_MAX + 1):
            v = Decimal(2) ** (Decimal(k) / steps)
            out.append(int(v.quantize(Decimal(1), rounding=ROUND_HALF_UP)))
    return tuple(out)


def tokens_digest(table) -> str:
    return hashlib.sha256(b"".join(struct.pack(">Q", int(t)) for t in table)).hexdigest()


_TOKENS: tuple[int, ...] | None = None


def tokens_table() -> tuple[int, ...]:
    """TOKENS[k] = round-half-up(2^(k / TOKEN_STEPS)), k = 0..TOKENS_K_MAX,
    built on first use and checked against its pinned digest."""
    global _TOKENS
    if _TOKENS is None:
        table = _build_tokens()
        got = tokens_digest(table)
        if got != TOKENS_SHA256:
            raise RuntimeError(f"head_v2: the token table differs from the pinned one ({got} != "
                               f"{TOKENS_SHA256}); this host would price picks differently")
        _TOKENS = table
    return _TOKENS


def token_step(y: float) -> int:
    """The token step of a predicted log2(tokens) y: floor(TOKEN_STEPS x y),
    exact (a Fraction of the double), clamped to [0, TOKENS_K_MAX]."""
    if y != y or y in (math.inf, -math.inf):
        raise ValueError("a token prediction is not a finite number")
    k = math.floor(Fraction(y) * TOKEN_STEPS)
    return min(max(k, 0), TOKENS_K_MAX)


_EDGES: np.ndarray | None = None


def _edges() -> np.ndarray:
    """j / TOKEN_STEPS for j = 1..TOKENS_K_MAX, exact doubles: the clamped
    step of y is the number of them at or below y."""
    global _EDGES
    if _EDGES is None:
        _EDGES = np.arange(1, TOKENS_K_MAX + 1, dtype=np.float64) / TOKEN_STEPS
    return _EDGES


# --- row-norm caps ----------------------------------------------------------------------------


def _sq_norm_exact(row) -> Fraction:
    return sum((Fraction(x) ** 2 for x in np.asarray(row, dtype=np.float64).tolist()),
               Fraction(0))


def row_over_cap(A, cap: Fraction) -> int | None:
    """The index of the first row of `A` whose L2 norm exceeds `cap`, or
    None. Exact: a float64 sum of squares decides only where it is provably
    on one side (its relative error is at most gamma_(n+1) < 2^-40 for n <=
    1024 and its absolute underflow loss under 2^-900, both far inside the
    2^-30 and 2^-900 margins used); every other row is summed in Fractions."""
    A = np.asarray(A, dtype=np.float64)
    if A.ndim == 1:
        A = A[None, :]
    cap2 = Fraction(cap) ** 2
    rel, tiny = Fraction(1, 2 ** 30), Fraction(1, 2 ** 900)
    with np.errstate(over="ignore", invalid="ignore"):
        s = np.einsum("ij,ij->i", A, A)
    for i, v in enumerate(s.tolist()):
        if math.isfinite(v):
            f = Fraction(v)
            if f * (1 + rel) + tiny < cap2:
                continue
            if f * (1 - rel) - tiny > cap2:
                return i
        if _sq_norm_exact(A[i]) > cap2:
            return i
    return None


def check_row_norms(name: str, A, cap: Fraction) -> None:
    """Refuse a head whose `name` array has a row with L2 norm over `cap`."""
    i = row_over_cap(A, cap)
    if i is not None:
        raise ValueError(f"head {name} row {i} has an L2 norm above the cap {cap} "
                         "(head_v2 row-norm caps, from the v5.1.1 block)")


# --- the head ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Mlp:
    """A format-2 head's parameters as stored (float32 or float64 arrays)."""

    W1: np.ndarray        # (H, 1024)
    b1: np.ndarray        # (H,)
    W2: np.ndarray        # (rows, H)
    b2: np.ndarray        # (rows,)
    T2: np.ndarray | None           # (rows, H): predicted log2 output tokens, or None
    t2: np.ndarray | None           # (rows,), or None

    @property
    def hidden(self) -> int:
        return int(self.W1.shape[0])

    @property
    def has_tokens(self) -> bool:
        return self.T2 is not None


def mlp_of(z: dict) -> Mlp:
    return Mlp(W1=z["W1"], b1=z["b1"], W2=z["W2"], b2=z["b2"],
               T2=z.get("T2"), t2=z.get("t2"))


def validate(z: dict, n_rows: int) -> Mlp:
    """The format-2 arrays of a head's fields (every other field is
    head_eval's): shapes, dtypes (<f4 or <f8), finite values within
    head_odds.HEAD_MAX_ABS_PARAM, and the hidden cap on every row of W1, W2
    and T2. ValueError otherwise."""
    from fugal_subnet.head_eval import V4_PARAM_DTYPES
    from fugal_subnet.head_odds import HEAD_MAX_ABS_PARAM

    hf = z["head_format"]
    if hf.shape != () or hf.dtype.kind not in "iu" or int(hf) != HEAD_FORMAT:
        raise ValueError(f"head_format must be the integer {HEAD_FORMAT}")
    if ("T2" in z) != ("t2" in z):
        raise ValueError("a format-2 head carries T2 and t2 together, or neither")
    W1 = z["W1"]
    if W1.ndim != 2 or not 1 <= W1.shape[0] <= HIDDEN_MAX or W1.shape[1] != _DIM:
        raise ValueError(f"W1 must be (H, {_DIM}) with 1 <= H <= {HIDDEN_MAX}")
    H = int(W1.shape[0])
    shapes = {"W1": (H, _DIM), "b1": (H,), "W2": (n_rows, H), "b2": (n_rows,),
              "T2": (n_rows, H), "t2": (n_rows,)}
    for key in V2_PARAM_FIELDS:
        if key not in z:
            continue
        a = z[key]
        if np.dtype(a.dtype).str not in V4_PARAM_DTYPES:
            raise ValueError(f"{key} must be little-endian float32 or float64, not "
                             f"{np.dtype(a.dtype).str}")
        if a.shape != shapes[key]:
            raise ValueError(f"{key} must have shape {shapes[key]}, not {a.shape}")
        if not np.isfinite(a).all():
            raise ValueError(f"head {key} holds a value that is not finite")
        if a.size and float(np.abs(a).max()) > HEAD_MAX_ABS_PARAM:
            raise ValueError(f"head {key} holds a value larger than {HEAD_MAX_ABS_PARAM:g} "
                             "in magnitude")
    for key in ("W1", "W2", "T2"):
        if key in z:
            check_row_norms(key, z[key], ROW_NORM_CAP_HIDDEN)
    return mlp_of(z)


# --- the exact forward pass -------------------------------------------------------------------


def activations_exact(mlp: Mlp, hidden) -> tuple[float, ...]:
    """a = relu(rn32(fsum(W1_j * h, b1_j))) for every hidden unit j: the
    module's steps 1-3, exact and independent of every order."""
    _check_rounding()
    W1 = np.asarray(mlp.W1, dtype=np.float64)
    h = np.asarray(hidden, dtype=np.float64)
    if h.shape != (W1.shape[1],):
        raise ValueError(f"embedding {h.shape} does not align with W1 {W1.shape}")
    b1 = np.asarray(mlp.b1, dtype=np.float64)
    return tuple(_unit_exact(W1[j], b1[j], h) for j in range(W1.shape[0]))


def _unit_exact(w_row: np.ndarray, bias, h: np.ndarray) -> float:
    """One hidden unit, exactly: relu(rn32(fsum(w * h, bias))), +0.0 for
    every non-positive value. `w_row` and `h` are float64 arrays of the
    stored values; the products are elementwise (one IEEE multiply each)."""
    r = round_f32(math.fsum([*(w_row * h).tolist(), float(bias)]))
    return r if r > 0.0 else 0.0


def _out_exact(Wrow, bias, a) -> float:
    w = np.asarray(Wrow, dtype=np.float64)
    return math.fsum([*(w * np.asarray(a, dtype=np.float64)).tolist(), float(bias)])


def logit_exact(mlp: Mlp, row: int, a) -> float:
    """z_m = fsum(W2_m * a, b2_m) on exact activations `a`."""
    return _out_exact(mlp.W2[row], mlp.b2[row], a)


def tokens_logit_exact(mlp: Mlp, row: int, a) -> float:
    """y_m = fsum(T2_m * a, t2_m): the predicted log2(output tokens)."""
    if mlp.T2 is None:
        raise ValueError("this head predicts no tokens")
    return _out_exact(mlp.T2[row], mlp.t2[row], a)


def odds_exact(mlp: Mlp, row: int, hidden) -> int:
    """The exact integer odds of row `row` on one question (head_odds' table)."""
    from fugal_subnet.head_odds import odds_of_logit

    return odds_of_logit(logit_exact(mlp, row, activations_exact(mlp, hidden)))


def step_exact(mlp: Mlp, row: int, hidden) -> int:
    """The exact token step of row `row` on one question."""
    return token_step(tokens_logit_exact(mlp, row, activations_exact(mlp, hidden)))


# --- the fast path ----------------------------------------------------------------------------


def forward(mlp: Mlp, hidden, rows) -> tuple[np.ndarray, np.ndarray | None]:
    """(odds, steps) for every question (row of `hidden`, (Q, 1024)) and
    every head row index in `rows`: odds (Q, len(rows)) int16, steps (Q,
    len(rows)) int32 or None when the head predicts no tokens; the exact
    path's integers by construction (module docstring, THE FAST PATH)."""
    from fugal_subnet.head_odds import _band, _settle, odds_of_logit

    _check_rounding()
    rows = [int(r) for r in rows]
    H = np.asarray(hidden)
    if H.ndim != 2 or H.shape[1] != _DIM:
        raise ValueError(f"embeddings {H.shape} do not align with a {_DIM}-wide hidden layer")
    q_n = H.shape[0]
    odds = np.empty((q_n, len(rows)), dtype=np.int16)
    steps = np.empty((q_n, len(rows)), dtype=np.int32) if mlp.has_tokens else None
    if not rows or q_n == 0:
        return odds, steps
    H64 = np.asarray(H, dtype=np.float64)
    W1 = np.asarray(mlp.W1, dtype=np.float64)
    b1 = np.asarray(mlp.b1, dtype=np.float64)
    n_hidden = W1.shape[0]
    # Stage 1: the hidden units and whether each is settled.
    with np.errstate(over="ignore", invalid="ignore"):
        u = H64 @ W1.T + b1[None, :]
        e1 = _band(u, np.abs(W1).sum(axis=1), np.abs(H64).max(axis=1), b1, H64.shape[1])
        lo = (u - e1).astype(np.float32)
        hi = (u + e1).astype(np.float32)
        settled = ((lo == hi) | (hi <= 0)) & np.isfinite(u) & np.isfinite(e1)
    a = np.where(hi <= 0, 0.0, lo.astype(np.float64))
    a = np.where(a > 0, a, 0.0)
    # An unsettled unit is computed by the exact path, unit by unit: then every
    # question's activations are the exact ones, bit for bit.
    for q, j in zip(*np.nonzero(~settled)):
        a[q, j] = _unit_exact(W1[j], b1[j], H64[q])
    # Stage 2: a linear head on binary32 inputs of width H.
    width = max(n_hidden, 5)
    a_inf = np.abs(a).max(axis=1)

    def stage2(Wout, bout, edges):
        W = np.asarray(Wout, dtype=np.float64)[rows]
        bb = np.array([float(bout[r]) for r in rows], dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            z = a @ W.T + bb[None, :]
            e = _band(z, np.abs(W).sum(axis=1), a_inf, bb, width)
        if edges is None:
            got, ok = _settle(z, e)
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                got = np.searchsorted(edges, z - e, side="right")
                hi_ = np.searchsorted(edges, z + e, side="right")
                ok = (got == hi_) & np.isfinite(z) & np.isfinite(e)
        return got, ok

    o, o_ok = stage2(mlp.W2, mlp.b2, None)
    odds[:] = o
    s_ok = None
    if steps is not None:
        s, s_ok = stage2(mlp.T2, mlp.t2, _edges())
        steps[:] = s
    # The exact path wherever the bands could not decide.
    need = ~o_ok if s_ok is None else (~o_ok | ~s_ok)
    for q in np.flatnonzero(need.any(axis=1)).tolist():
        ax = activations_exact(mlp, H64[q])
        for j in np.flatnonzero(need[q]).tolist():
            r = rows[j]
            odds[q, j] = odds_of_logit(logit_exact(mlp, r, ax))
            if steps is not None:
                steps[q, j] = token_step(tokens_logit_exact(mlp, r, ax))
    return odds, steps


def forward_exact(mlp: Mlp, hidden, rows) -> tuple[np.ndarray, np.ndarray | None]:
    """`forward`'s result by the exact path alone (tests, the determinism check)."""
    from fugal_subnet.head_odds import odds_of_logit

    rows = [int(r) for r in rows]
    H = np.asarray(hidden)
    odds = np.empty((H.shape[0], len(rows)), dtype=np.int16)
    steps = np.empty((H.shape[0], len(rows)), dtype=np.int32) if mlp.has_tokens else None
    for q in range(H.shape[0]):
        ax = activations_exact(mlp, H[q])
        for j, r in enumerate(rows):
            odds[q, j] = odds_of_logit(logit_exact(mlp, r, ax))
            if steps is not None:
                steps[q, j] = token_step(tokens_logit_exact(mlp, r, ax))
    return odds, steps


# --- the writer (mirrors vendor/success_contract.make_head) -----------------------------------


def make_head_v2(W1, b1, W2, b2, models, provenance, lam, *, T2=None, t2=None) -> dict:
    """A format-2 head's arrays (float32 parameters, as success_contract.make_head
    writes W and b), checked by head_eval.validate_head_v4 under the v2 rules.
    The vendored contract (byte-compared with fugal-core) is unchanged; fugal-core
    adds this writer and the forward pass, then the subnet re-vendors."""
    from fugal_subnet.head_eval import validate_head_v4
    from fugal_subnet.vendor import success_contract as contract

    z = dict(W1=np.asarray(W1, dtype=np.float32), b1=np.asarray(b1, dtype=np.float32),
             W2=np.asarray(W2, dtype=np.float32), b2=np.asarray(b2, dtype=np.float32),
             head_format=np.asarray(HEAD_FORMAT, dtype=np.int64),
             models=np.asarray(list(models)), contract=np.asarray(contract.CONTRACT),
             profile_id=np.asarray(contract.PROFILE_ID),
             backbone_revision=np.asarray(contract.REVISION),
             provenance=np.asarray(provenance), lam=np.asarray(lam, dtype=np.float64))
    if T2 is not None or t2 is not None:
        z["T2"] = np.asarray(T2, dtype=np.float32)
        z["t2"] = np.asarray(t2, dtype=np.float32)
    return validate_head_v4(z, v2_rules=True)


def make_head_linear(W, b, models, provenance, lam) -> dict:
    """A capped format-1 head's arrays for protocol v5 (rows keyed by entry id,
    no token manifest), checked under the v2 rules (row-norm cap)."""
    from fugal_subnet.head_eval import validate_head_v4
    from fugal_subnet.vendor import success_contract as contract

    z = dict(W=np.asarray(W, dtype=np.float32), b=np.asarray(b, dtype=np.float32),
             models=np.asarray(list(models)), contract=np.asarray(contract.CONTRACT),
             profile_id=np.asarray(contract.PROFILE_ID),
             backbone_revision=np.asarray(contract.REVISION),
             provenance=np.asarray(provenance), lam=np.asarray(lam, dtype=np.float64))
    return validate_head_v4(z, v2_rules=True)

