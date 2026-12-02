# Design note: an optional hidden-layer router head (head format 2)

Status: **built in v0.12.0** (owner-approved 2026-12-01), from protocol v5.1.1's block
(`config.v5_1_1_block`). Code: `fugal_subnet/head_v2.py` (format, exact forward pass,
caps, trial gate), `head_eval.load_head_v4(v2_rules=)`, `head_odds.picks_and_odds_v4`,
`seat_v5.SeatRules.v2_trial_until`; reference trainer `scripts/train_head.py --v5`.
Rules: `docs/INVARIANTS.md`, "v0.12.0: head format 2". Picks are priced at each entry's
pick cost, exactly as for a linear head. What was built differs from the proposal below:

1. **Row-norm caps on every head**, linear heads included: `HEAD_ROW_NORM_CAP_LINEAR` = 10
   (each row of `W`), `HEAD_ROW_NORM_CAP_HIDDEN` = 3 (each row of `W1` and `W2`).
2. **No trial** (`HEAD_V2_TRIAL_EPOCHS` = 0; owner, 2026-12-02). Built with 40, then set
   to 0 once format 2 was verified across x86/aarch64, against fugal-core and in both
   rehearsals: every current head is refused at the switch (row-norm caps), so a trial
   would only have tilted the restart toward linear heads. The mechanism stays, tested.
3. **H <= 64, one hidden layer**, as proposed.
4. **No per-question cost output.** A token head (predicted output tokens per entry, the
   pick priced per question) was built and dropped on 2026-12-01: it scored +1.10
   [+0.09, +2.16] Arena points over the live pick table on 615 held-out pool questions,
   but -1.71 against the best single model on 771 unseen RouterArena questions (77.53
   with it, 79.04 without): the cost predictions do not transfer.

**Evidence added 2026-12-01:**

| Design | Effect |
|---|---|
| Capped 64-wide hidden layer vs a capped linear head, on held-out pool questions | **+4.0** [+2.0, +6.0] |
| On 771 unseen RouterArena questions: capped linear / capped MLP64 at cap 3 / at cap 5 | **79.10 / 79.04 / 78.10** |
| A memoriser's edge on the pool: uncapped / cap 3 | +12 / **+1.5** |

So on unseen questions the hidden layer ties a linear head: it is optional, and the exam
decides between them. The caps are what keep either format from paying a memoriser;
cap 3 is where the hidden layer still ties linear on RouterArena (cap 5 loses about a
point).

The rest of this note is the proposal as written before the build.

## Why
Today a router head is one linear layer: a score per menu entry, `z_m = W_m · h + b_m`, on the pinned 1024-wide question embedding `h`. A linear score adds up independent signals ("mathematical", "long", "medical"). It cannot express a combination such as "hard **and** mathematical → only a reasoning entry answers it; easy and mathematical → a cheap entry is as good". A small hidden layer can.

**Offline evidence** (2026-11-30/12-01; 615 held-out questions from the v5 pool, every entry answered; 5-fold cross-fitting; paired bootstrap 95% intervals; identical public training labels for every design):

| Design | Effect |
|---|---|
| 64-wide hidden layer vs a linear head | **+2.6** [+0.7, +4.5] Arena points |
| 64-wide hidden layer vs shared-direction rows (`W_m = w0 + V_m`) | +1.5 |
| The same 64-wide head on 771 RouterArena questions that were in no training data | **+0.17** vs the best single entry; +0.6 vs a linear head trained the same way |
| Hidden-layer head with more fully labelled training questions (~120 → ~490) | **74.2 → 77.0** |
| Bigger embedding backbone (Qwen3-1.7B, Qwen3-4B at 4-bit) instead of the pinned 0.6B, linear or hidden-layer | No reliable gain |

The gains are real but modest. The format is **optional**, and linear heads stay valid.

## Format
A head file may carry, in place of `W` (rows × 1024) and `b` (rows):

| Array | Shape | Meaning |
|---|---|---|
| `W1` | (H, 1024) | first layer, H ≤ 64 |
| `b1` | (H,) | first-layer bias |
| `W2` | (rows, H) | output layer, one row per menu entry |
| `b2` | (rows,) | output bias |

- `z_m = W2_m · relu(W1 · h + b1) + b2_m`.
- Dtypes are `<f4` or `<f8` as today.
- Every value is bounded by `HEAD_MAX_ABS_PARAM`.
- `rows ≤ HEAD_MAX_ROWS_V4`.
- All other fields are as today (`models`, `contract`, `profile_id`, `backbone_revision`, `provenance`, `lam`).
- A head carries either `W, b` or `W1, b1, W2, b2`, never both.

**Size:** at H = 64 and 72 rows, ~70k parameters, under today's 72 × 1024 linear head (~74k). The existing 1 MB byte cap holds.

## Exact evaluation (identical on every validator)
The linear path's guarantee (`fugal_subnet/head_odds.py`) is: exact elementwise products in double, a correctly rounded `math.fsum`, and no `exp`, because odds come from a pinned threshold table. The hidden layer keeps every step correctly rounded and platform-independent:

1. **First layer:** each `u_j = fsum(W1_j,i * h_i) + b1_j`. The products are exact; the sum is correctly rounded.
2. **Round each `u_j` to float32** (`struct.pack('<f', …)`), which is correctly rounded by IEEE-754, then apply ReLU. This gives `a_j`, a float32 value.
3. **Output layer:** `z_m = fsum(W2_m,j * a_j) + b2_m`. Float32 × float32 products are exact in double again.
4. **Odds:** `p = #thresholds ≤ z` from the same pinned table. No transcendental function anywhere.

**Fast path:** compute in numpy float64 and fall back to the exact path only where the bound says a threshold could be crossed, as `odds_matrix` already does. The error bound needs extending through the ReLU and the float32 rounding.

**Alternative:** fixed-point integers (e.g. int32 weights at 2^-16 and int64 accumulation). This is exact by construction and simpler to prove, but costs some precision.

**Recommendation:** the float path above, because it reuses the proven machinery.

## Validator cost
- Per question and head: H × 1024 + rows × H multiplies, about 70k at H = 64. A linear 60-row head needs about 61k. So the compute is about the same, but the exact fallback runs in two stages instead of one.
- `LIVE_MENU_V4.md` §11.2 requires odds for every head on every pooled pair, each epoch, on a 2-vCPU validator. Measure that with `tests/test_v4_epoch_cost.py -m capacity` before release. Expectation: under 2× today's head-evaluation time.

## Product (fugal-core)
`fugal/router.py` routes with `success.predictions` (a float64 sigmoid of `h W^T + b`), then `rank`. It needs:
1. the same two-layer forward pass;
2. the exact odds for routes, which must equal the reveals' picks (`LIVE_MENU_V4.md` §11.3);
3. a contract version bump if fugal-core prefers one.

The subnet then re-vendors the contract.

## Rollout
1. **Shadow first.** For N epochs (proposal: 10) after the block, hidden-layer heads are evaluated and their results published in the reveal, but they **cannot win or hold the seat** and get no weight. Validators and miners see real behaviour on the live exam (v0.11.0's remixed items) before it counts.
2. **Then live.** Hidden-layer heads compete like any head, under the same take margin and seat rules.
3. Linear heads remain valid indefinitely.

## Open questions for the owner
- H cap (64 proposed) and whether to allow two hidden layers (not recommended: no evidence of benefit).
- Shadow length (10 epochs proposed).
- Whether to ship together with the next exam improvements (reworded items), or on its own block.
