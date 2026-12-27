"""Every protocol v6 constant, in one place.

Each value is compiled, never read from the environment: a v6 constant is consensus, and
the only per-chain input is the activation block (config.v6_activation_block). Sections
follow the design's core loop: the router, the menu, questions, the exam, scoring and
pay, and the timing of the spec.

THE PILOT. Eight values are not decided by argument but measured, once, before v6 is
frozen: the utility's dollar rate L (L_NUM / L_DEN), the router window W, whether the
head reads three extra inputs, the pooling, the seat bound's N0 and N_MIN (D33: N0 is the
exam questions an epoch holds at 5 operators, at the pilot's measured cost per question;
N_MIN = floor(0.75 * N0)) and the sha256 of the day-1 B* seed. Until the pilot runs they
hold the placeholders below. `scripts/v6/apply_pilot.py` rewrites ONLY the lines between
the two `pilot-set` markers (one `NAME = value` per line, nothing else inside them) from
the pilot's output; everything derived from them (INPUT_SPEC, D_IN, ...) is computed below
the block.
"""
from __future__ import annotations

from fractions import Fraction

# --- pilot-set: BEGIN (scripts/v6/apply_pilot.py rewrites only the lines in this block) ---
L_NUM = 355
L_DEN = 100
W_TOKENS = 1024
EXTRA_INPUTS = 0
POOLING = "mean"
N0 = 517
N_MIN = 387
PILOT_LABELS_SHA256 = "6badf6045f0b1fa722c4f8e0590ee76fdd89d1b07b2fa813a561e1019d6b370c"
# --- pilot-set: END ---

# The names the pilot sets, and the values each may take.
PILOT_SET = ("L_NUM", "L_DEN", "W_TOKENS", "EXTRA_INPUTS", "POOLING", "N0", "N_MIN",
             "PILOT_LABELS_SHA256")
W_CHOICES = (1024, 2048, 4096, 8192)     # the windows the pilot's cross-validation compares
EXTRA_CHOICES = (0, 3)                   # plain embedding, or + log2(in_tokens), turns, tools
POOLING_CHOICES = ("mean", "tail")       # attention mean, or tail-weighted mean (both L2)

# --- the router --------------------------------------------------------------------------
# The frozen backbone every head reads (v6/backbone.py pins its revision and files).
BACKBONE_MODEL_ID = "Qwen/Qwen3.5-0.8B"
EMB_DIM = 1024                           # the backbone's hidden width
# The router window: the first W_HEAD_TOKENS tokens (the setup) and the last
# W_TOKENS - W_HEAD_TOKENS (the live task) of the canonical input (router_input.window).
W_HEAD_TOKENS = 512
# One head shape: one hidden layer of at most HEAD_HIDDEN_MAX units.
HEAD_HIDDEN_MAX = 128
# Rows a head may carry: the menu cap plus rows for models not yet admitted. Rows for ids
# not on the menu are never read.
HEAD_ROWS_MAX = 36
# A head's own lambda: any value in (0, HEAD_LAM_MAX] (dollars of cost one unit of
# probability is worth trading). v5's bound, carried.
HEAD_LAM_MAX = 10_000
# The extra inputs' exact scaling (only when EXTRA_INPUTS == 3; router_input.extra_inputs):
# log2(in_tokens) to 1/LOG2_STEPS resolution over [0, LOG2_TOKENS_MAX], turns and tools
# capped at TURNS_MAX and TOOLS_MAX; each scaled to [0, 1].
LOG2_STEPS = 256
LOG2_TOKENS_MAX = 17                     # 2^17 = 131,072 = ENTRY_MIN_CONTEXT
TURNS_MAX = 64
TOOLS_MAX = 64

# --- the menu ----------------------------------------------------------------------------
MENU_CAP = 24
# Entry rule: tools supported and at least this much context; batch prompts are capped so
# a later batch can never strand an admitted entry.
ENTRY_MIN_CONTEXT = 131_072
ANSWER_CAP = 32_000                      # completion tokens: production's limit
ANSWER_CAP_FALLBACK = 16_384             # only if the test chain shows 32,000 cannot fit
# D34: batch prompts are at most PROMPT_MAX_TOKENS by our tokenizer. A provider's tokenizer
# may count the same prompt longer; PROMPT_TOKENIZER_HEADROOM (+20%) of it and the answer cap
# still fit the entry context (80,000 x 6/5 + 32,000 = 128,000 <= 131,072).
PROMPT_MAX_TOKENS = 80_000
PROMPT_TOKENIZER_HEADROOM = Fraction(6, 5)
# The price ceiling an entry must stay under, in picodollars per token: $25 per million
# prompt and $100 per million completion tokens (v5's menu_rules.MAX_PRICE_IN_PICO /
# MAX_PRICE_OUT_PICO, carried). A proposal above it does not join; an entry whose refreshed
# price rises above it leaves the menu.
MAX_PRICE_IN_PICO = 25_000_000
MAX_PRICE_OUT_PICO = 100_000_000
# The signed lab and host allowlist (fugal_subnet/signed_lists/menu_allowlist.json, kept by
# the owner's decision of 2026-12-27): an entry joins only when its lab is on it, and an
# endpoint counts as live only on a host on it. OpenRouter names some labs' models under
# another vendor id; each pair maps that id to the lab the list names.
LAB_ALIASES = (("meta-llama", "meta"),)
JOINS_PER_EPOCH = 2
SHIELD_EPOCHS = 8                        # a new entry cannot be displaced for this long
SHIELD_MAX = 16                          # at most this many shielded at once
PROPOSAL_HEALTH_EPOCHS = 12              # a proposal whose entry fails health this soon ...
PROPOSAL_COOLDOWN_EPOCHS = 48            # ... puts its coldkey on this cooldown
# Thinking is always on: an entry is a model at one of these settings (`model@effort`). The
# levels are sent as {"effort": <level>}; EFFORT_ENABLED is {"enabled": true}, thinking on
# for a model with a switch and no levels (menu.reasoning_param). A request with reasoning
# disabled, or with no setting, is not an entry.
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
EFFORT_ENABLED = "enabled"
EFFORTS = EFFORT_LEVELS + (EFFORT_ENABLED,)
# Displacement reads the holder's exam picks over the trailing DISPLACE_WINDOW_EPOCHS
# epochs: the shield's length, so a new entry has had a whole window of picks before it
# can be the one that leaves.
DISPLACE_WINDOW_EPOCHS = SHIELD_EPOCHS
# Health (v5.2's rule, its values): over the trailing HEALTH_WINDOW_EPOCHS epochs an entry
# fails when no coldkey had HEALTH_MIN_CALLS of its calls to it answered while at least
# HEALTH_MIN_COLDKEYS coldkeys made that many; it is gone when the recorded listing has
# shown no live endpoint for HEALTH_GONE_EPOCHS consecutive epochs.
HEALTH_WINDOW_EPOCHS = 12
HEALTH_MIN_CALLS = 5
HEALTH_MIN_COLDKEYS = 2
HEALTH_GONE_EPOCHS = 6
# An entry's mean completion length moves to its measured mean only over at least this
# many answered calls in the health window (v5's TOKEN_MIN_PAIRS).
OUT_MEAN_MIN_CALLS = 30

# --- the exam ----------------------------------------------------------------------------
# D32: one call per labelled exam cell (coverage cells are one call too). The voter is never
# a coldkey whose head picked that cell's entry nor the holder's owner, and a comparison
# never reads a cell labelled by a coldkey in it (exam.py).
VOTES = 1
# Budget per verified hotkey per epoch, in nanodollars, split exam / coverage in ppm.
BUDGET_ND_PER_HOTKEY = 1_000_000_000     # ~$1
PPM = 1_000_000
EXAM_SHARE_PPM = 850_000
COVERAGE_SHARE_PPM = PPM - EXAM_SHARE_PPM
EMBED_CHECK_ROWS = 4                     # rows of each epoch every validator recomputes on CPU
# The max-calls ceiling: calls one hotkey's TD makes in an epoch's collection window, exam
# and coverage together, split like the budget. NEEDS THE REHEARSAL: the value the test
# chain shows fits the collection window at 32,000-token answers (v5.5 made 640 + 48).
MAX_CALLS_PER_HOTKEY = 768
EXAM_MAX_CALLS_PER_HOTKEY = MAX_CALLS_PER_HOTKEY * EXAM_SHARE_PPM // PPM
COVERAGE_MAX_CALLS_PER_HOTKEY = MAX_CALLS_PER_HOTKEY - EXAM_MAX_CALLS_PER_HOTKEY
EXAM_BUDGET_ND_PER_HOTKEY = BUDGET_ND_PER_HOTKEY * EXAM_SHARE_PPM // PPM
COVERAGE_BUDGET_ND_PER_HOTKEY = BUDGET_ND_PER_HOTKEY - EXAM_BUDGET_ND_PER_HOTKEY

# --- question batches ----------------------------------------------------------------------
BATCH_FORMAT = "fugal-batch-v6"
# The Ed25519 public keys (64 hex) whose signature on a batch manifest is accepted: the
# subnet owner's batch signing key (pinned for the v6 release). No other key's batch verifies.
BATCH_SIGNERS: tuple[str, ...] = (
    "40e14bf47bbeab24bf3234bae7be94c4126853a4f39077feb65a869cd107aee0",
)

# --- scoring -----------------------------------------------------------------------------
# A cell's label y is an integer in {0, Y_SCALE}; its utility is
#     u = U_PER_Y * y - (L_NUM * c) // (COST_DIV * L_DEN),   c in nanodollars,
# so one right answer is U_PER_Y * Y_SCALE = 10^8 units and a dollar of cost is L answers:
# 10^9 nanodollars * L / COST_DIV = L * 10^8. An item is the difference of two cells' u.
Y_SCALE = 10_000
U_PER_Y = 10_000
NANO = 10**9
COST_DIV = NANO // (U_PER_Y * Y_SCALE)   # 10
UNITS_PER_ANSWER = U_PER_Y * Y_SCALE     # 10^8
UNITS_PER_POINT = UNITS_PER_ANSWER // 100   # 10^6, seat_bound's item unit (a point = 1%)

# --- the seat and pay --------------------------------------------------------------------
# the anytime bound's level is seat_bound's own (alpha 1%: config.BOUND_A_ALPHA_V4, pinned in
# the v6 digest beside these). N0 and N_MIN are pilot-set (D33, the block at the top): N0 =
# floor(5 * EXAM_BUDGET_ND_PER_HOTKEY / the pilot's measured exam cost per question), about
# one exam epoch at 5 operators, and N_MIN = floor(0.75 * N0), so a large gain can take the
# seat in one exam epoch (the bound stays valid at any N0).
N_MIN_PER_N0 = Fraction(3, 4)
TAKE_MARGIN_POINTS = Fraction(1, 10)     # +0.10 pt
TAKE_MARGIN_UNITS = 100_000              # the same, in item units
PAIR_RESET_EPOCHS = 20
SEAT_SHARES = (85, 10, 5)                # the holder and the two previous holders
PAY_FLOOR_POINTS = Fraction(1, 5)        # mean(u_head - u_B*) >= +0.20 pt ...
PAY_FLOOR_UNITS = 200_000                # ... in item units
PAY_FLOOR_EPOCHS = 4                     # ... over the trailing min(k, 4) epochs
BSTAR_MIN_LABELS = 80
BSTAR_WINDOW_EPOCHS = 40
# Day 1 (seat.seeded_coverage): the pilot's labels seed B*'s coverage window at activation,
# from data/v6/pilot_labels.json, whose sha256 is pinned (PILOT_LABELS_SHA256, pilot-set).
# Empty until the pilot runs: with no pinned file the window starts empty and B* waits for
# BSTAR_MIN_LABELS labels.
PILOT_LABELS_FILE = "data/v6/pilot_labels.json"

# --- open recipes and publishing (D31, Publishing) -------------------------------------------
# A seated head's recipe opens at the drand round RECIPE_DELAY_S after the start of its
# first seat epoch (drand quicknet: genesis and period below, as bittensor-drand encrypts).
RECIPE_DELAY_S = 24 * 3600
RECIPE_ROUND_SLACK_S = 600               # the TD's clock and the boundary's time differ a little
DRAND_GENESIS_UNIX = 1692803367
DRAND_PERIOD_S = 3
# The recipe's script limit (D31): train.py at most this many bytes, and this many after
# zlib level 9; it runs with this fixed seed.
TRAIN_PY_MAX_BYTES = 16_384
TRAIN_PY_MAX_ZLIB = 4_096
TRAIN_SEED = 0
# Day-0 labels (D31): a miner names at most this many entries and a count up to this many
# questions per entry; the TD draws the questions by hash (tee/day0.py).
DAY0_MAX_ENTRIES = 4
DAY0_MAX_COUNT = 2_000
# A head that wins a paid slot is published after the reveal's hold of this many epochs; a
# head that never wins is never published.
PUBLISH_HOLD_EPOCHS = 1

# --- the spec's timing (blocks before the next boundary) ---------------------------------
SPEC_CUTOFF_BLOCKS = 30                  # minute 66 of a 72-minute epoch
SPEC_CUTOFF_BLOCKS_FALLBACK = 60         # minute 60, if the rehearsal shows plan is late
PLAN_COMMIT_BLOCKS = 5                   # the root commits plan:<E+1> by boundary - 5

# --- derived from the pilot-set values ---------------------------------------------------
D_IN = EMB_DIM + EXTRA_INPUTS
L_RATE = Fraction(L_NUM, L_DEN)          # answers per dollar
# What a head declares it reads; a head whose input_spec differs is refused.
INPUT_SPEC = f"v6:W={W_TOKENS}:pool={POOLING}:extra={EXTRA_INPUTS}"


def _check() -> None:
    """Refuse an inconsistent set of constants at import (a pilot edit included)."""
    for name in ("L_NUM", "L_DEN", "W_TOKENS", "EXTRA_INPUTS", "N0", "N_MIN"):
        v = globals()[name]
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"v6 constant {name} must be an integer, got {v!r}")
    if L_NUM <= 0 or L_DEN <= 0:
        raise ValueError("v6: L_NUM and L_DEN must be positive")
    if W_TOKENS not in W_CHOICES:
        raise ValueError(f"v6: W_TOKENS must be one of {W_CHOICES}")
    if EXTRA_INPUTS not in EXTRA_CHOICES:
        raise ValueError(f"v6: EXTRA_INPUTS must be one of {EXTRA_CHOICES}")
    if POOLING not in POOLING_CHOICES:
        raise ValueError(f"v6: POOLING must be one of {POOLING_CHOICES}")
    if N0 <= 0 or N_MIN != (N0 * N_MIN_PER_N0.numerator) // N_MIN_PER_N0.denominator \
            or N_MIN <= 0:
        raise ValueError("v6: N0 is positive and N_MIN = floor(0.75 * N0) (D33)")
    if not isinstance(PILOT_LABELS_SHA256, str):
        raise ValueError("v6: PILOT_LABELS_SHA256 is a string")
    if PROMPT_MAX_TOKENS * PROMPT_TOKENIZER_HEADROOM + ANSWER_CAP > ENTRY_MIN_CONTEXT:
        raise ValueError("v6: a capped prompt with its headroom and the answer cap must fit "
                         "the entry context (D34)")
    if not 0 < W_HEAD_TOKENS < W_TOKENS:
        raise ValueError("v6: the window's head part must be shorter than the window")
    if COST_DIV * U_PER_Y * Y_SCALE != NANO or UNITS_PER_POINT * 100 != UNITS_PER_ANSWER:
        raise ValueError("v6: the utility's units do not divide exactly")
    if TAKE_MARGIN_POINTS * UNITS_PER_POINT != TAKE_MARGIN_UNITS:
        raise ValueError("v6: TAKE_MARGIN_UNITS is not TAKE_MARGIN_POINTS")
    if PAY_FLOOR_POINTS * UNITS_PER_POINT != PAY_FLOOR_UNITS:
        raise ValueError("v6: PAY_FLOOR_UNITS is not PAY_FLOOR_POINTS")
    if sum(SEAT_SHARES) != 100 or EXAM_SHARE_PPM + COVERAGE_SHARE_PPM != PPM:
        raise ValueError("v6: shares must sum to their whole")
    if HEAD_ROWS_MAX < MENU_CAP or SHIELD_MAX >= MENU_CAP:
        raise ValueError("v6: a head must hold the whole menu, and some entries stay unshielded")
    if EXAM_MAX_CALLS_PER_HOTKEY < VOTES or COVERAGE_MAX_CALLS_PER_HOTKEY < 1:
        raise ValueError("v6: the max-calls ceiling must hold a cell's votes and some coverage")
    if any(len(k) != 64 or k != k.lower() for k in BATCH_SIGNERS):
        raise ValueError("v6: a batch signer is 64 lowercase hex digits")
    if PILOT_LABELS_SHA256 and (len(PILOT_LABELS_SHA256) != 64
                                or PILOT_LABELS_SHA256 != PILOT_LABELS_SHA256.lower()):
        raise ValueError("v6: PILOT_LABELS_SHA256 is empty or 64 lowercase hex digits")
    if not 0 < PLAN_COMMIT_BLOCKS < SPEC_CUTOFF_BLOCKS < SPEC_CUTOFF_BLOCKS_FALLBACK:
        raise ValueError("v6: the plan is committed after its cutoff and before the boundary")
    if MAX_PRICE_IN_PICO <= 0 or MAX_PRICE_OUT_PICO <= 0:
        raise ValueError("v6: the price ceiling is positive")
    if 2 ** LOG2_TOKENS_MAX != ENTRY_MIN_CONTEXT:
        raise ValueError("v6: LOG2_TOKENS_MAX must name the entry context")


_check()
