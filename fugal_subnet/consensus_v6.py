"""Protocol v6's part of the consensus digest.

Like consensus_v5: v6's constants and the files that decide a v6 score form a separate `v6`
section of the fingerprint. A v6 epoch carries it in its reveal's digest
(fingerprint.environment_fingerprint(v6=True)); no earlier epoch's record or digest changes.

    activation  the compiled finney block and the variable other chains read
    constants   every name in REGISTERED, read off its module, canonical JSON
    files       sha256 of every pinned file (PINNED_FILES): the v6 consensus modules, the
                v6 graders, and the optional data files a release ships (the seed menu,
                the pilot's labels); None for an optional file this build does not ship

Pinning the modules' bytes covers every format constant and rule inside them, so two
validators whose v6 sections agree run the same v6 code. `problems()` lists what keeps the
section from being complete: a registered name its module lacks, a required file missing.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent

REGISTERED: dict[str, tuple[str, ...]] = {
    # every constant of the v6 loop (fugal_subnet/v6/constants.py); a test holds that each
    # upper-case name there is listed
    "fugal_subnet.v6.constants": (
        "L_NUM", "L_DEN", "W_TOKENS", "EXTRA_INPUTS", "POOLING", "PILOT_SET", "W_CHOICES",
        "EXTRA_CHOICES", "POOLING_CHOICES", "BACKBONE_MODEL_ID", "EMB_DIM", "W_HEAD_TOKENS",
        "HEAD_HIDDEN_MAX", "HEAD_ROWS_MAX", "HEAD_LAM_MAX", "LOG2_STEPS", "LOG2_TOKENS_MAX",
        "TURNS_MAX", "TOOLS_MAX", "MENU_CAP", "ENTRY_MIN_CONTEXT", "ANSWER_CAP",
        "ANSWER_CAP_FALLBACK", "PROMPT_MAX_TOKENS", "PROMPT_TOKENIZER_HEADROOM",
        "MAX_PRICE_IN_PICO", "MAX_PRICE_OUT_PICO", "LAB_ALIASES", "JOINS_PER_EPOCH",
        "SHIELD_EPOCHS",
        "SHIELD_MAX", "PROPOSAL_HEALTH_EPOCHS", "PROPOSAL_COOLDOWN_EPOCHS", "EFFORT_LEVELS",
        "EFFORT_ENABLED", "EFFORTS", "DISPLACE_WINDOW_EPOCHS", "HEALTH_WINDOW_EPOCHS",
        "HEALTH_MIN_CALLS", "HEALTH_MIN_COLDKEYS", "HEALTH_GONE_EPOCHS", "OUT_MEAN_MIN_CALLS",
        "VOTES", "BUDGET_ND_PER_HOTKEY", "PPM", "EXAM_SHARE_PPM", "COVERAGE_SHARE_PPM",
        "EMBED_CHECK_ROWS", "MAX_CALLS_PER_HOTKEY", "EXAM_MAX_CALLS_PER_HOTKEY",
        "COVERAGE_MAX_CALLS_PER_HOTKEY", "EXAM_BUDGET_ND_PER_HOTKEY",
        "COVERAGE_BUDGET_ND_PER_HOTKEY", "BATCH_FORMAT", "BATCH_SIGNERS", "Y_SCALE", "U_PER_Y",
        "NANO", "COST_DIV", "UNITS_PER_ANSWER", "UNITS_PER_POINT", "N0",
        "N_MIN", "N_MIN_PER_N0", "TAKE_MARGIN_POINTS", "TAKE_MARGIN_UNITS", "PAIR_RESET_EPOCHS",
        "SEAT_SHARES",
        "PAY_FLOOR_POINTS", "PAY_FLOOR_UNITS", "PAY_FLOOR_EPOCHS", "BSTAR_MIN_LABELS",
        "BSTAR_WINDOW_EPOCHS", "PILOT_LABELS_FILE", "PILOT_LABELS_SHA256", "RECIPE_DELAY_S",
        "RECIPE_ROUND_SLACK_S", "DRAND_GENESIS_UNIX", "DRAND_PERIOD_S", "PUBLISH_HOLD_EPOCHS",
        "SPEC_CUTOFF_BLOCKS", "SPEC_CUTOFF_BLOCKS_FALLBACK", "PLAN_COMMIT_BLOCKS",
        "D_IN", "L_RATE", "INPUT_SPEC",
        "TRAIN_PY_MAX_BYTES", "TRAIN_PY_MAX_ZLIB", "TRAIN_SEED", "DAY0_MAX_ENTRIES",
        "DAY0_MAX_COUNT",
    ),
    # the activation block and the v6 environment lists
    "fugal_subnet.config": ("FINNEY_V6_ACTIVATION_BLOCK", "CONSENSUS_ENV_INPUTS_V6",
                            "OPERATIONAL_ENV_VARS_V6",
                            # the anytime bound v6's seat reads (seat_bound) and the head
                            # archive bounds head.load reads
                            "BOUND_A_ALPHA_V4", "BOUND_LN2_UP_V4", "BOUND_UNITS_PER_POINT_V4",
                            "HEAD_MAX_BYTES", "HEAD_MAX_DECOMPRESSED_BYTES"),
    # the pinned backbone (D3): its hub revision and the sha256 of every file it loads
    "fugal_subnet.v6.backbone": ("MODEL_ID", "REVISION", "BACKBONE_FILES"),
    # which frozen composes the v6 runner approves (validator_setup.before_v6_only): the
    # variable a compose must set to the v6 block, the service it must run, the parser
    "fugal_subnet.validator_setup": ("V6_COMPOSE_VARIABLE", "V6_TRAINER_SERVICE", "_TOP_KEY",
                                     "_COMPOSE_ENV"),
    # the TD's upstream order (D13) and the trainer's script limit (D31)
    "fugal_subnet.tee.runtime": ("GATEWAY_BASE", "GATEWAY_DEADLINE_SHARE", "V6_CALL_DEADLINE_S",
                                 "UPSTREAM_GATEWAY", "UPSTREAM_OPENROUTER", "GATEWAY_CONNECT_S",
                                 "GATEWAY_FIRST_ANSWER_S", "GATEWAY_BREAKER_FAILURES"),
}

# role -> (path under fugal_subnet/, required)
PINNED_FILES: dict[str, tuple[str, bool]] = {
    "graders_v6": ("graders_v6.py", True),
    "v6_constants": ("v6/constants.py", True),
    "v6_router_input": ("v6/router_input.py", True),
    "v6_backbone": ("v6/backbone.py", True),
    "v6_head": ("v6/head.py", True),
    "v6_items": ("v6/items.py", True),
    "v6_menu": ("v6/menu.py", True),
    "v6_batch": ("v6/batch.py", True),
    "v6_exam": ("v6/exam.py", True),
    "v6_seat": ("v6/seat.py", True),
    "v6_plan": ("v6/plan.py", True),
    "v6_recipe": ("v6/recipe.py", True),
    "v6_epoch": ("v6/epoch.py", True),
    # void and state transitions, the ring, catch-up; and the chain adapters' consensus
    # helpers (the listing's rounding and liveness, head picks)
    "v6_node": ("v6/node.py", True),
    "v6_wiring": ("v6/wiring.py", True),
    # the shared code v6 scores through
    "seat_bound": ("seat_bound.py", True),
    # the signed lab and host allowlist menu admission reads, and the code that verifies it
    "menu_rules": ("menu_rules.py", True),
    "menu_allowlist": ("signed_lists/menu_allowlist.json", True),
    "menu_allowlist_sig": ("signed_lists/menu_allowlist.json.sig", True),
    "head_v2": ("head_v2.py", True),
    "head_odds": ("head_odds.py", True),
    "copy_rule": ("copy_rule.py", True),
    "epoch_embeddings": ("epoch_embeddings.py", True),
    "graders_code": ("graders_code.py", True),
    "success_contract": ("vendor/success_contract.py", True),
    # the TD's v6 work: what it asks and how it reports a cell
    "tee_harness_v6": ("tee/harness_v6.py", True),
    "tee_day0": ("tee/day0.py", True),
    "tee_recipe_td": ("tee/recipe_td.py", True),
    # the seed menu (D19) and the day-1 B* seed (the pilot's labels): shipped by the release
    # that sets the activation block
    "menu_v6_seed": ("../data/v6/menu_v6_seed.json", False),
    "pilot_labels": ("../data/v6/pilot_labels.json", False),
}


def constants() -> dict:
    from fugal_subnet.consensus_v4 import canonical

    out = {}
    for module, names in sorted(REGISTERED.items()):
        try:
            mod = importlib.import_module(module)
        except Exception as e:  # noqa: BLE001 - recorded, never raised
            for name in names:
                out[f"{module}:{name}"] = f"unavailable: {type(e).__name__}"
            continue
        for name in names:
            try:
                out[f"{module}:{name}"] = canonical(getattr(mod, name))
            except (AttributeError, TypeError) as e:
                out[f"{module}:{name}"] = f"unavailable: {type(e).__name__}"
    return out


def file_hashes(package: Path | None = None) -> dict:
    root = PACKAGE if package is None else Path(package)
    out = {}
    for role, (rel, _required) in sorted(PINNED_FILES.items()):
        try:
            out[role] = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        except OSError:
            out[role] = None
    return out


def activation() -> dict:
    from fugal_subnet import config

    finney = getattr(config, "FINNEY_V6_ACTIVATION_BLOCK", None)
    env = getattr(config, "V6_ACTIVATION_BLOCK_ENV", None)
    return {"finney": finney, "env": None if env == finney else env}


def section() -> dict:
    """The fingerprint's `v6` section."""
    return {"activation": activation(), "constants": constants(), "files": file_hashes()}


def problems(package: Path | None = None) -> list[str]:
    out = [f"{k} is {v}" for k, v in sorted(constants().items())
           if isinstance(v, str) and v.startswith("unavailable")]
    root = PACKAGE if package is None else Path(package)
    out += [f"pinned file {rel} ({role}) is missing" for role, (rel, required)
            in sorted(PINNED_FILES.items()) if required and not (root / rel).is_file()]
    return out
