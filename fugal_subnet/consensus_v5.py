"""Protocol v5's part of the consensus digest.

Like consensus_v4: v5's constants and pinned files form a separate `v5`
section of the fingerprint. It is live from protocol v5.1 (v0.11.0): an epoch
at or after config.v5_1_block carries it in its record and its digest
(fingerprint.environment_fingerprint(v51=True)); every earlier epoch's record
and digest are byte for byte what they were.

    activation  the compiled finney block and the variable other chains read
    constants   every name in REGISTERED, read off its module, canonical JSON
    files       sha256 of every pinned file v5 reads (PINNED_FILES); None for
                a file this build does not ship yet

`problems()` lists what keeps the section from being complete: a registered
name its module lacks, a required pinned file missing. The completeness scan
over the v5 import closure (consensus_v4.problems' scan) is wired in at
integration, when the v5 entry points exist.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent

REGISTERED: dict[str, tuple[str, ...]] = {
    # 2026-12-20: the TDX quote v5 layout (proof verification reads a v5 quote at the v4
    # offsets plus 6; attestation.py's docstring has the layout)
    "fugal_subnet.tee.attestation": ("_TDX_QUOTE_V5", "_V5_BODY_DESCRIPTOR", "_V5_BODY_SIZES",
                                     "_V5_SHIFT", "_V5_MRSERVICETD"),
    "fugal_subnet.config": (
        # the score (v5/DESIGN.md 1)
        "ARENA_A_REF_V5", "Y_SCALE_V5",
        # the exam (DESIGN 5) and the TD's call budget (operational)
        "EXAM_QUESTIONS_V5", "EXAM_VOTES_V5", "EXAM_BASELINE_QUESTIONS_V5",
        "EXAM_CALLS_PER_HOTKEY_V5", "COVERAGE_CALLS_V5", "SPEC_LAG_V5", "HEAD_LAM_MAX_V5",
        "EXAM_BUDGET_S_V5", "EXAM_CALL_DEADLINE_S_V5",
        # the seat (DESIGN 3)
        "WINDOW_EPOCHS_V5", "N_MIN_V5", "N0_V5", "TAKE_MARGIN_V5", "UPGRADE_MARGIN_V5",
        "CONTENDERS_MAX_V5", "PAYOUT_SEAT_SHARES", "STANDING_EPOCHS_V4",
        "MINER_PAID_FRACTION_V5",
        # B* and the vote plausibility test (v5_epoch)
        "BASELINE_MIN_PAIRS_V5", "EXPLORE_PRIVATE_Z", "EXPLORE_PRIVATE_MIN_SAMPLES_V4",
        # the memorisation rule: the exam's fresh draw (v5_epoch)
        "FRESH_RESERVE_EPOCHS_V5", "EPOCH_INTERVAL",
        # v5's environment variables (kept out of the v4 section's two lists)
        "CONSENSUS_ENV_INPUTS_V5", "OPERATIONAL_ENV_VARS_V5",
        # the one bound (shared with v4)
        "BOUND_A_ALPHA_V4", "BOUND_LN2_UP_V4", "BOUND_UNITS_PER_POINT_V4",
        # the pool's exam/coverage split and the routing embeddings' pin
        "COVERAGE_PARTITION_V5", "EMBEDDINGS_V5_SHA256",
        # v0.11.0: the v5.1 pool's embeddings (rows for the v5 pool's questions copied)
        "EMBEDDINGS_V5_1_SHA256",
        # v0.8.1: raw commitment blocks from this block
        "FINNEY_V5_COMMIT_FIX_BLOCK",
        # v0.11.0: protocol v5.1 from this block (v5_rules)
        "FINNEY_V5_1_BLOCK",
        "FINNEY_V5_1_1_BLOCK",
        # v0.13.0: protocol v5.2 from this block (v5_rules; None until a release sets it)
        "FINNEY_V5_2_BLOCK",
        # protocol v5.3 from this block (format-2 heads up to 128 hidden units)
        "FINNEY_V5_3_BLOCK",
        # v0.15.0: protocol v5.4 from this block (the v5.4 pool view and its family draw)
        "FINNEY_V5_4_BLOCK",
        # v0.16.0: protocol v5.5 from this block (backbone v2, the answer budget, the wider
        # exam, the clean seat)
        "FINNEY_V5_5_BLOCK", "ANSWER_BUDGET_V5_5", "EXAM_CALLS_PER_HOTKEY_V5_5",
        "ROUTING_BACKBONE_V2_AT_V5_5",
        # v5.1's seat: the minimum paired questions and the reverted heads kept
        "N_MIN_V5_1", "SEAT_REVERTED_MAX_V5_1",
        # v5.1: the plausibility test's noise floor (v5_epoch.implausible)
        "IMPLAUSIBLE_VAR_FACTOR_V5_1",
        # v0.12.0 (from the v5.1.1 block): every head's row-norm caps and format 2's trial
        "HEAD_ROW_NORM_CAP_LINEAR", "HEAD_ROW_NORM_CAP_HIDDEN", "HEAD_V2_TRIAL_EPOCHS",
        # the protocol schedule (docs/decisions/SIGNED_SCHEDULE.md): where the
        # fold starts, its lead and the switches it may set
        "FINNEY_SCHEDULE_FROM_BLOCK", "SCHEDULE_LEAD_EPOCHS", "SCHEDULE_SWITCHES",
    ),
    # The schedule document's format and the commitment pointer's form: every
    # node must parse and refuse a schedule alike (protocol_schedule.fold).
    "fugal_subnet.protocol_schedule": (
        "KIND", "FORMAT", "DRAFT_SERIAL", "MAX_SERIAL", "MAX_BLOCK", "MAX_DOCUMENT_BYTES",
        "MAX_SIGNATURE_BYTES", "MAX_ACTIVATIONS", "NAME_PATTERN", "POINTER_PREFIX",
    ),
    # The v5 pool's keyed order and exam/coverage split (its content is pinned
    # by pool_manifest_v5.json's content hash, below).
    # v0.11.0: the v5.1 caps (the v5 pool is the v5.1 pool cut to CAP_TOTAL's caps).
    "fugal_subnet.benchmarks.arena_sets": ("POOL_SALT", "CAP_TOTAL", "CAP_TOTAL_V5_1",
                                           "CAP_FLOOR",
                                           # v5.1's exam remix: what is remixed, how its gold
                                           # is written, the order's domain
                                           "REMIX_DATASETS", "REMIX_GOLD_STYLE",
                                           "REMIX_DOMAIN",
                                           # v0.13.0 (v5.2): the pool era, each era's
                                           # wording, the wording file and the v5.2
                                           # manifest's names, and route_text's frozen
                                           # field order (the same in every era)
                                           "ERA_V5_2",
                                           # v0.15.0 (v5.4): its era and manifest's name
                                           "ERA_V5_4", "MANIFEST_NAME_V5_4",
                                           "WORDING_OF_ERA", "PROMPTS_V5_2_NAME",
                                           "MANIFEST_NAME_V5_2", "_ROUTE_FIELDS"),
    # v5.1: the task profiles (pool era, remix, answer budget, deadline, coverage layout)
    "fugal_subnet.task_profile": ("PROFILES",),
    # v5.1: the exam embeddings agreed with the root (format and tolerance)
    "fugal_subnet.epoch_embeddings": ("FORMAT", "DIM", "TOLERANCE_MAX_ABS",
                                      "TOLERANCE_MIN_COSINE", "MAX_ARTIFACT_BYTES"),
    "fugal_subnet.seat_v5": (
        "TAKE_MARGIN", "UPGRADE_MARGIN", "N_MIN", "N0", "CONTENDERS_MAX", "SEAT_SHARES",
        "HISTORY_MAX", "TAKE_UNITS", "UPGRADE_UNITS", "PAID_FRACTION",
        # v5.1 (from FINNEY_V5_1_BLOCK)
        "N_MIN_V5_1", "REVERTED_MAX",
    ),
    # A cell whose usable votes all failed counts as a wrong answer at no cost
    # only with this many coldkeys among them.
    "fugal_subnet.exam_v5": ("FAILED_CELL_MIN_VOTERS",
                             # v0.15.0 (v5.4): the exam order's span and ppm total
                             "ORDER_SPAN_V5_4", "_PPM"),
    # v0.11.0: the v5.1 switch (its block is FINNEY_V5_1_BLOCK, above).
    "fugal_subnet.v5_rules": ("BLOCKS_PER_EPOCH",),
    # v0.13.0 (v5.2): a failed call counts against the model only when it timed out:
    # the slack before the deadline and the provisional entry's per-attempt deadline.
    "fugal_subnet.call_outcome": ("TIMEOUT_SLACK_MS_V5_2", "PROVISIONAL_CALL_DEADLINE_S_V5_2"),
    # v0.13.0 (v5.2): which frozen composes stay approved from v5.2's first epoch
    # (validator_setup.ApprovedByEpoch): the variable a compose must set to the v5.2
    # block, and the parser that reads it.
    "fugal_subnet.validator_setup": ("V5_2_COMPOSE_VARIABLE", "_COMPOSE_ENV",
                                     # v0.15.0: the same cut at v5.4's first epoch
                                     "V5_4_COMPOSE_VARIABLE",
                                     # v0.16.0: and at v5.5's
                                     "V5_5_COMPOSE_VARIABLE"),
    # v0.16.0 (v5.5): routing backbone v2, the one heads are read on for picks from the
    # v5.5 block (head_v2.pick_backbone): its hub id, revision, profile and file hashes.
    "fugal_subnet.backbones": ("MODEL_ID_V2", "REVISION_V2", "PROFILE_V2",
                               "BACKBONE_FILES_V2", "PROFILE_ID_V2"),
    # v0.11.0 (v5.1): a failed call is priced at what it could have produced
    # while it ran (honest_cost.ran_tokens).
    "fugal_subnet.honest_cost": ("RAN_RATE_TOKENS_PER_S", "NANO", "PICO"),
    # v0.12.0: head format 2 (from the v5.1.1 block): the format's fields and bounds,
    # the caps and the trial, the binary32 rounding every host is held to.
    # v5.3: HIDDEN_MAX_V5_3 (128).
    "fugal_subnet.head_v2": ("HEAD_FORMAT", "HIDDEN_MAX", "HIDDEN_MAX_V5_3", "_DIM",
                             "V2_REQUIRED_FIELDS", "V2_PARAM_FIELDS",
                             "ROW_NORM_CAP_LINEAR", "ROW_NORM_CAP_HIDDEN",
                             "TRIAL_EPOCHS", "_ROUNDING_CASES"),
    # v0.11.0: v5.1's dense coverage (per-hotkey call budget, spend cap, key domain).
    "fugal_subnet.dense_coverage": ("COVERAGE_CALLS", "SPEND_CAP_ND", "NANO", "DOMAIN"),
    # v5.1 (gated: menu_rules.tier_first_epoch): a signed list naming host tiers.
    # v0.12.6: the first menu epoch whose step keeps an entry some coldkey still
    # answers (menu_rules.health_hold_params, menu_state.health_held).
    "fugal_subnet.menu_rules": ("ALLOWLIST_FORMAT_TIERS", "HEALTH_HOLD_FIRST_EPOCH"),
    # v0.13.0 (v5.2): the join gate's fewest calls by one coldkey (menu_state.
    # answered_by_one), the reveal events naming the rule listing and its prices, and
    # RouterArena's pricing rule (ra_pricing: the units, the first-party hosts, the
    # low-bit quantizations, the listing document's format and bounds).
    "fugal_subnet.menu_state": ("PROPOSAL_MIN_CALLS_V5_2",),
    "fugal_subnet.menu_publish": ("RULE_LISTING_EVENT", "RULE_PRICE_EVENT"),
    "fugal_subnet.ra_pricing": ("PICO", "FIRST_PARTY", "LOW_BIT", "MAX_PAGE_BYTES",
                                "DOCUMENT_FORMAT", "MAX_DOCUMENT_BYTES", "_ENDPOINT_KEYS"),
    "fugal_subnet.v5_epoch": (
        "WINDOW_EPOCHS", "SPEC_LAG", "STANDING_EPOCHS", "Y_SCALE", "BASELINE_MIN_PAIRS",
        "IMPLAUSIBLE_Z", "IMPLAUSIBLE_MIN_SAMPLES", "IMPLAUSIBLE_VAR_FACTOR_V5_1", "NANO",
        "PICO", "EPOCH_INTERVAL",
        "FRESH_RESERVE_EPOCHS", "BLOCKS_PER_EPOCH", "SENIORITY_BASE",
        "SPEC_KEY", "COSTS_KEY", "RECORD_KEY", "SEAT_KEY", "BASELINE_KEY", "HEADS_KEY",
        # the v5 menu step's one category (validator._v5_menu_category_of)
        "MENU_CATEGORY",
        # v5.1: the tie key's domains (tie_key, backfill_tie)
        "TIE_DOMAIN", "TIE_BACKFILL_DOMAIN",
        # v5.1: the subsets whose gold it corrects (WindowRules.old_gold)
        "REGRADED_SUBSETS_V5_1",
        # v0.13.0 (v5.2): the bar's switch test, its ready latch's longest wait, and
        # the shared questions a same-picks file needs (bar_step, twins)
        "BAR_SWITCH_Z2", "BAR_READY_MAX_EPOCHS_V5_2", "IDENTICAL_MIN_QUESTIONS_V5_2",
    ),
}

# role -> (path under fugal_subnet/, required): the arena grader, RouterArena's
# prompt templates, the v5 pool manifest (its content hash covers every
# prompt, gold and route_text) and the RouterArena exclusion list. The routing
# embeddings are pinned by config.EMBEDDINGS_V5_SHA256 (a registered constant).
PINNED_FILES: dict[str, tuple[str, bool]] = {
    "graders_arena": ("graders_arena.py", True),
    "arena_prompts": ("benchmarks/arena_prompts.json", True),
    "pool_manifest_v5": ("benchmarks/pool_manifest_v5.json", True),
    # v0.11.0: the v5.1 pool (its v5 view is pool_manifest_v5's pool)
    "pool_manifest_v5_1": ("benchmarks/pool_manifest_v5_1.json", True),
    # v0.13.0 (v5.2): Fugal's own wording and the v5.2 view's manifest
    "fugal_prompts_v5_2": ("benchmarks/fugal_prompts_v5_2.json", True),
    "pool_manifest_v5_2": ("benchmarks/pool_manifest_v5_2.json", True),
    # v0.13.0 (v5.2): the menu of the first v5.2 epoch (menu_state.reseed_state)
    "menu_v5_2_seed": ("routing_data/menu_v5_2_seed.json", True),
    # v0.14.0 shipped these two; no node loads either (v5.3 changed only the head limit).
    # Kept pinned as history: their bytes are what v0.14.0 published.
    "menu_v5_3_seed": ("routing_data/menu_v5_3_seed.json", True),
    "pool_manifest_v5_3": ("benchmarks/pool_manifest_v5_3.json", True),
    # v0.15.0 (v5.4): the v5.4 pool's manifest (its view's content hash, the added
    # questions' sha256, the family weights and sub-weights). Not required until a
    # release ships it: without it no node can run v5.4 (loader.load_pool_v5_4_added).
    "pool_manifest_v5_4": ("benchmarks/pool_manifest_v5_4.json", False),
    "exclusions_routerarena": ("benchmarks/exclusions_routerarena.json", True),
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

    finney = getattr(config, "FINNEY_V5_ACTIVATION_BLOCK", None)
    env = getattr(config, "V5_ACTIVATION_BLOCK", None)
    return {"finney": finney, "env": None if env == finney else env}


def section() -> dict:
    """The fingerprint's `v5` section."""
    return {"activation": activation(), "constants": constants(), "files": file_hashes()}


def problems(package: Path | None = None, cfg=None) -> list[str]:
    out = [f"{k} is {v}" for k, v in sorted(constants().items())
           if isinstance(v, str) and v.startswith("unavailable")]
    root = PACKAGE if package is None else Path(package)
    out += [f"pinned file {rel} ({role}) is missing" for role, (rel, required)
            in sorted(PINNED_FILES.items()) if required and not (root / rel).is_file()]
    if cfg is None:
        from fugal_subnet import config as cfg
    pin = getattr(cfg, "EMBEDDINGS_V5_SHA256", None)
    if not pin or pin == "TBD":
        out.append("config.EMBEDDINGS_V5_SHA256 is not pinned (TBD): build and publish the v5 "
                   "routing embeddings, then pin their sha256 and EMBEDDINGS_V5_URL")
    # v0.11.0: an exam from the v5.1 block is picked on embeddings computed for it and
    # agreed with the root (epoch_embeddings); no v5.1 embeddings file is required
    # (EMBEDDINGS_V5_1_SHA256 stays registered, an optional reference file for miners).
    return out
