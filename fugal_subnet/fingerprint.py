"""Environment fingerprint: what a score was actually computed with.

Two validators that disagree on a head's score have to be able to find out why.
Without a record of what each was running, "the subnet is behaving oddly" is
unfalsifiable; with one, it is a diff.

The fingerprint goes into every reveal artifact (so divergence is diagnosable
after the fact) and is asserted at validator startup (so the common causes fail
loudly at boot instead of silently skewing weights for hours).

Everything here is cheap and side-effect free. Importing this module must not
pull in torch — a fingerprint is also taken by tooling that has no business
loading a 2GB library — so torch and transformers are probed lazily.
"""
from __future__ import annotations

import hashlib
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import fugal_subnet
from fugal_subnet.determinism import DETERMINISM_ENV

# Every package whose version can change a computed score. numpy and torch do
# the arithmetic; transformers decides tokenization; datasets decides which
# questions load; math-verify decides whether an answer is graded correct.
CONSENSUS_PACKAGES = (
    "numpy",
    "torch",
    "transformers",
    "datasets",
    "math-verify",
)


def _package_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in CONSENSUS_PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "missing"
    return out


def _numpy_blas() -> dict[str, str]:
    """Which BLAS numpy will use — the library that runs head_eval's matmul."""
    try:
        import numpy as np

        cfg = np.show_config("dicts") or {}
        blas = (cfg.get("Build Dependencies") or {}).get("blas") or {}
        return {
            "name": str(blas.get("name", "unknown")),
            "version": str(blas.get("version", "unknown")),
        }
    except Exception:
        return {"name": "unknown", "version": "unknown"}


def _torch_runtime() -> dict[str, str]:
    """Torch's view of the world, only if torch is already loaded."""
    torch = sys.modules.get("torch")
    if torch is None:
        return {"loaded": "false"}
    try:
        return {
            "loaded": "true",
            "version": str(torch.__version__),
            "cuda_available": str(bool(torch.cuda.is_available())).lower(),
            "num_threads": str(torch.get_num_threads()),
        }
    except Exception:
        return {"loaded": "true", "version": "unknown"}


def grader_hash() -> str:
    """The canonical grading version string: every file that decides a grade.

    graders.py, and from protocol v3 graders_code.py (the code checkers), each
    by its own grader_hash() rather than a recomputed digest: a second
    implementation of the same hash is a thing that can silently drift from the
    first, and this value is published in every reveal and commitment.
    """
    from fugal_subnet import graders_code
    from fugal_subnet.graders import grader_hash as canonical

    return f"{canonical()}+code:{graders_code.grader_hash()}"


def environment_fingerprint(protocol_version: int | None = None, *, v51: bool = False,
                            v6: bool = False) -> dict:
    """A JSON-serializable record of everything that can change a score.

    `protocol_version` is the epoch's: from 4 the record gains a `v4`
    section (fugal_subnet/consensus_v4.py: every v4 constant and pinned
    file), which the digest then covers. Before 4, or without a version,
    there is no such section and the record, and its digest, are exactly
    what a v1-v3 epoch published before v4 was built.

    `v51` (an epoch at or after config.v5_1_block, v5_rules.active): the
    record also gains a `v5` section (fugal_subnet/consensus_v5.py), which the
    digest covers. Before v5.1 there is none, so every earlier v5 epoch's
    record and digest are what they were.

    `v6` (a protocol v6 epoch): the record gains a `v6` section
    (fugal_subnet/consensus_v6.py), which the digest covers."""
    from fugal_subnet import config
    from fugal_subnet.config import (
        EPOCH_COLLECT_FRACTION,
        EPOCH_INTERVAL,
        EXPLORE_FRACTION,
        ROUTING_DECISION_QUANTUM,
        SLICE_SHARE_FACTOR,
        SLICE_SIZE,
    )

    fp = {
        "fugal_version": fugal_subnet.__version__,
        "routing_protocol": __import__("fugal_subnet.routing_protocol", fromlist=["identity"]).identity(),
        "python": platform.python_version(),
        "platform": f"{platform.system()}-{platform.machine()}",
        "packages": _package_versions(),
        "numpy_blas": _numpy_blas(),
        "torch_runtime": _torch_runtime(),
        # Recorded as actually in effect, not as intended: an operator who
        # exported one of these keeps their value, and that is exactly the
        # kind of divergence this record has to be able to explain.
        "cpu_dispatch": {k: os.environ.get(k, "unset") for k in DETERMINISM_ENV},
        "grader_sha256": grader_hash(),
        "routing": {
            "decision_quantum": ROUTING_DECISION_QUANTUM,
        },
        # Epoch shape. These are env-overridable and consensus-critical: two
        # neurons with different slice sizes select different questions and
        # every proof fails on questions_hash, with nothing in the error naming
        # the cause. A miner running the default 300 against a validator set to
        # 50 produced an identical questions_hash every epoch — it was slicing
        # the entire pool — and the mismatch read only as "questions hash
        # mismatch".
        "epoch": {
            "slice_size": SLICE_SIZE,
            "slice_share_factor": SLICE_SHARE_FACTOR,
            "epoch_interval_s": EPOCH_INTERVAL,
            "explore_fraction": EXPLORE_FRACTION,
            "collect_fraction": EPOCH_COLLECT_FRACTION,
            # Which rules an epoch is scored under is a function of its
            # boundary block and this value (slicer.protocol_version_for_boundary).
            # In the digest so a validator that would flip at a different
            # block, or never, is visibly different from its first epoch.
            "v2_activation_block": config.V2_ACTIVATION_BLOCK,
            # The fresh-data confirmation rule's activation: finney's compiled
            # block and the variable other chains read. Both, because the
            # fingerprint is taken without a chain connection. On finney the
            # variable is refused unless it equals the compiled block, so a
            # variable that equals it changes nothing and is left out: two
            # finney validators on the same rule publish the same digest
            # whether or not they also set it.
            "confirm_activation_block": {
                "finney": config.FINNEY_CONFIRM_ACTIVATION_BLOCK,
                "env": _env_unless_finney(config.CONFIRM_ACTIVATION_BLOCK_ENV,
                                          config.FINNEY_CONFIRM_ACTIVATION_BLOCK),
            },
            # Protocol v3 and the odds seat, the same two ways.
            "v3_activation_block": {
                "finney": config.FINNEY_V3_ACTIVATION_BLOCK,
                "env": _env_unless_finney(config.V3_ACTIVATION_BLOCK_ENV,
                                          config.FINNEY_V3_ACTIVATION_BLOCK),
            },
            # Protocol v4: off finney only (no release has a finney block, and
            # finney refuses the variable). Recorded only when set, so a
            # neuron without it publishes the digest it published before; the
            # activation package puts the compiled block here for good.
            **({"v4_activation_block": config.V4_ACTIVATION_BLOCK_ENV}
               if getattr(config, "V4_ACTIVATION_BLOCK_ENV", None) is not None else {}),
            "embeddings_v3": config.EMBEDDINGS_SHA256,
            # v3 menu B: its block (the same two ways), its grace and its
            # pinned files (the menu A files are covered by identity_v3).
            "menu_b_block": {
                "finney": config.FINNEY_MENU_B_BLOCK,
                "env": _env_unless_finney(config.MENU_B_BLOCK_ENV, config.FINNEY_MENU_B_BLOCK),
            },
            "menu_grace_epochs": {
                "finney": config.FINNEY_MENU_GRACE_EPOCHS,
                "env": _env_unless_finney(config.MENU_GRACE_EPOCHS_ENV,
                                          config.FINNEY_MENU_GRACE_EPOCHS),
            },
            "menu_v3b": _file_sha256(_routing_data("models_v3b.json")),
            "tokens_v3b": _file_sha256(_routing_data("benchmark_tokens_protocol_v3b.json")),
            "odds_seat_block": {
                "finney": config.FINNEY_ODDS_SEAT_BLOCK,
                "env": _env_unless_finney(config.ODDS_SEAT_BLOCK_ENV,
                                          config.FINNEY_ODDS_SEAT_BLOCK),
            },
            # The v2 price table is consensus from the flip, and a release/v2
            # validator ships it while still scoring v1 epochs; its hash is here
            # so two validators that would score v2 differently differ visibly
            # from their first epoch (routing_protocol.identity() covers v1).
            "price_table_v2": _file_sha256(_routing_data("models_v2.json")),
            # Which questions a neuron scores: the pinned pool manifests (the
            # loader refuses a pool that disagrees with them in strict mode),
            # the skip list in effect, and whether verification is switched
            # off. Two neurons with different values select different
            # questions, and before 2026-11-05 nothing in the digest said so.
            "pool_manifest_v1": _file_sha256(_benchmarks_data("pool_manifest.json")),
            "pool_manifest_v2": _file_sha256(_benchmarks_data("pool_manifest_v2.json")),
            "skip_benchmarks": _skip_benchmarks(),
            "pool_unpinned": _pool_unpinned(),
            # The model upstream, if overridden (tee/runtime.py). Miner-side,
            # but a neuron that sets it is scoring against a different world.
            "openrouter_base": os.environ.get("FUGAL_OPENROUTER_BASE") or "default",
        },
        # The code itself, beside the digest and deliberately OUTSIDE it: two
        # validators on different commits whose score-affecting inputs agree
        # are not a divergence, but when they do diverge the reveal must say
        # which code each ran. The same hash the miner reports as
        # `source_hash` in its proof (neurons/miner._get_source_hash).
        "code": {
            "source_sha256": source_sha256(),
            "git_commit": _git_commit(),
        },
        # Every constant that decides a score or which proofs verify, as in
        # effect right now (read off the module, so an override is recorded
        # as the value it produced). Diligence 2026-10, finding A2: these were
        # env-overridable and absent from the digest, so a validator with one
        # exported scored the field differently and nothing said why.
        "scoring": {
            **{name: getattr(config, name) for name in _SCORING_CONSTANTS},
            # Derived from pinned files (the reviewed v2 token manifest and the
            # v2 price table) and CHAMPION_ANCHOR_MODEL: the anchor spend V is
            # built from. In the digest so a validator pricing it differently
            # is visibly different.
            "CHAMPION_ANCHOR_SPEND_PER_Q": _anchor_spend_or_error(config.CHAMPION_ANCHOR_MODEL),
            # v3's exact odds: the bound on a head's parameters and the pinned
            # logit threshold table (fugal_subnet/head_odds.py).
            "HEAD_MAX_ABS_PARAM": _head_odds_constant("HEAD_MAX_ABS_PARAM"),
            "ODDS_THRESHOLDS_SHA256": _head_odds_constant("THRESHOLDS_SHA256"),
        },
        "approved_entries": sorted(config.TEE_APPROVED_MEASUREMENTS),
    }
    if protocol_version is not None and int(protocol_version) >= 4:
        from fugal_subnet import consensus_v4

        fp["v4"] = consensus_v4.section()
    if v51:
        from fugal_subnet import consensus_v5

        fp["v5"] = consensus_v5.section()
    if v6:
        from fugal_subnet import consensus_v6

        fp["v6"] = consensus_v6.section()
    return fp


def _env_unless_finney(env, finney):
    """The activation variable as the digest records it: left out (None) when
    it repeats finney's compiled block, the only value finney accepts."""
    return None if env == finney else env


def _head_odds_constant(name: str):
    from fugal_subnet import head_odds

    return getattr(head_odds, name)


def _anchor_spend_or_error(model: str):
    try:
        from fugal_subnet.v2_epoch import anchor_spend_per_question

        return anchor_spend_per_question(model)
    except Exception as e:  # noqa: BLE001 - recorded, not raised: a fingerprint never fails
        return f"unavailable: {type(e).__name__}"


# Module attribute names, in a fixed order, so the digest is stable.
_SCORING_CONSTANTS = (
    "WILSON_CONFIDENCE", "SCORE_QUALITY_FLOOR", "FRONTIER_MIN_TRIALS",
    "BURN_IN_QUESTIONS", "V2_BURN_IN_QUESTIONS", "EXPLORE_FAIL_MARGIN", "EXPLORE_DISAGREE_MAX",
    "EXPLORE_DISAGREE_MIN_SAMPLES", "EXPLORE_DISAGREE_MIN_VOTERS",
    "DEDUP_SIMILARITY_THRESHOLD", "DEDUP_PARAM_DISTANCE",
    "DEDUP_EPSILON_AGREEMENT", "DEDUP_EPSILON", "EVIDENCE_HALF_LIFE",
    "LIVENESS_MAX_MISSED_EVIDENCE", "FRAME_HALF_LIFE", "FRAME_PRIOR_STRENGTH",
    "FRAME_PRIOR_ACCURACY", "FRAME_DEFAULT_COMPLETION_TOKENS",
    "BENCHMARK_POOL_MIN_SIZE", "MAX_WEIGHT_DELTA", "REQUIRE_COMMITMENT",
    "HARNESS_ALLOW_EXEC", "HEAD_HIDDEN_DIM", "HEAD_MAX_MODELS", "HEAD_MAX_BYTES",
    "HEAD_MAX_DECOMPRESSED_BYTES", "HEAD_MAX_MODEL_ID_LEN",
    # Protocol v2 (in effect from config.V2_ACTIVATION_BLOCK).
    "CHAMPION_ACCURACY_VALUE", "CHAMPION_HARD_WEIGHT", "CHAMPION_ANCHOR_MODEL",
    "CHAMPION_MARGIN",
    "CHAMPION_CONFIDENCE", "CHAMPION_BOOTSTRAP_RESAMPLES",
    "CHAMPION_HARD_GATE_MIN_QUESTIONS", "CHAMPION_TIME_GATE_FACTOR",
    "CHAMPION_GHOST_OFF", "CHAMPION_GHOST_RETIRE", "CHAMPION_WINDOW_EPOCHS",
    "CHAMPION_MIN_ACCURACY", "CHAMPION_MIN_PAIRED_QUESTIONS", "PAYOUT_SEAT_SHARES",
    # Fresh-data confirmation (in effect from the confirmation activation block).
    "CHAMPION_CONFIRM_QUESTIONS", "CHAMPION_CONFIRM_OPEN_EPOCHS",
    "CHAMPION_GHOST_RETIRE_CONFIRM",
    # Protocol v3 (in effect from the v3 activation and odds seat blocks).
    "EXPLORE_SHARED_SIZE", "EXPLORE_PRIVATE_SIZE", "EXPLORE_COLDKEY_CAP", "EXPLORE_PRIVATE_Z",
    "EXPLORE_PRIVATE_MIN_TRIALS",
    # Cost-aware exploration (explore_weights): they set every pair's sampling
    # probability and weight (v3 review, 2026-11-16: missing from the digest).
    "EXPLORE_SPEND_CAP_USD", "EXPLORE_COST_FLOOR", "EXPLORE_COST_MAX_HALVES",
    "BRIER_MARGIN", "ODDS_MIN_PAIRS", "ODDS_CONFIRM_PAIRS", "NV_NONINFERIORITY",
    "ODDS_REF_PRIOR", "SINGLE_MODEL_MIN_PAIRS", "CHAMPION_VALUE_PER_CORRECT_USD",
)


def _routing_data(name: str):
    from pathlib import Path
    return Path(__file__).resolve().parent / "routing_data" / name


def _benchmarks_data(name: str):
    from pathlib import Path
    return Path(__file__).resolve().parent / "benchmarks" / name


def _skip_benchmarks() -> list[str]:
    from fugal_subnet.benchmarks.loader import _default_skip
    return sorted(_default_skip())


def _pool_unpinned() -> bool:
    from fugal_subnet.benchmarks.loader import _unpinned_pool_declared
    return bool(_unpinned_pool_declared())


def source_sha256() -> str:
    """SHA256 over every .py file under fugal_subnet/, path-prefixed, sorted:
    the miner's `source_hash` (neurons/miner._get_source_hash), computed the
    same way so a validator's reveal and a miner's proof name code the same way."""
    src_dir = Path(fugal_subnet.__file__).resolve().parent
    h = hashlib.sha256()
    for root, _dirs, files in sorted(os.walk(src_dir)):
        for fname in sorted(files):
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(root, fname)
            h.update(fpath[len(str(src_dir)):].encode())
            with open(fpath, "rb") as f:
                h.update(f.read())
    return h.hexdigest()


def _git_commit() -> str:
    """The checkout's HEAD, best effort; empty in a wheel or outside git."""
    import subprocess
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(fugal_subnet.__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance is best effort
        return ""


def _file_sha256(path) -> str | None:
    import hashlib
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def consensus_digest(fingerprint: dict | None = None, protocol_version: int | None = None) -> str:
    """One short hash over the score-affecting subset of the fingerprint.

    Platform and thread counts are excluded — they differ legitimately between
    honest validators. What remains is what must match: package versions, BLAS,
    kernel dispatch, the grader, and the routing constants. Two validators
    whose digests agree should produce identical scores; two that disagree have
    an explanation for why they did not.

    A fingerprint taken for a v4 epoch (`protocol_version` 4, or a
    `fingerprint` that carries the `v4` section) adds that section to the
    material; any other digest is computed from exactly the material it
    always was.
    """
    fp = (fingerprint if fingerprint is not None
          else environment_fingerprint(protocol_version=protocol_version))
    material = {
        "epoch": fp["epoch"],
        "scoring": fp.get("scoring", {}),
        # The contract, profile, lambda, token manifest and price table in one
        # id. It hashes the SHIPPED tables (routing_data/), so FUGAL_MODEL_PRICES
        # (a consensus override, refused on finney) does NOT move it:
        # tests/test_infra_rules_gaps.py holds that as a strict xfail.
        "routing_protocol": fp.get("routing_protocol", ""),
        "packages": fp["packages"],
        "numpy_blas": fp["numpy_blas"],
        "cpu_dispatch": fp["cpu_dispatch"],
        "grader_sha256": fp["grader_sha256"],
        "routing": fp["routing"],
    }
    if "v4" in fp:
        material["v4"] = fp["v4"]
    if "v5" in fp:
        material["v5"] = fp["v5"]
    if "v6" in fp:
        material["v6"] = fp["v6"]
    import json

    canonical = json.dumps(material, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _expected_pins() -> dict[str, str] | None:
    """Exact versions from pyproject, the single source of truth.

    Returns None when pyproject.toml is not readable — a wheel installed into
    site-packages has no sibling pyproject. That means version pins cannot be
    verified, which is worth a warning, but it must never stop a validator
    from starting: the CPU-dispatch checks below are the load-bearing half and
    they do not depend on this file.
    """
    import re

    try:
        text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
        block = text.split("dependencies = [", 1)[1].split("]", 1)[0]
    except (OSError, IndexError):
        return None
    found = dict(re.findall(r'"([A-Za-z0-9_.-]+)==([^"]+)"', block))
    return {k: v for k, v in found.items() if k in CONSENSUS_PACKAGES}


def check_environment(consensus_overrides: bool = True) -> list[str]:
    """Return human-readable reasons this host would diverge. Empty means OK.

    `consensus_overrides=False` leaves the consensus-constant check to
    `assert_consensus_overrides_allowed`, which needs the chain's genesis hash
    and therefore runs later in a neuron's startup than this does.
    """
    problems: list[str] = []

    installed = _package_versions()
    pins = _expected_pins()
    if pins is None:
        problems.append(
            "pyproject.toml is not readable, so dependency pins could not be "
            "verified — confirm this host matches the locked versions"
        )
    else:
        for name, expected in pins.items():
            actual = installed.get(name, "missing")
            if actual != expected:
                problems.append(
                    f"{name} {actual} is installed but pyproject pins {expected} — "
                    "a different build can change computed scores"
                )

    for key, expected in DETERMINISM_ENV.items():
        actual = os.environ.get(key)
        if actual != expected:
            problems.append(
                f"{key}={actual!r} but consensus expects {expected!r} — "
                "CPU kernel dispatch or thread count is not pinned"
            )

    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.get_num_threads() != 1:
                problems.append(
                    f"torch is using {torch.get_num_threads()} threads; "
                    "reduction order varies above one"
                )
        except Exception:
            pass

    # A consensus constant set in the environment is a validator that scores
    # the field by its own rules (diligence 2026-10, finding A2). The value is
    # in the digest either way; refusing at startup is what keeps the digest
    # from being the only place the divergence shows up.
    if consensus_overrides:
        for name in _consensus_overrides():
            problems.append(
                f"{name} is set in the environment; consensus constants cannot be "
                "overridden on a live validator (unset it, or change config.py "
                "through review)"
            )

    return problems


def _consensus_overrides() -> list[str]:
    """Consensus constants currently set in this process's environment."""
    from fugal_subnet.config import CONSENSUS_ENV_VARS

    return [name for name in CONSENSUS_ENV_VARS if name in os.environ]


def assert_consensus_overrides_allowed(genesis_hash: str | None) -> None:
    """Refuse a consensus constant set in the environment on finney; warn elsewhere.

    A consensus constant in the environment is a neuron scoring, or being
    scored, by its own rules (diligence 2026-10, finding A2). On mainnet that
    is refused outright, and FUGAL_ALLOW_ENV_DRIFT does not lift it. On a test
    or local chain it is allowed with a warning, because a rehearsal can need a
    different epoch shape from the one that ships: the netuid-552 warm-up runs
    FUGAL_EXPLORE_FRACTION=0.5 on every neuron so the reference frame reaches
    FRONTIER_MIN_TRIALS in days rather than weeks, and the frame itself does
    not depend on the fraction. Every neuron on that subnet must set the
    identical value; it is in the consensus digest and in the miner's compose
    hash, so a divergence is attributable. The chain is identified by its
    genesis hash, as for --mock, and an unreadable genesis is not a pass.
    """
    names = _consensus_overrides()
    if not names:
        return
    from fugal_subnet.config import FINNEY_GENESIS_HASH

    listed = ", ".join(names)
    if genesis_hash is None:
        raise RuntimeError(
            f"{listed} set in the environment, and the chain's genesis hash could "
            "not be read, so this cannot be shown not to be finney. Unset the "
            "override, or point --network at a chain that answers."
        )
    if str(genesis_hash).lower() == FINNEY_GENESIS_HASH.lower():
        raise RuntimeError(
            f"{listed} set in the environment on finney (mainnet): consensus "
            "constants cannot be overridden there. Unset it, or change config.py "
            "through review."
        )
    import logging

    logging.getLogger(__name__).warning(
        "Consensus override in effect on a non-finney chain: %s. Every neuron on "
        "this subnet must set the identical value; it is in the consensus digest "
        "(%s), and a divergence fails every proof.",
        listed, consensus_digest(),
    )


def assert_environment(strict: bool = True, consensus_overrides: bool = True) -> None:
    """Fail loudly at startup rather than skewing weights quietly for hours.

    A validator running mismatched libraries does not crash — it computes
    subtly different scores, sets divergent weights, and looks healthy the
    whole time. In a consensus system a loud failure is always the better
    trade, so this raises by default.
    """
    problems = check_environment(consensus_overrides=consensus_overrides)
    if not problems:
        return
    detail = "\n".join(f"  - {p}" for p in problems)
    message = (
        "Environment does not match the consensus-pinned configuration:\n"
        f"{detail}\n"
        "Install the locked dependencies (`uv sync --locked`) and do not "
        "override the CPU dispatch variables. Set FUGAL_ALLOW_ENV_DRIFT=1 to "
        "downgrade this to a warning (mock and development runs only)."
    )
    if strict and os.getenv("FUGAL_ALLOW_ENV_DRIFT") != "1":
        raise RuntimeError(message)
    import logging

    logging.getLogger(__name__).warning(message)


def chain_genesis_hash(subtensor) -> str | None:
    """The connected chain's genesis block hash, or None if it cannot be read."""
    for getter in (
        lambda: subtensor.substrate.get_block_hash(0),
        lambda: subtensor.get_block_hash(0),
    ):
        try:
            value = getter()
        except Exception:  # noqa: BLE001 - any failure means "unknown", handled by the caller
            continue
        if value:
            return str(value)
    return None


def assert_mock_allowed(genesis_hash: str | None, mock: bool) -> None:
    """Refuse --mock on mainnet.

    Mock accepts unattested proofs: it is the mode for local testnets and the
    dress rehearsal, and on finney it is a validator that pays whatever any
    miner claims (diligence 2026-10, finding A3). The chain is identified by
    its genesis hash, which a --network URL cannot disguise. An unreadable
    genesis is not a pass: in mock the caller is told to use --live, which
    needs no such check.
    """
    if not mock:
        return
    from fugal_subnet.config import FINNEY_GENESIS_HASH

    if genesis_hash is None:
        raise RuntimeError(
            "--mock refused: the chain's genesis hash could not be read, so this "
            "cannot be shown not to be finney. Use --live, or point --network at a "
            "local or test chain that answers."
        )
    if str(genesis_hash).lower() == FINNEY_GENESIS_HASH.lower():
        raise RuntimeError(
            "--mock refused on finney (mainnet): mock accepts unattested proofs. "
            "Run with --live."
        )
