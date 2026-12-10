"""Unified benchmark loading interface.

Every loader returns list[dict] with schema:
    prompt:      str   — the question/task text sent to a model
    gold:        str   — the gold answer for grading
    grader_id:   str   — which grader to use (maps to graders.CHECKERS)
    benchmark:   str   — benchmark name (e.g. "mmlu", "math", "gsm8k")
    question_id: str   — unique stable identifier for this question
    metadata:    dict   — benchmark-specific fields (checker params, test code, etc.)

Dataset revisions are PINNED (DATASET_REVISIONS): the benchmark pool is
consensus-relevant state — two validators loading a dataset at different
times must build byte-identical pools, so loaders never track a moving
"main" branch. Bump these pins deliberately, as a coordinated release.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os

logger = logging.getLogger(__name__)

# HuggingFace dataset revision pins (commit SHAs, resolved 2026-08-24).
DATASET_REVISIONS: dict[str, str] = {
    "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "EleutherAI/hendrycks_math": "21a5633873b6a120296cce3e2df9d5550074f4a3",
    "openai/openai_humaneval": "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544",
    "Idavidrein/gpqa": "633f5ee89ab8ad4522a9f850766b73f62147ffdd",
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "qq8933/AIME_1983_2024": "3e2cc86390666c5c756622afc0eeb9e6194496bc",
    # Protocol v2 (open licences, non-gated; resolved 2026-11-04).
    "TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    "m-a-p/SuperGPQA": "4430d4458112c7d4497fdcf94d7cc223313d6acf",
    "opencompass/AIME2025": "a6ad95f611d72cf628a80b58bd0432ef6638f958",
    "ByteDance-Seed/BeyondAIME": "c705198ae1043810b1e1693bd879250b51a7a523",
    "KbsdJames/Omni-MATH": "40ba231d8f16e29ecd40e6407e2c8640145a8f62",
}

_BENCHMARKS: dict[str, str] = {
    "mmlu":      "fugal_subnet.benchmarks.mmlu",
    "math":      "fugal_subnet.benchmarks.math_",
    "gsm8k":     "fugal_subnet.benchmarks.gsm8k",
    "humaneval": "fugal_subnet.benchmarks.humaneval",
    "livecode":  "fugal_subnet.benchmarks.livecode",
    "gpqa":      "fugal_subnet.benchmarks.gpqa",
    "ifeval":    "fugal_subnet.benchmarks.ifeval",
    "aime":      "fugal_subnet.benchmarks.aime",
}


def available_benchmarks() -> list[str]:
    return sorted(_BENCHMARKS.keys())


def load_benchmark(name: str) -> list[dict]:
    if name not in _BENCHMARKS:
        raise ValueError(f"Unknown benchmark {name!r}. Available: {available_benchmarks()}")
    mod = importlib.import_module(_BENCHMARKS[name])
    return mod.load()


def pool_hash(pool: list[dict]) -> str:
    """Identity of a question pool.

    The pool is consensus state: the slice is drawn from it, so two neurons
    holding different pools derive different slices and every proof fails on
    questions_hash — correctly, but for a reason that looks nothing like the
    cause. This makes the real cause nameable in a log line.
    """
    ids = sorted(q["question_id"] for q in pool)
    canonical = json.dumps(ids, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _drop_unscoreable(pool: list[dict]) -> list[dict]:
    """Remove questions no checker can score under the current harness policy.

    Derived from config.HARNESS_ALLOW_EXEC rather than hardcoded, so enabling
    execution re-includes the benchmarks in exactly one place. A question the
    harness cannot grade is not neutral: the miner still pays to answer it, and
    since the slicer equalises benchmarks it was a full sixth of every graded
    slice, punishing anyone who routed code to a capable model while no quality
    was reachable. See docs/decisions/CODE_BENCHMARK_PLAN.md for putting them back.
    """
    from fugal_subnet.config import EXECUTION_CHECKERS, HARNESS_ALLOW_EXEC

    if HARNESS_ALLOW_EXEC:
        return pool
    kept = [q for q in pool if q.get("grader_id") not in EXECUTION_CHECKERS]
    dropped = len(pool) - len(kept)
    if dropped:
        from collections import Counter
        by_bench = Counter(q.get("benchmark", "") for q in pool
                           if q.get("grader_id") in EXECUTION_CHECKERS)
        logger.warning(
            "Excluded %d questions the harness cannot score (%s): their checkers "
            "run candidate code and FUGAL_HARNESS_ALLOW_EXEC is off. They would "
            "score zero for every miner while still costing them API spend.",
            dropped, dict(by_bench),
        )
    return kept


def load_all(strict: bool = True) -> list[dict]:
    """Load the full benchmark pool.

    Both neurons call this, so both derive the same pool from the same pinned
    dataset revisions. FUGAL_BENCHMARK_POOL overrides it with a local JSON file
    — for offline work and local testnets, where reaching HuggingFace is either
    impossible or pointlessly slow. The override applies to miner and validator
    alike, which is the point: a pool one side can load and the other cannot is
    how the two end up disagreeing.

    Benchmarks named in FUGAL_SKIP_BENCHMARKS (comma-separated) are skipped
    deliberately. Any OTHER load failure raises when strict=True: a validator
    running with a silently incomplete pool would select a different slice
    than its peers and diverge on every epoch. Fail loudly instead.
    """
    override = os.getenv("FUGAL_BENCHMARK_POOL", "").strip()
    if not override:
        # The materialised pinned pool, if the operator has placed it. One
        # file, built by scripts/export_pool.py from the pinned revisions and
        # verified against the manifest exactly like an explicit override, so
        # a neuron needs Hugging Face only to BUILD the pool, never to start
        # (diligence 2026-10, finding 8). Not published in the repository: the
        # datasets carry their own licences and this repo does not redistribute
        # them; operators build it once and copy it to their neurons.
        default_file = os.getenv("FUGAL_POOL_FILE", DEFAULT_POOL_FILE)
        # isfile, not exists: the question is whether an operator has PLACED a
        # pool file, and a directory or a device node is not one. os.devnull
        # exists on every platform, and scripts/export_pool.py once pointed
        # here at it to mean "no file"; exists() then handed /dev/null to the
        # JSON parser and the one script that builds the pool could not run.
        if os.path.isfile(default_file):
            override = default_file
    if override:
        pool = _read_pool_file(override)
        pool = _drop_unscoreable(pool)
        logger.info(
            "Benchmark pool loaded from FUGAL_BENCHMARK_POOL=%s "
            "(%d questions, pool_hash=%s)",
            override, len(pool), pool_hash(pool)[:16],
        )
        # The override used to return here, before either guard below ran. So
        # the documented production path — a materialised pool file on every
        # neuron — was also the one path on which the manifest check and the
        # size floor were both silently absent. Measured: a 150-question pool
        # ran through 40+ live epochs on netuid 552 with no complaint from
        # anything. A file is not a reason to trust its contents; the same two
        # checks apply, and a deliberately non-pinned pool (a local testnet, a
        # rehearsal) has to SAY SO with FUGAL_POOL_UNPINNED=1, which is loud.
        if _unpinned_pool_declared():
            logger.warning(
                "FUGAL_POOL_UNPINNED is set: this pool is declared NOT to be the "
                "pinned consensus pool, so the manifest and size-floor checks "
                "are skipped. Correct for a local testnet or rehearsal fixture; "
                "never set it on a neuron that talks to anyone else's.",
            )
            return pool
        _verify_against_manifest(pool, _default_skip(), strict)
        _verify_pool_is_large_enough_to_be_unmemorisable(pool, strict)
        return pool

    skip = _default_skip()
    pool = []
    for name in sorted(_BENCHMARKS):
        if name in skip:
            logger.info("Skipping benchmark %s", name)
            continue
        try:
            items = load_benchmark(name)
        except Exception as e:
            if strict:
                raise RuntimeError(
                    f"Benchmark {name!r} failed to load: {e}. "
                    f"A partial pool breaks cross-validator determinism — fix the "
                    f"load or add {name!r} to FUGAL_SKIP_BENCHMARKS explicitly."
                ) from e
            logger.warning("Skipping benchmark %s: %s", name, e)
            continue
        if not items:
            # Zero questions is a divergence, not a warning. It is the same
            # hazard as a load failure and gets the same treatment: a benchmark
            # that yields nothing here yields its full contents for anyone who
            # has a local copy of it, so two operators build different pools,
            # derive different slices, and every proof between them fails on
            # questions_hash — an error that names the symptom and never the
            # cause. LiveCodeBench does exactly this on current `datasets`
            # versions. Absence has to be declared to be reproducible.
            if strict:
                raise RuntimeError(
                    f"Benchmark {name!r} loaded 0 questions. An empty benchmark "
                    f"is a silent pool divergence: anyone holding a local copy "
                    f"of it builds a different pool and no proof between you "
                    f"will verify. Add {name!r} to FUGAL_SKIP_BENCHMARKS to "
                    f"declare the absence, or fix the load."
                )
            logger.warning("Benchmark %s loaded 0 questions", name)
        pool.extend(items)
    pool = _drop_unscoreable(pool)
    logger.info("Benchmark pool: %d questions, pool_hash=%s",
                len(pool), pool_hash(pool)[:16])
    _verify_against_manifest(pool, skip, strict)
    _verify_pool_is_large_enough_to_be_unmemorisable(pool, strict)
    return pool


DEFAULT_POOL_FILE = os.path.join("data", "benchmarks", "pool.json.gz")


def _read_pool_file(path: str) -> list[dict]:
    """Read a pool from JSON, gzipped when the name ends in .gz."""
    import gzip

    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        pool = json.load(f)
    if not isinstance(pool, list):
        raise RuntimeError(f"{path}: a pool file is a JSON list of questions")
    return pool


def _unpinned_pool_declared() -> bool:
    """Whether the operator has declared the override pool as deliberately
    NOT the pinned consensus pool. Unset and "0" both mean no."""
    return os.getenv("FUGAL_POOL_UNPINNED", "0") not in ("0", "", "false", "False")


def _verify_pool_is_large_enough_to_be_unmemorisable(
    pool: list[dict], strict: bool,
) -> None:
    """The pool's SIZE is what makes a head route rather than memorise.

    Checked here rather than in a test because the failure arrives through
    configuration, not through code: `FUGAL_SKIP_BENCHMARKS` can shrink the
    pool on a single validator with no diff to review. Measured, a linear head
    fits random labels on 2,000 questions perfectly and on 21,717 only 16.9%,
    so dropping one large benchmark moves the subnet a long way toward
    measuring nothing — and every other check would still pass, because the
    pool loaded fine and its hash changed exactly as a legitimate change would.
    """
    from fugal_subnet.config import BENCHMARK_POOL_MIN_SIZE

    if len(pool) >= BENCHMARK_POOL_MIN_SIZE:
        return
    msg = (
        f"Benchmark pool has {len(pool)} questions, below the "
        f"{BENCHMARK_POOL_MIN_SIZE} floor. Pool size is a security parameter: "
        "a linear head memorises a small pool instead of learning to route "
        "(measured: 100% random-label fit at 2,000 questions, 16.9% at "
        "21,717). Scores from a pool this small do not measure routing. If the "
        "shrink is deliberate, raise FUGAL_POOL_MIN_SIZE and say why."
    )
    if strict:
        raise RuntimeError(msg)
    logger.warning("%s", msg)


def content_hash(pool: list[dict]) -> str:
    """Hash over everything a validator grades against, in id order.

    Deliberately covers the four fields that decide an outcome: which question
    it is, what the miner is asked, what counts as right, and which checker
    decides. A change in any of them changes a score, so a change in any of them
    must change this hash.

    Lives HERE and not in scripts/. It is called by `load_all` at startup, and
    scripts/ is not a package and is not shipped in the wheel — so importing it
    from there crashed the loader for anyone whose working directory was not the
    repo root, and would have shipped no verification at all to an installed
    validator. Consensus code belongs in the package; the build script imports
    it from here.
    """
    h = hashlib.sha256()
    for q in sorted(pool, key=lambda x: x["question_id"]):
        h.update(json.dumps([
            q.get("question_id", ""),
            q.get("prompt", ""),
            # Canonicalised the way the GRADER canonicalises it, not with str().
            # exec_io compares json.dumps(got) to json.dumps(gold), so a tuple
            # and a list of the same values grade identically — and eight
            # HumanEval golds are tuples in memory and lists after a JSON round
            # trip, which is what FUGAL_BENCHMARK_POOL does. Hashing str() made
            # this manifest reject the documented override for a difference no
            # score depends on. An identity hash must be sensitive to exactly
            # what changes an outcome: no less, and no more.
            json.dumps(q.get("gold", ""), sort_keys=True, default=str),
            q.get("grader_id", ""),
        ], separators=(",", ":"), sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def _manifest_path() -> str:
    """Locate the pinned manifest as PACKAGE DATA, not by counting directories.

    It used to be three dirnames up from this file plus data/pool_manifest.json,
    which resolves inside a checkout and to site-packages/data/... in an
    installed one. `data/` is not in the wheel, so on an installed validator the
    manifest was simply absent — and absence was the silent branch, so the
    default skip list fell back to empty and the content check returned without
    logging. The consensus verification was inert in exactly the deployment that
    most needs it, and said nothing.

    importlib.resources answers the question the file system cannot: where is
    this file relative to the PACKAGE, however the package was installed.
    """
    from importlib.resources import files

    return str(files("fugal_subnet.benchmarks") / _MANIFEST_NAME)


_MANIFEST_NAME = "pool_manifest.json"


def _default_skip() -> set:
    """Which benchmarks to skip, defaulting to the pinned manifest's list.

    The pool is consensus state, so "an operator who configures nothing" must
    get the pinned pool rather than whatever their machine happens to be able to
    load. Before this, the default was empty: an operator with a HuggingFace
    token loaded GPQA, produced a larger pool than everyone else, and — worse —
    the skip-list mismatch made `_verify_against_manifest` return early, so the
    one check that would have caught it disabled itself and logged a warning.
    A divergence that silences its own alarm is the failure mode this codebase
    keeps finding.

    An explicitly set FUGAL_SKIP_BENCHMARKS still wins, including when it is set
    to empty to mean "skip nothing". Unset and empty are different answers here,
    so `getenv(...) is None` is the test rather than truthiness.
    """
    env = os.getenv("FUGAL_SKIP_BENCHMARKS")
    if env is not None:
        return set(env.split(",")) - {""}

    path = _manifest_path()
    try:
        with open(path, encoding="utf-8") as f:
            pinned = set(json.load(f).get("skip_benchmarks", []))
    except FileNotFoundError:
        # Not fatal here — _verify_against_manifest is where the strict refusal
        # lives — but never silent. This returning empty is what made an
        # installed validator load a different pool from everyone else.
        logger.warning(
            "No pool manifest at %s; defaulting to skipping nothing. Set "
            "FUGAL_SKIP_BENCHMARKS explicitly if that is not what you want.",
            path,
        )
        return set()
    except Exception as e:  # noqa: BLE001 - a broken manifest must not be fatal here
        logger.warning("Could not read pool manifest %s: %s", path, e)
        return set()
    if pinned:
        logger.info("Skipping %s, per the pinned pool manifest",
                    ",".join(sorted(pinned)))
    return pinned


def _verify_against_manifest(pool: list[dict], skip: set, strict: bool) -> None:
    """Check the loaded pool against the pinned manifest.

    pool_hash covers question ids, which is the right identity for slice
    selection but says nothing about what the questions SAY. Revisions are
    pinned so content cannot drift on its own — but it can drift by hand: an
    edited cache, a manually placed data/benchmarks/livecode.json, or a
    benchmark whose loader carries no revision pin. Any of those otherwise
    produces a pool that agrees on ids, selects the same slice, and grades
    different things, failing at verification with a hash that names the
    symptom rather than the cause.

    Absent manifest is not an error — a fresh checkout or a bespoke pool is a
    legitimate state. A manifest that DISAGREES is, under strict.
    """
    manifest_path = _manifest_path()
    if not os.path.exists(manifest_path):
        # Loud. A fresh checkout legitimately has no manifest, but so does a
        # broken install, and the two need different reactions from a human.
        # Silence made them indistinguishable.
        msg = (
            f"No pool manifest at {manifest_path}. The pool is consensus state "
            "and nothing is verifying it: this process cannot tell whether its "
            "pool matches everybody else's."
        )
        if strict:
            raise RuntimeError(
                msg + " Refusing to run strict without it — build one with "
                "scripts/build_pool_manifest.py, or install a build that ships it."
            )
        logger.warning("%s", msg)
        return
    try:
        with open(manifest_path, encoding="utf-8") as f:
            pinned = json.load(f)
    except Exception as e:  # noqa: BLE001 - a broken manifest must not be fatal
        logger.warning("Could not read pool manifest %s: %s", manifest_path, e)
        return

    if sorted(pinned.get("skip_benchmarks", [])) != sorted(skip):
        msg = (
            "Pool manifest was built with FUGAL_SKIP_BENCHMARKS=%s but this "
            "process has %s: the pools are different by construction and will "
            "not agree with the field." % (
                ",".join(pinned.get("skip_benchmarks", [])) or "(none)",
                ",".join(sorted(skip)) or "(none)",
            )
        )
        if strict:
            # A live neuron on a different skip list scores a different pool
            # from every peer; returning here with a warning disabled the one
            # check that would have said so (review 2026-11-05, F-036).
            raise RuntimeError(msg + " Unset FUGAL_SKIP_BENCHMARKS, or rebuild the "
                               "manifest with scripts/build_pool_manifest.py.")
        logger.warning("%s Skipping content verification.", msg)
        return

    actual_ids, actual_content = pool_hash(pool), content_hash(pool)
    if actual_ids == pinned.get("pool_hash") and actual_content == pinned.get("content_hash"):
        logger.info("Pool matches the pinned manifest (content_hash=%s)",
                    actual_content[:16])
        return

    detail = (
        f"pinned pool_hash={pinned.get('pool_hash','?')[:16]} "
        f"content_hash={pinned.get('content_hash','?')[:16]} "
        f"n={pinned.get('n_questions')}; "
        f"loaded pool_hash={actual_ids[:16]} content_hash={actual_content[:16]} "
        f"n={len(pool)}"
    )
    if strict:
        raise RuntimeError(
            "Benchmark pool does not match the pinned manifest. The pool is "
            "consensus state: a pool that differs from every other operator's "
            "selects a different slice or grades different answers, and every "
            f"proof will fail on a hash that names none of this. {detail}. "
            "Rebuild with scripts/build_pool_manifest.py if the change is "
            "intended, and say why in the commit."
        )
    logger.warning("Benchmark pool does not match the pinned manifest: %s", detail)


# --- Protocol v2 pool --------------------------------------------------------
# A separate pool, registry, manifest and pool file, selected by protocol
# version: a release/v2 neuron still scores v1 epochs on the v1 pool until the
# activation block, so nothing above changes. Same guarantees as v1: strict
# load, no silent empty benchmark, verified against a pinned manifest, and the
# size floor.

DEFAULT_POOL_FILE_V2 = os.path.join("data", "benchmarks", "pool_v2.json.gz")
_MANIFEST_NAME_V2 = "pool_manifest_v2.json"


def manifest_path_v2() -> str:
    from importlib.resources import files
    return str(files("fugal_subnet.benchmarks") / _MANIFEST_NAME_V2)


def build_pool_v2(strict: bool = True) -> list[dict]:
    """Load every v2 benchmark from its pinned revision (needs Hugging Face)."""
    from fugal_subnet.benchmarks.v2_sets import LOADERS_V2

    pool: list[dict] = []
    for name in sorted(LOADERS_V2):
        try:
            items = LOADERS_V2[name]()
        except Exception as e:
            if strict:
                raise RuntimeError(f"v2 benchmark {name!r} failed to load: {e}") from e
            logger.warning("Skipping v2 benchmark %s: %s", name, e)
            continue
        if not items and strict:
            raise RuntimeError(f"v2 benchmark {name!r} loaded 0 questions: a silent pool divergence")
        pool.extend(items)
    return _drop_unscoreable(pool)


def _verify_against_manifest_v2(pool: list[dict], strict: bool) -> None:
    path = manifest_path_v2()
    if not os.path.exists(path):
        msg = f"No v2 pool manifest at {path}: nothing verifies this v2 pool."
        if strict:
            raise RuntimeError(msg)
        logger.warning("%s", msg)
        return
    with open(path, encoding="utf-8") as f:
        pinned = json.load(f)
    if pool_hash(pool) == pinned.get("pool_hash") and content_hash(pool) == pinned.get("content_hash"):
        logger.info("v2 pool matches the pinned manifest (content_hash=%s)", pinned["content_hash"][:16])
        return
    msg = (f"v2 benchmark pool does not match the pinned manifest: pinned n={pinned.get('n_questions')} "
           f"pool_hash={str(pinned.get('pool_hash'))[:16]}, loaded n={len(pool)} pool_hash={pool_hash(pool)[:16]}")
    if strict:
        raise RuntimeError(msg)
    logger.warning("%s", msg)


def load_all_v2(strict: bool = True) -> list[dict]:
    """The v2 pool: from FUGAL_BENCHMARK_POOL_V2 or data/benchmarks/pool_v2.json.gz when an
    operator has placed one (scripts/export_pool.py --protocol 2), else built from the pinned
    revisions. Verified against pool_manifest_v2.json either way."""
    path = os.getenv("FUGAL_BENCHMARK_POOL_V2", "").strip()
    if not path and os.path.isfile(os.getenv("FUGAL_POOL_FILE_V2", DEFAULT_POOL_FILE_V2)):
        path = os.getenv("FUGAL_POOL_FILE_V2", DEFAULT_POOL_FILE_V2)
    cache = "" if path else os.getenv("FUGAL_POOL_CACHE_V2", "").strip()
    if cache:
        cached = _read_verified_pool_cache_v2(cache)
        if cached is not None:
            return cached
    pool = _drop_unscoreable(_read_pool_file(path)) if path else build_pool_v2(strict)
    if path and _unpinned_pool_declared():
        logger.warning("FUGAL_POOL_UNPINNED is set: the v2 pool is not verified against its manifest")
        return pool
    _verify_against_manifest_v2(pool, strict)
    _verify_pool_is_large_enough_to_be_unmemorisable(pool, strict)
    if cache:
        _write_pool_cache_v2(pool, cache)
    return pool


# FUGAL_POOL_CACHE_V2: where a miner keeps the v2 pool after the first load that
# matched the pinned manifest, so a restart does not need Hugging Face. The
# cache is untrusted storage: it is verified against the pinned pool_hash and
# content_hash on every read, strictly, whatever `strict` the caller passed and
# whatever FUGAL_POOL_UNPINNED says, so editing it cannot change the pool, only
# force a rebuild. A cache that fails is deleted and the pool rebuilt from the
# pinned revisions. The first boot of a fresh volume still needs Hugging Face.


def _read_verified_pool_cache_v2(cache: str) -> list[dict] | None:
    if not os.path.isfile(cache):
        return None
    try:
        pool = _read_pool_file(cache)
        _verify_against_manifest_v2(pool, strict=True)
        _verify_pool_is_large_enough_to_be_unmemorisable(pool, strict=True)
    except Exception as e:
        logger.warning("v2 pool cache %s failed verification (%s); deleting it and rebuilding "
                       "from the pinned revisions", cache, str(e)[:200])
        try:
            os.remove(cache)
        except OSError as rm:
            logger.warning("Could not delete the v2 pool cache %s: %s", cache, rm)
        return None
    logger.info("v2 pool read from the verified cache %s (%d questions)", cache, len(pool))
    return pool


def _write_pool_cache_v2(pool: list[dict], cache: str, protocol: int = 2) -> None:
    """Write the verified pool in its load order (embeddings are indexed by position),
    atomically, so a crash mid-write leaves no partial file to fail the next read."""
    import gzip

    try:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        tmp = f"{cache}.tmp.{os.getpid()}"
        payload = json.dumps(pool, sort_keys=True, separators=(",", ":")).encode("utf-8")
        with open(tmp, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as f:
            f.write(payload)
        os.replace(tmp, cache)
        logger.info("v%d pool cached at %s for later boots", protocol, cache)
    except OSError as e:
        logger.warning("Could not write the v%d pool cache %s (%s); the next boot rebuilds it",
                       protocol, cache, e)


def load_pool(protocol_version: int, strict: bool = True, *,
              v52_block: int | None = None) -> list[dict]:
    """The pool of the epoch being served or scored, keyed on the one version switch
    (slicer.protocol_version_for_boundary). Protocol 5: `v52_block` (protocol v5.2's block,
    None while it is off) asks for the stored pool every era is a view of
    (arena_sets.EraPools); None gives the v5.1 pool as before (load_all_v5)."""
    if protocol_version == 1:
        return load_all(strict=strict)
    if protocol_version == 2:
        return load_all_v2(strict=strict)
    if protocol_version == 3:
        return load_all_v3(strict=strict)
    if protocol_version == 5:
        return load_all_v5(strict=strict, v52_block=v52_block)
    raise ValueError(f"unknown protocol version {protocol_version!r}")


# --- Protocol v3 pool --------------------------------------------------------
# The v2 sets except v2's IFEval mapping, the v3 sets (v3_sets.LOADERS_V3, whose `ifeval` is
# the v3 mapping), and the code sets (code_sets.LOADERS_CODE), then the exclusion rules in
# exclusions_v3.json, each an explicit step with its count. Verified against
# pool_manifest_v3.json, whose content hash covers every field a grader reads.

DEFAULT_POOL_FILE_V3 = os.path.join("data", "benchmarks", "pool_v3.json.gz")
_MANIFEST_NAME_V3 = "pool_manifest_v3.json"
_EXCLUSIONS_NAME_V3 = "exclusions_v3.json"


def manifest_path_v3() -> str:
    from importlib.resources import files
    return str(files("fugal_subnet.benchmarks") / _MANIFEST_NAME_V3)


def exclusions_path_v3() -> str:
    from importlib.resources import files
    return str(files("fugal_subnet.benchmarks") / _EXCLUSIONS_NAME_V3)


def content_hash_v3(pool: list[dict]) -> str:
    """Hash over every field a grader reads, in id order: the id, the prompt, the gold, the
    checker id, the benchmark (it decides the category, so the slice) and the checker
    parameters (constraints, code tests, function names, tolerances) that build_grader_task
    passes to the grader. A change in any of them changes a score, so it changes this hash."""
    h = hashlib.sha256()
    for q in sorted(pool, key=lambda x: x["question_id"]):
        checker = (q.get("metadata") or {}).get("checker")
        h.update(json.dumps([
            q.get("question_id", ""),
            q.get("prompt", ""),
            json.dumps(q.get("gold", ""), sort_keys=True, default=str),
            q.get("grader_id", ""),
            q.get("benchmark", ""),
            json.dumps(checker, sort_keys=True, default=str),
        ], separators=(",", ":"), sort_keys=True).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def read_exclusions_v3(path: str | None = None) -> dict:
    with open(path or exclusions_path_v3(), encoding="utf-8") as f:
        return json.load(f)


def exclude_routerarena(pool: list[dict], excl: dict) -> tuple[list[dict], dict[str, int]]:
    """Step 1: leave out every question RouterArena evaluates on (by question id), and the
    LeetCode problems it takes from LiveCodeBench (by slug)."""
    ids = set(excl["routerarena"]["question_ids"])
    slugs = set(excl["routerarena_code"]["leetcode_slugs"])
    kept, dropped = [], {}
    for q in pool:
        source = (q.get("metadata") or {}).get("source_id")
        if q["question_id"] in ids or (q.get("benchmark") == "code_leetcode" and source in slugs):
            dropped[q["benchmark"]] = dropped.get(q["benchmark"], 0) + 1
        else:
            kept.append(q)
    return kept, dropped


def exclude_all_fail(pool: list[dict], excl: dict) -> tuple[list[dict], dict[str, int]]:
    """Step 2: leave out questions every graded model failed (at least four models, at least
    two strong): most likely a wrong answer key, which no router can learn."""
    ids = set(excl["all_fail"]["question_ids"])
    kept, dropped = [], {}
    for q in pool:
        if q["question_id"] in ids:
            dropped[q["benchmark"]] = dropped.get(q["benchmark"], 0) + 1
        else:
            kept.append(q)
    return kept, dropped


def build_pool_v3(strict: bool = True, report: dict | None = None) -> list[dict]:
    """Load every v3 benchmark from its pinned revision (needs Hugging Face), then apply the
    exclusion steps. `report` (optional) receives per-benchmark counts before and after."""
    from fugal_subnet.benchmarks.code_sets import LOADERS_CODE
    from fugal_subnet.benchmarks.v2_sets import LOADERS_V2
    from fugal_subnet.benchmarks.v3_sets import LOADERS_V3

    loaders = {b: f for b, f in LOADERS_V2.items() if b != "ifeval"}   # v3 maps IFEval anew
    for registry in (LOADERS_V3, LOADERS_CODE):
        overlap = set(loaders) & set(registry)
        if overlap:
            raise RuntimeError(f"two v3 loaders for {sorted(overlap)}")
        loaders.update(registry)
    pool: list[dict] = []
    for name in sorted(loaders):
        try:
            items = loaders[name]()
        except Exception as e:
            if strict:
                raise RuntimeError(f"v3 benchmark {name!r} failed to load: {e}") from e
            logger.warning("Skipping v3 benchmark %s: %s", name, e)
            continue
        if not items and strict:
            raise RuntimeError(f"v3 benchmark {name!r} loaded 0 questions: a silent pool divergence")
        pool.extend(items)
    return apply_exclusions_v3(_drop_unscoreable(pool), report=report)


def apply_exclusions_v3(pool: list[dict], excl: dict | None = None, report: dict | None = None) -> list[dict]:
    excl = excl if excl is not None else read_exclusions_v3()

    def counts(p):
        c: dict[str, int] = {}
        for q in p:
            c[q["benchmark"]] = c.get(q["benchmark"], 0) + 1
        return c

    before = counts(pool)
    pool, ra = exclude_routerarena(pool, excl)
    pool, af = exclude_all_fail(pool, excl)
    if report is not None:
        report.update({"loaded": before, "routerarena": ra, "all_fail": af, "kept": counts(pool)})
    return sorted(pool, key=lambda q: q["question_id"])


def _verify_against_manifest_v3(pool: list[dict], strict: bool) -> None:
    path = manifest_path_v3()
    if not os.path.exists(path):
        msg = f"No v3 pool manifest at {path}: nothing verifies this v3 pool."
        if strict:
            raise RuntimeError(msg)
        logger.warning("%s", msg)
        return
    with open(path, encoding="utf-8") as f:
        pinned = json.load(f)
    if pool_hash(pool) == pinned.get("pool_hash") and content_hash_v3(pool) == pinned.get("content_hash"):
        logger.info("v3 pool matches the pinned manifest (content_hash=%s)", pinned["content_hash"][:16])
        return
    msg = (f"v3 benchmark pool does not match the pinned manifest: pinned n={pinned.get('n_questions')} "
           f"pool_hash={str(pinned.get('pool_hash'))[:16]}, loaded n={len(pool)} pool_hash={pool_hash(pool)[:16]}")
    if strict:
        raise RuntimeError(msg)
    logger.warning("%s", msg)


def load_all_v3(strict: bool = True) -> list[dict]:
    """The v3 pool: from FUGAL_BENCHMARK_POOL_V3 or data/benchmarks/pool_v3.json.gz when an
    operator has placed one (scripts/export_pool.py --protocol 3), else from the verified cache
    (FUGAL_POOL_CACHE_V3), else built from the pinned revisions. Verified against
    pool_manifest_v3.json either way."""
    path = os.getenv("FUGAL_BENCHMARK_POOL_V3", "").strip()
    if not path and os.path.isfile(os.getenv("FUGAL_POOL_FILE_V3", DEFAULT_POOL_FILE_V3)):
        path = os.getenv("FUGAL_POOL_FILE_V3", DEFAULT_POOL_FILE_V3)
    cache = "" if path else os.getenv("FUGAL_POOL_CACHE_V3", "").strip()
    if cache and os.path.isfile(cache):
        try:
            cached = _read_pool_file(cache)
            _verify_against_manifest_v3(cached, strict=True)
            _verify_pool_is_large_enough_to_be_unmemorisable(cached, strict=True)
            logger.info("v3 pool read from the verified cache %s (%d questions)", cache, len(cached))
            return cached
        except Exception as e:  # noqa: BLE001 - an unverifiable cache is rebuilt, never trusted
            logger.warning("v3 pool cache %s failed verification (%s); rebuilding", cache, str(e)[:200])
            try:
                os.remove(cache)
            except OSError:
                pass
    pool = _drop_unscoreable(_read_pool_file(path)) if path else build_pool_v3(strict)
    if path and _unpinned_pool_declared():
        logger.warning("FUGAL_POOL_UNPINNED is set: the v3 pool is not verified against its manifest")
        return pool
    _verify_against_manifest_v3(pool, strict)
    _verify_pool_is_large_enough_to_be_unmemorisable(pool, strict)
    if cache:
        _write_pool_cache_v2(pool, cache, protocol=3)
    return pool


# --- Protocol v5 pool --------------------------------------------------------
# RouterArena's source datasets in RouterArena's proportions, RouterArena's own questions
# excluded (benchmarks/arena_sets.py). Verified against pool_manifest_v5.json, whose content
# hash covers every field the arena grader, the prompt and the router (route_text) read.

DEFAULT_POOL_FILE_V5 = os.path.join("data", "benchmarks", "pool_v5.json.gz")


def _verify_against_manifest_v5(pool: list[dict]) -> None:
    """The v5.1 pool (v0.11.0) against pool_manifest_v5_1.json, and its v5 view
    (arena_sets.view_v5: CAP_TOTAL's caps, v5's Ethics_justice gold) against
    pool_manifest_v5.json: the pool an epoch before the v5.1 block reads must be
    v5's to the byte. `pool` may be the stored pool (v5.2: every templated item keeps
    its row, arena_sets.has_rows): its v5.1 view (rows dropped) is checked as above,
    and its v5.2 view (arena_sets.view_v5_2) against pool_manifest_v5_2.json."""
    from fugal_subnet.benchmarks import arena_sets
    v51 = arena_sets.view_v5_1(pool)
    checks = [("v5.1", arena_sets.manifest_v5_1, lambda: v51),
              ("v5 view of the v5.1", arena_sets.manifest, lambda: arena_sets.view_v5(v51))]
    if arena_sets.has_rows(pool):
        checks.append(("v5.2 view of the stored", arena_sets.manifest_v5_2,
                       lambda: arena_sets.view_v5_2(pool)))
    for name, manifest_of, view_of in checks:
        want = manifest_of()
        view = view_of()
        got = arena_sets.content_hash(view)
        if len(view) != int(want["n_questions"]) or got != want["content_hash"]:
            raise ValueError(f"the {name} pool ({len(view)} questions, content hash "
                             f"{got[:16]}) is not the pinned one ({want['n_questions']}, "
                             f"{want['content_hash'][:16]})")


def pool_url_v5() -> str:
    """Where the stored v5 pool is downloaded from (config.POOL_V5_URL, env
    FUGAL_POOL_URL_V5; "{content_hash}" is pool_manifest_v5_2.json's), or "" for
    never. Operational: what it gives is verified like a built pool."""
    from fugal_subnet import config
    from fugal_subnet.benchmarks import arena_sets
    url = str(getattr(config, "POOL_V5_URL", "") or "").strip()
    if "{content_hash}" in url:
        url = url.replace("{content_hash}", str(arena_sets.manifest_v5_2()["content_hash"]))
    return url


def _fetch_stored_pool_v5(target: str) -> list[dict] | None:
    """v0.13.0, operational: the stored v5 pool downloaded from pool_url_v5() and written
    to `target`, or None (no URL, a failed download, or bytes that do not verify: the
    caller then builds the pool). The download can never weaken the check: the file is
    read and verified exactly as a built pool is (_verify_against_manifest_v5: the v5.1,
    v5 and v5.2 manifests) and must be the stored pool (every templated item keeps its
    row) before it replaces anything; bytes that fail are deleted."""
    from fugal_subnet.benchmarks import arena_sets
    from fugal_subnet.embeddings_file import download

    url = pool_url_v5()
    if not url:
        return None
    tmp = ""
    try:
        # at most 512 MiB (the pinned stored pool is about 38 MB)
        tmp, sha = download(url, target, max_bytes=512 * 1024 * 1024,
                            prefix=".pool-v5-", suffix=".json.gz")
        pool = _read_pool_file(tmp)
        _verify_against_manifest_v5(pool)
        if not arena_sets.has_rows(pool):
            raise ValueError("it is not the stored pool (an item has no stored row)")
        os.chmod(tmp, 0o644)              # as a file the loader writes (mkstemp makes 0600)
        os.replace(tmp, target)
        tmp = ""
    except Exception as e:  # noqa: BLE001 - any failure: discard and build, as before
        logger.warning("v5 stored pool: the download from %s was not used (%s: %s); building "
                       "it from the pinned sources", url, type(e).__name__, str(e)[:200])
        return None
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)
    logger.info("v5 stored pool downloaded from %s (sha256 %s, %d questions) and verified "
                "against pool_manifest_v5_1, pool_manifest_v5 and pool_manifest_v5_2: %s",
                url, sha[:16], len(pool), target)
    return pool


class _RowsMissing(ValueError):
    """A v5.1 pool from before v5.2 (rows on its multiple-choice items only) where the
    stored pool is needed (a v5.2 block is set)."""


def _need_rows(pool: list[dict], v52_block: int | None) -> None:
    from fugal_subnet.benchmarks import arena_sets
    if v52_block is not None and not arena_sets.has_rows(pool):
        raise _RowsMissing("the v5 pool has no stored rows (a v5.1 pool file from before "
                           "v5.2): protocol v5.2 renders its prompts from them")


def load_all_v5(strict: bool = True, v52_block: int | None = None) -> list[dict]:
    """The v5 pool (an epoch reads its era's pool, arena_sets.EraPools): from
    FUGAL_BENCHMARK_POOL_V5 or data/benchmarks/pool_v5.json.gz, else the verified cache
    (FUGAL_POOL_CACHE_V5), else built from the pinned revisions (arena_sets.build_pool's
    stored pool, the code questions from the v3 pool). Always verified against
    pool_manifest_v5_1.json and its v5 view against pool_manifest_v5.json, and a stored pool's
    v5.2 view against pool_manifest_v5_2.json: a pool that differs in any graded, prompted or
    routed byte is refused, `strict` or not (there is no unpinned v5 pool).

    `v52_block` None (protocol v5.2 off): returns the v5.1 pool, exactly as before v5.2,
    from a stored pool or a v5.1 pool file. Set: returns the stored pool (EraPools builds
    each era's view), and a v5.1 pool file without rows is not enough: at the default path
    it is moved aside (`.pre-v52`) and the stored pool built; named explicitly, refused; a
    cache is rebuilt. A v5 pool file from before v0.11.0 (63,411 questions) is refused when
    named explicitly; at the default path it is moved aside (`.pre-v51`) and the pool built
    (v0.12.1). The cache and a built pool hold the stored pool."""
    from fugal_subnet.benchmarks import arena_sets
    path = os.getenv("FUGAL_BENCHMARK_POOL_V5", "").strip()
    explicit = bool(path or os.getenv("FUGAL_POOL_FILE_V5", "").strip())
    if not path and os.path.isfile(os.getenv("FUGAL_POOL_FILE_V5", DEFAULT_POOL_FILE_V5)):
        path = os.getenv("FUGAL_POOL_FILE_V5", DEFAULT_POOL_FILE_V5)
    cache = "" if path else os.getenv("FUGAL_POOL_CACHE_V5", "").strip()

    def out(pool):
        # v5.2 off: the v5.1 pool, as before (a v5.1 pool file is returned as read).
        if v52_block is not None or not any("row" in (q.get("metadata") or {}) for q in pool):
            return pool
        return arena_sets.view_v5_1(pool)

    if cache and os.path.isfile(cache):
        try:
            cached = _read_pool_file(cache)
            _verify_against_manifest_v5(cached)
            _need_rows(cached, v52_block)
            logger.info("v5 pool read from the verified cache %s (%d questions)", cache, len(cached))
            return out(cached)
        except Exception as e:  # noqa: BLE001 - an unverifiable cache is rebuilt, never trusted
            logger.warning("v5 pool cache %s failed verification (%s); rebuilding", cache, str(e)[:200])
            try:
                os.remove(cache)
            except OSError:
                pass
    if path:
        pool = _read_pool_file(path)
    else:
        # v0.13.0 (operational): the stored pool from its public copy first
        # (_fetch_stored_pool_v5, verified as a built pool is), else built.
        target = cache or os.getenv("FUGAL_POOL_FILE_V5", "").strip() or DEFAULT_POOL_FILE_V5
        pool = _fetch_stored_pool_v5(target)
        if pool is not None:
            return out(pool)
        pool, _excluded, _weights = arena_sets.build_pool(
            arena_sets.Fetcher(os.getenv("FUGAL_ARENA_CACHE_DIR") or None), load_all_v3(strict),
            era=arena_sets.POOL_STORED)
    try:
        _verify_against_manifest_v5(pool)
        _need_rows(pool, v52_block)
    except _RowsMissing as e:
        if path and not explicit:
            # v5.2: the v5.1 pool at the DEFAULT path has no rows to render the v5.2
            # wording from: move it aside and build the stored pool.
            aside = path[:-len(".json.gz")] + ".pre-v52.json.gz" \
                if path.endswith(".json.gz") else path + ".pre-v52"
            os.replace(path, aside)
            logger.warning("%s held the v5.1 pool without stored rows (%d questions): moved to "
                           "%s; building the stored pool for v5.2", path, len(pool), aside)
            return load_all_v5(strict, v52_block)
        raise ValueError(
            f"{path or 'the built pool'} is a v5.1 pool without stored rows; protocol v5.2 "
            "needs the stored pool: remove the file (and unset FUGAL_BENCHMARK_POOL_V5 / "
            "FUGAL_POOL_FILE_V5) to build it from the pinned sources, or put the pool built by "
            "scripts/build_pool_v5.py there") from e
    except ValueError as e:
        if path and len(pool) == int(arena_sets.manifest()["n_questions"]):
            if not explicit:
                # v0.12.1: the pre-v5.1 pool at the DEFAULT path (placed for v5, or copied
                # forward by an in-place upgrade or the auto-updater): move it aside and
                # build the v5.1 pool, instead of refusing to start.
                aside = path[:-len(".json.gz")] + ".pre-v51.json.gz" \
                    if path.endswith(".json.gz") else path + ".pre-v51"
                os.replace(path, aside)
                logger.warning("%s held the v5 pool from before v0.11.0 (%d questions): moved "
                               "to %s; building the v5.1 pool", path, len(pool), aside)
                return load_all_v5(strict, v52_block)
            # An operator who named the v5 pool file before v0.11.0: say what to do.
            raise ValueError(
                f"{path} holds the v5 pool from before v0.11.0 ({len(pool)} questions); "
                "v0.11.0 reads the v5.1 pool: remove the file (and unset "
                "FUGAL_BENCHMARK_POOL_V5 / FUGAL_POOL_FILE_V5) to build it from the pinned "
                "sources, or put the v5.1 pool file there") from e
        raise
    if cache:
        _write_pool_cache_v2(pool, cache, protocol=5)
    elif not path and arena_sets.has_rows(pool):
        # v0.13.0 (operational): the stored pool just built is kept where the next start
        # looks for it (verified again there), so it is built once, not at every start.
        _write_pool_cache_v2(pool, os.getenv("FUGAL_POOL_FILE_V5", "").strip()
                             or DEFAULT_POOL_FILE_V5, protocol=5)
    return out(pool)


# --- Protocol v5.4 pool (v0.15.0) --------------------------------------------
# The v5.4 pool is the stored v5.2 pool (load_all_v5, unchanged) plus the questions it adds,
# a separate file pinned by pool_manifest_v5_4.json: its bytes by `added_sha256` and the
# view they make by `content_hash` (arena_sets.view_v5_4). There is no fallback: a node
# with a v5.4 block that cannot read and verify them refuses to start, so no node serves a
# v5.4 epoch from the v5.2 pool.

DEFAULT_POOL_FILE_V5_4 = os.path.join("data", "benchmarks", "pool_v5_4_added.json.gz")
_PPM = 1_000_000


class PoolV54Unavailable(RuntimeError):
    """Protocol v5.4 is scheduled on this chain but its pool cannot be had or verified."""


def pool_url_v5_4() -> str:
    """Where the v5.4 pool's added questions are downloaded from (config.POOL_V5_4_URL, env
    FUGAL_POOL_URL_V5_4; "{added_sha256}" is the v5.4 manifest's), or "" for never."""
    from fugal_subnet import config
    from fugal_subnet.benchmarks import arena_sets
    url = str(getattr(config, "POOL_V5_4_URL", "") or "").strip()
    m = arena_sets.manifest_v5_4()
    if "{added_sha256}" in url:
        if m is None or not m.get("added_sha256"):
            return ""
        url = url.replace("{added_sha256}", str(m["added_sha256"]))
    return url


def verify_v5_4(stored: list[dict], added: list[dict], manifest: dict | None = None) -> list[dict]:
    """Check the v5.4 pool against pool_manifest_v5_4.json and return its view: the
    manifest's base is pool_manifest_v5_2.json's pool; every added question names its own
    source (`metadata.source_dataset`, never its family's name), is weighted under a
    RouterArena dataset family the arena grader and the v5.2 wording know (`ra_dataset`,
    which its `ra_name` prefix repeats) and keeps its stored row; the family weights and
    each family's source sub-weights sum to 1,000,000 ppm; the view (arena_sets.view_v5_4)
    has the manifest's count and content hash. Raises ValueError on any difference."""
    from fugal_subnet import graders_arena, v5_epoch
    from fugal_subnet.benchmarks import arena_sets

    m = manifest if manifest is not None else arena_sets.manifest_v5_4()
    if m is None:
        raise ValueError(f"{arena_sets.MANIFEST_NAME_V5_4} is not in this build")
    base = m.get("v5_2_base") or {}
    v52 = arena_sets.manifest_v5_2()
    if (base.get("content_hash") != v52["content_hash"]
            or int(base.get("n_questions", -1)) != int(v52["n_questions"])):
        raise ValueError("the v5.4 manifest's base is not pool_manifest_v5_2.json's pool")
    def ints(d) -> bool:
        return isinstance(d, dict) and all(type(v) is int for v in d.values())

    if not ints(m.get("weights_ppm")):
        raise ValueError("the v5.4 weights_ppm must be integer ppm")
    weights = {str(k): int(v) for k, v in m["weights_ppm"].items()}
    if not weights or any(w <= 0 for w in weights.values()) or sum(weights.values()) != _PPM:
        raise ValueError("the v5.4 weights_ppm must be positive and sum to 1,000,000")
    unknown = sorted(f for f in weights if f not in graders_arena.METRIC_BY_DATASET)
    if unknown:
        raise ValueError(f"the v5.4 weights name families the arena grader does not know: "
                         f"{unknown}")
    for fam, subs in (m.get("sub_weights") or {}).items():
        if not ints(subs):
            raise ValueError(f"the v5.4 sub_weights of {fam!r} must be integer ppm")
        vals = list(subs.values())
        if fam not in weights or not vals or any(w < 0 for w in vals) or sum(vals) != _PPM:
            raise ValueError(f"the v5.4 sub_weights of {fam!r} must name a weighted family "
                             "and sum to 1,000,000")
    if int(m.get("n_added", -1)) != len(added):
        raise ValueError(f"the v5.4 pool adds {len(added)} questions, its manifest "
                         f"{m.get('n_added')}")
    for q in added:
        meta = q.get("metadata") or {}
        qid = str(q.get("question_id", ""))
        fam, src, name = meta.get("ra_dataset"), meta.get("source_dataset"), meta.get("ra_name")
        if not qid.startswith("arena_") or fam not in weights:
            raise ValueError(f"{qid}: not an arena question of a weighted v5.4 family")
        if not isinstance(src, str) or not src or src == fam:
            raise ValueError(f"{qid}: an added question names its own source "
                             "(metadata.source_dataset, not its family's name)")
        if not isinstance(name, str) or arena_sets.ra_dataset_of(name) != fam:
            raise ValueError(f"{qid}: its ra_name {name!r} is not of its family {fam!r}")
        if name in v5_epoch.REGRADED_SUBSETS_V5_1:
            raise ValueError(f"{qid}: an added question may not be in a regraded subset")
    if not arena_sets.has_rows(added):
        raise ValueError("an added v5.4 question has no stored row")
    view = arena_sets.view_v5_4(stored, added, m.get("excluded_from_v5_4") or ())
    # Every source of a family with more than one is named in its sub-weights, and
    # nothing else is: no question is left out of the draw by omission (exam_v5.
    # draw_exam_v54). A family with one source may go unnamed.
    sources: dict[str, set[str]] = {}
    for q in view:
        sources.setdefault(arena_sets.dataset_key(q), set()).add(arena_sets.source_of(q))
    subs_all = m.get("sub_weights") or {}
    for fam, have in sorted(sources.items()):
        named = set((subs_all.get(fam) or {}).keys())
        if fam in subs_all and named != have:
            raise ValueError(f"the v5.4 sub_weights of {fam!r} name {sorted(named)}, its "
                             f"sources are {sorted(have)}")
        if fam not in subs_all and len(have) > 1:
            raise ValueError(f"the v5.4 family {fam!r} has sources {sorted(have)} and no "
                             "sub_weights naming them")
    got = arena_sets.content_hash(view)
    if len(view) != int(m.get("n_questions", -1)) or got != m.get("content_hash"):
        raise ValueError(f"the v5.4 pool view ({len(view)} questions, content hash "
                         f"{got[:16]}) is not the pinned one ({m.get('n_questions')}, "
                         f"{str(m.get('content_hash'))[:16]})")
    return view


def load_pool_v5_4_added(stored: list[dict]) -> tuple[list[dict], tuple[str, ...]]:
    """(the v5.4 pool's added questions, the stored pool's ids its view leaves out), verified
    against pool_manifest_v5_4.json with `stored` (the v5.2 stored pool, load_all_v5 with a
    v5.2 block) by verify_v5_4. From FUGAL_POOL_FILE_V5_4 or data/benchmarks/
    pool_v5_4_added.json.gz, else downloaded from pool_url_v5_4() (its bytes must have the
    manifest's `added_sha256`) and kept there. Raises PoolV54Unavailable when they cannot
    be had or do not verify: the caller refuses to start (no fallback to the v5.2 pool)."""
    from fugal_subnet.benchmarks import arena_sets
    from fugal_subnet.embeddings_file import download

    m = arena_sets.manifest_v5_4()
    if m is None:
        raise PoolV54Unavailable(f"protocol v5.4 is scheduled but this build ships no "
                                 f"{arena_sets.MANIFEST_NAME_V5_4}: run the release that "
                                 "pins the v5.4 pool")
    excluded = tuple(str(q) for q in (m.get("excluded_from_v5_4") or ()))
    named = os.getenv("FUGAL_POOL_FILE_V5_4", "").strip()
    path = named or DEFAULT_POOL_FILE_V5_4
    if os.path.isfile(path):
        try:
            added = _read_pool_file(path)
            verify_v5_4(stored, added, m)
            logger.info("v5.4 pool: %d added questions read from %s and verified against "
                        "%s", len(added), path, arena_sets.MANIFEST_NAME_V5_4)
            return added, excluded
        except Exception as e:  # noqa: BLE001 - never trusted unverified
            if named:
                raise PoolV54Unavailable(f"{path} (FUGAL_POOL_FILE_V5_4) does not verify "
                                         f"against {arena_sets.MANIFEST_NAME_V5_4}: {e}") from e
            logger.warning("v5.4 pool file %s does not verify (%s); deleting it and "
                           "downloading", path, str(e)[:200])
            try:
                os.remove(path)
            except OSError:
                pass
    url = pool_url_v5_4()
    if not url:
        raise PoolV54Unavailable("protocol v5.4 is scheduled but its pool is not at "
                                 f"{path} and no download URL is set (FUGAL_POOL_URL_V5_4)")
    tmp = ""
    try:
        tmp, sha = download(url, path, max_bytes=1024 * 1024 * 1024,
                            prefix=".pool-v5-4-", suffix=".json.gz")
        if sha != m.get("added_sha256"):
            raise ValueError(f"its sha256 {sha[:16]} is not the manifest's "
                             f"{str(m.get('added_sha256'))[:16]}")
        added = _read_pool_file(tmp)
        verify_v5_4(stored, added, m)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
        tmp = ""
    except Exception as e:  # noqa: BLE001 - reported, and the node refuses to start
        raise PoolV54Unavailable(f"protocol v5.4's pool could not be had from {url}: "
                                 f"{type(e).__name__}: {str(e)[:200]}") from e
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)
    logger.info("v5.4 pool: %d added questions downloaded from %s (sha256 %s), verified "
                "and kept at %s", len(added), url, sha[:16], path)
    return added, excluded
