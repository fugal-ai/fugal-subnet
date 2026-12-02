"""Commit-reveal for epoch integrity.

Before querying miners, the validator commits a hash of (tasks + golds + grader).
After grading, the full artifacts are revealed. Anyone can recompute the hash to
verify the validator didn't tamper with tasks or golds after seeing miner responses.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import asdict, dataclass

from fugal_subnet.fingerprint import consensus_digest, environment_fingerprint, grader_hash

logger = logging.getLogger(__name__)

from fugal_subnet.routing_protocol import identity  # noqa: E402

EPOCH_DIR = os.getenv("FUGAL_EPOCH_DIR", "results/success-v1/epochs")


@dataclass
class EpochCommitment:
    epoch_id: str
    commit_hash: str
    grader_hash: str
    n_questions: int
    block_hash: str


def canonical_json(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")


def compute_commit_hash(questions: list[dict], grader_hash: str) -> str:
    payload = canonical_json(questions) + b"|" + grader_hash.encode("utf-8") + b"|" + identity().encode()
    return hashlib.sha256(payload).hexdigest()


def write_json_atomic(path: str, obj: object) -> None:
    """Write `obj` as JSON so the file is either absent or complete, never partial.

    A crash or a full disk during `json.dump` on the final path left a
    truncated `reveal.json` that the publisher then uploaded and whose hash it
    committed on chain, with the `.published` marker stopping the retry from
    ever replacing it. Write to a sibling temp file, fsync, rename: the rename
    is atomic and the bytes are on disk before it.
    """
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        # Neither a half-written temp file nor the final path is left behind.
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def commit_epoch(epoch_id: str, questions: list[dict], block_hash: str) -> EpochCommitment:
    gh = grader_hash()
    commit_hash = compute_commit_hash(questions, gh)

    commitment = EpochCommitment(
        epoch_id=epoch_id,
        commit_hash=commit_hash,
        grader_hash=gh,
        n_questions=len(questions),
        block_hash=block_hash,
    )

    # The commitment is computed in memory; the file is what reveal_epoch
    # checks against later. A failed write (full disk, permissions) must not
    # take the epoch with it: weights are still set (I6), and the reveal then
    # finds no commitment, returns False and is logged as commit_reveal_failed.
    epoch_dir = os.path.join(EPOCH_DIR, epoch_id)
    try:
        os.makedirs(epoch_dir, exist_ok=True)
        write_json_atomic(os.path.join(epoch_dir, "commit.json"), asdict(commitment))
    except OSError as e:
        logger.error("Epoch %s commitment %s could not be written (%s); this epoch's "
                     "reveal will fail, its weights will not", epoch_id, commit_hash, e)
        return commitment

    logger.info("Epoch %s committed: %s", epoch_id, commit_hash)
    return commitment


def reveal_epoch(
    epoch_id: str,
    questions: list[dict],
    matrix,
    models: list[str],
    model_costs: dict[str, float],
    head_hashes: dict[int, str],
    routing_decisions: dict[int, list[int]],
    scores: dict[int, dict],
    weights: dict[int, float],
    exploration: list[dict] | None = None,
    protocol_version: int = 1,
    v2_fields: dict | None = None,
    frame_excluded_coldkeys: list[str] | None = None,
    v51: bool = False,
) -> bool:
    """Verify the commitment and publish the full epoch artifact.

    The reveal IS the data flywheel: it must contain the ground truth matrix
    (per-question, per-model grades), the model list and cost snapshot —
    everything a miner needs to retrain — plus each miner's head hash,
    routing decisions, scores, and the resulting weights for auditability.

    Args:
        matrix: (N, M) binary ground truth (np.ndarray or nested lists).
    """
    epoch_dir = os.path.join(EPOCH_DIR, epoch_id)
    commit_path = os.path.join(epoch_dir, "commit.json")
    if not os.path.exists(commit_path):
        logger.error("No commitment found for epoch %s", epoch_id)
        return False

    try:
        with open(commit_path) as f:
            commitment = json.load(f)
        committed_grader_hash = commitment["grader_hash"]
        expected = commitment["commit_hash"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.error("Commitment for epoch %s is unreadable (%s); not revealing", epoch_id, e)
        return False
    actual = compute_commit_hash(questions, committed_grader_hash)

    if actual != expected:
        logger.error("COMMIT-REVEAL MISMATCH for %s: expected=%s actual=%s",
                     epoch_id, expected, actual)
        return False

    matrix_rows = matrix.tolist() if hasattr(matrix, "tolist") else matrix
    # A v4 epoch's record carries the v4 section (every v4 constant and
    # pinned file, fugal_subnet/consensus_v4.py); a v1-v3 epoch's is exactly
    # what it was before v4 was built.
    # From protocol v5.1 (v51) it also carries the v5 section (consensus_v5).
    fingerprint = environment_fingerprint(protocol_version=protocol_version, v51=v51)

    reveal = {
        "routing_protocol": identity(),
        "epoch_id": epoch_id,
        "commit_hash": expected,
        "grader_hash": committed_grader_hash,
        "questions": questions,
        "matrix": matrix_rows,
        "models": models,
        "model_costs": model_costs,
        "head_hashes": {str(k): v for k, v in head_hashes.items()},
        "routing_decisions": {str(k): list(map(int, v)) for k, v in routing_decisions.items()},
        # The exploration observations, published SEPARATELY from `matrix`.
        #
        # They belong in the artifact and could not go in `matrix`: exploration
        # questions are disjoint from the scored slice by design, and
        # `questions` is what the commit hash covers, so extending either would
        # break commit-reveal verification. A separate list keeps that intact.
        #
        # They matter more than their volume suggests. `matrix` only ever
        # contains models a miner CHOSE, so on a field of similar heads it
        # collapses to a couple of columns — measured on this subnet, 2 of 17
        # models observed, which is untrainable. Exploration answers are drawn
        # from a nonce-chosen model the miner does not pick, so they are the
        # only samples that cover the rest of the pool, and the only unbiased
        # ones. Publishing the matrix without them is publishing the half a
        # router cannot learn from.
        "exploration": sorted(
            exploration or [],
            key=lambda e: (e.get("question_id", ""), e.get("model", ""),
                           e.get("coldkey", "")),
        ),
        # The operators whose exploration samples the detectors kept OUT of
        # the frame this epoch (reference_frame.implausible_exploration and
        # disagreeing_exploration). Every observation above is published,
        # excluded ones included, so a rebuild from this reveal can only
        # reach the live frame if it knows which voters the live epoch
        # dropped; before this field existed it re-admitted them and a
        # rebuilt validator valued the frontier from a different frame (I1).
        "frame_excluded_coldkeys": sorted(set(frame_excluded_coldkeys or [])),
        "scores": {str(k): v for k, v in scores.items()},
        "weights": {str(k): v for k, v in weights.items()},
        # What these numbers were computed with. Two validators publishing
        # different scores for the same head can diff this to find out why;
        # without it, divergence is unfalsifiable. consensus_digest is the
        # score-affecting subset, so a mismatch is visible at a glance.
        "environment": fingerprint,
        "consensus_digest": consensus_digest(fingerprint),
    }
    # Protocol v2 fields are added only from the activation boundary, so a v1
    # reveal is byte-for-byte what it was. `protocol_version` says which rules
    # scored the epoch. `v2_fields` (fugal_subnet/v2_epoch.run_v2_epoch) carry
    # `shared_grades` (every (question, model) cell's coldkey-median grade and
    # attested completion tokens), each UID's failed questions, and the seat
    # decision, so anyone can recompute every head's v2 grades and spends for
    # the epoch from this reveal alone, and the paired NV from the window's
    # reveals; a rebuild from reveals reproduces them.
    if protocol_version >= 4:
        # Protocol v4 runs no frame detector (SEAT_MINIMAL_V4.md 2.3 item
        # 32): nothing is kept out of the frame, and the field is not written.
        del reveal["frame_excluded_coldkeys"]
    if protocol_version >= 2:
        reveal["protocol_version"] = int(protocol_version)
        fields = dict(v2_fields or {})
        reveal["shared_grades"] = list(fields.pop("shared_grades", []))
        for key in sorted(fields):
            reveal[key] = fields[key]

    # Called BEFORE set_weights, so a reveal that cannot be written (full
    # disk, a value JSON cannot encode) is a failed reveal, never an exception
    # that ends the epoch with no weights set (I6). Nothing partial is left.
    reveal_path = os.path.join(epoch_dir, "reveal.json")
    try:
        write_json_atomic(reveal_path, reveal)
    except (OSError, TypeError, ValueError) as e:
        logger.error("Epoch %s reveal could not be written (%s); weights are still set",
                     epoch_id, e)
        return False

    logger.info("Epoch %s revealed and verified: %s", epoch_id, expected)
    return True


def verify_epoch(epoch_dir: str) -> bool:
    """Independently verify a revealed epoch — can be run by anyone."""
    with open(os.path.join(epoch_dir, "commit.json")) as f:
        commitment = json.load(f)
    with open(os.path.join(epoch_dir, "reveal.json")) as f:
        reveal = json.load(f)

    actual = compute_commit_hash(reveal["questions"], commitment["grader_hash"])
    return actual == commitment["commit_hash"]
