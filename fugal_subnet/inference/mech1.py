"""Set this validator's mechanism-1 weights, once an epoch, without touching
mechanism 0.

`epoch_step` is the only entry point. The validator calls it when the
router's epoch has ended: after its weights are submitted and its state is
saved, or, when the router's epoch failed, in the wait before that epoch is
tried again (neurons/validator.py, `_inference_step`). It then:

1. reads the subnet's mechanism count and does nothing while it is 1, so the
   same release runs before and after the owner raises it;
2. does nothing if this hotkey's mechanism-1 weights were already submitted
   since the epoch's boundary block (a retried epoch, a restart, a second
   `--once`): the chain's own `LastUpdate` for mechanism 1 is the record, so
   there is no local state to lose;
3. asks the scorer for the epoch's weights (today: everything to the burn
   UID) and submits them the way the chain is configured, commit-reveal when
   the subnet has it enabled;
4. confirms the submission against the chain and reports what happened.

It never raises and makes one submission attempt. A failure is logged and the
next epoch tries again; mechanism 1's last revealed weights stay in force on
chain until then.

Why not `subtensor.set_weights(mechid=1)`: in bittensor 10.5.0 that method
decides whether to submit from `blocks_since_last_update(netuid, uid)`, which
reads mechanism 0's `LastUpdate`. Right after the router's weights are set
that is a few blocks, under the rate limit, so the method returns "failed"
without submitting anything (measured on a subtensor v493 local chain,
2026-11-22). The chain keeps `LastUpdate` and the rate limit per mechanism.
This module therefore reads mechanism 1's own `LastUpdate` and calls the
extrinsic functions `set_weights` itself calls.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass

from fugal_subnet.inference.scoring import InferenceEpoch, Scorer, burn_everything, weight_vector

logger = logging.getLogger(__name__)

INFERENCE_MECHID = 1
# Per-mechanism chain storage (Weights, Incentive, LastUpdate, the commit
# queues) is keyed by `netuid + mechid * 4096` (subtensor
# `GLOBAL_MAX_SUBNET_COUNT`; the SDK's `get_mechid_storage_index`).
# tests/test_inference_mech1.py holds this equal to the SDK's value.
STORAGE_INDEX_STRIDE = 4096
# The reveal round of a timelocked commit is computed from the chain's block
# time. Finney's, and the value `subtensor.set_weights` uses for mechanism 0.
BLOCK_TIME_S = 12.0

# What the step did. Only SET means weights were submitted this call.
SET = "set"
ALREADY_SET = "already_set"
SINGLE_MECHANISM = "single_mechanism"
DISABLED = "disabled"
RATE_LIMITED = "rate_limited"
PAST_DEADLINE = "past_deadline"
NOT_REGISTERED = "not_registered"
FAILED = "failed"


@dataclass(frozen=True)
class Outcome:
    status: str
    detail: str = ""
    epoch_index: int = -1
    mechanism_count: int = 0
    uids: tuple = ()
    weights: tuple = ()
    commit_reveal: bool | None = None
    block: int = -1

    @property
    def submitted(self) -> bool:
        return self.status == SET


def storage_index(netuid: int, mechid: int) -> int:
    return int(mechid) * STORAGE_INDEX_STRIDE + int(netuid)


def mechanism_count(subtensor, netuid: int) -> int:
    return int(subtensor.get_mechanism_count(netuid=netuid) or 1)


def last_update_block(subtensor, netuid: int, mechid: int, uid: int) -> int:
    """The block this UID last submitted weights for `mechid` (a commit on a
    commit-reveal subnet, a direct set otherwise), or 0 if it never has.

    The chain creates a mechanism's `LastUpdate` lazily: after the count is
    raised the vector is empty until the first submission, and it can be
    shorter than the UID table. Both read as "never".
    """
    value = subtensor.query_subtensor("LastUpdate", params=[storage_index(netuid, mechid)])
    value = getattr(value, "value", value)
    if not value or uid >= len(value):
        return 0
    return int(value[uid])


def submit(subtensor, wallet, netuid: int, uids: list[int], weights: list[float],
           *, commit_reveal: bool) -> tuple[bool, str]:
    """One submission of mechanism-1 weights, the way `subtensor.set_weights`
    submits mechanism 0's: a timelocked commit when the subnet has
    commit-reveal enabled, a direct set otherwise, waiting for finalization."""
    from bittensor.core.extrinsics.weights import (
        commit_timelocked_weights_extrinsic,
        set_weights_extrinsic,
    )
    from bittensor.core.settings import DEFAULT_PERIOD, version_as_int

    if commit_reveal:
        response = commit_timelocked_weights_extrinsic(
            subtensor=subtensor, wallet=wallet, netuid=netuid, mechid=INFERENCE_MECHID,
            uids=uids, weights=weights, block_time=BLOCK_TIME_S,
            version_key=version_as_int, period=DEFAULT_PERIOD,
            wait_for_inclusion=True, wait_for_finalization=True,
        )
    else:
        response = set_weights_extrinsic(
            subtensor=subtensor, wallet=wallet, netuid=netuid, mechid=INFERENCE_MECHID,
            uids=uids, weights=weights, version_key=version_as_int, period=DEFAULT_PERIOD,
            wait_for_inclusion=True, wait_for_finalization=True,
        )
    success, message = response
    return bool(success), str(message or "")


def epoch_step(subtensor, wallet, netuid: int, *, epoch_index: int, boundary_block: int,
               deadline_block: int, resolve_burn_uid, scorer: Scorer = burn_everything,
               enabled: bool | None = None, log_dir: str | None = None) -> Outcome:
    """Mechanism 1's weights for one validator epoch. Never raises.

    `boundary_block` is the epoch's first block and `deadline_block` the last
    block its weights may be submitted at (the router's own deadline).
    `resolve_burn_uid()` returns the burn UID exactly as the router resolved
    it for this epoch; it is only called once a submission is due.
    """
    try:
        outcome = _step(subtensor, wallet, netuid, epoch_index=epoch_index,
                        boundary_block=boundary_block, deadline_block=deadline_block,
                        resolve_burn_uid=resolve_burn_uid, scorer=scorer, enabled=enabled)
    except Exception as e:  # noqa: BLE001 - mechanism 1 must never cost the router's epoch
        outcome = Outcome(FAILED, f"{type(e).__name__}: {e}", epoch_index=epoch_index)
        _quietly(logger.warning, "Mechanism 1 weights not set this epoch", exc_info=True)
    _quietly(_report, outcome, log_dir)
    return outcome


def _quietly(report, *args, **kwargs) -> None:
    """Telemetry: a log line or file that cannot be written is not a reason
    for `epoch_step` to raise."""
    try:
        report(*args, **kwargs)
    except Exception:  # noqa: BLE001, S110 - telemetry only
        pass


def _step(subtensor, wallet, netuid, *, epoch_index, boundary_block, deadline_block,
          resolve_burn_uid, scorer, enabled) -> Outcome:
    if enabled is None:
        from fugal_subnet.config import INFERENCE_MECH1_ENABLED
        enabled = INFERENCE_MECH1_ENABLED
    if not enabled:
        return Outcome(DISABLED, "FUGAL_INFERENCE_MECH1=0", epoch_index=epoch_index)

    count = mechanism_count(subtensor, netuid)
    here = {"epoch_index": epoch_index, "mechanism_count": count}
    if count <= INFERENCE_MECHID:
        return Outcome(SINGLE_MECHANISM, "the subnet runs one mechanism", **here)

    current = int(subtensor.get_current_block())
    if current > int(deadline_block):
        return Outcome(PAST_DEADLINE, f"block {current} is past the epoch's weights deadline "
                                      f"{deadline_block}", block=current, **here)

    # By hotkey, every epoch: a UID trim renumbers the UIDs that survive it.
    uid = subtensor.get_uid_for_hotkey_on_subnet(wallet.hotkey.ss58_address, netuid)
    if uid is None:
        return Outcome(NOT_REGISTERED, "this hotkey has no UID on the subnet", block=current, **here)
    uid = int(uid)

    last = last_update_block(subtensor, netuid, INFERENCE_MECHID, uid)
    if last >= int(boundary_block):
        return Outcome(ALREADY_SET, f"submitted at block {last}, in this epoch "
                                    f"(boundary {boundary_block})", block=last, **here)
    limit = int(subtensor.weights_rate_limit(netuid) or 0)
    if last and current - last < limit:
        return Outcome(RATE_LIMITED, f"{current - last} blocks since this UID's last mechanism-1 "
                                     f"submission, limit {limit}; the chain would refuse it",
                       block=current, **here)

    burn_uid = int(resolve_burn_uid())
    epoch = InferenceEpoch(netuid=int(netuid), epoch_index=int(epoch_index),
                         boundary_block=int(boundary_block), burn_uid=burn_uid)
    try:
        uids, weights = weight_vector(scorer(epoch), burn_uid)
    except Exception as e:  # noqa: BLE001 - a scorer that fails pays nobody
        _quietly(logger.error, "The inference scorer failed (%s: %s); mechanism 1 burns "
                               "this epoch", type(e).__name__, e)
        uids, weights = weight_vector(burn_everything(epoch), burn_uid)

    commit_reveal = bool(subtensor.commit_reveal_enabled(netuid=netuid))
    sent = {"uids": tuple(uids), "weights": tuple(weights), "commit_reveal": commit_reveal}
    success, message = submit(subtensor, wallet, netuid, uids, weights, commit_reveal=commit_reveal)
    if not success:
        # A dropped connection can lose the answer to a submission that
        # landed. The chain is the record either way.
        landed = last_update_block(subtensor, netuid, INFERENCE_MECHID, uid)
        if landed >= current:
            return Outcome(SET, f"the submission reported '{message}' but is on chain at "
                                f"block {landed}", block=landed, **sent, **here)
        return Outcome(FAILED, message or "the submission returned no message", block=current,
                       **sent, **here)
    landed = last_update_block(subtensor, netuid, INFERENCE_MECHID, uid)
    if landed < current:
        return Outcome(FAILED, f"the submission reported success but mechanism 1's LastUpdate "
                               f"for UID {uid} is block {landed}, before it was sent "
                               f"(block {current})", block=current, **sent, **here)
    return Outcome(SET, ("commit recorded; the weights apply at the reveal" if commit_reveal
                         else "weights set"), block=landed, **sent, **here)


def _report(outcome: Outcome, log_dir: str | None) -> None:
    """One log line, and one JSONL line next to the epoch log for the epochs
    where something was sent or went wrong."""
    if outcome.status in (SINGLE_MECHANISM, DISABLED):
        logger.debug("Mechanism 1: nothing to do (%s)", outcome.detail)
        return
    if outcome.status == SET:
        logger.info("Mechanism 1 weights set: %s -> %s (%s)", list(outcome.uids),
                    [round(w, 6) for w in outcome.weights], outcome.detail)
    elif outcome.status == ALREADY_SET:
        logger.info("Mechanism 1 weights already set this epoch: %s", outcome.detail)
    else:
        logger.warning("Mechanism 1 weights NOT set (%s): %s", outcome.status, outcome.detail)
    try:
        if log_dir is None:
            from fugal_subnet.epoch_logger import EPOCH_LOG_DIR
            log_dir = EPOCH_LOG_DIR
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, "inference.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp": time.time(), **asdict(outcome)}) + "\n")
    except Exception as e:  # noqa: BLE001 - telemetry only
        logger.debug("Could not write the inference log: %s", e)
