"""Set this validator's mechanism-1 weights, once an epoch, without touching
mechanism 0.

`epoch_step` is the only entry point. The validator calls it when the
router's epoch has ended: after its weights are submitted and its state is
saved, or, when the router's epoch failed, in the wait before that epoch is
tried again; and, while an answer was "not yet" (`Outcome.retry`), again from
its wait for the next epoch every few blocks (neurons/validator.py,
`_inference_step`). It then:

1. reads the subnet's mechanism count and does nothing while it is 1, so the
   same release runs before and after the owner raises it;
2. does nothing if this hotkey's mechanism-1 weights were already submitted
   since the epoch's boundary block (a retried epoch, a restart, a second
   `--once`): the chain's own `LastUpdate` for mechanism 1 is the record, so
   there is no local state to lose;
3. asks the scorer for the epoch's weights and submits them the way the
   chain is configured, commit-reveal when the subnet has it enabled. Which
   scorer is a pure function of the epoch's block and the release's data
   (`activation.select`): everything to the burn UID before the activation
   block (v0.10.0 schedules payment at block 9,628,200), the signed ledger
   from it. The ledger scorer may answer "not yet" (`PENDING`, `DEFERRED`):
   nothing is submitted, and the next call asks again;
4. confirms the submission against the chain and reports what happened.

It never raises and makes one submission attempt. A failure is logged and the
next call tries again; mechanism 1's last revealed weights stay in force on
chain until a submission lands.

The whole step has one time budget (`STEP_BUDGET_S`): the chain reads, the
ledger's fetch and the submission's wait run in a worker thread, and past the
budget the call answers PENDING and returns. A step left running submits
nothing once its budget is spent, and no second step starts beside it. No
step starts later than `START_GUARD_BLOCKS` before the epoch's deadline, so a
step that takes its whole budget still ends before the router's next epoch.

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
import threading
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
# What an integer vector sums to (the ledger scorer's; `submit_u16`).
U16_WEIGHT_TOTAL = 65535
# The timelocked commit format the chain reads (the SDK's default).
COMMIT_REVEAL_VERSION = 4
# One call's time budget, everything included, and the blocks before the
# epoch's deadline after which no step starts: a step started at the guard and
# taking its whole budget ends by the deadline, five blocks before the router's
# next epoch (neurons/validator._weights_deadline).
STEP_BUDGET_S = 90.0
START_GUARD_BLOCKS = 8

# What the step did. Only SET means weights were submitted this call.
SET = "set"
ALREADY_SET = "already_set"
SINGLE_MECHANISM = "single_mechanism"
DISABLED = "disabled"
RATE_LIMITED = "rate_limited"
PAST_DEADLINE = "past_deadline"
NOT_REGISTERED = "not_registered"
FAILED = "failed"
# The ledger scorer's two "not yet" answers (ledger_scorer.decide): nothing
# was submitted, and nothing is until a later call gets a vector.
PENDING = "pending"
DEFERRED = "deferred"
# The outcomes after which a later call in the same epoch may still submit:
# the validator asks again from its wait (`Outcome.retry`).
ASK_AGAIN = frozenset({PENDING, DEFERRED, FAILED, RATE_LIMITED})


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
    burn_uid: int = -1

    @property
    def submitted(self) -> bool:
        return self.status == SET

    @property
    def retry(self) -> bool:
        """Nothing is on chain for this epoch yet and a later call may still
        put it there (before the deadline's guard, which then answers
        PAST_DEADLINE)."""
        return self.status in ASK_AGAIN

# A step that overran its budget and is still running: no second one starts
# beside it (`_bounded`).
_left_running: threading.Thread | None = None
_left_running_lock = threading.Lock()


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


def submit_u16(subtensor, wallet, netuid: int, uids: list[int], weights: list[int],
               *, commit_reveal: bool) -> tuple[bool, str]:
    """One submission of an INTEGER vector, handed to the chain as it is.

    The SDK's weight functions (`submit` above) take fractions: they cast to
    float32, scale the largest weight to 65535, round, and drop what rounds
    to zero. A vector computed in integers must not pass through that, so
    this builds the two calls those functions build (`set_mechanism_weights`,
    or the timelocked commit of the same vector) from the integers
    themselves, signed and sent the same way.
    """
    from bittensor.core.extrinsics.pallets import SubtensorModule
    from bittensor.core.settings import DEFAULT_MEV_PROTECTION, DEFAULT_PERIOD, version_as_int
    from bittensor.core.types import ExtrinsicResponse

    uids, weights = list(uids), list(weights)
    if not uids or len(uids) != len(weights) or len(set(uids)) != len(uids) \
            or any(type(u) is not int or not 0 <= u <= U16_WEIGHT_TOTAL for u in uids) \
            or any(type(w) is not int or not 1 <= w <= U16_WEIGHT_TOTAL for w in weights):
        raise ValueError("an integer weight vector is distinct UIDs and weights of 1..65535")
    unlocked = ExtrinsicResponse.unlock_wallet(wallet, False, "hotkey")
    if not unlocked.success:
        return False, str(unlocked.message or "the hotkey could not be unlocked")
    if commit_reveal:
        from bittensor_drand import get_encrypted_commit_v2

        current = subtensor.get_current_block()
        hyperparameters = subtensor.get_subnet_hyperparameters(netuid, block=current)
        schedule = subtensor.get_epoch_schedule_state(netuid, block=current)
        commit, reveal_round = get_encrypted_commit_v2(
            uids=uids, weights=weights, version_key=version_as_int,
            last_epoch_block=schedule.last_epoch_block,
            pending_epoch_at=schedule.pending_epoch_at,
            subnet_epoch_index=schedule.subnet_epoch_index, tempo=schedule.tempo,
            blocks_since_last_step=schedule.blocks_since_last_step,
            current_block=schedule.current_block,
            subnet_reveal_period_epochs=hyperparameters.commit_reveal_period,
            block_time=BLOCK_TIME_S, hotkey=wallet.hotkey.public_key,
        )
        call = SubtensorModule(subtensor).commit_timelocked_mechanism_weights(
            netuid=netuid, mecid=INFERENCE_MECHID, commit=commit, reveal_round=reveal_round,
            commit_reveal_version=COMMIT_REVEAL_VERSION)
    else:
        call = SubtensorModule(subtensor).set_mechanism_weights(
            netuid=netuid, mecid=INFERENCE_MECHID, dests=uids, weights=weights,
            version_key=version_as_int)
    if DEFAULT_MEV_PROTECTION:
        from bittensor.core.extrinsics.mev_shield import submit_encrypted_extrinsic

        response = submit_encrypted_extrinsic(
            subtensor=subtensor, wallet=wallet, call=call, sign_with="hotkey",
            period=DEFAULT_PERIOD, raise_error=False, wait_for_inclusion=True,
            wait_for_finalization=True, wait_for_revealed_execution=True)
    else:
        response = subtensor.sign_and_send_extrinsic(
            call=call, wallet=wallet, wait_for_inclusion=True, wait_for_finalization=True,
            use_nonce=True, period=DEFAULT_PERIOD, sign_with="hotkey", nonce_key="hotkey",
            raise_error=False)
    success, message = response
    return bool(success), str(message or "")


def epoch_step(subtensor, wallet, netuid: int, *, epoch_index: int, boundary_block: int,
               deadline_block: int, resolve_burn_uid, scorer: Scorer | None = None,
               enabled: bool | None = None, log_dir: str | None = None,
               schedule_view=None, budget_s: float | None = None) -> Outcome:
    """Mechanism 1's weights for one validator epoch. Never raises, and
    returns within `budget_s` (None: `STEP_BUDGET_S`).

    `boundary_block` is the epoch's first block and `deadline_block` the last
    block its weights may be submitted at (the router's own deadline).
    `resolve_burn_uid()` returns the burn UID exactly as the router resolved
    it for this epoch; it is only called once a submission is due. `scorer`
    None is the one the epoch's block selects (`activation.select`: burn
    everything, or the signed ledger). `schedule_view` is the validator's
    protocol schedule (None while the schedule is off), which may set the
    blocks a release leaves None.
    """
    try:
        budget = float(STEP_BUDGET_S if budget_s is None else budget_s)
        give_up_at = time.monotonic() + budget
        outcome = _bounded(
            lambda: _step(subtensor, wallet, netuid, epoch_index=epoch_index,
                          boundary_block=boundary_block, deadline_block=deadline_block,
                          resolve_burn_uid=resolve_burn_uid, scorer=scorer, enabled=enabled,
                          schedule_view=schedule_view, give_up_at=give_up_at),
            budget, epoch_index)
    except Exception as e:  # noqa: BLE001 - mechanism 1 must never cost the router's epoch
        outcome = Outcome(FAILED, f"{type(e).__name__}: {e}", epoch_index=epoch_index)
        _quietly(logger.warning, "Mechanism 1 weights not set this epoch", exc_info=True)
    _quietly(_report, outcome, log_dir)
    return outcome


def _bounded(run, budget: float, epoch_index: int) -> Outcome:
    """`run()` in a worker thread, waited for at most `budget` seconds.

    Past the budget the worker is left to finish on its own (a thread cannot
    be stopped from outside; `_step` itself refuses to submit once its budget
    is spent) and this answers PENDING. While a worker left this way is still
    running, no new one starts: the call answers PENDING at once.
    """
    global _left_running
    with _left_running_lock:
        if _left_running is not None and _left_running.is_alive():
            return Outcome(PENDING, "the previous step is still running past its time budget",
                           epoch_index=epoch_index)
        _left_running = None
    box: dict = {}

    def work():
        try:
            box["outcome"] = run()
        except BaseException as e:  # noqa: BLE001 - handed to the caller below
            box["error"] = e

    worker = threading.Thread(target=work, name="mechanism-1-step", daemon=True)
    worker.start()
    worker.join(budget)
    if worker.is_alive():
        with _left_running_lock:
            _left_running = worker
        return Outcome(PENDING, f"the step did not finish inside its {budget:g}-second time "
                                "budget; it submits nothing late, and a later call asks again",
                       epoch_index=epoch_index)
    if "error" in box:
        raise box["error"]
    return box["outcome"]


def _quietly(report, *args, **kwargs) -> None:
    """Telemetry: a log line or file that cannot be written is not a reason
    for `epoch_step` to raise."""
    try:
        report(*args, **kwargs)
    except Exception:  # noqa: BLE001, S110 - telemetry only
        pass


def _step(subtensor, wallet, netuid, *, epoch_index, boundary_block, deadline_block,
          resolve_burn_uid, scorer, enabled, schedule_view=None, give_up_at=None) -> Outcome:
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
    if current > int(deadline_block) - START_GUARD_BLOCKS:
        return Outcome(PAST_DEADLINE, f"block {current} is within {START_GUARD_BLOCKS} blocks of "
                                      f"the epoch's weights deadline {deadline_block}: a step "
                                      "started now could outlast its time budget into the "
                                      "router's next epoch", block=current, **here)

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
    here["burn_uid"] = burn_uid
    epoch = InferenceEpoch(netuid=int(netuid), epoch_index=int(epoch_index),
                         boundary_block=int(boundary_block), burn_uid=burn_uid)
    note, send = "", submit
    selection = _selection(subtensor, epoch, schedule_view) if scorer is None else None
    if selection is not None and selection.ledger:
        wait, uids, weights, note = _ledger_vector(subtensor, epoch, current, deadline_block,
                                                   selection)
        if wait is not None:
            return Outcome(wait, note, block=current, **here)
        send = submit_u16
    else:
        if selection is not None:
            note = f"burn-only ({selection.reason})"
        try:
            uids, weights = weight_vector((scorer or burn_everything)(epoch), burn_uid)
        except Exception as e:  # noqa: BLE001 - a scorer that fails pays nobody
            _quietly(logger.error, "The inference scorer failed (%s: %s); mechanism 1 burns "
                                   "this epoch", type(e).__name__, e)
            uids, weights = weight_vector(burn_everything(epoch), burn_uid)

    commit_reveal = bool(subtensor.commit_reveal_enabled(netuid=netuid))
    if give_up_at is not None and time.monotonic() > give_up_at:
        # The caller has already answered "pending" for this call: a
        # submission now would land after it, possibly in the next epoch.
        return Outcome(PENDING, "the step's time budget ran out before the submission; nothing "
                                "was sent", block=current, **here)
    sent = {"uids": tuple(uids), "weights": tuple(weights), "commit_reveal": commit_reveal}
    success, message = send(subtensor, wallet, netuid, uids, weights, commit_reveal=commit_reveal)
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
                         else "weights set") + (f"; {note}" if note else ""),
                   block=landed, **sent, **here)


_REPORTED: set[str] = set()


def _selection(subtensor, epoch: InferenceEpoch, schedule_view):
    """The epoch's scorer (`activation.select`) from the release's data for
    this chain and the schedule's view. Never raises: whatever fails is
    burn-only. A local value finney ignores is logged once per process."""
    from fugal_subnet.inference import activation

    try:
        from fugal_subnet import config
        from fugal_subnet.benchmarks import slicer
        from fugal_subnet.inference import ledger_scorer

        data = activation.shipped(ledger_scorer._genesis_hash(subtensor))
        for name in data.ignored:
            if name not in _REPORTED:
                _REPORTED.add(name)
                _quietly(logger.warning, "Mechanism 1: %s is ignored on finney, where the "
                                         "release decides when the ledger scorer is on", name)
        if data.receipts_on_block is not None:
            from fugal_subnet.inference import attested

            for problem in attested.readiness():
                if problem not in _REPORTED:
                    _REPORTED.add(problem)
                    _quietly(logger.error, "Mechanism 1: this release checks relay receipts "
                                           "from block %s and this validator cannot verify a "
                                           "relay attestation: %s. Fix it before the block, "
                                           "or every miner's pay burns on this validator.",
                             data.receipts_on_block, problem)
        return activation.select(epoch_index=epoch.epoch_index,
                                 boundary_block=epoch.boundary_block,
                                 blocks_per_epoch=slicer.blocks_per_epoch(config.EPOCH_INTERVAL),
                                 data=data, view=schedule_view)
    except Exception as e:  # noqa: BLE001 - a selection that fails pays nobody
        return activation.Selection(activation.BURN, "selection_error",
                                    f"{type(e).__name__}: {e}")


def _ledger_vector(subtensor, epoch: InferenceEpoch, current: int, deadline_block: int,
                   selection):
    """(PENDING or DEFERRED or None, uids, weights, note) from the ledger
    scorer, on the store and keys `selection` names. A vector is integers
    that sum to 65535 (ledger_scorer.weights): the float `weight_vector` is
    not on this path. Whatever fails, burns."""
    try:
        from fugal_subnet.inference import ledger_scorer

        decision = ledger_scorer.decide(subtensor, epoch, current_block=current,
                                        deadline_block=deadline_block,
                                        base_url=selection.base_url, keys=selection.key_bytes(),
                                        key_accepts=selection.accepts,
                                        base_urls=getattr(selection, "base_urls", None) or None,
                                        receipts=bool(getattr(selection, "receipts", False)),
                                        receipts_on_block=getattr(selection,
                                                                  "receipts_on_block", None))
        if decision.wait:
            wait = PENDING if decision.status == ledger_scorer.PENDING else DEFERRED
            return wait, [], [], decision.detail
        uids, weights = list(decision.uids), list(decision.weights)
        if not uids or len(uids) != len(weights) or sum(weights) != U16_WEIGHT_TOTAL \
                or any(type(w) is not int or w < 1 for w in weights):
            raise ValueError("the ledger scorer's vector is not integers summing to 65535")
        return None, uids, weights, decision.detail
    except Exception as e:  # noqa: BLE001 - a scorer that fails pays nobody
        _quietly(logger.error, "The ledger scorer failed (%s: %s); mechanism 1 burns this "
                               "epoch", type(e).__name__, e)
        return (None, [int(epoch.burn_uid)], [U16_WEIGHT_TOTAL],
                f"all-burn (the ledger scorer failed: {type(e).__name__})")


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
    elif outcome.status in (PENDING, DEFERRED):
        logger.info("Mechanism 1 weights not set yet (%s): %s", outcome.status, outcome.detail)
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
