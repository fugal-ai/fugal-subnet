"""What mechanism 1 pays: today, nothing. Everything burns.

A scorer is a callable `scorer(epoch) -> {uid: weight}`. Each weight is the
fraction of the mechanism's miner emission that UID earned this epoch. The
fractions need not sum to 1: `weight_vector` gives what is left to the burn
UID, so emission nobody earned is burned, never spread over whoever did earn
something. `burn_everything` is the scorer until inference scoring exists.

Pure functions, no chain and no I/O, so a scorer is tested on its own.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class InferenceEpoch:
    """What a scorer is given. `burn_uid` is the subnet owner's UID at the
    epoch's boundary block, resolved the way the router resolves it."""

    netuid: int
    epoch_index: int
    boundary_block: int
    burn_uid: int


Scorer = Callable[[InferenceEpoch], Mapping[int, float]]


def burn_everything(epoch: InferenceEpoch) -> dict[int, float]:
    """No inference score exists yet: the whole of mechanism 1 burns."""
    return {int(epoch.burn_uid): 1.0}


def weight_vector(scores: Mapping[int, float], burn_uid: int) -> tuple[list[int], list[float]]:
    """A scorer's output as the (uids, weights) to submit: sums to 1, sorted
    by UID, and whatever was not earned goes to `burn_uid`.

    Raises ValueError on anything that is not a fraction of emission (a
    negative, NaN or infinite weight, a negative UID). The caller burns the
    whole mechanism rather than submit a vector it cannot stand behind. A
    total above 1 is scaled down pro rata and nothing burns.
    """
    burn_uid = int(burn_uid)
    if burn_uid < 0:
        raise ValueError(f"burn UID {burn_uid} is not a UID")
    earned: dict[int, float] = {}
    for uid, weight in scores.items():
        if isinstance(uid, bool) or int(uid) != uid or int(uid) < 0:
            raise ValueError(f"{uid!r} is not a UID")
        weight = float(weight)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"UID {uid}: {weight!r} is not a share of emission")
        if weight > 0.0:
            earned[int(uid)] = earned.get(int(uid), 0.0) + weight
    total = math.fsum(earned.values())
    if total > 1.0:
        earned = {uid: weight / total for uid, weight in earned.items()}
        total = 1.0
    unearned = 1.0 - total
    if unearned > 0.0:
        earned[burn_uid] = earned.get(burn_uid, 0.0) + unearned
    if not earned:
        earned = {burn_uid: 1.0}
    uids = sorted(earned)
    return uids, [earned[uid] for uid in uids]
