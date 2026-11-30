"""Protocol v5.1's switch: which epochs the v5.1 rules apply to.

v5.1 (v0.11.0; the owner's decisions of 2026-11-29 are listed in
docs/decisions/OWNER_DECISIONS.md) changes v5 from one block
(config.v5_1_block: FINNEY_V5_1_BLOCK on finney, FUGAL_V5_1_BLOCK on any
other chain). Before that block every v5 epoch replays as published, so a
node rebuilding its state from the root's reveals (v5_epoch.rebuild) gets
the same seat, book and records as it did then.

Two clocks key the rules, and every v5.1 rule names which one it reads:

    the deciding epoch   the epoch whose seat is being decided (seat rules:
                         the seat follows the file, the fast upgrade and its
                         fallback, N_MIN, the tie key)
    the record's epoch   the epoch a vote was cast in (vote rules: the cost
                         of a vote, the plausibility check, the all-failed
                         cell, the Ethics_justice gold)

A vote cast before the block keeps v5's reading unless a v5.1 rule says how
an earlier record is read from the block on (for example a billed $0 vote
from before the block is dropped from the window, as the cost rule states).

Determinism: integers only; no clock, no environment read here.
"""
from __future__ import annotations

from fugal_subnet.benchmarks.slicer import blocks_per_epoch
from fugal_subnet.config import EPOCH_INTERVAL

BLOCKS_PER_EPOCH = blocks_per_epoch(EPOCH_INTERVAL)


def first_epoch(v51_block: int | None) -> int | None:
    """The first epoch v5.1 applies to (the epoch whose boundary is
    `v51_block`), or None while v5.1 is off."""
    if v51_block is None:
        return None
    if type(v51_block) is not int or v51_block < 0:
        raise ValueError(f"the v5.1 block must be a non-negative int, got {v51_block!r}")
    if v51_block % BLOCKS_PER_EPOCH:
        raise ValueError(f"the v5.1 block {v51_block} is not an epoch boundary "
                         f"(every {BLOCKS_PER_EPOCH} blocks)")
    return v51_block // BLOCKS_PER_EPOCH


def active(epoch: int, v51_block: int | None) -> bool:
    """Whether epoch `epoch` (a deciding epoch or a record's epoch, as the
    caller's rule states) is under v5.1."""
    first = first_epoch(v51_block)
    return first is not None and int(epoch) >= first
