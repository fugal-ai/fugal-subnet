"""Protocol v5.1's switch (and v5.2's): which epochs their rules apply to.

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

Protocol v5.2 (v0.13.0; the owner's decisions of 2026-12-04) is switched by
its own block (config.v5_2_block: FINNEY_V5_2_BLOCK on finney,
FUGAL_V5_2_BLOCK on any other chain; never without a v5.1.1 block, and at or
after it). The same two functions answer for it: `first_epoch(v52_block)` is
R, the first v5.2 epoch, and `active(epoch, v52_block)` says whether an epoch
is under v5.2 on the clock the rule names. Four clocks key the v5.2 rules:

    the record's epoch   the epoch a call was made in (the timeout rule,
                         call_outcome: a failed call that did not time out
                         is no vote; a timed-out vote counts only when at
                         least half the coldkeys that called that entry that
                         epoch timed out on it)
    the deciding epoch   the epoch whose seat and weights are decided: the
                         bar and its change, "bar ready", pay only through a
                         seat proven against the bar (an empty or unpaid seat
                         burns), the same-picks alias, and the clean window
                         (from R the window and the menu step read no record
                         of an epoch before R)
    the menu epoch       the epoch a menu is in force for: the re-seed (R's
                         menu is the pinned v5.2 seed, with no joins
                         admitted for R) and the root's menu rules (who is
                         answering, the join gate, the timed-out runs the
                         cost inputs count, the rule prices)
    the pool's epoch     the epoch whose calls are made and graded on the
                         pool (a spec's own epoch, not the epoch that
                         publishes it): the v5.2 pool version and its
                         instruction wording from R

Before R every epoch, on every clock, replays as v5.1.1 published it.

Determinism: integers only; no clock, no environment read here.
"""
from __future__ import annotations

from fugal_subnet.benchmarks.slicer import blocks_per_epoch
from fugal_subnet.config import EPOCH_INTERVAL

BLOCKS_PER_EPOCH = blocks_per_epoch(EPOCH_INTERVAL)


def first_epoch(v51_block: int | None, *, name: str = "v5.1") -> int | None:
    """The first epoch the switch applies to (the epoch whose boundary is
    `v51_block`), or None while it is off. One function for every v5 switch
    keyed this way (v5.1, v5.1.1, v5.2); `name` only words the refusal."""
    if v51_block is None:
        return None
    if type(v51_block) is not int or v51_block < 0:
        raise ValueError(f"the {name} block must be a non-negative int, got {v51_block!r}")
    if v51_block % BLOCKS_PER_EPOCH:
        raise ValueError(f"the {name} block {v51_block} is not an epoch boundary "
                         f"(every {BLOCKS_PER_EPOCH} blocks)")
    return v51_block // BLOCKS_PER_EPOCH


def active(epoch: int, v51_block: int | None, *, name: str = "v5.1") -> bool:
    """Whether epoch `epoch` (on the clock the caller's rule states) is under
    the switch whose block is `v51_block`."""
    first = first_epoch(v51_block, name=name)
    return first is not None and int(epoch) >= first
