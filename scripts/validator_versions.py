#!/usr/bin/env python3
"""Which release each validator of a Fugal subnet runs. Read-only.

From v0.12.2 every non-root validator writes a version note into its
on-chain commitment at startup (fugal_subnet/validator_note.py):

    fugal-validator:0.12.2;auto=1      (auto=1: run by the auto-updater)

This prints, for every UID with a validator permit, its stake, its note (or
"no note: older than 0.12.2"), and how many blocks ago it last set weights.
A validator whose commitment is something else says what it is: the root's,
and a validator that publishes its own reveals, hold a reveal pointer there,
and never write a note.

    uv run python scripts/validator_versions.py                 # finney, netuid 70
    uv run python scripts/validator_versions.py --network test --netuid 552

It reads the chain at its head and writes nothing: no wallet, no key.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def describe(data: str) -> str:
    """What a validator's commitment says, in a few words."""
    from fugal_subnet.commitments import is_head_hash
    from fugal_subnet.reveal_sync import parse_commitment
    from fugal_subnet.validator_note import parse_note

    note = parse_note(data)
    if note is not None:
        version, auto = note
        return f"{version} ({'auto-updater' if auto else 'manual'})"
    if not data:
        return "no note: older than 0.12.2"
    got = parse_commitment(data)
    if got is not None:
        return f"reveal pointer {got[0]} (root, or publishes its own reveals)"
    if is_head_hash(data):
        return f"head commitment {data[:12]}... (no note: older than 0.12.2)"
    return f"other commitment {data[:24]!r} (no note)"


def rows(metagraph, commitments: dict, current_block: int) -> list[dict]:
    """One row per UID with a validator permit, highest stake first."""
    out = []
    n = len(metagraph.hotkeys)
    for uid in range(n):
        try:
            if not bool(metagraph.validator_permit[uid]):
                continue
        except (AttributeError, IndexError):
            continue
        hotkey = str(metagraph.hotkeys[uid])
        try:
            stake = float(metagraph.S[uid])
        except (AttributeError, IndexError, TypeError, ValueError):
            stake = float("nan")
        try:
            last = int(metagraph.last_update[uid])
            age = int(current_block) - last if last > 0 else None
        except (AttributeError, IndexError, TypeError, ValueError):
            age = None
        data, _block = commitments.get(hotkey, ("", 0))
        out.append({"uid": uid, "hotkey": hotkey, "stake": stake, "note": describe(str(data)),
                    "weights_age": age})
    out.sort(key=lambda r: (-(r["stake"] if r["stake"] == r["stake"] else -1.0), r["uid"]))
    return out


def render(table: list[dict], block_seconds: float = 12.0) -> str:
    lines = [f"{'uid':>4}  {'hotkey':<14}  {'stake':>14}  {'weights set':>20}  version note"]
    for r in table:
        if r["weights_age"] is None:
            age = "never"
        else:
            age = f"{r['weights_age']} blk (~{r['weights_age'] * block_seconds / 60:.0f} min)"
        lines.append(f"{r['uid']:>4}  {r['hotkey'][:12] + '..':<14}  {r['stake']:>14,.1f}  "
                     f"{age:>20}  {r['note']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--network", default=os.getenv("FUGAL_NETWORK", "finney"))
    ap.add_argument("--netuid", type=int, default=int(os.getenv("FUGAL_NETUID", "70")))
    args = ap.parse_args(argv)

    import bittensor as bt

    from fugal_subnet.benchmarks.slicer import BLOCK_TIME_S
    from fugal_subnet.commitments import get_commitments_with_blocks

    subtensor = bt.Subtensor(network=args.network)
    block = int(subtensor.get_current_block())
    metagraph = subtensor.metagraph(args.netuid)
    commitments = get_commitments_with_blocks(subtensor, args.netuid)
    table = rows(metagraph, commitments, block)
    print(f"{args.network} netuid {args.netuid} at block {block}: "
          f"{len(table)} validator(s) with a permit")
    print(render(table, float(BLOCK_TIME_S)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
