#!/usr/bin/env python3
"""Watch a live Fugal subnet and assert it is actually working.

Runs against any real network. Every line is a pass/fail assertion rather than
a log entry, because the failure mode this project keeps hitting is a component
that reports success while doing nothing: an axon served at an unreachable
address, a set_weights that returned Success against a chain that stored
nothing, a subnet that was never activated. Each of those looked healthy.

    python scripts/watch_subnet.py --network test --netuid 552 --epochs 3 \
        --reveals validator1=/path/results/epochs,validator2=/path2/results/epochs

What it checks, per epoch:

  chain      the subnet is active, blocks advance, the epoch index advances
  miners     each has a routable axon on chain, and a head commitment made at
             or before the boundary block (a later one is unscoreable by design)
  validators each holds a permit, and its weights actually reached the chain —
             read back commit-reveal-aware, since on those subnets an immediate
             read correctly finds nothing
  agreement  every validator's published reveal for the epoch agrees, compared
             through fugal_subnet.consensus, which is the same audit anyone
             outside the subnet can run on the published artifacts, and the
             reveals are identical apart from `environment` and `v2_sync` (v2's shared
             grades and seat included)
  reserve    with --reserve-warn-days N (v0.15.0): every weighted exam family of the
             current epoch's pool era has at least N days of unpublished questions
             left, at the mean spec size of the last 20 reveals (exam_v5.
             reserve_days_remaining over the pool, less every question a reveal's
             spec in --reserve-reveals named); checked once, before the epochs
  protocol   with an activation block (--v2-activation-block, default
             FUGAL_V2_ACTIVATION_BLOCK), each reveal says protocol_version 1
             before it and 2 from it, and the v2 seat event is printed

An epoch is judged only once it is --settle-blocks old (340 by default), because
a healthy validator sets weights late: after collection at boundary +
FUGAL_COLLECT_FRACTION x epoch (180 on a 360-block epoch), and after up to its
1800 s (150-block) post-collection budget verifying and scoring, so as late as
~boundary + 330. Judging earlier reports "did not set weights this epoch" for a
validator that has not got there yet; measured on finney/70, 2026-11-07, at
30 blocks in, validators that set weights at +194 and +237 were failed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class Report:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.lines: list[str] = []

    def check(self, ok: bool, label: str, detail: str = "") -> bool:
        tag = "PASS" if ok else "FAIL"
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        line = f"  [{tag}] {label}" + (f" — {detail}" if detail else "")
        print(line, flush=True)
        self.lines.append(line)
        return ok

    def summary(self) -> int:
        print(f"\n{'=' * 78}\n{self.passed} passed, {self.failed} failed\n{'=' * 78}")
        return 1 if self.failed else 0


def load_reveal(root: str, epoch_id: str) -> dict | None:
    path = os.path.join(root, epoch_id, "reveal.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def reveal_score(value) -> float:
    """A uid's score as a validator publishes it.

    The validator writes one dict per uid (accuracy, quality, thrift, ...,
    `score`: neurons/validator.py, the REVEAL step). This read it as a bare
    number, which no validator has published, and died with a TypeError on the
    first reveal that scored a miner (testnet 552, e00023374, 2026-11-10: the
    first v2 epoch). A bare number is still accepted.
    """
    if isinstance(value, dict):
        return float(value.get("score", 0.0))
    return float(value)


def spec_questions_in_reveals(root: str) -> tuple[set[str], list[int]]:
    """(every question a v5 reveal under `root` published in its exam spec, the spec sizes
    of those reveals in epoch order). What an exam draw may no longer take."""
    from fugal_subnet.v5_epoch import SPEC_KEY

    used: set[str] = set()
    sizes: list[tuple[str, int]] = []
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else ():
        doc = load_reveal(root, name)
        spec = ((doc or {}).get(SPEC_KEY) or {}).get("spec") or {}
        qs = [str(q) for q in spec.get("questions") or ()]
        if qs:
            used.update(qs)
            sizes.append((name, len(qs)))
    return used, [n for _e, n in sorted(sizes)]


def check_reserve(report, by_dataset: dict, weights: dict, used, spec_sizes,
                  warn_days: float) -> list:
    """FAIL for each weighted exam family with fewer than `warn_days` days of questions
    left (exam_v5.reserve_days_remaining at the mean of the last 20 `spec_sizes`), one
    PASS line otherwise. Returns the families below the threshold."""
    from fugal_subnet import exam_v5

    rep = exam_v5.reserve_days_remaining(by_dataset, used, weights,
                                         spec_sizes=list(spec_sizes)[-20:])
    low = sorted((r["days_left"], ds) for ds, r in rep.items() if r["days_left"] < warn_days)
    for days, ds in low:
        report.check(False, f"exam reserve: {ds}",
                     f"{days:.1f} days left ({rep[ds]['remaining']} of {rep[ds]['total']}), "
                     f"under {warn_days:g}")
    if not low:
        report.check(True, "exam reserve", f"every family has at least {warn_days:g} days")
    return [ds for _d, ds in low]


def _reserve_era(genesis: str | None, epoch: int):
    """(exam part by family, weights) of epoch `epoch`'s pool era on this chain: the pool
    loaded and verified as a validator loads it (loader.load_pool, and the v5.4 pool's
    added questions with a v5.4 block)."""
    from fugal_subnet import config
    from fugal_subnet.benchmarks import arena_sets
    from fugal_subnet.benchmarks.loader import load_pool, load_pool_v5_4_added

    v51 = config.v5_1_block(genesis)
    v52 = config.v5_2_block(genesis) if v51 is not None else None
    v53 = config.v5_3_block(genesis) if v52 is not None else None
    v54 = config.v5_4_block(genesis) if v53 is not None else None
    pool = load_pool(5, v52_block=v52)
    added, excluded = load_pool_v5_4_added(pool) if v54 is not None else (None, ())
    eras = arena_sets.EraPools(pool, v51, v52, v54_block=v54, added_v5_4=added,
                               excluded_v5_4=excluded)
    weights, _subs = eras.weights(epoch)
    return eras.view(epoch)[2], weights


def ready_to_judge(block: int, bpe: int, settle_blocks: int) -> bool:
    """True once the current epoch is old enough that its weights are set."""
    return block % bpe >= max(0, min(settle_blocks, bpe - 1))


def check_reveals(report, epoch_id, boundary_block, validator_hotkeys, hk_to_uid,
                  reveal_roots, activation_block=None) -> None:
    """Agreement, and the protocol version, from the validators' published reveals."""
    from fugal_subnet.consensus import ValidatorReport, compute_consensus
    from fugal_subnet.v2_sync import comparable_reveal, nonzero_weights

    expected_version = (2 if activation_block is not None and boundary_block >= activation_block
                        else 1)
    reveals, reports = {}, []
    for name, root in reveal_roots.items():
        rv = load_reveal(root, epoch_id)
        if rv is None:
            report.check(False, f"reveal published by {name}",
                         f"no {epoch_id}/reveal.json under {root}")
            continue
        report.check(True, f"reveal published by {name}")
        reveals[name] = rv
        if activation_block is not None:
            seen = int(rv.get("protocol_version", 1))
            report.check(seen == expected_version,
                         f"{name}'s reveal is protocol v{expected_version}",
                         f"protocol_version {seen}, activation block {activation_block}")
        if "champion" in rv:
            seat = rv.get("champion") or {}
            print(f"    {name}: seat {seat.get('event', '-')} "
                  f"champion {str(seat.get('champion') or '-')[:12]}", flush=True)
        reports.append(ValidatorReport(
            validator_uid=hk_to_uid.get(validator_hotkeys.get(name, ""), -1),
            epoch_id=epoch_id,
            scores={int(k): reveal_score(v) for k, v in rv.get("scores", {}).items()},
            weights={int(k): float(v) for k, v in rv.get("weights", {}).items()},
            commit_hash=rv.get("commit_hash", ""),
        ))
    if len(reports) < 2:
        return
    digests = {name: rv.get("consensus_digest") for name, rv in reveals.items()}
    uniq = {d for d in digests.values() if d}
    report.check(len(uniq) <= 1,
                 "validators share one consensus environment digest",
                 ", ".join(f"{k}={str(v)[:12]}" for k, v in digests.items()))
    res = compute_consensus(reports)
    report.check(res.is_valid and not res.outlier_validators,
                 "validators agree on scores and weights",
                 "; ".join(res.divergence_flags) or "no divergence")
    # Zero weights never reach the chain, and whether a validator lists them
    # depends on its own history (fugal_subnet.v2_sync.consensus_view).
    exact = all(nonzero_weights(r.weights) == nonzero_weights(reports[0].weights)
                for r in reports)
    report.check(exact, "validator weight vectors are byte-identical",
                 json.dumps(reports[0].weights, sort_keys=True)[:160])
    # Everything a validator publishes except its own environment and sync
    # status must match: in v2 that is the shared grades and the seat, which
    # scores and weights alone do not show.
    comparable = {name: json.dumps(comparable_reveal(rv), sort_keys=True)
                  for name, rv in reveals.items()}
    differ = sorted(n for n, c in comparable.items() if c != next(iter(comparable.values())))
    report.check(not differ, "validator reveals are identical (environment, sync status aside)",
                 f"differ from {next(iter(comparable))}: {', '.join(differ)}" if differ else "")


def check_epoch(report, subtensor, netuid, epoch_id, boundary_block,
                miner_hotkeys, validator_hotkeys, reveal_roots,
                activation_block=None) -> None:
    from fugal_subnet.commitments import get_commitments_with_blocks

    print(f"\n--- epoch {epoch_id} (boundary block {boundary_block}) ---", flush=True)
    mg = subtensor.metagraph(netuid)
    hk_to_uid = {hk: i for i, hk in enumerate(mg.hotkeys)}

    report.check(subtensor.is_subnet_active(netuid), "subnet is active")

    commitments = {}
    try:
        commitments = get_commitments_with_blocks(subtensor, netuid)
    except Exception as e:
        report.check(False, "read on-chain commitments", str(e)[:120])

    for name, hk in miner_hotkeys.items():
        uid = hk_to_uid.get(hk, -1)
        if not report.check(uid >= 0, f"miner {name} is registered"):
            continue
        ip = mg.axons[uid].ip
        report.check(ip not in ("0.0.0.0", ""),
                     f"miner {name} has a routable axon on chain",
                     f"uid {uid} at {ip}:{mg.axons[uid].port}")
        data, block = commitments.get(hk, ("", 0))
        report.check(bool(data), f"miner {name} has a head commitment",
                     f"block {block}")
        if data:
            # A head committed after the boundary block is deliberately
            # unscoreable: the nonce is knowable by then, so the head could
            # have been fitted to the slice.
            report.check(block <= boundary_block,
                         f"miner {name} committed at or before the boundary",
                         f"commit block {block} vs boundary {boundary_block}")

    for name, hk in validator_hotkeys.items():
        uid = hk_to_uid.get(hk, -1)
        if not report.check(uid >= 0, f"validator {name} is registered"):
            continue
        report.check(bool(mg.validator_permit[uid]),
                     f"validator {name} holds a permit",
                     f"uid {uid}, stake {float(mg.S[uid]):.2f}")
        last_update = int(mg.last_update[uid])
        report.check(last_update >= boundary_block,
                     f"validator {name} set weights this epoch",
                     f"LastUpdate {last_update} vs boundary {boundary_block}")

    # Cross-validator agreement and protocol version, from the published artifacts.
    if reveal_roots:
        check_reveals(report, epoch_id, boundary_block, validator_hotkeys, hk_to_uid,
                      reveal_roots, activation_block)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", default="test")
    ap.add_argument("--netuid", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=3, help="Epoch boundaries to observe")
    ap.add_argument("--epoch-interval", type=int, default=None,
                    help="FUGAL_EPOCH_INTERVAL the neurons run with (default: the environment, "
                         "else the chain's tempo x 12)")
    ap.add_argument("--miners", default="", help="name=hotkey_ss58,...")
    ap.add_argument("--validators", default="", help="name=hotkey_ss58,...")
    ap.add_argument("--reveals", default="", help="name=/path/to/results/epochs,...")
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--settle-blocks", type=int, default=420,
                    help="Judge an epoch only once it is this many blocks old (a v5 epoch is "
                         "360 blocks and writes its reveal during the next epoch; 420 waits "
                         "60 blocks past the boundary). 0 = at once")
    ap.add_argument("--v2-activation-block", type=int,
                    default=int(os.environ["FUGAL_V2_ACTIVATION_BLOCK"])
                    if os.environ.get("FUGAL_V2_ACTIVATION_BLOCK", "").strip() else None,
                    help="Expect protocol_version 2 in reveals from this boundary "
                         "(default: FUGAL_V2_ACTIVATION_BLOCK)")
    ap.add_argument("--reserve-warn-days", type=float, default=None,
                    help="v0.15.0: FAIL when any exam family has fewer than this many days "
                         "of unpublished questions left (e.g. 30); needs the pool on disk "
                         "and --reserve-reveals")
    ap.add_argument("--reserve-reveals", default="",
                    help="A directory of published reveals (<epoch>/reveal.json) whose exam "
                         "specs count as used (default: the first --reveals path)")
    args = ap.parse_args()

    import bittensor as bt

    from fugal_subnet.benchmarks.slicer import (
        blocks_per_epoch,
        epoch_id_for_block,
        epoch_index_for_block,
    )
    from fugal_subnet.logging_setup import configure_logging
    configure_logging("WARNING")

    def kv(spec: str) -> dict:
        out = {}
        for item in filter(None, (s.strip() for s in spec.split(","))):
            k, _, v = item.partition("=")
            out[k] = v
        return out

    miners, validators, reveals = kv(args.miners), kv(args.validators), kv(args.reveals)
    subtensor = bt.Subtensor(network=args.network)
    if args.epoch_interval is None:
        env = os.getenv("FUGAL_EPOCH_INTERVAL", "").strip()
        if env:
            args.epoch_interval = int(env)
        else:
            from fugal_subnet.benchmarks.slicer import BLOCK_TIME_S
            tempo = int(getattr(subtensor.get_subnet_hyperparameters(netuid=args.netuid),
                                "tempo", 0) or 0)
            args.epoch_interval = max(1, tempo) * BLOCK_TIME_S
            print(f"epoch interval {args.epoch_interval}s from the chain's tempo {tempo}")
    bpe = blocks_per_epoch(args.epoch_interval)
    report = Report()

    print(f"Watching netuid {args.netuid} on {args.network}: epoch = {bpe} blocks "
          f"({args.epoch_interval}s nominal), observing {args.epochs} boundaries, judging "
          f"each {min(args.settle_blocks, bpe - 1)} blocks in"
          + (f", v2 from block {args.v2_activation_block}" if args.v2_activation_block else ""))

    if args.reserve_warn_days is not None:
        root = args.reserve_reveals or next(iter(reveals.values()), "")
        try:
            used, sizes = spec_questions_in_reveals(root)
            idx = epoch_index_for_block(subtensor.get_current_block(), bpe)
            by_dataset, weights = _reserve_era(subtensor.get_block_hash(0), idx + 2)
            check_reserve(report, by_dataset, weights, used, sizes, args.reserve_warn_days)
        except Exception as e:  # noqa: BLE001 - reported as a failed check
            report.check(False, "exam reserve", f"could not be computed: "
                                                f"{type(e).__name__}: {str(e)[:200]}")

    seen: set[str] = set()
    deadline = time.time() + args.timeout
    while len(seen) < args.epochs and time.time() < deadline:
        block = subtensor.get_current_block()
        idx = epoch_index_for_block(block, bpe)
        epoch_id = epoch_id_for_block(idx)
        if epoch_id in seen:
            time.sleep(30)
            continue
        # Give the neurons time to finish the epoch before judging it: the
        # validator collects, verifies, scores and only then sets weights.
        if not ready_to_judge(block, bpe, args.settle_blocks):
            time.sleep(30)
            continue
        seen.add(epoch_id)
        check_epoch(report, subtensor, args.netuid, epoch_id, idx * bpe,
                    miners, validators, reveals, args.v2_activation_block)

    if len(seen) < args.epochs:
        report.check(False, "observed the requested number of epochs",
                     f"saw {len(seen)} of {args.epochs} before the {args.timeout}s timeout")
    return report.summary()


if __name__ == "__main__":
    raise SystemExit(main())
