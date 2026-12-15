"""Mechanism 1's ledger scorer (fugal_subnet/inference/ledger_scorer.py and
its selection in mech1.py): the integer vector, the pure scorer, the step's
three answers, and the wiring (docs/INVARIANTS.md, "Mechanism 1: the ledger
scorer", L4 to L8).

No chain and no network: the chain is fugal_subnet/inference/attacks.Chain
and the store is a function.
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import importlib.util
import json
import pathlib
import random
from fractions import Fraction
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fugal_subnet import inference
from fugal_subnet.benchmarks.slicer import epoch_id_for_block
from fugal_subnet.inference import artifact, ledger_scorer, mech1, pool
from fugal_subnet.inference import attacks as world_of
from fugal_subnet.inference.ledger_scorer import DEFERRED, PENDING, WEIGHTS, Reads

ROOT = pathlib.Path(__file__).resolve().parents[1]
TOTAL = 65535


@pytest.fixture
def world():
    return world_of.World()


# ── the integer vector ──────────────────────────────────────────────────────

def test_a_dollar_served_is_a_dollar_of_weight_and_the_rest_burns():
    uids, vector = ledger_scorer.weights({7: 3 * 10**9, 12: 10**9}, 8 * 10**9, burn_uid=0)
    assert uids == [0, 7, 12]
    assert vector == [TOTAL - 24575 - 8191, 24575, 8191]
    assert 24575 == TOTAL * 3 // 8 and 8191 == TOTAL // 8
    assert sum(vector) == TOTAL


def test_nothing_earned_burns_everything():
    assert ledger_scorer.weights({}, 0, 4) == ([4], [TOTAL])
    assert ledger_scorer.weights({}, 10**12, 4) == ([4], [TOTAL])
    assert ledger_scorer.weights({9: 0}, 10**12, 4) == ([4], [TOTAL])
    assert ledger_scorer.all_burn(4) == ([4], [TOTAL])


def test_an_earner_gets_at_least_one_part():
    uids, vector = ledger_scorer.weights({5: 1}, 10**15, 0)
    assert (uids, vector) == ([0, 5], [TOTAL - 1, 1])


def test_everything_earned_and_nothing_burns():
    assert ledger_scorer.weights({5: 10}, 10, 0) == ([5], [TOTAL])
    uids, vector = ledger_scorer.weights({5: 1, 6: 1, 7: 1}, 3, 0)
    assert (uids, vector) == ([5, 6, 7], [21845, 21845, 21845])


def test_the_burn_uids_own_earnings_stay_on_the_burn_uid():
    uids, vector = ledger_scorer.weights({0: 10**9, 5: 10**9}, 4 * 10**9, 0)
    assert (uids, vector) == ([0, 5], [TOTAL - 16383, 16383])


def test_floors_that_overflow_are_reclaimed_from_the_largest():
    # one miner earned everything; three earned a nanodollar
    earned = {1: 10**12, 2: 1, 3: 1, 4: 1}
    uids, vector = ledger_scorer.weights(earned, sum(earned.values()), 0)
    assert (uids, vector) == ([1, 2, 3, 4], [TOTAL - 3, 1, 1, 1])


def test_reclaiming_never_puts_a_miner_below_one_that_earned_less():
    # two near-equal leaders and a tail of dust: the excess comes off both
    earned = {1: 500_001, 2: 500_000} | {u: 1 for u in range(10, 110)}
    uids, vector = ledger_scorer.weights(earned, sum(earned.values()), 0)
    got = dict(zip(uids, vector))
    assert sum(vector) == TOTAL and got[1] >= got[2] > 1
    assert got[1] - got[2] <= 1
    assert all(got[u] == 1 for u in range(10, 110))
    # equal earners differ by at most one part, the higher UID giving first
    uids, vector = ledger_scorer.weights({1: 10**9, 2: 10**9, 3: 1, 4: 1}, 2 * 10**9 + 2, 0)
    assert dict(zip(uids, vector)) == {1: 32767, 2: 32766, 3: 1, 4: 1}


@st.composite
def _earnings(draw):
    earned = draw(st.dictionaries(st.integers(0, 4095), st.integers(0, 10**15), max_size=40))
    extra = draw(st.one_of(st.just(0), st.integers(0, 10**16)))
    return earned, sum(earned.values()) + extra


@given(_earnings(), st.integers(0, 4095))
@settings(max_examples=500, deadline=None)
def test_the_vector_is_positive_integers_summing_to_exactly_65535(case, burn_uid):
    earned, denominator = case
    uids, vector = ledger_scorer.weights(earned, denominator, burn_uid)
    got = dict(zip(uids, vector))
    assert uids == sorted(set(uids)) and len(uids) == len(vector)
    assert all(type(w) is int and w >= 1 for w in vector) and sum(vector) == TOTAL
    earners = {u: e for u, e in earned.items() if e > 0}
    assert set(got) - {burn_uid} == set(earners) - {burn_uid}
    for u, e in earners.items():
        if u != burn_uid:
            # never more than the floor share (or the one part every earner gets)
            assert 1 <= got[u] <= max(1, TOTAL * e // denominator)
    # no reordering: more earned is never less weight
    ordered = sorted((e, got[u]) for u, e in earners.items() if u != burn_uid)
    assert all(a[1] <= b[1] for a, b in zip(ordered, ordered[1:]) if a[0] < b[0])
    floors = sum(max(1, TOTAL * e // denominator) for e in earners.values())
    if floors <= TOTAL:
        # nothing reclaimed: every share is the contract's, and the rest burns
        assert all(got[u] == max(1, TOTAL * e // denominator) for u, e in earners.items()
                   if u != burn_uid)
        burned = got.get(burn_uid, 0) - (max(1, TOTAL * earners[burn_uid] // denominator)
                                         if burn_uid in earners else 0)
        assert burned == TOTAL - floors
    else:
        assert got.get(burn_uid, 0) == (got[burn_uid] if burn_uid in earners else 0)


@given(_earnings())
@settings(max_examples=200, deadline=None)
def test_the_floor_is_exact_arithmetic_not_a_rounded_float(case):
    earned, denominator = case
    uids, vector = ledger_scorer.weights(earned, denominator, 5000)
    for u, w in zip(uids, vector):
        if u != 5000 and w > 1:
            exact = Fraction(TOTAL * earned[u], denominator)
            assert w <= exact and (exact - w < 1 or sum(
                max(1, TOTAL * e // denominator) for e in earned.values() if e) > TOTAL)


@given(_earnings(), st.randoms())
@settings(max_examples=100, deadline=None)
def test_the_vector_does_not_depend_on_the_order_the_earnings_arrive_in(case, rng):
    earned, denominator = case
    items = list(earned.items())
    rng.shuffle(items)
    assert ledger_scorer.weights(dict(items), denominator, 0) == ledger_scorer.weights(
        earned, denominator, 0)


@pytest.mark.parametrize("earned,denominator,burn", [
    ({1: 1.0}, 10, 0), ({1: True}, 10, 0), ({1: -1}, 10, 0), ({"1": 1}, 10, 0), ({-1: 1}, 10, 0),
    ({1.0: 1}, 10, 0), ({1: 11}, 10, 0), ({1: 1}, 10.0, 0), ({1: 1}, -1, 0), ({1: 1}, 10, -1),
    ({1: 1}, 10, True), ({1: 1}, 10, 0.0), ({1: 1}, 0, 0),
])
def test_anything_that_is_not_integers_or_does_not_add_up_is_refused(earned, denominator, burn):
    with pytest.raises(ValueError):
        ledger_scorer.weights(earned, denominator, burn)


def test_no_float_is_used_on_the_scoring_path():
    """`weights`, `score` and `uid_table` are integer arithmetic: no float
    literal, no true division, no call to float()."""
    tree = ast.parse(pathlib.Path(ledger_scorer.__file__).read_text(encoding="utf-8"))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Constant)
                and type(n.value) is float]
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.BinOp)
                and isinstance(n.op, ast.Div)]
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and getattr(n.func, "id", "") in ("float", "round")]
    top = {a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    top |= {n.module for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert top <= {"__future__", "heapq", "logging", "collections.abc", "dataclasses"}


# ── the pure scorer ─────────────────────────────────────────────────────────

def reads_for(world, chain=None, **over) -> Reads:
    chain = chain or world_of.Chain(world)
    kw = dict(current_block=world.current_block, blocks_per_epoch=world.bpe,
              pinned_block_hash=world_of.block_hash(world.pinned_block), pool=chain.inputs(),
              hotkeys_pinned=tuple(chain.hotkeys_pinned), hotkeys_now=tuple(chain.hotkeys_now))
    kw.update(over)
    return Reads(**kw)


def score_files(world, files, reads=None, **over):
    kw = dict(keys=world.keys(), reads=reads or reads_for(world), netuid=world.netuid,
              epoch_index=world.ledger_index, burn_uid=world.burn_uid,
              epoch_id_of=epoch_id_for_block)
    kw.update(over)
    return ledger_scorer.score_files(files, **kw)


def expected_honest(world) -> dict[int, int]:
    size = pool.pool_ndollars(world_of.Chain(world).inputs())
    return {3: TOTAL * 3 * 10**9 // size, 5: TOTAL * 10**9 // size,
            6: TOTAL * 500_000_000 // size}


def test_an_honest_ledger_scores_to_the_contracts_vector(world):
    files = world_of.publish(world, world_of.honest_rows(world))
    uids, vector, report = score_files(world, files)
    want = expected_honest(world)
    assert dict(zip(uids, vector)) == {0: TOTAL - sum(want.values()), **want}
    assert report["denominator_ndollars"] == report["pool_ndollars"] == 12_004_300_131
    assert report["total_earnings_ndollars"] == 4_500_000_000
    assert (report["hotkeys_earning"], report["uids_paid"]) == (3, 3)
    assert report["unregistered_ndollars"] == 0
    assert report["manifest_sha256"] == hashlib.sha256(files.manifest).hexdigest()


def test_the_scorer_is_a_pure_function_of_the_bytes_and_the_reads(world):
    """L4. Same artifact bytes, same pinned keys, same reads: the same vector
    on every validator, however often and in whatever order it is asked. It
    is handed no chain and no store, so it cannot read one."""
    files = world_of.publish(world, world_of.honest_rows(world))
    reads = reads_for(world)
    first = score_files(world, files, reads)
    for _ in range(3):
        again = score_files(world, artifact.Files(*(bytes(b) for b in dataclasses.astuple(files))),
                            dataclasses.replace(reads))
        assert again == first
    assert json.dumps(first[2], sort_keys=True) == json.dumps(again[2], sort_keys=True)


def _perturbations(world):
    files = world_of.publish(world, world_of.honest_rows(world))
    lines = files.aggregated.splitlines(keepends=True)
    rows = [json.loads(line) for line in lines]
    summary = json.loads(files.summary)
    yield "rows reversed", dict(aggregated=b"".join(reversed(lines)))
    yield "two rows swapped", dict(aggregated=b"".join([lines[1], lines[0]] + lines[2:]))
    yield "row keys reordered", dict(aggregated=b"".join(
        json.dumps(dict(reversed(list(r.items()))), separators=(",", ":")).encode() + b"\n"
        for r in rows))
    yield "row whitespace", dict(aggregated=b"".join(
        json.dumps(r, sort_keys=True).encode() + b"\n" for r in rows))
    yield "trailing blank line", dict(aggregated=files.aggregated + b"\n")
    yield "crlf", dict(aggregated=files.aggregated.replace(b"\n", b"\r\n"))
    yield "summary keys reordered", dict(summary=json.dumps(
        dict(reversed(list(summary.items()))), separators=(",", ":")).encode())
    yield "summary whitespace", dict(summary=json.dumps(summary, sort_keys=True, indent=1).encode())
    yield "manifest whitespace", dict(manifest=files.manifest + b"\n")
    yield "manifest keys reordered", dict(manifest=json.dumps(
        dict(reversed(list(json.loads(files.manifest).items()))), separators=(",", ":")).encode())


@pytest.mark.parametrize("what", [name for name, _ in _perturbations(world_of.World())])
def test_a_perturbed_artifact_is_refused_not_tolerated(world, what):
    """L2. Row order, key order and whitespace are part of what was signed.
    The same numbers in other bytes are refused: never scored to the same
    vector, never scored at all."""
    files = world_of.publish(world, world_of.honest_rows(world))
    change = dict(_perturbations(world))[what]
    parts = {f.name: getattr(files, f.name) for f in dataclasses.fields(files)} | change
    with pytest.raises(artifact.Refused) as e:
        score_files(world, artifact.Files(**parts))
    assert e.value.reason in ("wrong_hash", "wrong_size", "bad_signature", "not_finalized")
    # and the step burns on it
    decision = world_of.decide(world, artifact.Files(**parts))
    assert decision.status == WEIGHTS and world_of.paid(decision, world) == {}


@pytest.mark.parametrize("what", ["rows reversed", "two rows swapped", "row keys reordered",
                                  "row whitespace", "trailing blank line", "crlf"])
def test_a_perturbed_rows_file_is_refused_even_when_it_is_signed_again(world, what):
    """A signer that wrote the rows another way has not written this ledger."""
    files = world_of.publish(world, world_of.honest_rows(world))
    body = dict(_perturbations(world))[what]["aggregated"]
    resigned = world_of.publish(world, world_of.honest_rows(world), aggregated=body)
    assert resigned.manifest != files.manifest
    with pytest.raises(artifact.Refused) as e:
        score_files(world, resigned)
    assert e.value.reason in ("unsorted", "not_canonical", "malformed")


def test_the_pool_must_be_the_validators_own(world):
    files = world_of.publish(world, world_of.honest_rows(world))
    chain = world_of.Chain(world)
    chain.storage["SubnetMovingPrice"]["bits"] += 5          # the moving price, one unit up
    with pytest.raises(pool.PoolMismatch, match="alpha_price_tao_ppb"):
        score_files(world, files, reads_for(world, chain))
    # a spot price below the moving one does not change the pool, and is still
    # part of what the ledger states and the validator checks
    chain = world_of.Chain(world)
    chain.price_rao += 1
    assert chain.inputs().alpha_price_tao_ppb == world_of.Chain(world).inputs().alpha_price_tao_ppb
    with pytest.raises(pool.PoolMismatch, match="sources.price_alpha_spot_ppb"):
        score_files(world, files, reads_for(world, chain))


def test_the_pinned_block_is_this_chains(world):
    files = world_of.publish(world, world_of.honest_rows(world))
    with pytest.raises(ledger_scorer.BlockRefused, match="hash"):
        score_files(world, files, reads_for(world, pinned_block_hash=world_of.block_hash(
            world.pinned_block, chain="elsewhere")))
    upper = world_of.block_hash(world.pinned_block).upper().replace("0X", "0x")
    assert score_files(world, files, reads_for(world, pinned_block_hash=upper))


def test_the_ledgers_blocks_are_ones_its_epoch_can_have(world):
    """The pinned block is exactly the first block of the epoch after the
    ledger's (the boundary block the gateway's finalizer reads at): not a
    block the publisher chose for its price, and not one a node that keeps
    only recent state may no longer have. Published at or after it, and not
    after the chain's current block."""
    boundary = (world.ledger_index + 1) * world.bpe

    def ledger(pinned, published):
        return SimpleNamespace(epoch_index=world.ledger_index, published_at_block=published,
                               summary=SimpleNamespace(pinned_block=pinned))

    ledger_scorer.check_blocks(ledger(boundary, boundary), boundary, world.bpe)
    ledger_scorer.check_blocks(ledger(boundary, boundary + 9), boundary + 9, world.bpe)
    for pinned, published, now in ((boundary - 1, boundary + 5, boundary + 9),  # one early
                                   (boundary + 1, boundary + 5, boundary + 9),  # one late
                                   (boundary - 50, boundary + 5, boundary + 9),
                                   (boundary + 6, boundary + 6, boundary + 9),
                                   (boundary, boundary - 1, boundary + 9),      # before its pin
                                   (boundary, boundary + 10, boundary + 9)):    # in the future
        with pytest.raises(ledger_scorer.BlockRefused):
            ledger_scorer.check_blocks(ledger(pinned, published), now, world.bpe)


def test_a_hotkey_is_paid_only_if_it_holds_the_same_uid_then_and_now():
    a, b, c, d = (world_of.hotkey(i) for i in range(4))
    table = ledger_scorer.uid_table
    assert table((a, b, c), (a, b, c)) == {a: 0, b: 1, c: 2}
    assert table((a, b, c), (a, d, c)) == {a: 0, c: 2}          # UID 1 changed hands
    assert table((a, b, c), (a, c, b)) == {a: 0}                # moved to another UID
    assert table((a, b), (a, b, c)) == {a: 0, b: 1}             # registered since: not owed
    assert table((a, b, c), (a,)) == {a: 0}                     # trimmed away
    assert table((a, b, a), (a, b, a)) == {b: 1}                # one hotkey twice: not a metagraph
    assert table((), (a,)) == {} and table((a, ""), (a, "")) == {a: 0}


def test_an_unregistered_hotkeys_dollars_stay_in_the_denominator(world):
    rows = world_of.honest_rows(world) + [world_of.row(world, world_of.hotkey(900), 20 * 10**9)]
    uids, vector, report = score_files(world, world_of.publish(world, rows))
    total = 24_500_000_000
    assert report["denominator_ndollars"] == total > report["pool_ndollars"]
    assert dict(zip(uids, vector)) == {
        0: TOTAL - sum(TOTAL * e // total for e in (3 * 10**9, 10**9, 5 * 10**8)),
        3: TOTAL * 3 * 10**9 // total, 5: TOTAL * 10**9 // total, 6: TOTAL * 5 * 10**8 // total}
    assert report["unregistered_ndollars"] == 20 * 10**9 and report["uids_paid"] == 3


def test_a_uid_that_changed_hands_is_not_paid_and_the_rest_do_not_move(world):
    chain = world_of.Chain(world)
    files = world_of.publish(world, world_of.honest_rows(world), chain=chain)
    chain.hotkeys_now[3] = world_of.hotkey(901)
    uids, vector, report = score_files(world, files, reads_for(world, chain))
    want = expected_honest(world)
    assert dict(zip(uids, vector)) == {0: TOTAL - want[5] - want[6], 5: want[5], 6: want[6]}
    assert report["unregistered_ndollars"] == 3 * 10**9


def test_earners_with_no_uid_at_all_are_deferred_not_scored(world):
    files = world_of.publish(world, world_of.honest_rows(world))
    with pytest.raises(ledger_scorer.Deferred):
        score_files(world, files, reads_for(world, hotkeys_now=(world_of.hotkey(0),)))
    with pytest.raises(ledger_scorer.Deferred):
        score_files(world, files, reads_for(world, hotkeys_pinned=()))
    # nobody earned: nothing to defer, everything burns
    assert score_files(world, world_of.publish(world, []),
                       reads_for(world, hotkeys_pinned=()))[:2] == ([0], [TOTAL])


def test_the_ledger_scored_is_the_epoch_before_the_validators(world):
    assert ledger_scorer.LEDGER_EPOCH_LAG == 1
    assert ledger_scorer.ledger_epoch(world.epoch_index) == world.epoch_index - 1
    seen = []

    def fetch(base_url, epoch):
        seen.append(epoch)
        raise artifact.NotPublished(epoch)

    ledger_scorer.decide(world_of.Chain(world), world.epoch(), current_block=world.current_block,
                         deadline_block=world.deadline, base_url="https://ledger.invalid",
                         keys=world.keys(), fetch=fetch)
    assert seen == [epoch_id_for_block(world.epoch_index - 1)]


# ── the step: a vector, pending, or deferred ────────────────────────────────

def test_an_honest_ledger_is_a_vector(world):
    chain = world_of.Chain(world)
    decision = world_of.decide(world, world_of.publish(world, world_of.honest_rows(world)),
                               chain=chain)
    assert decision.status == WEIGHTS and not decision.wait and decision.burned == ""
    assert world_of.paid(decision, world) == expected_honest(world)
    assert sum(decision.weights) == TOTAL and all(type(w) is int for w in decision.weights)
    # everything about the ledger was read at its pinned block, the field also now
    pinned = {block for what, block in chain.reads if what not in ("block_hash",)}
    assert pinned == {world.pinned_block, None}
    assert [w for w, b in chain.reads if b is None] == ["metagraph"]
    assert ("block_hash", world.pinned_block) in chain.reads


def test_not_published_is_pending_until_the_cutoff_and_all_burn_from_it(world):
    assert ledger_scorer.CUTOFF_BLOCKS == 30 and world.cutoff == world.deadline - 30
    for block in (world.boundary + 1, world.current_block, world.cutoff - 1):
        decision = world_of.decide(world, artifact.NotPublished("x"), current_block=block)
        assert (decision.status, decision.uids, decision.weights) == (PENDING, (), ())
        assert decision.wait and "not_published" in decision.detail
    for block in (world.cutoff, world.deadline):
        decision = world_of.decide(world, artifact.NotPublished("x"), current_block=block)
        assert (decision.status, decision.uids, decision.weights) == (
            WEIGHTS, (world.burn_uid,), (TOTAL,))
        assert decision.burned == "not_published"


def test_a_store_that_cannot_be_read_just_now_is_pending_then_burn(world):
    decision = world_of.decide(world, artifact.Unavailable("HTTP 503"))
    assert decision.status == PENDING and "store_unavailable" in decision.detail
    decision = world_of.decide(world, artifact.Unavailable("HTTP 503"),
                               current_block=world.cutoff)
    assert decision.burned == "store_unavailable" and world_of.paid(decision, world) == {}


def test_a_refused_artifact_burns_at_once_not_at_the_cutoff(world):
    files = world_of.publish(world, world_of.honest_rows(world), key=world_of.signing_key(5))
    decision = world_of.decide(world, files, current_block=world.boundary + 10)
    assert decision.status == WEIGHTS and decision.burned == "bad_signature"
    assert (decision.uids, decision.weights) == ((world.burn_uid,), (TOTAL,))
    decision = world_of.decide(world, artifact.Refused("oversize", "too big"))
    assert decision.burned == "oversize"


@pytest.mark.parametrize("read", ["block_hash", "SubnetEmissionWeights", "MechanismCountCurrent",
                                  "MechanismEmissionSplit", "SubnetAlphaOutEmission", "price",
                                  "SubnetMovingPrice", "TaoUsdPrice", "metagraph"])
def test_a_chain_read_that_fails_is_pending_then_burn_and_never_a_payment(world, read):
    chain = world_of.Chain(world)
    files = world_of.publish(world, world_of.honest_rows(world), chain=chain)
    chain.fail.add(read)
    decision = world_of.decide(world, files, chain=chain)
    assert (decision.status, decision.uids) == (PENDING, ())
    assert "chain_unavailable" in decision.detail
    decision = world_of.decide(world, files, chain=chain, current_block=world.cutoff)
    assert decision.burned == "chain_unavailable" and world_of.paid(decision, world) == {}
    chain.fail.clear()
    assert world_of.paid(world_of.decide(world, files, chain=chain), world)


DEFAULTS = {
    "MechanismCountCurrent": 1, "SubnetAlphaOutEmission": 0, "SubnetMovingPrice": {"bits": 0},
    "TaoUsdPrice": None, "SubnetEmissionWeights": [],
}


@pytest.mark.parametrize("read", sorted(DEFAULTS) + ["price", "metagraph"])
def test_a_node_that_answers_defaults_is_pending_not_a_burn_its_peers_do_not_make(world, read):
    """A node that no longer keeps the pinned block can answer storage
    defaults. A pool computed from them would differ from the ledger's and
    burn the epoch while every other validator pays: the read is refused
    instead, and the step waits (and burns only from the cutoff, as for any
    read that fails)."""
    chain = world_of.Chain(world)
    files = world_of.publish(world, world_of.honest_rows(world), chain=chain)
    if read == "price":
        chain.price_rao = 0
    elif read == "metagraph":
        chain.hotkeys_pinned = []
    else:
        chain.storage[read] = DEFAULTS[read]
    decision = world_of.decide(world, files, chain=chain)
    assert (decision.status, decision.uids) == (PENDING, ()), decision.detail
    assert "chain_unavailable" in decision.detail


def test_no_earner_in_the_metagraph_is_deferred_then_burn(world):
    chain = world_of.Chain(world)
    files = world_of.publish(world, world_of.honest_rows(world), chain=chain)
    chain.hotkeys_now = [world_of.hotkey(0)]
    decision = world_of.decide(world, files, chain=chain)
    assert (decision.status, decision.uids) == (DEFERRED, ())
    decision = world_of.decide(world, files, chain=chain, current_block=world.cutoff)
    assert decision.burned == "no_registered_earner"
    assert (decision.uids, decision.weights) == ((world.burn_uid,), (TOTAL,))


def test_without_a_store_or_a_key_the_ledger_scorer_burns(world):
    files = world_of.publish(world, world_of.honest_rows(world))
    chain = world_of.Chain(world)
    for kw in (dict(keys={}), dict(base_url="")):
        args = dict(current_block=world.current_block, deadline_block=world.deadline,
                    base_url="https://ledger.invalid", keys=world.keys(), fetch=lambda *a: files)
        args.update(kw)
        decision = ledger_scorer.decide(chain, world.epoch(), **args)
        assert decision.burned == "not_configured"
        assert (decision.uids, decision.weights) == ((world.burn_uid,), (TOTAL,))


def test_on_finney_an_environment_key_does_not_switch_the_scorer_on(world, monkeypatch):
    """A release with no compiled store or key (v0.9.0's): a store URL and a
    signing key in the environment, a correctly signed ledger, and finney's
    genesis. No compiled key, so nothing is paid."""
    from fugal_subnet import config

    monkeypatch.setattr(config, "FINNEY_INFERENCE_LEDGER_URL", None)
    monkeypatch.setattr(config, "INFERENCE_LEDGER_KEYS", {})
    files = world_of.publish(world, world_of.honest_rows(world))
    monkeypatch.setattr(config, "INFERENCE_LEDGER_URL", "https://ledger.invalid")
    monkeypatch.setattr(config, "INFERENCE_LEDGER_KEYS_ENV",
                        f"{world_of.TEST_KEY_ID}={world.keys()[world_of.TEST_KEY_ID].hex()}")
    monkeypatch.setattr(artifact, "fetch", lambda base_url, epoch: files)
    chain = world_of.Chain(world)
    args = dict(current_block=world.current_block, deadline_block=world.deadline)
    assert world_of.paid(ledger_scorer.decide(chain, world.epoch(), **args), world)
    chain.genesis = config.FINNEY_GENESIS_HASH
    assert ledger_scorer.decide(chain, world.epoch(), **args).burned == "not_configured"
    chain.fail.add("block_hash")          # a genesis that cannot be read is treated as finney
    assert ledger_scorer.decide(chain, world.epoch(), **args).burned == "not_configured"


def test_an_epoch_whose_geometry_is_not_the_one_sources_burns(world):
    files = world_of.publish(world, world_of.honest_rows(world))
    epoch = dataclasses.replace(world.epoch(), boundary_block=world.boundary + 1)
    decision = ledger_scorer.decide(
        world_of.Chain(world), epoch, current_block=world.current_block,
        deadline_block=world.deadline, base_url="https://ledger.invalid", keys=world.keys(),
        fetch=lambda *a: files)
    assert decision.burned == "epoch_mismatch"
    first = dataclasses.replace(world.epoch(), epoch_index=0, boundary_block=0)
    decision = ledger_scorer.decide(
        world_of.Chain(world), first, current_block=10, deadline_block=world.bpe - 5,
        base_url="https://ledger.invalid", keys=world.keys(), fetch=lambda *a: files)
    assert decision.burned == "no_ledger"


def test_the_step_never_raises_and_no_failure_pays_a_miner(world):
    """L6. Whatever the store returns or raises and whatever the chain does,
    `decide` answers; and unless the ledger verified, matched the chain and
    scored, the answer pays no miner."""
    honest = world_of.publish(world, world_of.honest_rows(world))
    rng = random.Random(7)
    stores = [honest, None, 5, b"", "files", KeyError("x"), MemoryError(), artifact.Files(
        b"", b"", b"", b"", b""), artifact.Files(None, None, None, None, None),
        dataclasses.replace(honest, summary=b"{}"), RecursionError()]
    for _ in range(40):
        parts = dataclasses.asdict(honest)
        name = rng.choice(sorted(parts))
        data = bytearray(parts[name])
        if data:
            data[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
        stores.append(artifact.Files(**(parts | {name: bytes(data)})))
    for files in stores:
        for block in (world.current_block, world.cutoff):
            decision = world_of.decide(world, files, current_block=block)
            if files is honest:
                assert world_of.paid(decision, world) == expected_honest(world)
            else:
                assert world_of.paid(decision, world) == {}, (files, decision.detail)
                assert decision.wait or decision.weights == (TOTAL,)

    class Broken(world_of.Chain):
        def __getattribute__(self, name):
            if name in ("get_block_hash", "query_subtensor", "metagraph", "get_metagraph_info",
                        "get_subnet_price"):
                raise ZeroDivisionError(name)
            return super().__getattribute__(name)

    decision = world_of.decide(world, honest, chain=Broken(world))
    assert decision.status == PENDING and world_of.paid(decision, world) == {}


def test_a_scorer_that_cannot_even_burn_raises_for_its_caller_to_burn(world):
    epoch = dataclasses.replace(world.epoch(), burn_uid=-1)
    with pytest.raises(RuntimeError):
        ledger_scorer.decide(world_of.Chain(world), epoch, current_block=world.current_block,
                             deadline_block=world.deadline, base_url="", keys={})


# ── selection and submission (mech1) ────────────────────────────────────────

HOTKEY = "5F-validator"
MY_UID = 2


class Net(world_of.Chain):
    """The constructed chain, plus what `mech1.epoch_step` reads and the
    submissions it makes."""

    def __init__(self, world, block=None):
        super().__init__(world)
        self.block = world.current_block if block is None else block
        self.last_update: dict[int, list[int]] = {}
        self.submits, self.float_submits = [], []
        self.commit_reveal = True

    def get_mechanism_count(self, netuid):
        return 2

    def get_current_block(self):
        return self.block

    def get_uid_for_hotkey_on_subnet(self, hotkey, netuid):
        return MY_UID

    def query_subtensor(self, name, params=None, block=None):
        if name == "LastUpdate":
            return SimpleNamespace(value=list(self.last_update.get(params[0], [])))
        return super().query_subtensor(name, params, block=block)

    def weights_rate_limit(self, netuid):
        return 100

    def commit_reveal_enabled(self, netuid):
        return self.commit_reveal

    def set_weights(self, *a, **k):
        raise AssertionError("mechanism 1 must not call subtensor.set_weights")


WALLET = SimpleNamespace(hotkey=SimpleNamespace(ss58_address=HOTKEY, public_key=b"\x01" * 32),
                         unlock_hotkey=lambda: None)


@pytest.fixture
def net(world, monkeypatch, tmp_path):
    """A validator configured for the ledger scorer on a chain that is not
    finney, with a store that serves `net.files`."""
    from fugal_subnet import config

    chain = Net(world)
    chain.files = world_of.publish(world, world_of.honest_rows(world), chain=chain)
    chain.log_dir = str(tmp_path)

    def landed(index):
        row = chain.last_update.setdefault(index, [])
        row.extend([0] * (MY_UID + 1 - len(row)))
        row[MY_UID] = chain.block + 1

    def submit_u16(subtensor, wallet, netuid, uids, weights, *, commit_reveal):
        chain.submits.append((list(uids), list(weights), commit_reveal))
        landed(mech1.storage_index(netuid, 1))
        return True, ""

    def submit(subtensor, wallet, netuid, uids, weights, *, commit_reveal):
        chain.float_submits.append((list(uids), list(weights), commit_reveal))
        landed(mech1.storage_index(netuid, 1))
        return True, ""

    def fetch(base_url, epoch):
        if isinstance(chain.files, BaseException):
            raise chain.files
        return chain.files

    monkeypatch.setattr(mech1, "submit_u16", submit_u16)
    monkeypatch.setattr(mech1, "submit", submit)
    monkeypatch.setattr(artifact, "fetch", fetch)
    monkeypatch.setattr(config, "INFERENCE_SCORER", "ledger")
    monkeypatch.setattr(config, "INFERENCE_LEDGER_URL", "https://ledger.invalid")
    monkeypatch.setattr(config, "INFERENCE_LEDGER_KEYS_ENV",
                        f"{world_of.TEST_KEY_ID}={world.keys()[world_of.TEST_KEY_ID].hex()}")
    return chain


def step(net, world, **kw):
    kw.setdefault("epoch_index", world.epoch_index)
    kw.setdefault("boundary_block", world.boundary)
    kw.setdefault("deadline_block", world.deadline)
    kw.setdefault("resolve_burn_uid", lambda: world.burn_uid)
    kw.setdefault("enabled", True)
    kw.setdefault("log_dir", net.log_dir)
    return inference.epoch_step(net, WALLET, world.netuid, **kw)


def test_the_default_scorer_is_still_burn_everything(world, net, monkeypatch):
    from fugal_subnet import config

    for value in ("burn", "", "LEDGER ", "ledger2", "on"):
        monkeypatch.setattr(config, "INFERENCE_SCORER", value)
        net.last_update.clear()
        assert step(net, world).status == mech1.SET
    assert net.submits == []
    assert net.float_submits == [([world.burn_uid], [1.0], True)] * 5
    assert "fetch" not in {what for what, _ in net.reads}
    assert not [r for r in net.reads if r[0] in ("TaoUsdPrice", "metagraph", "price")]


def test_selected_the_ledgers_integers_are_what_is_submitted(world, net):
    outcome = step(net, world)
    want = expected_honest(world)
    vector = {0: TOTAL - sum(want.values()), **want}
    assert outcome.status == mech1.SET and outcome.submitted
    assert net.submits == [(sorted(vector), [vector[u] for u in sorted(vector)], True)]
    assert net.float_submits == []                       # the float path is not on this one
    assert outcome.uids == tuple(sorted(vector)) and sum(outcome.weights) == TOTAL
    assert all(type(w) is int for w in outcome.weights)
    assert "3 UID(s) paid" in outcome.detail
    line = json.loads((pathlib.Path(net.log_dir) / "inference.jsonl").read_text().splitlines()[-1])
    assert line["status"] == "set" and line["weights"] == list(outcome.weights)


def test_one_submission_an_epoch(world, net):
    assert step(net, world).status == mech1.SET
    assert step(net, world).status == mech1.ALREADY_SET
    assert len(net.submits) == 1


def test_pending_submits_nothing_and_the_next_call_asks_again(world, net):
    files, net.files = net.files, artifact.NotPublished("x")
    for _ in range(3):
        outcome = step(net, world)
        assert (outcome.status, outcome.submitted, outcome.uids) == (mech1.PENDING, False, ())
    assert net.submits == net.float_submits == [] and net.last_update == {}
    net.files = files
    assert step(net, world).status == mech1.SET
    assert len(net.submits) == 1 and world_of.OWNER_UID in net.submits[0][0]
    lines = [json.loads(line) for line in
             (pathlib.Path(net.log_dir) / "inference.jsonl").read_text().splitlines()]
    assert [line["status"] for line in lines] == ["pending"] * 3 + ["set"]


def test_pending_at_the_cutoff_is_an_all_burn_submission(world, net):
    net.files = artifact.NotPublished("x")
    net.block = world.cutoff
    outcome = step(net, world)
    assert outcome.status == mech1.SET and "not_published" in outcome.detail
    assert net.submits == [([world.burn_uid], [TOTAL], True)]


def test_asked_again_from_the_wait_a_late_ledger_burns_exactly_once(world, net):
    """The validator asks again from its wait (neurons/validator.py) every
    few blocks while the answer is "not yet": nothing is sent before the
    cutoff, one all-burn at the first ask from it, and nothing after that."""
    net.files = artifact.NotPublished("x")
    outcomes = []
    for block in range(world.current_block, world.deadline + 10, 5):
        net.block = block
        outcome = step(net, world)
        outcomes.append((block, outcome.status))
        if not outcome.retry:
            break
    *waiting, (block, last) = outcomes
    assert waiting and all(status == mech1.PENDING and b < world.cutoff for b, status in waiting)
    assert last == mech1.SET and world.cutoff <= block <= world.deadline
    assert net.submits == [([world.burn_uid], [TOTAL], True)]
    for later in (block + 1, block + 5):
        net.block = later
        assert step(net, world).status == mech1.ALREADY_SET
    assert len(net.submits) == 1


def test_a_fetch_that_hangs_gives_up_inside_the_budget(world, net, monkeypatch):
    import threading
    import time

    gate = threading.Event()

    def hangs(base_url, epoch):
        gate.wait(30)
        return net.files

    monkeypatch.setattr(artifact, "fetch", hangs)
    started = time.monotonic()
    outcome = step(net, world, budget_s=0.3)
    try:
        assert time.monotonic() - started < 2.0
        assert outcome.status == mech1.PENDING and outcome.retry and "budget" in outcome.detail
    finally:
        gate.set()
        worker = mech1._left_running
        if worker is not None:
            worker.join(10)
    assert net.submits == []               # the step left running did not submit late


def test_the_uid_table_is_read_from_the_lightest_metagraph(world, net):
    """Hotkey to UID at the pinned block and now: the selective metagraph's
    one field, not a full metagraph sync."""
    from bittensor.core.chain_data import SelectiveMetagraphIndex

    assert ledger_scorer.HOTKEYS_FIELD == SelectiveMetagraphIndex.Hotkeys.value
    assert step(net, world).status == mech1.SET
    assert net.selective == [[ledger_scorer.HOTKEYS_FIELD]] * 2
    assert net.full_metagraphs == []


def test_deferred_submits_nothing(world, net):
    net.hotkeys_now = [world_of.hotkey(0)]
    outcome = step(net, world)
    assert (outcome.status, outcome.submitted) == (mech1.DEFERRED, False)
    assert net.submits == []


def test_a_bad_ledger_is_an_all_burn_submission(world, net):
    net.files = world_of.publish(world, world_of.honest_rows(world), key=world_of.signing_key(8))
    outcome = step(net, world)
    assert outcome.status == mech1.SET and "bad_signature" in outcome.detail
    assert net.submits == [([world.burn_uid], [TOTAL], True)]


def test_a_ledger_scorer_that_breaks_burns_in_integers(world, net, monkeypatch):
    for broken in (lambda *a, **k: 1 / 0, lambda *a, **k: None,
                   lambda *a, **k: ledger_scorer.Decision(WEIGHTS, "x", (3,), (TOTAL - 1,)),
                   lambda *a, **k: ledger_scorer.Decision(WEIGHTS, "x", (3, 4), (TOTAL,)),
                   lambda *a, **k: ledger_scorer.Decision(WEIGHTS, "x", (3,), (65535.0,)),
                   lambda *a, **k: ledger_scorer.Decision(WEIGHTS, "x", (), ())):
        monkeypatch.setattr(ledger_scorer, "decide", broken)
        net.last_update.clear()
        outcome = step(net, world)
        assert outcome.status == mech1.SET and "all-burn" in outcome.detail
    assert net.submits == [([world.burn_uid], [TOTAL], True)] * 6


def test_an_explicit_scorer_is_not_overridden_by_the_switch(world, net):
    outcome = step(net, world, scorer=lambda epoch: {5: 0.25})
    assert outcome.status == mech1.SET
    assert net.float_submits == [([0, 5], [0.75, 0.25], True)] and net.submits == []


def test_the_step_with_the_ledger_scorer_never_raises(world, net, monkeypatch):
    statuses = []
    for attr in ("get_metagraph_info", "get_subnet_price", "get_block_hash"):
        monkeypatch.setattr(net, attr, lambda *a, **k: 1 / 0)
        net.last_update.clear()
        statuses.append(step(net, world).status)
    # a field or a price that cannot be read: not yet. A genesis that cannot
    # be read: treated as finney, whose activation block is after this world's
    # block, so burn-only (the ledger scorer is not even asked).
    assert statuses == [mech1.PENDING, mech1.PENDING, mech1.SET]
    assert net.submits == []
    assert net.float_submits == [([world.burn_uid], [1.0], True)]


def test_mechanism_0_is_not_read_or_written_by_the_ledger_scorer(world, net):
    step(net, world)
    assert not [r for r in net.reads if r[0] == "LastUpdate"]      # only mech1's own index
    assert net.last_update.keys() == {mech1.storage_index(world.netuid, 1)}


# ── the integer submission ──────────────────────────────────────────────────

class _Calls:
    """Stands in for the SDK's call builder: records what it is given."""

    made: list = []

    def __init__(self, subtensor):
        pass

    def set_mechanism_weights(self, **kw):
        self.made.append(("set", kw))
        return ("call", "set")

    def commit_timelocked_mechanism_weights(self, **kw):
        self.made.append(("commit", kw))
        return ("call", "commit")


@pytest.fixture
def sdk(monkeypatch):
    import bittensor.core.extrinsics.pallets as pallets
    import bittensor_drand

    _Calls.made = []
    sealed = []

    def encrypt(**kw):
        sealed.append(kw)
        return b"sealed", 4242

    monkeypatch.setattr(pallets, "SubtensorModule", _Calls)
    monkeypatch.setattr(bittensor_drand, "get_encrypted_commit_v2", encrypt)
    sent = []
    subtensor = SimpleNamespace(
        get_current_block=lambda: 1000,
        get_subnet_hyperparameters=lambda netuid, block=None: SimpleNamespace(
            commit_reveal_period=1),
        get_epoch_schedule_state=lambda netuid, block=None: SimpleNamespace(
            last_epoch_block=900, pending_epoch_at=0, subnet_epoch_index=7, tempo=360,
            blocks_since_last_step=100, current_block=1000),
        sign_and_send_extrinsic=lambda **kw: sent.append(kw) or (True, "ok"))
    return SimpleNamespace(subtensor=subtensor, sent=sent, sealed=sealed, calls=_Calls.made)


VECTOR = ([0, 3, 5, 6], [37581, 18644, 6214, 3096])


def test_a_direct_set_hands_the_chain_exactly_the_integers(sdk):
    assert sum(VECTOR[1]) == TOTAL
    ok, message = mech1.submit_u16(sdk.subtensor, WALLET, 70, *VECTOR, commit_reveal=False)
    assert (ok, message) == (True, "ok")
    ((kind, kw),) = sdk.calls
    assert kind == "set"
    assert (kw["netuid"], kw["mecid"], kw["dests"], kw["weights"]) == (70, 1, *VECTOR)
    assert all(type(w) is int for w in kw["weights"])
    (sent,) = sdk.sent
    assert sent["call"] == ("call", "set") and sent["wallet"] is WALLET
    assert sent["sign_with"] == sent["nonce_key"] == "hotkey"
    assert sent["wait_for_inclusion"] is True and sent["wait_for_finalization"] is True


def test_a_timelocked_commit_seals_exactly_the_integers(sdk):
    ok, _ = mech1.submit_u16(sdk.subtensor, WALLET, 70, *VECTOR, commit_reveal=True)
    assert ok
    (sealed,) = sdk.sealed
    assert (sealed["uids"], sealed["weights"]) == VECTOR
    assert sealed["block_time"] == 12.0 and sealed["hotkey"] == WALLET.hotkey.public_key
    assert (sealed["tempo"], sealed["subnet_reveal_period_epochs"]) == (360, 1)
    ((kind, kw),) = sdk.calls
    assert kind == "commit" and (kw["netuid"], kw["mecid"]) == (70, 1)
    assert (kw["commit"], kw["reveal_round"], kw["commit_reveal_version"]) == (b"sealed", 4242, 4)


def test_the_sdks_float_path_would_not_have_sent_these_integers():
    """Why `submit_u16` exists: the SDK casts to float32, scales the largest
    weight to 65535 and rounds. The same vector comes out different."""
    from bittensor.utils.weight_utils import convert_and_normalize_weights_and_uids

    uids, converted = convert_and_normalize_weights_and_uids(*VECTOR)
    assert uids == VECTOR[0] and converted != VECTOR[1] and max(converted) == TOTAL
    uids, converted = convert_and_normalize_weights_and_uids([0, 5], [TOTAL - 1, 1])
    assert converted == [TOTAL, 1]                      # and it cannot say "65534 and 1"


@pytest.mark.parametrize("uids,weights", [
    ([], []), ([1], [1, 2]), ([1, 1], [1, 2]), ([1], [0]), ([1], [65536]), ([1], [1.0]),
    ([1], [True]), ([-1], [1]), ([65536], [1]), (["1"], [1]),
])
def test_only_an_integer_vector_goes_down_the_integer_path(sdk, uids, weights):
    with pytest.raises(ValueError):
        mech1.submit_u16(sdk.subtensor, WALLET, 70, uids, weights, commit_reveal=False)
    assert sdk.calls == [] and sdk.sent == []


def test_a_hotkey_that_cannot_be_unlocked_submits_nothing(sdk):
    from bittensor_wallet.errors import KeyFileError

    def locked():
        raise KeyFileError("keyfile is encrypted")

    wallet = SimpleNamespace(hotkey=WALLET.hotkey, unlock_hotkey=locked)
    ok, message = mech1.submit_u16(sdk.subtensor, wallet, 70, *VECTOR, commit_reveal=False)
    assert ok is False and sdk.sent == []


def test_the_sdk_still_has_what_the_integer_path_calls():
    """bittensor is pinned, but `submit_u16` builds the calls the SDK's own
    weight functions build, so hold the names and parameters it relies on."""
    import inspect

    import bittensor_drand
    from bittensor.core.extrinsics import weights as sdk_weights
    from bittensor.core.extrinsics.pallets import SubtensorModule
    from bittensor.core.subtensor import Subtensor
    from bittensor.core.types import ExtrinsicResponse

    assert {"netuid", "mecid", "dests", "weights", "version_key"} <= set(
        inspect.signature(SubtensorModule.set_mechanism_weights).parameters)
    assert {"netuid", "mecid", "commit", "reveal_round", "commit_reveal_version"} <= set(
        inspect.signature(SubtensorModule.commit_timelocked_mechanism_weights).parameters)
    assert {"call", "wallet", "wait_for_inclusion", "wait_for_finalization", "use_nonce", "period",
            "sign_with", "nonce_key", "raise_error"} <= set(
        inspect.signature(Subtensor.sign_and_send_extrinsic).parameters)
    assert callable(bittensor_drand.get_encrypted_commit_v2)
    assert callable(Subtensor.get_epoch_schedule_state) and callable(ExtrinsicResponse.unlock_wallet)
    # the SDK's own commit uses the same sealing call and the same version
    source = inspect.getsource(sdk_weights.commit_timelocked_weights_extrinsic)
    assert "get_encrypted_commit_v2" in source
    assert inspect.signature(sdk_weights.commit_timelocked_weights_extrinsic).parameters[
        "commit_reveal_version"].default == mech1.COMMIT_REVEAL_VERSION


# ── the registry and the shape ──────────────────────────────────────────────

def _safety():
    spec = importlib.util.spec_from_file_location(
        "check_safety_invariants", ROOT / "scripts" / "check_safety_invariants.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_ledger_constant_is_classified_and_in_no_digest():
    from fugal_subnet import config, consensus_v4, consensus_v5

    assert consensus_v4.problems() == []
    for module in ("artifact", "pool", "ledger_scorer", "mech1"):
        assert f"fugal_subnet.inference.{module}" in consensus_v4.NOT_V4
    for section in (consensus_v4.section(), consensus_v5.section()):
        text = json.dumps(section, sort_keys=True)
        assert "INFERENCE" not in text and "fugal_subnet.inference" not in text
    for name in ("FUGAL_INFERENCE_SCORER", "FUGAL_INFERENCE_LEDGER_URL",
                 "FUGAL_INFERENCE_LEDGER_KEYS"):
        assert name in config.OPERATIONAL_ENV_VARS_MECH1
        for label in ("CONSENSUS_ENV_VARS", "CONSENSUS_ENV_INPUTS", "OPERATIONAL_ENV_VARS",
                      "CONSENSUS_ENV_INPUTS_V5", "OPERATIONAL_ENV_VARS_V5"):
            assert name not in getattr(config, label), (name, label)


def test_the_ledger_scorer_keeps_mechanism_1_outside_mechanism_0():
    safety = _safety()
    errors: list[str] = []
    safety.check_mechanism_1_isolated(errors)
    safety.check_every_env_constant_classified(errors)
    assert errors == []
    # what the package may read of the repository beyond itself: the scorer's
    # reads, tee.verify for inference/approved.py (parse_approved), and (v0.17.0)
    # the relay attestation check's quote reader and the pinned GCP bases
    assert {m for m in safety.MECH1_MAY_IMPORT if not m.startswith("fugal_subnet.inference")} == {
        "fugal_subnet.config", "fugal_subnet.epoch_logger", "fugal_subnet.chain_reads",
        "fugal_subnet.benchmarks", "fugal_subnet.benchmarks.slicer", "fugal_subnet.tee.verify",
        "fugal_subnet.tee.attestation", "fugal_subnet.validator_setup"}
    importers = sorted(
        path.name for path in (ROOT / "fugal_subnet" / "inference").glob("*.py")
        if "fugal_subnet.tee" in path.read_text(encoding="utf-8")
        or "fugal_subnet.validator_setup" in path.read_text(encoding="utf-8"))
    assert importers == ["approved.py", "attested.py"]


def test_the_epoch_id_has_one_source():
    """No module of the package formats an epoch id: each asks the slicer."""
    for path in sorted((ROOT / "fugal_subnet" / "inference").glob("*.py")):
        source = path.read_text(encoding="utf-8")
        assert ":08d" not in source and "zfill" not in source, path.name
    assert "slicer.epoch_id_for_block" in pathlib.Path(ledger_scorer.__file__).read_text()
