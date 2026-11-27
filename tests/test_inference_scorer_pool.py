"""Mechanism 1's pool (fugal_subnet/inference/pool.py): the two formulas, the
chain's values in the summary's units, every read pinned to the summary's
block, and the summary held to the validator's own numbers
(docs/INVARIANTS.md, "Mechanism 1: the ledger scorer", L3).

The chain here is constructed (fugal_subnet/inference/attacks.Chain). The
storage shapes and the numbers in `test_the_formulas_on_finneys_numbers` are
what finney answered at block 9,594,577 (2026-11-26), read once by hand.
"""
from __future__ import annotations

import ast
import pathlib
from fractions import Fraction
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fugal_subnet.inference import attacks as world_of
from fugal_subnet.inference import pool
from fugal_subnet.inference.pool import AlphaPrice, PoolInputs, PoolMismatch, PoolUnavailable

FINNEY_WEIGHTS = [0, 0, 3320329489486196244, 7563207292111677685, 7563207292111677686]


def test_the_formulas_on_finneys_numbers():
    """One alpha a block for 360 blocks, a 41% miner slot, a fifth of it to
    mechanism 1, alpha at 0.002338957 TAO, TAO at $183.26596."""
    inputs = PoolInputs(emission_alpha_rao=360 * 10**9, miner_share_ppb=410_002_288,
                        mech_split_u16=13_107, alpha_price_tao_ppb=2_338_957,
                        tao_usd_micro=183_265_960)
    assert pool.pool_alpha_rao(inputs) == 360 * 410_002_288 * 13_107 // 65_535
    assert pool.pool_alpha_rao(inputs) == 29_520_164_736
    assert pool.pool_ndollars(inputs) == 29_520_164_736 * 2_338_957 * 183_265_960 // 10**15
    assert pool.pool_ndollars(inputs) == 12_653_854_038          # dollars an epoch, in nanodollars
    # in the order the contract writes it: floor after the miners' share,
    # then floor after the split
    assert pool.pool_alpha_rao(inputs) == (360 * 10**9 * 410_002_288 // 10**9) * 13_107 // 65_535


@given(e=st.integers(0, 10**13), m=st.integers(0, 10**9), s=st.integers(0, 65535),
       p=st.integers(0, 10**12), t=st.integers(0, 10**12))
@settings(max_examples=300, deadline=None)
def test_the_pool_never_exceeds_the_exact_value_and_is_within_two_units(e, m, s, p, t):
    inputs = PoolInputs(e, m, s, p, t)
    exact_alpha = Fraction(e * m * s, 10**9 * 65535)
    alpha = pool.pool_alpha_rao(inputs)
    assert type(alpha) is int and exact_alpha - 2 < alpha <= exact_alpha
    exact = Fraction(alpha * p * t, 10**15)
    assert type(pool.pool_ndollars(inputs)) is int
    assert exact - 1 < pool.pool_ndollars(inputs) <= exact


@pytest.mark.parametrize("bad", [dict(emission_alpha_rao=-1), dict(miner_share_ppb=10**9 + 1),
                                 dict(mech_split_u16=65536), dict(tao_usd_micro=1.0),
                                 dict(alpha_price_tao_ppb=True), dict(emission_alpha_rao="1")])
def test_inputs_are_non_negative_integers(bad):
    good = dict(emission_alpha_rao=1, miner_share_ppb=1, mech_split_u16=1,
                alpha_price_tao_ppb=1, tao_usd_micro=1)
    with pytest.raises(ValueError):
        PoolInputs(**{**good, **bad})


# ── the chain's values, in the summary's units ──────────────────────────────

def test_the_miner_share_is_slot_4_in_parts_per_billion():
    assert pool.miner_share_ppb(FINNEY_WEIGHTS) == 410_002_288
    assert pool.miner_share_ppb(FINNEY_WEIGHTS) == FINNEY_WEIGHTS[4] * 10**9 // (2**64 - 1)
    assert pool.miner_share_ppb([0, 0, 0, 0, 2**64 - 1]) == 10**9
    assert pool.miner_share_ppb([0, 0, 0, 2**64 - 1, 0]) == 0
    # the runtime reads a short vector with its absent slots at zero
    assert pool.miner_share_ppb([1, 2, 3, 4]) == 0
    assert pool.miner_share_ppb([]) == 0
    assert pool.miner_share_ppb(None) == 0
    for bad in ([0, 0, 0, 0, 2**64], [0, 0, 0, 0, 0, 1], [0, 0, 0, 0, -1], [0, 0, 0, 0, 0.5],
                [0, 0, 0, 0, True]):
        with pytest.raises(ValueError):
            pool.miner_share_ppb(bad)


def test_the_mechanism_split():
    assert pool.mech_split_u16([52428, 13107], 2, 1) == 13107
    assert pool.mech_split_u16([52428, 13107], 2, 0) == 52428
    # no split: the runtime divides evenly; 65535 // count is the nearest u16 below
    assert pool.mech_split_u16(None, 2, 1) == 32767
    assert pool.mech_split_u16(None, 3, 1) == 21845
    assert pool.mech_split_u16(None, 16, 1) == 4095
    # a split of the wrong length is ignored, as the runtime ignores it
    assert pool.mech_split_u16([65535], 2, 1) == 32767
    assert pool.mech_split_u16([1, 2, 65532], 2, 1) == 32767
    with pytest.raises(PoolUnavailable):
        pool.mech_split_u16(None, 1, 1)
    with pytest.raises(ValueError):
        pool.mech_split_u16([0, 65536], 2, 1)
    with pytest.raises(ValueError):
        pool.mech_split_u16(None, 0, 0)


def test_the_even_split_understates_the_chains_by_at_most_one_part_in_65535():
    """The runtime pays mechanism 1 `budget // count` when no split is set.
    `65535 // count` cannot say that exactly; it is never above it."""
    for count in range(2, 17):
        for budget in (147_600_823_680, 10**9, 999_999_999_999, 7):
            ours = budget * pool.mech_split_u16(None, count, 1) // 65535
            chain = budget // count
            assert ours <= chain and chain - ours <= budget // 65535 + 1


def test_the_tao_usd_price_is_the_runtimes_accepted_price_at_the_block():
    fed = {"accepted": 183_265_960_521, "feed": 183_265_960_521, "fed_at": 1000}
    assert pool.tao_usd_at(fed, 1000) == 183_265_960_521
    assert pool.tao_usd_at(fed, 1300) == 183_265_960_521          # never above the feed
    # rising toward a higher feed: 66 parts per million of the accepted price,
    # rounded up, per block
    rising = {"accepted": 100_000_000_001, "feed": 200_000_000_000, "fed_at": 1000}
    step = -(-100_000_000_001 * 66_000 // 10**9)
    assert step == 6_600_001
    assert pool.tao_usd_at(rising, 1000) == 100_000_000_001
    assert pool.tao_usd_at(rising, 1007) == 100_000_000_001 + 7 * step
    assert pool.tao_usd_at(rising, 1300) == 100_000_000_001 + 300 * step
    with pytest.raises(PoolUnavailable, match="301 blocks old"):
        pool.tao_usd_at(rising, 1301)
    for nothing in (None, {}):
        with pytest.raises(PoolUnavailable):
            pool.tao_usd_at(nothing, 1000)
    for bad in ({"accepted": 1, "feed": 1}, {"accepted": 1.0, "feed": 1, "fed_at": 1},
                {"accepted": 1, "feed": 1, "fed_at": 1001}, [1, 2, 3]):
        with pytest.raises(ValueError):
            pool.tao_usd_at(bad, 1000)
    assert pool.TAO_USD_MAX_AGE_BLOCKS == 300 and pool.TAO_USD_MAX_STEP_PPB == 66_000


# ── the alpha price: the larger of spot and moving ──────────────────────────

def test_the_moving_price_is_brought_to_the_spot_prices_unit_rounding_up():
    """The chain keeps the moving price as a binary fraction with 32
    fractional bits. In parts per billion it rounds UP, never below itself:
    the rule takes a maximum, and a floor would let the chosen price sit a
    unit under the chain's."""
    one = 2**32
    assert pool.moving_price_ppb({"bits": 0}) == 0
    assert pool.moving_price_ppb({"bits": one}) == 10**9                 # exactly 1 TAO
    assert pool.moving_price_ppb({"bits": one // 2}) == 500_000_000     # exact: no rounding
    assert pool.moving_price_ppb({"bits": 1}) == 1                      # 0.23 ppb -> 1
    assert pool.moving_price_ppb({"bits": 4}) == 1                      # 0.93 ppb -> 1
    assert pool.moving_price_ppb({"bits": 5}) == 2                      # 1.16 ppb -> 2
    # finney, netuid 70, block 9,594,577: 11436084 / 2**32 = 0.0026626709...
    assert pool.moving_price_ppb({"bits": 11_436_084}) == 2_662_671
    assert 2_662_670 * one < 11_436_084 * 10**9 < 2_662_671 * one
    assert pool.moving_price_ppb(SimpleNamespace(value={"bits": 7})) == 2
    assert pool.moving_price_ppb(11_436_084) == 2_662_671
    assert pool.MOVING_PRICE_FRACTION_BITS == 32


@given(bits=st.integers(0, 2**40))
@settings(max_examples=300, deadline=None)
def test_the_rounded_moving_price_is_the_least_integer_not_below_the_exact_one(bits):
    ppb = pool.moving_price_ppb({"bits": bits})
    exact = Fraction(bits * 10**9, 2**32)
    assert type(ppb) is int and ppb - 1 < exact <= ppb


def test_the_price_is_the_larger_of_spot_and_moving():
    assert AlphaPrice(spot_ppb=2_338_957, moving_ppb=2_662_671).chosen == 2_662_671
    assert AlphaPrice(spot_ppb=3_000_000, moving_ppb=2_662_671).chosen == 3_000_000
    assert AlphaPrice(spot_ppb=5, moving_ppb=5).chosen == 5
    assert AlphaPrice(spot_ppb=0, moving_ppb=0).chosen == 0
    assert AlphaPrice(spot_ppb=7, moving_ppb=9).sources() == {
        "price_alpha_spot_ppb": "7", "price_alpha_moving_ppb": "9",
        "price_alpha_rule": "max_spot_moving/1"}
    assert pool.PRICE_RULE == "max_spot_moving/1"
    for bad in (dict(spot_ppb=-1, moving_ppb=1), dict(spot_ppb=1.0, moving_ppb=1),
                dict(spot_ppb=True, moving_ppb=1)):
        with pytest.raises(ValueError):
            AlphaPrice(**bad)
    with pytest.raises(ValueError, match="rule's choice"):
        PoolInputs(1, 1, 1, 7, 1, price=AlphaPrice(spot_ppb=7, moving_ppb=9))


def test_a_spot_price_pushed_down_in_the_pinned_block_does_not_shrink_the_pool():
    world = world_of.World()
    calm = world_of.Chain(world)
    pushed = world_of.Chain(world)
    pushed.price_rao //= 100
    assert pushed.inputs().price.spot_ppb == 23_389
    assert pushed.inputs().alpha_price_tao_ppb == calm.inputs().alpha_price_tao_ppb == 2_662_671
    assert pool.pool_ndollars(pushed.inputs()) == pool.pool_ndollars(calm.inputs())
    # a spot price above the moving one is the price: the pool only grows
    lifted = world_of.Chain(world)
    lifted.price_rao = 9_000_000
    assert lifted.inputs().alpha_price_tao_ppb == 9_000_000
    assert pool.pool_ndollars(lifted.inputs()) > pool.pool_ndollars(calm.inputs())


def test_the_summary_states_both_prices_and_the_rule_and_each_is_checked():
    world = world_of.World()
    inputs = world_of.Chain(world).inputs()
    honest = dict(_summary(inputs).sources)
    for key, value in (("price_alpha_spot_ppb", "2338958"), ("price_alpha_moving_ppb", "2662670"),
                       ("price_alpha_rule", "spot/1"), ("price_alpha_rule", "max_spot_moving/2"),
                       ("price_alpha_spot_ppb", "2338957.0"), ("price_alpha_spot_ppb", " 2338957")):
        stated = tuple(sorted((honest | {key: value}).items()))
        with pytest.raises(PoolMismatch, match=f"sources.{key}"):
            pool.check(_summary(inputs, sources=stated), inputs)
    for key in ("price_alpha_spot_ppb", "price_alpha_moving_ppb", "price_alpha_rule"):
        missing = tuple(sorted((k, v) for k, v in honest.items() if k != key))
        with pytest.raises(PoolMismatch, match=f"sources.{key}"):
            pool.check(_summary(inputs, sources=missing), inputs)
    # the validator's own inputs must carry the two prices: there is nothing
    # to hold the ledger to otherwise
    bare = PoolInputs(*(getattr(inputs, name) for name in pool.INPUT_FIELDS))
    with pytest.raises(ValueError, match="spot and moving"):
        pool.check(_summary(inputs), bare)


# ── the reads ───────────────────────────────────────────────────────────────

@pytest.fixture
def world():
    return world_of.World()


def test_every_input_is_read_at_the_pinned_block(world):
    chain = world_of.Chain(world)
    inputs = pool.read_inputs(chain, world.netuid, world.pinned_block, mechid=1,
                              blocks_per_epoch=world.bpe)
    assert inputs == PoolInputs(
        emission_alpha_rao=world.bpe * 10**9, miner_share_ppb=410_002_288, mech_split_u16=13_107,
        alpha_price_tao_ppb=2_662_671, tao_usd_micro=183_265_960,
        price=AlphaPrice(spot_ppb=2_338_957, moving_ppb=2_662_671))
    assert {what for what, _ in chain.reads} == {
        "SubnetEmissionWeights", "MechanismCountCurrent", "MechanismEmissionSplit",
        "SubnetAlphaOutEmission", "price", "SubnetMovingPrice", "TaoUsdPrice"}
    assert {block for _, block in chain.reads} == {world.pinned_block}


def test_the_emission_is_the_per_block_alpha_times_the_epochs_blocks(world):
    chain = world_of.Chain(world)
    chain.storage["SubnetAlphaOutEmission"] = 500_000_000            # after an alpha halving
    got = pool.read_inputs(chain, world.netuid, world.pinned_block, mechid=1,
                           blocks_per_epoch=360)
    assert got.emission_alpha_rao == 180 * 10**9


def test_no_split_and_one_mechanism(world):
    chain = world_of.Chain(world)
    chain.storage["MechanismEmissionSplit"] = None
    assert pool.read_inputs(chain, world.netuid, world.pinned_block, mechid=1,
                            blocks_per_epoch=world.bpe).mech_split_u16 == 32767
    # One mechanism is also the count's storage default: from the chain it is
    # not believed (see below); as a fact it is no pool.
    chain.storage["MechanismCountCurrent"] = 1
    with pytest.raises(LookupError, match="storage default"):
        pool.read_inputs(chain, world.netuid, world.pinned_block, mechid=1,
                         blocks_per_epoch=world.bpe)
    with pytest.raises(PoolUnavailable, match="no mechanism 1"):
        pool.mech_split_u16(None, 1, 1)


def test_the_price_is_floored_to_microdollars(world):
    chain = world_of.Chain(world)
    chain.storage["TaoUsdPrice"] = {"accepted": 183_265_960_999, "feed": 183_265_960_999,
                                    "fed_at": world.pinned_block}
    assert pool.read_inputs(chain, world.netuid, world.pinned_block, mechid=1,
                            blocks_per_epoch=world.bpe).tao_usd_micro == 183_265_960


def test_no_fresh_price_no_pool(world):
    chain = world_of.Chain(world)
    chain.storage["TaoUsdPrice"] = {"accepted": 183_265_960_521, "feed": 183_265_960_521,
                                    "fed_at": world.pinned_block - 301}
    with pytest.raises(PoolUnavailable):
        pool.read_inputs(chain, world.netuid, world.pinned_block, mechid=1,
                         blocks_per_epoch=world.bpe)
    with pytest.raises(PoolUnavailable):
        pool.tao_usd_at(None, world.pinned_block)


@pytest.mark.parametrize("read", ["SubnetEmissionWeights", "MechanismCountCurrent",
                                  "MechanismEmissionSplit", "SubnetAlphaOutEmission", "price",
                                  "SubnetMovingPrice", "TaoUsdPrice"])
def test_a_read_that_fails_raises_what_the_chain_raised(world, read):
    chain = world_of.Chain(world)
    chain.fail.add(read)
    with pytest.raises(ConnectionError):
        pool.read_inputs(chain, world.netuid, world.pinned_block, mechid=1,
                         blocks_per_epoch=world.bpe)


def test_an_emission_vector_that_reads_empty_is_not_taken_for_zero(world):
    """A node that no longer keeps a block can answer a storage default. An
    empty emission vector is not a miner share of zero: with no archive to
    ask, the read fails."""
    chain = world_of.Chain(world)
    chain.storage["SubnetEmissionWeights"] = []
    with pytest.raises(LookupError, match="storage default"):
        pool.read_inputs(chain, world.netuid, world.pinned_block, mechid=1,
                         blocks_per_epoch=world.bpe)


def test_a_discarded_block_is_read_from_the_archive(world, monkeypatch):
    from fugal_subnet import chain_reads

    archive = world_of.Chain(world)
    monkeypatch.setattr(chain_reads, "archive_endpoints", lambda s: ["wss://archive.invalid"])
    monkeypatch.setattr(chain_reads, "_connection", lambda url: archive)

    class Pruned(world_of.Chain):
        def query_subtensor(self, name, params=None, block=None):
            raise RuntimeError("UnknownBlock: State already discarded for 0xabc")

        def get_subnet_price(self, netuid, block=None):
            raise RuntimeError("UnknownBlock: State already discarded for 0xabc")

    got = pool.read_inputs(Pruned(world), world.netuid, world.pinned_block, mechid=1,
                           blocks_per_epoch=world.bpe)
    assert got == archive.inputs()
    assert {block for _, block in archive.reads} == {world.pinned_block}


# What a node that no longer keeps the block answers instead of an error, read
# by read, and what each read stands for on a subnet that runs mechanism 1.
DEFAULTS = {
    "MechanismCountCurrent": 1,                      # ValueQuery, default 1
    "SubnetAlphaOutEmission": 0,                     # ValueQuery, default 0
    "SubnetMovingPrice": {"bits": 0},                # ValueQuery, default 0
    "TaoUsdPrice": None,                             # absent
    "TaoUsdPrice:zero": {"accepted": 0, "feed": 0, "fed_at": 0},
    "SubnetEmissionWeights": [],                     # absent
    "price": 0,                                      # the runtime call on empty reserves
}


def _with_default(chain, name):
    if name == "price":
        chain.price_rao = 0
    else:
        chain.storage[name.split(":")[0]] = DEFAULTS[name]
    return chain


@pytest.mark.parametrize("name", sorted(DEFAULTS))
def test_a_storage_default_is_not_taken_for_the_chains_value(world, name):
    """With no archive to ask, a default is a read that failed: never a pool
    computed from zeros (which would burn while the peers pay), and never
    "no pool" (which would burn at once)."""
    chain = _with_default(world_of.Chain(world), name)
    with pytest.raises(LookupError, match="storage default"):
        pool.read_inputs(chain, world.netuid, world.pinned_block, mechid=1,
                         blocks_per_epoch=world.bpe)


@pytest.mark.parametrize("name", sorted(DEFAULTS))
def test_a_storage_default_is_read_again_from_the_archive(world, monkeypatch, name):
    from fugal_subnet import chain_reads

    archive = world_of.Chain(world)
    monkeypatch.setattr(chain_reads, "archive_endpoints", lambda s: ["wss://archive.invalid"])
    monkeypatch.setattr(chain_reads, "_connection", lambda url: archive)
    got = pool.read_inputs(_with_default(world_of.Chain(world), name), world.netuid,
                           world.pinned_block, mechid=1, blocks_per_epoch=world.bpe)
    assert got == archive.inputs()


def test_an_unset_split_is_believed_only_from_a_node_that_keeps_the_block(world, monkeypatch):
    """No split is the split's storage default and also a real state (the
    chain then divides evenly), so the value alone cannot say which. It is
    believed from a node that has answered every other read of the block; once
    a node has shown it lost the block (a default refused, a read sent to the
    archive), its "no split" is asked of the archive too, and the archive's
    answer is believed."""
    from fugal_subnet import chain_reads

    archive = world_of.Chain(world)
    monkeypatch.setattr(chain_reads, "archive_endpoints", lambda s: ["wss://archive.invalid"])
    monkeypatch.setattr(chain_reads, "_connection", lambda url: archive)

    honest_unset = world_of.Chain(world)
    honest_unset.storage["MechanismEmissionSplit"] = None
    assert pool.read_inputs(honest_unset, world.netuid, world.pinned_block, mechid=1,
                            blocks_per_epoch=world.bpe).mech_split_u16 == 65535 // 2
    assert archive.reads == []

    pruned = world_of.Chain(world)
    pruned.storage["SubnetEmissionWeights"] = []
    pruned.storage["MechanismEmissionSplit"] = None
    got = pool.read_inputs(pruned, world.netuid, world.pinned_block, mechid=1,
                           blocks_per_epoch=world.bpe)
    assert got.mech_split_u16 == 13107 == archive.inputs().mech_split_u16
    assert ("MechanismEmissionSplit", world.pinned_block) in archive.reads

    archive.storage["MechanismEmissionSplit"] = None          # really unset
    got = pool.read_inputs(pruned, world.netuid, world.pinned_block, mechid=1,
                           blocks_per_epoch=world.bpe)
    assert got.mech_split_u16 == 65535 // 2


@pytest.mark.parametrize("name,value", [("SubnetAlphaOutEmission", -1),
                                        ("SubnetAlphaOutEmission", 1.5),
                                        ("SubnetAlphaOutEmission", {"bits": 5}),
                                        ("SubnetAlphaOutEmission", None),
                                        ("MechanismCountCurrent", "2"),
                                        ("SubnetMovingPrice", {"bits": -1}),
                                        ("SubnetMovingPrice", {"bits": 1.5}),
                                        ("SubnetMovingPrice", 0.0026),
                                        ("SubnetMovingPrice", None),
                                        ("SubnetEmissionWeights", [0, 0, 0, 0, "x"])])
def test_a_value_that_does_not_decode_to_an_integer_is_an_error_not_a_guess(world, name, value):
    chain = world_of.Chain(world)
    chain.storage[name] = value
    with pytest.raises((ValueError, TypeError)):
        pool.read_inputs(chain, world.netuid, world.pinned_block, mechid=1,
                         blocks_per_epoch=world.bpe)


# ── the summary against the validator's own ─────────────────────────────────

def _summary(inputs: PoolInputs, **over):
    body = {name: getattr(inputs, name) for name in pool.INPUT_FIELDS}
    body["pool_alpha_rao"] = pool.pool_alpha_rao(inputs)
    body["pool_ndollars"] = pool.pool_ndollars(inputs)
    body["sources"] = tuple(sorted({"chain": "local", **inputs.price.sources()}.items()))
    body.update(over)
    return SimpleNamespace(**body)


def test_a_summary_that_is_the_chains_passes(world):
    inputs = world_of.Chain(world).inputs()
    pool.check(_summary(inputs), inputs)


@pytest.mark.parametrize("field", list(pool.INPUT_FIELDS) + ["pool_alpha_rao", "pool_ndollars"])
@pytest.mark.parametrize("delta", [1, -1])
def test_one_unit_off_in_any_figure_is_a_mismatch(world, field, delta):
    inputs = world_of.Chain(world).inputs()
    honest = _summary(inputs)
    with pytest.raises(PoolMismatch, match=field):
        pool.check(_summary(inputs, **{field: getattr(honest, field) + delta}), inputs)


def test_a_mismatch_names_every_difference(world):
    inputs = world_of.Chain(world).inputs()
    with pytest.raises(PoolMismatch) as e:
        pool.check(_summary(inputs, tao_usd_micro=1, pool_ndollars=2), inputs)
    assert "tao_usd_micro" in str(e.value) and "pool_ndollars" in str(e.value)


def test_the_formulas_and_checks_touch_nothing_but_integers():
    """No float, no I/O at import: the pool is integers from end to end, and
    the chain is imported only inside `read_inputs`."""
    source = pathlib.Path(pool.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    top = {a.name for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    top |= {n.module for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert top <= {"__future__", "dataclasses"}
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Constant)
                and type(n.value) is float]
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.BinOp)
                and isinstance(n.op, ast.Div)]
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and getattr(n.func, "id", "") == "float"]
