"""The pool: what mechanism 1's miner emission of one epoch is worth, in
nanodollars, computed by this validator from the chain at one pinned block.

The ledger's summary states five inputs and the block they were read at. A
validator does not take them on trust: it reads the same five values itself
at that block (`read_inputs`), and the summary must equal them, and the two
pool figures must be what the formulas give (`check`). All integers:

    pool_alpha_rao = emission_alpha_rao * miner_share_ppb // 10**9
                     * mech_split_u16 // 65535
    pool_ndollars  = pool_alpha_rao * alpha_price_tao_ppb * tao_usd_micro
                     // 10**15

Where each input comes from (subtensor runtime v493, pallet `SubtensorModule`
unless said otherwise; every read is pinned to the block):

`emission_alpha_rao`
    `SubnetAlphaOutEmission[netuid]`, the alpha the chain creates for the
    subnet's participants in one block (rao), times the blocks in one of this
    subnet's epochs (`slicer.blocks_per_epoch`). The chain adds the miners'
    slot of that amount to `PendingServerEmission[netuid]` every block and
    pays the sum out when the subnet's tempo comes round.

`miner_share_ppb`
    Slot 4 (miner) of `SubnetEmissionWeights[netuid]`, the owner-set vector
    `[burn, recycle, owner, validator, miner]` in parts of 2**64 - 1, as
    parts per billion, rounded down.

`mech_split_u16`
    `MechanismEmissionSplit[netuid][mechid]`, in parts of 65535, when the
    subnet has set a split of the right length. With no split the chain
    divides the miner budget evenly (`budget // count`), which no u16 states
    exactly: this module then uses `65535 // MechanismCountCurrent[netuid]`,
    a rounding-down of at most one part in 65535. A subnet that wants the
    pool exact sets its split.

`alpha_price_tao_ppb`
    The pool's spot price of alpha in TAO, times 10**9, rounded down: the
    runtime call `SwapRuntimeApi.current_alpha_price(netuid)`.

`tao_usd_micro`
    The chain's TAO/USD price, `TaoUsdPrice` (`accepted`, `feed`, `fed_at`),
    as the runtime accepts it at the pinned block: `accepted` raised by 66
    parts per million of itself, rounded up, for each block since `fed_at`,
    never above `feed`. The chain's unit is 10**-9 dollars per TAO; the pool
    takes microdollars, rounded down. A feed older than 300 blocks is not a
    price (the runtime refuses it too) and there is no pool.

The formulas and the checks are pure. `read_inputs` is the only function that
reads the chain.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

PPB = 10**9
U16_MAX = 65535
# pool_alpha_rao (rao) x price (TAO per alpha, x 10**9) x TAO/USD (microdollars
# per TAO) is 10**-24 dollars; a nanodollar is 10**-9.
NDOLLAR_DIVISOR = 10**15

# `SubnetEmissionWeights`: five slots, in parts of u64::MAX.
EMISSION_WEIGHT_ONE = 2**64 - 1
EMISSION_WEIGHT_SLOTS = 5
MINER_SLOT = 4

# `TaoUsdPrice`: the runtime's TAO_USD_PRICE_MAX_AGE (blocks) and
# TAO_USD_PRICE_MAX_STEP (parts per billion of the accepted price, per block).
TAO_USD_MAX_AGE_BLOCKS = 300
TAO_USD_MAX_STEP_PPB = 66_000
# The chain's price is in 10**-9 dollars per TAO.
TAO_USD_UNITS_PER_MICRO = 1000

INPUT_FIELDS = ("emission_alpha_rao", "miner_share_ppb", "mech_split_u16", "alpha_price_tao_ppb",
                "tao_usd_micro")


class PoolUnavailable(Exception):
    """The chain has no pool for this mechanism at that block (the subnet
    does not run it there, or there is no fresh TAO/USD price). A fact about
    the chain's state, the same for every validator: nothing is paid."""


class PoolMismatch(ValueError):
    """The summary's pool is not the one this validator computes."""


@dataclass(frozen=True)
class PoolInputs:
    """The five inputs, in the units of the ledger's summary."""

    emission_alpha_rao: int   # alpha created for the subnet over one epoch, rao
    miner_share_ppb: int      # the miners' share of it, parts per billion
    mech_split_u16: int       # this mechanism's share of the miners', of 65535
    alpha_price_tao_ppb: int  # TAO per alpha, times 10**9
    tao_usd_micro: int        # microdollars per TAO

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} is {value!r}, not a non-negative integer")
        if self.miner_share_ppb > PPB or self.mech_split_u16 > U16_MAX:
            raise ValueError("a share above one")


def pool_alpha_rao(inputs: PoolInputs) -> int:
    return inputs.emission_alpha_rao * inputs.miner_share_ppb // PPB \
        * inputs.mech_split_u16 // U16_MAX


def pool_ndollars(inputs: PoolInputs) -> int:
    return pool_alpha_rao(inputs) * inputs.alpha_price_tao_ppb * inputs.tao_usd_micro \
        // NDOLLAR_DIVISOR


# ── the chain's values, as the summary's units ──────────────────────────────

def _integer(value, what: str) -> int:
    value = getattr(value, "value", value)
    if type(value) is not int or value < 0:
        raise ValueError(f"the chain's {what} read as {value!r}, not a non-negative integer")
    return value


def miner_share_ppb(weights) -> int:
    """The miner slot of a `SubnetEmissionWeights` vector, in parts per
    billion. A short vector reads as the runtime reads it: absent slots are 0."""
    slots = [_integer(w, "emission weight") for w in list(weights or [])]
    if len(slots) > EMISSION_WEIGHT_SLOTS or any(w > EMISSION_WEIGHT_ONE for w in slots):
        raise ValueError("not an emission weight vector")
    miner = slots[MINER_SLOT] if len(slots) > MINER_SLOT else 0
    return miner * PPB // EMISSION_WEIGHT_ONE


def mech_split_u16(split, count: int, mechid: int) -> int:
    """Mechanism `mechid`'s share of the miner budget, of 65535, on a subnet
    running `count` mechanisms with `MechanismEmissionSplit` = `split` (None
    when unset). A split of the wrong length is ignored, as the runtime
    ignores it."""
    if type(count) is not int or type(mechid) is not int or count < 1 or mechid < 0:
        raise ValueError("a mechanism count and id are integers")
    if mechid >= count:
        raise PoolUnavailable(f"the subnet runs {count} mechanism(s) at that block: there is "
                              f"no mechanism {mechid}")
    if split is not None and len(split) == count:
        share = _integer(split[mechid], "mechanism split")
        if share > U16_MAX:
            raise ValueError("a mechanism split above 65535")
        return share
    return U16_MAX // count


def tao_usd_at(state, block: int) -> int:
    """The runtime's accepted TAO/USD price at `block`, in its own unit
    (10**-9 dollars per TAO), from a `TaoUsdPrice` value."""
    if not state:
        raise PoolUnavailable("the chain has no TAO/USD price at that block")
    try:
        accepted, feed, fed_at = (_integer(state[key], f"TaoUsdPrice.{key}")
                                  for key in ("accepted", "feed", "fed_at"))
    except (KeyError, TypeError):
        raise ValueError("TaoUsdPrice did not read as accepted, feed and fed_at") from None
    age = int(block) - fed_at
    if age < 0:
        raise ValueError("TaoUsdPrice was fed after the block it was read at")
    if age > TAO_USD_MAX_AGE_BLOCKS:
        raise PoolUnavailable(f"the chain's TAO/USD price is {age} blocks old at block {block}, "
                              f"over {TAO_USD_MAX_AGE_BLOCKS}")
    step = -(-accepted * TAO_USD_MAX_STEP_PPB // PPB)
    return min(accepted + step * age, feed)


def read_inputs(subtensor, netuid: int, block: int, *, mechid: int,
                blocks_per_epoch: int) -> PoolInputs:
    """This validator's own pool inputs, every one read at `block`.

    Raises PoolUnavailable when the chain's state at that block has no pool
    for the mechanism, and whatever the chain read raised when it failed (a
    connection, a node that no longer keeps the block and no archive).
    """
    from fugal_subnet import chain_reads

    netuid, block, mechid = int(netuid), int(block), int(mechid)

    def storage(name: str, params: list, refused=None):
        got = chain_reads.pinned(
            subtensor, block, lambda s: s.query_subtensor(name, params, block=block),
            what=f"Mechanism 1 pool input {name}",
            refused=None if refused is None else (lambda g: refused(getattr(g, "value", g))))
        return getattr(got, "value", got)

    # A node that no longer keeps a block can answer a storage default for it
    # instead of an error. An emission weight vector is never empty on a live
    # subnet, so an empty one sends the read to the archive.
    weights = storage("SubnetEmissionWeights", [netuid], refused=lambda v: not v)
    count = _integer(storage("MechanismCountCurrent", [netuid]) or 1, "mechanism count")
    split = storage("MechanismEmissionSplit", [netuid])
    per_block = _integer(storage("SubnetAlphaOutEmission", [netuid]), "alpha emission per block")
    price = chain_reads.pinned(subtensor, block,
                               lambda s: s.get_subnet_price(netuid=netuid, block=block),
                               what="Mechanism 1 pool input alpha price")
    tao_usd = tao_usd_at(storage("TaoUsdPrice", []), block)
    return PoolInputs(
        emission_alpha_rao=per_block * int(blocks_per_epoch),
        miner_share_ppb=miner_share_ppb(weights),
        mech_split_u16=mech_split_u16(None if split is None else list(split), count, mechid),
        alpha_price_tao_ppb=_integer(getattr(price, "rao", price), "alpha price"),
        tao_usd_micro=tao_usd // TAO_USD_UNITS_PER_MICRO,
    )


def check(summary, own: PoolInputs) -> None:
    """The summary's five inputs are this validator's, and its two pool
    figures are the formulas'. Raises PoolMismatch naming every difference."""
    expected = {name: getattr(own, name) for name in INPUT_FIELDS}
    expected["pool_alpha_rao"] = pool_alpha_rao(own)
    expected["pool_ndollars"] = pool_ndollars(own)
    wrong = [f"{name}: the ledger says {getattr(summary, name)}, the chain gives {value}"
             for name, value in expected.items() if getattr(summary, name) != value]
    if wrong:
        raise PoolMismatch("; ".join(wrong))
