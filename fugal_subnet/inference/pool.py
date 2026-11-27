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

The rules a ledger's writer and its readers share. Storage names are the
chain's pallet `SubtensorModule`; every read is at the summary's pinned block.

1. `tao_usd_micro` is the chain's TAO/USD price as the runtime accepts it at
   the pinned block (`TaoUsdPrice`: `accepted` raised by 66 parts per million
   of itself, rounded up, for each block since `fed_at`, never above `feed`;
   the chain's unit is 10**-9 dollars per TAO), divided by 1000 and rounded
   down. A feed more than 300 blocks old at the pinned block is not a price:
   there is no pool and nothing is paid.
2. `emission_alpha_rao` is `SubnetAlphaOutEmission[netuid]` at the pinned
   block (alpha created for the subnet's participants in one block, in rao)
   times the number of blocks in one epoch.
3. `mech_split_u16` is `MechanismEmissionSplit[netuid][mechid]` when a split
   with one entry per mechanism is set, and `65535 // MechanismCountCurrent`
   when none is.
4. The ledger of epoch E is the one scored in the validator's epoch E + 1.
5. last block of the ledger's epoch <= pinned block <= published_at_block
   <= the chain's current block when the ledger is read.

The other two inputs:

`miner_share_ppb`
    Slot 4 (miner) of `SubnetEmissionWeights[netuid]`, the owner-set vector
    `[burn, recycle, owner, validator, miner]` in parts of 2**64 - 1, as
    parts per billion, rounded down.

`alpha_price_tao_ppb`
    Rule `max_spot_moving/1`: the larger of the pool's spot price (the
    runtime call `SwapRuntimeApi.current_alpha_price(netuid)`: TAO per alpha
    times 10**9, rounded down by the chain) and the chain's moving price
    (`SubnetMovingPrice[netuid]`, a 32-bit binary fraction, brought to the
    same unit rounded up). A smaller pool pays miners a larger share, so the
    price worth moving is a lower one, and the spot price of one block can be
    moved by a trade in that block; the moving price cannot. The summary's
    `sources` map records both parts and the rule as strings
    (`price_alpha_spot_ppb`, `price_alpha_moving_ppb`, `price_alpha_rule`),
    and a validator requires all three, and the chosen value, to be its own.

What the pool is and is not. The chain adds the miners' slot of each block's
alpha to `PendingServerEmission[netuid]` and pays the sum out when the
subnet's tempo comes round, each mechanism taking its split. The pool is that
slot for one epoch's worth of blocks at the pinned block's values: a rate,
not a receipt. With no split the chain divides evenly (`budget // count`),
which no u16 states exactly; rule 3 is below it by at most one part in 65535,
and a subnet that wants the pool exact sets its split.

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

# The alpha price: the rule's name, the summary's `sources` keys that record
# its two parts, and the moving price's fixed point (a signed 96.32 number).
PRICE_RULE = "max_spot_moving/1"
SOURCE_SPOT = "price_alpha_spot_ppb"
SOURCE_MOVING = "price_alpha_moving_ppb"
SOURCE_RULE = "price_alpha_rule"
MOVING_PRICE_FRACTION_BITS = 32

INPUT_FIELDS = ("emission_alpha_rao", "miner_share_ppb", "mech_split_u16", "alpha_price_tao_ppb",
                "tao_usd_micro")


class PoolUnavailable(Exception):
    """The chain has no pool for this mechanism at that block (the subnet
    does not run it there, or there is no fresh TAO/USD price). A fact about
    the chain's state, the same for every validator: nothing is paid."""


class PoolMismatch(ValueError):
    """The summary's pool is not the one this validator computes."""


@dataclass(frozen=True)
class AlphaPrice:
    """The two prices of alpha in TAO, times 10**9, the rule chooses from."""

    spot_ppb: int             # the pool's spot price, as the chain rounds it (down)
    moving_ppb: int           # the chain's moving price, rounded up

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} is {value!r}, not a non-negative integer")

    @property
    def chosen(self) -> int:
        """Rule `max_spot_moving/1`."""
        return max(self.spot_ppb, self.moving_ppb)

    def sources(self) -> dict[str, str]:
        """What the summary's `sources` map says of the price."""
        return {SOURCE_SPOT: str(self.spot_ppb), SOURCE_MOVING: str(self.moving_ppb),
                SOURCE_RULE: PRICE_RULE}


@dataclass(frozen=True)
class PoolInputs:
    """The five inputs, in the units of the ledger's summary, and (from a
    chain read) the two prices `alpha_price_tao_ppb` was chosen from."""

    emission_alpha_rao: int   # alpha created for the subnet over one epoch, rao
    miner_share_ppb: int      # the miners' share of it, parts per billion
    mech_split_u16: int       # this mechanism's share of the miners', of 65535
    alpha_price_tao_ppb: int  # TAO per alpha, times 10**9: AlphaPrice.chosen
    tao_usd_micro: int        # microdollars per TAO
    price: AlphaPrice | None = None

    def __post_init__(self):
        for name in INPUT_FIELDS:
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} is {value!r}, not a non-negative integer")
        if self.miner_share_ppb > PPB or self.mech_split_u16 > U16_MAX:
            raise ValueError("a share above one")
        if self.price is not None and self.price.chosen != self.alpha_price_tao_ppb:
            raise ValueError("the alpha price is not the rule's choice of its two parts")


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


def moving_price_ppb(value) -> int:
    """A `SubnetMovingPrice` value (the chain's signed 96.32 fixed point,
    read as its raw bits) as TAO per alpha times 10**9, rounded UP: the
    rule takes a maximum, so the moving price never rounds below itself."""
    value = getattr(value, "value", value)
    bits = value.get("bits") if isinstance(value, dict) else value
    if type(bits) is not int or bits < 0:
        raise ValueError(f"the chain's moving price read as {value!r}, not fixed-point bits")
    return -(-bits * PPB // 2**MOVING_PRICE_FRACTION_BITS)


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
    spot = chain_reads.pinned(subtensor, block,
                              lambda s: s.get_subnet_price(netuid=netuid, block=block),
                              what="Mechanism 1 pool input alpha price")
    price = AlphaPrice(spot_ppb=_integer(getattr(spot, "rao", spot), "alpha price"),
                       moving_ppb=moving_price_ppb(storage("SubnetMovingPrice", [netuid])))
    tao_usd = tao_usd_at(storage("TaoUsdPrice", []), block)
    return PoolInputs(
        emission_alpha_rao=per_block * int(blocks_per_epoch),
        miner_share_ppb=miner_share_ppb(weights),
        mech_split_u16=mech_split_u16(None if split is None else list(split), count, mechid),
        alpha_price_tao_ppb=price.chosen,
        tao_usd_micro=tao_usd // TAO_USD_UNITS_PER_MICRO,
        price=price,
    )


def check(summary, own: PoolInputs) -> None:
    """The summary's five inputs are this validator's, its two pool figures
    are the formulas', and its `sources` state the two prices and the rule
    this validator used. Raises PoolMismatch naming every difference."""
    if own.price is None:
        raise ValueError("the validator's own inputs carry no spot and moving price")
    expected = {name: getattr(own, name) for name in INPUT_FIELDS}
    expected["pool_alpha_rao"] = pool_alpha_rao(own)
    expected["pool_ndollars"] = pool_ndollars(own)
    wrong = [f"{name}: the ledger says {getattr(summary, name)}, the chain gives {value}"
             for name, value in expected.items() if getattr(summary, name) != value]
    stated = dict(summary.sources)
    wrong += [f"sources.{key}: the ledger says {stated.get(key)!r}, the chain gives {value!r}"
              for key, value in own.price.sources().items() if stated.get(key) != value]
    if wrong:
        raise PoolMismatch("; ".join(wrong))
