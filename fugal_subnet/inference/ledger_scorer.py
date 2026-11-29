"""Mechanism 1's weights from the signed ledger: dollars served, in integers.

In the validator's epoch E the ledger scored is the one of epoch E - 1 (the
last one that has ended; `LEDGER_EPOCH_LAG`). From its rows and its pool:

    denominator = max(pool_ndollars, total_earnings_ndollars)
    w_i         = 65535 * earnings_i // denominator   (at least 1 if earnings_i > 0)
    burn        = 65535 - sum(w_i)                    -> the burn UID

A miner is paid a dollar of emission for a dollar served while the pool
covers what was served, pro rata when it does not, and what nobody earned
burns. The vector is integers that sum to exactly 65535; no float is used
anywhere on this path.

Who is paid. A hotkey is paid only if it holds a UID at the ledger's pinned
block and holds the same UID now. A hotkey with no UID then, or whose UID has
since gone to someone else, gets nothing; its dollars stay in the
denominator, so its share burns instead of being spread over the others.

Three layers, the first two pure:

`weights`        earnings by UID and a denominator -> the integer vector.
`score`          verified ledger + the validator's own chain reads (`Reads`)
                 -> the vector, `Deferred`, or an exception that names the
                 rule that failed. `score_files` runs `artifact.verify` first:
                 the whole scorer as one pure function of the artifact's
                 bytes and the pinned reads.
`decide`         the step `mech1.epoch_step` calls. It fetches, reads the
                 chain, and turns every outcome into one of three: a vector
                 to submit, "pending" (not published yet, or the store or the
                 chain could not be read just now: submit nothing, ask
                 again), "deferred" (no earning hotkey is in the metagraph:
                 submit nothing, ask again). It never raises.

Failure pays nobody. A ledger that is not published by the cutoff
(`CUTOFF_BLOCKS` before the epoch's weights deadline), or that fails its
signature, a hash, the schema, a row check or the pool check, is answered
with all-burn, so last epoch's weights do not keep paying. So is any error
this module did not foresee.
"""
from __future__ import annotations

import heapq
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

WEIGHT_TOTAL = 65535
# The validator's epoch E scores the ledger of epoch E - LEDGER_EPOCH_LAG.
LEDGER_EPOCH_LAG = 1
# A ledger not usable this many blocks before the epoch's weights deadline is
# answered with all-burn.
CUTOFF_BLOCKS = 30

WEIGHTS = "weights"
PENDING = "pending"
DEFERRED = "deferred"
# The selective metagraph's hotkey field (the SDK's
# `SelectiveMetagraphIndex.Hotkeys`): the UID table is read as that one field,
# not as a full metagraph sync.
HOTKEYS_FIELD = 52


class Deferred(Exception):
    """Miners earned, and none of them is in the metagraph: more likely a
    read that went wrong than a field that left. Nothing is submitted until
    the cutoff."""


class BlockRefused(ValueError):
    """The ledger's blocks are not ones this epoch's ledger can have."""


@dataclass(frozen=True)
class Reads:
    """What the validator read from the chain for one ledger. With the
    artifact's bytes, everything `score` depends on."""

    current_block: int
    blocks_per_epoch: int
    pinned_block_hash: str            # the chain's hash of the summary's pinned block
    pool: object                      # pool.PoolInputs, this validator's own, at that block
    hotkeys_pinned: tuple[str, ...]   # the hotkey of each UID at the pinned block
    hotkeys_now: tuple[str, ...]      # and now


@dataclass(frozen=True)
class Decision:
    """What `decide` answers. `status` WEIGHTS carries the vector to submit;
    PENDING and DEFERRED carry none."""

    status: str
    detail: str
    uids: tuple[int, ...] = ()
    weights: tuple[int, ...] = ()
    burned: str = ""                  # why everything burns, when a failure made it so
    report: dict = field(default_factory=dict)

    @property
    def wait(self) -> bool:
        return self.status != WEIGHTS


# ── the integer vector ──────────────────────────────────────────────────────

def weights(earnings: Mapping[int, int], denominator: int,
            burn_uid: int) -> tuple[list[int], list[int]]:
    """(uids, weights): `earnings` (nanodollars by UID) over `denominator`,
    in parts of 65535, what is left to `burn_uid`. Sorted by UID; the weights
    are positive integers that sum to exactly 65535.

    `denominator` is at least the sum of `earnings` (it also counts what
    hotkeys without a UID earned). Every UID that earned gets at least 1.
    When those floors push the total past 65535, the excess is taken one
    part at a time from the largest weight, so no miner ends below one that
    earned less.
    """
    if type(burn_uid) is not int or burn_uid < 0:
        raise ValueError(f"burn UID {burn_uid!r} is not a UID")
    if type(denominator) is not int or denominator < 0:
        raise ValueError("the denominator is a non-negative integer")
    earned: dict[int, int] = {}
    for uid, amount in earnings.items():
        if type(uid) is not int or uid < 0:
            raise ValueError(f"{uid!r} is not a UID")
        if type(amount) is not int or amount < 0:
            raise ValueError(f"UID {uid}: {amount!r} is not an amount of nanodollars")
        if amount:
            earned[uid] = amount
    if sum(earned.values()) > denominator:
        raise ValueError("the earnings sum to more than the denominator")
    if len(earned) > WEIGHT_TOTAL:
        raise ValueError("more earning UIDs than parts of weight")

    out = {uid: max(1, WEIGHT_TOTAL * amount // denominator) for uid, amount in earned.items()}
    excess = sum(out.values()) - WEIGHT_TOTAL
    if excess > 0:
        # Largest weight first; of equal weights the one that earned least,
        # then the highest UID.
        heap = [(-w, earned[uid], -uid) for uid, w in out.items()]
        heapq.heapify(heap)
        for _ in range(excess):
            negative, amount, minus_uid = heapq.heappop(heap)
            heapq.heappush(heap, (negative + 1, amount, minus_uid))
        out = {-minus_uid: -negative for negative, _amount, minus_uid in heap}
    burn = WEIGHT_TOTAL - sum(out.values())
    if burn:
        out[burn_uid] = out.get(burn_uid, 0) + burn
    uids = sorted(out)
    vector = [out[uid] for uid in uids]
    if sum(vector) != WEIGHT_TOTAL or min(vector) < 1:
        raise AssertionError("the weight vector does not sum to 65535")
    return uids, vector


def all_burn(burn_uid: int) -> tuple[list[int], list[int]]:
    return weights({}, 0, burn_uid)


# ── the pure scorer ─────────────────────────────────────────────────────────

def ledger_epoch(epoch_index: int) -> int:
    """The ledger epoch the validator's epoch `epoch_index` scores."""
    return int(epoch_index) - LEDGER_EPOCH_LAG


def check_blocks(ledger, current_block: int, blocks_per_epoch: int) -> None:
    """The ledger's pinned block is exactly the first block of the epoch
    after its own (the boundary block: one block every writer and reader
    names alike, so a publisher cannot pick the block whose price suits, and
    a recent one a node without an archive still keeps); it was published at
    or after that block, and not in the future."""
    boundary = (ledger.epoch_index + 1) * int(blocks_per_epoch)
    pinned, published = ledger.summary.pinned_block, ledger.published_at_block
    if pinned != boundary:
        raise BlockRefused(f"pinned block {pinned} is not the first block after the ledger's "
                           f"epoch ({boundary})")
    if published < pinned:
        raise BlockRefused(f"published at block {published}, before its pinned block {pinned}")
    if published > int(current_block):
        raise BlockRefused(f"published at block {published}, after the chain's block "
                           f"{current_block}")


def uid_table(hotkeys_pinned, hotkeys_now) -> dict[str, int]:
    """{hotkey: UID} for the hotkeys that hold the same UID at the pinned
    block and now. A hotkey that appears under two UIDs in one read is in
    neither answer: that is not a metagraph."""
    def table(hotkeys) -> dict[str, int]:
        out: dict[str, int] = {}
        doubled = set()
        for uid, hotkey in enumerate(hotkeys):
            if hotkey in out:
                doubled.add(hotkey)
            out[hotkey] = uid
        return {h: u for h, u in out.items() if h not in doubled and type(h) is str and h}

    then, now = table(hotkeys_pinned), table(hotkeys_now)
    return {hotkey: uid for hotkey, uid in then.items() if now.get(hotkey) == uid}


def score(ledger, reads: Reads, burn_uid: int) -> tuple[list[int], list[int], dict]:
    """(uids, weights, report) for a verified ledger and this validator's own
    chain reads. Pure. Raises BlockRefused, pool.PoolMismatch or Deferred."""
    from fugal_subnet.inference import pool

    check_blocks(ledger, reads.current_block, reads.blocks_per_epoch)
    if str(reads.pinned_block_hash).lower() != ledger.summary.pinned_block_hash:
        raise BlockRefused(f"the chain's block {ledger.summary.pinned_block} does not have the "
                           "ledger's hash")
    pool.check(ledger.summary, reads.pool)

    by_hotkey = {h: e for h, e in ledger.earnings().items() if e > 0}
    total = ledger.summary.total_earnings_ndollars
    denominator = max(ledger.summary.pool_ndollars, total)
    uid_of = uid_table(reads.hotkeys_pinned, reads.hotkeys_now)
    by_uid = {uid_of[h]: e for h, e in by_hotkey.items() if h in uid_of}
    if by_hotkey and not by_uid:
        raise Deferred(f"{len(by_hotkey)} hotkey(s) earned and none holds a UID")
    uids, vector = weights(by_uid, denominator, burn_uid)
    paid = sum(by_uid.values())
    report = {
        "ledger_epoch": ledger.epoch_id, "manifest_sha256": ledger.manifest_sha256,
        "key_id": ledger.key_id, "pinned_block": ledger.summary.pinned_block,
        "pool_ndollars": ledger.summary.pool_ndollars, "total_earnings_ndollars": total,
        "denominator_ndollars": denominator, "hotkeys_earning": len(by_hotkey),
        "uids_paid": len(by_uid), "unregistered_ndollars": total - paid,
    }
    return uids, vector, report


def score_files(files, *, keys, reads: Reads, netuid: int, epoch_index: int, burn_uid: int,
                epoch_id_of) -> tuple[list[int], list[int], dict]:
    """The whole scorer as one pure function: the artifact's bytes, the
    pinned keys and the validator's reads in, the integer vector out.
    `epoch_index` is the ledger's epoch. Raises what `artifact.verify` and
    `score` raise."""
    from fugal_subnet.inference import artifact

    ledger = artifact.verify(files, keys=keys, netuid=netuid, epoch_index=epoch_index,
                             epoch_id_of=epoch_id_of)
    return score(ledger, reads, burn_uid)


# ── the step ────────────────────────────────────────────────────────────────

def _burn(epoch, reason: str, detail: str, report: dict | None = None) -> Decision:
    uids, vector = all_burn(int(epoch.burn_uid))
    logger.warning("Mechanism 1 ledger: all-burn this epoch (%s): %s", reason, detail)
    return Decision(WEIGHTS, f"all-burn ({reason}): {detail}", tuple(uids), tuple(vector),
                    burned=reason, report=dict(report or {}))


def _hotkeys(metagraph) -> tuple[str, ...]:
    return tuple(_address(h) for h in list(getattr(metagraph, "hotkeys", None) or []))


def _address(hotkey) -> str:
    """A hotkey as its address. A runtime call can hand an account back as
    its 32 bytes (or those bytes wrapped once) instead of the address."""
    from fugal_subnet.inference import artifact

    if isinstance(hotkey, (tuple, list)) and len(hotkey) == 1 \
            and isinstance(hotkey[0], (tuple, list, bytes)):
        hotkey = hotkey[0]
    if isinstance(hotkey, (tuple, list, bytes, bytearray)) and len(hotkey) == 32:
        try:
            return artifact.ss58_address(bytes(hotkey))
        except (TypeError, ValueError):
            pass
    return str(hotkey)


def _uid_table_at(subtensor, netuid: int, block):
    """The hotkey of each UID at `block` (None: the head), as the selective
    metagraph's one hotkey field: the lightest read that gives hotkey to UID."""
    return subtensor.get_metagraph_info(netuid, selected_indices=[HOTKEYS_FIELD], block=block)


def read_chain(subtensor, ledger, *, netuid: int, current_block: int,
               blocks_per_epoch: int) -> Reads:
    """This validator's own reads for `ledger`: the pinned block's hash, the
    pool inputs and the UID table at that block, and the UID table now.

    A node that no longer keeps the pinned block can answer an empty UID
    table for it instead of an error; a subnet with miners to pay has UIDs,
    so an empty table there is read from the archive, or the read fails."""
    from fugal_subnet import chain_reads
    from fugal_subnet.inference import pool

    block = ledger.summary.pinned_block
    block_hash = subtensor.get_block_hash(block)
    if not block_hash:
        raise ConnectionError(f"the chain gave no hash for block {block}")
    inputs = pool.read_inputs(subtensor, netuid, block, mechid=1,
                              blocks_per_epoch=blocks_per_epoch)
    then = chain_reads.pinned(subtensor, block, lambda s: _uid_table_at(s, netuid, block),
                              what="Mechanism 1 UID table", refused=lambda got: not _hotkeys(got))
    return Reads(current_block=int(current_block), blocks_per_epoch=int(blocks_per_epoch),
                 pinned_block_hash=str(block_hash), pool=inputs, hotkeys_pinned=_hotkeys(then),
                 hotkeys_now=_hotkeys(_uid_table_at(subtensor, netuid, None)))


def decide(subtensor, epoch, *, current_block: int, deadline_block: int, base_url=None,
           keys=None, fetch=None, key_accepts=None) -> Decision:
    """Mechanism 1's vector for the validator's `epoch`, from the ledger of
    the epoch before it. Never raises: anything unforeseen is all-burn.

    `base_url`, `keys` and `fetch` default to the configured store, the keys
    pinned for this chain and `artifact.fetch`. `key_accepts(key_id,
    ledger_epoch)`, when given, says whether the key that signed may sign for
    the ledger's epoch (`activation.Selection.accepts`); a ledger signed
    outside its key's window is refused (all-burn, `key_outside_window`).
    """
    try:
        return _decide(subtensor, epoch, int(current_block), int(deadline_block), base_url, keys,
                       fetch, key_accepts)
    except Exception as e:  # noqa: BLE001 - a scorer that fails pays nobody
        try:
            return _burn(epoch, "scorer_error", f"{type(e).__name__}: {e}")
        except Exception:  # noqa: BLE001 - not even the burn UID is usable: the caller burns
            raise RuntimeError("the ledger scorer could not form a vector") from None


def _decide(subtensor, epoch, current_block, deadline_block, base_url, keys, fetch,
            key_accepts=None) -> Decision:
    from fugal_subnet import config
    from fugal_subnet.benchmarks import slicer
    from fugal_subnet.inference import artifact, pool

    netuid = int(epoch.netuid)
    blocks_per_epoch = slicer.blocks_per_epoch(config.EPOCH_INTERVAL)
    if int(epoch.boundary_block) != int(epoch.epoch_index) * blocks_per_epoch:
        return _burn(epoch, "epoch_mismatch", "the epoch's boundary block is not its index "
                                              "times the blocks per epoch")
    index = ledger_epoch(epoch.epoch_index)
    if index < 0:
        return _burn(epoch, "no_ledger", "no epoch precedes this one")
    epoch_id = slicer.epoch_id_for_block(index)
    here = {"ledger_epoch": epoch_id}

    if base_url is None or keys is None:
        from fugal_subnet.inference import activation

        genesis = _genesis_hash(subtensor)
        if base_url is None:
            base_url = activation.shipped(genesis).base_url
        if keys is None:
            keys = artifact.pinned_keys(genesis)
    if not base_url or not keys:
        return _burn(epoch, "not_configured", "the ledger scorer needs a store URL and a pinned "
                                              "signing key; this validator has "
                                              f"{'a' if base_url else 'no'} URL and "
                                              f"{len(keys)} key(s)", here)

    past_cutoff = current_block >= deadline_block - CUTOFF_BLOCKS

    def not_yet(status: str, reason: str, detail: str) -> Decision:
        if past_cutoff:
            return _burn(epoch, reason, f"{detail}; the cutoff (block "
                                        f"{deadline_block - CUTOFF_BLOCKS}) has passed", here)
        return Decision(status, f"{reason}: {detail}", report=dict(here))

    try:
        files = (fetch or artifact.fetch)(base_url, epoch_id)
    except artifact.NotPublished:
        return not_yet(PENDING, "not_published", f"the ledger of {epoch_id} is not published")
    except artifact.Unavailable as e:
        return not_yet(PENDING, "store_unavailable", f"the ledger store could not be read ({e})")
    except artifact.Refused as e:
        return _burn(epoch, e.reason, e.detail, here)

    try:
        ledger = artifact.verify(files, keys=keys, netuid=netuid, epoch_index=index,
                                 epoch_id_of=slicer.epoch_id_for_block)
    except artifact.Refused as e:
        return _burn(epoch, e.reason, e.detail, here)
    if key_accepts is not None and not key_accepts(ledger.key_id, ledger.epoch_index):
        return _burn(epoch, "key_outside_window", f"key {ledger.key_id!r} does not sign for "
                                                  f"ledger epoch {ledger.epoch_index}", here)

    try:
        # Before any chain read: a ledger whose blocks are impossible is
        # refused for that, not for a read that could not be served.
        check_blocks(ledger, current_block, blocks_per_epoch)
        reads = read_chain(subtensor, ledger, netuid=netuid, current_block=current_block,
                           blocks_per_epoch=blocks_per_epoch)
    except BlockRefused as e:
        return _burn(epoch, "wrong_block", str(e), here)
    except pool.PoolUnavailable as e:
        return _burn(epoch, "no_pool", str(e), here)
    except Exception as e:  # noqa: BLE001 - a chain read that failed is "not just now"
        return not_yet(PENDING, "chain_unavailable", f"a chain read failed ({type(e).__name__})")

    try:
        uids, vector, report = score(ledger, reads, int(epoch.burn_uid))
    except BlockRefused as e:
        return _burn(epoch, "wrong_block", str(e), here)
    except pool.PoolMismatch as e:
        return _burn(epoch, "pool_mismatch", str(e), here)
    except Deferred as e:
        return not_yet(DEFERRED, "no_registered_earner", str(e))
    burn_weight = dict(zip(uids, vector)).get(int(epoch.burn_uid), 0)
    logger.info("Mechanism 1 ledger %s scored: %s", epoch_id, report)
    return Decision(WEIGHTS, f"ledger {epoch_id}: {report['uids_paid']} UID(s) paid, "
                             f"{burn_weight} of {WEIGHT_TOTAL} to the burn UID",
                    tuple(uids), tuple(vector), report=report)


def _genesis_hash(subtensor) -> str | None:
    """The chain's genesis hash, or None when it cannot be read (and then
    only compiled keys count, as on finney)."""
    try:
        return str(subtensor.get_block_hash(0) or "") or None
    except Exception:  # noqa: BLE001 - unknown chain: the strict answer
        return None
