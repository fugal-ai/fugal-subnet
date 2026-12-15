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


def _check_reads(ledger, reads: Reads) -> None:
    from fugal_subnet.inference import pool

    check_blocks(ledger, reads.current_block, reads.blocks_per_epoch)
    if str(reads.pinned_block_hash).lower() != ledger.summary.pinned_block_hash:
        raise BlockRefused(f"the chain's block {ledger.summary.pinned_block} does not have the "
                           "ledger's hash")
    pool.check(ledger.summary, reads.pool)


def score(ledger, reads: Reads, burn_uid: int, earnings: Mapping[str, int] | None = None
          ) -> tuple[list[int], list[int], dict]:
    """(uids, weights, report) for a verified ledger and this validator's own
    chain reads. Pure. Raises BlockRefused, pool.PoolMismatch or Deferred.

    `earnings` (nanodollars by hotkey), when given, replaces the rows' own:
    the receipt-backed dollars (receipts.backed), never more than the rows'.
    The denominator is the ledger's either way, so what is not backed burns."""
    _check_reads(ledger, reads)

    source = ledger.earnings() if earnings is None else earnings
    by_hotkey = {h: e for h, e in source.items() if e > 0}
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
    if earnings is not None:
        report["backed_ndollars"] = sum(by_hotkey.values())
        report["unregistered_ndollars"] = sum(by_hotkey.values()) - paid
    return uids, vector, report


def score_combined(parts, burn_uid: int, primary_pool: int) -> tuple[list[int], list[int], dict]:
    """(uids, weights, report) for more than one ledger in one epoch: the
    outage window, where a ledger published too late for its own epoch is
    paid in the next. `parts` is [(ledger, reads, backed earnings by hotkey)].
    Each ledger is capped by its own pool,

        c_k(hotkey) = backed_k(hotkey) * pool_k // max(pool_k, total_k)

    and the vector is sum_k c_k by UID over max(primary_pool, sum of every c),
    `primary_pool` being the pool of the newest ledger scored. Pure. Raises
    what `score` raises."""
    by_uid: dict[int, int] = {}
    claimed = 0
    report = {"ledgers": []}
    for ledger, reads, backed_by_hotkey in parts:
        _check_reads(ledger, reads)
        pool_k = ledger.summary.pool_ndollars
        cap = max(pool_k, ledger.summary.total_earnings_ndollars)
        uid_of = uid_table(reads.hotkeys_pinned, reads.hotkeys_now)
        for hotkey, amount in backed_by_hotkey.items():
            if amount <= 0:
                continue
            c = amount * pool_k // cap if cap else 0
            claimed += c
            if hotkey in uid_of and c > 0:
                by_uid[uid_of[hotkey]] = by_uid.get(uid_of[hotkey], 0) + c
        report["ledgers"].append({"ledger_epoch": ledger.epoch_id,
                                  "manifest_sha256": ledger.manifest_sha256,
                                  "pool_ndollars": pool_k,
                                  "total_earnings_ndollars": ledger.summary.total_earnings_ndollars})
    if claimed and not by_uid:
        raise Deferred("hotkeys earned and none holds a UID")
    denominator = max(int(primary_pool), claimed)
    uids, vector = weights(by_uid, denominator, burn_uid)
    report.update({"denominator_ndollars": denominator, "claimed_ndollars": claimed,
                   "uids_paid": len(by_uid)})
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
           keys=None, fetch=None, key_accepts=None, base_urls=None, receipts: bool = False,
           fetch_bundle=None, relay_verdict=None, receipts_on_block: int | None = None
           ) -> Decision:
    """Mechanism 1's vector for the validator's `epoch`, from the ledger of
    the epoch before it. Never raises: anything unforeseen is all-burn.

    `base_url`, `keys` and `fetch` default to the configured store, the keys
    pinned for this chain and `artifact.fetch`. `key_accepts(key_id,
    ledger_epoch)`, when given, says whether the key that signed may sign for
    the ledger's epoch (`activation.Selection.accepts`); a ledger signed
    outside its key's window is refused (all-burn, `key_outside_window`).

    `base_urls`, when given, are the stores tried in order (the first that
    serves a ledger that verifies is used); `base_url` alone is one store.
    With `receipts` (activation.Selection.receipts) only receipt-backed dollars
    are paid and a late ledger is paid in the next epoch (`_receipts_step`);
    `fetch_bundle` and `relay_verdict(doc, intermediates, hotkey, td_pubkey)`
    default to `receipts.fetch` and `attested.verify`. `receipts_on_block` is
    the receipts activation block: a late ledger is paid only when its own
    on-time epoch was already under receipts (None: no such guard).
    """
    try:
        if base_urls is None and base_url is not None:
            base_urls = (base_url,)
        return _decide(subtensor, epoch, int(current_block), int(deadline_block), base_urls, keys,
                       fetch, key_accepts, receipts, fetch_bundle, relay_verdict,
                       receipts_on_block)
    except Exception as e:  # noqa: BLE001 - a scorer that fails pays nobody
        try:
            return _burn(epoch, "scorer_error", f"{type(e).__name__}: {e}")
        except Exception:  # noqa: BLE001 - not even the burn UID is usable: the caller burns
            raise RuntimeError("the ledger scorer could not form a vector") from None


class _NoLedger(Exception):
    """No store served a ledger that verifies: `status` is PENDING (try again)
    or a refusal reason (burn)."""

    def __init__(self, status: str, reason: str, detail: str):
        super().__init__(detail)
        self.status, self.reason, self.detail = status, reason, detail


def _fetch_verified(stores, epoch_id: str, index: int, *, keys, netuid: int, fetch):
    """(ledger, store) from the first store that serves a ledger of `index`
    that verifies. Raises _NoLedger: a refusal when any store refused (the
    first refusal), else "unavailable" when any store could not be read, else
    "not published"."""
    from fugal_subnet.benchmarks import slicer
    from fugal_subnet.inference import artifact

    refusal = unavailable = None
    for store in stores:
        try:
            files = (fetch or artifact.fetch)(store, epoch_id)
            ledger = artifact.verify(files, keys=keys, netuid=netuid, epoch_index=index,
                                     epoch_id_of=slicer.epoch_id_for_block)
        except artifact.NotPublished:
            continue
        except artifact.Unavailable as e:
            unavailable = unavailable or str(e)
            continue
        except artifact.Refused as e:
            refusal = refusal or e
            continue
        return ledger, store
    if refusal is not None:
        raise _NoLedger(WEIGHTS, refusal.reason, refusal.detail)
    if unavailable is not None:
        raise _NoLedger(PENDING, "store_unavailable",
                        f"the ledger store could not be read ({unavailable})")
    raise _NoLedger(PENDING, "not_published", f"the ledger of {epoch_id} is not published")


def _decide(subtensor, epoch, current_block, deadline_block, base_urls, keys, fetch,
            key_accepts=None, receipts=False, fetch_bundle=None, relay_verdict=None,
            receipts_on_block=None) -> Decision:
    from fugal_subnet import config
    from fugal_subnet.benchmarks import slicer
    from fugal_subnet.inference import pool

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

    if not base_urls or keys is None:
        from fugal_subnet.inference import activation, artifact

        genesis = _genesis_hash(subtensor)
        if not base_urls:
            data = activation.shipped(genesis)
            base_urls = data.base_urls or (data.base_url,)
        if keys is None:
            keys = artifact.pinned_keys(genesis)
    base_urls = tuple(u for u in base_urls if u)
    if not base_urls or not keys:
        return _burn(epoch, "not_configured", "the ledger scorer needs a store URL and a pinned "
                                              "signing key; this validator has "
                                              f"{'a' if base_urls else 'no'} URL and "
                                              f"{len(keys)} key(s)", here)

    past_cutoff = current_block >= deadline_block - CUTOFF_BLOCKS

    def not_yet(status: str, reason: str, detail: str) -> Decision:
        if past_cutoff:
            return _burn(epoch, reason, f"{detail}; the cutoff (block "
                                        f"{deadline_block - CUTOFF_BLOCKS}) has passed", here)
        return Decision(status, f"{reason}: {detail}", report=dict(here))

    if receipts:
        return _receipts_step(subtensor, epoch, current_block=current_block,
                              deadline_block=deadline_block, past_cutoff=past_cutoff,
                              base_urls=base_urls, keys=keys, fetch=fetch,
                              key_accepts=key_accepts, fetch_bundle=fetch_bundle,
                              relay_verdict=relay_verdict, not_yet=not_yet, here=here,
                              blocks_per_epoch=blocks_per_epoch,
                              receipts_on_block=receipts_on_block)

    try:
        ledger, _store = _fetch_verified(base_urls, epoch_id, index, keys=keys, netuid=netuid,
                                         fetch=fetch)
    except _NoLedger as e:
        if e.status == PENDING:
            return not_yet(PENDING, e.reason, e.detail)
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


# ── receipts and the outage window ──────────────────────────────────────────

def late_cutoff(validator_epoch: int, blocks_per_epoch: int) -> int:
    """The last block a ledger of `validator_epoch - 1` may be published at
    and still count as on time: that epoch's cutoff (its weights deadline,
    five blocks before the next boundary, less CUTOFF_BLOCKS). A ledger
    published after it is paid in the next epoch instead."""
    return (int(validator_epoch) + 1) * int(blocks_per_epoch) - 5 - CUTOFF_BLOCKS


class _Wait(Exception):
    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason, self.detail = reason, detail


def _backed(subtensor, ledger, store, *, keys, past_cutoff: bool, fetch_bundle, relay_verdict
            ) -> tuple[dict[str, int], dict]:
    """The receipt-backed dollars of a verified ledger, by hotkey, and a
    report. Raises _Wait while the bundle or a relay's collateral cannot be
    read and the cutoff has not passed."""
    from fugal_subnet.inference import artifact, receipts

    report: dict = {}
    try:
        files = (fetch_bundle or receipts.fetch)(store, ledger.epoch_id)
    except artifact.Unavailable as e:
        if not past_cutoff:
            raise _Wait("bundle_unavailable", f"the receipt bundle could not be read ({e})") \
                from None
        files, report["bundle"] = None, "unavailable at the cutoff"
    except artifact.Refused as e:
        files, report["bundle"] = None, f"refused ({e.reason})"
    bundle = receipts.EMPTY
    if files is None:
        report.setdefault("bundle", "absent")
    else:
        try:
            bundle = receipts.verify(files, ledger=ledger, keys=keys)
            report["bundle"] = "verified"
        except artifact.Refused as e:
            report["bundle"] = f"refused ({e.reason}): {e.detail}"
    if report["bundle"] != "verified":
        logger.warning("Mechanism 1 ledger %s: receipt bundle %s; no dollar is receipt-backed",
                       ledger.epoch_id, report["bundle"])

    verdicts: dict[tuple[str, str], bool] = {}
    waiting, grace = [], []
    if relay_verdict is None:
        relay_verdict = _default_relay_verdict(subtensor, ledger.epoch_index)
    for hotkey, td in sorted(bundle.keys_used()):
        doc = bundle.relays.get((hotkey, td))
        if doc is None:
            verdicts[(hotkey, td)] = False
            continue
        verdict = relay_verdict(doc.attestation_info, doc.tpm_intermediates, hotkey, td)
        if getattr(verdict, "unverifiable", False):
            waiting.append(f"{hotkey[:8]}/{td[:8]}: {verdict.reason}")
        if getattr(verdict, "grace_base", ""):
            grace.append(verdict.grace_base)
            logger.warning("Mechanism 1: relay %s of %s accepted on unpinned cloud firmware "
                           "(base %s); pin it in the next release", td[:16], hotkey,
                           verdict.grace_base)
        verdicts[(hotkey, td)] = bool(verdict.ok)
    if waiting and not past_cutoff:
        raise _Wait("relay_unverifiable", "; ".join(waiting))
    by_hotkey, leaf_report = receipts.backed(ledger, bundle,
                                             lambda h, t: verdicts.get((h, t), False))
    report.update(leaf_report)
    report["relay_keys"] = len(verdicts)
    report["relay_keys_attested"] = sum(verdicts.values())
    if grace:
        report["firmware_grace_bases"] = sorted(set(grace))
    return by_hotkey, report


def _default_relay_verdict(subtensor, ledger_epoch_index: int):
    from fugal_subnet import config
    from fugal_subnet.inference import activation, attested

    finney = activation.is_finney(_genesis_hash(subtensor), config.FINNEY_GENESIS_HASH)
    approved = attested.approved_entries("finney" if finney else "test", finney=finney)
    for problem in attested.readiness():
        logger.error("Mechanism 1: this validator cannot verify relay attestations: %s; every "
                     "receipt-backed dollar burns on this validator", problem)

    def verdict(doc, intermediates, hotkey, td):
        return attested.verify(doc, intermediates, hotkey=hotkey, td_pubkey=td,
                               approved=approved, allow_mock=not finney,
                               epoch=int(ledger_epoch_index))
    return verdict


def _receipts_step(subtensor, epoch, *, current_block, deadline_block, past_cutoff, base_urls,
                   keys, fetch, key_accepts, fetch_bundle, relay_verdict, not_yet, here,
                   blocks_per_epoch, receipts_on_block=None) -> Decision:
    """The epoch's vector with receipts checked: the ledger of the epoch
    before, plus the one before that if it was published too late for its own
    epoch (late_cutoff), each paying only its receipt-backed dollars."""
    from fugal_subnet.benchmarks import slicer
    from fugal_subnet.inference import pool

    netuid = int(epoch.netuid)
    index = ledger_epoch(epoch.epoch_index)
    epoch_id = slicer.epoch_id_for_block(index)

    def accepted(ledger) -> bool:
        return key_accepts is None or key_accepts(ledger.key_id, ledger.epoch_index)

    primary = store = None
    try:
        primary, store = _fetch_verified(base_urls, epoch_id, index, keys=keys, netuid=netuid,
                                         fetch=fetch)
    except _NoLedger as e:
        if e.status != PENDING:
            return _burn(epoch, e.reason, e.detail, here)
        if not past_cutoff:
            return not_yet(PENDING, e.reason, e.detail)
        missing = e
    if primary is not None and not accepted(primary):
        return _burn(epoch, "key_outside_window", f"key {primary.key_id!r} does not sign for "
                                                  f"ledger epoch {primary.epoch_index}", here)
    if primary is not None and primary.published_at_block > late_cutoff(epoch.epoch_index,
                                                                         blocks_per_epoch):
        # Published after this epoch's cutoff: the next epoch pays it, once.
        missing = _NoLedger(PENDING, "published_late", f"ledger {epoch_id} was published at "
                                                       f"block {primary.published_at_block}, "
                                                       "after this epoch's cutoff; the next "
                                                       "epoch pays it")
        primary = None

    parts = []
    if primary is not None:
        try:
            check_blocks(primary, current_block, blocks_per_epoch)
            reads = read_chain(subtensor, primary, netuid=netuid, current_block=current_block,
                               blocks_per_epoch=blocks_per_epoch)
        except BlockRefused as e:
            return _burn(epoch, "wrong_block", str(e), here)
        except pool.PoolUnavailable as e:
            return _burn(epoch, "no_pool", str(e), here)
        except Exception as e:  # noqa: BLE001 - a chain read that failed is "not just now"
            return not_yet(PENDING, "chain_unavailable",
                           f"a chain read failed ({type(e).__name__})")
        try:
            backed_primary, receipt_report = _backed(
                subtensor, primary, store, keys=keys, past_cutoff=past_cutoff,
                fetch_bundle=fetch_bundle, relay_verdict=relay_verdict)
        except _Wait as e:
            return not_yet(PENDING, e.reason, e.detail)
        parts.append((primary, reads, backed_primary, receipt_report))

    try:
        late = _late_part(subtensor, epoch, index - 1, current_block=current_block,
                          base_urls=base_urls, keys=keys, fetch=fetch, accepted=accepted,
                          fetch_bundle=fetch_bundle, relay_verdict=relay_verdict,
                          blocks_per_epoch=blocks_per_epoch, past_cutoff=past_cutoff,
                          receipts_on_block=receipts_on_block, primary=primary)
    except _Wait as e:
        return not_yet(PENDING, e.reason, e.detail)
    if late is not None:
        parts.append(late)
    if not parts:
        return _burn(epoch, missing.reason, f"{missing.detail}; the cutoff (block "
                                            f"{deadline_block - CUTOFF_BLOCKS}) has passed", here)

    try:
        if len(parts) == 1 and parts[0][0] is primary:
            uids, vector, report = score(primary, parts[0][1], int(epoch.burn_uid),
                                         earnings=parts[0][2])
        else:
            uids, vector, report = score_combined([(p[0], p[1], p[2]) for p in parts],
                                                  int(epoch.burn_uid),
                                                  parts[0][0].summary.pool_ndollars)
            report["ledger_epoch"] = parts[0][0].epoch_id
    except BlockRefused as e:
        return _burn(epoch, "wrong_block", str(e), here)
    except pool.PoolMismatch as e:
        return _burn(epoch, "pool_mismatch", str(e), here)
    except Deferred as e:
        return not_yet(DEFERRED, "no_registered_earner", str(e))
    report["receipts"] = {p[0].epoch_id: p[3] for p in parts}
    if late is not None:
        report["late_ledger"] = late[0].epoch_id
    burn_weight = dict(zip(uids, vector)).get(int(epoch.burn_uid), 0)
    logger.info("Mechanism 1 ledger %s scored with receipts: %s", report.get("ledger_epoch"),
                report)
    return Decision(WEIGHTS, f"ledger {report.get('ledger_epoch')} (receipts checked"
                             + (f", late ledger {late[0].epoch_id} included" if late else "")
                             + f"): {report['uids_paid']} UID(s) paid, {burn_weight} of "
                             f"{WEIGHT_TOTAL} to the burn UID",
                    tuple(uids), tuple(vector), report=report)


def _late_part(subtensor, epoch, index: int, *, current_block, base_urls, keys, fetch, accepted,
               fetch_bundle, relay_verdict, blocks_per_epoch, past_cutoff=True,
               receipts_on_block=None, primary=None):
    """(ledger, reads, backed, report) of the ledger `index` (two epochs
    back) when it was published after its own epoch's cutoff, so the epoch
    before paid nothing for it; else None.

    A store that cannot be read is "ask again" (_Wait) until the cutoff, as
    for the epoch's own ledger, so validators do not split on a transient
    error. Left out: a ledger whose on-time epoch was before the receipts
    block (validators on an earlier release never pay it late, so neither
    does this one), and one the newer ledger already carries."""
    from fugal_subnet.benchmarks import slicer

    if index < 0:
        return None
    on_time_epoch = int(epoch.epoch_index) - 1
    if receipts_on_block is not None and on_time_epoch * blocks_per_epoch < receipts_on_block:
        return None
    late_id = slicer.epoch_id_for_block(index)
    if primary is not None and late_id in primary.summary.carried_from:
        return None
    netuid = int(epoch.netuid)
    try:
        late, store = _fetch_verified(base_urls, late_id, index, keys=keys, netuid=netuid,
                                      fetch=fetch)
    except _NoLedger as e:
        if e.status == PENDING and e.reason == "store_unavailable" and not past_cutoff:
            raise _Wait("late_ledger_unavailable", e.detail) from None
        return None
    except Exception as e:  # noqa: BLE001 - the late ledger is optional
        logger.info("Mechanism 1: the ledger two epochs back was not read (%s)",
                    type(e).__name__)
        return None
    if late.published_at_block <= late_cutoff(on_time_epoch, blocks_per_epoch):
        return None                      # on time: the epoch before scored it
    if not accepted(late):
        return None
    try:
        check_blocks(late, current_block, blocks_per_epoch)
        reads = read_chain(subtensor, late, netuid=netuid, current_block=current_block,
                           blocks_per_epoch=blocks_per_epoch)
        backed_late, receipt_report = _backed(subtensor, late, store, keys=keys,
                                              past_cutoff=True, fetch_bundle=fetch_bundle,
                                              relay_verdict=relay_verdict)
    except Exception as e:  # noqa: BLE001 - the late ledger is optional
        logger.warning("Mechanism 1: late ledger %s left out (%s: %s)", late.epoch_id,
                       type(e).__name__, e)
        return None
    logger.info("Mechanism 1: ledger %s was published late (block %s); paid this epoch",
                late.epoch_id, late.published_at_block)
    return late, reads, backed_late, receipt_report


def _genesis_hash(subtensor) -> str | None:
    """The chain's genesis hash, or None when it cannot be read (and then
    only compiled keys count, as on finney)."""
    try:
        return str(subtensor.get_block_hash(0) or "") or None
    except Exception:  # noqa: BLE001 - unknown chain: the strict answer
        return None
