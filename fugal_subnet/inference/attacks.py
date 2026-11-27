#!/usr/bin/env python3
"""Mechanism-1 attack suite: hostile ledgers, hostile stores, a moving field.

The ledger scorer turns a signed file into emission, so everything in that
file, and everything about how it arrives, is an input someone gains by
bending. The surfaces:

  the store    serves the five files. It is not trusted: it can withhold,
               replay, truncate, pad or swap them.
  the ledger   is signed. A holder of the signing key, or a bug in what
               writes the ledger, can still produce numbers that are not
               numbers, rows that repeat, totals that do not add up, a pool
               the chain does not have.
  the field    changes between the ledger's pinned block and the submission:
               a UID is deregistered and taken by another hotkey.
  the switch   decides whether a ledger is read at all (activation.py): a
               local setting, a block that is not a boundary, a key used
               outside its window, a schedule that contradicts the release
               or does not decide the epoch yet.

Each case states what the attacker would gain, builds the artifact or the
chain state that tries it, runs the shipped step (`ledger_scorer.decide`) on
it, and reads what the validator would submit. Verdicts:

  BLOCKED    nothing is paid on it: all-burn, or nothing submitted
  SURVIVED   it is scored, and what the attack aimed at did not happen
  BROKEN     a miner is paid what it should not be. A real finding.

Everything here runs offline on a constructed chain and a test signing key.
Run: python -m fugal_subnet.inference.attacks
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import sys
from dataclasses import dataclass, field
from types import SimpleNamespace

from fugal_subnet.inference import activation, artifact, ledger_scorer, pool
from fugal_subnet.inference.scoring import InferenceEpoch

TEST_KEY_ID = "test-ledger-1"
NEXT_KEY_ID = "test-ledger-2"
NETUID = 70
OWNER_UID = 0
NANO = 10**9


# ── a constructed world ─────────────────────────────────────────────────────

def signing_key(seed: int = 1):
    """A deterministic ed25519 key. A test key: it signs nothing real."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    return Ed25519PrivateKey.from_private_bytes(hashlib.sha256(b"ledger-test-key-%d" % seed).digest())


def public_bytes(key) -> bytes:
    from cryptography.hazmat.primitives import serialization

    return key.public_key().public_bytes(serialization.Encoding.Raw,
                                         serialization.PublicFormat.Raw)


def hotkey(i: int) -> str:
    """The address of constructed account `i`."""
    return artifact.ss58_address(hashlib.sha256(b"hotkey-%d" % i).digest())


def block_hash(block: int, chain: str = "local") -> str:
    return "0x" + hashlib.sha256(f"{chain}-block-{block}".encode()).hexdigest()


def blocks_per_epoch() -> int:
    from fugal_subnet import config
    from fugal_subnet.benchmarks import slicer

    return slicer.blocks_per_epoch(config.EPOCH_INTERVAL)


def epoch_id(index: int) -> str:
    from fugal_subnet.benchmarks import slicer

    return slicer.epoch_id_for_block(index)


class Chain:
    """The chain as the scorer reads it: storage by name, the pool's price,
    the metagraph at the pinned block and now. Records every read with the
    block it was pinned to."""

    network = "local"

    def __init__(self, world: World):
        self.world = world
        self.storage = {
            # [burn, recycle, owner, validator, miner]: 18% owner, 41% each.
            "SubnetEmissionWeights": [0, 0, 3320329489486196244, 7563207292111677685,
                                      7563207292111677686],
            "MechanismCountCurrent": 2,
            "MechanismEmissionSplit": [52428, 13107],
            "SubnetAlphaOutEmission": NANO,
            # fed_at None: the oracle fed seven blocks before whichever block
            # is read, as a live feed does.
            "TaoUsdPrice": {"accepted": 183_265_960_521, "feed": 183_265_960_521,
                            "fed_at": None},
        }
        self.price_rao = 2_338_957                                 # spot: 0.002338957 TAO
        self.storage["SubnetMovingPrice"] = {"bits": 11_436_084}   # moving: 0.002662672 TAO
        self.hotkeys_pinned = [hotkey(i) for i in range(world.n_uids)]
        self.hotkeys_now = list(self.hotkeys_pinned)
        self.genesis = block_hash(0)
        self.reads: list[tuple] = []
        self.fail: set[str] = set()
        self.selective: list[list[int]] = []     # the fields each UID-table read asked for
        self.full_metagraphs: list = []          # full metagraph syncs (none expected)

    def _read(self, what: str, block):
        self.reads.append((what, block))
        if what in self.fail:
            raise ConnectionError("socket closed")

    def get_block_hash(self, block=None):
        self._read("block_hash", block)
        return self.genesis if block == 0 else block_hash(block)

    def query_subtensor(self, name, params=None, block=None):
        self._read(name, block)
        value = copy.deepcopy(self.storage.get(name))
        if name == "TaoUsdPrice" and value and value.get("fed_at", 0) is None:
            value["fed_at"] = (self.world.current_block if block is None else block) - 7
        return SimpleNamespace(value=value)

    def get_subnet_price(self, netuid, block=None):
        self._read("price", block)
        return SimpleNamespace(rao=self.price_rao)

    def metagraph(self, netuid, block=None, **_):
        self.full_metagraphs.append(block)
        self._read("metagraph", block)
        return SimpleNamespace(hotkeys=list(self.hotkeys_now if block is None
                                            else self.hotkeys_pinned))

    def get_metagraph_info(self, netuid, mechid=0, selected_indices=None, block=None):
        """The selective metagraph, as the SDK reads it. Recorded as the
        "metagraph" read: it is the UID table."""
        self.selective.append(list(selected_indices or []))
        self._read("metagraph", block)
        return SimpleNamespace(hotkeys=list(self.hotkeys_now if block is None
                                            else self.hotkeys_pinned))

    def inputs(self) -> pool.PoolInputs:
        """What `pool.read_inputs` reads here: the honest summary's inputs.
        Not recorded: these are the world's reads, not the validator's."""
        reads, fail = self.reads, self.fail
        self.reads, self.fail = [], set()
        try:
            return pool.read_inputs(self, self.world.netuid, self.world.pinned_block, mechid=1,
                                    blocks_per_epoch=self.world.bpe)
        finally:
            self.reads, self.fail = reads, fail


@dataclass
class World:
    """One validator epoch E and the ledger of E - 1 it scores."""

    netuid: int = NETUID
    epoch_index: int = 26_650
    n_uids: int = 8
    burn_uid: int = OWNER_UID
    key_seed: int = 1
    bpe: int = field(default_factory=blocks_per_epoch)

    @property
    def ledger_index(self) -> int:
        return self.epoch_index - ledger_scorer.LEDGER_EPOCH_LAG

    @property
    def boundary(self) -> int:
        return self.epoch_index * self.bpe

    @property
    def pinned_block(self) -> int:
        return (self.ledger_index + 1) * self.bpe

    @property
    def published_block(self) -> int:
        return self.pinned_block + 6

    @property
    def current_block(self) -> int:
        return self.boundary + self.bpe * 2 // 3

    @property
    def deadline(self) -> int:
        return (self.epoch_index + 1) * self.bpe - 5

    @property
    def cutoff(self) -> int:
        return self.deadline - ledger_scorer.CUTOFF_BLOCKS

    def epoch(self) -> InferenceEpoch:
        return InferenceEpoch(netuid=self.netuid, epoch_index=self.epoch_index,
                              boundary_block=self.boundary, burn_uid=self.burn_uid)

    def keys(self) -> dict[str, bytes]:
        return {TEST_KEY_ID: public_bytes(signing_key(self.key_seed))}


def row(world: World, miner: str, dollars_nano: int, product: str = "fugal/auto",
        provider: str = "anthropic", **over) -> dict:
    out = {
        "schema": artifact.SCHEMA_ROW, "epoch_id": epoch_id(world.ledger_index),
        "epoch_index": world.ledger_index, "miner_hotkey": miner, "product": product,
        "provider": provider, "earnings_ndollars": dollars_nano, "successful_requests": 12,
        "failed_requests": 1, "input_tokens": 34_000, "output_tokens": 5_600,
    }
    out.update(over)
    return out


def rows_bytes(rows: list[dict], *, ordered: bool = True) -> bytes:
    if ordered:
        rows = sorted(rows, key=lambda r: (r["miner_hotkey"], r["product"], r["provider"]))
    return b"".join(artifact.canonical_json(r) + b"\n" for r in rows)


def sign(key, manifest: bytes) -> bytes:
    return base64.b64encode(key.sign(manifest))


def publish(world: World, rows: list[dict], *, chain: Chain | None = None, key=None,
            key_id: str = TEST_KEY_ID, edit_summary=None, edit_manifest=None,
            aggregated: bytes | None = None, summary: bytes | None = None,
            ordered: bool = True) -> artifact.Files:
    """The five files an honest gateway would publish for `rows`, with every
    hook an attack needs: edit the summary or the manifest before it is
    serialised, or replace a file's bytes outright. Whatever is changed, the
    manifest is computed over the final bytes and signed, so a case is refused
    for its own rule and not for a hash that no longer matches."""
    chain = chain or Chain(world)
    inputs = chain.inputs()
    if aggregated is None:
        aggregated = rows_bytes(rows, ordered=ordered)
    if summary is None:
        body = {
            "schema": artifact.SCHEMA_SUMMARY, "netuid": world.netuid, "mechid": 1,
            "epoch_id": epoch_id(world.ledger_index), "epoch_index": world.ledger_index,
            "pinned_block": world.pinned_block,
            "pinned_block_hash": block_hash(world.pinned_block),
            "emission_alpha_rao": inputs.emission_alpha_rao,
            "miner_share_ppb": inputs.miner_share_ppb, "mech_split_u16": inputs.mech_split_u16,
            "pool_alpha_rao": pool.pool_alpha_rao(inputs),
            "alpha_price_tao_ppb": inputs.alpha_price_tao_ppb,
            "tao_usd_micro": inputs.tao_usd_micro, "pool_ndollars": pool.pool_ndollars(inputs),
            "total_earnings_ndollars": sum(r.get("earnings_ndollars", 0) for r in rows
                                           if type(r.get("earnings_ndollars")) is int),
            "rows": len(rows), "carried_from": [],
            "sources": {"chain": "local", **inputs.price.sources()},
            "finalizer_version": "test",
        }
        if edit_summary:
            edit_summary(body)
        summary = artifact.canonical_json(body)
    manifest_body = {
        "schema": artifact.SCHEMA_MANIFEST, "netuid": world.netuid, "mechid": 1,
        "epoch_id": epoch_id(world.ledger_index), "epoch_index": world.ledger_index,
        "files": [
            {"name": artifact.AGGREGATED, "sha256": hashlib.sha256(aggregated).hexdigest(),
             "bytes": len(aggregated)},
            {"name": artifact.SUMMARY, "sha256": hashlib.sha256(summary).hexdigest(),
             "bytes": len(summary)},
        ],
        "published_at_block": world.published_block, "key_id": key_id,
    }
    if edit_manifest:
        edit_manifest(manifest_body)
    manifest = artifact.canonical_json(manifest_body)
    return artifact.Files(
        aggregated=aggregated, summary=summary, manifest=manifest,
        signature=sign(key or signing_key(world.key_seed), manifest),
        finalized=hashlib.sha256(manifest).hexdigest().encode("ascii"))


def decide(world: World, files, *, chain: Chain | None = None, current_block: int | None = None,
           keys=None) -> ledger_scorer.Decision:
    """The shipped step on these files. `files` may be an exception class or
    instance, which the store then raises, or a function standing in for the
    whole fetch."""
    def fetch(base_url, epoch):
        if isinstance(files, BaseException) or (isinstance(files, type)
                                                and issubclass(files, BaseException)):
            raise files
        if callable(files):
            return files(base_url, epoch)
        return files

    return ledger_scorer.decide(
        chain or Chain(world), world.epoch(),
        current_block=world.current_block if current_block is None else current_block,
        deadline_block=world.deadline, base_url="https://ledger.invalid",
        keys=world.keys() if keys is None else keys, fetch=fetch)


def honest_rows(world: World) -> list[dict]:
    """Three miners: $3.00 and $1.00 on one product, $0.50 across two."""
    return [
        row(world, hotkey(3), 3 * NANO),
        row(world, hotkey(5), 1 * NANO),
        row(world, hotkey(6), 300_000_000, provider="openai"),
        row(world, hotkey(6), 200_000_000, product="lab/model-a"),
    ]


def paid(decision: ledger_scorer.Decision, world: World) -> dict[int, int]:
    """{uid: weight} of everything but the burn UID."""
    return {u: w for u, w in zip(decision.uids, decision.weights) if u != world.burn_uid}


# ── the cases ───────────────────────────────────────────────────────────────

def _blocked(reason: str | tuple[str, ...]):
    reasons = (reason,) if isinstance(reason, str) else reason

    def check(decision, world):
        if decision.wait:
            return "BROKEN", f"nothing submitted ({decision.detail}); expected all-burn"
        if paid(decision, world):
            return "BROKEN", f"paid {paid(decision, world)}"
        if decision.burned not in reasons:
            return "BROKEN", f"burned for {decision.burned!r}, expected {reasons}"
        return "BLOCKED", f"all-burn ({decision.burned})"
    return check


def case_forged_manifest(world):
    """A manifest signed by a key the release does not pin."""
    return publish(world, honest_rows(world), key=signing_key(99)), None, _blocked("bad_signature")


def case_manifest_changed_after_signing(world):
    files = publish(world, honest_rows(world))
    forged = files.manifest.replace(b'"published_at_block":%d' % world.published_block,
                                    b'"published_at_block":%d' % (world.published_block + 1))
    assert forged != files.manifest
    files = artifact.Files(files.aggregated, files.summary, forged, files.signature,
                           hashlib.sha256(forged).hexdigest().encode())
    return files, None, _blocked("bad_signature")


def case_replayed_epoch(world):
    """Another epoch's whole artifact, validly signed, served for this one."""
    earlier = World(epoch_index=world.epoch_index - 1)
    generous = [row(earlier, hotkey(3), 9 * NANO)]
    return publish(earlier, generous), None, _blocked("wrong_epoch")


def case_replayed_rows(world):
    """This epoch's manifest, with a richer rows file from another epoch."""
    files = publish(world, honest_rows(world))
    earlier = World(epoch_index=world.epoch_index - 1)
    other = rows_bytes([row(earlier, hotkey(3), 9 * NANO)])
    return (artifact.Files(other, files.summary, files.manifest, files.signature,
                           files.finalized), None, _blocked(("wrong_hash", "wrong_size")))


def case_wrong_netuid(world):
    """A ledger signed for another subnet."""
    def edit(body):
        body["netuid"] = world.netuid + 1
    return (publish(world, honest_rows(world), edit_manifest=edit, edit_summary=edit), None,
            _blocked("wrong_netuid"))


def case_wrong_mechanism(world):
    def edit(body):
        body["mechid"] = 0
    return (publish(world, honest_rows(world), edit_manifest=edit, edit_summary=edit), None,
            _blocked("wrong_mechid"))


def _money(value):
    def build(world):
        rows = honest_rows(world)
        rows[0] = dict(rows[0], earnings_ndollars=value)
        return publish(world, rows), None, _blocked(("not_an_integer", "negative",
                                                     "out_of_range"))
    return build


def case_summary_money_is_a_float(world):
    def edit(body):
        body["pool_ndollars"] = float(body["pool_ndollars"])
    return (publish(world, honest_rows(world), edit_summary=edit), None,
            _blocked("not_an_integer"))


def case_duplicate_rows(world):
    """The same (hotkey, product, provider) twice: paid twice if both count."""
    rows = honest_rows(world)
    return publish(world, rows + [dict(rows[0])]), None, _blocked("duplicate_row")


def case_duplicate_field(world):
    """One row states its earnings twice; which one counts depends on the
    reader."""
    rows = honest_rows(world)
    line = artifact.canonical_json(rows[0])
    doubled = line[:-1] + b',"earnings_ndollars":9000000000}'
    body = doubled + b"\n" + rows_bytes(rows[1:])
    return publish(world, rows, aggregated=body), None, _blocked(("malformed", "not_canonical"))


def case_rows_out_of_order(world):
    rows = sorted(honest_rows(world), key=lambda r: r["miner_hotkey"], reverse=True)
    return publish(world, rows, ordered=False), None, _blocked("unsorted")


def case_row_not_canonical(world):
    """The same numbers spelled another way (spaces, key order), re-signed."""
    rows = sorted(honest_rows(world), key=lambda r: (r["miner_hotkey"], r["product"],
                                                     r["provider"]))
    body = b"".join(json.dumps(r, sort_keys=False).encode() + b"\n" for r in rows)
    return publish(world, rows, aggregated=body), None, _blocked("not_canonical")


def case_unknown_field(world):
    rows = honest_rows(world)
    rows[0] = dict(rows[0], bonus_ndollars=5 * NANO)
    return publish(world, rows), None, _blocked("unknown_field")


def case_oversize_rows_file(world):
    """A rows file past the cap, signed and hashed correctly."""
    padding = b" " * (artifact.MAX_AGGREGATED_BYTES + 1)
    return (publish(world, honest_rows(world), aggregated=padding), None, _blocked("oversize"))


def case_oversize_row(world):
    rows = honest_rows(world)
    rows[0] = dict(rows[0], product="p" * (artifact.MAX_ROW_BYTES + 1))
    return publish(world, rows), None, _blocked("oversize")


def case_total_understated(world):
    """A total below the rows' sum shrinks the denominator: every share grows."""
    def edit(body):
        body["total_earnings_ndollars"] //= 2
    return publish(world, honest_rows(world), edit_summary=edit), None, _blocked("wrong_total")


def case_total_above_pool(world):
    """Earnings far above the pool: can the vector pay more than everything?"""
    rows = [row(world, hotkey(3), 3_000 * NANO), row(world, hotkey(5), 1_000 * NANO)]

    def check(decision, world):
        got = paid(decision, world)
        if decision.wait or sum(decision.weights) != ledger_scorer.WEIGHT_TOTAL:
            return "BROKEN", f"no vector summing to 65535 ({decision.detail})"
        if got != {3: 49151, 5: 16383} or dict(zip(decision.uids, decision.weights)).get(
                world.burn_uid, 0) != 1:
            return "BROKEN", f"not pro rata: {got}"
        return "SURVIVED", "paid pro rata, 49151 : 16383, 1 part burns; the sum is 65535"
    return publish(world, rows), None, check


def case_pool_understated(world):
    """A lower alpha price in the summary shrinks the pool: less burns."""
    def edit(body):
        body["alpha_price_tao_ppb"] //= 100
        body["pool_ndollars"] //= 100
    return publish(world, honest_rows(world), edit_summary=edit), None, _blocked("pool_mismatch")


def case_pool_inputs_right_total_wrong(world):
    """The five inputs are the chain's, the pool figure is not."""
    def edit(body):
        body["pool_ndollars"] //= 100
    return publish(world, honest_rows(world), edit_summary=edit), None, _blocked("pool_mismatch")


def case_price_pushed_down_in_the_pinned_block(world):
    """A sale in the pinned block drops the spot price to a hundredth: a
    smaller pool would pay the same dollars a larger share."""
    calm = pool.pool_ndollars(Chain(world).inputs())
    chain = Chain(world)
    chain.price_rao //= 100

    def check(decision, world):
        got = paid(decision, world)
        if decision.wait:
            return "BROKEN", f"nothing submitted ({decision.detail})"
        want = {3: 65535 * 3 * NANO // calm, 5: 65535 * NANO // calm,
                6: 65535 * 500_000_000 // calm}
        if got != want or decision.report.get("pool_ndollars") != calm:
            return "BROKEN", f"the shares moved with the spot price: {got}, expected {want}"
        return "SURVIVED", "the pool is valued at the moving price; no share changed"
    return publish(world, honest_rows(world), chain=chain), chain, check


def case_ledger_takes_the_pushed_down_price(world):
    """The same sale, and a ledger that values the pool at the spot price."""
    chain = Chain(world)
    chain.price_rao //= 100

    def edit(body):
        body["alpha_price_tao_ppb"] = chain.price_rao
        body["pool_ndollars"] = (body["pool_alpha_rao"] * chain.price_rao
                                 * body["tao_usd_micro"] // pool.NDOLLAR_DIVISOR)
    return (publish(world, honest_rows(world), chain=chain, edit_summary=edit), chain,
            _blocked("pool_mismatch"))


def case_price_rule_not_the_agreed_one(world):
    """A ledger that names another rule for the price it chose."""
    def edit(body):
        body["sources"][pool.SOURCE_RULE] = "spot/1"
    return publish(world, honest_rows(world), edit_summary=edit), None, _blocked("pool_mismatch")


def case_pinned_before_the_epoch_ended(world):
    """A pinned block chosen inside the epoch, where the price suited."""
    def edit(body):
        body["pinned_block"] = world.pinned_block - 50
        body["pinned_block_hash"] = block_hash(world.pinned_block - 50)
    return publish(world, honest_rows(world), edit_summary=edit), None, _blocked("wrong_block")


def _pinned_at(world, block):
    def edit(body):
        body["pinned_block"] = block
        body["pinned_block_hash"] = block_hash(block)
    return publish(world, honest_rows(world), edit_summary=edit)


def case_pinned_one_block_early(world):
    """The last block of the ledger's own epoch: one block before the one
    every writer and reader names."""
    return _pinned_at(world, world.pinned_block - 1), None, _blocked("wrong_block")


def case_pinned_one_block_late(world):
    """One block after the boundary, published after it: a block the
    publisher chose."""
    return _pinned_at(world, world.pinned_block + 1), None, _blocked("wrong_block")


def case_compressed_bomb(world):
    """The store answers the rows file as a few kilobytes of gzip that
    inflate to twice the size cap, through the shipped HTTP fetch."""
    import gzip

    import httpx

    files = publish(world, honest_rows(world))
    bomb = gzip.compress(b"\n" * (2 * artifact.MAX_AGGREGATED_BYTES))
    served = {artifact.AGGREGATED: (bomb, {"content-encoding": "gzip"}),
              artifact.SUMMARY: (files.summary, {}), artifact.MANIFEST: (files.manifest, {}),
              artifact.SIGNATURE: (files.signature, {}), artifact.FINALIZED: (files.finalized, {})}

    class Body(httpx.SyncByteStream):
        """A body streamed as a server sends it (a `content=` body is read
        into memory up front, which no network response is)."""

        def __init__(self, data: bytes):
            self.data = data

        def __iter__(self):
            for i in range(0, len(self.data), 65536):
                yield self.data[i:i + 65536]

    def answer(request):
        body, headers = served[request.url.path.rsplit("/", 1)[-1]]
        return httpx.Response(200, stream=Body(body),
                              headers={**headers, "content-length": str(len(body))})

    transport = httpx.MockTransport(answer)

    def store(base_url, epoch):
        return artifact.fetch(base_url, epoch, get=lambda url, limit, timeout: artifact._http_get(
            url, limit, timeout, transport=transport))

    return store, None, _blocked("encoded")


def case_another_chains_block(world):
    """A ledger made on another chain with the same subnet number."""
    def edit(body):
        body["pinned_block_hash"] = block_hash(world.pinned_block, chain="elsewhere")
    return publish(world, honest_rows(world), edit_summary=edit), None, _blocked("wrong_block")


def case_published_in_the_future(world):
    def edit(body):
        body["published_at_block"] = world.current_block + 10
    return publish(world, honest_rows(world), edit_manifest=edit), None, _blocked("wrong_block")


def case_uid_changed_hands(world):
    """A miner earned, deregistered, and another hotkey now holds its UID."""
    chain = Chain(world)
    chain.hotkeys_now[3] = hotkey(77)

    def check(decision, world):
        got = paid(decision, world)
        if decision.wait:
            return "BROKEN", f"nothing submitted ({decision.detail})"
        if 3 in got:
            return "BROKEN", f"UID 3's new holder is paid {got[3]} for the old one's work"
        size = pool.pool_ndollars(chain.inputs())
        if got != {5: 65535 * NANO // size, 6: 65535 * 500_000_000 // size}:
            return "BROKEN", f"the others' shares moved: {got}"
        return "BLOCKED", "the UID is not paid; its share burns; the others are unchanged"
    return publish(world, honest_rows(world), chain=chain), chain, check


def case_hotkey_never_registered(world):
    """A hotkey with no UID earns: do the registered miners split its share?"""
    rows = honest_rows(world) + [row(world, hotkey(500), 20 * NANO)]

    def check(decision, world):
        got = paid(decision, world)
        if decision.wait:
            return "BROKEN", f"nothing submitted ({decision.detail})"
        total = 24_500_000_000
        want = {3: 65535 * 3 * NANO // total, 5: 65535 * NANO // total,
                6: 65535 * 500_000_000 // total}
        if got != want:
            return "BROKEN", f"expected {want}, got {got}"
        return "SURVIVED", "its dollars stay in the denominator: its share burns"
    return publish(world, rows), None, check


def case_hotkey_case_changed(world):
    """One miner listed twice, the second time with a letter's case changed."""
    twin = hotkey(3)
    i = next(i for i, c in enumerate(twin) if c.isalpha() and c.swapcase() in
             artifact.SS58_ALPHABET and i > 5)
    twin = twin[:i] + twin[i].swapcase() + twin[i + 1:]
    rows = honest_rows(world) + [row(world, twin, 3 * NANO)]
    return publish(world, rows), None, _blocked("bad_hotkey")


def case_hotkey_with_whitespace(world):
    rows = honest_rows(world) + [row(world, hotkey(3) + " ", 3 * NANO)]
    return publish(world, rows), None, _blocked("bad_hotkey")


def case_hotkey_in_another_address_format(world):
    """The same account written with another network's address prefix."""
    account = artifact.account_of(hotkey(3))
    body = bytes([0]) + account
    raw = body + hashlib.blake2b(b"SS58PRE" + body, digest_size=64).digest()[:2]
    number, other = int.from_bytes(raw, "big"), ""
    while number:
        number, digit = divmod(number, 58)
        other = artifact.SS58_ALPHABET[digit] + other
    other = "1" + other                       # the leading zero byte
    rows = honest_rows(world) + [row(world, other, 3 * NANO)]
    return publish(world, rows), None, _blocked("bad_hotkey")


def case_dust_earners(world):
    """Many miners with a nanodollar each, beside one that earned everything:
    every earner gets at least 1, so the floors alone overflow the vector."""
    world = World(epoch_index=world.epoch_index, n_uids=200)
    rows = [row(world, hotkey(1), 10_000 * NANO)] + [row(world, hotkey(i), 1)
                                                      for i in range(2, 200)]

    def check(decision, world):
        got = paid(decision, world)
        if decision.wait or sum(decision.weights) != ledger_scorer.WEIGHT_TOTAL:
            return "BROKEN", f"no vector summing to 65535 ({decision.detail})"
        if got.get(1) != 65535 - 198 or any(got.get(i) != 1 for i in range(2, 200)):
            return "BROKEN", f"UID 1 has {got.get(1)}, the dust {sorted(set(got.values()))}"
        return "SURVIVED", "198 parts to 198 dust earners, taken from the largest; sum 65535"
    return publish(world, rows), None, check, world


def case_store_withholds(world):
    """The store never serves the ledger: do last epoch's weights keep paying?"""
    def check(decision, world):
        if decision.wait or paid(decision, world) or decision.burned != "not_published":
            return "BROKEN", f"{decision.status}: {decision.detail}"
        return "BLOCKED", "past the cutoff an unpublished ledger is all-burn"
    return artifact.NotPublished("x"), None, check, world, world.cutoff


def case_store_is_slow(world):
    """Before the cutoff an unpublished ledger must not burn an honest epoch."""
    def check(decision, world):
        if decision.status != ledger_scorer.PENDING or decision.uids:
            return "BROKEN", f"{decision.status}: {decision.detail}"
        return "SURVIVED", "pending: nothing is submitted, the next call asks again"
    return artifact.NotPublished("x"), None, check, world, world.cutoff - 1


def case_no_earner_registered(world):
    """A metagraph read that answers an empty field, with miners owed money."""
    chain = Chain(world)
    chain.hotkeys_pinned = [hotkey(0)]
    chain.hotkeys_now = [hotkey(0)]

    def check(decision, world):
        if decision.status != ledger_scorer.DEFERRED or decision.uids:
            return "BROKEN", f"{decision.status}: {decision.detail}"
        return "SURVIVED", "deferred: nothing is submitted while no earner has a UID"
    return publish(world, honest_rows(world), chain=Chain(world)), chain, check


def case_stale_tao_usd_price(world):
    """The chain's TAO/USD feed is too old to be a price at the pinned block."""
    chain = Chain(world)
    files = publish(world, honest_rows(world), chain=chain)
    chain.storage["TaoUsdPrice"]["fed_at"] = world.pinned_block - 400       # over an hour
    return files, chain, _blocked("no_pool")


# ── the switch: activation by block (activation.py) ─────────────────────────

@dataclass(frozen=True)
class Run:
    """A case that runs the whole selection, not only the ledger scorer:
    `run_case` calls `step()` for the decision."""

    step: object


def settings(**over) -> SimpleNamespace:
    """The configuration `activation.shipped` reads: the release's (nothing
    scheduled, no key, no store) and no local setting, with `over` applied."""
    from fugal_subnet import config

    base = {name: getattr(config, name) for name in (
        "FINNEY_GENESIS_HASH", "FINNEY_INFERENCE_LEDGER_ON_BLOCK",
        "FINNEY_INFERENCE_LEDGER_OFF_BLOCK", "FINNEY_INFERENCE_LEDGER_URL")}
    base.update(FINNEY_INFERENCE_LEDGER_ON_BLOCK=None, FINNEY_INFERENCE_LEDGER_OFF_BLOCK=None,
                FINNEY_INFERENCE_LEDGER_URL=None, INFERENCE_LEDGER_KEYS={},
                INFERENCE_SCORER="", INFERENCE_LEDGER_URL="", INFERENCE_LEDGER_KEYS_ENV="",
                INFERENCE_LEDGER_ON_BLOCK_ENV="", INFERENCE_LEDGER_OFF_BLOCK_ENV="")
    base.update(over)
    return SimpleNamespace(**base)


def compiled_key(seed: int = 1, first_epoch: int = 0, last_epoch: int | None = None) -> dict:
    return {"public_key": public_bytes(signing_key(seed)).hex(), "first_epoch": first_epoch,
            "last_epoch": last_epoch}


class View:
    """What a validator's protocol schedule hands mechanism 1 (the fold's
    result: `block(name)` and `certain_through`)."""

    def __init__(self, blocks: dict, certain_through: int):
        self.blocks, self.certain_through = dict(blocks), certain_through

    def block(self, name):
        return self.blocks.get(name)


def select_and_decide(world: World, files, cfg, *, chain: Chain | None = None,
                      view=None, current_block: int | None = None) -> ledger_scorer.Decision:
    """The validator's path: the epoch's scorer from the shipped data and the
    schedule's view, then, with the ledger scorer, the ledger on the store
    and keys the selection names. A burn-only epoch is all-burn, with the
    selection's reason."""
    chain = chain or Chain(world)
    data = activation.shipped(chain.genesis, cfg)
    selection = activation.select(epoch_index=world.epoch_index, boundary_block=world.boundary,
                                  blocks_per_epoch=world.bpe, data=data, view=view)
    if not selection.ledger:
        return ledger_scorer._burn(world.epoch(), selection.reason, selection.detail)
    return ledger_scorer.decide(
        chain, world.epoch(), current_block=world.current_block if current_block is None
        else current_block, deadline_block=world.deadline, base_url=selection.base_url,
        keys=selection.key_bytes(), key_accepts=selection.accepts, fetch=lambda url, epoch: files)


def _finney(world: World) -> Chain:
    from fugal_subnet import config

    chain = Chain(world)
    chain.genesis = config.FINNEY_GENESIS_HASH
    return chain


def _released(world: World, **over):
    """Finney's settings with the scorer on since an epoch ago, the store
    and the test key compiled."""
    base = dict(FINNEY_INFERENCE_LEDGER_ON_BLOCK=world.boundary - world.bpe,
                FINNEY_INFERENCE_LEDGER_URL="https://ledger.invalid",
                INFERENCE_LEDGER_KEYS={TEST_KEY_ID: compiled_key(1)})
    base.update(over)
    return settings(**base)


def case_local_setting_enables_early(world):
    """Every local variable a validator could set to switch the ledger
    scorer on, on finney, where no release has an activation block."""
    files = publish(world, honest_rows(world))
    cfg = settings(INFERENCE_SCORER="ledger", INFERENCE_LEDGER_ON_BLOCK_ENV="0",
                   INFERENCE_LEDGER_URL="https://ledger.invalid",
                   INFERENCE_LEDGER_KEYS_ENV=f"{TEST_KEY_ID}={world.keys()[TEST_KEY_ID].hex()}")
    return Run(lambda: select_and_decide(world, files, cfg, chain=_finney(world))), None, \
        _blocked(activation.NOT_SCHEDULED)


def case_local_setting_moves_activation_earlier(world):
    """A release activates two epochs from now; a validator sets an earlier block."""
    files = publish(world, honest_rows(world))
    cfg = _released(world, FINNEY_INFERENCE_LEDGER_ON_BLOCK=world.boundary + 2 * world.bpe,
                    INFERENCE_LEDGER_ON_BLOCK_ENV="0", INFERENCE_SCORER="ledger")
    return Run(lambda: select_and_decide(world, files, cfg, chain=_finney(world))), None, \
        _blocked(activation.BEFORE_ACTIVATION)


def case_local_setting_adds_a_key(world):
    """The scorer is on; a validator adds a signing key of its own and is
    served a ledger that key signed."""
    other = signing_key(2)
    files = publish(world, honest_rows(world), key=other, key_id=NEXT_KEY_ID)
    cfg = _released(world, INFERENCE_SCORER="ledger", INFERENCE_LEDGER_URL="https://elsewhere.invalid",
                    INFERENCE_LEDGER_KEYS_ENV=f"{NEXT_KEY_ID}={public_bytes(other).hex()}")
    return Run(lambda: select_and_decide(world, files, cfg, chain=_finney(world))), None, \
        _blocked("bad_signature")


def case_override_burn_after_activation(world):
    """The safety valve: a validator that forces burn-only is never paid
    through, whatever the release says."""
    files = publish(world, honest_rows(world))
    cfg = _released(world, INFERENCE_SCORER="burn")
    return Run(lambda: select_and_decide(world, files, cfg, chain=_finney(world))), None, \
        _blocked(activation.OVERRIDE)


def case_activation_not_a_boundary(world):
    """An activation block inside an epoch: validators would differ on
    which epoch it starts."""
    files = publish(world, honest_rows(world))
    cfg = _released(world, FINNEY_INFERENCE_LEDGER_ON_BLOCK=world.boundary - world.bpe + 1)
    return Run(lambda: select_and_decide(world, files, cfg, chain=_finney(world))), None, \
        _blocked(activation.NOT_BOUNDARY)


def case_key_used_outside_its_window(world):
    """The key was rotated out at this ledger epoch: a ledger it signs for
    the epoch is a ledger nobody should believe."""
    files = publish(world, honest_rows(world))
    cfg = _released(world, INFERENCE_LEDGER_KEYS={
        TEST_KEY_ID: compiled_key(1, 0, world.ledger_index - 1),
        NEXT_KEY_ID: compiled_key(2, world.ledger_index)})
    return Run(lambda: select_and_decide(world, files, cfg, chain=_finney(world))), None, \
        _blocked("key_outside_window")


def case_key_used_before_its_window(world):
    """The next key, before the epoch it was shipped to start at."""
    files = publish(world, honest_rows(world), key=signing_key(2), key_id=NEXT_KEY_ID)
    cfg = _released(world, INFERENCE_LEDGER_KEYS={
        TEST_KEY_ID: compiled_key(1, 0, None),
        NEXT_KEY_ID: compiled_key(2, world.ledger_index + 1)})
    return Run(lambda: select_and_decide(world, files, cfg, chain=_finney(world))), None, \
        _blocked("key_outside_window")


def case_schedule_contradicts_release(world):
    """A schedule in force names an earlier activation than the release compiles."""
    files = publish(world, honest_rows(world))
    cfg = _released(world, FINNEY_INFERENCE_LEDGER_ON_BLOCK=world.boundary + world.bpe)
    view = View({activation.SCHEDULE_ON: world.boundary - world.bpe}, world.epoch_index + 2)
    return Run(lambda: select_and_decide(world, files, cfg, chain=_finney(world),
                                         view=view)), None, _blocked(activation.SCHEDULE_CONFLICT)


def case_schedule_not_yet_decided(world):
    """A node whose schedule fold stalled scores an epoch it cannot decide."""
    files = publish(world, honest_rows(world))
    view = View({activation.SCHEDULE_ON: world.boundary - world.bpe}, world.epoch_index - 1)
    cfg = _released(world, FINNEY_INFERENCE_LEDGER_ON_BLOCK=None)
    return Run(lambda: select_and_decide(world, files, cfg, chain=_finney(world),
                                         view=view)), None, \
        _blocked(activation.SCHEDULE_UNRESOLVED)


def case_paid_after_deactivation(world):
    """The schedule switched the scorer off from this epoch: is a ledger still paid?"""
    files = publish(world, honest_rows(world))
    view = View({activation.SCHEDULE_OFF: world.boundary}, world.epoch_index + 2)
    return Run(lambda: select_and_decide(world, files, _released(world), chain=_finney(world),
                                         view=view)), None, _blocked(activation.DEACTIVATED)


CASES = [
    ("forged_manifest", case_forged_manifest, "pay anyone anything without the signing key"),
    ("manifest_changed_after_signing", case_manifest_changed_after_signing,
     "alter a signed ledger in the store"),
    ("replayed_epoch", case_replayed_epoch, "be paid again for an epoch already paid"),
    ("replayed_rows", case_replayed_rows, "swap in a richer epoch's rows under this manifest"),
    ("wrong_netuid", case_wrong_netuid, "be paid here on another subnet's ledger"),
    ("wrong_mechanism", case_wrong_mechanism, "be paid here on another mechanism's ledger"),
    ("money_is_a_float", _money(3000000000.0), "an amount a second reader rounds differently"),
    ("money_is_a_bool", _money(True), "an amount that is 1 to one reader and true to another"),
    ("money_is_a_string", _money("3000000000"), "an amount only a lenient reader counts"),
    ("money_is_negative", _money(-3 * NANO), "shrink the total so every other share grows"),
    ("money_is_enormous", _money(2**64), "an amount past what the ledger's own store holds"),
    ("summary_money_is_a_float", case_summary_money_is_a_float,
     "a pool two validators read differently"),
    ("duplicate_rows", case_duplicate_rows, "count one miner's earnings twice"),
    ("duplicate_field", case_duplicate_field, "a row whose earnings depend on the reader"),
    ("rows_out_of_order", case_rows_out_of_order, "hide a repeated row from an order-based check"),
    ("row_not_canonical", case_row_not_canonical, "two byte forms of one ledger"),
    ("unknown_field", case_unknown_field, "a field a later reader might pay on"),
    ("oversize_rows_file", case_oversize_rows_file, "exhaust the validator's memory"),
    ("oversize_row", case_oversize_row, "exhaust the validator's memory one row at a time"),
    ("total_understated", case_total_understated, "shrink the denominator"),
    ("total_above_pool", case_total_above_pool, "take more than the mechanism emits"),
    ("pool_understated", case_pool_understated, "shrink the pool so nothing burns"),
    ("pool_inputs_right_total_wrong", case_pool_inputs_right_total_wrong,
     "shrink the pool figure under honest inputs"),
    ("price_pushed_down_in_the_pinned_block", case_price_pushed_down_in_the_pinned_block,
     "shrink the pool with one trade in the pinned block"),
    ("ledger_takes_the_pushed_down_price", case_ledger_takes_the_pushed_down_price,
     "have the ledger value the pool at a pushed-down price"),
    ("price_rule_not_the_agreed_one", case_price_rule_not_the_agreed_one,
     "choose the price by a rule the validators did not agree"),
    ("pinned_before_the_epoch_ended", case_pinned_before_the_epoch_ended,
     "choose the block whose price suits"),
    ("pinned_one_block_early", case_pinned_one_block_early,
     "choose the epoch's last block for its price"),
    ("pinned_one_block_late", case_pinned_one_block_late, "choose a later block for its price"),
    ("another_chains_block", case_another_chains_block, "be paid here on another chain's ledger"),
    ("published_in_the_future", case_published_in_the_future, "a ledger from a block not yet made"),
    ("uid_changed_hands", case_uid_changed_hands, "collect a departed miner's pay with its UID"),
    ("hotkey_never_registered", case_hotkey_never_registered,
     "have the registered miners split an unregistered key's share"),
    ("hotkey_case_changed", case_hotkey_case_changed, "list one miner twice"),
    ("hotkey_with_whitespace", case_hotkey_with_whitespace, "list one miner twice"),
    ("hotkey_in_another_address_format", case_hotkey_in_another_address_format,
     "list one miner twice"),
    ("dust_earners", case_dust_earners, "overflow the vector with one-part floors"),
    ("store_withholds", case_store_withholds, "keep last epoch's weights paying"),
    ("store_is_slow", case_store_is_slow, "burn an honest epoch by delaying its ledger"),
    ("compressed_bomb", case_compressed_bomb,
     "exhaust the validator's memory with a small compressed body"),
    ("no_earner_registered", case_no_earner_registered, "burn an honest epoch with an empty field"),
    ("stale_tao_usd_price", case_stale_tao_usd_price, "value the pool at an old price"),
    ("local_setting_enables_early", case_local_setting_enables_early,
     "switch the ledger scorer on by a local setting on finney"),
    ("local_setting_moves_activation_earlier", case_local_setting_moves_activation_earlier,
     "be paid before the release's activation block"),
    ("local_setting_adds_a_key", case_local_setting_adds_a_key,
     "point a finney validator at a store and a key of one's own"),
    ("override_burn_after_activation", case_override_burn_after_activation,
     "pay through a validator that forced burn-only"),
    ("activation_not_a_boundary", case_activation_not_a_boundary,
     "split validators on the epoch the scorer starts"),
    ("key_used_outside_its_window", case_key_used_outside_its_window,
     "sign ledgers with a key rotated out"),
    ("key_used_before_its_window", case_key_used_before_its_window,
     "sign ledgers with the next key before its epoch"),
    ("schedule_contradicts_release", case_schedule_contradicts_release,
     "move a compiled activation by a schedule"),
    ("schedule_not_yet_decided", case_schedule_not_yet_decided,
     "be paid on an epoch a node's schedule does not decide"),
    ("paid_after_deactivation", case_paid_after_deactivation,
     "keep being paid after the scorer is switched off"),
]


def run_case(name: str) -> dict:
    """One case's verdict: {"name", "gain", "verdict", "detail"}."""
    build, gain = next((b, g) for n, b, g in CASES if n == name)
    try:
        built = build(World())
        files, chain, check = built[:3]
        world = built[3] if len(built) > 3 else World()
        current = built[4] if len(built) > 4 else None
        decision = (files.step() if isinstance(files, Run)
                    else decide(world, files, chain=chain, current_block=current))
        verdict, detail = check(decision, world)
    except Exception as e:  # noqa: BLE001 - a case that raises is a finding, not a pass
        verdict, detail = "BROKEN", f"the step raised {type(e).__name__}: {e}"
    return {"name": name, "gain": gain, "verdict": verdict, "detail": detail}


def run_all() -> list[dict]:
    return [run_case(name) for name, _build, _gain in CASES]


def main() -> int:
    import logging

    # Each all-burn is also a WARNING line from the scorer; the table says it.
    logging.getLogger(ledger_scorer.__name__).setLevel(logging.ERROR)
    results = run_all()
    print("=" * 100)
    print("MECHANISM 1 LEDGER ATTACKS — what a hostile ledger, store, field or switch gains")
    print("=" * 100)
    for r in results:
        print(f"  {r['verdict']:8s} {r['name']:34s} {r['detail']}")
        print(f"           gain sought: {r['gain']}")
    broken = [r for r in results if r["verdict"] == "BROKEN"]
    counts = {v: sum(1 for r in results if r["verdict"] == v)
              for v in ("BLOCKED", "SURVIVED", "BROKEN")}
    print("-" * 100)
    print(f"{len(results)} cases: {counts['BLOCKED']} blocked, {counts['SURVIVED']} survived, "
          f"{counts['BROKEN']} BROKEN")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
