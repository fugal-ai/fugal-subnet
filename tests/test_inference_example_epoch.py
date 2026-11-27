"""The gateway's example epoch, read by this repository's verifier and scorer.

`tests/fixtures/inference_example_epoch/` holds the five files the gateway's
finalizer wrote for one constructed epoch (netuid 70, epoch index 26700, id
`e00026700`, 360-block epochs, pinned block 9612360, published at 9612363),
copied byte for byte. Everything else under `tests/test_inference_scorer*.py`
runs on artifacts this repository builds for itself; here the two sides meet
on bytes neither wrote for the other. If one of these tests fails, the
fixture is not what gets edited: the failing check and what each side
expected is a difference in the contract, to be settled there.

The artifact is signed with a TEST key. It signs nothing real, no release
pins it, and it is pinned only inside these tests.

WHAT IS NOT CHECKED HERE: that the summary's pinned block hash and its five
pool inputs are a chain's. The fixture's chain is a fake one, so there is no
block 9612360 with that hash to read. The scorer's chain-equality step is
stubbed and only that: `Reads.pinned_block_hash` is given the summary's own
hash, and `Reads.pool` is built from the summary's own inputs. So the pool
checks below hold the summary's internal arithmetic (the two pool figures
recomputed from its inputs, the price as the larger of the two in `sources`),
not that a chain says the same. `tests/test_inference_scorer_pool.py` holds
the chain reads on a constructed chain.
"""
import dataclasses
import hashlib
import json
import pathlib

import pytest

from fugal_subnet.benchmarks.slicer import epoch_id_for_block
from fugal_subnet.inference import artifact, ledger_scorer, pool
from fugal_subnet.inference.artifact import Files, Refused

FIXTURE = pathlib.Path(__file__).resolve().parent / "fixtures" / "inference_example_epoch"

# The test key the example was signed with (public half), and its id: the
# first 16 hex characters of the sha256 of the raw 32-byte public key.
TEST_PUBLIC_KEY = bytes.fromhex("4f6c926f7f2a5cf257fd306090aad0c507935e73cab0db7f35aba90758958f40")
TEST_KEY_ID = "e31b0b79aa2a87dc"

NETUID = 70
EPOCH_INDEX = 26700
EPOCH_ID = "e00026700"
BLOCKS_PER_EPOCH = 360
PINNED_BLOCK = 9612360
PUBLISHED_AT_BLOCK = 9612363

# sha256 of each file as copied. A checkout that rewrote a line ending fails
# here, by name, before it fails as a signature.
FILE_SHA256 = {
    "aggregated.jsonl": "ba80423c0f1beead9314e7578d3aa48c7b730f3098105860a05cf5c10dd18c47",
    "epoch_summary.json": "c4f0cfc01956e625260160edb2379ade7e81281ca24aa605ee3bf3facc7d1f10",
    "manifest.json": "58f9fd6353395f60f4410d66938b427efee59b701f092cd4175b24ada6d44a86",
    "manifest.sig": "326cb90514743d13ab8d4aad491781efa5b34dff2c6bf19a687d1dc1d749c280",
    "_FINALIZED": "d83223df303841190b98ba86dd0c097d33ae703dc8c45dfa0bce1a8391fe6abe",
}

# The three hotkeys of the example's rows (the chain SDK's well-known
# development accounts) and what each earned, in nanodollars.
ALICE = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"   # two rows
BOB = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"     # one row
CHARLIE = "5FLSigC9HGRKVhB9FiEo4Y3koPsNmBmLJbpXg2mp1hXcS59Y"  # one row, earned nothing
EARNED = {ALICE: 3734567 + 7000000, BOB: 3333333, CHARLIE: 0}
TOTAL = 14067900
POOL_ALPHA_RAO = 29520164736
POOL_NDOLLARS = 14405160157


def _read(name: str) -> bytes:
    return (FIXTURE / name).read_bytes()


def _files(**replace) -> Files:
    data = {"aggregated": _read("aggregated.jsonl"), "summary": _read("epoch_summary.json"),
            "manifest": _read("manifest.json"), "signature": _read("manifest.sig"),
            "finalized": _read("_FINALIZED")}
    data.update(replace)
    return Files(**data)


def _verify(files: Files | None = None, **over):
    kw = {"keys": {TEST_KEY_ID: TEST_PUBLIC_KEY}, "netuid": NETUID, "epoch_index": EPOCH_INDEX,
          "epoch_id_of": epoch_id_for_block}
    kw.update(over)
    return artifact.verify(_files() if files is None else files, **kw)


# ── the bytes ───────────────────────────────────────────────────────────────

def test_the_fixture_is_the_five_files_as_they_were_written():
    assert sorted(p.name for p in FIXTURE.iterdir()) == sorted(FILE_SHA256)
    for name, digest in FILE_SHA256.items():
        assert hashlib.sha256(_read(name)).hexdigest() == digest, name
    # The forms the two sides have to agree on, stated once: one row per line
    # with a newline after each, and no newline after the summary, the
    # manifest, the signature or the sha256 in _FINALIZED.
    assert _read("aggregated.jsonl").endswith(b"}\n")
    assert _read("aggregated.jsonl").count(b"\n") == 4
    for name in ("epoch_summary.json", "manifest.json", "manifest.sig", "_FINALIZED"):
        assert b"\n" not in _read(name), name
    assert len(_read("_FINALIZED")) == 64 and len(_read("manifest.sig")) == 88


def test_the_key_id_is_the_first_16_hex_of_the_public_keys_sha256():
    assert hashlib.sha256(TEST_PUBLIC_KEY).hexdigest()[:16] == TEST_KEY_ID
    assert json.loads(_read("manifest.json"))["key_id"] == TEST_KEY_ID
    assert artifact.parse_keys(f"{TEST_KEY_ID}={TEST_PUBLIC_KEY.hex()}") == {
        TEST_KEY_ID: TEST_PUBLIC_KEY}


def test_the_epoch_id_is_the_one_source_of_epoch_ids():
    assert epoch_id_for_block(EPOCH_INDEX) == EPOCH_ID
    assert EPOCH_INDEX * BLOCKS_PER_EPOCH == PINNED_BLOCK - BLOCKS_PER_EPOCH


# ── the verifier ────────────────────────────────────────────────────────────

def test_the_verifier_believes_the_example():
    """Signature, _FINALIZED, both hashes and sizes, the schemas and the
    stricter integer checks, the canonical row order, the row count and the
    total: `artifact.verify` holds all of them or raises."""
    ledger = _verify()
    assert (ledger.netuid, ledger.epoch_index, ledger.epoch_id) == (NETUID, EPOCH_INDEX, EPOCH_ID)
    assert ledger.key_id == TEST_KEY_ID
    assert ledger.published_at_block == PUBLISHED_AT_BLOCK
    assert ledger.manifest_sha256 == FILE_SHA256["manifest.json"]
    assert ledger.manifest_sha256.encode() == _read("_FINALIZED")
    summary = ledger.summary
    assert summary.pinned_block == PINNED_BLOCK
    assert summary.carried_from == ("e00026699",)
    assert (summary.rows, len(ledger.rows)) == (4, 4)
    assert summary.total_earnings_ndollars == TOTAL
    assert sum(row.earnings_ndollars for row in ledger.rows) == TOTAL
    assert ledger.earnings() == EARNED


def test_the_manifest_states_the_two_files_hashes_and_sizes():
    manifest = json.loads(_read("manifest.json"))
    listed = {f["name"]: (f["sha256"], f["bytes"]) for f in manifest["files"]}
    assert sorted(listed) == ["aggregated.jsonl", "epoch_summary.json"]
    for name, (digest, size) in listed.items():
        assert hashlib.sha256(_read(name)).hexdigest() == digest == FILE_SHA256[name]
        assert len(_read(name)) == size
    assert (manifest["netuid"], manifest["mechid"], manifest["epoch_id"],
            manifest["epoch_index"]) == (NETUID, 1, EPOCH_ID, EPOCH_INDEX)
    assert _read("manifest.json") == artifact.canonical_json(manifest)


def test_every_row_is_canonical_and_the_rows_are_in_order():
    lines = _read("aggregated.jsonl").split(b"\n")
    assert lines[-1] == b""
    rows = [json.loads(line) for line in lines[:-1]]
    for line, row in zip(lines, rows):
        assert line == artifact.canonical_json(row)
        assert all(type(row[k]) is int and row[k] >= 0 for k in artifact.ROW_AMOUNTS)
        assert set(row) == artifact.ROW_FIELDS
    order = [(r["miner_hotkey"], r["product"], r["provider"]) for r in rows]
    assert order == sorted(order) and len(set(order)) == len(order)
    assert sum(r["earnings_ndollars"] for r in rows) == TOTAL
    summary = json.loads(_read("epoch_summary.json"))
    assert _read("epoch_summary.json") == artifact.canonical_json(summary)
    assert (summary["rows"], summary["total_earnings_ndollars"]) == (len(rows), TOTAL)


def _flip(data: bytes, at: int) -> bytes:
    return data[:at] + bytes([data[at] ^ 1]) + data[at + 1:]


TAMPERED = {
    "another key under the same id": (
        lambda: _files(), {"keys": {TEST_KEY_ID: hashlib.sha256(b"not the key").digest()}},
        "bad_signature"),
    "no pinned key": (lambda: _files(), {"keys": {}}, "no_pinned_key"),
    "a signature of other bytes": (
        lambda: _files(signature=_read("manifest.sig")[:-4] + b"AAA="), {}, "bad_signature"),
    "a second newline after the signature": (
        lambda: _files(signature=_read("manifest.sig") + b"\n\n"), {}, "bad_signature"),
    "_FINALIZED names another manifest": (
        lambda: _files(finalized=b"0" * 64), {}, "not_finalized"),
    "one byte of the manifest moved": (
        lambda: _files(manifest=_flip(_read("manifest.json"), 20)), {}, "not_finalized"),
    "one digit of a row's earnings moved": (
        lambda: _files(aggregated=_flip(_read("aggregated.jsonl"), 25)), {}, "wrong_hash"),
    "a row dropped": (
        lambda: _files(aggregated=_read("aggregated.jsonl").split(b"\n", 1)[1]), {},
        "wrong_size"),
    "one byte of the summary moved": (
        lambda: _files(summary=_flip(_read("epoch_summary.json"), 30)), {}, "wrong_hash"),
    "the summary with a newline added": (
        lambda: _files(summary=_read("epoch_summary.json") + b"\n"), {}, "wrong_size"),
}


@pytest.mark.parametrize("case", sorted(TAMPERED))
def test_the_checks_are_live_on_these_bytes(case):
    """The example passes because it is right, not because nothing looks."""
    make, over, reason = TAMPERED[case]
    with pytest.raises(Refused) as refused:
        _verify(make(), **over)
    assert refused.value.reason == reason


@pytest.mark.parametrize("over", [{"netuid": 71}, {"epoch_index": EPOCH_INDEX + 1},
                                  {"epoch_index": EPOCH_INDEX - 1}, {"mechid": 0}])
def test_the_example_is_this_subnets_this_mechanisms_and_this_epochs_only(over):
    with pytest.raises(Refused):
        _verify(**over)


# ── the pool, from the summary's own inputs ─────────────────────────────────

def _own_inputs(summary) -> pool.PoolInputs:
    """The summary's five inputs as if this validator had read them. A stand-in
    for `pool.read_inputs`, which needs the chain the fixture does not have."""
    sources = dict(summary.sources)
    return pool.PoolInputs(
        emission_alpha_rao=summary.emission_alpha_rao, miner_share_ppb=summary.miner_share_ppb,
        mech_split_u16=summary.mech_split_u16, alpha_price_tao_ppb=summary.alpha_price_tao_ppb,
        tao_usd_micro=summary.tao_usd_micro,
        price=pool.AlphaPrice(spot_ppb=int(sources[pool.SOURCE_SPOT]),
                              moving_ppb=int(sources[pool.SOURCE_MOVING])))


def test_the_pool_figures_are_the_formulas_of_the_summarys_own_inputs():
    summary = _verify().summary
    # the formulas, written out (fugal_subnet/inference/pool.py's docstring)
    alpha = summary.emission_alpha_rao * summary.miner_share_ppb // 10**9 \
        * summary.mech_split_u16 // 65535
    ndollars = alpha * summary.alpha_price_tao_ppb * summary.tao_usd_micro // 10**15
    assert (summary.emission_alpha_rao, summary.miner_share_ppb, summary.mech_split_u16,
            summary.alpha_price_tao_ppb, summary.tao_usd_micro) == (
        360_000_000_000, 410_002_288, 13107, 2_662_671, 183_265_960)
    assert alpha == summary.pool_alpha_rao == POOL_ALPHA_RAO
    assert ndollars == summary.pool_ndollars == POOL_NDOLLARS
    # and through the module the scorer uses
    own = _own_inputs(summary)
    assert pool.pool_alpha_rao(own) == POOL_ALPHA_RAO
    assert pool.pool_ndollars(own) == POOL_NDOLLARS
    pool.check(summary, own)


def test_the_alpha_price_is_the_larger_of_the_two_in_sources():
    summary = _verify().summary
    sources = dict(summary.sources)
    assert sources[pool.SOURCE_RULE] == pool.PRICE_RULE == "max_spot_moving/1"
    # both parts are decimal strings of integers, in the price's own unit
    spot, moving = sources[pool.SOURCE_SPOT], sources[pool.SOURCE_MOVING]
    assert (spot, moving) == ("2338957", "2662671")
    assert summary.alpha_price_tao_ppb == max(int(spot), int(moving)) == 2_662_671
    # a summary that took the smaller one is not this pool
    with pytest.raises(ValueError):
        pool.PoolInputs(
            emission_alpha_rao=summary.emission_alpha_rao,
            miner_share_ppb=summary.miner_share_ppb, mech_split_u16=summary.mech_split_u16,
            alpha_price_tao_ppb=int(spot), tao_usd_micro=summary.tao_usd_micro,
            price=pool.AlphaPrice(spot_ppb=int(spot), moving_ppb=int(moving)))


# ── the weights ─────────────────────────────────────────────────────────────

BURN_UID = 0
# A made-up metagraph, UIDs 0 to 5: three more development accounts that are
# in no row, and the example's three hotkeys at UIDs 3, 5 and 2.
DAVE = "5DAAnrj7VHTznn2AWBemMuyBwZWs6FNFjdyVXUeYum3PTXFy"       # holds the burn UID
EVE = "5HGjWAeFDfFCWPsjFQdVV2Msvz2XtMktvgocEZcCj68kUMaw"
FERDIE = "5CiPPseXPECbkjWCa6MnjNokrgYjMqmKndv2rSnekmSK2DjL"
METAGRAPH = (DAVE, EVE, CHARLIE, ALICE, FERDIE, BOB)
NOBODY = artifact.ss58_address(hashlib.sha256(b"an account in no row").digest())


def _reads(ledger, hotkeys_pinned=METAGRAPH, hotkeys_now=METAGRAPH, **over):
    """The validator's reads, with the chain-equality step stubbed (see the
    module's docstring): the hash and the pool inputs are the summary's own."""
    kw = {"current_block": PUBLISHED_AT_BLOCK + 40, "blocks_per_epoch": BLOCKS_PER_EPOCH,
          "pinned_block_hash": ledger.summary.pinned_block_hash,
          "pool": _own_inputs(ledger.summary), "hotkeys_pinned": tuple(hotkeys_pinned),
          "hotkeys_now": tuple(hotkeys_now)}
    kw.update(over)
    return ledger_scorer.Reads(**kw)


def test_the_weight_vector_sums_to_65535_and_the_unearned_part_burns():
    """The pool ($14.405160157) is larger than what was earned ($0.0140679),
    so the denominator is the pool: Alice 65535 * 10734567 // 14405160157 =
    48, Bob 65535 * 3333333 // 14405160157 = 15, Charlie earned nothing and
    gets nothing, and the other 65472 parts go to the burn UID."""
    ledger = _verify()
    uids, weights, report = ledger_scorer.score(ledger, _reads(ledger), BURN_UID)
    assert (uids, weights) == ([0, 3, 5], [65472, 48, 15])
    assert sum(weights) == 65535 == ledger_scorer.WEIGHT_TOTAL
    assert all(type(w) is int and w >= 1 for w in weights)
    assert weights[0] == 65535 - 65535 * EARNED[ALICE] // POOL_NDOLLARS \
        - 65535 * EARNED[BOB] // POOL_NDOLLARS
    assert report["denominator_ndollars"] == POOL_NDOLLARS
    assert report["total_earnings_ndollars"] == TOTAL
    assert (report["hotkeys_earning"], report["uids_paid"]) == (2, 2)
    assert report["unregistered_ndollars"] == 0
    assert report["ledger_epoch"] == EPOCH_ID and report["key_id"] == TEST_KEY_ID


def test_the_whole_scorer_gives_the_same_vector_from_the_bytes():
    ledger = _verify()
    uids, weights, _report = ledger_scorer.score_files(
        _files(), keys={TEST_KEY_ID: TEST_PUBLIC_KEY}, reads=_reads(ledger), netuid=NETUID,
        epoch_index=EPOCH_INDEX, burn_uid=BURN_UID, epoch_id_of=epoch_id_for_block)
    assert (uids, weights) == ([0, 3, 5], [65472, 48, 15])


def test_a_hotkey_without_its_uid_is_not_paid_and_its_share_burns():
    ledger = _verify()
    # Bob is not in the metagraph
    gone = tuple(NOBODY if h == BOB else h for h in METAGRAPH)
    uids, weights, report = ledger_scorer.score(ledger, _reads(ledger, gone, gone), BURN_UID)
    assert (uids, weights) == ([0, 3], [65487, 48]) and sum(weights) == 65535
    assert report["unregistered_ndollars"] == EARNED[BOB]
    # Alice held UID 3 at the pinned block and holds another now
    moved = (DAVE, ALICE, CHARLIE, EVE, FERDIE, BOB)
    uids, weights, _report = ledger_scorer.score(ledger, _reads(ledger, METAGRAPH, moved),
                                                 BURN_UID)
    assert (uids, weights) == ([0, 5], [65520, 15]) and sum(weights) == 65535


def test_the_stubbed_step_is_one_the_scorer_does_make():
    """What these tests stand in for is enforced when the reads are real: a
    chain whose block has another hash, or whose pool inputs differ, refuses
    the ledger."""
    ledger = _verify()
    with pytest.raises(ledger_scorer.BlockRefused):
        ledger_scorer.score(ledger, _reads(ledger, pinned_block_hash="0x" + "11" * 32), BURN_UID)
    own = _own_inputs(ledger.summary)
    other = pool.PoolInputs(
        emission_alpha_rao=own.emission_alpha_rao, miner_share_ppb=own.miner_share_ppb,
        mech_split_u16=own.mech_split_u16, alpha_price_tao_ppb=own.alpha_price_tao_ppb,
        tao_usd_micro=own.tao_usd_micro + 1, price=own.price)
    with pytest.raises(pool.PoolMismatch):
        ledger_scorer.score(ledger, _reads(ledger, pool=other), BURN_UID)


def test_the_examples_blocks_are_ones_its_epoch_can_have():
    """The pinned block is the first block of the epoch after the ledger's
    (rule 5 of the pool's shared rules: exactly that block), and it was
    published three blocks after it. One block either side is refused."""
    ledger = _verify()
    boundary = (EPOCH_INDEX + 1) * BLOCKS_PER_EPOCH
    assert (boundary, ledger.summary.pinned_block, ledger.published_at_block) == (
        9612360, PINNED_BLOCK, PUBLISHED_AT_BLOCK)
    ledger_scorer.check_blocks(ledger, PUBLISHED_AT_BLOCK, BLOCKS_PER_EPOCH)
    with pytest.raises(ledger_scorer.BlockRefused):
        ledger_scorer.check_blocks(ledger, PUBLISHED_AT_BLOCK - 1, BLOCKS_PER_EPOCH)
    for pinned in (PINNED_BLOCK - 1, PINNED_BLOCK + 1):
        moved = dataclasses.replace(ledger, summary=dataclasses.replace(ledger.summary,
                                                                         pinned_block=pinned))
        with pytest.raises(ledger_scorer.BlockRefused):
            ledger_scorer.check_blocks(moved, PUBLISHED_AT_BLOCK, BLOCKS_PER_EPOCH)
