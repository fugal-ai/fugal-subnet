"""The receipt check (v0.17.0): receipt-backed dollars, the outage window, the
store list, the ledger key rotation, and the relay attestation check.

The property the release rests on: when every receipt is valid, the vector is
exactly the one a validator on an earlier release computes from the v1 ledger
alone. Only receipt-less or bad-receipt dollars differ, and they burn.
"""
from __future__ import annotations

import base64
import hashlib
from dataclasses import replace
from types import SimpleNamespace

import pytest

from fugal_subnet.inference import activation, artifact, attested, ledger_scorer, receipts
from fugal_subnet.inference import attacks as suite

NANO = suite.NANO


# ── a relay, its receipts, the bundle ───────────────────────────────────────

def td_key(i: int):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    return Ed25519PrivateKey.from_private_bytes(hashlib.sha256(b"relay-td-%d" % i).digest())


def td_hex(i: int) -> str:
    return suite.public_bytes(td_key(i)).hex()


def receipt(world, miner: str, request_id: str, *, relay: int, provider: str = "anthropic",
            epoch_index: int | None = None, signer=None, **over) -> tuple[bytes, bytes]:
    body = {
        "schema": receipts.SCHEMA_RECEIPT, "relay_version": "2.0.0", "hotkey": miner,
        "td_pubkey": td_hex(relay),
        "epoch_index": world.ledger_index if epoch_index is None else epoch_index,
        "request_id": request_id, "provider": provider, "upstream_host": "api.example",
        "model_requested": "m", "model_echo": "m", "streamed": True, "status": 200,
        "input_tokens": 1000, "output_tokens": 200, "cache_read_input_tokens": 300,
        "cache_creation_input_tokens": 0, "body_sha256": "ab" * 32, "body_bytes": 4096,
        "ts": 1_765_000_000,
    }
    body.update(over)
    payload = artifact.canonical_json(body)
    signature = (signer or td_key(relay)).sign(receipts.RECEIPT_DOMAIN + payload)
    return payload, signature


def leaf(world, miner, request_id, earnings, *, relay, product="fugal/auto",
         provider="anthropic", **over) -> dict:
    payload, signature = receipt(world, miner, request_id, relay=relay, provider=provider, **over)
    return {"schema": receipts.SCHEMA_LEAF, "miner_hotkey": miner, "product": product,
            "provider": provider, "request_id": request_id, "earnings_ndollars": earnings,
            "receipt": base64.b64encode(payload).decode(),
            "signature": base64.b64encode(signature).decode()}


def relay_line(miner: str, relay: int) -> dict:
    return {"schema": receipts.SCHEMA_RELAY, "miner_hotkey": miner, "td_pubkey": td_hex(relay),
            "attestation_info": _doc(miner, td_hex(relay)), "tpm_intermediates": []}


def bundle(world, ledger_files, leaves, relays, *, key=None, edit=None) -> receipts.Files:
    leaves = sorted(leaves, key=lambda x: (x["miner_hotkey"], x["request_id"]))
    lines = [artifact.canonical_json(x) for x in leaves]
    body_r = b"".join(x + b"\n" for x in lines)
    relays = sorted(relays, key=lambda x: (x["miner_hotkey"], x["td_pubkey"]))
    body_l = b"".join(artifact.canonical_json(x) + b"\n" for x in relays)
    miners = []
    for hk in sorted({x["miner_hotkey"] for x in leaves}):
        idx = [i for i, x in enumerate(leaves) if x["miner_hotkey"] == hk]
        miners.append({"miner_hotkey": hk, "leaves": len(idx),
                       "earnings_ndollars": sum(leaves[i]["earnings_ndollars"] for i in idx),
                       "merkle_root": receipts.merkle_root(lines[i] for i in idx)})
    manifest = {
        "schema": receipts.SCHEMA_RECEIPTS_MANIFEST, "netuid": world.netuid, "mechid": 1,
        "epoch_id": suite.epoch_id(world.ledger_index), "epoch_index": world.ledger_index,
        "key_id": suite.TEST_KEY_ID,
        "ledger_manifest_sha256": hashlib.sha256(ledger_files.manifest).hexdigest(),
        "files": [{"name": receipts.RECEIPTS, "sha256": hashlib.sha256(body_r).hexdigest(),
                   "bytes": len(body_r)},
                  {"name": receipts.RELAYS, "sha256": hashlib.sha256(body_l).hexdigest(),
                   "bytes": len(body_l)}],
        "miners": miners,
    }
    if edit:
        edit(manifest)
    raw = artifact.canonical_json(manifest)
    return receipts.Files(receipts=body_r, relays=body_l, manifest=raw,
                          signature=suite.sign(key or suite.signing_key(world.key_seed), raw))


def honest_leaves(world) -> list[dict]:
    """Leaves that sum exactly to `suite.honest_rows`: miner 3 split over two
    requests, one relay per miner."""
    h3, h5, h6 = suite.hotkey(3), suite.hotkey(5), suite.hotkey(6)
    return [
        leaf(world, h3, "r-3a", 2 * NANO, relay=3),
        leaf(world, h3, "r-3b", 1 * NANO, relay=3),
        leaf(world, h5, "r-5a", 1 * NANO, relay=5),
        leaf(world, h6, "r-6a", 300_000_000, relay=6, provider="openai"),
        leaf(world, h6, "r-6b", 200_000_000, relay=6, product="lab/model-a"),
    ]


def honest_relays() -> list[dict]:
    return [relay_line(suite.hotkey(i), i) for i in (3, 5, 6)]


def mock_verdict(doc, intermediates, hotkey, td):
    return attested.verify(doc, intermediates, hotkey=hotkey, td_pubkey=td,
                           approved=attested.Approved({}, frozenset()), allow_mock=True)


def binding_free_verdict(doc, intermediates, hotkey, td):
    """Accepts a relay line whose document names the hotkey and key: the
    receipt tests are about receipts, the attestation tests are below."""
    ok = doc.get("hotkey") == hotkey and doc.get("td_pubkey") == td
    return attested.Verdict(ok, "test")


def decide_receipts(world, ledgers: dict, bundles: dict, *, chain=None, current_block=None,
                    verdict=binding_free_verdict, base_urls=("https://ledger.invalid",)):
    """The receipts step with stores that serve `ledgers` / `bundles` by
    epoch id (a missing id: not published)."""
    def fetch(url, epoch_id):
        got = ledgers.get(epoch_id)
        if got is None:
            raise artifact.NotPublished(epoch_id)
        if isinstance(got, BaseException) or isinstance(got, type):
            raise got
        return got

    def fetch_bundle(url, epoch_id):
        got = bundles.get(epoch_id)
        if isinstance(got, BaseException) or isinstance(got, type):
            raise got
        return got

    return ledger_scorer.decide(
        chain or suite.Chain(world), world.epoch(),
        current_block=world.current_block if current_block is None else current_block,
        deadline_block=world.deadline, base_urls=base_urls, keys=world.keys(),
        fetch=fetch, receipts=True, fetch_bundle=fetch_bundle, relay_verdict=verdict)


@pytest.fixture
def world():
    return suite.World()


@pytest.fixture
def honest(world):
    files = suite.publish(world, suite.honest_rows(world))
    return files, bundle(world, files, honest_leaves(world), honest_relays())


def eid(world, back: int = 0) -> str:
    return suite.epoch_id(world.ledger_index - back)


# ── Merkle ──────────────────────────────────────────────────────────────────

def _rfc6962(items):
    if len(items) == 1:
        return hashlib.sha256(b"\x00" + items[0]).digest()
    k = 1
    while k * 2 < len(items):
        k *= 2
    return hashlib.sha256(b"\x01" + _rfc6962(items[:k]) + _rfc6962(items[k:])).digest()


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 8, 9, 13])
def test_the_merkle_root_is_rfc6962_and_every_audit_path_leads_to_it(n):
    items = [b"leaf-%d" % i for i in range(n)]
    root = receipts.merkle_root(items)
    assert root == _rfc6962(items).hex()
    for i in range(n):
        path = receipts.audit_path(items, i)
        assert receipts.root_from_path(items[i], i, n, path) == root
        if path:
            bad = list(path)
            bad[0] = "00" * 32
            assert receipts.root_from_path(items[i], i, n, bad) != root


def test_a_known_merkle_vector():
    """A fixed vector the gateway's finalizer can test against."""
    assert receipts.merkle_root([b"a"]) == hashlib.sha256(b"\x00a").hexdigest()
    left, right = hashlib.sha256(b"\x00a").digest(), hashlib.sha256(b"\x00b").digest()
    assert receipts.merkle_root([b"a", b"b"]) == hashlib.sha256(b"\x01" + left + right).hexdigest()


# ── the property: all receipts valid, the earlier release's vector ──────────

def test_every_receipt_valid_gives_exactly_the_v1_vector(world, honest):
    files, bundle_files = honest
    old = suite.decide(world, files)
    new = decide_receipts(world, {eid(world): files}, {eid(world): bundle_files})
    assert not old.wait and not new.wait
    assert (old.uids, old.weights) == (new.uids, new.weights)
    assert suite.paid(new, world)
    assert new.report["receipts"][eid(world)]["leaves_refused"] == 0


def test_the_mock_verdict_accepts_the_mock_relay_lines_off_finney(world, honest):
    files, bundle_files = honest
    new = decide_receipts(world, {eid(world): files}, {eid(world): bundle_files},
                          verdict=mock_verdict)
    old = suite.decide(world, files)
    assert (old.uids, old.weights) == (new.uids, new.weights)


def _weights(decision, world):
    return dict(zip(decision.uids, decision.weights))


def test_a_row_without_receipts_is_not_paid_and_the_others_are_unchanged(world):
    files = suite.publish(world, suite.honest_rows(world))
    leaves = [x for x in honest_leaves(world) if x["miner_hotkey"] != suite.hotkey(5)]
    new = decide_receipts(world, {eid(world): files},
                          {eid(world): bundle(world, files, leaves, honest_relays())})
    old = suite.decide(world, files)
    got, want = _weights(new, world), _weights(old, world)
    assert 5 not in got
    assert got[3] == want[3] and got[6] == want[6]
    assert got[world.burn_uid] == want[world.burn_uid] + want[5]


@pytest.mark.parametrize("fault", ["signature", "epoch", "hotkey", "request", "provider",
                                   "unattested", "version", "cache", "status"])
def test_a_bad_leaf_backs_nothing_and_only_it(world, fault):
    files = suite.publish(world, suite.honest_rows(world))
    leaves = honest_leaves(world)
    h5 = suite.hotkey(5)
    bad = {
        "signature": lambda: leaf(world, h5, "r-5a", NANO, relay=5, signer=td_key(99)),
        "epoch": lambda: leaf(world, h5, "r-5a", NANO, relay=5,
                              epoch_index=world.ledger_index - 1),
        "hotkey": lambda: leaf(world, h5, "r-5a", NANO, relay=5, hotkey=suite.hotkey(3)),
        "unattested": lambda: leaf(world, h5, "r-5a", NANO, relay=7),
        "version": lambda: leaf(world, h5, "r-5a", NANO, relay=5, relay_version="1.0.0"),
        "cache": lambda: leaf(world, h5, "r-5a", NANO, relay=5, cache_read_input_tokens=900,
                              cache_creation_input_tokens=200),
        "status": lambda: leaf(world, h5, "r-5a", NANO, relay=5, status=206),
    }
    if fault in ("provider", "request"):
        payload, signature = receipt(world, h5, "other" if fault == "request" else "r-5a",
                                     relay=5,
                                     provider="openai" if fault == "provider" else "anthropic")
        entry = leaf(world, h5, "r-5a", NANO, relay=5)
        entry["receipt"] = base64.b64encode(payload).decode()
        entry["signature"] = base64.b64encode(signature).decode()
    else:
        entry = bad[fault]()
    leaves = [x for x in leaves if x["request_id"] != "r-5a"] + [entry]
    new = decide_receipts(world, {eid(world): files},
                          {eid(world): bundle(world, files, leaves, honest_relays())})
    got = _weights(new, world)
    assert 5 not in got and 3 in got and 6 in got
    assert new.report["receipts"][eid(world)]["leaves_refused"] == 1


def test_leaves_above_their_row_pay_the_row_and_no_more(world, honest):
    files, _ = honest
    leaves = honest_leaves(world) + [leaf(world, suite.hotkey(5), "r-5z", 7 * NANO, relay=5)]
    new = decide_receipts(world, {eid(world): files},
                          {eid(world): bundle(world, files, leaves, honest_relays())})
    assert _weights(new, world) == _weights(suite.decide(world, files), world)


def test_a_leaf_for_no_row_pays_nothing(world, honest):
    files, _ = honest
    leaves = honest_leaves(world) + [leaf(world, suite.hotkey(4), "r-4a", 7 * NANO, relay=4)]
    relays = honest_relays() + [relay_line(suite.hotkey(4), 4)]
    new = decide_receipts(world, {eid(world): files},
                          {eid(world): bundle(world, files, leaves, relays)})
    assert _weights(new, world) == _weights(suite.decide(world, files), world)


# ── the bundle as a whole ───────────────────────────────────────────────────

def _all_burn(decision, world):
    return not decision.wait and suite.paid(decision, world) == {}


def test_a_ledger_without_a_bundle_pays_no_miner(world, honest):
    files, _ = honest
    new = decide_receipts(world, {eid(world): files}, {eid(world): None})
    assert _all_burn(new, world)
    assert new.report["receipts"][eid(world)]["bundle"] == "absent"


@pytest.mark.parametrize("tamper", ["root", "count", "sum", "ledger", "key", "hash", "order",
                                    "missing_miner"])
def test_a_tampered_bundle_is_refused_whole(world, honest, tamper):
    files, _ = honest
    leaves, relays = honest_leaves(world), honest_relays()
    key, edit = None, None
    if tamper == "root":
        def edit(m):
            m["miners"][0]["merkle_root"] = "00" * 32
    elif tamper == "count":
        def edit(m):
            m["miners"][0]["leaves"] += 1
    elif tamper == "sum":
        def edit(m):
            m["miners"][0]["earnings_ndollars"] += 1
    elif tamper == "ledger":
        def edit(m):
            m["ledger_manifest_sha256"] = "11" * 32
    elif tamper == "key":
        key = suite.signing_key(42)
    elif tamper == "hash":
        def edit(m):
            m["files"][0]["sha256"] = "22" * 32
    elif tamper == "order":
        def edit(m):
            m["files"].reverse()
    elif tamper == "missing_miner":
        def edit(m):
            m["miners"].pop()
    b = bundle(world, files, leaves, relays, key=key, edit=edit)
    new = decide_receipts(world, {eid(world): files}, {eid(world): b})
    assert _all_burn(new, world)
    assert new.report["receipts"][eid(world)]["bundle"].startswith("refused")


def test_unsorted_or_repeated_leaves_are_refused():
    world = suite.World()
    files = suite.publish(world, suite.honest_rows(world))
    good = bundle(world, files, honest_leaves(world), honest_relays())
    ledger = artifact.verify(files, keys=world.keys(), netuid=world.netuid,
                             epoch_index=world.ledger_index, epoch_id_of=suite.epoch_id)
    assert len(receipts.verify(good, ledger=ledger, keys=world.keys()).leaves) == 5
    lines = good.receipts.split(b"\n")[:-1]
    swapped = b"\n".join([lines[1], lines[0]] + lines[2:]) + b"\n"
    with pytest.raises(artifact.Refused):
        receipts.verify(replace(good, receipts=swapped), ledger=ledger, keys=world.keys())


def test_a_bundle_that_cannot_be_read_waits_then_burns(world, honest):
    files, _ = honest
    early = decide_receipts(world, {eid(world): files}, {eid(world): artifact.Unavailable("x")})
    assert early.wait and "bundle_unavailable" in early.detail
    late = decide_receipts(world, {eid(world): files}, {eid(world): artifact.Unavailable("x")},
                           current_block=world.cutoff + 1)
    assert _all_burn(late, world)


def test_an_unverifiable_relay_waits_then_backs_nothing(world, honest):
    files, bundle_files = honest

    def verdict(doc, intermediates, hotkey, td):
        if hotkey == suite.hotkey(5):
            return attested.Verdict(False, "collateral", unverifiable=True)
        return binding_free_verdict(doc, intermediates, hotkey, td)

    early = decide_receipts(world, {eid(world): files}, {eid(world): bundle_files},
                            verdict=verdict)
    assert early.wait and "relay_unverifiable" in early.detail
    late = decide_receipts(world, {eid(world): files}, {eid(world): bundle_files},
                           verdict=verdict, current_block=world.cutoff + 1)
    got = _weights(late, world)
    assert 5 not in got and 3 in got


def test_the_receipt_check_is_off_without_the_flag(world, honest):
    """Before the receipts block the step is the v1 step: no bundle is read."""
    files, _ = honest
    asked = []
    got = ledger_scorer.decide(suite.Chain(world), world.epoch(),
                               current_block=world.current_block, deadline_block=world.deadline,
                               base_url="https://ledger.invalid", keys=world.keys(),
                               fetch=lambda u, e: files, receipts=False,
                               fetch_bundle=lambda u, e: asked.append(e))
    assert asked == [] and suite.paid(got, world)


# ── the outage window ───────────────────────────────────────────────────────

def _late_world(world):
    """The world one epoch earlier: it publishes the ledger two epochs back."""
    return replace(world, epoch_index=world.epoch_index - 1)


def _published_at(block):
    def edit(manifest):
        manifest["published_at_block"] = block
    return edit


def test_a_ledger_published_too_late_is_paid_in_the_next_epoch(world, honest):
    files, bundle_files = honest
    before = _late_world(world)
    late_block = ledger_scorer.late_cutoff(before.epoch_index, world.bpe) + 1
    assert late_block < world.current_block
    rows = [suite.row(before, suite.hotkey(4), 2 * NANO)]
    late = suite.publish(before, rows, edit_manifest=_published_at(late_block))
    late_bundle = bundle(before, late, [leaf(before, suite.hotkey(4), "r-4a", 2 * NANO,
                                             relay=4)],
                         [relay_line(suite.hotkey(4), 4)])
    got = decide_receipts(world, {eid(world): files, eid(world, 1): late},
                          {eid(world): bundle_files, eid(world, 1): late_bundle})
    weights = _weights(got, world)
    assert 4 in weights and 3 in weights and got.report["late_ledger"] == eid(world, 1)
    # Each ledger's dollars over the primary's pool: the late $2 counts like $2 served now.
    single = _weights(suite.decide(world, files), world)
    assert abs(weights[3] - single[3]) <= 1


def test_a_ledger_published_on_time_is_not_paid_twice(world, honest):
    files, bundle_files = honest
    before = _late_world(world)
    on_time = suite.publish(before, [suite.row(before, suite.hotkey(4), 2 * NANO)])
    got = decide_receipts(world, {eid(world): files, eid(world, 1): on_time},
                          {eid(world): bundle_files, eid(world, 1): None})
    assert 4 not in _weights(got, world) and "late_ledger" not in got.report


def test_a_late_ledger_alone_is_paid_when_this_epochs_ledger_is_missing(world):
    before = _late_world(world)
    late_block = ledger_scorer.late_cutoff(before.epoch_index, world.bpe) + 1
    late = suite.publish(before, [suite.row(before, suite.hotkey(4), 2 * NANO)],
                         edit_manifest=_published_at(late_block))
    late_bundle = bundle(before, late, [leaf(before, suite.hotkey(4), "r-4a", 2 * NANO,
                                             relay=4)],
                         [relay_line(suite.hotkey(4), 4)])
    early = decide_receipts(world, {eid(world, 1): late}, {eid(world, 1): late_bundle})
    assert early.wait                     # this epoch's own ledger may still come
    past = decide_receipts(world, {eid(world, 1): late}, {eid(world, 1): late_bundle},
                           current_block=world.cutoff + 1)
    assert 4 in _weights(past, world)


def test_this_epochs_ledger_published_after_its_cutoff_waits_for_the_next(world):
    late_block = world.cutoff + 2
    files = suite.publish(world, suite.honest_rows(world),
                          edit_manifest=_published_at(late_block))
    b = bundle(world, files, honest_leaves(world), honest_relays())
    got = decide_receipts(world, {eid(world): files}, {eid(world): b},
                          current_block=late_block + 1)
    assert _all_burn(got, world) and "published_late" in got.detail
    # ... and the next epoch pays it, beside that epoch's own ledger.
    after = replace(world, epoch_index=world.epoch_index + 1)
    own = suite.publish(after, suite.honest_rows(after))
    own_bundle = bundle(after, own, honest_leaves(after), honest_relays())
    alone = decide_receipts(after, {eid(after): own}, {eid(after): own_bundle})
    nxt = decide_receipts(after, {eid(after): own, eid(after, 1): files},
                          {eid(after): own_bundle, eid(after, 1): b})
    assert nxt.report["late_ledger"] == eid(after, 1)
    for uid in (3, 5, 6):
        assert _weights(nxt, after)[uid] > _weights(alone, after)[uid]


def _late_setup(world):
    before = _late_world(world)
    late_block = ledger_scorer.late_cutoff(before.epoch_index, world.bpe) + 1
    late = suite.publish(before, [suite.row(before, suite.hotkey(4), 2 * NANO)],
                         edit_manifest=_published_at(late_block))
    late_bundle = bundle(before, late, [leaf(before, suite.hotkey(4), "r-4a", 2 * NANO,
                                             relay=4)],
                         [relay_line(suite.hotkey(4), 4)])
    return late, late_bundle


def test_a_late_ledger_store_error_waits_until_the_cutoff(world, honest):
    files, bundle_files = honest
    early = decide_receipts(world, {eid(world): files, eid(world, 1): artifact.Unavailable},
                            {eid(world): bundle_files})
    assert early.wait and "late_ledger_unavailable" in early.detail
    past = decide_receipts(world, {eid(world): files, eid(world, 1): artifact.Unavailable},
                           {eid(world): bundle_files}, current_block=world.cutoff + 1)
    assert not past.wait and "late_ledger" not in past.report


def test_a_late_ledger_from_before_the_receipts_block_is_not_paid(world, honest):
    """Validators on an earlier release never pay it late, so neither does this one."""
    files, bundle_files = honest
    late, late_bundle = _late_setup(world)
    ledgers = {eid(world): files, eid(world, 1): late}
    bundles = {eid(world): bundle_files, eid(world, 1): late_bundle}

    def run(on_block):
        return ledger_scorer.decide(
            suite.Chain(world), world.epoch(), current_block=world.current_block,
            deadline_block=world.deadline, base_urls=("https://ledger.invalid",),
            keys=world.keys(), fetch=lambda u, e: ledgers.get(e) or (_ for _ in ()).throw(
                artifact.NotPublished(e)),
            receipts=True, fetch_bundle=lambda u, e: bundles.get(e),
            relay_verdict=binding_free_verdict, receipts_on_block=on_block)

    assert "late_ledger" not in run(world.boundary).report      # E+1 was before the block
    assert run((world.epoch_index - 1) * world.bpe).report["late_ledger"] == eid(world, 1)


def test_a_late_ledger_the_newer_ledger_carries_is_not_paid_twice(world):
    late, late_bundle = _late_setup(world)
    files = suite.publish(world, suite.honest_rows(world),
                          edit_summary=lambda b: b.update(carried_from=[eid(world, 1)]))
    b = bundle(world, files, honest_leaves(world), honest_relays())
    got = decide_receipts(world, {eid(world): files, eid(world, 1): late},
                          {eid(world): b, eid(world, 1): late_bundle})
    assert "late_ledger" not in got.report and 4 not in _weights(got, world)


# ── the store list ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("primary", ["missing", "unavailable", "refused"])
def test_the_fallback_store_serves_when_the_first_does_not(world, honest, primary):
    files, _ = honest
    seen = []

    def fetch(url, epoch_id):
        seen.append(url)
        if url == "https://a.invalid":
            if primary == "missing":
                raise artifact.NotPublished(epoch_id)
            if primary == "unavailable":
                raise artifact.Unavailable("down")
            return replace(files, signature=suite.sign(suite.signing_key(9), files.manifest))
        return files

    got = ledger_scorer.decide(suite.Chain(world), world.epoch(),
                               current_block=world.current_block, deadline_block=world.deadline,
                               base_urls=("https://a.invalid", "https://b.invalid"),
                               keys=world.keys(), fetch=fetch)
    assert seen == ["https://a.invalid", "https://b.invalid"]
    assert _weights(got, world) == _weights(suite.decide(world, files), world)


def test_a_refusal_everywhere_burns(world, honest):
    files, _ = honest
    bad = replace(files, signature=suite.sign(suite.signing_key(9), files.manifest))
    got = ledger_scorer.decide(suite.Chain(world), world.epoch(),
                               current_block=world.current_block, deadline_block=world.deadline,
                               base_urls=("https://a.invalid", "https://b.invalid"),
                               keys=world.keys(), fetch=lambda u, e: bad)
    assert _all_burn(got, world) and got.burned == "bad_signature"


# ── activation: the receipts block, the stores, the key rotation ────────────

OLD_PUB = "35820dc6c639db27b0e0825fc99ce7e0d20940f040cbfd2d73ef0a7cfa847cb5"


def _cfg(**over):
    from fugal_subnet import config

    base = dict(
        FINNEY_GENESIS_HASH=config.FINNEY_GENESIS_HASH, INFERENCE_SCORER="",
        INFERENCE_LEDGER_KEYS={"a45aa4d1e8aeb43d": {"public_key": OLD_PUB, "first_epoch": 26744}},
        INFERENCE_LEDGER_URL="", INFERENCE_LEDGER_KEYS_ENV="", INFERENCE_LEDGER_ON_BLOCK_ENV="",
        INFERENCE_LEDGER_OFF_BLOCK_ENV="", FINNEY_INFERENCE_LEDGER_ON_BLOCK=9628200,
        FINNEY_INFERENCE_LEDGER_OFF_BLOCK=None,
        FINNEY_INFERENCE_LEDGER_URL="https://fugalai.com/ledger",
        FINNEY_INFERENCE_LEDGER_URL_PRIMARY="https://api.fugalai.com/ledger",
        FINNEY_INFERENCE_RECEIPTS_ON_BLOCK=None, INFERENCE_RECEIPTS_ON_BLOCK_ENV="",
        INFERENCE_LEDGER_KEY_ROTATION=None)
    base.update(over)
    return SimpleNamespace(**base)


def test_the_release_ships_the_api_store_first_and_the_old_store_as_fallback():
    from fugal_subnet import config

    data = activation.shipped(None)
    assert data.base_urls == ("https://api.fugalai.com/ledger", "https://fugalai.com/ledger")
    assert data.base_url == "https://fugalai.com/ledger"
    assert config.FINNEY_INFERENCE_RECEIPTS_ON_BLOCK is None or \
        config.FINNEY_INFERENCE_RECEIPTS_ON_BLOCK % 360 == 0


def test_the_receipts_block_turns_the_check_on_at_its_epoch_only():
    bpe = 360
    data = activation.shipped(None, _cfg(FINNEY_INFERENCE_RECEIPTS_ON_BLOCK=9_800_280))
    on = 9_800_280 // bpe
    before = activation.select(epoch_index=on - 1, boundary_block=(on - 1) * bpe,
                               blocks_per_epoch=bpe, data=data)
    after = activation.select(epoch_index=on, boundary_block=on * bpe, blocks_per_epoch=bpe,
                              data=data)
    assert before.ledger and not before.receipts
    assert after.ledger and after.receipts
    assert after.base_urls == ("https://api.fugalai.com/ledger", "https://fugalai.com/ledger")


def test_finney_ignores_a_local_receipts_block_and_a_bad_compiled_one_burns():
    data = activation.shipped(None, _cfg(INFERENCE_RECEIPTS_ON_BLOCK_ENV="1"))
    assert data.receipts_on_block is None and "FUGAL_INFERENCE_RECEIPTS_ON_BLOCK" in data.ignored
    data = activation.shipped(None, _cfg(FINNEY_INFERENCE_RECEIPTS_ON_BLOCK=9_800_281))
    sel = activation.select(epoch_index=27300, boundary_block=27300 * 360, blocks_per_epoch=360,
                            data=data)
    assert not sel.ledger and sel.reason == activation.NOT_BOUNDARY


def test_another_chain_sets_its_receipts_block_locally():
    data = activation.shipped("0x" + "ab" * 32, _cfg(INFERENCE_RECEIPTS_ON_BLOCK_ENV="720",
                                                     INFERENCE_LEDGER_URL="http://127.0.0.1:9"))
    assert data.receipts_on_block == 720 and data.base_urls == ("http://127.0.0.1:9",)


def test_the_placeholder_rotation_changes_nothing():
    from fugal_subnet import config

    assert config.INFERENCE_LEDGER_KEY_ROTATION["public_key"] is None
    data = activation.shipped(None)
    assert [k.key_id for k in data.keys] == ["a45aa4d1e8aeb43d"]
    assert data.keys[0].last_epoch is None


def test_a_pinned_rotation_overlaps_one_epoch():
    new_pub = "11" * 32
    data = activation.shipped(None, _cfg(INFERENCE_LEDGER_KEY_ROTATION={
        "retire": "a45aa4d1e8aeb43d", "key_id": "ledger-2026-12", "public_key": new_pub,
        "first_epoch": 27300}))
    keys = {k.key_id: k for k in data.keys}
    assert keys["ledger-2026-12"].first_epoch == 27300
    assert keys["a45aa4d1e8aeb43d"].last_epoch == 27301
    sel = activation.Selection(activation.LEDGER, activation.ACTIVE, "", keys=data.keys)
    assert sel.accepts("a45aa4d1e8aeb43d", 27301) and not sel.accepts("a45aa4d1e8aeb43d", 27302)
    assert sel.accepts("ledger-2026-12", 27300) and not sel.accepts("ledger-2026-12", 27299)


@pytest.mark.parametrize("rotation", [
    {"retire": "nope", "key_id": "k2", "public_key": "11" * 32, "first_epoch": 27300},
    {"retire": "a45aa4d1e8aeb43d", "key_id": "a45aa4d1e8aeb43d", "public_key": "11" * 32,
     "first_epoch": 27300},
    {"retire": "a45aa4d1e8aeb43d", "key_id": "k2", "public_key": "zz", "first_epoch": 27300},
    {"retire": "a45aa4d1e8aeb43d", "key_id": "k2", "public_key": "11" * 32,
     "first_epoch": None},
    {"retire": "a45aa4d1e8aeb43d", "key_id": "k2", "public_key": "11" * 32},
])
def test_a_rotation_that_is_not_one_burns(rotation):
    data = activation.shipped(None, _cfg(INFERENCE_LEDGER_KEY_ROTATION=rotation))
    assert data.refused


# ── the relay attestation check ─────────────────────────────────────────────

def _doc(hotkey: str, td: str, **over) -> dict:
    tls, nonce = b"\x07" * 32, b"\x09" * 16
    account = artifact.account_of(hotkey)
    data = attested.report_data(account, bytes.fromhex(td), tls, nonce)
    doc = {"schema": attested.SCHEMA_ATTESTATION, "hotkey": hotkey, "td_pubkey": td,
           "tls_spki_sha256": tls.hex(), "nonce": nonce.hex(), "report_data": data.hex(),
           "attestation": {"kind": "mock"}, "relay_version": "2.0.0", "providers": []}
    doc.update(over)
    return doc


NO_LIST = attested.Approved({}, frozenset())


def test_a_mock_attestation_counts_only_off_finney():
    hk, td = suite.hotkey(3), td_hex(3)
    assert attested.verify(_doc(hk, td), [], hotkey=hk, td_pubkey=td, approved=NO_LIST,
                           allow_mock=True).ok
    assert not attested.verify(_doc(hk, td), [], hotkey=hk, td_pubkey=td,
                               approved=NO_LIST).ok


@pytest.mark.parametrize("over", [
    {"hotkey": "x"}, {"td_pubkey": "00" * 32}, {"relay_version": "1.0.0"},
    {"report_data": "00" * 64}, {"nonce": "01"}, {"schema": "other"},
])
def test_a_document_that_does_not_bind_this_key_to_this_hotkey_is_refused(over):
    hk, td = suite.hotkey(3), td_hex(3)
    doc = _doc(hk, td)
    doc.update(over)
    assert not attested.verify(doc, [], hotkey=hk, td_pubkey=td, approved=NO_LIST,
                               allow_mock=True).ok


def test_a_tdx_document_with_a_quote_for_other_report_data_is_refused():
    """A real dstack attestation (the September fixture): it parses and its TPM
    half verifies, but its quote is over other report_data."""
    from pathlib import Path

    blob = (Path(__file__).parent / "fixtures" / "attestation_A.bin").read_bytes()
    hk, td = suite.hotkey(3), td_hex(3)
    doc = _doc(hk, td, attestation={"kind": "tdx", "quote": blob.hex()})
    got = attested.verify(doc, [], hotkey=hk, td_pubkey=td, approved=NO_LIST)
    assert not got.ok and not got.unverifiable


class _Quote(SimpleNamespace):
    pass


def _fake_quote_path(monkeypatch, *, base, rtmr1, rtmr2, compose, tpm=True, dcap=True):
    from fugal_subnet.tee import attestation as tee_attestation
    from fugal_subnet.tee import verify as tee_verify

    state = {}

    def unwrap(blob, extra_certs=None):
        quote = b"Q" + blob if tpm else blob
        state["quote"] = quote
        return quote, [{"fake": True}]

    monkeypatch.setattr(tee_verify, "unwrap_attestation", unwrap)
    monkeypatch.setattr(tee_attestation, "parse_quote", lambda q: _Quote(
        report_data=state["report_data"].hex(), rtmr1=rtmr1, rtmr2=rtmr2, rtmr3="r3",
        td_attributes="00" * 8))
    monkeypatch.setattr(tee_attestation, "measurement_id", lambda q: base)
    monkeypatch.setattr(tee_attestation, "replay_event_log",
                        lambda log, imr=3: ("r3", {"compose-hash": bytes.fromhex(compose)}))
    return state, (lambda q: dcap)


def _grace_case(monkeypatch, *, base, rtmrs, tpm=True):
    hk, td = suite.hotkey(3), td_hex(3)
    doc = _doc(hk, td, attestation={"kind": "tdx", "quote": "ab" * 64})
    compose = "cd" * 32
    pinned = "f4be9383e31c6cc87707b2b01ace9114ed958435b524425677e63d65065aa427"
    approved = attested.Approved({pinned: frozenset({compose})}, frozenset({compose}))
    state, dcap = _fake_quote_path(monkeypatch, base=base, rtmr1=rtmrs[0], rtmr2=rtmrs[1],
                                   compose=compose, tpm=tpm)
    state["report_data"] = bytes.fromhex(doc["report_data"])
    return attested.verify(doc, [], hotkey=hk, td_pubkey=td, approved=approved,
                           check_dcap=dcap)


PINNED_RTMRS = next(iter(attested.PINNED_IMAGE_RTMRS))


def test_an_approved_base_and_compose_pass(monkeypatch):
    got = _grace_case(monkeypatch, base="f4be9383e31c6cc87707b2b01ace9114ed958435b524425677e63"
                                        "d65065aa427", rtmrs=("x", "y"))
    assert got.ok and not got.grace_base


def test_new_cloud_firmware_with_the_pinned_image_passes_under_the_grace(monkeypatch):
    got = _grace_case(monkeypatch, base="ee" * 32, rtmrs=PINNED_RTMRS)
    assert got.ok and got.grace_base == "ee" * 32


@pytest.mark.parametrize("rtmrs,tpm", [(("x", "y"), True), (None, False)])
def test_the_grace_needs_the_pinned_image_and_a_google_tpm_quote(monkeypatch, rtmrs, tpm):
    got = _grace_case(monkeypatch, base="ee" * 32, rtmrs=rtmrs or PINNED_RTMRS, tpm=tpm)
    assert not got.ok


def test_the_pinned_image_registers_are_the_fixtures():
    """RTMR1 and RTMR2 of the September fixture, unchanged through both GCP
    firmware rolls (only MRTD and RTMR0 moved)."""
    from pathlib import Path

    from fugal_subnet.scale import decode_dstack_attestation
    from fugal_subnet.tee.attestation import parse_quote

    blob = (Path(__file__).parent / "fixtures" / "attestation_A.bin").read_bytes()
    quote = parse_quote(decode_dstack_attestation(blob)["quote"])
    assert (quote.rtmr1, quote.rtmr2) in attested.PINNED_IMAGE_RTMRS


def _relay_root(tmp_path, name="app-compose.frozen-2026-12-15-finney.json"):
    (tmp_path / "deploy" / "relay").mkdir(parents=True)
    (tmp_path / "deploy" / "relay" / name).write_bytes(b'{"relay": "image 3"}')
    return str(tmp_path), hashlib.sha256(b'{"relay": "image 3"}').hexdigest()


def test_the_relay_list_pairs_both_gcp_bases_with_every_major_2_relay_compose(tmp_path,
                                                                              monkeypatch):
    from fugal_subnet.validator_setup import PINNED_BASE_MEASUREMENTS

    root, compose = _relay_root(tmp_path)
    monkeypatch.setattr(attested, "RELAY_COMPOSE_VERSIONS",
                        {"app-compose.frozen-2026-12-15-finney.json": "2.0.0"})
    got = attested.approved_entries("finney", env_value="", root=root)
    assert set(got.entries) == set(PINNED_BASE_MEASUREMENTS["finney"])
    assert "19420d69ab3736d24d2c1009d12b6855bc591e24fc48f1be985389fcac05f10e" in got.entries
    assert "f4be9383e31c6cc87707b2b01ace9114ed958435b524425677e63d65065aa427" in got.entries
    for apps in got.entries.values():
        assert set(apps) == {compose}
    monkeypatch.setattr(attested, "SUPERSEDED_RELAY_COMPOSES", {compose: "test"})
    assert attested.approved_entries("finney", env_value="", root=root).entries == {}


IMAGE_3_COMPOSE = "a4264d9051e413ffa6aca8d2c31f527cfc4fae0985465223b575812b551dd018"
IMAGE_4_COMPOSE = "bd22606c0fd5443da3f802ed557a659bea40a73677f1980cc194dfef4e75bd0c"
RELAY_2_COMPOSES = ("app-compose.frozen-2026-12-15-finney.json",
                    "app-compose.frozen-2026-12-29-finney.json")


def test_the_release_approves_relay_images_3_and_4_on_both_bases_and_no_1x_compose():
    """Images 3 (relay 2.0.0) and 4 (relay 2.1.0) are the major-2 composes;
    the 1.x composes stay committed for the record and approve nothing for
    receipts. Image 3 stays approved while its relays move to image 4."""
    from fugal_subnet.validator_setup import PINNED_BASE_MEASUREMENTS

    got = attested.approved_entries("finney", env_value="")
    assert set(got.entries) == set(PINNED_BASE_MEASUREMENTS["finney"])
    assert all(apps == {IMAGE_3_COMPOSE, IMAGE_4_COMPOSE} for apps in got.entries.values())
    majors = {name: attested.compose_major(name)
              for _hash, name in attested.relay_compose_hashes("finney")}
    assert all(majors[name] == 2 for name in RELAY_2_COMPOSES)
    assert sorted(v for k, v in majors.items() if k not in RELAY_2_COMPOSES) == [1, 1]


def test_on_finney_the_local_relay_list_adds_nothing(tmp_path):
    root, _ = _relay_root(tmp_path, name="unrelated.json")
    entry = "aa" * 32 + ":" + "bb" * 32
    assert attested.approved_entries("finney", env_value=entry, root=root,
                                     finney=True).entries == {}
    off = attested.approved_entries("test", env_value=entry, root=root, finney=False)
    assert off.approves("aa" * 32, "bb" * 32)


def test_the_release_check_refuses_a_receipts_block_without_a_relay_2_compose(monkeypatch):
    import importlib.util
    from pathlib import Path

    from fugal_subnet import config

    spec = importlib.util.spec_from_file_location(
        "check_safety_invariants",
        Path(__file__).resolve().parents[1] / "scripts" / "check_safety_invariants.py")
    safety = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(safety)
    bpe = suite.blocks_per_epoch()
    block = (config.FINNEY_INFERENCE_LEDGER_ON_BLOCK // bpe + 100) * bpe
    monkeypatch.setattr(config, "FINNEY_INFERENCE_RECEIPTS_ON_BLOCK", block)
    errors: list[str] = []
    safety.check_mechanism_1_activation(errors)
    assert not any("relay major" in e for e in errors)       # images 3 and 4 are committed
    monkeypatch.setattr(attested, "RELAY_COMPOSE_VERSIONS", {
        **attested.RELAY_COMPOSE_VERSIONS, **{name: "1.0.0" for name in RELAY_2_COMPOSES}})
    errors = []
    safety.check_mechanism_1_activation(errors)
    assert any("no committed finney relay compose is relay major 2" in e for e in errors)
    monkeypatch.setattr(attested, "RELAY_COMPOSE_VERSIONS", {})
    errors = []
    safety.check_mechanism_1_activation(errors)
    assert any("not in attested.RELAY_COMPOSE_VERSIONS" in e for e in errors)


def test_verdicts_are_cached_for_one_ledger_epoch_only(monkeypatch):
    calls = []
    monkeypatch.setattr(attested, "_verify_quote",
                        lambda *a, **k: calls.append(1) or attested.Verdict(True, "ok"))
    attested._CACHE.clear()
    hk, td = suite.hotkey(3), td_hex(3)
    doc = _doc(hk, td, attestation={"kind": "tdx", "quote": "ab" * 64})
    for epoch in (10, 10, 11, 11, 10):
        assert attested.verify(doc, [], hotkey=hk, td_pubkey=td, approved=NO_LIST, epoch=epoch).ok
    assert len(calls) == 3 and all(k[0] == 10 for k in attested._CACHE)


def test_readiness_names_a_missing_dcap_library_or_pccs(monkeypatch):
    import builtins

    from fugal_subnet import config

    real = builtins.__import__

    def no_dcap(name, *a, **k):
        if name == "dcap_qvl":
            raise ImportError(name)
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_dcap)
    monkeypatch.setattr(config, "TEE_PCCS_URL", "")
    problems = attested.readiness()
    assert any("dcap-qvl" in p for p in problems) and any("PCCS" in p for p in problems)


def test_the_validator_reads_the_relays_shared_receipt_vector():
    """The relay 2.0 test vector (tests/test_inference_relay_contract.py on the
    relay side): the validator's own reader and signature check accept it."""
    payload = (
        b'{"body_bytes":78,"body_sha256":"7b47305cf3dbd9ed0d56d4126ab6be214c0f34cc1a9ed99e0d'
        b'b2ebd4a471fa0e","cache_creation_input_tokens":0,"cache_read_input_tokens":100,'
        b'"epoch_index":27050,"hotkey":"5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",'
        b'"input_tokens":120,"model_echo":"m-echo","model_requested":"m-test",'
        b'"output_tokens":9,"provider":"venice","relay_version":"2.0.0",'
        b'"request_id":"01JTESTREQUESTID0000000000","schema":"fugal.inference.receipt/2",'
        b'"status":200,"streamed":true,"td_pubkey":"03a107bff3ce10be1d70dd18e74bc09967e4d630'
        b'9ba50d5f1ddc8664125531b8","ts":1765756800,"upstream_host":"api.venice.ai"}')
    signature = base64.b64decode("Nrxsfyft0koDvpJtFC+VFkuzJ+lJowp4x3aG6zPrbw4D5YfzE9H4nVXoSGSJ2"
                                 "cmMRuPBOFejxCIZp8Nsok30AQ==")
    doc = receipts.read_receipt(payload)
    assert doc["epoch_index"] == 27050 and doc["cache_read_input_tokens"] == 100
    assert receipts.check_signature(payload, signature, doc["td_pubkey"])
    assert not receipts.check_signature(payload + b" ", signature, doc["td_pubkey"])
