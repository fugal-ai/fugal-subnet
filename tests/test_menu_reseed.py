"""v5.2: a new starting menu at the first v5.2 epoch R (menu_state.reseed_state).

The menu of R is the pinned v5.2 seed on every node that knows R: a reader
rule (`menu_for_epoch`, every walk of menu_publish, the TD's `epoch_menu` and
its session), not a step. The root commits its hash for R and its bytes are
in the store; no join is admitted for R; the menus of R + 1 and later are
ordinary steps from it. A reader that does not know R refuses the seed (its
serial is 0) and carries the menu it holds, so its proofs name another menu
and fail the verifier's menu check.
"""
from __future__ import annotations

import dataclasses
import hashlib
import logging
import types

import pytest

from fugal_subnet import chain_proposals as cp
from fugal_subnet import menu_publish as mp
from fugal_subnet import menu_rules as mr
from fugal_subnet import menu_state as ms
from fugal_subnet import reveal_sync
from fugal_subnet.routing_protocol import identity_v4
from fugal_subnet.tee import td_v4
from tests import menu_fixtures as fx
from tests.signed_list_fixtures import Signer

R = 102                                    # the first v5.2 epoch
CUT = "lab-a/model-one@low"                # on the menu before R, not in the seed
OLD_GONE = "lab-x/old-model"               # retired before R, cooldown still running


def seed_doc() -> ms.MenuState:
    """The seed as the builder writes it: epoch 0, serial 0, entries full
    from 0; two of the fixture menu's three entries at new prices, and the
    last menu's retired record carried."""
    base = {e.id: e for e in fx.state().entries}
    entries = tuple(dataclasses.replace(base[i], joined_epoch=0, scored_from=0, proposer="",
                                        price_in=base[i].price_in * 2, explore_pairs=0)
                    for i in sorted(base) if i != CUT)
    return ms.MenuState(epoch=0, serial=0, entries=entries,
                        retired=(ms.Retired(OLD_GONE, 95, ms.REASON_FAILING, 143),),
                        labs=ms.AllowlistRef(fx.ALLOW.serial, fx.ALLOW.sha256),
                        devices=ms.AllowlistRef(0, ""))


@pytest.fixture(autouse=True)
def _seed(tmp_path, monkeypatch):
    fx.allow_small_menus(monkeypatch)
    path = tmp_path / "menu_v5_2_seed.json"
    path.write_bytes(ms.canonical_json(seed_doc()))
    monkeypatch.setattr(ms, "RESEED_PATH", path)


def reader():
    return mr.reseed_params(ms.READER_PARAMS, R)


def prev_menu(epoch=R - 1) -> ms.MenuState:
    """The menu before R: the fixture's three entries and a retired record."""
    return fx.state(epoch=epoch, retired=(ms.Retired(OLD_GONE, 95, ms.REASON_FAILING, 143),),
                    coldkey_cooldowns=(ms.ColdkeyCooldown("5Fsome-coldkey", R + 5),))


def after_seed(seed: ms.MenuState) -> ms.MenuState:
    """A menu that can follow the seed: one entry retired as gone."""
    gone = seed.entries[-1]
    return dataclasses.replace(
        ms.carry(seed), serial=1, entries=seed.entries[:-1],
        retired=tuple(sorted(seed.retired + (ms.Retired(
            gone.id, seed.epoch + 1, ms.REASON_GONE,
            seed.epoch + 1 + ms.PROPOSAL_COOLDOWN_EPOCHS),), key=lambda r: r.id)))


def offered(state):
    raw = ms.canonical_json(state)
    return hashlib.sha256(raw).hexdigest(), raw


# --- the seed and the reader rule ------------------------------------------------------------


def test_the_seed_is_the_pinned_document_at_R_every_entry_full_from_R():
    s = ms.reseed_state(R)
    assert s.epoch == R and s.serial == 0 and not s.provisional
    assert all(e.joined_epoch == e.scored_from == R and not e.provisional for e in s.entries)
    assert dataclasses.replace(s, epoch=0, entries=tuple(
        dataclasses.replace(e, joined_epoch=0, scored_from=0) for e in s.entries)) == seed_doc()
    assert ms.check_caps(s, reader()) is None and ms.check_rules(s, fx.ALLOW) is None


def test_the_reader_takes_the_seed_at_R_whatever_is_committed():
    prev, seed = prev_menu(), ms.reseed_state(R)
    other = dataclasses.replace(ms.carry(prev), serial=prev.serial + 1, entries=prev.entries[:2])
    for committed in (None, offered(ms.carry(prev)), offered(other), offered(seed)):
        h, raw = committed if committed else (None, None)
        assert ms.menu_for_epoch(prev, h, raw, allowlist=fx.ALLOW, params=reader()) == seed
        assert td_v4.epoch_menu(R, previous=prev, committed_hash=h, published=raw,
                                allowlist=fx.ALLOW, params=reader()) == seed
    # Even with no menu before it (a TD that holds nothing).
    assert td_v4.epoch_menu(R, previous=None, committed_hash=None, published=None,
                            allowlist=fx.ALLOW, params=reader()) == seed


@pytest.mark.parametrize("epoch", [R - 1, R + 1, R + 7])
def test_the_seed_is_refused_at_any_other_epoch(epoch):
    prev = prev_menu(epoch - 1)
    there = dataclasses.replace(ms.reseed_state(R), epoch=epoch)
    h, raw = offered(there)
    for params in (None, reader()):
        with pytest.raises(ms.MenuRefused, match="serial 0"):
            ms.menu_for_epoch(prev, h, raw, allowlist=fx.ALLOW, params=params)
        assert td_v4.epoch_menu(epoch, previous=prev, committed_hash=h, published=raw,
                                allowlist=fx.ALLOW, params=params) == ms.carry(prev)


def test_a_reader_that_does_not_know_R_refuses_the_seed_and_carries():
    """An old-rules reader (a validator, or a miner's TD on an old image, or
    one whose block is unset) at R: the committed seed is refused (serial 0,
    and its entries leave without records), the epoch runs on the carried
    menu with an alarm, and a proof made on it names a menu other than the
    epoch's, which the verifier refuses (tee/verify._v4_menu_check)."""
    from fugal_subnet.tee import verify

    prev, seed = prev_menu(), ms.reseed_state(R)
    h, raw = offered(seed)
    for params in (None, ms.READER_PARAMS, mr.menu_params_v51(ms.READER_PARAMS, 300)):
        with pytest.raises(ms.MenuRefused):
            ms.menu_for_epoch(prev, h, raw, allowlist=fx.ALLOW, params=params)
        old = td_v4.epoch_menu(R, previous=prev, committed_hash=h, published=raw,
                               allowlist=fx.ALLOW, params=params)
        assert old == ms.carry(prev) and ms.menu_hash(old) != h
        proof = types.SimpleNamespace(menu_hash=ms.menu_hash(old),
                                      routing_protocol=identity_v4(ms.menu_hash(old)),
                                      endpoint_reads=())
        why = verify._v4_menu_check(proof, types.SimpleNamespace(menu_hash=h))
        assert why is not None and "not on this epoch's menu" in why
    # ... and keeps refusing the menus that follow the seed.
    nxt = after_seed(seed)
    h2, raw2 = offered(nxt)
    with pytest.raises(ms.MenuRefused):
        ms.menu_for_epoch(ms.carry(prev), h2, raw2, allowlist=fx.ALLOW)
    assert ms.menu_for_epoch(seed, h2, raw2, allowlist=fx.ALLOW, params=reader()) == nxt


def test_the_gate_unset_reads_as_today():
    prev = prev_menu()
    changed = dataclasses.replace(ms.carry(prev), serial=prev.serial + 1)
    for committed in (None, offered(ms.carry(prev)), offered(changed)):
        h, raw = committed if committed else (None, None)
        today = ms.menu_for_epoch(prev, h, raw, allowlist=fx.ALLOW)
        for params in (mr.reseed_params(ms.READER_PARAMS, None), mr.reseed_params(
                ms.READER_PARAMS, R + 1), mr.reseed_params(ms.READER_PARAMS, R - 1)):
            assert ms.menu_for_epoch(prev, h, raw, allowlist=fx.ALLOW, params=params) == today


# --- cooldowns, joins -------------------------------------------------------------------------


def test_entries_cut_by_the_seed_have_no_cooldown_and_older_records_stay():
    seed = ms.reseed_state(R)
    assert CUT in prev_menu().ids() and CUT not in seed.ids()
    assert CUT not in {r.id for r in seed.retired}
    retired = {r.id: {"cooldown_until": r.cooldown_until} for r in seed.retired}
    assert mr.check_cooldown(CUT, R + 1, retired=retired, proposer_coldkey="ck",
                             coldkey_cooldowns=seed.cooldowns()) is None
    assert mr.check_cooldown(OLD_GONE, R + 1, retired=retired, proposer_coldkey="ck",
                             coldkey_cooldowns=seed.cooldowns()) is not None


def _read(epoch, proposals):
    return cp.ChainRead(epoch=epoch, block=epoch * 10 - 3, block_hash="ab" * 32,
                        proposals=tuple(sorted(proposals)),
                        coldkey_of={hk: f"ck-{hk}" for hk, _ in proposals},
                        serving=frozenset(hk for hk, _ in proposals), reveal=None)


def test_no_join_is_admitted_for_R():
    seed = ms.reseed_state(R)
    doc, raw = fx.document(proposer="5Fprop")
    p = cp.proposal_hash(raw)
    listing = fx.listing()
    for epoch, base, params, verdict in (
            (R, seed, reader(), cp.NO_PLACE),
            (R, seed, ms.READER_PARAMS, cp.JOINED),
            (R + 1, ms.carry(seed), reader(), cp.JOINED)):
        delta = cp.admit(base, _read(epoch, [("5Fprop", p)]), {p: raw}, {p: listing}, fx.ALLOW,
                         params)
        assert [c.verdict for c in delta.considered] == [verdict]
    # A pointer to a delta for R is not followed by any reader that knows R.
    admitted = cp.admit(seed, _read(R, [("5Fprop", p)]), {p: raw}, {p: listing}, fx.ALLOW,
                        ms.READER_PARAMS)
    draw = cp.delta_bytes(admitted)
    pointer = cp.JoinPointer(R, hashlib.sha256(draw).hexdigest())
    got = td_v4.epoch_menu(R, previous=prev_menu(), committed_hash=None, published=None,
                           allowlist=fx.ALLOW, join_pointer=pointer, join_published=draw,
                           params=reader())
    assert got == seed
    base = mp.reseed_read(R)
    assert mp.with_joins(base, pointer, lambda h: draw, None, reader()).state == seed


# --- the shipped publish and read path: root, followers, TD ------------------------------------

NETUID, BUCKET, BPE = 7, "fugal-test-reveals", 10


@pytest.fixture
def world(tmp_path, monkeypatch):
    from tests import test_menu_publish as tmp

    s = Signer(tmp_path, "release")
    monkeypatch.setattr(mr, "list_signers", lambda: s.signers_line().encode())
    w = tmp.World(tmp_path, s, step_params=mr.v52_step_params(fx.PARAMS, R),
                  reader_params=reader())
    return tmp, w


GONE = "lab-b/model-two"


def _inputs(k):
    """The step that writes the menu of R + 1 retires one seed entry (gone)."""
    if k != R - 1:
        return fx.inputs(epoch=k)
    return fx.inputs(epoch=k, health=(ms.HealthStat(GONE, 1, unlisted_epochs=6),))


def test_the_menus_from_R_descend_from_the_seed_on_the_root_followers_and_the_td(world, caplog):
    tmp, w = world
    new = w.node("follower")
    w.step_params, w.reader_params = fx.PARAMS, None
    old = w.node("follower-old")
    seed = ms.reseed_state(R)
    reads = {}
    for k in range(100, R + 4):
        w.chain.block = k * BPE
        with caplog.at_level(logging.ERROR):
            reads[k] = {"new": w.follower_epoch(new, k, _inputs(k)),
                        "old": w.follower_epoch(old, k, _inputs(k))}
        w.root_epoch(k, _inputs(k))
    root = {e: w.root.book.held(e) for e in range(R, R + 4)}
    # The root commits the seed's hash for R (its bytes are in the store) and
    # runs on the seed; R + 1 and R + 2 are steps from it.
    assert root[R] == seed and w.chain.read(R) == ms.menu_hash(seed)
    assert reveal_sync.fetch_menu_bytes(ms.menu_hash(seed), bucket=BUCKET, netuid=NETUID,
                                        opener=w.store.opener) == ms.canonical_json(seed)
    for e in (R + 1, R + 2):
        assert root[e].epoch == e and ms.check_transition(root[e - 1], root[e], reader()) is None
    assert root[R + 1].serial == 1 and GONE not in root[R + 1].ids()
    assert {r.id: r.reason for r in root[R + 1].retired}[GONE] == ms.REASON_GONE
    assert root[R + 2] == ms.carry(root[R + 1])
    # The follower that knows R runs every one of them; its audit at R says re-seed.
    read_r, out_r = reads[R]["new"]
    assert read_r.status == "reseed" and read_r.state == seed
    assert out_r[mp.REVEAL_AUDIT]["differences"] == []
    assert "re-seed" in out_r[mp.REVEAL_AUDIT]["why"]
    for e in (R + 1, R + 2, R + 3):
        read, out = reads[e]["new"]
        assert read.status == "committed" and read.state == root[e]
        assert out[mp.REVEAL_AUDIT]["differences"] == []
    # The follower on the old rules refuses the seed and every menu after it.
    for e in (R, R + 1, R + 2):
        read, _out = reads[e]["old"]
        assert read.status == "refused" and read.state.ids() == prev_menu().ids()
    # The TD, from the menu before R, the committed hashes and the store's bytes.
    prev = new.book.held(R - 1)
    td = td_v4.epoch_menu(R, previous=prev, committed_hash=w.chain.read(R), published=None,
                          allowlist=fx.ALLOW, params=reader())
    assert td == seed
    for e in (R + 1, R + 2):
        h = w.chain.read(e)
        td = td_v4.epoch_menu(e, previous=td, committed_hash=h,
                              published=reveal_sync.fetch_menu_bytes(
                                  h, bucket=BUCKET, netuid=NETUID, opener=w.store.opener),
                              allowlist=fx.ALLOW, params=reader())
        assert td == root[e]


def test_a_node_that_missed_R_starts_from_the_seed_and_predicts_from_it(world):
    tmp, w = world
    for k in range(100, R + 3):
        w.root_epoch(k, _inputs(k))
    fresh = w.node("fresh", hold_base=False)
    w.chain.block = (R + 2) * BPE
    got = fresh.at_boundary(R + 2)
    assert got.state == w.root.book.held(R + 2)
    assert fresh.book.held(R) == ms.reseed_state(R)          # walked from the seed, not from 90
    # The root's prediction of MenuState(R) for the step of R - 1 is the seed,
    # with or without the menu of R - 1 held.
    assert fresh.predict_start(R - 1, lambda j: None) == ms.reseed_state(R)
    # A walk across R from a menu before it (rebuild) gives the seed at R too.
    walked = mp.rebuild(start=prev_menu(R - 2), target=R + 1, read_commitment=w.chain.read,
                        menu_bytes=fresh.menu_bytes, lists=fresh.lists, params=reader())
    assert walked.stopped_at is None and walked.state == w.root.book.held(R + 1)


def test_the_root_and_the_reader_must_name_one_re_seed_epoch(tmp_path):
    with pytest.raises(ValueError, match="one v5.2 block"):
        mp.MenuNode(first_epoch=90, book=mp.MenuBook(None), lists=mp.ListBook(None),
                    read_commitment=lambda e: None, step_params=mr.v52_step_params(fx.PARAMS, R),
                    reader_params=reader().__class__(**{**{f.name: getattr(reader(), f.name)
                                                          for f in dataclasses.fields(reader())},
                                                       "reseed_at": R + 1}))


# --- the miner's TD across R ---------------------------------------------------------------


def test_the_td_session_runs_the_seed_at_R_and_follows_it(monkeypatch, tmp_path):
    from tests import test_td_v4_session as ts

    s = Signer(tmp_path, "release")
    monkeypatch.setattr(mr, "list_signers", lambda: s.signers_line().encode())
    chain, pool, provider = ts.Chain(s), ts._pool(), ts.Provider()
    seed = ms.reseed_state(R)
    nxt = after_seed(seed)
    chain.commit(seed)
    chain.commit(nxt)
    for params, holds in ((reader(), True), (None, False)):
        sess = ts._session(chain, pool, provider, first_epoch=100, anchor=fx.state(epoch=100),
                           menu_params=params)
        menus = {e: sess.inputs_for(e).menu() for e in (101, R, R + 1)}
        assert (menus[R] == seed) is holds and (menus[R + 1] == nxt) is holds
        if not holds:                                     # the old image carries its menu
            assert menus[R] == ms.carry(menus[101]) and menus[R + 1] == ms.carry(menus[R])
    # A session that starts after R needs nothing from before it: the seed is its start.
    late = ts._session(chain, pool, provider, first_epoch=100, anchor=None, menu_params=reader())
    assert late.inputs_for(R + 1).menu() == nxt
    # A root reveal naming a carry of the seed is an anchor even with no bytes for it.
    carried = ms.carry(nxt)
    anchor = ts._session(chain, pool, provider, first_epoch=100, anchor=None, menu_params=reader(),
                         read_anchor=lambda e: (R + 1, ms.menu_hash(ms.carry(seed)),
                                                R, ms.menu_hash(seed)))
    assert anchor._reveal_anchor(R + 2) == ms.carry(seed)
    assert carried.epoch == R + 2


# --- the seed builder (scripts/build_menu_v5_2_seed.py) and the shipped seed ------------------


def _builder():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "build_menu_v5_2_seed.py"
    spec = importlib.util.spec_from_file_location("build_menu_v5_2_seed", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Lists:
    def get(self, kind, ref):
        return fx.ALLOW if (ref.serial, ref.sha256) == (fx.ALLOW.serial, fx.ALLOW.sha256) else None


def _page(model, prompt, completion):
    import json

    return json.dumps({"data": {"id": model, "endpoints": [
        {"provider_name": "H", "pricing": {"prompt": prompt, "completion": completion}}]}}).encode()


def test_the_builder_copies_each_ids_newest_full_entry_and_prices_it_by_the_rule(tmp_path):
    import json

    b = _builder()
    old = prev_menu(90)
    newer = dataclasses.replace(ms.carry(old), serial=old.serial + 1,
                                entries=tuple(dataclasses.replace(e, mean_out=e.mean_out + 7)
                                              for e in old.entries),
                                coldkey_cooldowns=(ms.ColdkeyCooldown("5Fsome-coldkey", 300),))
    joined = fx.provisional(newer, "lab-c/model-new", "high")
    menus = tmp_path / "reveals"
    menus.mkdir()
    for i, st in enumerate((old, newer, joined)):
        (menus / f"{i}.json").write_text(json.dumps({"menu_next": ms.canonical_json(st).decode()}))
    pages = tmp_path / "pages"
    pages.mkdir()
    for model, p in (("lab-a/model-one", ("0.0000002", "0.0000008")),
                     ("lab-b/model-two", ("0.000001", "0.000004"))):
        (pages / f"{model.replace('/', '__')}.json").write_bytes(_page(model, *p))
    models = tmp_path / "models.txt"
    models.write_text("lab-a/model-one\nlab-b/model-two\n")
    snap = tmp_path / "listing.json"
    snap.write_text(b.snapshot(str(pages), ["lab-a/model-one", "lab-b/model-two"], "T"))
    ids = [HIGH_ID, "lab-b/model-two", "lab-c/model-new@high", "lab-z/never@low"]
    seed, refused, notes = b.build(ids, b.read_menus(str(menus)), b.read_listing(str(snap)),
                                   epoch=200, lists=_Lists())
    assert [r.split(":")[0] for r in refused] == ["lab-c/model-new@high", "lab-z/never@low"]
    assert seed.ids() == (HIGH_ID, "lab-b/model-two")
    high = seed.entry(HIGH_ID)
    assert (high.price_in, high.price_out) == (200_000, 800_000)
    assert high.mean_out == newer.entry(HIGH_ID).mean_out             # the newest full entry
    assert (high.proposer, high.explore_pairs, high.joined_epoch, seed.serial) == ("", 0, 0, 0)
    assert seed.retired == old.retired and seed.coldkey_cooldowns == ()
    assert any("1 would still refuse a join after e200" in n for n in notes)
    # The same inputs give the same bytes.
    again = b.build(ids, b.read_menus(str(menus)), b.read_listing(str(snap)), lists=_Lists())[0]
    assert ms.canonical_json(again) == ms.canonical_json(seed)


HIGH_ID = "lab-a/model-one@high"


def test_the_shipped_seed_is_a_start_the_readers_take_and_priced_by_the_rule(monkeypatch):
    import json
    from pathlib import Path

    from fugal_subnet import ra_pricing

    root = Path(__file__).resolve().parents[1]
    shipped = root / "fugal_subnet" / "routing_data" / "menu_v5_2_seed.json"
    assert shipped.read_bytes() == (root / "data" / "menu_v5_2_seed.json").read_bytes()
    monkeypatch.setattr(ms, "RESEED_PATH", shipped)
    monkeypatch.setattr(ms, "READER_PARAMS", ms.MenuParams(mix=(("any", 1),),
                                                           min_category_accuracy_bp=0))
    seed = ms.reseed_state(26870)
    assert seed.serial == 0 and not seed.provisional and not seed.coldkey_cooldowns
    assert all(e.proposer == "" and not e.provisional for e in seed.entries)
    assert ms.MENU_MIN_ENTRIES <= len(seed.entries) <= ms.MENU_CAP
    assert ms.check_caps(seed) is None
    allow = mp.ListBook(None).get(mr.KIND_MENU_ALLOWLIST, seed.labs)
    assert allow is not None and ms.check_rules(seed, allow) is None
    # The snapshot the builder prices from by default (every seeded model is in it).
    listing = json.loads(Path(_builder().DEFAULT_LISTING).read_text(encoding="utf-8"))
    pages = {p["model"]: p["raw"].encode("utf-8") for p in listing["pages"]}
    for e in seed.entries:
        got = ra_pricing.rule_price(e.model, ra_pricing.endpoints_of_page(pages[e.model], e.model))
        assert (e.price_in, e.price_out) == (got.price_in, got.price_out), e.id
    assert not {r.id for r in seed.retired} & set(seed.ids())
