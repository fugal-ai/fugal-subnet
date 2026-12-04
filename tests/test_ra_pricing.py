"""v5.2: the menu prices a model by RouterArena's pricing rule (fugal_subnet/ra_pricing.py).

- The rule: RouterArena's own cases (its tests/test_price_sync.py, rewritten
  here in picodollars), and parity with RouterArena's own script on the two
  committed listing snapshots (tests/fixtures/ra_pricing_expected.json is
  that script's output on them).
- The step: from v5.2 an entry's target price at a refresh, and when it
  becomes full, is its model's rule price, within the price step; a join
  keeps its listed price; with the gate unset nothing changes.
- The audit: the root publishes the listing document its prices came from,
  by sha256, before its commitment; a follower recomputes them from it.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from fugal_subnet import menu_publish as mp
from fugal_subnet import menu_rules as mr
from fugal_subnet import menu_state as ms
from fugal_subnet import ra_pricing as rp
from tests import menu_fixtures as fx

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = json.loads((ROOT / "tests" / "fixtures" / "ra_pricing_expected.json").read_text())


def endpoint(provider, prompt, completion, discount=0, tier=None, quant="unknown", status=0):
    """An endpoint as OpenRouter lists one; prices in dollars per million."""
    return {"provider_name": provider, "service_tier": tier, "quantization": quant,
            "status": status, "pricing": {"prompt": str(prompt / 1e6),
                                          "completion": str(completion / 1e6),
                                          "discount": discount}}


def pico(per_million: float) -> int:
    return round(per_million * 1_000_000)


# --- the rule: RouterArena's own cases ----------------------------------------------------


def test_the_lab_price_is_used_as_charged_discount_included():
    eps = [endpoint("Google AI Studio", 0.375, 1.875, 0.5, tier="flex"),
           endpoint("Google AI Studio", 0.75, 3.75, 0.5),
           endpoint("Google", 0.825, 4.125, 0.5),
           endpoint("Google", 1.35, 6.75, 0.5, tier="priority")]
    got = rp.rule_price("google/model-b", eps)
    assert (got.price_in, got.price_out) == (pico(0.75), pico(3.75))   # not the flex tier
    assert got.basis == "lab" and got.provider == "Google AI Studio"


def test_without_the_lab_the_median_of_full_precision_hosts_as_charged():
    eps = [endpoint("HostA", 0.14, 0.28, quant="fp8"),
           endpoint("HostB", 0.07, 0.14, 0.5, quant="fp8"),     # a discounted host as charged
           endpoint("HostC", 0.1, 0.2),
           endpoint("Cheap4bit", 0.01, 0.02, quant="fp4"),
           endpoint("Down", 0.01, 0.01, status=-5)]
    got = rp.rule_price("deepseek/model-x", eps)
    assert (got.price_in, got.price_out) == (pico(0.1), pico(0.2))
    assert got.basis == "median" and got.hosts == 3


def test_only_low_bit_hosts_still_give_a_price_and_an_even_median_is_the_mean():
    eps = [endpoint("A", 0.1, 0.2, quant="fp4"), endpoint("B", 0.3, 0.4, quant="int4")]
    got = rp.rule_price("x/y", eps)
    assert (got.price_in, got.price_out) == (pico(0.2), pico(0.3))


def test_no_standard_tier_endpoint_means_no_price():
    assert rp.rule_price("openai/m", [endpoint("OpenAI", 2, 10, tier="flex")]) is None
    assert rp.rule_price("openai/m", None) is None
    assert rp.rule_price("openai/m", [{"provider_name": "OpenAI", "pricing": {"prompt": "-1",
                                                                             "completion": "1"}}]) is None


def test_inactive_endpoints_count_only_when_none_is_active():
    eps = [endpoint("H1", 1, 1, status=-1), endpoint("H2", 3, 3)]
    assert rp.rule_price("v/m", eps).price_in == pico(3)
    eps = [endpoint("H1", 1, 1, status=-1), endpoint("H2", 3, 3, status=-2)]
    assert rp.rule_price("v/m", eps).price_in == pico(2)


def test_prices_are_exact_and_round_half_up_once():
    eps = [{"provider_name": "A", "pricing": {"prompt": "0.0000000000005", "completion": "1e-7"}}]
    got = rp.rule_price("v/m", eps)
    assert (got.price_in, got.price_out) == (1, 100_000)
    eps = [endpoint("A", 0.000001, 0.000001), endpoint("B", 0.000002, 0.000002)]
    assert rp.rule_price("v/m", eps).price_in == 2                    # 1.5 pico -> 2
    assert rp.FIRST_PARTY["google"] == {"Google", "Google AI Studio"}
    assert rp.LOW_BIT == {"fp4", "mxfp4", "nvfp4", "int4"}


# --- parity with RouterArena's own script, on the committed listings ---------------------


def _pages(name):
    doc = json.loads((ROOT / "data" / "observations" / name).read_text(encoding="utf-8"))
    return {p["model"]: p["raw"].encode("utf-8") for p in doc["pages"]}


@pytest.mark.parametrize("name", sorted(EXPECTED["snapshots"]))
def test_the_rule_gives_routerarenas_price_for_every_model_listed(name):
    pages = _pages(name)
    expected = EXPECTED["snapshots"][name]
    assert set(pages) == set(expected) and len(pages) >= 25
    for model, raw in pages.items():
        got = rp.rule_price(model, rp.endpoints_of_page(raw, model))
        assert (None if got is None else [got.price_in, got.price_out]) == expected[model], model
    # The published document gives the same prices.
    doc = rp.rule_document(pages)
    assert rp.prices_from_document(doc) == {m: tuple(v) for m, v in expected.items() if v}


# --- the listing document and the root's read ------------------------------------------


PAGES = {
    "lab-a/model-one": json.dumps({"data": {"id": "lab-a/model-one", "endpoints": [
        endpoint("HostA", 0.2, 0.8), endpoint("HostB", 0.4, 1.6), endpoint("HostC", 0.3, 1.2),
        endpoint("HostD", 0.01, 0.01, quant="fp4")]}}).encode(),
    "lab-b/model-two": json.dumps({"data": {"id": "lab-b/model-two", "endpoints": [
        endpoint("Big", 3.0, 12.0)]}}).encode(),
}


def test_read_rule_prices_leaves_out_what_it_cannot_read():
    def fetch(model):
        if model == "lab-z/missing":
            raise OSError("404")
        return {"lab-c/other": b"not json"}.get(model) or PAGES[model]

    got = rp.read_rule_prices(["lab-b/model-two", "lab-a/model-one", "lab-z/missing",
                               "lab-c/other"], fetch)
    assert got.prices == {"lab-a/model-one": (pico(0.3), pico(1.2)),
                          "lab-b/model-two": (pico(3.0), pico(12.0))}
    assert got.unread == ("lab-c/other", "lab-z/missing")
    assert got.listing_sha256 == hashlib.sha256(got.document).hexdigest()
    assert rp.prices_from_document(got.document) == got.prices
    for bad in (got.document + b" ", b"{}", got.document.replace(b"rule-listing-v1", b"x")):
        with pytest.raises(ValueError):
            rp.prices_from_document(bad)
    with pytest.raises(ValueError, match="the listing page is of"):
        rp.endpoints_of_page(PAGES["lab-b/model-two"], "lab-a/model-one")


# --- the step ---------------------------------------------------------------------------------

V52 = ms.with_v51(fx.PARAMS, v52_from=0)             # v5.2 step rules, no re-seed
CADENCE = dataclasses.replace(fx.PARAMS, refresh_epochs=ms.MENU_REFRESH_EPOCHS)
V52_CADENCE = ms.with_v51(CADENCE, v52_from=0)
HIGH = "lab-a/model-one@high"


def _rule(price_in, price_out, model="lab-a/model-one"):
    return {model: (price_in, price_out)}


def test_from_v52_a_refresh_takes_the_rule_price_within_the_step():
    state = fx.state()
    e = state.entry(HIGH)
    out = ms.step(state, fx.inputs(rule_prices=_rule(150_000, 500_000)), V52)
    assert (out.entry(HIGH).price_in, out.entry(HIGH).price_out) == (150_000, 500_000)
    # Both settings of the model take it; a model with no rule price keeps its own.
    assert out.entry("lab-a/model-one@low").price_in == 150_000
    assert out.entry("lab-b/model-two").price_in == state.entry("lab-b/model-two").price_in
    # At most a factor of MENU_PRICE_STEP a refresh; a 0 is no change.
    far = ms.step(state, fx.inputs(rule_prices=_rule(e.price_in * 100, 0)), V52).entry(HIGH)
    assert (far.price_in, far.price_out) == (e.price_in * ms.MENU_PRICE_STEP, e.price_out)
    low = ms.step(state, fx.inputs(rule_prices=_rule(1, 1)), V52).entry(HIGH)
    assert low.price_in == -(-e.price_in // ms.MENU_PRICE_STEP)
    assert ms.check_transition(state, ms.step(state, fx.inputs(rule_prices=_rule(1, 1)), V52),
                               V52) is None


def test_the_rule_price_wins_over_the_votes_and_the_votes_keep_the_limit():
    state = fx.state()
    reads = (fx.read("lab-a/model-one", "host-a/fp8", price_in=900_000, limit=64_000),
             fx.read("lab-a/model-one", "host-b/fp8", price_in=900_000, limit=64_000))
    got = ms.step(state, fx.inputs(host_reads=reads, rule_prices=_rule(120_000, 410_000)),
                  V52).entry(HIGH)
    assert (got.price_in, got.price_out, got.max_tokens) == (120_000, 410_000, 64_000)
    plain = ms.step(state, fx.inputs(host_reads=reads), V52).entry(HIGH)
    assert plain.price_in == 400_000                      # the votes, x4 at most, as before


def test_rule_prices_move_nothing_outside_a_refresh_epoch():
    state = fx.state(epoch=104)                             # the step writes 105: no refresh
    got = ms.step(state, fx.inputs(epoch=103, rule_prices=_rule(150_000, 500_000)), V52_CADENCE)
    assert got == ms.carry(state)
    at = fx.state(epoch=ms.MENU_REFRESH_EPOCHS * 6 - 1)
    got = ms.step(at, fx.inputs(epoch=at.epoch - 1, rule_prices=_rule(150_000, 500_000)),
                  V52_CADENCE)
    assert got.entry(HIGH).price_in == 150_000


def test_a_join_keeps_its_listed_price_and_takes_the_rule_price_when_it_becomes_full():
    pid = "lab-c/model-new@high"
    joined = fx.provisional(fx.state(epoch=100))
    listed = joined.entry(pid)
    start = ms.carry(joined)                                 # menu of 101; joined at 100
    inputs = fx.inputs(epoch=100, gates=(fx.gate(pid),),
                       rule_prices=_rule(listed.price_in // 2, listed.price_out * 2,
                                         model="lab-c/model-new"))
    full = ms.step(start, inputs, ms.with_v51(CADENCE, v52_from=0)).entry(pid)
    assert not full.provisional
    assert (full.price_in, full.price_out) == (listed.price_in // 2, listed.price_out * 2)
    before = ms.step(start, inputs, CADENCE).entry(pid)
    assert (before.price_in, before.price_out) == (listed.price_in, listed.price_out)


def test_the_gate_unset_ignores_rule_prices_byte_for_byte():
    state = fx.state()
    for params in (fx.PARAMS, ms.with_v51(fx.PARAMS, v52_from=103),
                   mr.v52_step_params(fx.PARAMS, None)):
        today = ms.step_detail(state, fx.inputs(), params)
        got = ms.step_detail(state, fx.inputs(rule_prices=_rule(150_000, 500_000),
                                              rule_listing=b"x"), params)
        assert ms.canonical_json(got.state) == ms.canonical_json(today.state)
        assert got.events == today.events


@pytest.mark.parametrize("bad", [{"lab-a/model-one": (1,)}, {"lab-a/model-one": (-1, 2)},
                                 {"lab-a/model-one": (1.5, 2)}, {"": (1, 2)}, [("x", 1, 2)]])
def test_rule_prices_that_are_not_prices_are_refused(bad):
    with pytest.raises(ValueError):
        ms.step(fx.state(), fx.inputs(rule_prices=bad), V52)


def test_the_root_reads_the_listing_only_when_its_step_prices():
    state = fx.state(epoch=ms.MENU_REFRESH_EPOCHS * 6 - 1)
    assert ms.rule_prices_needed(state, state.epoch - 1, V52_CADENCE)
    assert not ms.rule_prices_needed(state, state.epoch - 1, CADENCE)
    quiet = fx.state(epoch=104)
    assert not ms.rule_prices_needed(quiet, 103, V52_CADENCE)
    joined = ms.carry(fx.provisional(fx.state(epoch=103)))
    assert ms.rule_prices_needed(joined, 103, V52_CADENCE)


# --- the root publishes the listing; a follower's audit recomputes the prices ----------------

NETUID, BUCKET, BPE = 7, "fugal-test-reveals", 10


@pytest.fixture
def world(tmp_path, monkeypatch):
    from tests import test_menu_publish as tmp
    from tests.signed_list_fixtures import Signer

    fx.allow_small_menus(monkeypatch)
    s = Signer(tmp_path, "release")
    monkeypatch.setattr(mr, "list_signers", lambda: s.signers_line().encode())
    every = dataclasses.replace(ms.READER_PARAMS, refresh_epochs=1)    # the step's cadence
    w = tmp.World(tmp_path, s, step_params=V52, reader_params=every)
    w.publisher = mp.MenuPublisher(netuid=NETUID, store=w.store, held=w.root.book.held,
                                   lists=w.root.lists, clock=w.clock, params=every,
                                   listing_bytes=w.root.book.bytes_of)
    return tmp, w


def _priced(k, *, root=True):
    if not root:
        return fx.inputs(epoch=k)
    got = rp.read_rule_prices(["lab-a/model-one", "lab-b/model-two"], PAGES.__getitem__)
    return fx.inputs(epoch=k, rule_prices=got.prices, rule_listing=got.document)


@pytest.mark.parametrize("serve", [True, False])
def test_the_followers_audit_recomputes_the_roots_rule_prices(world, serve):
    from fugal_subnet.benchmarks.slicer import epoch_id_for_block

    tmp, w = world
    node = w.node("follower")

    def root_listing(k):
        path = w.epoch_dir / epoch_id_for_block(k) / "reveal.json"
        return mp.rule_listing_of_reveal(json.loads(path.read_text())) if path.exists() else None

    node.root_rule_listing = root_listing
    node.fetch_listing = ((lambda h: mp.fetch_rule_listing(h, bucket=BUCKET, netuid=NETUID,
                                                           opener=w.store.opener))
                          if serve else None)
    audits = {}
    for k in range(100, 104):
        w.chain.block = k * BPE
        audits[k] = w.follower_epoch(node, k, _priced(k, root=False))[1].get(mp.REVEAL_AUDIT)
        w.root_epoch(k, _priced(k))
    menu = w.root.book.held(102)
    assert (menu.entry(HIGH).price_in, menu.entry(HIGH).price_out) == (pico(0.3), pico(1.2))
    reveal = json.loads((w.epoch_dir / epoch_id_for_block(100) / "reveal.json").read_text())
    h = mp.rule_listing_of_reveal(reveal)
    assert h is not None and [mp.RULE_PRICE_EVENT, "lab-b/model-two",
                              f"{pico(3.0)}/{pico(12.0)}"] in reveal[mp.REVEAL_EVENTS]
    assert w.store.objects[mp.listing_object(NETUID, h)] == w.root.book.bytes_of(h)
    for k in (102, 103):
        if serve:
            assert audits[k]["differences"] == [] and audits[k]["rule_listing"] == mp.rule_listing_of_reveal(
                json.loads((w.epoch_dir / epoch_id_for_block(k - 2) / "reveal.json").read_text()))
        else:
            # Audited with no rule prices: the step that moved the prices differs.
            assert "no bytes" in audits[k]["rule_listing"]
            assert bool(audits[k]["differences"]) is (k == 102)


def test_a_menu_whose_listing_is_not_held_is_not_committed(world):
    tmp, w = world
    w.publisher.listing_bytes = None
    for k in range(100, 103):
        w.root_epoch(k, _priced(k))
    assert w.chain.read(102) is None
