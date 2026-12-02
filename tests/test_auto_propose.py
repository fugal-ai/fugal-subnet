"""v0.12.0: a miner's automatic proposals (fugal_subnet/auto_propose.py; MINER_GUIDE,
"Automatic proposals"). OpenRouter's public listing and endpoints pages are fakes here:
no network, no key, no spend."""
from __future__ import annotations

import json

import pytest

from fugal_subnet import auto_propose as ap
from fugal_subnet import chain_proposals as cp
from fugal_subnet import menu_state as ms
from tests import menu_fixtures as fx

HK, CK = "5Fauto-hotkey", "5Fauto-coldkey"


def _catalog(*models) -> bytes:
    return json.dumps({"data": [{"id": m, "created": c, "name": m} for m, c in models]}).encode()


def _ep(tag, quant, prompt="0.000001", completion="0.000004", limit=65536, effort=True):
    return {"tag": tag, "pricing": {"prompt": prompt, "completion": completion},
            "max_completion_tokens": limit, "quantization": quant, "status": 0,
            "supported_parameters": ["max_tokens"] + (["reasoning_effort"] if effort else [])}


def _page(model, *eps) -> bytes:
    return json.dumps({"data": {"id": model, "endpoints": list(eps)}}).encode()


CATALOG = _catalog(
    ("lab-z/blocked", 500),                 # lab not on the signed list
    ("lab-a/model-one", 450),               # on the menu already
    ("lab-c/newest", 400),
    ("lab-c/older", 100),
    ("lab-c/newest:free", 600),             # a variant: never a menu model
)
PAGES = {
    "lab-c/newest": _page("lab-c/newest", _ep("host-a/fp8", "fp8"),
                          _ep("host-b/fp8", "fp8", completion="0.000005"),
                          _ep("host-x/fp8", "fp8", completion="0.0000001"),   # not on the list
                          _ep("host-d/flex", "unknown")),                      # a tier
    "lab-c/older": _page("lab-c/older", _ep("host-a/fp8", "fp8")),
}


class Fetch:
    def __init__(self, pages=PAGES):
        self.pages, self.asked = dict(pages), []

    def __call__(self, model):
        self.asked.append(model)
        if model not in self.pages:
            raise OSError("no page")
        return self.pages[model]


def _menu(epoch=101, **over):
    return fx.wide_state(epoch=epoch, **over)


def test_the_newest_admissible_model_is_chosen_conservatively():
    got, notes = ap.choose(ap.parse_catalog(CATALOG), _menu(), fx.ALLOW, epoch=101,
                           fetch_listing=Fetch())
    assert got is not None and got.model == "lab-c/newest"
    assert got.provider_order == ("host-a/fp8", "host-b/fp8")    # listed, on the list, cheapest
    assert got.reasoning == ("effort", ap.DEFAULT_EFFORT) and got.quantization == "fp8"
    assert got.id == "lab-c/newest@medium"
    # the document a validator reads passes every rule the root applies
    doc = cp.parse_document(got.document(HK))
    assert doc.proposer == HK and doc.provider_order == got.provider_order
    listing = cp.listing_from_page("lab-c/newest", PAGES["lab-c/newest"],
                                   ["host-a/fp8", "host-b/fp8"])
    read = cp.ChainRead(epoch=101, block=101 * 360 - 30, block_hash="ab" * 32,
                        proposals=((HK, cp.proposal_hash(got.document(HK))),),
                        coldkey_of={HK: CK}, serving=frozenset({HK}),
                        reveal=("e00000099", "cd" * 32))
    d = cp.admit(_menu(), read, {cp.proposal_hash(got.document(HK)): got.document(HK)},
                 {cp.proposal_hash(got.document(HK)): listing}, fx.ALLOW, fx.PARAMS)
    assert d.considered[0].verdict == cp.JOINED


def test_no_effort_when_a_host_does_not_take_one():
    pages = {"lab-c/newest": _page("lab-c/newest", _ep("host-a/fp8", "fp8", effort=False))}
    got, _n = ap.choose(ap.parse_catalog(CATALOG), _menu(), fx.ALLOW, epoch=101,
                        fetch_listing=Fetch(pages))
    assert got.reasoning == ("enabled", True) and got.id == "lab-c/newest"


def test_models_on_the_menu_in_cooldown_or_failed_are_passed_over():
    catalog = ap.parse_catalog(CATALOG)
    retired = (ms.Retired("lab-c/newest@medium", 95, ms.REASON_GATE_CATEGORY, 143),)
    got, _n = ap.choose(catalog, _menu(retired=retired), fx.ALLOW, epoch=101,
                        fetch_listing=Fetch())
    assert got.model == "lab-c/older"                              # the id is in cooldown
    got, notes = ap.choose(catalog, _menu(), fx.ALLOW, epoch=101, fetch_listing=Fetch(),
                           skip={"lab-c/newest"})
    assert got.model == "lab-c/older" and any("failed to join" in n for n in notes)
    # a model on the menu is never re-proposed (any reasoning setting)
    on = fx.entry("lab-c/newest", "high")
    got, _n = ap.choose(catalog, fx.wide_state(on, epoch=101), fx.ALLOW, epoch=101,
                        fetch_listing=Fetch())
    assert got.model == "lab-c/older"


def test_nothing_without_a_list_or_for_a_coldkey_in_cooldown():
    catalog = ap.parse_catalog(CATALOG)
    assert ap.choose(catalog, _menu(), None, epoch=101, fetch_listing=Fetch())[0] is None
    menu = _menu(coldkey_cooldowns=(ms.ColdkeyCooldown(CK, 120),))
    assert ap.choose(catalog, menu, fx.ALLOW, epoch=101, fetch_listing=Fetch(),
                     coldkey=CK)[0] is None
    assert ap.choose(catalog, menu, fx.ALLOW, epoch=120, fetch_listing=Fetch(),
                     coldkey=CK)[0] is not None


def test_a_price_over_the_ceiling_or_an_unlisted_lab_is_not_proposed():
    dear = {"lab-c/newest": _page("lab-c/newest", _ep("host-a/fp8", "fp8", completion="0.0009")),
            "lab-c/older": _page("lab-c/older", _ep("host-x/fp8", "fp8"))}
    got, notes = ap.choose(ap.parse_catalog(CATALOG), _menu(), fx.ALLOW, epoch=101,
                           fetch_listing=Fetch(dear))
    assert got is None
    assert any("lab-c/newest: refused by price" in n for n in notes)
    assert any("lab-c/older: no host on the signed list" in n for n in notes)


def test_the_catalog_parser_keeps_menu_model_ids_only():
    got = ap.parse_catalog(CATALOG)
    assert [c.model for c in got] == ["lab-z/blocked", "lab-a/model-one", "lab-c/newest",
                                      "lab-c/older"]
    with pytest.raises(ValueError):
        ap.parse_catalog(b'{"models": []}')


# --- the miner's epochs ------------------------------------------------------------------


def _proposer(tmp_path=None, fetch=None):
    return ap.AutoProposer(hotkey=HK, coldkey=CK, fetch_catalog=lambda: CATALOG,
                           fetch_listing=fetch or Fetch(),
                           state_dir=None if tmp_path is None else str(tmp_path))


def test_no_proposal_without_a_proof_served_last_epoch():
    p = _proposer()
    assert p.step(101, _menu(), fx.ALLOW, served_last_epoch=False) is None
    assert p.current is None


def test_one_proposal_an_epoch_followed_until_it_joins(tmp_path):
    fetch = Fetch()
    p = _proposer(tmp_path, fetch)
    doc = p.step(101, _menu(), fx.ALLOW, served_last_epoch=True)
    assert cp.parse_document(doc).model == "lab-c/newest"
    asked = len(fetch.asked)
    # the same epoch again changes nothing; the next one keeps the pending proposal
    assert p.step(101, _menu(), fx.ALLOW, served_last_epoch=True) == doc
    assert p.step(102, _menu(102), fx.ALLOW, served_last_epoch=True) == doc
    assert len(fetch.asked) == asked                       # nothing new read while pending
    # it joined: the next newest is proposed
    joined = fx.provisional(_menu(103), "lab-c/newest", "medium",
                            hosts=("host-a/fp8", "host-b/fp8"))
    nxt = p.step(103, joined, fx.ALLOW, served_last_epoch=True)
    assert cp.parse_document(nxt).model == "lab-c/older"
    # kept across a restart
    again = _proposer(tmp_path)
    assert again.document() == nxt and again.last_epoch == 103


def test_a_proposal_that_does_not_join_is_set_aside_for_the_cooldown():
    p = _proposer()
    p.step(101, _menu(), fx.ALLOW, served_last_epoch=True)
    for e in range(102, 101 + ap.PENDING_EPOCHS):
        p.step(e, _menu(e), fx.ALLOW, served_last_epoch=True)
        assert p.current.model == "lab-c/newest"
    doc = p.step(101 + ap.PENDING_EPOCHS, _menu(), fx.ALLOW, served_last_epoch=True)
    assert cp.parse_document(doc).model == "lab-c/older"
    assert p.failed["lab-c/newest"] == 101 + ap.PENDING_EPOCHS + ap.COOLDOWN_EPOCHS


def test_the_listing_failing_proposes_nothing():
    def broken():
        raise OSError("down")
    p = ap.AutoProposer(hotkey=HK, fetch_catalog=broken, fetch_listing=Fetch())
    assert p.step(101, _menu(), fx.ALLOW, served_last_epoch=True) is None


# --- the miner's wiring ------------------------------------------------------------------


def test_an_explicit_proposal_wins_and_the_switch_turns_it_off():
    from fugal_subnet.tee import v4_options
    from neurons import miner

    spec = v4_options.parse_proposal(json.dumps({
        "model": "lab-c/model-new", "reasoning": ["effort", "high"],
        "provider_order": ["host-a/fp8"], "quantization": "fp8"}))
    assert miner._auto_proposer(5, True, spec, hotkey=HK) is None
    assert miner._auto_proposer(5, False, None, hotkey=HK) is None
    assert miner._auto_proposer(3, True, None, hotkey=HK) is None
    assert isinstance(miner._auto_proposer(5, True, None, hotkey=HK), ap.AutoProposer)
    for off in ("0", "false", "no", "OFF"):
        assert miner._auto_propose_default(off) is False
    assert miner._auto_propose_default(None) and miner._auto_propose_default("1")


def test_the_miner_step_reads_the_session_and_its_served_proofs():
    import threading
    from types import SimpleNamespace

    from fugal_subnet.benchmarks.slicer import epoch_id_for_block
    from neurons import miner

    menu = _menu()
    session = SimpleNamespace(previous=menu, allowlist=lambda ref: fx.ALLOW)
    proof = {"lock": threading.Lock(), "served": set()}
    held = {"doc": None}
    p = _proposer()
    assert not miner._auto_propose_step(p, held, epoch_index=101, session=session,
                                        current_proof=proof)
    assert held["doc"] is None                              # no proof served for 100
    proof["served"].add(epoch_id_for_block(101))
    p2 = _proposer()
    assert miner._auto_propose_step(p2, held, epoch_index=102, session=session,
                                    current_proof=proof)
    assert cp.parse_document(held["doc"]).model == "lab-c/newest"
    assert not miner._auto_propose_step(p2, held, epoch_index=102, session=session,
                                        current_proof=proof)    # unchanged: no commit


def test_the_miner_serves_whatever_proposal_it_holds():
    from types import SimpleNamespace

    from neurons import miner

    doc = _proposer().step(101, _menu(), fx.ALLOW, served_last_epoch=True)
    syn = SimpleNamespace(proposal=cp.proposal_hash(doc), document=None)
    assert miner._serve_proposal(syn, doc).document == doc.decode("ascii")
    syn = SimpleNamespace(proposal="0" * 64, document=None)
    assert miner._serve_proposal(syn, doc).document is None
