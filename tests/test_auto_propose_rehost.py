"""v0.12.2: a miner's automatic proposals choose hosts first-party first and re-host
entries retired for health (fugal_subnet/auto_propose.py; MINER_GUIDE, "Automatic
proposals"). OpenRouter's public listing and endpoints pages are fakes here: no
network, no key, no spend."""
from __future__ import annotations

import json

from fugal_subnet import auto_propose as ap
from fugal_subnet import chain_proposals as cp
from fugal_subnet import menu_state as ms
from tests import menu_fixtures as fx

HK, CK = "5Frehost-hotkey", "5Frehost-coldkey"

# A list shaped like the signed list in force (fugal_subnet/signed_lists): google's
# first-party hosts are its AI Studio and Vertex, amazon's is Bedrock.
LABS = ("amazon", "deepseek", "google", "lab-a", "lab-b", "lab-d")
HOSTS = ("amazon-bedrock", "deepinfra", "google-ai-studio", "google-vertex/global",
         "host-a", "host-b", "host-c", "host-d", "inference-net")
ALLOW = fx.allowlist(labs=LABS, hosts=HOSTS, first_party={
    "amazon": ("amazon-bedrock",),
    "google": ("google-ai-studio", "google-vertex/global"),
    "lab-a": ("host-c", "host-d"), "lab-b": ("host-c", "host-d"), "lab-d": ("host-c", "host-d")})
# Menu params with request updates (and so health re-admission) open.
OPEN = ms.with_v51(fx.PARAMS, request_updates_from=0)


def _menu(*extra, epoch=101, **over):
    """fx.wide_state naming ALLOW as the list in force."""
    over.setdefault("labs", ms.AllowlistRef(ALLOW.serial, ALLOW.sha256))
    return fx.wide_state(*extra, epoch=epoch, **over)


ARGON = "google/argon"
ARGON_PIN = ("google-ai-studio", "google-vertex/global")


def _ep(tag, quant="unknown", prompt="0.000001", completion="0.000004", status=0,
        uptime=100, effort=True):
    return {"tag": tag, "pricing": {"prompt": prompt, "completion": completion},
            "max_completion_tokens": 65536, "quantization": quant, "status": status,
            "uptime_last_30m": uptime,
            "supported_parameters": ["max_tokens"] + (["reasoning_effort"] if effort else [])}


def _page(model, *eps) -> bytes:
    return json.dumps({"data": {"id": model, "endpoints": list(eps)}}).encode()


def _catalog(*models) -> bytes:
    return json.dumps({"data": [{"id": m, "created": c} for m, c in models]}).encode()


class Fetch:
    def __init__(self, pages):
        self.pages, self.asked = dict(pages), []

    def __call__(self, model):
        self.asked.append(model)
        if model not in self.pages:
            raise OSError("no page")
        return self.pages[model]


ARGON_PAGE = _page(ARGON, _ep("google-ai-studio"),
                   _ep("google-vertex/global", status=-2, uptime=12.5))   # Vertex is down


def _argon_on_menu(epoch=100):
    return _menu(fx.entry(ARGON, "low", provider_order=ARGON_PIN), epoch=epoch)


def _argon_retired(reason=ms.REASON_FAILING, epoch=101, cooldown_until=148):
    return _menu(epoch=epoch, retired=(
        ms.Retired(f"{ARGON}@low", epoch - 1, reason, cooldown_until),))


def _proposer(pages, catalog=b'{"data": []}', state_dir=None):
    return ap.AutoProposer(hotkey=HK, coldkey=CK, fetch_catalog=lambda: catalog,
                           fetch_listing=Fetch(pages), state_dir=state_dir)


def test_argon_retired_failing_is_rehosted_on_the_healthy_first_party_host(tmp_path):
    p = _proposer({ARGON: ARGON_PAGE}, state_dir=str(tmp_path))
    # the miner sees argon@low on the menu, pinned to AI Studio and Vertex
    assert p.step(100, _argon_on_menu(), ALLOW, served_last_epoch=True, params=OPEN) is None
    assert p.known[f"{ARGON}@low"].provider_order == ARGON_PIN
    # it is retired failing; Vertex is down, AI Studio is healthy: re-proposed there
    doc = p.step(101, _argon_retired(), ALLOW, served_last_epoch=True, params=OPEN)
    got = cp.parse_document(doc)
    assert got.model == ARGON and got.id == f"{ARGON}@low"
    assert got.provider_order == ("google-ai-studio",) and got.quantization == "unknown"
    assert got.reasoning == ("effort", "low")
    assert p.current.rehost_of == ARGON_PIN and "health re-host" in p.current.why()
    # the root admits it before the id's cooldown ends (a health retirement)
    raw = doc
    h = cp.proposal_hash(raw)
    read = cp.ChainRead(epoch=101, block=101 * 360 - 30, block_hash="ab" * 32,
                        proposals=((HK, h),), coldkey_of={HK: CK}, serving=frozenset({HK}),
                        reveal=("e00000099", "cd" * 32))
    listing = cp.listing_from_page(ARGON, ARGON_PAGE, ["google-ai-studio"])
    d = cp.admit(_argon_retired(), read, {h: raw}, {h: listing}, ALLOW, OPEN)
    assert d.considered[0].verdict == cp.JOINED
    # kept across a restart, re-host and all
    again = _proposer({ARGON: ARGON_PAGE}, state_dir=str(tmp_path))
    assert again.document() == doc and again.current.rehost_of == ARGON_PIN
    assert f"{ARGON}@low" in again.known


def test_no_rehost_before_request_updates_open_or_on_the_order_that_failed():
    p = _proposer({ARGON: ARGON_PAGE})
    p.step(100, _argon_on_menu(), ALLOW, served_last_epoch=True, params=OPEN)
    # params that do not open request updates (v5 before v5.1.1): nothing re-hosted
    assert p.step(101, _argon_retired(), ALLOW, served_last_epoch=True,
                  params=fx.PARAMS) is None
    assert p.step(102, _argon_retired(epoch=102), ALLOW, served_last_epoch=True, params=None) is None
    # only the pair it failed on is listed healthy and no single host is offered: none
    retired = _argon_retired()
    known = {f"{ARGON}@low": ap.Known(ARGON, ("effort", "low"), ("google-ai-studio",),
                                      "unknown")}
    page = _page(ARGON, _ep("google-ai-studio"), _ep("google-vertex/global", status=-5))
    got, notes, reads = ap.choose_rehost(retired, ALLOW, epoch=101, known=known, params=OPEN,
                                         fetch_listing=Fetch({ARGON: page}))
    assert got is None and reads == 1
    assert any("only the order it failed on is healthy" in n for n in notes)


def test_gate_answered_retirement_in_cooldown_is_skipped():
    menu = _argon_retired(ms.REASON_GATE_ANSWERED, cooldown_until=150)
    known = {f"{ARGON}@low": ap.Known(ARGON, ("effort", "low"), ARGON_PIN, "unknown")}
    due, _n = ap.rehosts_due(menu, known, ALLOW, epoch=101, params=OPEN)
    assert due == []
    fetch = Fetch({ARGON: ARGON_PAGE})
    got, _n, reads = ap.choose_rehost(menu, ALLOW, epoch=101, known=known, params=OPEN,
                                      fetch_listing=fetch)
    assert got is None and reads == 0 and fetch.asked == []
    # and the new-model path does not file the id either while it is in cooldown
    p = _proposer({ARGON: ARGON_PAGE}, catalog=_catalog((ARGON, 900)))
    p.known = dict(known)
    assert p.step(101, menu, ALLOW, served_last_epoch=True, params=OPEN) is None
    # nor any other setting of its model while that cooldown runs
    got, notes = ap.choose(ap.parse_catalog(_catalog((ARGON, 900))), menu, ALLOW, epoch=101,
                           fetch_listing=Fetch({ARGON: ARGON_PAGE}))
    assert got is None and any("in cooldown" in n for n in notes)
    got, _n = ap.choose(ap.parse_catalog(_catalog((ARGON, 900))), menu, ALLOW, epoch=150,
                        fetch_listing=Fetch({ARGON: ARGON_PAGE}))
    assert got is not None and got.model == ARGON


def test_rehosts_come_before_new_models_and_newest_retirement_first():
    newer = "google/basalt"
    pages = {ARGON: ARGON_PAGE,
             newer: _page(newer, _ep("google-ai-studio"), _ep("google-vertex/global")),
             "deepseek/new-one": _page("deepseek/new-one", _ep("deepinfra/fp8", "fp8"))}
    menu = _menu(epoch=101, retired=(
        ms.Retired(f"{ARGON}@low", 99, ms.REASON_FAILING, 147),
        ms.Retired(newer, 100, ms.REASON_GONE, 148)))
    p = _proposer(pages, catalog=_catalog(("deepseek/new-one", 999)))
    p.known = {f"{ARGON}@low": ap.Known(ARGON, ("effort", "low"), ARGON_PIN, "unknown"),
               newer: ap.Known(newer, ("enabled", True), ("google-vertex/us",), "unknown")}
    got = cp.parse_document(p.step(101, menu, ALLOW, served_last_epoch=True, params=OPEN))
    assert got.model == newer                        # retired at 100, newer than argon's 99
    assert got.provider_order == ("google-ai-studio", "google-vertex/global")


def test_first_party_bedrock_is_chosen_over_a_cheaper_mxfp4_third_party():
    model = "amazon/ergo-1.0"
    page = _page(model, _ep("amazon-bedrock", completion="0.000006"),
                 _ep("inference-net/mxfp4", "mxfp4", completion="0.000001"))
    got, _n = ap.choose(ap.parse_catalog(_catalog((model, 500))), _menu(epoch=101),
                        ALLOW, epoch=101, fetch_listing=Fetch({model: page}))
    assert got is not None and got.provider_order == ("amazon-bedrock",)
    assert got.quantization == "unknown"


def test_an_fp8_third_party_is_preferred_to_a_cheaper_sub_8_bit_one():
    model = "deepseek/v9"
    page = _page(model, _ep("deepinfra/fp8", "fp8", completion="0.000003"),
                 _ep("inference-net/mxfp4", "mxfp4", completion="0.000001"))
    got, _n = ap.choose(ap.parse_catalog(_catalog((model, 500))), _menu(epoch=101),
                        ALLOW, epoch=101, fetch_listing=Fetch({model: page}))
    assert got.provider_order == ("deepinfra/fp8",)
    # with only the sub-8-bit host listed, it is still proposed
    page = _page(model, _ep("inference-net/mxfp4", "mxfp4"))
    got, _n = ap.choose(ap.parse_catalog(_catalog((model, 500))), _menu(epoch=101),
                        ALLOW, epoch=101, fetch_listing=Fetch({model: page}))
    assert got.provider_order == ("inference-net/mxfp4",)


def test_an_unhealthy_host_is_never_pinned():
    model = "google/slate"
    page = _page(model, _ep("google-ai-studio", uptime=40.0), _ep("google-vertex/global"))
    got, _n = ap.choose(ap.parse_catalog(_catalog((model, 500))), _menu(epoch=101),
                        ALLOW, epoch=101, fetch_listing=Fetch({model: page}))
    assert got.provider_order == ("google-vertex/global",)
    page = _page(model, _ep("google-ai-studio", status=-2))
    got, notes = ap.choose(ap.parse_catalog(_catalog((model, 500))), _menu(epoch=101),
                           ALLOW, epoch=101, fetch_listing=Fetch({model: page}))
    assert got is None and any("healthily" in n for n in notes)


def test_host_rank():
    assert ap.host_rank("google-ai-studio", "google", ALLOW) == 0
    assert ap.host_rank("amazon-bedrock", "amazon", ALLOW) == 0
    assert ap.host_rank("deepinfra/fp8", "deepseek", ALLOW) == 1
    assert ap.host_rank("deepinfra/bf16", "deepseek", ALLOW) == 1
    assert ap.host_rank("inference-net/mxfp4", "amazon", ALLOW) == 2
    assert ap.host_rank("amazon-bedrock", "google", ALLOW) == 2     # not google's first party


def test_the_miner_step_passes_the_sessions_menu_params():
    import threading
    from types import SimpleNamespace

    from fugal_subnet.benchmarks.slicer import epoch_id_for_block
    from neurons import miner

    p = _proposer({ARGON: ARGON_PAGE})
    proof = {"lock": threading.Lock(), "served": {epoch_id_for_block(99),
                                                  epoch_id_for_block(100)}}
    held = {"doc": None}
    s1 = SimpleNamespace(previous=_argon_on_menu(), allowlist=lambda ref: ALLOW,
                         menu_params=OPEN)
    assert not miner._auto_propose_step(p, held, epoch_index=100, session=s1,
                                        current_proof=proof)
    s2 = SimpleNamespace(previous=_argon_retired(), allowlist=lambda ref: ALLOW,
                         menu_params=OPEN)
    assert miner._auto_propose_step(p, held, epoch_index=101, session=s2, current_proof=proof)
    assert cp.parse_document(held["doc"]).provider_order == ("google-ai-studio",)
