"""v5.1 (gated): host service tiers in the signed lab and host list (e.g. Gemini's
"google-ai-studio/flex", half price). A tier is pinned only when the list names it
(format 3, `tiers`), and a menu adopts such a list only from the gate (ONE helper,
menu_rules.tier_first_epoch). Closed, a format-2 list and every menu are v5's."""
from __future__ import annotations

import hashlib

import pytest

from fugal_subnet import menu_rules as mr
from fugal_subnet import menu_state as ms
from fugal_subnet import v5_rules
from tests import menu_fixtures as fx

FP = {"lab-g": ("host-g",)}
LABS, HOSTS = fx.LABS + ("lab-g",), fx.HOSTS + ("host-g",)


def _list(serial, tiers=(), signer="SHA256:menu-fixture-key"):
    raw = mr.canonical_list_bytes(mr.KIND_MENU_ALLOWLIST, serial, labs=LABS, hosts=HOSTS,
                                  first_party={**dict(fx.FIRST_PARTY), **FP}, tiers=list(tiers))
    parsed = mr.parse_unsigned_list(raw, mr.KIND_MENU_ALLOWLIST)
    return mr.MenuAllowlist(serial=serial, labs=parsed.labs, hosts=parsed.hosts,
                            first_party=parsed.first_party, sha256=hashlib.sha256(raw).hexdigest(),
                            signer=signer, tiers=parsed.tiers), raw


def _req(hosts, quantization="unknown"):
    return {"id": "lab-g/model@low", "model": "lab-g/model", "reasoning": {"effort": "low"},
            "max_tokens": 1000, "provider": {"order": list(hosts), "allow_fallbacks": False},
            "quantization": quantization}


def test_a_list_without_tiers_is_format_2_byte_for_byte_and_one_with_is_format_3():
    raw2 = _list(2)[1]
    assert b'"format": 2' in raw2 and b"tiers" not in raw2
    lst, raw3 = _list(2, ["host-g/flex"])
    assert b'"format": 3' in raw3 and lst.tiers == frozenset({"host-g/flex"})
    shipped = (mr.SIGNED_LISTS_DIR / "menu_allowlist.json").read_bytes()
    # Serial 2 (v0.12.2) and serial 3 (v0.13.0) are format 3; the only tier is Gemini's
    # flex on AI Studio.
    assert mr.parse_unsigned_list(shipped, mr.KIND_MENU_ALLOWLIST).tiers == frozenset(
        {"google-ai-studio/flex"})


@pytest.mark.parametrize("tiers", [["host-g/turbo/extra"], ["host-x/flex"], ["host-g/fp8"],
                                   ["host-g/flex", "host-g/flex"]])
def test_a_bad_tiers_array_is_refused(tiers):
    obj = {"format": 3, "kind": mr.KIND_MENU_ALLOWLIST, "serial": 0, "labs": sorted(LABS),
           "hosts": sorted(HOSTS), "first_party": {k: sorted(v) for k, v in
                                                   sorted({**dict(fx.FIRST_PARTY), **FP}.items())},
           "tiers": tiers}
    import json
    raw = (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode()
    with pytest.raises(mr.ListRefused):
        mr.parse_unsigned_list(raw, mr.KIND_MENU_ALLOWLIST)


def test_a_tier_is_pinned_only_when_the_list_names_it():
    plain, tiered = _list(2)[0], _list(2, ["host-g/flex"])[0]
    assert mr.check_request(_req(["host-g/flex"]), plain).code == "host_tier"
    assert mr.check_request(_req(["host-g/flex"]), tiered) is None           # first-party, no quant
    assert mr.check_request(_req(["host-g/turbo"]), tiered).code == "host_tier"
    assert mr.check_request(_req(["host-g"]), tiered) is None


def test_the_gate_is_one_helper_and_combines_with_repin():
    bpe = v5_rules.BLOCKS_PER_EPOCH
    assert mr.tier_first_epoch(None) is None and not mr.tier_active(10**6, None)
    assert mr.tier_active(300, 300 * bpe) and not mr.tier_active(299, 300 * bpe)
    p = mr.menu_params_v51(fx.PARAMS, 300 * bpe)
    assert p.tiers(300) and p.request_updates(300) and not p.tiers(299)
    assert mr.menu_params_v51(fx.PARAMS, None) is fx.PARAMS
    assert not ms.READER_PARAMS.tiers(10**9)


def test_the_step_holds_a_tier_list_until_the_gate_and_adopts_it_after():
    s = fx.state()                               # menu of epoch 101 -> step to 102
    newer, _raw = _list(3, ["host-g/flex"])
    closed = ms.step_detail(s, fx.inputs(epoch=100, lab_list=newer, lab_list_in_force=fx.ALLOW),
                     fx.PARAMS)
    assert closed.state.labs == s.labs
    assert any(e.kind == "lab_list_held" for e in closed.events)
    opened = ms.step_detail(s, fx.inputs(epoch=100, lab_list=newer, lab_list_in_force=fx.ALLOW),
                     ms.with_v51(fx.PARAMS, tiers_from=0))
    assert opened.state.labs == ms.AllowlistRef(3, newer.sha256)
