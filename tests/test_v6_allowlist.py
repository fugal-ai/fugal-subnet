"""v6 menu admission keeps the signed lab and host allowlist (owner decision 2026-12-27) and
v5's price ceiling: an entry joins only when its lab is on the shipped, signed list (with
OpenRouter's `meta-llama` vendor id read as the list's `meta`), an endpoint counts as live
only on a listed host, and a price above $25 / $100 per million tokens neither joins nor
stays. These tests read the real shipped list (marker `real_allowlist`)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from fugal_subnet import menu_rules as MR
from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import menu as M
from fugal_subnet.v6 import wiring as Wi

pytestmark = pytest.mark.real_allowlist

FIX = Path(__file__).parent / "fixtures" / "openrouter_v6_2026-12-27"


def ok_listing(model, **kw):
    row = dict(model=model, live=True, price_in=1_000_000, price_out=4_000_000,
               context_length=K.ENTRY_MIN_CONTEXT, tools=True, reasoning=True) | kw
    return {model: M.Listing(**row)}


def test_the_shipped_list_is_signed_and_read():
    allow = M.admission_allowlist()
    assert allow.signer and allow.serial >= 3
    assert {"anthropic", "openai", "google", "meta", "deepseek"} <= allow.labs
    assert allow == MR.shipped_list(MR.KIND_MENU_ALLOWLIST)


def test_only_allowlisted_labs_join_and_meta_llama_is_meta():
    assert M.entry_rule("anthropic/claude-x", "high", ok_listing("anthropic/claude-x")) is None
    assert M.lab_of("meta-llama/llama-5-405b") == "meta"
    assert M.entry_rule("meta-llama/llama-5-405b", "enabled",
                        ok_listing("meta-llama/llama-5-405b")) is None
    why = M.entry_rule("scamlab/free-tokens", "high", ok_listing("scamlab/free-tokens"))
    assert why is not None and "allowlist" in why


def test_the_price_ceiling_is_v5s():
    assert (K.MAX_PRICE_IN_PICO, K.MAX_PRICE_OUT_PICO) == \
        (MR.MAX_PRICE_IN_PICO, MR.MAX_PRICE_OUT_PICO) == (25_000_000, 100_000_000)
    m = "openai/gpt-x"
    assert M.entry_rule(m, "high", ok_listing(m, price_in=K.MAX_PRICE_IN_PICO,
                                              price_out=K.MAX_PRICE_OUT_PICO)) is None
    assert "ceiling" in M.entry_rule(m, "high", ok_listing(m, price_in=K.MAX_PRICE_IN_PICO + 1))
    assert "ceiling" in M.entry_rule(m, "high", ok_listing(m, price_out=300_000_000))


def test_an_entry_whose_price_rises_above_the_ceiling_leaves():
    a, b = "openai/gpt-a", "anthropic/claude-b"
    state = M.MenuState(epoch=5, entries=(
        M.Entry(id=f"{b}@high", price_in=1, price_out=1, out_mean=1000, joined_epoch=0),
        M.Entry(id=f"{a}@low", price_in=1, price_out=1, out_mean=1000, joined_epoch=0)))
    listing = ok_listing(a, price_in=K.MAX_PRICE_IN_PICO * 2) | ok_listing(b)
    res = M.step_detail(state, M.StepInputs(listing=listing, proposals=(), order_key=b"k" * 32))
    assert [e.id for e in res.state.entries] == [f"{b}@high"]
    assert ("retired", f"{a}@low", M.REASON_PRICE_CEILING) in \
        [(ev.kind, ev.id, ev.detail) for ev in res.events]


def test_live_counts_only_allowlisted_hosts():
    sonnet = json.loads((FIX / "endpoints_anthropic_claude-sonnet-5.6.json").read_text())
    assert Wi.endpoint_live(sonnet)                # anthropic, amazon-bedrock, google-vertex
    only = copy.deepcopy(sonnet)
    only["data"]["endpoints"] = [e for e in only["data"]["endpoints"]
                                 if e["tag"] in ("claude-on-aws", "azure/global")]
    assert only["data"]["endpoints"] and not Wi.endpoint_live(only)    # hosts not listed
    ds = json.loads((FIX / "endpoints_deepseek_deepseek-v3.2.json").read_text())
    assert Wi.endpoint_live(ds)                    # deepinfra/fp4: deepinfra is listed
    unlisted = copy.deepcopy(ds)
    unlisted["data"]["endpoints"] = [e for e in unlisted["data"]["endpoints"]
                                     if e["tag"].split("/")[0] in ("siliconflow", "chutes")]
    assert unlisted["data"]["endpoints"] and not Wi.endpoint_live(unlisted)


def test_host_tags_and_service_tiers():
    assert M.host_allowed("deepinfra/fp8") and M.host_allowed("google-vertex/global")
    assert not M.host_allowed("chutes/fp8") and not M.host_allowed("") \
        and not M.host_allowed(None)
    assert M.host_allowed("google-ai-studio/flex")             # a tier the list names
    assert not M.host_allowed("deepinfra/turbo")               # a tier it does not
