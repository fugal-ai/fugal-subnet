"""Protocol v6 admission's "live" rule (v6/wiring.endpoint_live, listing_from_pages) on real
OpenRouter listings.

The fixtures under tests/fixtures/openrouter_v6_2026-12-27/ are unauthenticated public GETs
captured 2026-12-27 (no key): three entries of GET /api/v1/models (models_subset.json, the
entries kept byte-for-byte as parsed JSON) and the full GET
/api/v1/models/<id>/endpoints answer for each. LIVE = at least one endpoint with an
available status (an integer >= 0) and a positive prompt and completion price."""
import copy
import json
from pathlib import Path

from fugal_subnet.v6 import menu as M
from fugal_subnet.v6 import wiring as Wi

FIX = Path(__file__).parent / "fixtures" / "openrouter_v6_2026-12-27"
SONNET = "anthropic/claude-sonnet-5.6"
DEEPSEEK = "deepseek/deepseek-v3.2"
FREE = "prime-intellect/intellect-4:free"
FILES = {SONNET: "endpoints_anthropic_claude-sonnet-5.6.json",
         DEEPSEEK: "endpoints_deepseek_deepseek-v3.2.json",
         FREE: "endpoints_prime-intellect_intellect-4_free.json"}


def page() -> bytes:
    return (FIX / "models_subset.json").read_bytes()


def endpoints(model: str) -> dict:
    return json.loads((FIX / FILES[model]).read_text())


def all_endpoints() -> dict:
    return {m: (FIX / f).read_bytes() for m, f in FILES.items()}


def test_real_listings_have_the_shape_the_parser_reads():
    for m in FILES:
        doc = endpoints(m)
        assert doc["data"]["id"] == m
        eps = doc["data"]["endpoints"]
        assert eps and all(type(e["status"]) is int for e in eps)
        assert all({"prompt", "completion"} <= set(e["pricing"]) for e in eps)


def test_priced_models_with_a_serving_endpoint_are_live():
    assert Wi.endpoint_live(endpoints(SONNET))
    assert Wi.endpoint_live(endpoints(DEEPSEEK))


def test_a_free_model_is_not_live():
    """Its only endpoint serves (status 0) but has no price."""
    assert not Wi.endpoint_live(endpoints(FREE))


def test_live_needs_an_endpoint_with_an_available_status():
    doc = endpoints(DEEPSEEK)
    down = copy.deepcopy(doc)
    for e in down["data"]["endpoints"]:
        e["status"] = -2
    assert not Wi.endpoint_live(down)
    one_up = copy.deepcopy(down)
    one_up["data"]["endpoints"][-1]["status"] = 0
    assert Wi.endpoint_live(one_up)
    no_status = copy.deepcopy(doc)
    for e in no_status["data"]["endpoints"]:
        del e["status"]
    assert not Wi.endpoint_live(no_status)
    odd = copy.deepcopy(doc)
    for e in odd["data"]["endpoints"]:
        e["status"] = "0"
    assert not Wi.endpoint_live(odd)


def test_live_needs_a_priced_endpoint():
    doc = copy.deepcopy(endpoints(SONNET))
    for e in doc["data"]["endpoints"]:
        e["pricing"]["completion"] = "0"
    assert not Wi.endpoint_live(doc)
    doc["data"]["endpoints"][0]["pricing"]["completion"] = "0.00001"
    assert Wi.endpoint_live(doc)


def test_malformed_listings_are_not_live():
    for doc in (None, [], {}, {"data": None}, {"data": {"endpoints": None}},
                {"data": {"endpoints": {"a": 1}}}, {"data": {"endpoints": ["x", 3]}}):
        assert not Wi.endpoint_live(doc)


def test_listing_from_real_pages():
    got = Wi.listing_from_pages(page(), set(FILES), all_endpoints())
    s, d, f = got[SONNET], got[DEEPSEEK], got[FREE]
    assert s.live and d.live and not f.live
    assert (s.price_in, s.price_out) == (2_000_000, 10_000_000)       # $2 / $10 per M tokens
    assert d.price_in == 260_000                                       # $0.26 per M
    assert s.context_length >= 131_072 and s.tools and s.reasoning
    assert f.price_in == 0 and f.price_out == 0
    # the entry rule admits the live, priced, tool-and-reasoning model
    assert M.entry_rule(SONNET, "high", got) is None
    assert M.entry_rule(FREE, "high", got) is not None


def test_no_endpoints_listing_read_is_not_live():
    got = Wi.listing_from_pages(page(), {SONNET}, {})
    assert not got[SONNET].live
    assert M.entry_rule(SONNET, "high", got) is not None
