"""Protocol v5.2: a model's price by RouterArena's pricing rule (root only).

From the v5.2 block the menu prices a model the way RouterArena prices it, so
that the cost the subnet scores is the cost RouterArena scores. This module is
that rule, re-implemented on integers from RouterArena's own price sync,
scripts/pricing/sync_openrouter.py (`model_price`; RouterArena, Apache-2.0,
read at its commit 00cb25a of 2026-11-16). Its FIRST_PARTY map and LOW_BIT set
are kept as they are there.

THE RULE, on one model's OpenRouter endpoints listing
(https://openrouter.ai/api/v1/models/<model>/endpoints, public, no key):

  1. only standard-tier endpoints count (`service_tier` absent or
     "standard": no flex, priority or batch tier), each with a prompt and a
     completion price that is a non-negative number;
  2. of those, only the active ones (`status` >= 0) when any are active;
  3. prices as listed: the listed price is what is charged, so a provider's
     current discount is included;
  4. when the model's own lab sells it (the provider names FIRST_PARTY gives
     for the model id's vendor prefix), the lab's lowest price: the endpoint
     with the lowest prompt + completion price, the first listed on a tie;
  5. otherwise the median over the hosts, prompt and completion each,
     leaving out 4-bit quantizations (LOW_BIT) when a higher-precision host
     is listed (the mean of the two middle prices for an even count).

INTEGERS. A listed price is a decimal string in dollars per token; it is
read exactly (a Fraction) and the result is rounded half up once, to whole
picodollars per token, the unit of a menu price (menu_state.PICO).
RouterArena keeps dollars per million tokens rounded to six decimals, which
is the same resolution; the two can differ only where a median lands on half
a picodollar.

What reads the listing (the network) is handed in (`read_rule_prices`'s
`fetch`): this module is pure.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

PICO = 10**12                    # picodollars in a dollar (menu_state.PICO)

# The lab's own provider name(s) on OpenRouter, by the model id's vendor
# prefix: RouterArena's FIRST_PARTY, as it is there.
FIRST_PARTY: dict[str, frozenset[str]] = {
    "anthropic": frozenset({"Anthropic"}),
    "deepseek": frozenset({"DeepSeek"}),
    "google": frozenset({"Google", "Google AI Studio"}),
    "inclusionai": frozenset({"inclusionAI"}),
    "minimax": frozenset({"Minimax", "MiniMax"}),
    "mistralai": frozenset({"Mistral"}),
    "moonshotai": frozenset({"Moonshot AI"}),
    "nvidia": frozenset({"NVIDIA"}),
    "openai": frozenset({"OpenAI"}),
    "qwen": frozenset({"Alibaba"}),
    "upstage": frozenset({"Upstage"}),
    "x-ai": frozenset({"xAI"}),
    "xiaomi": frozenset({"Xiaomi"}),
    "z-ai": frozenset({"Z.AI"}),
}
# Quantizations below 8 bits: a cheaper, degraded variant, not the model's
# standard serving (RouterArena's LOW_BIT).
LOW_BIT = frozenset({"fp4", "mxfp4", "nvfp4", "int4"})
# The most bytes of one model's listing page read (as tee.endpoint_reads.
# MAX_LISTING_BYTES bounds the TD's own reads).
MAX_PAGE_BYTES = 2_000_000


@dataclass(frozen=True)
class RulePrice:
    """A model's price by the rule: integer picodollars per prompt and per
    completion token, and how it was found ("lab": the lab's own lowest
    price, from `provider`; "median": the median of `hosts` hosts)."""

    price_in: int
    price_out: int
    basis: str
    provider: str = ""
    hosts: int = 1


def _round_half_up(x: Fraction) -> int:
    return int((2 * x + 1) // 2)


def _pico(per_token) -> Fraction | None:
    """A listed price (dollars per token: a decimal string, or a number) in
    picodollars per token, exactly; None when it is not one: missing, not a
    number, or negative (OpenRouter lists -1 for "varies")."""
    if per_token is None or isinstance(per_token, bool):
        return None
    if not isinstance(per_token, (str, int, float)):
        return None
    try:
        value = Fraction(str(per_token).strip())
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None
    if value < 0:
        return None
    return value * PICO


def _prices(endpoint) -> tuple[Fraction, Fraction] | None:
    pricing = endpoint.get("pricing") if isinstance(endpoint, Mapping) else None
    if not isinstance(pricing, Mapping):
        return None
    p_in, p_out = _pico(pricing.get("prompt")), _pico(pricing.get("completion"))
    if p_in is None or p_out is None:
        return None
    return p_in, p_out


def _active(endpoint: Mapping) -> bool:
    status = endpoint.get("status") or 0
    return (isinstance(status, (int, float)) and not isinstance(status, bool)
            and status >= 0)


def _median(values: list[Fraction]) -> Fraction:
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def lab_providers(model: str) -> frozenset[str]:
    """The provider names that are `model`'s own lab on OpenRouter."""
    return FIRST_PARTY.get(str(model).split("/")[0], frozenset())


def rule_price(model: str, endpoints) -> RulePrice | None:
    """`model`'s price by the rule (the module docstring) from its listed
    `endpoints` (the listing page's `data.endpoints`), or None when no
    standard-tier endpoint lists a price."""
    standard = [e for e in (endpoints or ()) if isinstance(e, Mapping)
                and e.get("service_tier") in (None, "standard") and _prices(e) is not None]
    active = [e for e in standard if _active(e)]
    candidates = active or standard
    if not candidates:
        return None
    lab = lab_providers(model)
    own = [e for e in candidates if e.get("provider_name") in lab]
    if own:
        best = min(own, key=lambda e: sum(_prices(e)))       # the first listed on a tie
        p_in, p_out = _prices(best)
        return RulePrice(_round_half_up(p_in), _round_half_up(p_out), "lab",
                         provider=str(best.get("provider_name")), hosts=1)
    hosts = [e for e in candidates if str(e.get("quantization")) not in LOW_BIT] or candidates
    prices = [_prices(e) for e in hosts]
    return RulePrice(_round_half_up(_median([p[0] for p in prices])),
                     _round_half_up(_median([p[1] for p in prices])), "median",
                     hosts=len(prices))


def endpoints_of_page(raw: bytes, model: str | None = None) -> list:
    """The `data.endpoints` list of one listing page's bytes. ValueError for
    bytes that are not such a page (too large, not JSON, not an object with
    that list, or the page of another model when `model` is given)."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_PAGE_BYTES:
        raise ValueError("not a listing page's bytes")
    try:
        doc = json.loads(bytes(raw).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise ValueError(f"the listing page is not JSON: {e}") from None
    data = doc.get("data") if isinstance(doc, Mapping) else None
    endpoints = data.get("endpoints") if isinstance(data, Mapping) else None
    if not isinstance(endpoints, list):
        raise ValueError("the listing page has no endpoint list")
    if model is not None and data.get("id") not in (None, model):
        raise ValueError(f"the listing page is of {str(data.get('id'))[:80]!r}, not {model!r}")
    return endpoints


# The listing document a root publishes (`rule_document`): what the rule
# reads of each page, by model, and each page's sha256.
DOCUMENT_FORMAT = "fugal-rule-listing-v1"
MAX_DOCUMENT_BYTES = 1_048_576
# The fields of an endpoint the rule reads, as listed.
_ENDPOINT_KEYS = ("provider_name", "quantization", "service_tier", "status")


def _plain(v):
    """A listed value as the document keeps it: a string, an integer, a
    boolean or null as listed; a fractional number as its decimal text (the
    rule reads it as that decimal); anything else as null (not a value the
    rule can read)."""
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float):
        return repr(v)
    return None


def _reduced(endpoint) -> dict:
    out = {k: _plain(endpoint.get(k)) for k in _ENDPOINT_KEYS}
    pricing = endpoint.get("pricing")
    pricing = pricing if isinstance(pricing, Mapping) else {}
    out["pricing"] = {k: _plain(pricing.get(k)) for k in ("completion", "prompt")}
    return out


def _canonical(doc) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def rule_document(pages: Mapping[str, bytes]) -> bytes:
    """The canonical listing document of `pages` ({model: its listing page's
    bytes}): for each model whose page is one (`endpoints_of_page`), the
    sha256 of the page and, in the listed order, each endpoint's fields the
    rule reads. `prices_from_document` gives every price `rule_price` gives
    on the pages themselves. ValueError when it would be over
    MAX_DOCUMENT_BYTES."""
    models = {}
    for model in sorted(pages):
        raw = pages[model]
        endpoints = endpoints_of_page(raw, model)
        models[str(model)] = {
            "page_sha256": hashlib.sha256(bytes(raw)).hexdigest(),
            "endpoints": [_reduced(e) for e in endpoints if isinstance(e, Mapping)]}
    out = _canonical({"format": DOCUMENT_FORMAT, "models": models})
    if len(out) > MAX_DOCUMENT_BYTES:
        raise ValueError(f"the listing document is {len(out)} bytes, over {MAX_DOCUMENT_BYTES}")
    return out


def document_endpoints(raw: bytes) -> dict[str, list]:
    """{model: its endpoints} of a listing document's canonical bytes.
    ValueError for anything else."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_DOCUMENT_BYTES:
        raise ValueError("not a listing document's bytes")
    try:
        doc = json.loads(bytes(raw).decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as e:
        raise ValueError(f"the listing document is not JSON: {e}") from None
    if (not isinstance(doc, dict) or set(doc) != {"format", "models"}
            or doc["format"] != DOCUMENT_FORMAT or not isinstance(doc["models"], dict)):
        raise ValueError(f"not a {DOCUMENT_FORMAT} document")
    out = {}
    for model, item in doc["models"].items():
        if (not isinstance(item, dict) or set(item) != {"page_sha256", "endpoints"}
                or not isinstance(item["endpoints"], list)):
            raise ValueError(f"the listing document's entry for {str(model)[:80]!r} is malformed")
        out[model] = item["endpoints"]
    if _canonical(doc) != bytes(raw):
        raise ValueError("the bytes are not the canonical listing document")
    return out


def prices_from_document(raw: bytes) -> dict[str, tuple[int, int]]:
    """{model: (price_in, price_out)} by the rule from a listing document's
    bytes (`rule_document`); a model with no standard-tier price is left
    out. ValueError for bytes that are not such a document."""
    out = {}
    for model, endpoints in document_endpoints(raw).items():
        got = rule_price(model, endpoints)
        if got is not None:
            out[model] = (got.price_in, got.price_out)
    return out


@dataclass(frozen=True)
class RuleRead:
    """What `read_rule_prices` read: {model: (price_in, price_out)}, the
    listing document they were computed from (`rule_document`) and its
    sha256, which the root publishes, and the models it has no price for (no
    page, a page that is not one, or no standard-tier price)."""

    prices: dict[str, tuple[int, int]]
    document: bytes
    listing_sha256: str
    unread: tuple[str, ...] = ()


def read_rule_prices(models: Iterable[str], fetch: Callable[[str], bytes]) -> RuleRead:
    """Each model's rule price, `fetch(model)` giving its listing page's bytes
    (join_step.fetch_public_listing on a root: public, no key). The prices are
    those of the listing document built from the pages (`rule_document`,
    `prices_from_document`), so a follower that holds the document computes
    exactly them. A model whose page cannot be had or gives no price is left
    out (`unread`): the step then keeps its price. Never raises for one
    model's failure."""
    pages: dict[str, bytes] = {}
    for model in sorted({str(m) for m in models}):
        try:
            raw = fetch(model)
            endpoints_of_page(raw, model)
        except Exception:  # noqa: BLE001 - one model's page that fails gives no price
            continue
        pages[model] = bytes(raw)
    document = rule_document(pages)
    prices = prices_from_document(document)
    unread = tuple(sorted({str(m) for m in models} - set(prices)))
    return RuleRead(prices, document, hashlib.sha256(document).hexdigest(), unread)
