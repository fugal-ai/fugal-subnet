"""A miner's automatic proposals (v0.12.0; docs/MINER_GUIDE.md, "Automatic proposals").

Operational, miner-side only: nothing a validator runs imports this module,
and nothing here is an input of any score. What it changes is which proposal
document the miner serves from its axon and commits by hash beside its head
(chain_proposals: `[<head>, "proposal:<sha256>"]`); the root decides at
admission, under every rule and the signed list in force, exactly as for a
proposal an operator typed (`--v4-proposal`).

Each epoch (`AutoProposer.step`, once an epoch at most):

1. An explicit proposal (`--v4-proposal`, FUGAL_V4_PROPOSAL or the TD push)
   always wins: the miner then never proposes on its own.
2. A proposal already made is followed: it joined (its id is on the menu),
   it was refused or failed its gates (its id is retired), or it waited
   PENDING_EPOCHS epochs without joining. A proposal that did not join is
   not made again by this miner for PROPOSAL_COOLDOWN_EPOCHS epochs. While
   one is pending nothing new is proposed.
3. With none pending, and only when this box served a proof for the previous
   epoch (the root admits only a proposer with a verified proof there), the
   newest model on OpenRouter's public model listing (`CATALOG_URL`, read
   with no key) that the rules would admit is proposed:
   - its lab is on the signed list in force; no entry of the menu is that
     model (in any reasoning setting); its entry id and this coldkey are not
     in cooldown (the menu's `retired`, `cooldowns`); this miner has not seen
     it fail in the last PROPOSAL_COOLDOWN_EPOCHS epochs;
   - the request is conservative: at most MENU_MAX_HOSTS pinned hosts, each
     on the signed list, listed by the model's public endpoints page with an
     answer limit, of one quantization, no service tier, no fallbacks; the
     reasoning setting is the effort DEFAULT_EFFORT when every pinned host
     takes `reasoning_effort`, else {"enabled": true};
   - it passes menu_rules.check_request (with the listed answer limits) and
     check_price at the listed (dearer pinned host's) price, and the price
     makes a call cost something.

No model is called and nothing is spent: two kinds of public pages are read
(the model listing, and at most MAX_LISTING_READS endpoints pages an epoch).
No key is read or logged. The log says what was proposed and why.

Churn is bounded by the rules every proposal meets: one join (two once ten
hotkeys serve) per epoch subnet-wide, one per coldkey, the gates, the
48-epoch cooldown and the menu cap (menu_state.MenuParams.menu_cap).
"""
from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from fugal_subnet import chain_proposals as cp
from fugal_subnet import menu_rules as mr
from fugal_subnet import menu_state as ms

logger = logging.getLogger(__name__)

# OpenRouter's public model listing (no key): {"data": [{"id", "created", ...}]}.
CATALOG_URL = "https://openrouter.ai/api/v1/models"
# The listing's bytes, at most (it is a few megabytes).
MAX_CATALOG_BYTES = 32 * 1024 * 1024
# Models the listing may name, at most (OpenRouter lists a few hundred).
MAX_CATALOG_MODELS = 10_000
# Endpoints pages read in one epoch, at most: the newest admissible model is
# usually among the first few of the signed list's labs.
MAX_LISTING_READS = 8
# Allowed hosts of one model whose listing is read, at most.
MAX_HOSTS_READ = 32
# The effort an entry proposed automatically asks for when its hosts take one
# (OpenRouter's own default effort).
DEFAULT_EFFORT = "medium"
# Epochs a proposal is served while it waits to join (a full epoch's joins,
# or a missed read, make it wait), before it is set aside as not joined.
PENDING_EPOCHS = 3
# Epochs this miner does not propose an id again after it failed to join:
# the menu's own cooldown (menu_state.PROPOSAL_COOLDOWN_EPOCHS).
COOLDOWN_EPOCHS = ms.PROPOSAL_COOLDOWN_EPOCHS
STATE_FILE = "auto_propose.json"


def enabled_from_env(value: str | None) -> bool:
    """FUGAL_AUTO_PROPOSE: on unless it says 0, false, no or off."""
    return (value or "1").strip().lower() not in ("0", "false", "no", "off")


def fetch_catalog(*, timeout: float = cp.JOIN_FETCH_TIMEOUT_S, opener=None) -> bytes:
    """OpenRouter's public model listing (no key), bounded in size and time.
    Raises on any failure (the epoch then proposes nothing)."""
    from urllib.request import Request, urlopen

    req = Request(CATALOG_URL, headers={"User-Agent": "fugal-miner"})
    with (opener or urlopen)(req, timeout=timeout) as resp:
        raw = resp.read(MAX_CATALOG_BYTES + 1)
    if len(raw) > MAX_CATALOG_BYTES:
        raise ValueError("the model listing is too large")
    return raw


@dataclass(frozen=True)
class CatalogModel:
    model: str
    created: int


def parse_catalog(raw: bytes) -> list[CatalogModel]:
    """The listing's models, newest first (by `created`, then id): those
    whose id is a menu model id (`<lab>/<name>` in lower case, no
    `:variant`) with an integer `created`. Anything else in the listing is
    skipped; a page that is not a listing is a ValueError."""
    doc = json.loads(bytes(raw))
    data = doc.get("data") if isinstance(doc, dict) else None
    if not isinstance(data, list) or len(data) > MAX_CATALOG_MODELS:
        raise ValueError("not a model listing")
    out = {}
    for m in data:
        if not isinstance(m, dict):
            continue
        mid, created = m.get("id"), m.get("created")
        if (type(mid) is not str or type(created) is not int or ":" in mid
                or len(mid) > mr.MAX_MODEL_ID_LEN or not mr._MODEL_RE.fullmatch(mid)):
            continue
        out[mid] = max(created, out.get(mid, created))
    return sorted((CatalogModel(k, v) for k, v in out.items()),
                  key=lambda c: (-c.created, c.model))


def _endpoint_tags(raw: bytes) -> list[str]:
    """The host tags an endpoints page names (strings only, bounded)."""
    doc = json.loads(bytes(raw))
    eps = (doc.get("data") or {}).get("endpoints") if isinstance(doc, dict) else None
    if not isinstance(eps, list):
        raise ValueError("not an endpoints page")
    return sorted({ep["tag"] for ep in eps[:256] if isinstance(ep, dict)
                   and type(ep.get("tag")) is str and len(ep["tag"]) <= mr.MAX_HOST_TAG_LEN})


def _allowed_tag(tag: str, allowlist) -> bool:
    segments = tag.split("/")
    if any(s in mr.HOST_TIER_SUFFIXES for s in segments[1:]):
        return False                      # a service tier: never proposed automatically
    return (mr._HOST_TAG_RE.fullmatch(tag) is not None
            and mr.host_identity(tag) in allowlist.hosts
            and mr.pinned_quantization([tag]) is not None)


@dataclass(frozen=True)
class Choice:
    """A proposal chosen automatically, and why."""

    model: str
    reasoning: tuple
    provider_order: tuple
    quantization: str
    price_in: int
    price_out: int
    created: int

    @property
    def id(self) -> str:
        return mr.entry_id(self.model, {self.reasoning[0]: self.reasoning[1]})

    def document(self, hotkey: str) -> bytes:
        return cp.document_bytes(cp.ProposalDoc(
            proposer=hotkey, model=self.model, reasoning=tuple(self.reasoning),
            provider_order=tuple(self.provider_order), quantization=self.quantization))

    def why(self) -> str:
        return (f"newest admissible model on the public listing (created {self.created}): "
                f"{self.id} on {list(self.provider_order)} ({self.quantization}), listed "
                f"{self.price_in}/{self.price_out} pico$/token in/out")


def _request(model, reasoning, order, quantization, max_tokens) -> dict:
    return {"model": model, "reasoning": {reasoning[0]: reasoning[1]},
            "provider": {"order": list(order), "allow_fallbacks": False},
            "quantization": quantization, "max_tokens": int(max_tokens)}


def _pick_hosts(listing: Iterable[cp.HostListing]) -> list[tuple[str, ...]]:
    """Host orders to try, best first: per quantization, its listed hosts with
    an answer limit, cheapest first (output price, input price, tag); first
    each group's MENU_MAX_HOSTS cheapest (groups with more hosts first, then
    the cheaper), then every listed host alone, cheapest first."""
    def cost(h):
        return (h.price_out, h.price_in, h.host)
    groups: dict[str, list[cp.HostListing]] = {}
    for h in listing:
        if h.listed and h.limit > 0:
            groups.setdefault(mr.pinned_quantization([h.host]), []).append(h)
    orders, seen = [], set()
    pairs = []
    for hs in groups.values():
        hs = sorted(hs, key=cost)[:mr.MENU_MAX_HOSTS]
        if len(hs) > 1:
            pairs.append((-len(hs), cost(hs[-1]), tuple(h.host for h in hs)))
    singles = [(cost(h), (h.host,)) for hs in groups.values() for h in hs]
    for order in [p[-1] for p in sorted(pairs)] + [s[-1] for s in sorted(singles)]:
        if order not in seen:
            seen.add(order)
            orders.append(order)
    return orders


def candidate(model: CatalogModel, raw_page: bytes, allowlist, menu: ms.MenuState, *,
              epoch: int) -> tuple[Choice | None, str]:
    """(the proposal for `model` from its endpoints page, or None, and why)."""
    try:
        tags = [t for t in _endpoint_tags(raw_page) if _allowed_tag(t, allowlist)][:MAX_HOSTS_READ]
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        return None, f"its endpoints page was refused ({str(e)[:80]})"
    if not tags:
        return None, "no host on the signed list serves it"
    listing = []
    for t in tags:                        # one host at a time: a bad one passes over itself
        try:
            listing += cp.listing_from_page(model.model, raw_page, [t])
        except (ValueError, KeyError, TypeError):
            continue
    if not listing:
        return None, "its endpoints page was refused for every allowed host"
    listing = tuple(listing)
    by_host = {h.host: h for h in listing}
    why = "no host order passes the rules"
    retired = {r.id: {"cooldown_until": r.cooldown_until} for r in menu.retired}
    for order in _pick_hosts(listing):
        quant = mr.pinned_quantization(order)
        if quant is None:
            continue
        efforts = all(by_host[t].efforts for t in order)
        reasoning = ("effort", DEFAULT_EFFORT) if efforts else ("enabled", True)
        doc = cp.ProposalDoc(proposer="", model=model.model, reasoning=reasoning,
                             provider_order=order, quantization=quant)
        try:
            price_in, price_out, limit = cp.priced(doc, listing)
        except ValueError:
            continue
        refusal = (mr.check_price(price_in, price_out)
                   or mr.check_request(_request(model.model, reasoning, order, quant, limit),
                                       allowlist, host_limits={t: by_host[t].limit for t in order}))
        eid = mr.entry_id(model.model, {reasoning[0]: reasoning[1]})
        if refusal is None:
            refusal = mr.check_cooldown(eid, int(epoch), retired=retired)
        if refusal is None and ms._cost(price_in, price_out, *ms.join_means(menu)) <= 0:
            refusal = mr.Refusal("no_cost", "its listed price makes a call cost nothing")
        if refusal is not None:
            why = f"refused by {refusal.code}"
            continue
        return Choice(model.model, reasoning, tuple(order), quant, price_in, price_out,
                      model.created), "admissible"
    return None, why


def choose(catalog: list[CatalogModel], menu: ms.MenuState, allowlist, *, epoch: int,
           fetch_listing: Callable[[str], bytes], skip: Iterable[str] = (),
           coldkey: str | None = None, max_reads: int = MAX_LISTING_READS
           ) -> tuple[Choice | None, list[str]]:
    """(the newest admissible proposal, or None; what was passed over and why)."""
    notes: list[str] = []
    if allowlist is None:
        return None, ["no verified signed lab and host list in force"]
    if coldkey is not None:
        until = menu.cooldowns().get(coldkey)
        if until is not None and int(epoch) < int(until):
            return None, [f"this coldkey is in cooldown until epoch {until}"]
    on_menu = {e.model for e in menu.entries}
    skip = set(skip)
    reads = 0
    for c in catalog:
        if c.model.split("/", 1)[0] not in allowlist.labs or c.model in on_menu:
            continue
        if c.model in skip:
            notes.append(f"{c.model}: failed to join recently")
            continue
        if reads >= int(max_reads):
            notes.append(f"stopped after {reads} endpoints pages")
            break
        reads += 1
        try:
            page = fetch_listing(c.model)
        except Exception as e:  # noqa: BLE001 - an unreadable page passes the model over
            notes.append(f"{c.model}: endpoints page unreadable ({type(e).__name__})")
            continue
        got, why = candidate(c, page, allowlist, menu, epoch=epoch)
        if got is not None:
            return got, notes
        notes.append(f"{c.model}: {why}")
    return None, notes


class AutoProposer:
    """One miner's automatic proposals across epochs (see the module)."""

    def __init__(self, *, hotkey: str, coldkey: str | None = None,
                 fetch_catalog: Callable[[], bytes] = fetch_catalog,
                 fetch_listing: Callable[[str], bytes] | None = None,
                 state_dir: str | None = None):
        if fetch_listing is None:
            from fugal_subnet.join_step import fetch_public_listing as fetch_listing
        self.hotkey, self.coldkey = str(hotkey), coldkey
        self.fetch_catalog, self.fetch_listing = fetch_catalog, fetch_listing
        self.path = os.path.join(state_dir, STATE_FILE) if state_dir else None
        self.current: Choice | None = None
        self.since: int | None = None
        self.failed: dict[str, int] = {}       # model -> the epoch it may be proposed again
        self.last_epoch: int | None = None
        self._load()

    # --- what is served ---------------------------------------------------------------

    def document(self) -> bytes | None:
        return None if self.current is None else self.current.document(self.hotkey)

    # --- the epoch ----------------------------------------------------------------------

    def step(self, epoch: int, menu: ms.MenuState | None, allowlist, *,
             served_last_epoch: bool) -> bytes | None:
        """The proposal document to serve from epoch `epoch` on (None: none).
        Runs once an epoch; a second call in the same epoch changes nothing."""
        epoch = int(epoch)
        if self.last_epoch is not None and epoch <= self.last_epoch:
            return self.document()
        self.last_epoch = epoch
        self.failed = {m: u for m, u in self.failed.items() if u > epoch}
        if menu is None:
            logger.info("Auto-propose, epoch %d: no menu accepted yet; nothing proposed", epoch)
            self._save()
            return self.document()
        if self.current is not None:
            self._follow(epoch, menu)
        if self.current is None:
            if not served_last_epoch:
                logger.info("Auto-propose, epoch %d: this box served no proof for epoch %d, "
                            "so the root would not admit a proposal; nothing proposed",
                            epoch, epoch - 1)
            else:
                self._propose(epoch, menu, allowlist)
        self._save()
        return self.document()

    def _follow(self, epoch: int, menu: ms.MenuState) -> None:
        c = self.current
        if c.id in set(menu.ids()):
            logger.info("Auto-propose: %s is on the menu (joined); proposing the next one",
                        c.id)
            self.current, self.since = None, None
            return
        retired = {r.id: r for r in menu.retired}
        if c.id in retired and retired[c.id].epoch >= int(self.since or 0):
            logger.info("Auto-propose: %s was retired (%s); not proposed again for %d epochs",
                        c.id, retired[c.id].reason, COOLDOWN_EPOCHS)
        elif epoch - int(self.since or epoch) >= PENDING_EPOCHS:
            logger.info("Auto-propose: %s did not join in %d epochs; not proposed again for "
                        "%d epochs", c.id, PENDING_EPOCHS, COOLDOWN_EPOCHS)
        else:
            return
        self.failed[c.model] = epoch + COOLDOWN_EPOCHS
        self.current, self.since = None, None

    def _propose(self, epoch: int, menu: ms.MenuState, allowlist) -> None:
        try:
            catalog = parse_catalog(self.fetch_catalog())
        except Exception as e:  # noqa: BLE001 - no listing: nothing proposed this epoch
            logger.warning("Auto-propose, epoch %d: the public model listing could not be read "
                           "(%s); nothing proposed", epoch, type(e).__name__)
            return
        got, notes = choose(catalog, menu, allowlist, epoch=epoch,
                            fetch_listing=self.fetch_listing, skip=self.failed,
                            coldkey=self.coldkey)
        for n in notes[:12]:
            logger.info("Auto-propose, epoch %d: passed over %s", epoch, n)
        if got is None:
            logger.info("Auto-propose, epoch %d: no admissible new model; nothing proposed",
                        epoch)
            return
        self.current, self.since = got, epoch
        logger.info("Auto-propose, epoch %d: proposing %s (%s)", epoch, got.id, got.why())

    # --- kept across restarts ------------------------------------------------------------

    def _save(self) -> None:
        if not self.path:
            return
        c = self.current
        doc = {"since": self.since, "failed": dict(sorted(self.failed.items())),
               "last_epoch": self.last_epoch,
               "current": None if c is None else {
                   "model": c.model, "reasoning": list(c.reasoning),
                   "provider_order": list(c.provider_order), "quantization": c.quantization,
                   "price_in": c.price_in, "price_out": c.price_out, "created": c.created}}
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(doc, f, sort_keys=True)
            os.replace(tmp, self.path)
        except OSError as e:
            logger.warning("Auto-propose: its state could not be kept (%s)", type(e).__name__)

    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
            self.failed = {str(k): int(v) for k, v in (d.get("failed") or {}).items()}
            self.since = d.get("since") if type(d.get("since")) is int else None
            le = d.get("last_epoch")
            self.last_epoch = le if type(le) is int else None
            c = d.get("current")
            if isinstance(c, Mapping):
                self.current = Choice(str(c["model"]), tuple(c["reasoning"]),
                                      tuple(c["provider_order"]), str(c["quantization"]),
                                      int(c["price_in"]), int(c["price_out"]), int(c["created"]))
                # a kept proposal is still checked by the strict parser
                from fugal_subnet.tee import v4_options
                v4_options.parse_proposal(json.dumps({
                    "model": self.current.model, "reasoning": list(self.current.reasoning),
                    "provider_order": list(self.current.provider_order),
                    "quantization": self.current.quantization}))
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning("Auto-propose: its kept state is unreadable (%s); starting afresh",
                           type(e).__name__)
            self.current, self.since, self.failed, self.last_epoch = None, None, {}, None
