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
   epoch (the root admits only a proposer with a verified proof there), one
   proposal is chosen, in this order (v0.12.2):
   a. A HEALTH RE-HOST: an entry this miner saw on the menu that has since
      been retired for health (`failing` or `gone`, menu_state.HEALTH_REASONS)
      is proposed again, same id, pinned to healthy allowed hosts other than
      the order it failed on. The root re-admits such an id before its
      cooldown ends only once request updates are open (menu params'
      `request_updates`, menu_rules.repin_params; chain_proposals._verdict,
      `health_left`), so nothing is re-hosted before then. The newest
      retirement is tried first. An id retired for any other reason (a gate,
      displacement, a list change, the price ceiling) waits out its cooldown.
   b. Otherwise the newest model on OpenRouter's public model listing
      (`CATALOG_URL`, read with no key) that the rules would admit:
   - its lab is on the signed list in force; no entry of the menu is that
     model (in any reasoning setting); its entry id and this coldkey are not
     in cooldown (the menu's `retired`, `cooldowns`), nor any other setting
     of the model for a reason other than health (v0.12.2); this miner has
     not seen it fail in the last PROPOSAL_COOLDOWN_EPOCHS epochs;
   - the request is conservative: at most MENU_MAX_HOSTS pinned hosts, each
     on the signed list, listed by the model's public endpoints page with an
     answer limit, healthy there (status 0, and a stated 30-minute uptime of
     at least MIN_UPTIME_PCT), of one quantization, no service tier, no
     fallbacks; the reasoning setting is the effort DEFAULT_EFFORT when every
     pinned host takes `reasoning_effort`, else {"enabled": true};
   - hosts are preferred in this order (v0.12.2): the lab's first-party hosts
     under the signed list in force (the lab's own host, or one the list's
     `first_party` names for the lab), then third-party hosts at 8 bits or
     more (EIGHT_BIT_OR_MORE), then the rest; the cheapest within each. A
     sub-8-bit third-party quantization is never preferred while a
     first-party or 8-bit-or-more host would pass;
   - it passes menu_rules.check_request (with the listed answer limits) and
     check_price at the listed (dearer pinned host's) price, and the price
     makes a call cost something.

No model is called and nothing is spent: two kinds of public pages are read
(the model listing, and at most MAX_LISTING_READS endpoints pages an epoch,
re-hosts and new models together).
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
# A host is healthy for a proposal when its endpoint's `status` is 0 and its
# `uptime_last_30m`, when the listing states one, is at least this (percent).
MIN_UPTIME_PCT = 90
# Third-party quantizations of 8 bits or more: preferred over a sub-8-bit one.
EIGHT_BIT_OR_MORE = frozenset({"int8", "fp8", "mxfp8", "fp16", "bf16", "fp32"})
# Menu entries whose request this miner keeps (to re-host them), at most.
MAX_KNOWN_ENTRIES = 512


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


def _endpoint_health(raw: bytes) -> dict[str, bool]:
    """{host tag: healthy} of an endpoints page: `status` 0 and, when stated,
    `uptime_last_30m` at least MIN_UPTIME_PCT. A tag with a malformed status
    or uptime is not healthy."""
    doc = json.loads(bytes(raw))
    eps = (doc.get("data") or {}).get("endpoints") if isinstance(doc, dict) else None
    out: dict[str, bool] = {}
    for ep in eps[:256] if isinstance(eps, list) else ():
        if not isinstance(ep, dict) or type(ep.get("tag")) is not str:
            continue
        status, up = ep.get("status"), ep.get("uptime_last_30m")
        ok = type(status) is int and status == 0
        if up is not None:
            ok = ok and type(up) in (int, float) and up >= MIN_UPTIME_PCT
        out[ep["tag"]] = ok
    return out


def host_rank(tag: str, lab: str, allowlist) -> int:
    """0: first-party for `lab` under the signed list in force (the lab's own
    host, or one its `first_party` names); 1: third-party at 8 bits or more;
    2: any other (a sub-8-bit or unstated third-party quantization)."""
    identity = "/".join(x for x in mr.host_identity(tag).split("/")
                        if x not in mr.HOST_TIER_SUFFIXES)
    if identity == lab or identity in allowlist.first_party_of(lab):
        return 0
    return 1 if mr.pinned_quantization([tag]) in EIGHT_BIT_OR_MORE else 2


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
    # v0.12.2: the host order a health re-host replaces (None: a new model).
    rehost_of: tuple | None = None

    @property
    def id(self) -> str:
        return mr.entry_id(self.model, {self.reasoning[0]: self.reasoning[1]})

    def document(self, hotkey: str) -> bytes:
        return cp.document_bytes(cp.ProposalDoc(
            proposer=hotkey, model=self.model, reasoning=tuple(self.reasoning),
            provider_order=tuple(self.provider_order), quantization=self.quantization))

    def why(self) -> str:
        if self.rehost_of is not None:
            return (f"health re-host of {self.id}, retired on {list(self.rehost_of)}: now "
                    f"{list(self.provider_order)} ({self.quantization}), listed "
                    f"{self.price_in}/{self.price_out} pico$/token in/out")
        return (f"newest admissible model on the public listing (created {self.created}): "
                f"{self.id} on {list(self.provider_order)} ({self.quantization}), listed "
                f"{self.price_in}/{self.price_out} pico$/token in/out")


def _request(model, reasoning, order, quantization, max_tokens) -> dict:
    return {"model": model, "reasoning": {reasoning[0]: reasoning[1]},
            "provider": {"order": list(order), "allow_fallbacks": False},
            "quantization": quantization, "max_tokens": int(max_tokens)}


def _pick_hosts(listing: Iterable[cp.HostListing],
                rank: Callable[[str], int] = lambda tag: 0) -> list[tuple[str, ...]]:
    """Host orders to try, best first. Per quantization, its listed hosts
    with an answer limit, ordered by `rank` (host_rank: first-party, then 8
    bits or more, then the rest), then cheapest (output price, input price,
    tag); each group's first MENU_MAX_HOSTS make one order and every host
    alone another. Orders sort by the rank of their first host, then orders
    of several hosts before single hosts (more hosts first, the cheaper
    first), then cost: a better-ranked host is never passed over for a
    cheaper worse-ranked one."""
    def cost(h):
        return (h.price_out, h.price_in, h.host)
    groups: dict[str, list[cp.HostListing]] = {}
    for h in listing:
        if h.listed and h.limit > 0:
            groups.setdefault(mr.pinned_quantization([h.host]), []).append(h)
    keyed = []
    for hs in groups.values():
        hs = sorted(hs, key=lambda h: (rank(h.host), cost(h)))
        top = hs[:mr.MENU_MAX_HOSTS]
        if len(top) > 1:
            keyed.append(((rank(top[0].host), 0, -len(top), cost(top[-1])),
                          tuple(h.host for h in top)))
        keyed += [((rank(h.host), 1, 0, cost(h)), (h.host,)) for h in hs]
    orders, seen = [], set()
    for _k, order in sorted(keyed):
        if order not in seen:
            seen.add(order)
            orders.append(order)
    return orders


def candidate(model: CatalogModel, raw_page: bytes, allowlist, menu: ms.MenuState, *,
              epoch: int, reasoning: tuple | None = None, rehost_of: tuple | None = None
              ) -> tuple[Choice | None, str]:
    """(the proposal for `model` from its endpoints page, or None, and why).

    `reasoning` fixes the setting (a re-host keeps its id); None picks it
    from the hosts. `rehost_of` is the host order a health re-host replaces:
    that order is never proposed again, and the id's own cooldown record is
    not read (the root re-admits a health-retired id before its cooldown
    ends; chain_proposals._verdict)."""
    try:
        health = _endpoint_health(raw_page)
        tags = [t for t in _endpoint_tags(raw_page)
                if _allowed_tag(t, allowlist) and health.get(t, False)][:MAX_HOSTS_READ]
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        return None, f"its endpoints page was refused ({str(e)[:80]})"
    if not tags:
        return None, "no host on the signed list serves it healthily"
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
    lab = model.model.split("/", 1)[0]
    fixed = tuple(reasoning) if reasoning is not None else None
    for order in _pick_hosts(listing, lambda t: host_rank(t, lab, allowlist)):
        quant = mr.pinned_quantization(order)
        if quant is None:
            continue
        if rehost_of is not None and tuple(order) == tuple(rehost_of):
            why = "only the order it failed on is healthy"
            continue
        efforts = all(by_host[t].efforts for t in order)
        if fixed is None:
            reasoning = ("effort", DEFAULT_EFFORT) if efforts else ("enabled", True)
        elif fixed[0] == "effort" and not efforts:
            why = "no healthy host order takes its reasoning effort"
            continue
        else:
            reasoning = fixed
        eid = mr.entry_id(model.model, {reasoning[0]: reasoning[1]})
        retired = {r.id: {"cooldown_until": r.cooldown_until} for r in menu.retired
                   if not (rehost_of is not None and r.id == eid)}
        doc = cp.ProposalDoc(proposer="", model=model.model, reasoning=reasoning,
                             provider_order=order, quantization=quant)
        try:
            price_in, price_out, limit = cp.priced(doc, listing)
        except ValueError:
            continue
        refusal = (mr.check_price(price_in, price_out)
                   or mr.check_request(_request(model.model, reasoning, order, quant, limit),
                                       allowlist, host_limits={t: by_host[t].limit for t in order}))
        if refusal is None:
            refusal = mr.check_cooldown(eid, int(epoch), retired=retired)
        if refusal is None and ms._cost(price_in, price_out, *ms.join_means(menu)) <= 0:
            refusal = mr.Refusal("no_cost", "its listed price makes a call cost nothing")
        if refusal is not None:
            why = f"refused by {refusal.code}"
            continue
        return Choice(model.model, tuple(reasoning), tuple(order), quant, price_in, price_out,
                      model.created, None if rehost_of is None else tuple(rehost_of)), \
            "admissible"
    return None, why


@dataclass(frozen=True)
class Known:
    """An entry's request as this miner last saw it on the menu."""

    model: str
    reasoning: tuple
    provider_order: tuple
    quantization: str


def rehosts_due(menu: ms.MenuState, known: Mapping[str, Known], allowlist, *, epoch: int,
                params, skip: Iterable[str] = ()) -> tuple[list[tuple[ms.Retired, Known]],
                                                           list[str]]:
    """The health re-hosts worth trying this epoch, newest retirement first
    (then by id), and what was passed over: ids retired for health
    (`failing`, `gone`) that are not on the menu, whose request this miner
    saw (`known`), whose lab is on the signed list, and whose model has not
    failed to join here recently (`skip`). None while the menu params do not
    open request updates (`params.request_updates(epoch)`): before then the
    root keeps a health-retired id in its cooldown like any other."""
    notes: list[str] = []
    if allowlist is None or params is None or not params.request_updates(int(epoch)):
        return [], notes
    on = set(menu.ids())
    skip = set(skip)
    out = []
    for r in sorted(menu.retired, key=lambda r: (-r.epoch, r.id)):
        if r.reason not in ms.HEALTH_REASONS or r.id in on:
            continue
        k = known.get(r.id)
        if k is None:
            notes.append(f"{r.id}: retired ({r.reason}) on hosts this miner never saw")
            continue
        if k.model.split("/", 1)[0] not in allowlist.labs:
            continue
        if k.model in skip:
            notes.append(f"{r.id}: its re-host failed to join recently")
            continue
        out.append((r, k))
    return out, notes


def choose_rehost(menu: ms.MenuState, allowlist, *, epoch: int, known: Mapping[str, Known],
                  params, fetch_listing: Callable[[str], bytes], skip: Iterable[str] = (),
                  max_reads: int = MAX_LISTING_READS
                  ) -> tuple[Choice | None, list[str], int]:
    """(the first health re-host that passes every rule, or None; what was
    passed over and why; endpoints pages read)."""
    due, notes = rehosts_due(menu, known, allowlist, epoch=epoch, params=params, skip=skip)
    reads = 0
    pages: dict[str, bytes] = {}
    for r, k in due:
        if k.model not in pages:
            if reads >= int(max_reads):
                notes.append(f"stopped after {reads} endpoints pages")
                break
            reads += 1
            try:
                pages[k.model] = fetch_listing(k.model)
            except Exception as e:  # noqa: BLE001 - an unreadable page passes the id over
                notes.append(f"{r.id}: endpoints page unreadable ({type(e).__name__})")
                continue
        got, why = candidate(CatalogModel(k.model, 0), pages[k.model], allowlist, menu,
                             epoch=epoch, reasoning=k.reasoning, rehost_of=k.provider_order)
        if got is not None and got.id == r.id:
            return got, notes, reads
        notes.append(f"{r.id} (retired {r.reason}): {why}")
    return None, notes, reads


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
    # v0.12.2: a model with any setting in cooldown for a reason other than
    # health (a gate, displacement, a list change, the price ceiling) is not
    # proposed in another setting either until that cooldown ends.
    cooling = {r.id.split("@", 1)[0]: r for r in menu.retired
               if r.reason not in ms.HEALTH_REASONS and int(epoch) < r.cooldown_until}
    skip = set(skip)
    reads = 0
    for c in catalog:
        if c.model.split("/", 1)[0] not in allowlist.labs or c.model in on_menu:
            continue
        if c.model in skip:
            notes.append(f"{c.model}: failed to join recently")
            continue
        if c.model in cooling:
            r = cooling[c.model]
            notes.append(f"{c.model}: {r.id} is in cooldown ({r.reason}) until epoch "
                         f"{r.cooldown_until}")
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
        # v0.12.2: entry id -> its request as last seen on the menu (re-hosts).
        self.known: dict[str, Known] = {}
        self._load()

    # --- what is served ---------------------------------------------------------------

    def document(self) -> bytes | None:
        return None if self.current is None else self.current.document(self.hotkey)

    # --- the epoch ----------------------------------------------------------------------

    def step(self, epoch: int, menu: ms.MenuState | None, allowlist, *,
             served_last_epoch: bool, params=None) -> bytes | None:
        """The proposal document to serve from epoch `epoch` on (None: none).
        Runs once an epoch; a second call in the same epoch changes nothing.
        `params` are the menu params the miner's session reads with (they say
        whether request updates, and so health re-hosts, are open); None: no
        re-host is tried."""
        epoch = int(epoch)
        if self.last_epoch is not None and epoch <= self.last_epoch:
            return self.document()
        self.last_epoch = epoch
        self.failed = {m: u for m, u in self.failed.items() if u > epoch}
        if menu is None:
            logger.info("Auto-propose, epoch %d: no menu accepted yet; nothing proposed", epoch)
            self._save()
            return self.document()
        self._remember(menu)
        if self.current is not None:
            self._follow(epoch, menu)
        if self.current is None:
            if not served_last_epoch:
                logger.info("Auto-propose, epoch %d: this box served no proof for epoch %d, "
                            "so the root would not admit a proposal; nothing proposed",
                            epoch, epoch - 1)
            else:
                self._propose(epoch, menu, allowlist, params)
        self._save()
        return self.document()

    def _remember(self, menu: ms.MenuState) -> None:
        """Keep each menu entry's request (what a health re-host replaces);
        forget ids neither on the menu nor retired, and keep at most
        MAX_KNOWN_ENTRIES."""
        for e in menu.entries:
            self.known[e.id] = Known(e.model, tuple(e.reasoning), tuple(e.provider_order),
                                     e.quantization)
        keep = set(menu.ids()) | {r.id for r in menu.retired}
        self.known = {k: v for k, v in sorted(self.known.items()) if k in keep}
        if len(self.known) > MAX_KNOWN_ENTRIES:
            self.known = dict(sorted(self.known.items())[:MAX_KNOWN_ENTRIES])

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

    def _propose(self, epoch: int, menu: ms.MenuState, allowlist, params=None) -> None:
        if allowlist is None:
            logger.info("Auto-propose, epoch %d: no verified signed lab and host list in "
                        "force; nothing proposed", epoch)
            return
        if self.coldkey is not None:
            until = menu.cooldowns().get(self.coldkey)
            if until is not None and epoch < int(until):
                logger.info("Auto-propose, epoch %d: this coldkey is in cooldown until epoch "
                            "%d; nothing proposed", epoch, until)
                return
        # Health re-hosts of entries this miner saw on the menu come first.
        got, notes, reads = choose_rehost(menu, allowlist, epoch=epoch, known=self.known,
                                          params=params, fetch_listing=self.fetch_listing,
                                          skip=self.failed)
        for n in notes[:12]:
            logger.info("Auto-propose, epoch %d: re-host passed over %s", epoch, n)
        if got is None:
            try:
                catalog = parse_catalog(self.fetch_catalog())
            except Exception as e:  # noqa: BLE001 - no listing: nothing proposed this epoch
                logger.warning("Auto-propose, epoch %d: the public model listing could not be "
                               "read (%s); nothing proposed", epoch, type(e).__name__)
                return
            got, notes = choose(catalog, menu, allowlist, epoch=epoch,
                                fetch_listing=self.fetch_listing, skip=self.failed,
                                coldkey=self.coldkey,
                                max_reads=max(0, MAX_LISTING_READS - reads))
            for n in notes[:12]:
                logger.info("Auto-propose, epoch %d: passed over %s", epoch, n)
        if got is None:
            logger.info("Auto-propose, epoch %d: no health re-host and no admissible new "
                        "model; nothing proposed", epoch)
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
               "known": {k: {"model": v.model, "reasoning": list(v.reasoning),
                             "provider_order": list(v.provider_order),
                             "quantization": v.quantization}
                         for k, v in sorted(self.known.items())},
               "current": None if c is None else {
                   "model": c.model, "reasoning": list(c.reasoning),
                   "provider_order": list(c.provider_order), "quantization": c.quantization,
                   "price_in": c.price_in, "price_out": c.price_out, "created": c.created,
                   "rehost_of": None if c.rehost_of is None else list(c.rehost_of)}}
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
            known = d.get("known") or {}
            self.known = {str(k): Known(str(v["model"]), tuple(v["reasoning"]),
                                        tuple(str(h) for h in v["provider_order"]),
                                        str(v["quantization"]))
                          for k, v in sorted(known.items())[:MAX_KNOWN_ENTRIES]}
            c = d.get("current")
            if isinstance(c, Mapping):
                was = c.get("rehost_of")
                self.current = Choice(str(c["model"]), tuple(c["reasoning"]),
                                      tuple(c["provider_order"]), str(c["quantization"]),
                                      int(c["price_in"]), int(c["price_out"]), int(c["created"]),
                                      None if was is None else tuple(str(h) for h in was))
                # a kept proposal is still checked by the strict parser
                from fugal_subnet.tee import v4_options
                v4_options.parse_proposal(json.dumps({
                    "model": self.current.model, "reasoning": list(self.current.reasoning),
                    "provider_order": list(self.current.provider_order),
                    "quantization": self.current.quantization}))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            logger.warning("Auto-propose: its kept state is unreadable (%s); starting afresh",
                           type(e).__name__)
            self.current, self.since, self.failed, self.last_epoch = None, None, {}, None
            self.known = {}
