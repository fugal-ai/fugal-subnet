"""Protocol v6's menu (D15, D22, D27, section 8b): what is on it, and the one step that
moves it from epoch to epoch.

AN ENTRY is a model at one thinking setting, `model@effort` (EFFORTS: a level, or `enabled`
for a model with an on switch and no levels; thinking is always on, reasoning disabled is
refused). A model id is `<vendor>/<name>` (MODEL_RE: the vendor lower-case letters, digits,
`.`, `_`, `-`, at most 64; the name letters, digits, `.`, `_`, `:`, `-`, at most 128): the
one grammar the menu, the listing and the TD harness share, so an admitted entry is one
every TD can call. It may join only when the root's recorded OpenRouter listing
of the model shows, at the cutoff:

    its lab on the signed lab and host allowlist (LAB_ALIASES maps an OpenRouter vendor id
    to the lab the list names), a live endpoint on an allowlisted host, a price (both list
    prices positive, at most MAX_PRICE_IN_PICO / MAX_PRICE_OUT_PICO), tools supported,
    reasoning supported, and a context length of at least ENTRY_MIN_CONTEXT (131,072)

(the entry rule; batch prompts are capped at PROMPT_MAX_TOKENS, so a later batch can never
strand an admitted entry). The allowlist is the release's signed, shipped list
(`admission_allowlist`, verified when first read). Nothing else about a proposal is read:
no host, no price, no answer limit comes from the proposer.

THE STATE. `MenuState(E)` holds the entries of epoch E in id order (the order every pick's
ties follow) and the proposers' coldkey cooldowns. Each entry carries its list prices
(picodollars per token, from the listing), its mean completion length (milli-tokens), the
epoch it joined, its proposer's coldkey ("" for a seed entry) and how many consecutive
epochs the listing has shown it with no live endpoint. Integers and strings only; one
canonical JSON form (`canonical_json`), named by its sha256 (`menu_hash`).

THE STEP. `step(MenuState(E), inputs) -> MenuState(E + 1)`, pure, run by the root at the
cutoff of E and recomputed by every follower from what the root records in `plan:<E+1>`
(the listing) and the chain read (the proposals):

1. Prices. Every entry's prices are the listing's, refreshed every epoch; an entry the
   listing shows with no live endpoint keeps its prices and counts one more unlisted epoch;
   an entry whose refreshed price is above the ceiling leaves (price_ceiling).
2. Health. An entry leaves when it fails (no coldkey had HEALTH_MIN_CALLS of its calls
   answered over the window while at least HEALTH_MIN_COLDKEYS coldkeys made that many) or
   is gone (unlisted for HEALTH_GONE_EPOCHS epochs). When a proposed entry leaves for
   health within PROPOSAL_HEALTH_EPOCHS of joining, its proposer's coldkey may not propose
   again for PROPOSAL_COOLDOWN_EPOCHS.
3. Joins. Proposals in a keyed order (HMAC of the cutoff block hash); at most
   JOINS_PER_EPOCH join, each one that meets the entry rule, is not on the menu and whose
   coldkey is not cooling down. A join takes a free place; when the menu is at MENU_CAP the
   unshielded entry with the fewest holder exam picks over the trailing
   DISPLACE_WINDOW_EPOCHS leaves to make room (ties: the one that joined first, then id).
   A QUIET window, one with no holder exam pick at all (no seat holder was examined, as
   at activation), displaces nothing: a join that needs a place waits (no_place), so
   entries never leave by id order alone. An entry is shielded for SHIELD_EPOCHS from
   joining; a join that would make more than SHIELD_MAX entries shielded waits. Nothing is
   displaced on an epoch with no join.
4. Answer lengths. An entry's mean completion length moves to its measured mean over the
   window when at least OUT_MEAN_MIN_CALLS answered calls measured it; a new entry starts
   at the lower median of the menu's.

Exact: integers, strings, sorted orders and an HMAC. Nothing on the v1-v5 path imports this.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from fugal_subnet.v6 import constants as K
from fugal_subnet.v6.head import EntryPrice

MAX_INT = 2**53 - 1                # every integer of a state: exact in any JSON reader
MAX_ID_LEN = 256                   # head.MAX_ID_LEN: a row id a head may carry
MENU_MAX_BYTES = 1_048_576
FORMAT = "fugal-menu-v6"

REASON_PRICE_CEILING = "price_ceiling"
REASON_FAILING = "failing"
REASON_GONE = "gone"
REASON_DISPLACED = "displaced"
REFUSE_RULE = "entry_rule"         # the listing does not meet the entry rule
REFUSE_ON_MENU = "on_menu"
REFUSE_COOLDOWN = "cooldown"
REFUSE_DUPLICATE = "duplicate"     # an earlier proposal of the same entry was taken first
REFUSE_NO_PLACE = "no_place"       # the epoch's joins are used, or no entry can make room


def _is_int(v) -> bool:
    return type(v) is int


def _int(v, what: str, lo: int = 0, hi: int = MAX_INT) -> int:
    if not _is_int(v) or not lo <= v <= hi:
        raise ValueError(f"{what} must be an integer in [{lo}, {hi}], got {v!r}")
    return v


def _str(v, what: str, *, empty: bool = False, limit: int = MAX_ID_LEN) -> str:
    if not isinstance(v, str) or (not empty and not v) or len(v) > limit or not v.isascii():
        raise ValueError(f"{what} must be a {'' if empty else 'nonempty '}ASCII string of at "
                         f"most {limit} characters, got {v!r}")
    return v


def entry_id(model: str, effort: str) -> str:
    """The id of `model` at `effort`."""
    return f"{model}@{effort}"


MODEL_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}/[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")


def check_model(model: str) -> str:
    """`model` when it is a model id (module docstring, MODEL_RE); ValueError otherwise."""
    if not isinstance(model, str) or not MODEL_RE.fullmatch(model):
        raise ValueError(f"{model!r:.140} is not a model id <vendor>/<name>")
    return model


def split_id(eid: str) -> tuple[str, str]:
    """(model, effort) of an entry id; ValueError for anything that is not one."""
    _str(eid, "an entry id")
    model, sep, effort = eid.rpartition("@")
    if not sep or not model or effort not in K.EFFORTS or "@" in model:
        raise ValueError(f"{eid!r} is not model@effort with an effort of {list(K.EFFORTS)}")
    check_model(model)
    return model, effort


def reasoning_param(effort: str) -> dict:
    """The request's `reasoning` field for an entry's setting: {"effort": <level>} for a
    level, {"enabled": True} for EFFORT_ENABLED (thinking on, no levels). Thinking is never
    off: anything else is ValueError."""
    if effort in K.EFFORT_LEVELS:
        return {"effort": effort}
    if effort == K.EFFORT_ENABLED:
        return {"enabled": True}
    raise ValueError(f"{effort!r} is not a v6 reasoning setting of {list(K.EFFORTS)}")


# --- the listing the root records ------------------------------------------------------------


@dataclass(frozen=True)
class Listing:
    """One model as the root read OpenRouter's listing at the cutoff (recorded in plan)."""

    model: str
    live: bool                 # at least one endpoint up
    price_in: int = 0          # picodollars per prompt token
    price_out: int = 0         # picodollars per completion token
    context_length: int = 0    # tokens
    tools: bool = False        # "tools" among the supported parameters
    reasoning: bool = False    # "reasoning" among the supported parameters

    def __post_init__(self):
        _str(self.model, "a listed model")
        if "@" in self.model:
            raise ValueError(f"a listed model is a model id, not an entry: {self.model!r}")
        check_model(self.model)
        for f in ("live", "tools", "reasoning"):
            if type(getattr(self, f)) is not bool:
                raise ValueError(f"listing {self.model}: {f} must be a boolean")
        for f in ("price_in", "price_out", "context_length"):
            _int(getattr(self, f), f"listing {self.model}: {f}")


_LISTING_KEYS = ("context_length", "live", "price_in", "price_out", "reasoning", "tools")


def listing_to_dict(listing: Mapping[str, Listing]) -> dict:
    """The listing's canonical dict, {model: {field: value}} (plan carries it)."""
    out = {}
    for m in sorted(listing):
        r = listing[m]
        if not isinstance(r, Listing) or r.model != m:
            raise ValueError(f"listing key {m!r} does not name its row")
        out[m] = {k: getattr(r, k) for k in _LISTING_KEYS}
    return out


def listing_from_dict(d) -> dict[str, Listing]:
    if not isinstance(d, dict):
        raise ValueError("a listing is an object of models")
    out = {}
    for m, row in d.items():
        if not isinstance(row, dict) or set(row) != set(_LISTING_KEYS):
            raise ValueError(f"listing {m!r}: exactly the keys {list(_LISTING_KEYS)}")
        out[m] = Listing(model=m, **row)
    return out


# --- the signed lab and host allowlist ----------------------------------------------------------

_allowlist_override = None         # tests only: an allowlist to use instead of the shipped one
_shipped: list = []


def admission_allowlist():
    """The release's signed lab and host allowlist (menu_rules.shipped_list: the shipped
    `signed_lists/menu_allowlist.json` and its signature, verified on first read)."""
    if _allowlist_override is not None:
        return _allowlist_override
    if not _shipped:
        from fugal_subnet import menu_rules as MR
        _shipped.append(MR.shipped_list(MR.KIND_MENU_ALLOWLIST))
    return _shipped[0]


def lab_of(model: str) -> str:
    """The lab the allowlist names for a model id: its vendor, through LAB_ALIASES."""
    vendor = str(model).split("/", 1)[0]
    return dict(K.LAB_ALIASES).get(vendor, vendor)


def host_allowed(tag, allowlist=None) -> bool:
    """Whether an endpoint's host tag is on the allowlist: the tag without its quantization
    (menu_rules.host_identity) is a listed host, and a service tier (`<host>/flex`) only
    when the list names that tier."""
    from fugal_subnet import menu_rules as MR
    if not isinstance(tag, str) or not tag:
        return False
    allow = admission_allowlist() if allowlist is None else allowlist
    ident = MR.host_identity(tag)
    parts = ident.split("/")
    if any(s in MR.HOST_TIER_SUFFIXES for s in parts[1:]):
        if ident not in allow.tiers:
            return False
        ident = "/".join(s for s in parts if s not in MR.HOST_TIER_SUFFIXES)
    return ident in allow.hosts


def entry_rule(model: str, effort: str, listing: Mapping[str, Listing],
               allowlist=None) -> str | None:
    """Why `model@effort` may not join under `listing`, or None (module docstring)."""
    if effort not in K.EFFORTS:
        return f"effort {effort!r} is not one of {list(K.EFFORTS)}"
    allow = admission_allowlist() if allowlist is None else allowlist
    if lab_of(model) not in allow.labs:
        return f"lab {lab_of(model)!r} is not on the signed allowlist"
    r = listing.get(model)
    if r is None:
        return "not in the listing"
    if not r.live:
        return "no live endpoint"
    if r.price_in <= 0 or r.price_out <= 0:
        return "no price"
    if r.price_in > K.MAX_PRICE_IN_PICO or r.price_out > K.MAX_PRICE_OUT_PICO:
        return (f"price {r.price_in}/{r.price_out} picodollars a token is above the ceiling "
                f"{K.MAX_PRICE_IN_PICO}/{K.MAX_PRICE_OUT_PICO}")
    if not r.tools:
        return "tools not supported"
    if not r.reasoning:
        return "reasoning not supported"
    if r.context_length < K.ENTRY_MIN_CONTEXT:
        return f"context {r.context_length} < {K.ENTRY_MIN_CONTEXT}"
    return None


# --- the state -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    """One menu entry (module docstring, THE STATE)."""

    id: str
    price_in: int              # picodollars per prompt token
    price_out: int             # picodollars per completion token
    out_mean: int              # milli-tokens: the mean completion length
    joined_epoch: int
    proposer: str = ""         # the proposing coldkey; "" for a seed entry
    unlisted: int = 0          # consecutive epochs the listing showed no live endpoint

    @property
    def model(self) -> str:
        return split_id(self.id)[0]

    @property
    def effort(self) -> str:
        return split_id(self.id)[1]

    def shielded(self, epoch: int) -> bool:
        """Whether it may not be displaced in `epoch`: fewer than SHIELD_EPOCHS since joining.
        A seed entry (no proposer) is never shielded."""
        return bool(self.proposer) and int(epoch) < self.joined_epoch + K.SHIELD_EPOCHS

    def price(self) -> EntryPrice:
        """What a pick reads of it (head.EntryPrice)."""
        return EntryPrice(id=self.id, price_in=self.price_in, price_out=self.price_out,
                          out_mean=self.out_mean)


@dataclass(frozen=True)
class MenuState:
    """The menu of epoch `epoch`."""

    epoch: int
    entries: tuple[Entry, ...]
    cooldowns: tuple[tuple[str, int], ...] = ()      # (coldkey, first epoch it may propose)

    def ids(self) -> tuple[str, ...]:
        return tuple(e.id for e in self.entries)

    def get(self, eid: str) -> Entry | None:
        for e in self.entries:
            if e.id == eid:
                return e
        return None

    def prices(self) -> tuple[EntryPrice, ...]:
        """The entries as picks read them, in the menu's order."""
        return tuple(e.price() for e in self.entries)


_ENTRY_KEYS = ("id", "joined_epoch", "out_mean", "price_in", "price_out", "proposer", "unlisted")


def validate(state: MenuState) -> None:
    """ValueError unless `state` is a v6 menu."""
    _int(state.epoch, "the menu's epoch")
    if not isinstance(state.entries, tuple) or not 1 <= len(state.entries) <= K.MENU_CAP:
        raise ValueError(f"a v6 menu holds 1 to {K.MENU_CAP} entries")
    ids = [e.id for e in state.entries]
    if ids != sorted(set(ids)):
        raise ValueError("menu entries must be unique and in id order")
    for e in state.entries:
        if not isinstance(e, Entry):
            raise ValueError("menu entries must be Entry values")
        split_id(e.id)
        for f in ("price_in", "price_out", "out_mean", "joined_epoch", "unlisted"):
            _int(getattr(e, f), f"entry {e.id}: {f}")
        _str(e.proposer, f"entry {e.id}: proposer", empty=True, limit=64)
        if e.joined_epoch > state.epoch:
            raise ValueError(f"entry {e.id} joined after the menu's epoch")
        e.price()
    cks = [c for c, _u in state.cooldowns]
    if cks != sorted(set(cks)):
        raise ValueError("cooldowns must be unique and in coldkey order")
    for c, u in state.cooldowns:
        _str(c, "a cooling coldkey", limit=64)
        _int(u, f"cooldown of {c}")
    if sum(1 for e in state.entries if e.shielded(state.epoch)) > K.SHIELD_MAX:
        raise ValueError(f"more than {K.SHIELD_MAX} entries are shielded")


def to_dict(state: MenuState) -> dict:
    return {"format": FORMAT, "epoch": state.epoch,
            "entries": [{k: getattr(e, k) for k in _ENTRY_KEYS} for e in state.entries],
            "cooldowns": [[c, u] for c, u in state.cooldowns]}


def from_dict(d) -> MenuState:
    if not isinstance(d, dict) or set(d) != {"format", "epoch", "entries", "cooldowns"} \
            or d["format"] != FORMAT:
        raise ValueError(f"not a {FORMAT} document")
    entries = []
    for e in d["entries"]:
        if not isinstance(e, dict) or set(e) != set(_ENTRY_KEYS):
            raise ValueError(f"a menu entry has exactly the keys {list(_ENTRY_KEYS)}")
        entries.append(Entry(**e))
    cooldowns = []
    for c in d["cooldowns"]:
        if not isinstance(c, list) or len(c) != 2:
            raise ValueError("a cooldown is [coldkey, epoch]")
        cooldowns.append((c[0], c[1]))
    state = MenuState(epoch=d["epoch"], entries=tuple(entries), cooldowns=tuple(cooldowns))
    validate(state)
    return state


def canonical_json(state: MenuState) -> bytes:
    validate(state)
    return json.dumps(to_dict(state), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode("ascii")


def menu_hash(state: MenuState) -> str:
    return hashlib.sha256(canonical_json(state)).hexdigest()


def _no_float(text: str):
    raise ValueError(f"a menu holds no float ({text})")


def from_json(raw: bytes) -> MenuState:
    """The menu of canonical bytes, strictly (the same bytes back, or ValueError)."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > MENU_MAX_BYTES:
        raise ValueError("not a v6 menu document")
    state = from_dict(json.loads(bytes(raw).decode("ascii"), parse_float=_no_float,
                                 parse_constant=_no_float))
    if canonical_json(state) != bytes(raw):
        raise ValueError("the menu is not in its canonical form")
    return state


def seed_state(epoch: int, rows: Iterable[Mapping], listing: Mapping[str, Listing]) -> MenuState:
    """The first v6 menu (D19): `rows` are {id, out_mean} (the seed file's entries, at most
    MENU_CAP - JOINS_PER_EPOCH), priced from `listing`; each must meet the entry rule.
    Seed entries carry no proposer and are never shielded."""
    entries = []
    for r in rows:
        if not isinstance(r, Mapping) or set(r) != {"id", "out_mean"}:
            raise ValueError("a seed row is {id, out_mean}")
        model, effort = split_id(r["id"])
        why = entry_rule(model, effort, listing)
        if why is not None:
            raise ValueError(f"seed entry {r['id']}: {why}")
        entries.append(Entry(id=r["id"], price_in=listing[model].price_in,
                             price_out=listing[model].price_out,
                             out_mean=_int(r["out_mean"], f"seed {r['id']}: out_mean"),
                             joined_epoch=int(epoch)))
    if len(entries) > K.MENU_CAP - K.JOINS_PER_EPOCH:
        raise ValueError(f"a seed menu holds at most {K.MENU_CAP - K.JOINS_PER_EPOCH} entries")
    state = MenuState(epoch=int(epoch), entries=tuple(sorted(entries, key=lambda e: e.id)))
    validate(state)
    return state


# --- the step's inputs -------------------------------------------------------------------------


@dataclass(frozen=True)
class Proposal:
    """One proposal read at the cutoff: the entry, and whose (hotkey, coldkey)."""

    model: str
    effort: str
    coldkey: str
    hotkey: str = ""

    @property
    def id(self) -> str:
        return entry_id(self.model, self.effort)


@dataclass(frozen=True)
class Health:
    """An entry's calls over the trailing HEALTH_WINDOW_EPOCHS (exam and coverage votes):
    `eligible` coldkeys made at least HEALTH_MIN_CALLS calls to it, `answered` coldkeys had
    at least HEALTH_MIN_CALLS of them answered."""

    eligible: int = 0
    answered: int = 0


@dataclass(frozen=True)
class StepInputs:
    """What `step` reads besides the state (module docstring, THE STEP)."""

    listing: Mapping[str, Listing]
    order_key: bytes = b""                                   # the cutoff read's block hash
    proposals: Sequence[Proposal] = ()
    holder_picks: Mapping[str, int] = field(default_factory=dict)   # trailing window
    health: Mapping[str, Health] = field(default_factory=dict)
    out_means: Mapping[str, int] = field(default_factory=dict)      # measured, milli-tokens


@dataclass(frozen=True)
class Event:
    kind: str          # "joined" | "retired" | "refused"
    id: str
    detail: str


@dataclass(frozen=True)
class StepResult:
    state: MenuState
    events: tuple[Event, ...]


def health_reason(e: Entry, h: Health | None) -> str | None:
    """Why `e` leaves for health, or None (module docstring, step 2)."""
    if h is not None and h.answered == 0 and h.eligible >= K.HEALTH_MIN_COLDKEYS:
        return REASON_FAILING
    if e.unlisted >= K.HEALTH_GONE_EPOCHS:
        return REASON_GONE
    return None


def admission_order(key: bytes, proposals: Iterable[Proposal]) -> list[Proposal]:
    """Proposals in the keyed order: HMAC(cutoff block hash, id NUL coldkey NUL hotkey),
    then the same fields (a repeat of one proposal is read once)."""
    seen, out = set(), []
    for p in proposals:
        if not isinstance(p, Proposal):
            raise ValueError("proposals must be Proposal values")
        k = (p.model, p.effort, p.coldkey, p.hotkey)
        if k not in seen:
            seen.add(k)
            out.append(p)

    def rank(p: Proposal):
        label = f"{p.id}\x00{p.coldkey}\x00{p.hotkey}".encode("utf-8")
        return (hmac.new(bytes(key), label, hashlib.sha256).digest(), p.id, p.coldkey, p.hotkey)

    return sorted(out, key=rank)


def join_out_mean(entries: Iterable[Entry]) -> int:
    """A new entry's starting mean completion length: the lower median of the menu's."""
    outs = sorted(e.out_mean for e in entries)
    return outs[(len(outs) - 1) // 2] if outs else 0


def step(state: MenuState, inputs: StepInputs) -> MenuState:
    return step_detail(state, inputs).state


def step_detail(state: MenuState, inputs: StepInputs) -> StepResult:
    """MenuState(E + 1) from MenuState(E) and the cutoff's inputs, with what happened."""
    validate(state)
    new_epoch = state.epoch + 1
    listing = dict(inputs.listing)
    for m, r in listing.items():
        if not isinstance(r, Listing) or r.model != m:
            raise ValueError(f"listing key {m!r} does not name its row")
    for eid, n in dict(inputs.holder_picks).items():
        _int(n, f"holder picks of {eid}")
    for eid, n in dict(inputs.out_means).items():
        _int(n, f"measured out_mean of {eid}")
    events: list[Event] = []
    cool = dict(state.cooldowns)

    # 1. prices from the listing; unlisted epochs counted; above the ceiling, the entry leaves
    entries: dict[str, Entry] = {}
    for e in state.entries:
        r = listing.get(e.model)
        if r is not None and r.live and r.price_in > 0 and r.price_out > 0:
            if r.price_in > K.MAX_PRICE_IN_PICO or r.price_out > K.MAX_PRICE_OUT_PICO:
                events.append(Event("retired", e.id, REASON_PRICE_CEILING))
                continue
            e = replace(e, price_in=r.price_in, price_out=r.price_out, unlisted=0)
        else:
            e = replace(e, unlisted=min(e.unlisted + 1, MAX_INT))
        entries[e.id] = e

    # 2. health
    for eid in sorted(entries):
        e = entries[eid]
        reason = health_reason(e, inputs.health.get(eid))
        if reason is None:
            continue
        del entries[eid]
        events.append(Event("retired", eid, reason))
        if e.proposer and new_epoch < e.joined_epoch + K.PROPOSAL_HEALTH_EPOCHS:
            cool[e.proposer] = max(cool.get(e.proposer, 0),
                                   new_epoch + K.PROPOSAL_COOLDOWN_EPOCHS)

    # 3. joins
    def rank(e: Entry):
        return (int(inputs.holder_picks.get(e.id, 0)), e.joined_epoch, e.id)

    joined = 0
    taken: set[str] = set()
    quiet = not any(int(n) > 0 for n in inputs.holder_picks.values())
    for p in admission_order(inputs.order_key, inputs.proposals):
        eid = p.id
        _str(p.coldkey, "a proposer coldkey", limit=64)
        if joined >= K.JOINS_PER_EPOCH:
            events.append(Event("refused", eid, REFUSE_NO_PLACE))
            continue
        if eid in taken:
            events.append(Event("refused", eid, REFUSE_DUPLICATE))
            continue
        try:
            split_id(eid)
            why = entry_rule(p.model, p.effort, listing)
        except ValueError as err:
            why = str(err)
        if why is not None:
            events.append(Event("refused", eid, f"{REFUSE_RULE}: {why}"))
            continue
        if eid in entries:
            events.append(Event("refused", eid, REFUSE_ON_MENU))
            continue
        if new_epoch < cool.get(p.coldkey, 0):
            events.append(Event("refused", eid, REFUSE_COOLDOWN))
            continue
        if sum(1 for e in entries.values() if e.shielded(new_epoch)) + 1 > K.SHIELD_MAX:
            events.append(Event("refused", eid, REFUSE_NO_PLACE))
            continue
        if len(entries) >= K.MENU_CAP:
            out = [e for e in entries.values() if not e.shielded(new_epoch)]
            if not out or quiet:
                events.append(Event("refused", eid, REFUSE_NO_PLACE))
                continue
            leave = min(out, key=rank)
            del entries[leave.id]
            events.append(Event("retired", leave.id, REASON_DISPLACED))
        r = listing[p.model]
        entries[eid] = Entry(id=eid, price_in=r.price_in, price_out=r.price_out,
                             out_mean=join_out_mean(entries.values()), joined_epoch=new_epoch,
                             proposer=p.coldkey)
        taken.add(eid)
        joined += 1
        events.append(Event("joined", eid, p.coldkey))

    # 4. measured answer lengths
    for eid, m in sorted(inputs.out_means.items()):
        if eid in entries and entries[eid].joined_epoch < new_epoch:
            entries[eid] = replace(entries[eid], out_mean=int(m))

    if not entries:
        raise ValueError("the step would leave the menu empty")
    out = MenuState(epoch=new_epoch, entries=tuple(entries[i] for i in sorted(entries)),
                    cooldowns=tuple(sorted((c, u) for c, u in cool.items() if u > new_epoch)))
    validate(out)
    return StepResult(out, tuple(events))


# --- inputs read from votes --------------------------------------------------------------------


def health_from_votes(votes: Iterable, entries: Iterable[str]) -> dict[str, Health]:
    """Each entry's Health over `votes` (the window's exam and coverage votes, each with
    `.entry`, `.coldkey`, `.failed`)."""
    calls: dict[tuple[str, str], list[int]] = {}
    for v in votes:
        c = calls.setdefault((str(v.entry), str(v.coldkey)), [0, 0])
        c[0] += 1
        c[1] += 0 if v.failed else 1
    out = {}
    for eid in sorted(set(entries)):
        cs = [c for (e, _ck), c in calls.items() if e == eid]
        out[eid] = Health(eligible=sum(1 for n, _a in cs if n >= K.HEALTH_MIN_CALLS),
                          answered=sum(1 for _n, a in cs if a >= K.HEALTH_MIN_CALLS))
    return out


def out_means_from_votes(votes: Iterable) -> dict[str, int]:
    """{entry: mean completion tokens in milli-tokens, rounded half up} over the answered
    votes (`.entry`, `.failed`, `.completion_tokens`), for entries with at least
    OUT_MEAN_MIN_CALLS of them."""
    sums: dict[str, list[int]] = {}
    for v in votes:
        if v.failed:
            continue
        t = int(v.completion_tokens)
        if t < 0:
            raise ValueError("completion tokens cannot be negative")
        s = sums.setdefault(str(v.entry), [0, 0])
        s[0] += min(t, K.ANSWER_CAP)
        s[1] += 1
    return {e: (2 * 1000 * t + n) // (2 * n) for e, (t, n) in sorted(sums.items())
            if n >= K.OUT_MEAN_MIN_CALLS}
