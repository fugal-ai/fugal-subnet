"""Protocol v6's seat, its pay and B* (D11, D20; section 7).

THE SEAT. One head holds it. A challenger takes it when the anytime bound
(seat_bound, alpha 1%) on its paired items against the holder clears the take margin:

    items      x = u_challenger - u_holder per question both were examined on
               (exam.pair_items: the compared operators' votes excluded), stratified by
               the question's family
    evidence   per pair (challenger hash, holder hash), summed over epochs; it starts
               again when either head changes (a new hash is a new pair) and after
               PAIR_RESET_EPOCHS epochs without a decision on the pair
    takes      seat_bound passes TAKE_MARGIN_UNITS (+0.10 pt) with N_MIN items, the
               mixture tuned to N0

Challengers are walked in first-commit order (first commit block, then head hash); a
later one must beat whoever holds the seat at its turn (a take inside the walk starts
fresh pairs against the new holder, read from this epoch's items). The holder's own new
head is an ordinary challenger. A challenger takes or fills the seat only while its owner
coldkey served a valid proof this epoch and its head has a valid recipe quote (D31: only a
head its miner's TD trained can hold a seat). A holder whose owner served none this epoch
KEEPS the seat (its head is still the best one shown and is public); that epoch its share
burns (the pay rule below), and challengers walk against it as usual. A holder the epoch's
plan could not place (its bytes unavailable, or no row of it on the menu) LEAVES the seat
for the history: an unexamined holder cannot be compared, so it cannot keep the seat.

AN EMPTY SEAT is filled (D11) by the first challenger in the walk whose mean item against
B* on this epoch, mean(u_head - u_B*) over the epoch's exam questions it is in (B* is
graded on every exam question), is at least PAY_FLOOR_UNITS (+0.20 pt): the pay test, on
one epoch.

THE HISTORY: the two previous holders, most recent first, AT MOST ONE SLOT PER COLDKEY
across the holder and the history. A holder replaced by a head of its own coldkey does not
go to the history, and a head that takes the seat removes its owner's older slot from the
history, so no coldkey ever holds two of the three slots.

PAY. The miner emission (all of it) is split SEAT_SHARES (85 / 10 / 5) over the holder and
the two history slots. A slot is paid only when

    its head was examined this epoch (it has picks in the epoch's spec),
    its owner coldkey served a valid proof this epoch,
    the head has a valid recipe quote (v6/recipe.py; D31), and
    mean(u_head - u_B*) >= PAY_FLOOR_UNITS over its trailing min(k, PAY_FLOOR_EPOCHS)
    examined epochs (the PAY BUFFER: per head, the item count and sum of each of the last
    PAY_FLOOR_EPOCHS epochs it had items against B*; k = how many it has).

An unpaid share, and an empty slot's, burns. A change of B* does not reset the buffers:
each epoch's items are against the B* of that epoch's spec.

B* (D20) is the menu entry with the best mean u on the coverage labels of the trailing
BSTAR_WINDOW_EPOCHS epochs, among the entries of the next exam's menu with at least
BSTAR_MIN_LABELS labels there; ties to the cheaper (the lower mean cost of its labels), then
the entry id. Recomputed every epoch, no switch margin. DAY 1: the window is seeded at
activation with the pilot's labels (every pilot entry on the same questions: coverage-grade
data), read from a file whose sha256 is pinned in constants (PILOT_LABELS_SHA256), as the
epoch before the first v6 epoch; so B* exists at the first v6 epoch. From 0.17.4 the pilot's
labels stay in B*'s count as a fixed base, read from the pinned file on every plan (they do
not slide out of the window); the live coverage labels keep the trailing window. When no
entry qualifies, the previous plan's B* stays while it is on the menu (else there is no B*).

STATE. `SeatState` (holder, since, history, pair evidence, pay buffers) and `Coverage` (the
window's per-epoch, per-entry label sums) are integers and strings with one canonical JSON
form each, so every node holds and publishes the same state. Exact: integers and
Fractions only, sorted orders. Nothing on the v1-v5 path imports this module.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction

from fugal_subnet import seat_bound
from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import items as I

FORMAT = "fugal-seat-v6"
COVERAGE_FORMAT = "fugal-coverage-v6"
PILOT_FORMAT = "fugal-v6-pilot-labels"
HISTORY_MAX = len(K.SEAT_SHARES) - 1
MAX_STATE_BYTES = 16 * 1024 * 1024

EVENT_HOLD = "hold"
EVENT_TAKE = "take"
EVENT_FILL = "fill"
EVENT_EMPTY = "empty"


def _int(v, what: str) -> int:
    if type(v) is not int:
        raise ValueError(f"{what} must be an integer, got {v!r}")
    return v


def _str(v, what: str, *, empty: bool = False) -> str:
    if not isinstance(v, str) or (not v and not empty) or len(v) > 256 or not v.isascii():
        raise ValueError(f"{what} must be an ASCII string, got {v!r}")
    return v


def _canonical(doc) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _no_float(text: str):
    raise ValueError(f"a v6 state holds no float ({text})")


def _load(raw: bytes, fmt: str) -> dict:
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_STATE_BYTES:
        raise ValueError(f"not a {fmt} document")
    d = json.loads(bytes(raw).decode("ascii"), parse_float=_no_float, parse_constant=_no_float)
    if not isinstance(d, dict) or d.get("format") != fmt:
        raise ValueError(f"not a {fmt} document")
    return d


# --- the state ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Slot:
    """A head in the seat or the history, and its owner coldkey."""

    head: str
    owner: str


@dataclass(frozen=True)
class Pair:
    """The evidence of `challenger` against `holder`: per stratum (count, sum, sum of
    squares) of its items since epoch `start`."""

    challenger: str
    holder: str
    start: int
    strata: tuple[tuple[str, int, int, int], ...]     # (category, n, total, squares), sorted

    def by_category(self) -> dict[str, seat_bound.Stratum]:
        return {c: seat_bound.Stratum(n, t, q) for c, n, t, q in self.strata}


@dataclass(frozen=True)
class PayBuffer:
    """A head's items against B* on its last PAY_FLOOR_EPOCHS examined epochs."""

    head: str
    epochs: tuple[tuple[int, int, int], ...]          # (epoch, n, total), oldest first

    def mean_ok(self) -> bool:
        n = sum(x[1] for x in self.epochs)
        t = sum(x[2] for x in self.epochs)
        return n > 0 and t >= K.PAY_FLOOR_UNITS * n

    def last_epoch(self) -> int:
        return self.epochs[-1][0] if self.epochs else -1


@dataclass(frozen=True)
class SeatState:
    """The seat after epoch `epoch` (-1: before the first v6 epoch)."""

    epoch: int = -1
    holder: Slot | None = None
    holder_since: int | None = None
    history: tuple[Slot, ...] = ()
    pairs: tuple[Pair, ...] = ()
    pay: tuple[PayBuffer, ...] = ()

    def slots(self) -> tuple[Slot | None, ...]:
        """(holder, history...) padded with None to len(SEAT_SHARES)."""
        out = [self.holder, *self.history]
        return tuple(out + [None] * (len(K.SEAT_SHARES) - len(out)))

    def buffer(self, head: str) -> PayBuffer | None:
        for b in self.pay:
            if b.head == head:
                return b
        return None


def validate(state: SeatState) -> None:
    _int(state.epoch, "the seat's epoch")
    if state.holder is None:
        if state.holder_since is not None:
            raise ValueError("an empty seat has no since")
    else:
        _int(state.holder_since, "holder_since")
    if len(state.history) > HISTORY_MAX:
        raise ValueError(f"at most {HISTORY_MAX} history slots")
    slots = [s for s in (state.holder, *state.history) if s is not None]
    for s in slots:
        _str(s.head, "a slot's head")
        _str(s.owner, "a slot's owner")
    if len({s.owner for s in slots}) != len(slots):
        raise ValueError("at most one slot per coldkey")
    if len({s.head for s in slots}) != len(slots):
        raise ValueError("a head holds at most one slot")
    keys = [(p.challenger, p.holder) for p in state.pairs]
    if keys != sorted(set(keys)):
        raise ValueError("pairs must be unique and sorted")
    for p in state.pairs:
        _int(p.start, "a pair's start")
        cats = [c for c, *_r in p.strata]
        if cats != sorted(set(cats)):
            raise ValueError("a pair's strata must be unique and sorted")
        for c, n, t, q in p.strata:
            _str(c, "a stratum")
            for v in (n, t, q):
                _int(v, "a stratum sum")
    heads = [b.head for b in state.pay]
    if heads != sorted(set(heads)):
        raise ValueError("pay buffers must be unique and sorted")
    for b in state.pay:
        if not 1 <= len(b.epochs) <= K.PAY_FLOOR_EPOCHS:
            raise ValueError(f"a pay buffer holds 1 to {K.PAY_FLOOR_EPOCHS} epochs")
        eps = [e for e, _n, _t in b.epochs]
        if eps != sorted(set(eps)):
            raise ValueError("a pay buffer's epochs must be increasing")
        for e, n, t in b.epochs:
            _int(e, "an epoch")
            if _int(n, "a count") < 1:
                raise ValueError("a pay buffer epoch has items")
            _int(t, "a sum")


def _slot_doc(s: Slot | None):
    return None if s is None else [s.head, s.owner]


def _slot(d) -> Slot | None:
    if d is None:
        return None
    if not isinstance(d, list) or len(d) != 2:
        raise ValueError("a slot is [head, owner]")
    return Slot(_str(d[0], "a slot's head"), _str(d[1], "a slot's owner"))


def to_dict(state: SeatState) -> dict:
    validate(state)
    return {"format": FORMAT, "epoch": state.epoch, "holder": _slot_doc(state.holder),
            "holder_since": state.holder_since,
            "history": [_slot_doc(s) for s in state.history],
            "pairs": [[p.challenger, p.holder, p.start, [list(s) for s in p.strata]]
                      for p in state.pairs],
            "pay": [[b.head, [list(e) for e in b.epochs]] for b in state.pay]}


def from_dict(d) -> SeatState:
    keys = {"format", "epoch", "holder", "holder_since", "history", "pairs", "pay"}
    if not isinstance(d, dict) or set(d) != keys or d["format"] != FORMAT:
        raise ValueError(f"a {FORMAT} document has exactly the keys {sorted(keys)}")
    state = SeatState(
        epoch=d["epoch"], holder=_slot(d["holder"]), holder_since=d["holder_since"],
        history=tuple(_slot(s) for s in d["history"]),
        pairs=tuple(Pair(c, h, s, tuple(tuple(x) for x in st)) for c, h, s, st in d["pairs"]),
        pay=tuple(PayBuffer(h, tuple(tuple(e) for e in eps)) for h, eps in d["pay"]))
    validate(state)
    return state


def canonical_json(state: SeatState) -> bytes:
    return _canonical(to_dict(state))


def from_json(raw: bytes) -> SeatState:
    state = from_dict(_load(raw, FORMAT))
    if canonical_json(state) != bytes(raw):
        raise ValueError("the seat state is not in its canonical form")
    return state


# --- B* and the coverage window ------------------------------------------------------------------


@dataclass(frozen=True)
class Coverage:
    """The coverage labels of the trailing epochs: per (epoch, entry) the label count, the
    sum of the cells' u (items.cell_u) and the sum of their costs (nanodollars)."""

    rows: tuple[tuple[int, str, int, int, int], ...] = ()   # (epoch, entry, n, sum_u, sum_cost)

    def epochs(self) -> tuple[int, ...]:
        return tuple(sorted({r[0] for r in self.rows}))


def coverage_validate(cov: Coverage) -> None:
    keys = [(e, x) for e, x, *_r in cov.rows]
    if keys != sorted(set(keys)):
        raise ValueError("coverage rows must be unique and sorted by (epoch, entry)")
    for e, x, n, u, c in cov.rows:
        _int(e, "an epoch")
        _str(x, "an entry")
        if _int(n, "a count") < 1 or _int(c, "a cost sum") < 0:
            raise ValueError("a coverage row has labels and a non-negative cost")
        _int(u, "a utility sum")


def coverage_to_dict(cov: Coverage) -> dict:
    coverage_validate(cov)
    return {"format": COVERAGE_FORMAT, "rows": [list(r) for r in cov.rows]}


def coverage_from_dict(d) -> Coverage:
    if not isinstance(d, dict) or set(d) != {"format", "rows"} or d["format"] != COVERAGE_FORMAT:
        raise ValueError(f"not a {COVERAGE_FORMAT} document")
    cov = Coverage(tuple(tuple(r) for r in d["rows"]))
    coverage_validate(cov)
    return cov


def add_coverage(cov: Coverage, epoch: int, labels: Mapping[tuple[str, str], tuple[int, int]],
                 *, keep_from: int | None = None) -> Coverage:
    """`cov` with epoch `epoch`'s coverage labels ({(qid, entry): (label, cost_nd)},
    exam.coverage_labels) added, keeping only epochs >= `keep_from` (default: the trailing
    BSTAR_WINDOW_EPOCHS ending at `epoch`)."""
    _int(epoch, "an epoch")
    if any(e == epoch for e, *_r in cov.rows):
        raise ValueError(f"epoch {epoch} is already in the coverage window")
    sums: dict[str, list[int]] = {}
    for (_q, entry), (y, c) in sorted(labels.items()):
        s = sums.setdefault(str(entry), [0, 0, 0])
        s[0] += 1
        s[1] += I.cell_u(y, c)
        s[2] += int(c)
    lo = epoch - K.BSTAR_WINDOW_EPOCHS + 1 if keep_from is None else int(keep_from)
    rows = [r for r in cov.rows if r[0] >= lo]
    rows += [(epoch, x, n, u, c) for x, (n, u, c) in sums.items()]
    out = Coverage(tuple(sorted(rows)))
    coverage_validate(out)
    return out


def bstar(cov: Coverage, menu_ids: Iterable[str], epoch: int, *,
          base: Coverage | None = None, previous: str = "") -> str:
    """B* for the exam after `epoch`: over the window's epochs (epoch - BSTAR_WINDOW_EPOCHS,
    epoch] plus the fixed `base` (the pilot's labels, seeded_coverage: they never leave the
    window; a row of `cov` at one of the base's epochs is the same label and is not counted
    twice), the entry of `menu_ids` with the best mean u among those with at least
    BSTAR_MIN_LABELS labels; ties to the lower mean cost, then the id. When none qualifies,
    `previous` (the B* of the last plan's spec) if it is still in `menu_ids`, else ""."""
    lo = int(epoch) - K.BSTAR_WINDOW_EPOCHS + 1
    ids = set(menu_ids)
    base_rows = () if base is None else base.rows
    base_epochs = {r[0] for r in base_rows}
    acc: dict[str, list[int]] = {}
    rows = [r for r in cov.rows if lo <= r[0] <= epoch and r[0] not in base_epochs]
    for _e, x, n, u, c in sorted(rows + list(base_rows)):
        if x in ids:
            s = acc.setdefault(x, [0, 0, 0])
            s[0] += n
            s[1] += u
            s[2] += c
    best = None
    for x in sorted(acc):
        n, u, c = acc[x]
        if n < K.BSTAR_MIN_LABELS:
            continue
        key = (Fraction(u, n), -Fraction(c, n))
        if best is None or key > best[0]:
            best = (key, x)
    if best is not None:
        return best[1]
    return str(previous) if previous and str(previous) in ids else ""


def parse_pilot_labels(raw: bytes, *, sha256: str | None = None
                       ) -> dict[tuple[str, str], tuple[int, int]]:
    """The pilot's labels ({(qid, entry): (label, cost_nd)}) from the pinned file:

        {"format": "fugal-v6-pilot-labels", "labels": [[qid, entry, y, cost_nd], ...]}

    y in {0, Y_SCALE} (the cell's median vote), cost_nd its cost in nanodollars at list
    prices. The bytes must hash to `sha256` (default constants.PILOT_LABELS_SHA256)."""
    want = K.PILOT_LABELS_SHA256 if sha256 is None else sha256
    if not want:
        raise ValueError("no pilot labels are pinned (constants.PILOT_LABELS_SHA256 is empty)")
    if hashlib.sha256(bytes(raw)).hexdigest() != want:
        raise ValueError("the pilot labels file does not hash to the pinned sha256")
    d = _load(raw, PILOT_FORMAT)
    if set(d) != {"format", "labels"} or not isinstance(d["labels"], list):
        raise ValueError(f"a {PILOT_FORMAT} document is {{format, labels}}")
    out: dict[tuple[str, str], tuple[int, int]] = {}
    for row in d["labels"]:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("a pilot label is [qid, entry, y, cost_nd]")
        q, x, y, c = row
        cell = (_str(q, "a qid"), _str(x, "an entry"))
        if cell in out:
            raise ValueError(f"pilot cell {cell} appears twice")
        if _int(y, "a label") not in (0, K.Y_SCALE) or _int(c, "a cost") < 0:
            raise ValueError(f"pilot cell {cell}: label 0 or {K.Y_SCALE}, cost >= 0")
        out[cell] = (y, c)
    return out


def seeded_coverage(first_epoch: int, pilot: Mapping[tuple[str, str], tuple[int, int]]
                    ) -> Coverage:
    """The coverage window at activation: the pilot's labels as epoch first_epoch - 1."""
    if not pilot:
        return Coverage()
    return add_coverage(Coverage(), int(first_epoch) - 1, pilot)


# --- one epoch's decision ------------------------------------------------------------------------


@dataclass(frozen=True)
class Contender:
    """A head the walk may consider this epoch."""

    head: str
    owner: str                     # its owner coldkey (copy_rule: the first committer's)
    first_commit_block: int
    hotkey: str = ""


@dataclass(frozen=True)
class EpochEvidence:
    """What the decision reads of one scored epoch.

    `pair(x, y)` gives head x's items against head y on this epoch's spec, by category
    ({} when the two share no question); `vs_bstar(x)` x's items against the spec's B*.
    `live_owners`: coldkeys with a valid proof this epoch. `recipe_ok`: heads with a valid
    recipe quote (D31: take, fill and pay). `examined`: heads with picks in the spec.
    `placed`: heads the epoch's plan lists (None: every slot head was placed)."""

    epoch: int
    pair: Callable[[str, str], Mapping[str, Sequence[int]]]
    vs_bstar: Callable[[str], Mapping[str, Sequence[int]]]
    live_owners: frozenset[str]
    recipe_ok: frozenset[str] = frozenset()
    examined: frozenset[str] = frozenset()     # heads with picks in the spec
    placed: frozenset[str] | None = None       # heads the plan lists


@dataclass(frozen=True)
class Decision:
    epoch: int
    event: str                     # hold | take | fill | empty
    state: SeatState
    paid: tuple[bool, ...]         # per slot of state.slots()
    evidence: dict = field(default_factory=dict)


def _strata_of(items: Mapping[str, Sequence[int]]) -> dict[str, seat_bound.Stratum]:
    return seat_bound.strata({str(c): list(xs) for c, xs in items.items()})


def _merge(a: Mapping[str, seat_bound.Stratum], b: Mapping[str, seat_bound.Stratum]
           ) -> dict[str, seat_bound.Stratum]:
    out = dict(a)
    for c, s in b.items():
        out[c] = out[c] + s if c in out else s
    return out


def _bound(by_cat: Mapping[str, seat_bound.Stratum], margin: int) -> seat_bound.Bound:
    return seat_bound.bound_from_strata(by_cat, margin_units=margin, n_min=K.N_MIN, n0=K.N0)


def _bound_doc(b: seat_bound.Bound) -> dict:
    return {"n": b.n, "lower": b.lower, "mean": None if b.n == 0 else b.total // b.n,
            "passes": b.passes}


def _pack(by_cat: Mapping[str, seat_bound.Stratum]) -> tuple[tuple[str, int, int, int], ...]:
    return tuple((c, s.n, s.total, s.squares) for c, s in sorted(by_cat.items()) if s.n)


def _order(c: Contender) -> tuple[int, str]:
    return (int(c.first_commit_block), c.head)


def decide(state: SeatState, ev: EpochEvidence, contenders: Sequence[Contender]) -> Decision:
    """The seat after epoch `ev.epoch` (module docstring). `contenders` are the epoch's
    heads that may walk: its challengers and history heads (the holder may be listed too;
    it never walks against itself)."""
    validate(state)
    epoch = _int(ev.epoch, "the epoch")
    if epoch <= state.epoch:
        raise ValueError(f"epoch {epoch} is not after the seat's {state.epoch}")
    seen: dict[str, Contender] = {}
    for c in contenders:
        if c.head in seen and seen[c.head] != c:
            raise ValueError(f"head {c.head[:16]} given twice with different facts")
        seen[c.head] = c
    walk = sorted(seen.values(), key=_order)
    heads_doc: dict[str, dict] = {}

    def doc(h: str) -> dict:
        return heads_doc.setdefault(h, {"reasons": []})

    stored = {(p.challenger, p.holder): p for p in state.pairs}
    cache: dict[tuple[str, str], dict[str, seat_bound.Stratum]] = {}

    def epoch_pair(x: str, y: str) -> dict[str, seat_bound.Stratum]:
        if (x, y) not in cache:
            cache[(x, y)] = _strata_of(ev.pair(x, y)) if x in ev.examined and \
                y in ev.examined else {}
        return cache[(x, y)]

    def evidence(x: str, y: str, *, carry: bool) -> dict[str, seat_bound.Stratum]:
        """x against y: the stored pair (when `carry`, and not past its reset) and this
        epoch's items."""
        now = epoch_pair(x, y)
        p = stored.get((x, y)) if carry else None
        if p is None or epoch - p.start >= K.PAIR_RESET_EPOCHS:
            return now
        return _merge(p.by_category(), now)

    bstar_cache: dict[str, dict[str, seat_bound.Stratum]] = {}

    def vs_b(h: str) -> dict[str, seat_bound.Stratum]:
        if h not in bstar_cache:
            bstar_cache[h] = _strata_of(ev.vs_bstar(h)) if h in ev.examined else {}
        return bstar_cache[h]

    live = ev.live_owners
    holder = state.holder
    history = list(state.history)
    since = state.holder_since
    event = None

    # 1. the holder keeps the seat whether or not its owner served (pay checks that); a
    #    holder the plan could not place leaves it for the history
    incumbent = holder
    if holder is not None and ev.placed is not None and holder.head not in ev.placed:
        doc(holder.head)["reasons"].append("not placed in the epoch's plan: leaves the seat")
        history = [holder] + history
        incumbent = None
    elif holder is not None and holder.owner not in live:
        doc(holder.head)["reasons"].append("its owner served no valid proof: keeps the seat, "
                                           "unpaid this epoch")
    start_holder = incumbent

    # 2. the walk, in first-commit order
    took_from: Slot | None = None
    for c in walk:
        if incumbent is not None and c.head == incumbent.head:
            continue
        d = doc(c.head)
        d.update({"owner": c.owner, "first_commit_block": int(c.first_commit_block)})
        if c.owner not in live:
            d["reasons"].append("its owner served no valid proof")
            continue
        if c.head not in ev.examined:
            d["reasons"].append("not examined this epoch")
            continue
        if c.head not in ev.recipe_ok:
            d["reasons"].append("no valid recipe quote (D31)")
            continue
        if incumbent is None:
            by_cat = vs_b(c.head)
            n = sum(s.n for s in by_cat.values())
            t = sum(s.total for s in by_cat.values())
            d["vs_bstar"] = {"n": n, "mean": t // n if n else None}
            if n and t >= K.PAY_FLOOR_UNITS * n:
                d["reasons"].append(f"filled the empty seat (mean against B* >= "
                                    f"{K.PAY_FLOOR_POINTS} pt)")
                incumbent = Slot(c.head, c.owner)
                event = EVENT_FILL
                since = epoch
            else:
                d["reasons"].append(f"mean against B* below {K.PAY_FLOOR_POINTS} pt")
            continue
        carry = start_holder is not None and incumbent.head == start_holder.head
        b = _bound(evidence(c.head, incumbent.head, carry=carry), K.TAKE_MARGIN_UNITS)
        d["vs_holder"] = _bound_doc(b)
        d["vs_holder_head"] = incumbent.head
        if not b.passes:
            d["reasons"].append(f"does not beat {incumbent.head[:16]} by the margin")
            continue
        d["reasons"].append(f"took the seat from {incumbent.head[:16]}")
        took_from = incumbent if took_from is None else took_from
        if incumbent.owner != c.owner:
            history = [incumbent] + history
        incumbent = Slot(c.head, c.owner)
        event = EVENT_TAKE if event != EVENT_FILL else EVENT_FILL
        since = epoch

    # 3. the history: one slot per coldkey, the holder's coldkey first
    out_hist: list[Slot] = []
    owners = {incumbent.owner} if incumbent is not None else set()
    for s in history:
        if s.owner in owners or (incumbent is not None and s.head == incumbent.head):
            continue
        owners.add(s.owner)
        out_hist.append(s)
    out_hist = out_hist[:HISTORY_MAX]
    if incumbent is None:
        since = None
        event = EVENT_EMPTY
    elif event is None:
        event = EVENT_HOLD

    # 4. pay buffers: every examined head's items against B* this epoch
    buffers = {b.head: b for b in state.pay}
    for h in sorted(ev.examined):
        b = vs_b(h)
        n = sum(s.n for s in b.values())
        if n == 0:
            continue
        t = sum(s.total for s in b.values())
        old = buffers.get(h)
        eps = (old.epochs if old else ()) + ((epoch, n, t),)
        buffers[h] = PayBuffer(h, eps[-K.PAY_FLOOR_EPOCHS:])
    keep = {s.head for s in (incumbent, *out_hist) if s is not None}
    buffers = {h: b for h, b in buffers.items()
               if h in keep or b.last_epoch() > epoch - K.PAIR_RESET_EPOCHS}

    # 5. pair evidence against the new holder (none while the seat stays empty)
    pairs: list[Pair] = []
    if incumbent is not None:
        same = start_holder is not None and incumbent.head == start_holder.head
        for c in walk:
            if c.head == incumbent.head:
                continue
            p = stored.get((c.head, incumbent.head)) if same else None
            if p is not None and epoch - p.start < K.PAIR_RESET_EPOCHS:
                by_cat, start = _merge(p.by_category(), epoch_pair(c.head, incumbent.head)), \
                    p.start
            else:
                by_cat, start = epoch_pair(c.head, incumbent.head), epoch
            packed = _pack(by_cat)
            if packed:
                pairs.append(Pair(c.head, incumbent.head, start, packed))
        if same:
            # a stored pair whose challenger is absent this epoch is kept until its reset
            have = {p.challenger for p in pairs}
            for (x, y), p in stored.items():
                if y == incumbent.head and x not in have and \
                        epoch - p.start < K.PAIR_RESET_EPOCHS:
                    pairs.append(p)
    pairs.sort(key=lambda p: (p.challenger, p.holder))

    new_state = SeatState(epoch=epoch, holder=incumbent, holder_since=since,
                          history=tuple(out_hist), pairs=tuple(pairs),
                          pay=tuple(buffers[h] for h in sorted(buffers)))
    validate(new_state)

    # 6. pay
    paid = []
    for s in new_state.slots():
        if s is None:
            paid.append(False)
            continue
        d = doc(s.head)
        buf = new_state.buffer(s.head)
        why = None
        if s.head not in ev.examined:
            why = "unpaid: not examined this epoch"
        elif s.owner not in live:
            why = "unpaid: its owner served no valid proof"
        elif s.head not in ev.recipe_ok:
            why = "unpaid: no valid recipe quote"
        elif buf is None or not buf.mean_ok():
            why = f"unpaid: mean against B* below {K.PAY_FLOOR_POINTS} pt"
        if buf is not None:
            n = sum(x[1] for x in buf.epochs)
            d["pay_vs_bstar"] = {"epochs": len(buf.epochs), "n": n,
                                 "mean": sum(x[2] for x in buf.epochs) // n}
        d["reasons"].append(why or "paid")
        paid.append(why is None)

    evidence_doc = {
        "epoch": epoch, "event": event,
        "holder_before": _slot_doc(holder), "holder": _slot_doc(incumbent),
        "holder_since": since, "history": [_slot_doc(s) for s in out_hist],
        "paid": paid, "order": [c.head for c in walk],
        "constants": {"take_margin_units": K.TAKE_MARGIN_UNITS, "n_min": K.N_MIN, "n0": K.N0,
                      "pair_reset_epochs": K.PAIR_RESET_EPOCHS,
                      "pay_floor_units": K.PAY_FLOOR_UNITS,
                      "pay_floor_epochs": K.PAY_FLOOR_EPOCHS,
                      "shares": list(K.SEAT_SHARES)},
        "heads": {h: heads_doc[h] for h in sorted(heads_doc)},
    }
    return Decision(epoch, event, new_state, tuple(paid), evidence_doc)


# --- weights -------------------------------------------------------------------------------------


def weights(decision: Decision, uid_of: Callable[[Slot], int | None], *, burn_uid: int
            ) -> dict[int, Fraction]:
    """{uid: weight}, summing to 1: each paid slot's share of the miner emission to the UID
    `uid_of(slot)` names (the owner's serving hotkey); every unpaid or empty share to
    `burn_uid`."""
    out: dict[int, Fraction] = {}
    total = sum(K.SEAT_SHARES)
    for s, ok, share in zip(decision.state.slots(), decision.paid, K.SEAT_SHARES):
        uid = uid_of(s) if (s is not None and ok) else None
        if uid is None or int(uid) == int(burn_uid):
            continue
        out[int(uid)] = out.get(int(uid), Fraction(0)) + Fraction(share, total)
    burn = 1 - sum(out.values(), Fraction(0))
    if burn > 0 or not out:
        out[int(burn_uid)] = out.get(int(burn_uid), Fraction(0)) + max(burn, Fraction(0))
    return dict(sorted(out.items()))


def weight_vector(w: Mapping[int, Fraction]) -> tuple[list[int], list[float]]:
    """(uids, float weights) for set_weights."""
    uids = sorted(w)
    return uids, [float(w[u]) for u in uids]


def replace_epoch(state: SeatState, epoch: int) -> SeatState:
    """The state carried to `epoch` unchanged (an epoch with nothing to score: void)."""
    return replace(state, epoch=int(epoch))
