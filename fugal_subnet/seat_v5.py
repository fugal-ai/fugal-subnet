"""Protocol v5: the seat, decided on real picks at RouterArena's trade-off.

One rule, re-run every epoch on the window's paired exam items
(fugal_subnet/exam_v5.py; docs/INVARIANTS.md, "I3 — v5: the seat in one
rule"). An item is one exam question's difference, in S-points (accuracy
after RouterArena's log-cost adjustment, arena_score.py), between two heads'
picks, judged only on votes from operators other than the two compared
(I4). Every comparison is `seat_bound.lower_bound`, valid at every look.

    B*         the best single menu entry on the window (the baseline).
    incumbent  the holder, if it stands, is not memo-refused, is not an
               exact copy, and is not shown worse than B* (the bound of
               B* over the holder does not pass). Otherwise none.
    upgrade    a newer head of the holder's own coldkey replaces it when it
               is NOT SHOWN WORSE than the holder (the bound of the holder
               over it does not pass -UPGRADE_MARGIN = +1/4; with fewer than
               N_MIN paired questions nothing is shown, so a fresh retrain is
               not shown worse) and its own bound over B* passes 0 (it is
               payable). It keeps the holder's place and since.
    walk       the other contenders, earliest first commit first: C replaces
               the incumbent when its bound over the incumbent passes
               TAKE_MARGIN (+1/4), or there is no incumbent, and its bound
               over B* passes 0. A later head must beat whoever holds the
               seat at its turn, so a near-copy of an earlier head needs the
               margin over it.
    pay        a seat (holder, then the history, 85/10/5 through
               payout.seat_weights) is paid while its head is live this
               epoch, is not memo-refused, and its bound over B* passes 0;
               an unpaid share burns.

Standing: a holder that stops standing (not verified in the last STANDING
epochs) goes to the history and the seat refills on merit in the same epoch.
A returning former holder has no resume right: it walks as an ordinary
contender in first-commit order and must beat whoever then holds the seat.

Contenders: per coldkey the newest standing head, plus, for the holder's
coldkey, the holder itself; at most CONTENDERS_MAX, earliest first commit
kept. Exact copies (copy_rule ownership: served by a coldkey that is not the
head's owner) and memo-refused heads never contend.

PROTOCOL v5.1 (from config.v5_1_block, deciding epochs only; `SeatRules`,
docs/INVARIANTS.md "v5.1 — the seat"):

    the file   the holder (and its fallback) stay in the pool from the seat
               state alone, standing or not: only a take, B* or the fallback
               moves the seat. Pay still needs the head live this epoch.
    upgrade    a newer head of the holder's coldkey that is live this epoch,
               not shown worse than the holder (+1/4) nor than B*, and not a
               head the seat reverted from, takes the seat at once. The
               holder it replaces becomes the fallback when its own bound
               over B* passes (an unproven holder keeps the fallback it had).
    fallback   compared with the holder every epoch: shown worse than the
               fallback (+1/4) or than B*, the holder is reverted from (the
               fallback holds again); the fallback is dropped once the
               holder, on N_MIN paired questions with it, is not shown worse
               and its own bound over B* passes. A challenger takes the seat
               also by beating the fallback by the margin.
    pay        the holder is paid while its bound over B* passes, or, while
               it has fewer than N_MIN baseline questions, while its
               fallback's does.
    order      first commit block, then the tie key (v5_epoch: unknown when
               the commitment was made), then the head hash.
    N_MIN      config.N_MIN_V5_1.

PROTOCOL v5.2 (from the v5.2 block, deciding epochs only; `SeatRules.v52`):

    the bar    the seat state carries `bar`, the single menu entry every
               head is measured against (v5_epoch.bar_step decides it before
               the seat; `baseline_items` gives only items on specs whose
               baseline is today's bar, so a bar change restarts the counts).
    warm-up    until the bar is first set, nobody is paid and the seat does
               not move: no fill, take, upgrade or revert (event "warmup").
    pay        an empty or unpaid seat's share burns (`weights`,
               payout.seat_weights(empty_to_champion=False)).

DETERMINISM. Integers and Fractions only; the order of the contenders given
does not matter (they are sorted by (first commit block, head hash)); the
item callables are called once per ordered pair and must be pure.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

from fugal_subnet import config, seat_bound

UNITS_PER_POINT = seat_bound.UNITS_PER_POINT

# v5 constants (fugal_subnet/config.py, the `# --- v5 ---` block). The
# fallbacks are the design's starting values (v5/DESIGN.md 2) and are used
# only until the config block exists.
TAKE_MARGIN = Fraction(getattr(config, "TAKE_MARGIN_V5", "1/4"))
UPGRADE_MARGIN = Fraction(getattr(config, "UPGRADE_MARGIN_V5", "-1/4"))
N_MIN = int(getattr(config, "N_MIN_V5", 2000))
N0 = int(getattr(config, "N0_V5", 2000))
CONTENDERS_MAX = int(getattr(config, "CONTENDERS_MAX_V5", 24))
SEAT_SHARES = tuple(config.PAYOUT_SEAT_SHARES)
# The paid share of the miner emission; the rest burns every epoch.
PAID_FRACTION = Fraction(getattr(config, "MINER_PAID_FRACTION_V5", "1/2"))
if not 0 <= PAID_FRACTION <= 1:
    raise ValueError(f"MINER_PAID_FRACTION_V5 must be in [0, 1], got {PAID_FRACTION}")
HISTORY_MAX = len(SEAT_SHARES) - 1
# v5.1 (from config.v5_1_block; SeatRules).
N_MIN_V5_1 = int(getattr(config, "N_MIN_V5_1", 1000))
REVERTED_MAX = int(getattr(config, "SEAT_REVERTED_MAX_V5_1", 8))

Items = Mapping[str, Sequence[int]]


def _units(points: Fraction) -> int:
    """A margin in S-points as bound units, rounded toward -inf (exact)."""
    q = points * UNITS_PER_POINT
    return q.numerator // q.denominator


TAKE_UNITS = _units(TAKE_MARGIN)
UPGRADE_UNITS = _units(UPGRADE_MARGIN)


@dataclass(frozen=True)
class SeatRules:
    """Which seat rules decide an epoch: v5's, or v5.1's from its block
    (`rules_for`). Passed to `select`/`decide`, never read from a global.

    `v2_trial_until` (v0.12.0, head_v2.trial: the HEAD_V2_TRIAL_EPOCHS
    epochs from protocol v5.1.1's block): while set, a format-2 head
    (`Contender.v2`) is examined and its comparisons published but it cannot
    hold, take or fill the seat, nor upgrade the holder; that epoch is the
    first it may. None: no trial (always before the block).

    `site` (v0.12.0, from protocol v5.1.1's block): the evidence carries the
    point estimates and the site section (`decide`, step 6)."""

    v51: bool = False
    v2_trial_until: int | None = None
    # v0.12.0, from protocol v5.1.1's block: the evidence also publishes
    # each bound's point estimate (`mean`) and the `site` section (what the
    # product serves, site_leader.serve_choice). Publishes only: no seat,
    # pay or weight reads it. False before the block, so a reveal is byte
    # for byte what it was.
    site: bool = False
    # Protocol v5.2 (from its block, deciding epochs): the bar (`decide(bar=)`),
    # the warm-up until it is set, and empty seats burning (`weights`).
    v52: bool = False


RULES_V5 = SeatRules(False)
RULES_V5_1 = SeatRules(True)


def rules_for(epoch: int, v51_block: int | None,
              v511_block: int | None = None, v52_block: int | None = None) -> SeatRules:
    """The seat rules of deciding epoch `epoch` (v5_rules.active), with
    the site evidence from v5.1.1's block, format 2's trial while
    head_v2.trial(epoch, v511_block), and v5.2's rules from `v52_block`."""
    import dataclasses

    from fugal_subnet import head_v2, v5_rules

    rules = RULES_V5_1 if v5_rules.active(epoch, v51_block) else RULES_V5
    if v5_rules.active(epoch, v511_block):
        rules = dataclasses.replace(rules, site=True)
    if head_v2.trial(epoch, v511_block):
        rules = dataclasses.replace(rules, v2_trial_until=head_v2.trial_end(v511_block))
    if v5_rules.active(epoch, v52_block):
        rules = dataclasses.replace(rules, v52=True)
    return rules


@dataclass(frozen=True)
class SeatStateV5:
    holder: str | None = None
    holder_since: int | None = None
    history: tuple[str, ...] = ()      # former holders, most recent first
    # v5.1 only (always the defaults before its block, so a v5 state and its
    # reveal are exactly what they were): the proven holder an update
    # replaced, and the heads the seat reverted from (most recent first).
    fallback: str | None = None
    reverted: tuple[str, ...] = ()
    # v5.2 only: the bar, the menu entry the seat is measured against (None
    # until it is first set; once set it is never None again). Published only
    # when set, so every state before it is byte for byte what it was.
    bar: str | None = None

    def to_reveal(self) -> dict:
        d = {"holder": self.holder, "holder_since": self.holder_since,
             "history": list(self.history)}
        if self.fallback is not None:
            d["fallback"] = self.fallback
        if self.reverted:
            d["reverted"] = list(self.reverted)
        if self.bar is not None:
            d["bar"] = self.bar
        return d

    @classmethod
    def from_reveal(cls, d: Mapping | None) -> SeatStateV5:
        if not d:
            return cls()
        holder = d.get("holder")
        since = d.get("holder_since")
        history = d.get("history") or ()
        if holder is not None and type(holder) is not str:
            raise ValueError("holder must be a head hash or null")
        if since is not None and type(since) is not int:
            raise ValueError("holder_since must be an int or null")
        if not all(type(h) is str for h in history):
            raise ValueError("history must be head hashes")
        fallback = d.get("fallback")
        reverted = d.get("reverted") or ()
        if fallback is not None and type(fallback) is not str:
            raise ValueError("fallback must be a head hash or null")
        if not all(type(h) is str for h in reverted):
            raise ValueError("reverted must be head hashes")
        bar = d.get("bar")
        if bar is not None and (type(bar) is not str or not bar):
            raise ValueError("bar must be a menu entry id or absent")
        return cls(holder, since, tuple(history)[:HISTORY_MAX], fallback,
                   tuple(reverted)[:REVERTED_MAX], bar)


@dataclass(frozen=True)
class Contender:
    head: str
    coldkey: str
    hotkey: str
    first_commit_block: int
    standing: bool = True          # verified in the last STANDING epochs
    # Refused by a memorisation check. v5's caller never sets it: v5 keeps
    # what a head could have read out of its comparisons instead
    # (v5_epoch.eligible_after, INVARIANTS I5 — v5).
    memo_refused: bool = False
    predecessor: str | None = None
    live: bool = True              # verified this epoch (a paid seat must be)
    copy: bool = False             # an exact copy (copy_rule.is_exact_copy)
    # v5.1: the head's tie key (v5_epoch.tie_key); "" before v5.1.
    tie: str = ""
    # v0.12.0: a format-2 (hidden-layer) head (head_v2), on trial while
    # SeatRules.v2_trial_until is set; always False before the v5.1.1 block.
    v2: bool = False


@dataclass(frozen=True)
class SeatDecisionV5:
    epoch: int
    event: str                     # take | upgrade | fill | hold | burn | empty
    holder: str | None
    holder_since: int | None
    history: tuple[str, ...]
    payable: tuple[str, ...]
    evidence: dict = field(default_factory=dict)
    fallback: str | None = None          # v5.1 only
    reverted: tuple[str, ...] = ()       # v5.1 only
    bar: str | None = None               # v5.2 only

    @property
    def state(self) -> SeatStateV5:
        return SeatStateV5(self.holder, self.holder_since, self.history, self.fallback,
                           self.reverted, self.bar)


def mean_units(b: seat_bound.Bound) -> int | None:
    """The bound's point estimate: the mean paired difference, in the same
    units as `lower` (1 / UNITS_PER_POINT of an S-point), rounded down like
    it (exact integer division); None with no items."""
    return None if b.n == 0 else b.total // b.n


def _bound_doc_of(b: seat_bound.Bound, estimates: bool = False) -> dict:
    d = {"n": b.n, "lower": b.lower, "passes": b.passes}
    if estimates:
        d["mean"] = mean_units(b)
    return d


def _order(c: Contender) -> tuple[int, str]:
    return (c.first_commit_block, c.head)


def _order_v51(c: Contender) -> tuple[int, str, str]:
    return (c.first_commit_block, c.tie, c.head)


def order_key(rules: SeatRules = RULES_V5) -> Callable:
    """The contender order of `rules`: v5's (first commit block, head hash);
    v5.1's puts the tie key before the head hash."""
    return _order_v51 if rules.v51 else _order


def select(contenders: Sequence[Contender], holder: str | None, *,
           fallback: str | None = None, rules: SeatRules = RULES_V5) -> list[Contender]:
    """The heads the walk may consider, earliest first commit first: exact
    copies and memo-refused or absent heads never; per coldkey the newest
    standing head; the holder kept as its coldkey's extra head; at most
    CONTENDERS_MAX, the holder always among them.

    v5.1: the holder and its fallback are kept from the seat state alone,
    standing or not (both as extra heads of their coldkey), the fallback
    right after the holder."""
    order = order_key(rules)
    seen: dict[str, Contender] = {}
    for c in sorted(contenders, key=order):
        if c.head in seen and seen[c.head] != c:
            raise ValueError(f"head {c.head[:16]} given twice with different facts")
        seen[c.head] = c
    kept = {holder, fallback} - {None} if rules.v51 else {holder} - {None}

    def eligible(c: Contender) -> bool:
        if c.memo_refused or c.copy:
            return False
        return c.standing or (rules.v51 and c.head in kept)
    ok = [c for c in seen.values() if eligible(c)]
    newest: dict[str, Contender] = {}
    for c in sorted(ok, key=order):
        if c.head not in kept:
            newest[c.coldkey] = c          # sorted ascending: the last is the newest
    chosen = list(newest.values())
    chosen.sort(key=order)
    extra = [next((c for c in ok if c.head == h), None)
             for h in ((holder, fallback) if rules.v51 else (holder,))]
    extra = [c for c in extra if c is not None]
    chosen = extra + chosen[: max(0, CONTENDERS_MAX - len(extra))]
    return sorted(chosen, key=order)


def decide(state: SeatStateV5, epoch: int, contenders: Sequence[Contender],
           items: Callable[[str, str], Items],
           baseline_items: Callable[[str], Items], *,
           rules: SeatRules = RULES_V5, baseline: str | None = None,
           bar: str | None = None) -> SeatDecisionV5:
    """The epoch's seat. `items(x, y)` gives the paired items of x over y
    (S-point units, by stratum); `baseline_items(x)` those of x over B*.
    `rules` says whether v5's or v5.1's seat rules decide it (`rules_for`).
    `baseline` (B*'s entry id, "" for none) is published in the site
    section only (`rules.site`) and decides nothing.

    v5.2 (`rules.v52`): `bar` is today's bar (v5_epoch.bar_step), and
    `baseline_items` must give only items on specs whose baseline is that bar
    (v5_epoch.item_sources). With no bar yet the seat is in warm-up
    (`_warmup`): nothing moves and nothing is paid. The decision carries the
    bar into the new state. Ignored before v5.2."""
    if type(epoch) is not int:
        raise TypeError("epoch must be an int")
    if rules.v52 and bar is None:
        return _warmup(state, epoch, contenders, rules, baseline)
    v51 = rules.v51

    def _bound_doc(b: seat_bound.Bound) -> dict:
        return _bound_doc_of(b, rules.site)
    order = order_key(rules)
    fallback = state.fallback if v51 else None
    reverted = tuple(state.reverted) if v51 else ()
    pool = select(contenders, state.holder, fallback=fallback, rules=rules)
    by_head = {c.head: c for c in contenders}
    cache: dict[tuple, seat_bound.Bound] = {}
    n_min = int(N_MIN_V5_1 if v51 else N_MIN)    # read here: N_MIN (v5) or N_MIN_V5_1

    def bound(key: tuple, fn: Callable[[], Items], margin: int) -> seat_bound.Bound:
        k = key + (margin,)
        if k not in cache:
            cache[k] = seat_bound.lower_bound(fn(), margin_units=margin, n_min=n_min, n0=N0)
        return cache[k]

    def over_b(h: str) -> seat_bound.Bound:
        return bound(("B", h), lambda: baseline_items(h), 0)

    def b_over(h: str) -> seat_bound.Bound:
        # B* over h: the negated items (shown worse than B* when it passes)
        def neg() -> Items:
            return {s: [-x for x in xs] for s, xs in baseline_items(h).items()}
        return bound(("-B", h), neg, 0)

    def beats(x: str, y: str, margin: int) -> seat_bound.Bound:
        return bound(("X", x, y), lambda: items(x, y), margin)

    heads_doc: dict[str, dict] = {}

    def doc(h: str) -> dict:
        return heads_doc.setdefault(h, {"reasons": []})

    def on_trial(h: str | None) -> bool:
        """A format-2 head during its trial (v0.12.0): never the seat's."""
        c = by_head.get(h) if h is not None else None
        return rules.v2_trial_until is not None and c is not None and c.v2

    trial_why = f"a format-2 head on trial until epoch {rules.v2_trial_until}"

    for c in contenders:
        d = doc(c.head)
        d.update({"coldkey": c.coldkey, "hotkey": c.hotkey,
                  "first_commit_block": c.first_commit_block})
        if c.copy:
            d["reasons"].append("an exact copy of a head another coldkey owns")
        elif c.memo_refused:
            d["reasons"].append("refused by the memorisation check")
        elif not c.standing and not (v51 and c.head in (state.holder, fallback)):
            d["reasons"].append("not standing")
        elif c not in pool:
            d["reasons"].append("not a contender (an older head of its coldkey, or over the cap)")

    holder = state.holder
    history = list(state.history)
    since = state.holder_since
    in_pool = {c.head for c in pool}
    if fallback is not None and fallback not in in_pool:
        doc(fallback)["reasons"].append("fallback is not held: dropped")
        fallback = None
    reverted_now: list[str] = []
    event = None

    def revert(h: str, why: str) -> str | None:
        """v5.1: the seat goes back to the fallback from `h`."""
        nonlocal fallback
        doc(h)["reasons"].append(f"reverted from: {why}")
        reverted_now.append(h)
        back, fallback = fallback, None
        return back

    # 1. the incumbent
    incumbent = holder if holder in in_pool else None
    if incumbent is not None and on_trial(incumbent):
        doc(incumbent)["reasons"].append(f"cannot hold: {trial_why}")
        incumbent = None
    if holder is not None and incumbent is None:
        if v51 and fallback is not None:
            incumbent, event = revert(holder, "the holder is not a contender"), "revert"
        else:
            doc(holder)["reasons"].append("holder does not stand: no incumbent")
    if incumbent is not None and event is None:
        worse = b_over(incumbent)
        doc(incumbent)["b_over_holder"] = _bound_doc(worse)
        if worse.passes:
            if fallback is not None:
                incumbent, event = revert(incumbent, "shown worse than the best single model"), \
                    "revert"
            else:
                doc(incumbent)["reasons"].append(
                    "shown worse than the best single model: no incumbent")
                incumbent = None
    # v5.1: the fallback against the holder it backs
    if v51 and incumbent is not None and fallback is not None and event is None:
        fb_over = beats(fallback, incumbent, -UPGRADE_UNITS)
        doc(incumbent)["fallback_over_holder"] = _bound_doc(fb_over)
        if fb_over.passes:
            incumbent, event = revert(incumbent, "shown worse than its fallback"), "revert"
        elif fb_over.n >= n_min and over_b(incumbent).passes:
            doc(fallback)["reasons"].append("fallback dropped: the holder is proven")
            fallback = None
    start = incumbent

    # 2. upgrade: the holder's own coldkey, newer head, not shown worse
    if incumbent is not None and event is None:
        own = by_head[incumbent].coldkey
        succ = [c for c in pool if c.coldkey == own and c.head != incumbent
                and c.head != fallback and order(c) > order(by_head[incumbent])
                and (c.predecessor is None or c.predecessor == incumbent)]
        for c in sorted(succ, key=order, reverse=True)[:1]:
            # shown worse: the holder's bound over the successor passes the
            # upgrade margin's magnitude (+1/4); before N_MIN it never passes
            if on_trial(c.head):
                doc(c.head)["reasons"].append(f"upgrade refused: {trial_why}")
                continue
            worse = beats(incumbent, c.head, -UPGRADE_UNITS)
            if not v51:
                vb = over_b(c.head)
                doc(c.head).update({"holder_over_upgrade": _bound_doc(worse),
                                    "vs_baseline": _bound_doc(vb)})
                if worse.passes:
                    doc(c.head)["reasons"].append("upgrade refused: shown worse than the holder")
                elif not vb.passes:
                    doc(c.head)["reasons"].append(
                        "upgrade refused: does not beat the best single model")
                else:
                    doc(c.head)["reasons"].append(
                        "upgraded the holder (same coldkey, not shown worse)")
                    incumbent, event = c.head, "upgrade"
                continue
            bw = b_over(c.head)
            doc(c.head).update({"holder_over_upgrade": _bound_doc(worse),
                                "b_over_upgrade": _bound_doc(bw)})
            if c.head in reverted:
                doc(c.head)["reasons"].append("upgrade refused: the seat reverted from it")
            elif not c.live:
                doc(c.head)["reasons"].append("upgrade refused: not served this epoch")
            elif worse.passes:
                doc(c.head)["reasons"].append("upgrade refused: shown worse than the holder")
            elif bw.passes:
                doc(c.head)["reasons"].append(
                    "upgrade refused: shown worse than the best single model")
            else:
                doc(c.head)["reasons"].append(
                    "upgraded the holder (same coldkey, live, not shown worse)")
                if over_b(incumbent).passes:
                    fallback = incumbent
                incumbent, event = c.head, "upgrade"

    # 3. the walk, earliest first commit first
    before_walk = incumbent
    took = False
    for c in pool:
        if c.head == incumbent or (event == "upgrade" and c.head == start):
            continue
        if v51 and (c.head == fallback or c.head == holder):
            continue
        d = doc(c.head)
        vb = over_b(c.head)
        d["vs_baseline"] = _bound_doc(vb)
        if incumbent is not None:
            vs = beats(c.head, incumbent, TAKE_UNITS)
            d["vs_holder"] = _bound_doc(vs)
            d["vs_holder_head"] = incumbent
            if not vs.passes and v51 and fallback is not None:
                vf = beats(c.head, fallback, TAKE_UNITS)
                d["vs_fallback"] = _bound_doc(vf)
                if vf.passes:
                    vs = vf
            if not vs.passes:
                d["reasons"].append(f"does not beat {incumbent[:16]} by the margin")
                continue
        if not vb.passes:
            d["reasons"].append("does not beat the best single model")
            continue
        if on_trial(c.head):
            # examined and published above; the seat waits for the trial's end
            d["reasons"].append(f"would take the seat but is {trial_why}")
            continue
        d["reasons"].append("took the seat" if incumbent is not None else "filled the empty seat")
        incumbent, took = c.head, True
    if took:
        event = "fill" if before_walk is None else "take"
        fallback = None

    # 4. the new state: a replaced or demoted holder goes to the history; an
    # upgraded one does not (its successor keeps the place and the since), nor
    # does a head the seat reverted from (v5.1)
    if took and before_walk is not None:
        history = [before_walk] + history
    elif holder is not None and before_walk is None and holder not in reverted_now:
        history = [holder] + history
    seen_h: set[str] = set()
    history = [h for h in history if h != incumbent and h not in reverted_now
               and not (h in seen_h or seen_h.add(h))]
    if incumbent is None:
        since = None
    elif took:
        since = epoch
    history = tuple(history[:HISTORY_MAX])
    if fallback == incumbent:
        fallback = None
    if v51:
        seen_r: set[str] = set()
        reverted = tuple(h for h in [*reverted_now, *reverted]
                         if h != incumbent and not (h in seen_r or seen_r.add(h)))[:REVERTED_MAX]

    # 5. pay
    def paid(h: str | None) -> bool:
        c = by_head.get(h) if h is not None else None
        if c is None or not c.live or c.memo_refused or c.copy:
            return False
        ok = over_b(h)
        doc(h)["paid_vs_baseline"] = _bound_doc(ok)
        if ok.passes:
            return True
        if v51 and h == incumbent and fallback is not None and ok.n < n_min:
            fb = over_b(fallback)
            doc(h)["paid_through_fallback"] = _bound_doc(fb)
            return fb.passes
        return False

    payable = tuple(h for h in (incumbent, *history) if h is not None and paid(h))
    if event is None:
        event = "empty" if incumbent is None else "hold"
    if incumbent is not None and incumbent not in payable and event == "hold":
        event = "burn"
    evidence = {
        "epoch": epoch, "event": event, "holder_before": holder, "holder": incumbent,
        "holder_since": since, "history": list(history), "payable": list(payable),
        "order": [c.head for c in pool],
        "burned": incumbent not in payable,
        "constants": {"take_margin": str(TAKE_MARGIN), "upgrade_margin": str(UPGRADE_MARGIN),
                      "n_min": n_min, "n0": N0, "contenders_max": CONTENDERS_MAX},
        "heads": {h: heads_doc[h] for h in sorted(heads_doc)},
    }
    if v51:
        evidence["rules"] = "v5.1"
        evidence["fallback"] = fallback
        evidence["reverted"] = list(reverted)
    if rules.v52:
        evidence["rules"] = "v5.2"
        evidence["bar"] = bar

    # 6. the site evidence (v0.12.0, from v5.1.1's block): published, read by
    # no seat, pay or weight. What the product serves (site_leader) needs
    # every contender's bound over the holder as decided and over B*, and
    # the holder's over B*. Computed after everything above is decided.
    if rules.site:
        challengers = {}
        if incumbent is not None:
            for c in pool:
                if c.head != incumbent:
                    challengers[c.head] = {
                        "vs_holder": _bound_doc(beats(c.head, incumbent, TAKE_UNITS)),
                        "vs_baseline": _bound_doc(over_b(c.head))}
        evidence["site"] = {
            "holder": incumbent, "baseline": baseline,
            "holder_vs_baseline": None if incumbent is None else _bound_doc(over_b(incumbent)),
            "challengers": {h: challengers[h] for h in sorted(challengers)}}
    return SeatDecisionV5(epoch, event, incumbent, since, history, payable, evidence,
                          fallback if v51 else None, reverted if v51 else (),
                          bar if rules.v52 else None)


def _warmup(state: SeatStateV5, epoch: int, contenders: Sequence[Contender],
            rules: SeatRules, baseline: str | None) -> SeatDecisionV5:
    """v5.2 before the bar is first set: the seat state is kept as it is
    (holder, since, history, fallback, reverted), no head is compared,
    nobody is paid (every share burns), event "warmup". The site section
    (`rules.site`) names `baseline` and no bound, so the product serves the
    best single entry until a router is proven against the bar."""
    payable: tuple[str, ...] = ()
    evidence = {
        "epoch": epoch, "event": "warmup", "holder_before": state.holder,
        "holder": state.holder, "holder_since": state.holder_since,
        "history": list(state.history), "payable": [],
        "order": [c.head for c in select(contenders, state.holder, fallback=state.fallback,
                                         rules=rules)],
        "burned": True,
        "constants": {"take_margin": str(TAKE_MARGIN), "upgrade_margin": str(UPGRADE_MARGIN),
                      "n_min": int(N_MIN_V5_1 if rules.v51 else N_MIN), "n0": N0,
                      "contenders_max": CONTENDERS_MAX},
        "heads": {},
        "rules": "v5.2", "fallback": state.fallback, "reverted": list(state.reverted),
        "bar": None,
    }
    if rules.site:
        evidence["site"] = {"holder": state.holder, "baseline": baseline or None,
                            "holder_vs_baseline": None, "challengers": {}}
    return SeatDecisionV5(epoch, "warmup", state.holder, state.holder_since,
                          tuple(state.history), payable, evidence, state.fallback,
                          tuple(state.reverted), None)


def weights(decision: SeatDecisionV5, serving_uid: Mapping[str, int], *,
            burn_uid: int, empty_to_champion: bool = True) -> tuple[list[int], list[float]]:
    """The epoch's weights: 85/10/5 to the holder and history while payable
    (payout.seat_weights), scaled by PAID_FRACTION; every unpaid share, and
    the unpaid fraction, to `burn_uid`. `empty_to_champion` False (v5.2,
    from its block: v5_epoch.score_epoch passes `not rules.v52`): an empty or
    unpaid seat's share burns instead of going to the holder."""
    from fugal_subnet import payout

    return payout.seat_weights(decision.holder, decision.history, serving_uid,
                               frozenset(decision.payable), shares=SEAT_SHARES,
                               paid_fraction=float(PAID_FRACTION), burn_uid=burn_uid,
                               empty_to_champion=empty_to_champion)
