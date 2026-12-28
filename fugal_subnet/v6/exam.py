"""Protocol v6's exam (D10, D18, D20; section 6): which cells are labelled, by whom, within
what budget, and the paired items read from the votes.

INPUTS. The epoch's drawn rows, in draw order: coverage candidates first, then exam
candidates (`build_epoch`, within batch.release_sizes' bounds); the menu (in its order, with prices); the contenders: the
holder (if the seat is held), the challengers and the history heads (the two previous
holders), each a head hash with its owner's coldkey and its pick on every exam candidate
(head.picks); B* (an entry, or "" while there is none); and the ring, the epoch's verified
(hotkey, coldkey) pairs.

COSTS. A cell (question q, entry e) is priced as a pick is (D21), in nanodollars rounded up:
cost_nd(q, e) = ceil((in_tokens(q) * 1000 * price_in + out_mean * price_out) / 10^6); an exam
cell takes V = min(VOTES, coldkeys in the ring) calls, so it costs V * cost_nd. VOTES is 1
(D32): one call per cell, so a cell costs cost_nd.

BUDGET (per verified hotkey per epoch, nanodollars, split 85 / 15). The exam's total is
EXAM_BUDGET_ND_PER_HOTKEY x hotkeys; each hotkey votes within its own exam spend and the
exam's share of the max-calls ceiling. Coverage is bounded by the ring's TOTAL coverage
budget and its share of the ceiling, its cells spread so the hotkeys' spends stay level.

THE EXAM, question by question in draw order:

1. Cells. Over the contenders still active: when their picks and B* are all one entry, only
   B*'s cell; otherwise a cell for every distinct pick and for B*. (Every head is compared
   with B* on every question it is in; two heads only where their picks differ.)
2. Who pays. The holder's and B*'s cells are the field's. Every other cell's cost is split
   equally among the m active challengers and history heads that picked it. A payer is an
   owner coldkey that serves (a hotkey in the ring): each holds 1 / K of the exam total, K
   the number of serving owners of a challenger or history head, however many heads it has,
   and all of an owner's heads (history heads included) draw on it; an owner that serves no
   hotkey holds nothing. When an owner's running charge
   would pass its share on a question, its heads stop before that question; the others
   continue. A head's picks in the spec are its prefix up to its stop.
3. Votes. Each cell gets V hotkeys of distinct coldkeys (V = 1, D32), walking the sorted ring
   from a keyed offset, each under its exam spend and call ceiling; coldkeys that own no head
   active on the question first, then coldkeys whose heads did not pick the entry and that
   do not own the holder. A picker's coldkey and the holder's owner never vote on a cell of
   the question (D32: the one vote would be thrown away by the comparisons it decides, after
   being paid for); such a cell gets no vote. A challengers' cell that cannot get its votes
   stops the heads that picked it; a field cell that cannot ends the exam before that
   question. The exam also
   ends when no contender is active, or when the candidates run out. There is no question
   ceiling: the budget and the call ceiling bound it.

ITEMS. A cell's label and cost are its usable vote (an answered call, from the hotkey
assigned to the cell; D32: one per cell), unless that vote is from a coldkey in the
comparison: no operator's vote counts on a comparison it is in, so that comparison has no
item on that question (step 3 makes this rare: a voter owns no head active on the question
whenever the ring has one). The rule is written for any V: the medians of the usable votes
left, the lower median for the label and the upper for the cost when an even number is left
(an even split is not a confirmed right answer). Head X against head Y: on the questions both are in, x = u_X - u_Y
(items.item_of_cells), 0 where they picked the same entry; a question whose needed cell has
no usable vote gives no item. Head X against B*: the same on every question X is in.

Exact: integers and Fractions, keyed hashes, sorted orders; one canonical JSON spec, named by
sha256. Nothing on the v1-v5 path imports this module.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction

from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import items as I
from fugal_subnet.v6.head import EntryPrice

ROLE_HOLDER = "holder"
ROLE_CHALLENGER = "challenger"
ROLE_HISTORY = "history"
ROLES = (ROLE_HOLDER, ROLE_CHALLENGER, ROLE_HISTORY)
HISTORY_MAX = len(K.SEAT_SHARES) - 1
MAX_SPEC_BYTES = 64 * 1024 * 1024
DOMAIN = b"fugal-v6-exam"


def cost_nd(in_tokens: int, e: EntryPrice) -> int:
    """One call's priced cost in nanodollars, rounded up (module docstring, COSTS)."""
    if type(in_tokens) is not int or in_tokens < 0:
        raise ValueError(f"in_tokens must be a non-negative integer, got {in_tokens!r}")
    num = in_tokens * 1000 * e.price_in + e.out_mean * e.price_out
    return -(-num // 10**6)


def _rank(key: bytes, label: str) -> bytes:
    return hmac.new(bytes(key), DOMAIN + label.encode("utf-8"), hashlib.sha256).digest()


def _ring(ring: Iterable[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    out = tuple(sorted((str(h), str(c)) for h, c in ring))
    if len({h for h, _c in out}) != len(out):
        raise ValueError("a hotkey appears twice in the ring")
    return out


@dataclass(frozen=True)
class Contender:
    """One head in the exam."""

    head: str                       # the head's hash
    owner: str                      # its owner's coldkey
    role: str                       # holder | challenger | history
    picks: tuple[str, ...]          # its pick per exam candidate (menu entry ids)


@dataclass(frozen=True)
class ExamSpec:
    """One epoch's exam: what every node recomputes and the root commits in plan."""

    epoch: int
    questions: tuple[tuple[str, int], ...]              # (qid, in_tokens) examined, in order
    contenders: tuple[tuple[str, str, str], ...]        # (head, owner, role), by head
    picks: Mapping[str, tuple[str, ...]]                # head -> its prefix of picks
    bstar: str
    cells: tuple[tuple[str, str], ...]                  # (qid, entry), sorted
    cost: Mapping[tuple[str, str], int]                 # cell -> cost_nd of one call
    assignment: Mapping[tuple[str, str], tuple[str, ...]]
    coverage_questions: tuple[tuple[str, int], ...]
    coverage: tuple[tuple[str, str, str], ...]          # (qid, entry, hotkey), sorted
    coverage_cost: Mapping[tuple[str, str], int]
    ring: tuple[tuple[str, str], ...]
    votes: int

    @property
    def holder(self) -> str:
        for h, _o, r in self.contenders:
            if r == ROLE_HOLDER:
                return h
        return ""

    def owner(self, head: str) -> str:
        for h, o, _r in self.contenders:
            if h == head:
                return o
        raise KeyError(head)

    def role(self, head: str) -> str:
        for h, _o, r in self.contenders:
            if h == head:
                return r
        raise KeyError(head)

    def to_json(self) -> str:
        doc = {
            "epoch": int(self.epoch),
            "questions": [[q, int(n)] for q, n in self.questions],
            "contenders": [list(c) for c in self.contenders],
            "picks": {h: list(p) for h, p in sorted(self.picks.items())},
            "bstar": self.bstar,
            "cells": [[q, e, int(self.cost[(q, e)]), list(self.assignment[(q, e)])]
                      for q, e in self.cells],
            "coverage_questions": [[q, int(n)] for q, n in self.coverage_questions],
            "coverage": [[q, e, int(self.coverage_cost[(q, e)]), h]
                         for q, e, h in self.coverage],
            "ring": [list(r) for r in self.ring],
            "votes": int(self.votes),
        }
        return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    def spec_hash(self) -> str:
        return hashlib.sha256(self.to_json().encode("ascii")).hexdigest()

    @classmethod
    def from_json(cls, s: str) -> ExamSpec:
        if not isinstance(s, str) or len(s) > MAX_SPEC_BYTES:
            raise ValueError("not a v6 exam spec")
        d = json.loads(s)
        keys = {"epoch", "questions", "contenders", "picks", "bstar", "cells",
                "coverage_questions", "coverage", "ring", "votes"}
        if not isinstance(d, dict) or set(d) != keys:
            raise ValueError(f"a v6 exam spec has exactly the keys {sorted(keys)}")
        questions = tuple((str(q), int(n)) for q, n in d["questions"])
        contenders = tuple((str(h), str(o), str(r)) for h, o, r in d["contenders"])
        picks = {str(h): tuple(str(x) for x in p) for h, p in d["picks"].items()}
        if set(picks) != {h for h, _o, _r in contenders}:
            raise ValueError("the spec's picks are not its contenders'")
        for h, p in picks.items():
            if len(p) > len(questions):
                raise ValueError(f"head {h[:16]} has more picks than questions")
        if any(r not in ROLES for _h, _o, r in contenders):
            raise ValueError("unknown contender role")
        cells, cost, assignment = [], {}, {}
        for q, e, c, hks in d["cells"]:
            cells.append((str(q), str(e)))
            cost[(str(q), str(e))] = int(c)
            assignment[(str(q), str(e))] = tuple(str(h) for h in hks)
        coverage, coverage_cost = [], {}
        for q, e, c, h in d["coverage"]:
            coverage.append((str(q), str(e), str(h)))
            coverage_cost[(str(q), str(e))] = int(c)
        spec = cls(epoch=int(d["epoch"]), questions=questions, contenders=contenders,
                   picks=picks, bstar=str(d["bstar"]), cells=tuple(cells), cost=cost,
                   assignment=assignment,
                   coverage_questions=tuple((str(q), int(n)) for q, n in d["coverage_questions"]),
                   coverage=tuple(coverage), coverage_cost=coverage_cost,
                   ring=tuple((str(h), str(c)) for h, c in d["ring"]), votes=int(d["votes"]))
        if spec.to_json() != s:
            raise ValueError("the exam spec is not in its canonical form")
        return spec


# --- coverage --------------------------------------------------------------------------------


def place_coverage(key: bytes, candidates: Sequence[tuple[str, int]],
                   entries: Sequence[EntryPrice], ring: Sequence[tuple[str, str]], *,
                   budget_nd: int | None = None, calls_per_hotkey: int | None = None
                   ) -> tuple[tuple[tuple[str, int], ...], dict[tuple[str, str], str],
                              dict[tuple[str, str], int]]:
    """The coverage slice over `candidates` in order: a question whose cells (every entry,
    one call each) cost more than the ring's whole coverage budget can never fit and is
    skipped (used up, asked of no one); the others are taken until one does not fit the
    budget left or the hotkeys' coverage calls, which ends the slice. Each cell (dearest
    first, then id) goes to the hotkey with the least coverage spend so far (ties by a keyed
    order of the hotkeys). Returns (questions, {cell: hotkey}, {cell: cost_nd})."""
    taken, where, costs, _used, _ended = _place_coverage(
        key, candidates, entries, ring, budget_nd=budget_nd, calls_per_hotkey=calls_per_hotkey)
    return taken, where, costs


def _place_coverage(key: bytes, candidates: Sequence[tuple[str, int]],
                    entries: Sequence[EntryPrice], ring: Sequence[tuple[str, str]], *,
                    budget_nd: int | None = None, calls_per_hotkey: int | None = None):
    """`place_coverage`, and (how many candidates it used, skipped and the ending one
    included; whether a question ended the slice before the candidates ran out)."""
    hotkeys = [h for h, _c in ring]
    n_hk = len(hotkeys)
    budget = (K.COVERAGE_BUDGET_ND_PER_HOTKEY * n_hk) if budget_nd is None else int(budget_nd)
    cap = K.COVERAGE_MAX_CALLS_PER_HOTKEY if calls_per_hotkey is None else int(calls_per_hotkey)
    if not hotkeys or not entries or cap <= 0:
        return (), {}, {}, 0, False
    tie = {h: _rank(key, "cov-hk:" + h) for h in hotkeys}
    spend = dict.fromkeys(hotkeys, 0)
    calls = dict.fromkeys(hotkeys, 0)
    total = 0
    used = 0
    taken: list[tuple[str, int]] = []
    where: dict[tuple[str, str], str] = {}
    costs: dict[tuple[str, str], int] = {}
    for q, n in candidates:
        used += 1
        cs = sorted(((cost_nd(int(n), e), e.id) for e in entries), key=lambda x: (-x[0], x[1]))
        q_total = sum(c for c, _e in cs)
        if q_total > budget:
            continue                       # can never fit: skipped, the slice goes on
        if total + q_total > budget:
            return tuple(taken), where, costs, used, True
        trial_spend, trial_calls, got = dict(spend), dict(calls), {}
        for c, eid in cs:
            free = [h for h in hotkeys if trial_calls[h] < cap]
            if not free:
                got = None
                break
            h = min(free, key=lambda h: (trial_spend[h], tie[h]))
            trial_spend[h] += c
            trial_calls[h] += 1
            got[(q, eid)] = (h, c)
        if got is None:
            return tuple(taken), where, costs, used, True
        spend, calls = trial_spend, trial_calls
        total += q_total
        taken.append((q, int(n)))
        for cell, (h, c) in got.items():
            where[cell] = h
            costs[cell] = c
    return tuple(taken), where, costs, used, False


# --- the exam ----------------------------------------------------------------------------------


def needed_cells(picks: Iterable[str], bstar: str) -> set[str]:
    """The entries a question needs labelled (module docstring, step 1)."""
    ps = set(picks)
    if bstar:
        if ps <= {bstar}:
            return {bstar}
        return ps | {bstar}
    return ps if len(ps) >= 2 else set()


def _shares(contenders: Sequence[Contender], total: int, serving: frozenset[str]
            ) -> dict[str, Fraction]:
    """Each paying owner's share of the exam total (module docstring, step 2): one equal
    share per serving owner coldkey, none for an owner that serves no hotkey."""
    owners = {c.owner for c in contenders if c.role in (ROLE_CHALLENGER, ROLE_HISTORY)}
    paying = sorted(o for o in owners if o in serving)
    out = dict.fromkeys(owners, Fraction(0))
    for o in paying:
        out[o] = Fraction(total, len(paying))
    return out


def _check_contenders(contenders: Sequence[Contender], ids: set[str], n_q: int) -> None:
    heads = [c.head for c in contenders]
    if len(set(heads)) != len(heads):
        raise ValueError("a head appears twice among the contenders")
    if sum(1 for c in contenders if c.role == ROLE_HOLDER) > 1:
        raise ValueError("at most one holder")
    if sum(1 for c in contenders if c.role == ROLE_HISTORY) > HISTORY_MAX:
        raise ValueError(f"at most {HISTORY_MAX} history heads")
    for c in contenders:
        if c.role not in ROLES or not c.head or not c.owner:
            raise ValueError(f"contender {c.head[:16]}: a head, an owner and a role of {ROLES}")
        if len(c.picks) != n_q:
            raise ValueError(f"head {c.head[:16]} has {len(c.picks)} picks for {n_q} candidates")
        bad = {p for p in c.picks if p not in ids}
        if bad:
            raise ValueError(f"head {c.head[:16]} picks entries off the menu: {sorted(bad)[:3]}")


class _Ledger:
    """Each hotkey's exam calls and spend, with a trial copy for one question."""

    def __init__(self, hotkeys, spend_cap: int, call_cap: int):
        self.spend = dict.fromkeys(hotkeys, 0)
        self.calls = dict.fromkeys(hotkeys, 0)
        self.spend_cap, self.call_cap = spend_cap, call_cap

    def copy(self) -> _Ledger:
        out = _Ledger((), self.spend_cap, self.call_cap)
        out.spend, out.calls = dict(self.spend), dict(self.calls)
        return out

    def fits(self, hk: str, c: int) -> bool:
        return self.calls[hk] < self.call_cap and self.spend[hk] + c <= self.spend_cap

    def take(self, hk: str, c: int) -> None:
        self.calls[hk] += 1
        self.spend[hk] += c


def _voters(key: bytes, q: str, e: str, c: int, ring, votes: int, ledger: _Ledger,
            tiers: Sequence[frozenset[str]]) -> tuple[str, ...] | None:
    """V hotkeys of distinct coldkeys for cell (q, e), walking the ring from its keyed
    offset; tier by tier, a tier being the coldkeys to skip on that pass. None when the cell
    cannot get V."""
    n = len(ring)
    if n == 0 or votes <= 0:
        return None
    start = int.from_bytes(_rank(key, f"cell:{q}\x00{e}")[:8], "big") % n
    chosen: list[str] = []
    cks: set[str] = set()
    for skip in tiers:
        for i in range(n):
            if len(chosen) == votes:
                break
            hk, ck = ring[(start + i) % n]
            if ck in cks or ck in skip or hk in chosen or not ledger.fits(hk, c):
                continue
            chosen.append(hk)
            cks.add(ck)
        if len(chosen) == votes:
            break
    if len(chosen) < votes:
        return None
    for hk in chosen:
        ledger.take(hk, c)
    return tuple(sorted(chosen))


def build_spec(epoch: int, key: bytes, entries: Sequence[EntryPrice],
               candidates: Sequence[tuple[str, int]], contenders: Sequence[Contender],
               bstar: str, ring: Iterable[tuple[str, str]],
               coverage_candidates: Sequence[tuple[str, int]] = (), **caps) -> ExamSpec:
    """One epoch's exam spec (module docstring). `key` is the spec's key (the cutoff read's
    block hash); the caps (spend_cap_nd, calls_per_hotkey, coverage_budget_nd,
    coverage_calls_per_hotkey) default to the constants (tests pass others)."""
    return _build(epoch, key, entries, candidates, contenders, bstar, ring,
                  coverage_candidates, **caps)[0]


def _build(epoch: int, key: bytes, entries: Sequence[EntryPrice],
           candidates: Sequence[tuple[str, int]], contenders: Sequence[Contender],
           bstar: str, ring: Iterable[tuple[str, str]],
           coverage_candidates: Sequence[tuple[str, int]] = (), *,
           spend_cap_nd: int | None = None, calls_per_hotkey: int | None = None,
           coverage_budget_nd: int | None = None,
           coverage_calls_per_hotkey: int | None = None) -> tuple[ExamSpec, bool]:
    """`build_spec`, and whether the exam ENDED inside its candidates (on the question after
    its last: no contender left, or a field cell with no votes) rather than running out."""
    entries = list(entries)
    by_id = {e.id: e for e in entries}
    if len(by_id) != len(entries):
        raise ValueError("menu entry ids must be unique")
    bstar = str(bstar)
    if bstar and bstar not in by_id:
        raise ValueError(f"B* {bstar!r} is not on the menu")
    cands = [(str(q), int(n)) for q, n in candidates]
    covs = [(str(q), int(n)) for q, n in coverage_candidates]
    qids = [q for q, _n in cands] + [q for q, _n in covs]
    if len(set(qids)) != len(qids):
        raise ValueError("a question repeats among the candidates")
    ring_t = _ring(ring)
    hotkeys = [h for h, _c in ring_t]
    ck_of = dict(ring_t)
    votes = min(K.VOTES, len(set(ck_of.values())))
    spend_cap = K.EXAM_BUDGET_ND_PER_HOTKEY if spend_cap_nd is None else int(spend_cap_nd)
    call_cap = K.EXAM_MAX_CALLS_PER_HOTKEY if calls_per_hotkey is None else int(calls_per_hotkey)
    total = spend_cap * len(hotkeys)

    cov_q, cov_where, cov_cost = place_coverage(
        key, covs, entries, ring_t, budget_nd=coverage_budget_nd,
        calls_per_hotkey=coverage_calls_per_hotkey)

    # a head with no row for any menu entry has no pick on any question: not a contender
    contenders = [c for c in contenders if not c.picks or any(c.picks)]
    _check_contenders(contenders, set(by_id), len(cands))
    owner = {c.head: c.owner for c in contenders}
    pick = {c.head: c.picks for c in contenders}
    holder = next((c.head for c in contenders if c.role == ROLE_HOLDER), "")
    shares = _shares(contenders, total, frozenset(ck_of.values()))
    spent = dict.fromkeys(shares, Fraction(0))
    stop: dict[str, int] = {}
    ledger = _Ledger(hotkeys, spend_cap, call_cap)
    cells: dict[tuple[str, str], int] = {}
    assignment: dict[tuple[str, str], tuple[str, ...]] = {}
    taken = 0
    ended = False

    for i, (q, n) in enumerate(cands):
        if votes <= 0:
            ended = True
            break
        while True:
            act = [h for h in sorted(pick) if h not in stop]
            if not act:
                ended = True
                break
            field_e = {bstar} if bstar else set()
            if holder in act:
                field_e.add(pick[holder][i])
            need = needed_cells((pick[h][i] for h in act), bstar)
            unit = {e: cost_nd(n, by_id[e]) for e in need}
            charge: dict[str, Fraction] = {}
            pickers: dict[str, list[str]] = {}
            for e in need - field_e:
                ps = [h for h in act if h != holder and pick[h][i] == e]
                pickers[e] = ps
                for h in ps:
                    charge[owner[h]] = (charge.get(owner[h], Fraction(0))
                                        + Fraction(votes * unit[e], len(ps)))
            over = sorted(o for o, c in charge.items() if spent[o] + c > shares[o])
            if over:
                for h in act:
                    if h != holder and owner[h] in over:
                        stop[h] = i
                continue
            trial = ledger.copy()
            active_cks = frozenset(owner[h] for h in act)
            holder_ck = frozenset({owner[holder]}) if holder in act else frozenset()
            got: dict[tuple[str, str], tuple[str, ...]] = {}
            failed_e = None
            for e in sorted(need):
                picked_cks = frozenset(owner[h] for h in act if pick[h][i] == e)
                # D32: never a picker of the entry, never the holder's owner; a cell no other
                # coldkey can vote on gets no vote (rather than a paid vote thrown away)
                tiers = (active_cks, picked_cks | holder_ck)
                v = _voters(key, q, e, unit[e], ring_t, votes, trial, tiers)
                if v is None:
                    failed_e = e
                    break
                got[(q, e)] = v
            if failed_e is not None:
                if failed_e in field_e:
                    ended = True
                    break
                for h in pickers[failed_e]:
                    stop[h] = i
                continue
            ledger = trial
            for o, c in charge.items():
                spent[o] += c
            for cell, v in got.items():
                assignment[cell] = v
                cells[cell] = unit[cell[1]]
            taken = i + 1
            break
        if ended:
            break

    questions = tuple(cands[:taken])
    picks_out = {h: tuple(pick[h][:min(stop.get(h, taken), taken)]) for h in pick}
    return ExamSpec(
        epoch=int(epoch), questions=questions,
        contenders=tuple(sorted((c.head, c.owner, c.role) for c in contenders)),
        picks=picks_out, bstar=bstar, cells=tuple(sorted(cells)), cost=dict(cells),
        assignment=assignment, coverage_questions=cov_q,
        coverage=tuple(sorted((q, e, h) for (q, e), h in cov_where.items())),
        coverage_cost=cov_cost, ring=ring_t, votes=votes), ended


@dataclass(frozen=True)
class EpochExam:
    """An epoch's spec over its drawn rows, and how many of those rows it uses."""

    spec: ExamSpec
    needed: int          # rows of the draw the epoch uses: what the root releases
    starved: bool        # it ran out of rows before its end or its bounds


def build_epoch(epoch: int, key: bytes, entries: Sequence[EntryPrice],
                rows: Sequence[tuple[str, int]], contenders: Sequence[Contender],
                bstar: str, ring: Iterable[tuple[str, str]], **caps) -> EpochExam:
    """The epoch's exam over `rows`, the epoch's draw in order ((qid, in_tokens);
    batch.draw), with every contender's picks aligned with `rows`.

    The rows are used in draw order: coverage takes rows from the front, at most
    batch.release_sizes' coverage bound, skipping any that alone exceeds the whole coverage
    budget, until one does not fit (that row, and every skipped one, is used up and asked of
    no one); the exam's candidates follow, at most the exam bound, until the exam
    ends. The epoch uses the rows through the one that ended the exam (it decided the end,
    so every node must see it), or through the bound. The root draws batch.draw_size rows,
    builds this, and releases rows[:needed]; a follower builds it on the released rows and
    accepts them only when `release_ok` (nothing withheld, nothing extra)."""
    from fugal_subnet.v6.batch import release_sizes

    rows = [(str(q), int(n)) for q, n in rows]
    ring_t = _ring(ring)
    entries = list(entries)
    cov_max, exam_max = release_sizes(len(ring_t), len(entries))
    covs = rows[:cov_max]
    _q, _w, _c, used, cov_ended = _place_coverage(
        key, covs, entries, ring_t, budget_nd=caps.get("coverage_budget_nd"),
        calls_per_hotkey=caps.get("coverage_calls_per_hotkey"))
    if cov_ended:
        start = used                       # through the row that ended the slice
    elif len(covs) == cov_max:
        start = cov_max
    else:
        start = len(rows)
    for c in contenders:
        if len(c.picks) != len(rows):
            raise ValueError(f"head {c.head[:16]} has {len(c.picks)} picks for {len(rows)} rows")
    cands = rows[start:start + exam_max]
    sliced = [replace(c, picks=tuple(c.picks[start:start + len(cands)])) for c in contenders]
    spec, ended = _build(epoch, key, entries, cands, sliced, bstar, ring_t,
                         rows[:used], **caps)
    if ended:
        return EpochExam(spec, start + len(spec.questions) + 1, False)
    if (start < len(rows) or exam_max == 0) and len(cands) == exam_max:
        # the exam's bound reached (an empty ring or menu draws nothing: nothing withheld)
        return EpochExam(spec, start + exam_max, False)
    return EpochExam(spec, len(rows), True)


def release_ok(epoch_exam: EpochExam, released: int, available: int) -> str | None:
    """Why a release of `released` rows is not exactly what the epoch uses, or None.
    `available` is how many rows of the batch were unused before this epoch: a release may
    run short of the procedure's end only when it holds every one of them."""
    if epoch_exam.starved and released < available:
        return f"the release stops at {released} rows before the exam's end (rows withheld)"
    if epoch_exam.needed != released:
        return f"the epoch uses {epoch_exam.needed} rows, the release holds {released}"
    return None


def assigned_cells(spec: ExamSpec, hotkey: str) -> tuple[list[tuple[str, str]],
                                                         list[tuple[str, str]]]:
    """(exam cells, coverage cells) this hotkey's TD labels this epoch, each sorted."""
    hk = str(hotkey)
    exam = [c for c in spec.cells if hk in spec.assignment.get(c, ())]
    cov = sorted((q, e) for q, e, h in spec.coverage if h == hk)
    return exam, cov


def holder_pick_counts(specs: Iterable[ExamSpec]) -> dict[str, int]:
    """{entry: how many exam picks the holder of each spec made of it}, summed over `specs`
    (the caller passes the trailing DISPLACE_WINDOW_EPOCHS): what displacement ranks by."""
    out: dict[str, int] = {}
    for s in specs:
        h = s.holder
        for e in s.picks.get(h, ()) if h else ():
            out[e] = out.get(e, 0) + 1
    return out


# --- votes and items -----------------------------------------------------------------------


@dataclass(frozen=True)
class Vote:
    """One labelled call from one verified proof (exam or coverage)."""

    epoch: int
    qid: str
    entry: str
    hotkey: str
    coldkey: str
    y: int                       # 0 or Y_SCALE: the grader's verdict (items.label_units)
    cost_nd: int                 # list prices x attested tokens, nanodollars
    completion_tokens: int = 0
    failed: bool = False         # no answer to grade (an error or refusal)


def index_votes(spec: ExamSpec, votes: Iterable[Vote]) -> dict[tuple[str, str], list[Vote]]:
    """{exam cell: its usable votes}: answered, of the spec's epoch, from a hotkey assigned
    to the cell; a hotkey with two votes on one cell has neither."""
    seen: dict[tuple[str, str, str], list[Vote]] = {}
    for v in votes:
        if int(v.epoch) != spec.epoch:
            continue
        cell = (str(v.qid), str(v.entry))
        if str(v.hotkey) not in spec.assignment.get(cell, ()):
            continue
        seen.setdefault(cell + (str(v.hotkey),), []).append(v)
    out: dict[tuple[str, str], list[Vote]] = {}
    ck_of = dict(spec.ring)
    for k, vs in sorted(seen.items()):
        if len(vs) != 1 or vs[0].failed or ck_of.get(k[2]) != str(vs[0].coldkey):
            continue
        out.setdefault(k[:2], []).append(vs[0])
    return out


def cell_label(votes: Sequence[Vote], exclude: frozenset[str]) -> tuple[int, int] | None:
    """(label, cost) of a cell's usable votes less those of `exclude` coldkeys, or None
    (module docstring, ITEMS)."""
    use = [v for v in votes if str(v.coldkey) not in exclude]
    if not use:
        return None
    for v in use:
        if type(v.y) is not int or v.y not in (0, K.Y_SCALE):
            raise ValueError(f"a vote's label is 0 or {K.Y_SCALE}, got {v.y!r}")
        if type(v.cost_nd) is not int or v.cost_nd < 0:
            raise ValueError(f"a vote's cost is a non-negative integer, got {v.cost_nd!r}")
    ys = sorted(v.y for v in use)
    cs = sorted(v.cost_nd for v in use)
    n = len(use)
    if n % 2:
        return ys[n // 2], cs[n // 2]
    return ys[n // 2 - 1], cs[n // 2]


def pair_items(spec: ExamSpec, votes, x: str, y: str, *,
               index: Mapping | None = None) -> list[int]:
    """Head X's items against head Y on the questions both are in (module docstring)."""
    idx = index_votes(spec, votes) if index is None else index
    excl = frozenset({spec.owner(x), spec.owner(y)})
    px, py = spec.picks[x], spec.picks[y]
    out = []
    for i in range(min(len(px), len(py))):
        q = spec.questions[i][0]
        if px[i] == py[i]:
            out.append(0)
            continue
        lx = cell_label(idx.get((q, px[i]), ()), excl)
        ly = cell_label(idx.get((q, py[i]), ()), excl)
        if lx is None or ly is None:
            continue
        out.append(I.item_of_cells(lx[0], lx[1], ly[0], ly[1]))
    return out


def bstar_items(spec: ExamSpec, votes, x: str, *, index: Mapping | None = None) -> list[int]:
    """Head X's items against B* on every question X is in ([] with no B*)."""
    if not spec.bstar:
        return []
    idx = index_votes(spec, votes) if index is None else index
    excl = frozenset({spec.owner(x)})
    out = []
    for i, e in enumerate(spec.picks[x]):
        q = spec.questions[i][0]
        if e == spec.bstar:
            out.append(0)
            continue
        lx = cell_label(idx.get((q, e), ()), excl)
        lb = cell_label(idx.get((q, spec.bstar), ()), excl)
        if lx is None or lb is None:
            continue
        out.append(I.item_of_cells(lx[0], lx[1], lb[0], lb[1]))
    return out


def coverage_labels(spec: ExamSpec, votes: Iterable[Vote]) -> dict[tuple[str, str], tuple[int, int]]:
    """{coverage cell: (label, cost)} from its one assigned hotkey's answered vote (B*'s
    reading, D20; the public dataset's unbiased rows, D28)."""
    where = {(q, e): h for q, e, h in spec.coverage}
    ck_of = dict(spec.ring)
    seen: dict[tuple[str, str], list[Vote]] = {}
    for v in votes:
        cell = (str(v.qid), str(v.entry))
        if int(v.epoch) == spec.epoch and where.get(cell) == str(v.hotkey) \
                and ck_of.get(str(v.hotkey)) == str(v.coldkey):
            seen.setdefault(cell, []).append(v)
    out = {}
    for cell, vs in sorted(seen.items()):
        if len(vs) == 1 and not vs[0].failed:
            lab = cell_label(vs, frozenset())
            if lab is not None:
                out[cell] = lab
    return out
