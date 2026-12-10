"""Protocol v5: one epoch's exam and the paired items read from it (I1, I3, I4, I8).

A v5 head is judged on the value of its real picks on questions drawn after it
was committed, against the holder and the best single entry (B*) on the same
questions (arena_score). To judge a router only the outcomes of the entries it
picks are needed, so the subnet labels exactly those cells, and only where a
comparison needs them:

1. **Questions.** `draw_exam` draws candidate questions by the epoch nonce
   on the exam mix (each dataset's quota by largest remainder of its weight,
   each dataset's questions ranked by HMAC(nonce, question id), the draw put
   in the same keyed order). The caller passes only the pool's unpublished
   reserve (v5_epoch.next_spec: no exam question's labels are public when it
   is drawn), and an item counts only on a question whose labels were not
   public before either compared head was committed (`eligible`, built by
   v5_epoch.eligible_after: the memorisation rule).
2. **Picks.** `exam_picks`: each contender's pick per question, by the v4
   pick function with the head's OWN lam (in (0, HEAD_LAM_MAX_V5]).
3. **Cells.** `build_spec` walks the candidates in order. A question needs a
   cell for each distinct pick when the contenders' picks differ, and on the
   first EXAM_BASELINE_QUESTIONS_V5 questions also B*'s cell (plus the
   contenders' cells) when any pick differs from B*'s. A question where
   every pick is equal needs no call and still counts (its items are 0).
   Questions are added while cells x votes fits the epoch's budget
   (EXAM_CALLS_PER_HOTKEY_V5 x the ring's hotkeys), at most EXAM_QUESTIONS_V5.
4. **Votes.** Each cell is assigned EXAM_VOTES_V5 hotkeys of distinct
   coldkeys, walking the sorted ring from an HMAC(nonce, cell) offset and
   skipping a hotkey already at its budget. The TD labels only the cells
   assigned to it (I8: `assigned_cells`).
5. **Items.** `comparison_items` / `baseline_items`: per question, the
   paired item of arena_score from the cells' pooled votes. Votes of BOTH
   compared operators never count (I4: no operator judges a comparison it is
   in, and a third party alone cannot move a cell it holds one vote of).
   A vote counts only from a hotkey assigned to that cell. Failed calls are
   dropped; a cell whose usable votes are all failures, from at least
   FAILED_CELL_MIN_VOTERS coldkeys, is a wrong answer at no cost (as
   RouterArena scores a row that never returns); a cell with no usable vote
   loses the question for that comparison only.

PROTOCOL v5.1 (from config.v5_1_block; v5_rules), keyed on the exam's epoch:

- **Sizing by referees** (`build_spec(..., v51=True)`): a question is added
  only while every cell of the exam so far, its own included, still gets
  EXAM_VOTES_V5 referees of distinct coldkeys within each hotkey's budget
  (the assignment is run on the cells as they grow). Hotkeys that share a
  coldkey count once per cell, so the exam is sized by operators, not by
  hotkeys, and never holds a cell that is short of referees.
- **Referees off their own picks, as a preference** (`_assign(...,
  pickers=...)`): a cell is filled first from coldkeys whose own contender
  did not pick that entry on that question, then, if still short, from
  those that did (I4 already keeps a picker's vote out of its own
  comparisons, so a few coldkeys never collapse the exam). The owners come
  from the head book (v5_epoch.HeadFacts), not from the spec: its canonical
  JSON is v5's.
- **All-failed cells** (`_cell_label(..., assigned=...)`): a cell is a wrong
  answer at no cost only when EVERY assigned referee left after the
  comparison's exclusion returned a failed call, at least
  FAILED_CELL_MIN_VOTERS of them; a referee that sent no vote does not make
  it one (it gives the comparison no item on that question).

PROTOCOL v5.2 (from the v5.2 block; v5_rules), keyed on the vote's epoch:

- **Only a timeout is a vote on the model.** A failed call that did not run
  to its deadline (call_outcome.timed_out) is no vote at all
  (v5_epoch.votes_from_proof), so a failed vote of a v5.2 epoch is a
  timed-out call.
- **Corroboration** (`timeouts_that_count`, `drop_lone_timeouts`). A
  timed-out vote counts against the model only when at least half of the
  coldkeys with a vote on that entry in that epoch (answered or timed out,
  exam and coverage votes together) timed out on it: 2 t >= n, so with 1
  caller its timeout counts, with 2 callers one timeout counts, with 3
  callers two are needed. Otherwise the timed-out vote is dropped: neither a
  wrong answer nor a cost. In a cell this is the referee-with-no-vote case
  of v5.1's all-failed rule (`_cell_label`): the cell is a wrong answer only
  when every remaining referee timed out and the timeouts count.
- **Today's bar** (`baseline_items(only_baseline=...)`): items against B*
  only on specs whose baseline is the seat's bar.

DETERMINISM. Keyed hashes, sorted orders, integers and Fractions only; the
spec has one canonical JSON form and `spec_hash` is its sha256.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

from fugal_subnet import arena_score, config

EXAM_QUESTIONS = int(config.EXAM_QUESTIONS_V5)
EXAM_BASELINE_QUESTIONS = int(config.EXAM_BASELINE_QUESTIONS_V5)
EXAM_VOTES = int(config.EXAM_VOTES_V5)
EXAM_CALLS_PER_HOTKEY = int(config.EXAM_CALLS_PER_HOTKEY_V5)
HEAD_LAM_MAX = int(config.HEAD_LAM_MAX_V5)
Y_SCALE = int(config.Y_SCALE_V5)
# A cell whose usable votes all failed counts as a wrong answer only when at
# least this many coldkeys failed it (one failure alone could be the voter's).
FAILED_CELL_MIN_VOTERS = 2

_NO_PICK = ""


# --- questions -----------------------------------------------------------------------------


def exam_nonce(nonce: bytes) -> bytes:
    """The exam's domain-separated nonce."""
    return hashlib.sha256(bytes(nonce) + b":exam-v5").digest()


def _rank(key: bytes, label: str) -> bytes:
    return hmac.new(key, label.encode("utf-8"), hashlib.sha256).digest()


def draw_exam(nonce: bytes, by_dataset: Mapping[str, Sequence[str]],
              weights_ppm: Mapping[str, int], n: int) -> list[str]:
    """`n` candidate question ids on the exam mix, in keyed order.

    Each dataset with a positive weight and questions gets floor(n w / W) by
    largest remainder (ties by name), capped at what it has; its questions
    are the lowest HMAC(exam nonce, "q:" + id). The result is ordered by the
    same keyed digest, so datasets interleave. A dataset short of its quota
    leaves the draw short (no refill)."""
    if type(n) is not int or n < 0:
        raise ValueError(f"n must be a non-negative int, got {n!r}")
    key = exam_nonce(nonce)
    live = sorted(d for d, w in weights_ppm.items()
                  if int(w) > 0 and len(by_dataset.get(d, ())) > 0)
    total = sum(int(weights_ppm[d]) for d in live)
    if not live or n == 0:
        return []
    quota = {d: n * int(weights_ppm[d]) // total for d in live}
    rest = n - sum(quota.values())
    order = sorted(live, key=lambda d: (-(n * int(weights_ppm[d]) % total), d))
    for d in order[:rest]:
        quota[d] += 1
    chosen: list[tuple[bytes, str]] = []
    for d in live:
        ids = sorted(set(str(q) for q in by_dataset[d]))
        ranked = sorted(((_rank(key, "q:" + q), q) for q in ids))
        chosen.extend(ranked[:quota[d]])
    return [q for _, q in sorted(chosen)]


def _largest_remainder(n: int, weights: Mapping[str, int]) -> dict[str, int]:
    """n split over `weights` (positive ints) by largest remainder, ties by name."""
    total = sum(int(w) for w in weights.values())
    quota = {d: n * int(w) // total for d, w in weights.items()}
    rest = n - sum(quota.values())
    for d in sorted(weights, key=lambda d: (-(n * int(weights[d]) % total), d))[:rest]:
        quota[d] += 1
    return quota


def _fill(n: int, weights: Mapping[str, int], have: Mapping[str, int]) -> dict[str, int]:
    """n split over the keys of `weights` (positive ints) by largest remainder, each capped
    at `have[key]`; what a capped key cannot take is split again, the same way, over the
    keys that still have room, until n is placed or every key is full. Integers only, keys
    in sorted order: the same on every node."""
    taken = {k: 0 for k in weights if have.get(k, 0) > 0}
    left = int(n)
    while left > 0:
        open_ = {k: int(weights[k]) for k in taken if taken[k] < have[k]}
        if not open_:
            break
        share = _largest_remainder(left, open_)
        moved = 0
        for k in sorted(open_):
            take = min(share[k], have[k] - taken[k])
            taken[k] += take
            moved += take
        left -= moved
        if moved == 0:
            break
    return taken


# v0.15.0 (v5.4): the exam order's span (prime, about a spec's size, so no share's period
# locks onto it). Epoch k of the v5.4 era starts its order at slot
# k * ORDER_SPAN_V5_4 of every family's endless slot sequence, so the rounding of small
# shares carries from epoch to epoch as a function of the epoch index alone.
ORDER_SPAN_V5_4 = 97
_PPM = 1_000_000


def _first_slot(weight: int, start: int) -> int:
    """The first slot j of a stream of weight `weight` ppm whose position (2j + 1) / (2 w)
    x 1e6 is at or after `start` (integer arithmetic)."""
    num = 2 * int(weight) * int(start) - _PPM
    return 0 if num <= 0 else -(-num // (2 * _PPM))


def _merge(streams: Mapping[str, tuple[int, int, int]]) -> list[str]:
    """The keys of `streams` ({key: (weight ppm, first slot, how many)}) in slot order: the
    j-th slot of a stream of weight w sits at (2j + 1) / (2w) (Webster's divisors), ties by
    key. Exact: positions compare as Fractions."""
    from fractions import Fraction

    order = []
    for key, (w, j0, k) in streams.items():
        order.extend((Fraction(2 * (j0 + i) + 1, 2 * int(w)), key) for i in range(int(k)))
    order.sort()
    return [key for _pos, key in order]


def draw_exam_v54(nonce: bytes, by_dataset: Mapping[str, Sequence[str]],
                  weights_ppm: Mapping[str, int], n: int,
                  sub_weights: Mapping[str, Mapping[str, int]],
                  source_of: Mapping[str, str], *, era_epoch: int = 0,
                  reusable: Mapping[str, Sequence[str]] | None = None) -> list[str]:
    """Protocol v5.4's exam: `n` candidate ids in EXAM ORDER, an order in which every
    prefix holds the family mix.

    Why an order and not a set: the spec examines a prefix of the candidates whose length
    the referee budget decides (build_spec: it stops at the first question whose cells no
    longer fit EXAM_CALLS_PER_HOTKEY x hotkeys calls), and that length depends on the
    contenders' picks, so it is not known when the candidates are drawn. The family shares
    must hold on that prefix, whatever its length. The rule, from first principles:
    - every family is an endless stream of slots, its j-th slot at position
      (2j + 1) / (2 w) x 1e6 (w its ppm weight: Webster's divisor sequence), so any prefix
      of the merged streams gives each family its share of the prefix to within one
      question;
    - epoch `era_epoch` (its index since the v5.4 block's first epoch) starts every stream
      at the first slot at or after position era_epoch x ORDER_SPAN_V5_4, so a family whose
      share is under one question an exam gets its slot in the epochs its position falls
      in: over a long run every family's count is its weight times the questions examined,
      to within one question; no state but the epoch index (a re-anchored follower draws
      the same);
    - the family mix always holds (owner, 2026-12-10, above never-reuse): a source's
      unpublished questions come first; when they run out its stream continues with its
      already-published questions (`reusable`: every exam-part question of the family,
      by source; less the unpublished ones and any in `by_dataset`'s exclusions the
      caller already removed), ordered by HMAC(exam nonce, "r:" + id), so the reused
      ones change every epoch with no per-question history; no question twice in one
      order. Only a source with no question at all has no stream (its share passes to
      the family's other sources by sub-weight), and only a family with none passes its
      share to the other families in proportion. The reserve alarm warns weeks before a
      source goes to reuse, and the validator logs every reused question;
    - inside a family the same with its sources by `sub_weights` (source streams start at
      the family's first slot); a family not in `sub_weights` is one stream;
    - inside a source, its questions by HMAC(exam nonce, "q:" + id), unpublished only (the
      caller's reserve).
    Integers and Fractions only, keys sorted: the same on every node and platform."""
    if type(n) is not int or n < 0:
        raise ValueError(f"n must be a non-negative int, got {n!r}")
    key = exam_nonce(nonce)
    start = int(era_epoch) * ORDER_SPAN_V5_4
    reuse = reusable or {}
    fams = {d: int(w) for d, w in sorted(weights_ppm.items())
            if int(w) > 0 and (len(by_dataset.get(d, ())) > 0 or len(reuse.get(d, ())) > 0)}
    if not fams or n == 0:
        return []
    queues: dict[str, list[str]] = {}
    for d in fams:
        fresh = set(str(x) for x in by_dataset.get(d, ()))
        ranked = [q for _r, q in sorted((_rank(key, "q:" + q), q) for q in sorted(fresh))]
        # per source: fresh first, then (reuse) its published questions, epoch-keyed
        again = [q for _r, q in sorted((_rank(key, "r:" + q), q)
                                       for q in sorted(set(str(x) for x in reuse.get(d, ()))
                                                       - fresh))]
        subs = {s: int(w) for s, w in (sub_weights.get(d) or {}).items() if int(w) > 0}
        j0 = _first_slot(fams[d], start)
        if not subs:
            queues[d] = ranked + again
            continue
        by_src: dict[str, list[str]] = {}
        for q in ranked + again:
            src = str(source_of.get(q, d))
            if src in subs:
                by_src.setdefault(src, []).append(q)
        streams = {s: (subs[s], _first_slot(subs[s], j0), min(len(qs), n))
                   for s, qs in by_src.items()}
        pos = dict.fromkeys(by_src, 0)
        out = []
        for s in _merge(streams):
            out.append(by_src[s][pos[s]])
            pos[s] += 1
        queues[d] = out
    total = sum(len(v) for v in queues.values())
    streams = {d: (fams[d], _first_slot(fams[d], start), min(len(queues[d]), n))
               for d in queues}
    pos = dict.fromkeys(queues, 0)
    order = []
    for d in _merge(streams):
        if len(order) >= min(n, total):
            break
        order.append(queues[d][pos[d]])
        pos[d] += 1
    return order


# --- picks ---------------------------------------------------------------------------------


def head_lam(head) -> Fraction:
    """A v5 head's own lam (the price its picks weigh cost at), exact: the
    head file's `lam` as stored (float64), converted with Fraction(float) so
    every validator and the product get the same rational (0.1 is the
    float's exact value, not 1/10); finite, in (0, HEAD_LAM_MAX_V5]."""
    z = getattr(head, "success", None) or {}
    if "lam" not in z:
        raise ValueError("a v5 head carries its lam")
    raw = z["lam"]
    try:
        value = float(raw)
        lam = Fraction(value)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"the head's lam is not a finite number: {raw!r}") from e
    if not 0 < lam <= HEAD_LAM_MAX:
        raise ValueError(f"the head's lam must be in (0, {HEAD_LAM_MAX}], got {value!r}")
    return lam


def exam_picks(head, state, hidden, *, exclude: frozenset = frozenset()) -> tuple[str, ...]:
    """A head's pick per question (row of `hidden`) on the epoch's menu, by
    the v4 pick function at the head's own lam; "" where it has no pick.
    Priced per ENTRY only (menu_state.pick_costs, no question category), so
    the product, which never knows a query's category, reproduces it."""
    from fugal_subnet.head_odds import picks_and_odds_v4

    out = picks_and_odds_v4(head, state, hidden, lam=head_lam(head), exclude=exclude)
    return tuple(_NO_PICK if p is None else str(p) for p in out.picks)


# --- the spec ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ExamSpec:
    """One epoch's exam: what every validator recomputes and the root publishes."""

    epoch: int
    questions: tuple[str, ...]
    picks: Mapping[str, tuple[str, ...]]
    baseline: str
    baseline_questions: tuple[str, ...]
    cells: tuple[tuple[str, str], ...]
    ring: tuple[tuple[str, str], ...]
    assignment: Mapping[tuple[str, str], tuple[str, ...]] = field(default_factory=dict)
    # v5.1 (the exam remix, task_profile.ARENA_V5_1): {question: the option order it is
    # asked in (arena_sets.remix_perm)} and the sha256 of the epoch embeddings artifact the
    # picks were made on (epoch_embeddings). Both absent from a v5 spec's JSON ("" / {}).
    remix: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    emb: str = ""
    # v5.1: the epoch's dense coverage, ((question, entry, hotkey), ...) sorted
    # (dense_coverage.build); None before v5.1, and then absent from the JSON,
    # so a v5 spec is v5's byte for byte.
    coverage: tuple[tuple[str, str, str], ...] | None = None

    def to_json(self) -> str:
        doc = {
            "epoch": int(self.epoch),
            "questions": list(self.questions),
            "picks": {h: list(p) for h, p in sorted(self.picks.items())},
            "baseline": self.baseline,
            "baseline_questions": list(self.baseline_questions),
            "cells": [list(c) for c in self.cells],
            "ring": [list(r) for r in self.ring],
            "assignment": [[q, e, list(self.assignment[(q, e)])] for q, e in self.cells],
        }
        if self.emb:
            doc["emb"] = self.emb
            doc["remix"] = [[q, [int(i) for i in self.remix[q]]] for q in sorted(self.remix)]
        if self.coverage is not None:
            doc["coverage"] = [list(c) for c in self.coverage]
        return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    def spec_hash(self) -> str:
        return hashlib.sha256(self.to_json().encode("ascii")).hexdigest()

    @classmethod
    def from_json(cls, s: str) -> ExamSpec:
        d = json.loads(s)
        if not isinstance(d, dict):
            raise ValueError("an exam spec is a JSON object")
        questions = tuple(str(q) for q in d["questions"])
        picks = {str(h): tuple(str(x) for x in p) for h, p in d["picks"].items()}
        for h, p in picks.items():
            if len(p) != len(questions):
                raise ValueError(f"head {h[:16]} has {len(p)} picks for {len(questions)} questions")
        cells = tuple((str(q), str(e)) for q, e in d["cells"])
        assignment = {(str(q), str(e)): tuple(str(h) for h in hks)
                      for q, e, hks in d["assignment"]}
        if set(assignment) != set(cells):
            raise ValueError("the spec's assignment does not cover exactly its cells")
        emb, remix = "", {}
        if "emb" in d or "remix" in d:
            emb = d.get("emb")
            if not isinstance(emb, str) or len(emb) != 64 or any(
                    c not in "0123456789abcdef" for c in emb):
                raise ValueError("a v5.1 spec names its embeddings artifact by sha256")
            remix = {str(q): tuple(int(i) for i in p) for q, p in d.get("remix", [])}
            qset = set(questions)
            for q, p in remix.items():
                if q not in qset or len(p) < 2 or sorted(p) != list(range(len(p))):
                    raise ValueError(f"the spec's remix of {q[:24]} is not an order of an "
                                     "exam question's options")
        coverage = None
        if "coverage" in d:
            coverage = tuple((str(q), str(e), str(h)) for q, e, h in d["coverage"])
            ring_hks = {str(h) for h, _c in d["ring"]}
            if len({(q, e) for q, e, _h in coverage}) != len(coverage):
                raise ValueError("the spec's dense coverage names a cell twice")
            if any(h not in ring_hks for _q, _e, h in coverage):
                raise ValueError("the spec's dense coverage names a hotkey outside its ring")
        spec = cls(epoch=int(d["epoch"]), questions=questions, picks=picks,
                   baseline=str(d["baseline"]),
                   baseline_questions=tuple(str(q) for q in d["baseline_questions"]),
                   cells=cells, ring=tuple((str(h), str(c)) for h, c in d["ring"]),
                   assignment=assignment, remix=remix, emb=emb, coverage=coverage)
        if spec.to_json() != s:
            raise ValueError("the exam spec is not in its canonical form")
        return spec


def _cells_for(values: Sequence[str], baseline: str, on_baseline: bool) -> set[str]:
    distinct = set(values)
    out: set[str] = set()
    if len(distinct) >= 2:
        out |= distinct
    if on_baseline and baseline and any(v != baseline for v in values):
        out |= distinct | {baseline}
    out.discard(_NO_PICK)
    return out


def _ring(ring: Iterable[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    out = tuple(sorted((str(h), str(c)) for h, c in ring))
    hks = [h for h, _ in out]
    if len(set(hks)) != len(hks):
        raise ValueError("a hotkey appears twice in the ring")
    return out


def _assign(nonce: bytes, cells: Sequence[tuple[str, str]],
            ring: Sequence[tuple[str, str]], votes: int, *,
            pickers: Mapping[tuple[str, str], frozenset[str]] | None = None
            ) -> dict[tuple[str, str], tuple[str, ...]]:
    """Each cell's referees: walking the sorted ring from the cell's keyed
    offset, hotkeys of distinct coldkeys under their budget. With `pickers`
    (v5.1: {cell: the coldkeys whose own contender picked that entry on that
    question}) a first walk skips those coldkeys and a second walk, from the
    same offset, fills what is still short from them; None is v5's walk."""
    key = exam_nonce(nonce)
    load = dict.fromkeys((h for h, _ in ring), 0)
    out: dict[tuple[str, str], tuple[str, ...]] = {}
    n = len(ring)
    for cell in sorted(cells):
        picked: list[str] = []
        seen_ck: set[str] = set()
        if n:
            start = int.from_bytes(_rank(key, f"cell:{cell[0]}\x00{cell[1]}")[:8], "big") % n
            avoid = pickers.get(cell, frozenset()) if pickers is not None else frozenset()
            passes = (avoid, frozenset()) if avoid else (frozenset(),)
            for skip in passes:
                for i in range(n):
                    if len(picked) == votes:
                        break
                    hk, ck = ring[(start + i) % n]
                    if ck in seen_ck or ck in skip or load[hk] >= EXAM_CALLS_PER_HOTKEY:
                        continue
                    picked.append(hk)
                    seen_ck.add(ck)
                    load[hk] += 1
                if len(picked) == votes:
                    break
        out[cell] = tuple(sorted(picked))
    return out


def _pickers(cells: Iterable[tuple[str, str]], questions: Sequence[str],
             picks: Mapping[str, Sequence[str]],
             owners: Mapping[str, str]) -> dict[tuple[str, str], frozenset[str]]:
    """{cell: the coldkeys owning a contender that picked the cell's entry on
    its question} (v5.1's preference); a contender with no known owner
    counts for none."""
    pos = {q: i for i, q in enumerate(questions)}
    out: dict[tuple[str, str], frozenset[str]] = {}
    for q, e in cells:
        i = pos[q]
        out[(q, e)] = frozenset(str(owners[h]) for h, p in picks.items()
                                if h in owners and p[i] == e)
    return out


def build_spec(epoch: int, nonce: bytes, contenders: Mapping[str, Sequence[str]],
               menu: Iterable[str], pool: Sequence[str], ring: Iterable[tuple[str, str]],
               baseline: str, *, owners: Mapping[str, str] | None = None,
               v51: bool = False, remix: Mapping[str, Sequence[int]] | None = None,
               emb: str = "") -> ExamSpec:
    """One epoch's exam spec.

    `pool` is the candidate question ids in exam order (`draw_exam`, with
    the memorisation check's eligibility applied by the caller), and
    `contenders` each contender head's picks aligned with `pool`
    (`exam_picks`). A pick that is not a `menu` entry counts as no pick.
    `ring` is the epoch's verified (hotkey, coldkey) pairs; `baseline` is
    B* (a `menu` entry, or "" for none).

    `v51` (protocol v5.1 for this exam's epoch, v5_rules): the exam is
    sized by referees and each cell is filled first from coldkeys whose own
    contender did not pick it; `owners` is {contender head: its owner's
    coldkey} (the head book). False is v5's spec, byte for byte.

    `remix` / `emb` (v5.1's exam remix, v5_epoch.next_spec): the option order of each
    remixed candidate and the sha256 of the embeddings the picks were made on; the spec
    keeps the orders of the questions it takes. Empty / "" is a spec without a remix."""
    entries = set(str(e) for e in menu)
    base = str(baseline) if str(baseline) in entries else _NO_PICK
    pool = [str(q) for q in pool]
    if len(set(pool)) != len(pool):
        raise ValueError("the exam's candidate questions repeat")
    heads = sorted(str(h) for h in contenders)
    picks_in: dict[str, list[str]] = {}
    for h in heads:
        p = [str(x) if str(x) in entries else _NO_PICK for x in contenders[h]]
        if len(p) != len(pool):
            raise ValueError(f"head {h[:16]} has {len(p)} picks for {len(pool)} candidates")
        picks_in[h] = p
    ring_t = _ring(ring)
    votes = min(EXAM_VOTES, len({c for _, c in ring_t}))
    budget = EXAM_CALLS_PER_HOTKEY * len(ring_t)
    own = {str(h): str(c) for h, c in (owners or {}).items()} if v51 else {}
    used, taken = 0, 0
    cells: set[tuple[str, str]] = set()
    for i, q in enumerate(pool):
        if taken >= EXAM_QUESTIONS:
            break
        need = _cells_for([picks_in[h][i] for h in heads], base,
                          on_baseline=taken < EXAM_BASELINE_QUESTIONS)
        cost = len(need) * votes
        if need and (votes == 0 or used + cost > budget):
            break
        if v51 and need:
            grown = tuple(sorted(cells | {(q, e) for e in need}))
            got = _assign(nonce, grown, ring_t, votes,
                          pickers=_pickers(grown, pool, picks_in, own))
            if any(len(got[c]) < votes for c in grown):
                break
        used += cost
        cells |= {(q, e) for e in need}
        taken += 1
    questions = tuple(pool[:taken])
    cells_t = tuple(sorted(cells))
    pickers = _pickers(cells_t, questions, {h: picks_in[h][:taken] for h in heads},
                       own) if v51 else None
    return ExamSpec(
        epoch=int(epoch), questions=questions,
        picks={h: tuple(picks_in[h][:taken]) for h in heads},
        baseline=base,
        baseline_questions=questions[:EXAM_BASELINE_QUESTIONS] if base else (),
        cells=cells_t, ring=ring_t,
        assignment=_assign(nonce, cells_t, ring_t, votes, pickers=pickers),
        remix={q: tuple(int(i) for i in (remix or {})[q]) for q in questions
               if q in (remix or {})} if emb else {},
        emb=str(emb))


def assigned_cells(spec: ExamSpec, hotkey: str) -> list[tuple[str, str]]:
    """The cells this hotkey's TD labels this epoch (I8), sorted."""
    hk = str(hotkey)
    return [c for c in spec.cells if hk in spec.assignment.get(c, ())]


# --- votes and items -----------------------------------------------------------------------


@dataclass(frozen=True)
class Vote:
    """One assigned exam call from one verified proof."""

    epoch: int
    qid: str
    entry: str
    hotkey: str
    coldkey: str
    y: int              # 0..Y_SCALE_V5, the pinned grader's label
    cost_nd: int        # what the call cost (provider_cost, else price x tokens), nanodollars
    failed: bool


def timeouts_that_count(votes: Iterable[Vote]) -> frozenset[tuple[int, str]]:
    """v5.2's corroboration: the (epoch, entry) pairs on which a timed-out
    vote counts. `votes` are one or more epochs' votes on which the rule is
    read (exam and coverage together); a failed vote is a timed-out call
    (v5.2 emits no other). For each (epoch, entry), n = the coldkeys with any
    vote on it and t = those with at least one failed vote on it; the pair
    counts when t >= 1 and 2 t >= n (at least half): 1 caller -> its timeout
    counts; 2 -> one timeout counts; 3 -> two are needed; 4 -> two.

    The denominator pools exam and coverage votes (the caller passes both):
    the owner's rule is about the coldkeys that called the MODEL that epoch,
    a cell and B*'s table must read one verdict, and each source alone is
    too thin (a cell has at most EXAM_VOTES referees, a dense coverage cell
    one call). A refused or errored call is no vote under v5.2, so it is in
    neither n nor t. A coldkey that is the entry's only caller that epoch and
    timed out makes its timeouts count (1 of 1 is half)."""
    callers: dict[tuple[int, str], set[str]] = {}
    timed: dict[tuple[int, str], set[str]] = {}
    for v in votes:
        k = (int(v.epoch), str(v.entry))
        callers.setdefault(k, set()).add(str(v.coldkey))
        if v.failed:
            timed.setdefault(k, set()).add(str(v.coldkey))
    return frozenset(k for k, t in timed.items() if 2 * len(t) >= len(callers[k]))


def drop_lone_timeouts(votes: Iterable[Vote], counting: frozenset[tuple[int, str]],
                       v52_epoch: Callable[[int], bool]) -> list[Vote]:
    """`votes` without the timed-out votes of v5.2 epochs (`v52_epoch(e)`)
    whose (epoch, entry) is not in `counting` (`timeouts_that_count`). Every
    other vote is kept, in order."""
    return [v for v in votes
            if not (v.failed and v52_epoch(int(v.epoch))
                    and (int(v.epoch), str(v.entry)) not in counting)]


def _median(values: list[Fraction]) -> Fraction:
    s = sorted(values)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def _index_votes(specs: Sequence[ExamSpec], votes: Iterable[Vote]):
    """{(epoch, qid, entry): [vote, ...]} keeping only votes from a hotkey
    assigned to that cell; a hotkey with two votes for one cell has neither."""
    assigned = {(s.epoch, q, e): set(hks) for s in specs for (q, e), hks in s.assignment.items()}
    seen: dict[tuple, list[Vote]] = {}
    for v in votes:
        k = (int(v.epoch), str(v.qid), str(v.entry))
        if v.hotkey not in assigned.get(k, ()):
            continue
        seen.setdefault(k + (v.hotkey,), []).append(v)
    out: dict[tuple, list[Vote]] = {}
    for k, vs in seen.items():
        if len(vs) == 1:
            out.setdefault(k[:3], []).append(vs[0])
    return out


def _assigned_coldkeys(specs: Sequence[ExamSpec]) -> dict[tuple, frozenset[str]]:
    """{(epoch, qid, entry): the coldkeys of the hotkeys assigned to it}."""
    out: dict[tuple, frozenset[str]] = {}
    for s in specs:
        ck_of = dict(s.ring)
        for (q, e), hks in s.assignment.items():
            out[(s.epoch, q, e)] = frozenset(ck_of[h] for h in hks if h in ck_of)
    return out


def _cell_label(votes: list[Vote], exclude: frozenset[str],
                assigned: frozenset[str] | None = None) -> tuple[Fraction, Fraction] | None:
    """A cell's (label, cost): the label the median of its usable non-failed
    votes; the cost the median of the same votes under v5, of ALL its usable
    votes under v5.1 (a failed one at what its call could have produced while
    it ran: honest_cost). With no non-failed vote: v5 (`assigned` None) makes
    it a wrong answer at no cost when its usable votes are failures from at
    least FAILED_CELL_MIN_VOTERS coldkeys; v5.1 (`assigned`, the cell's
    referees' coldkeys) only when every assigned referee left after `exclude`
    returned a failure, at least FAILED_CELL_MIN_VOTERS of them, and at the
    median of those failures' costs. Otherwise None (no item)."""
    usable = [v for v in votes if v.coldkey not in exclude]
    ok = [v for v in usable if not v.failed]
    # v5.1 (`assigned`): a cell's cost is the median over all its usable votes,
    # a failed one at what its call could have produced while it ran
    # (honest_cost; v5_epoch.votes_from_proof): a model that runs into the
    # deadline costs what it was billed, not 0. Its label stays the median of
    # the answers (a failure is not a grade).
    priced = usable if assigned is not None else ok
    for v in priced:
        if type(v.cost_nd) is not int or v.cost_nd < 0:
            raise ValueError(f"a vote's cost must be a non-negative int, got {v.cost_nd!r}")
    if ok:
        for v in ok:
            if type(v.y) is not int or not 0 <= v.y <= Y_SCALE:
                raise ValueError(f"a vote's label must be an int 0..{Y_SCALE}, got {v.y!r}")
        return (_median([Fraction(v.y) for v in ok]),
                _median([Fraction(v.cost_nd) for v in priced]))
    failed = {v.coldkey for v in usable}
    if assigned is not None:
        need = set(assigned) - set(exclude)
        if len(need) >= FAILED_CELL_MIN_VOTERS and need <= failed:
            return Fraction(0), _median([Fraction(v.cost_nd) for v in usable])
        return None
    if len(failed) >= FAILED_CELL_MIN_VOTERS:
        return Fraction(0), Fraction(0)
    return None


def mean_pick_cost_nd(specs: Sequence[ExamSpec], head: str, cost_nd: Mapping[str, int]) -> int:
    """A head's mean pick-table cost per question over the specs it is in, in
    nanodollars (floor): label-free, so it may set V. A question it has no pick
    on costs 0."""
    total, n = 0, 0
    for s in specs:
        for e in s.picks.get(head, ()):
            total += int(cost_nd[e]) if e else 0
            n += 1
    return total // n if n else 0


def _items(index, pairs, exclude, v_nd, stratum_of, assigned=None,
           v51_epoch: Callable[[int], bool] | None = None) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    labels: dict[tuple, tuple | None] = {}

    def label(epoch, q, e):
        if not e:
            return Fraction(0), Fraction(0)
        k = (epoch, q, e)
        if k not in labels:
            if assigned is not None and v51_epoch is not None and v51_epoch(epoch):
                labels[k] = _cell_label(index.get(k, []), exclude, assigned.get(k, frozenset()))
            else:
                labels[k] = _cell_label(index.get(k, []), exclude)
        return labels[k]

    for spec, q, px, py in pairs:
        stratum = str(stratum_of(q))
        if px == py:
            out.setdefault(stratum, []).append(0)
            continue
        lx, ly = label(spec.epoch, q, px), label(spec.epoch, q, py)
        if lx is None or ly is None:
            continue
        out.setdefault(stratum, []).append(
            arena_score.item_units(lx[0], ly[0], lx[1], ly[1], v_nd))
    return out


def _eligible_on(spec: ExamSpec, eligible, eligible_of):
    """The question filter of one spec: `eligible_of(spec)` when given (v5.2's
    same-picks file: the memorisation rule of the head whose picks a spec
    carries), else `eligible`."""
    return eligible_of(spec) if eligible_of is not None else eligible


def comparison_items(specs: Sequence[ExamSpec], votes: Iterable[Vote], x: str, y: str,
                     exclude_coldkeys: frozenset[str], mean_cost_nd: Mapping[str, int],
                     stratum_of: Callable[[str], str],
                     eligible: Callable[[str], bool] | None = None,
                     v51_epoch: Callable[[int], bool] | None = None, *,
                     eligible_of: Callable[[ExamSpec], Callable[[str], bool] | None] | None = None
                     ) -> dict[str, list[int]]:
    """X's items against Y by stratum, over every spec both are contenders of
    (in seat_bound units: arena_score.item_units). `exclude_coldkeys` are the
    two compared operators; `mean_cost_nd[h]` each head's mean pick-table cost
    (`mean_pick_cost_nd`), which sets V_XY. `eligible(question id)` (the
    memorisation rule, v5_epoch.eligible_after): a question it refuses gives
    no item, equal picks or not; None counts every question. `v51_epoch(e)`
    says whether exam epoch e is under v5.1 (its all-failed rule); None: v5.
    `eligible_of(spec)` (v5.2), when given, is the filter of each spec in
    place of `eligible`."""
    specs = [s for s in specs if x in s.picks and y in s.picks]
    index = _index_votes(specs, votes)
    v_nd = arena_score.value_scale_nd(int(mean_cost_nd[x]), int(mean_cost_nd[y]))
    pairs = []
    for s in specs:
        ok = _eligible_on(s, eligible, eligible_of)
        pairs += [(s, q, s.picks[x][i], s.picks[y][i])
                  for i, q in enumerate(s.questions) if ok is None or ok(q)]
    assigned = _assigned_coldkeys(specs) if v51_epoch is not None else None
    return _items(index, pairs, frozenset(exclude_coldkeys), v_nd, stratum_of,
                  assigned, v51_epoch)


def baseline_items(specs: Sequence[ExamSpec], votes: Iterable[Vote], x: str,
                   exclude_coldkeys: frozenset[str], mean_cost_nd: Mapping[str, int],
                   stratum_of: Callable[[str], str],
                   eligible: Callable[[str], bool] | None = None,
                   v51_epoch: Callable[[int], bool] | None = None, *,
                   only_baseline: str | None = None,
                   eligible_of: Callable[[ExamSpec], Callable[[str], bool] | None] | None = None
                   ) -> dict[str, list[int]]:
    """X's items against B* on each spec's baseline questions (B* is the
    spec's `baseline` entry; `mean_cost_nd` holds the entry's pick-table cost
    per question under its id). Specs without X or without a baseline are
    skipped; `exclude_coldkeys` is X's operator; `eligible` and `v51_epoch`
    as in `comparison_items` (B* is a menu entry, not a head: only X can have
    seen a question's labels).

    v5.2: `only_baseline` (the seat's bar), when given, keeps only the specs
    whose baseline is exactly that entry (so a bar change restarts every
    count, and the specs of an earlier bar count again if it returns; "" keeps
    none). `eligible_of` as in `comparison_items`."""
    specs = [s for s in specs if x in s.picks and s.baseline]
    if only_baseline is not None:
        specs = [s for s in specs if s.baseline == str(only_baseline)]
    index = _index_votes(specs, votes)
    assigned = _assigned_coldkeys(specs) if v51_epoch is not None else None
    out: dict[str, list[int]] = {}
    for s in specs:
        v_nd = arena_score.value_scale_nd(int(mean_cost_nd[x]), int(mean_cost_nd[s.baseline]))
        pos = {q: i for i, q in enumerate(s.questions)}
        ok = _eligible_on(s, eligible, eligible_of)
        pairs = [(s, q, s.picks[x][pos[q]], s.baseline) for q in s.baseline_questions
                 if ok is None or ok(q)]
        for k, v in _items(index, pairs, frozenset(exclude_coldkeys), v_nd, stratum_of,
                           assigned, v51_epoch).items():
            out.setdefault(k, []).extend(v)
    return out


RESERVE_WARN_DAYS = 30      # operational: the reserve alarm's warning ...
RESERVE_ALERT_DAYS = 14     # ... and its alert, in days of exam draws left


def reserve_days_remaining(
    by_dataset: Mapping[str, Sequence[str]],
    used_ids: Iterable[str],
    weights_ppm: Mapping[str, int],
    *,
    spec_sizes: Sequence[int] = (),
    exam_questions: int = EXAM_QUESTIONS,
    epochs_per_day: int = 20,
) -> dict[str, dict[str, float | int]]:
    """Operational (never in a reveal or a digest): per weighted dataset (family) of the
    exam part `by_dataset`, its questions not in `used_ids` (published or held by a spec:
    what a draw may still take), its total and the days they last.

    What an exam consumes is its spec's questions, so the burn per epoch is the mean of
    `spec_sizes` (the last epochs' spec question counts; `exam_questions` when none are
    given), split over the strata that still have questions by their weights (a drained
    stratum's weight is spread over the rest, as draw_exam does)."""
    used = {str(q) for q in used_ids}
    sizes = [int(x) for x in spec_sizes]
    per_epoch = (sum(sizes) / len(sizes)) if sizes else float(exam_questions)
    rem_of = {}
    for ds, w in sorted(weights_ppm.items()):
        if int(w) <= 0:
            continue
        all_ids = by_dataset.get(ds) or ()
        rem_of[str(ds)] = (sum(1 for q in all_ids if str(q) not in used), len(all_ids))
    live_w = sum(int(weights_ppm[d]) for d, (rem, _t) in rem_of.items() if rem > 0)
    out: dict[str, dict[str, float | int]] = {}
    for ds, (rem, total) in rem_of.items():
        share = int(weights_ppm[ds]) / live_w if (live_w and rem > 0) else 0.0
        daily_burn = per_epoch * share * float(epochs_per_day)
        days = round(rem / daily_burn, 1) if daily_burn > 0 else (0.0 if rem == 0 else float("inf"))
        out[ds] = {"remaining": rem, "total": total, "days_left": days}
    return out


def reserve_alarms(report: Mapping[str, Mapping], *, warn_days: float = RESERVE_WARN_DAYS,
                   alert_days: float = RESERVE_ALERT_DAYS) -> list[tuple[str, str, float]]:
    """[(level, dataset, days left)] for each stratum of a reserve_days_remaining report
    under `warn_days` ("WARNING") or `alert_days` ("ERROR"), lowest first."""
    out = []
    for ds, r in report.items():
        days = float(r["days_left"])
        if days < alert_days:
            out.append(("ERROR", ds, days))
        elif days < warn_days:
            out.append(("WARNING", ds, days))
    return sorted(out, key=lambda x: (x[2], x[1]))
