"""Protocol v5: one validator epoch, as a pure function of published inputs.

What a v5 epoch decides (~/projects/fugal-v2-handoff/v5/DESIGN.md;
docs/INVARIANTS.md, the v5 entries):

1. **Votes.** Every verified proof's exam calls become `exam_v5.Vote`s
   (`votes_from_proof`), and its coverage calls become coverage votes. A
   coldkey whose exam votes stray too far from the other coldkeys' on the
   same cells is flagged (`implausible`): its votes count nowhere this epoch.
2. **The window.** The last WINDOW_EPOCHS_V5 epochs' records (`EpochRecord`:
   the epoch's spec when its exam counts, its votes and coverage, the
   flagged coldkeys, the spec's pick costs). A record is exactly what the
   epoch's reveal publishes (`EpochRecord.to_reveal` / `from_reveal`), so the
   window rebuilds from reveals alone.
3. **B*.** The best FULL menu entry by RouterArena's own score on the
   window's coverage votes (`baseline_entry`).
4. **The seat.** `seat_v5.decide` on the window's paired items
   (`exam_v5.comparison_items` / `baseline_items`, both compared operators
   excluded) and the weights (`seat_v5.weights`).
5. **The next exam.** The spec of epoch E + SPEC_LAG_V5, built from the
   heads verified by now (`next_spec`); the root publishes it in this
   epoch's reveal and every validator recomputes it (`spec_agrees`).

MEMORISATION. A head is fixed by its commitment, so it can only have learned
the labels of questions published before it was committed. Two rules, both on
the published set (memo_v4.Published: per question, the first epoch whose
reveal published an outcome on it, the chain-driven view every node holds):

- The exam is drawn from the pool's UNPUBLISHED reserve only (`next_spec`),
  FRESH_RESERVE_EPOCHS_V5-paced like v4's fresh draw (F = ceil(R / that)),
  leaving out every question of a spec already built: when it is drawn no
  label of it is public.
- A question counts in a comparison only if its labels were first published
  in an epoch at or after the later of the compared heads' commit epochs
  (`eligible_after`): a reveal of epoch f is published during epoch f + 1,
  so a head committed in epoch c can have read it only if f <= c - 1. This
  catches what the draw cannot see (a question published by another path
  between the draw and the exam) and makes the rule exact rather than a
  statistical refusal: v4's per-head memorisation verdict is not needed.

PROTOCOL v5.2 (from the v5.2 block; R is its first epoch; v5_rules):

- **A failed call is a vote only when it timed out** (`votes_from_proof`,
  keyed on the vote's epoch; call_outcome.timed_out), and a timed-out vote
  counts only when corroborated (exam_v5.timeouts_that_count, applied once
  per record by `counted` for both B*'s table and the exam's cells).
- **Clean window** (`score_epoch`, deciding epochs from R): only records of
  epochs at or after R are read. Earlier records stay held (the used
  questions, the replay); the seat state is kept.
- **The bar** (`bar_step`): the seat's single-entry baseline, set once the
  starting menu has its grades (or after BAR_READY_MAX_EPOCHS_V5_2 epochs),
  then moved only to a clearly better entry, or at once when it is no longer
  eligible. Items against B* are read only on specs whose baseline is the
  bar (`item_sources`), and the next spec's baseline is the bar (the best
  entry while there is none: `V5Result.baseline`).
- **Same-picks file** (`twins`): heads of one coldkey whose picks are
  identical on every window spec holding both, over at least
  IDENTICAL_MIN_QUESTIONS_V5_2 questions, share their picks on the specs
  where one of them is absent.

DETERMINISM. Integers and Fractions only; sorted orders; the reveal fields
are canonical JSON-able values.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

from fugal_subnet import arena_score, config, exam_v5, seat_v5, v5_rules
from fugal_subnet.benchmarks.slicer import blocks_per_epoch
from fugal_subnet.exam_v5 import ExamSpec, Vote

WINDOW_EPOCHS = int(config.WINDOW_EPOCHS_V5)
EPOCH_INTERVAL = int(config.EPOCH_INTERVAL)
BLOCKS_PER_EPOCH = blocks_per_epoch(EPOCH_INTERVAL)
# A raw commitment block is below this; the v1 seniority key v0.8.0 recorded
# (registration x 10^10 + commit) is above it, and key % SENIORITY_BASE is its block.
SENIORITY_BASE = 10**10
FRESH_RESERVE_EPOCHS = int(config.FRESH_RESERVE_EPOCHS_V5)
SPEC_LAG = int(config.SPEC_LAG_V5)
STANDING_EPOCHS = int(config.STANDING_EPOCHS_V4)
Y_SCALE = int(config.Y_SCALE_V5)
BASELINE_MIN_PAIRS = int(getattr(config, "BASELINE_MIN_PAIRS_V5", 100))
IMPLAUSIBLE_Z = int(config.EXPLORE_PRIVATE_Z)
IMPLAUSIBLE_MIN_SAMPLES = int(config.EXPLORE_PRIVATE_MIN_SAMPLES_V4)
# v5.1: the plausibility test's variance is multiplied by this (a noise floor
# for over-dispersed labels: published v5 votes give the per-coldkey statistic
# an sd of about 1.23, not 1; INVARIANTS, "v5.1: the plausibility check").
IMPLAUSIBLE_VAR_FACTOR_V5_1 = Fraction(config.IMPLAUSIBLE_VAR_FACTOR_V5_1)
NANO = 1_000_000_000
PICO = 1_000_000_000_000
# v5.2: the bar moves to a better entry only when its lead d satisfies
# d^2 > BAR_SWITCH_Z2 x (a_t(1 - a_t)/n_t + a_b(1 - a_b)/n_b) (about two
# standard errors); it is first set at the latest this many epochs after R;
# two heads of one coldkey are the same file over at least this many shared
# exam questions with identical picks.
BAR_SWITCH_Z2 = 4
BAR_READY_MAX_EPOCHS_V5_2 = 16
IDENTICAL_MIN_QUESTIONS_V5_2 = 200

# Reveal keys.
SPEC_KEY = "exam_spec_v5"          # {"epoch", "spec", "spec_hash"}: the spec of E + SPEC_LAG
COSTS_KEY = "exam_costs_v5"        # {"epoch", "costs"}: that spec's pick costs, nanodollars
RECORD_KEY = "votes_v5"            # this epoch's EpochRecord
SEAT_KEY = "seat_v5"               # the decision's evidence and the new seat state
BASELINE_KEY = "baseline_v5"       # B* and the single-entry table
HEADS_KEY = "heads_v5"             # what the seat knows of every head
# v5's one menu-step category (neurons.validator.V5_MENU_CATEGORY, its
# _v5_menu_category_of): every v5 question's token means pool in it.
MENU_CATEGORY = "arena"


# --- votes ----------------------------------------------------------------------------------


def _cost_nd(result, prices: Mapping[str, tuple[int, int]] | None = None) -> int:
    """A call's cost in nanodollars.

    v5 (`prices` None): what the provider billed when the proof carries it,
    else the proxy-metered dollars (exact from the attested float), floored.
    v5.1 (`prices`, {entry id: (price_in, price_out)} in picodollars per
    token, the menu of the vote's epoch): the menu price of the call's
    attested tokens, floor((prompt x price_in + completion x price_out) x
    10^9 / 10^12). What a provider or an account billed never enters; an
    entry the menu does not price falls back to v5's reading."""
    if prices is not None:
        entry = str(getattr(result, "routed_model", ""))
        if entry in prices:
            p_in, p_out = prices[entry]
            pt = int(getattr(result, "prompt_tokens", 0) or 0)
            ct = int(getattr(result, "completion_tokens", 0) or 0)
            return max(0, (pt * int(p_in) + ct * int(p_out)) * NANO // PICO)
    pc = getattr(result, "provider_cost", None)
    if type(pc) is int and pc >= 0:
        return pc
    usd = Fraction(float(getattr(result, "cost_usd", 0.0) or 0.0))
    return max(0, int(usd * NANO))


def menu_prices(state) -> dict[str, tuple[int, int]]:
    """{entry id: (price_in, price_out)}, picodollars per token, of a menu
    state (menu_state.MenuState): what v5.1 prices a vote at."""
    return {str(e.id): (int(e.price_in), int(e.price_out)) for e in state.entries}


def menu_ran(state) -> dict[str, tuple[int, int]]:
    """{entry id: (max_tokens, mean_in milli-tokens)} of a menu state: what
    v5.1 prices a failed call's run at (honest_cost.ran_tokens)."""
    return {str(e.id): (int(e.max_tokens), int(e.mean_in)) for e in state.entries}


def _failed_cost_nd(result, prices, ran) -> int | None:
    """v5.1: a failed call's cost, the menu price of the tokens it could have
    produced while it ran (honest_cost), or None when the entry is unpriced."""
    from fugal_subnet import honest_cost

    entry = str(getattr(result, "routed_model", ""))
    if entry not in prices or entry not in ran:
        return None
    max_tokens, mean_in = ran[entry]
    t_in, t_out = honest_cost.ran_tokens(max_tokens, mean_in,
                                         int(getattr(result, "latency_ms", 0) or 0))
    p_in, p_out = prices[entry]
    return honest_cost.ran_cost_nd(p_in, p_out, t_in, t_out)


def votes_from_proof(epoch: int, proof, coldkey: str, *,
                     prices: Mapping[str, tuple[int, int]] | None = None,
                     ran: Mapping[str, tuple[int, int]] | None = None,
                     v52_block: int | None = None,
                     provisional: Iterable[str] = ()
                     ) -> tuple[list[Vote], list[Vote]]:
    """(exam votes, coverage votes) of one verified v5 proof. `prices`
    (v5.1: the epoch's menu prices, `menu_prices`) prices each call from its
    attested tokens; None is v5 (`_cost_nd`). `ran` (v5.1, `menu_ran`) prices
    a FAILED call at the tokens it could have produced while it ran
    (honest_cost) instead of its unmetered 0; None keeps v5.1's reading.

    v5.2 (`epoch`, the votes' epoch, at or after `v52_block`'s first epoch): a
    failed call that did not time out (call_outcome.timed_out; a call with no
    attested wall time did not) gives no vote at all; a timed-out one gives
    the failed vote it gives today. `provisional` is the entry ids that are
    provisional on the epoch's menu (their calls have the provisional
    deadline). The vote row is unchanged."""
    from fugal_subnet import call_outcome

    exam: list[Vote] = []
    cover: list[Vote] = []
    hk = str(getattr(proof, "hotkey", ""))
    v52 = v5_rules.active(int(epoch), v52_block)
    prov = frozenset(str(e) for e in provisional) if v52 else frozenset()
    for r in proof.results:
        if r.exam is None:
            continue
        if v52 and r.failed and not call_outcome.timed_out(
                failed=True, not_started=bool(getattr(r, "not_started", None)),
                latency_ms=getattr(r, "latency_ms", None),
                provisional=str(r.routed_model) in prov):
            continue
        y = int(r.y) if r.y is not None else 0
        cost = None
        if r.failed and prices is not None and ran is not None:
            cost = _failed_cost_nd(r, prices, ran)
        v = Vote(epoch=int(epoch), qid=str(r.question_id), entry=str(r.routed_model),
                 hotkey=hk, coldkey=str(coldkey), y=0 if r.failed else y,
                 cost_nd=_cost_nd(r, prices) if cost is None else cost, failed=bool(r.failed))
        (exam if r.exam else cover).append(v)
    return exam, cover


def _plausibility_stats(votes: Iterable[Vote]):
    """({coldkey: [sum y, sum p, sum p(1-p), n]}, {vote key: p}) over the
    non-failed votes on cells at least two coldkeys answered; p is the
    other coldkeys' mean label in [0, 1]. A vote key is (epoch, qid,
    entry, hotkey)."""
    by_cell: dict[tuple, list[Vote]] = {}
    for v in votes:
        if not v.failed:
            by_cell.setdefault((v.epoch, v.qid, v.entry), []).append(v)
    stats: dict[str, list[Fraction]] = {}
    ps: dict[tuple, Fraction] = {}
    for vs in by_cell.values():
        if len({v.coldkey for v in vs}) < 2:
            continue
        for v in vs:
            others = [Fraction(o.y, Y_SCALE) for o in vs if o.coldkey != v.coldkey]
            if not others:
                continue
            p = sum(others, Fraction(0)) / len(others)
            ps[(v.epoch, v.qid, v.entry, v.hotkey)] = p
            s = stats.setdefault(v.coldkey, [Fraction(0), Fraction(0), Fraction(0), Fraction(0)])
            s[0] += Fraction(v.y, Y_SCALE)
            s[1] += p
            s[2] += p * (1 - p)
            s[3] += 1
    return stats, ps


def implausible(votes: Iterable[Vote], *, z: int = IMPLAUSIBLE_Z,
                min_samples: int = IMPLAUSIBLE_MIN_SAMPLES,
                var_factor: Fraction = Fraction(1)) -> dict[str, str]:
    """{coldkey: why} for operators whose exam votes disagree with the other
    coldkeys' on the same cells by more than z standard deviations.

    For each of a coldkey's non-failed votes on a cell other coldkeys also
    answered, p is the others' mean label (in [0, 1]) and y its own. It is
    flagged when (sum y - sum p)^2 > z^2 var_factor max(sum p(1 - p), 1/(4n))
    over at least `min_samples` such votes (explore_pool.private_implausible's
    test, the reference being the cell's other votes). `var_factor` is 1 in
    v5 and IMPLAUSIBLE_VAR_FACTOR_V5_1 from v5.1 (the noise floor). Exact
    Fractions."""
    stats, _ps = _plausibility_stats(votes)
    vf = Fraction(var_factor)
    out: dict[str, str] = {}
    for ck in sorted(stats):
        sy, sp, var, n = stats[ck]
        if n < min_samples:
            continue
        if (sy - sp) ** 2 > z * z * vf * max(var, Fraction(1, 4 * int(n))):
            out[ck] = (f"exam votes disagree with the other coldkeys' on {int(n)} cells "
                       f"by more than {z} standard deviations")
    return out


def disagreeing(votes: Iterable[Vote], flagged: Iterable[str]) -> set[tuple]:
    """v5.1: the vote keys (epoch, qid, entry, hotkey) a flag drops: a flagged
    coldkey's non-failed votes on cells other coldkeys answered whose label
    is at least half the scale from the others' mean (|y - p| >= 1/2). Its
    other votes still count."""
    flagged = set(flagged)
    if not flagged:
        return set()
    votes = list(votes)
    _stats, ps = _plausibility_stats(votes)
    out: set[tuple] = set()
    for v in votes:
        if v.coldkey not in flagged or v.failed:
            continue
        k = (v.epoch, v.qid, v.entry, v.hotkey)
        p = ps.get(k)
        if p is not None and abs(Fraction(v.y, Y_SCALE) - p) >= Fraction(1, 2):
            out.add(k)
    return out


@dataclass(frozen=True)
class WindowRules:
    """How the window's records are read for the epoch being decided
    (`deciding_epoch`) under protocol v5.1 (v5_rules; `v51_block` None: v5).

    - A record of a v5.1 epoch drops only its flagged coldkeys' DISAGREEING
      exam votes (`disagreeing`), and a flagged coldkey's coverage votes; a
      v5 record drops a flagged coldkey's every vote (v5's reading).
    - When the deciding epoch is v5.1, a record of an earlier (v5) epoch
      also loses its non-failed votes that cost 0 (billed costs, which v5.1
      no longer reads: a $0 bill could not be re-priced from a row) and its
      votes on `old_gold` questions (graded on a gold v5.1 corrects:
      Ethics_justice)."""

    deciding_epoch: int
    v51_block: int | None = None
    old_gold: frozenset[str] = frozenset()
    # v0.11.1: protocol v5.1.1's block (config.v5_1_1_block): dense coverage's
    # reading of B*'s votes (dense_coverage.active); None: off.
    v511_block: int | None = None
    # Protocol v5.2's block: a record of an epoch from it has its timed-out
    # votes corroborated (`counted`); None: off.
    v52_block: int | None = None

    def v51(self, epoch: int) -> bool:
        return v5_rules.active(int(epoch), self.v51_block)

    def v52(self, epoch: int) -> bool:
        return v5_rules.active(int(epoch), self.v52_block)

    def keep_old(self, v: Vote) -> bool:
        """Whether a vote of a record survives the deciding epoch's reading
        of earlier records (always, unless the deciding epoch is v5.1 and
        the vote's epoch is not)."""
        if not self.v51(self.deciding_epoch) or self.v51(v.epoch):
            return True
        if v.qid in self.old_gold:
            return False
        return v.failed or v.cost_nd != 0


# --- the epoch record ------------------------------------------------------------------------


def _vote_row(v: Vote) -> list:
    return [v.qid, v.entry, v.hotkey, v.coldkey, int(v.y), int(v.cost_nd), 1 if v.failed else 0]


def _vote_of(epoch: int, row) -> Vote:
    q, e, hk, ck, y, c, f = row
    if type(y) is not int or type(c) is not int or f not in (0, 1):
        raise ValueError("a published vote is [qid, entry, hotkey, coldkey, y, cost_nd, failed]")
    return Vote(epoch=int(epoch), qid=str(q), entry=str(e), hotkey=str(hk), coldkey=str(ck),
                y=y, cost_nd=c, failed=bool(f))


@dataclass(frozen=True)
class EpochRecord:
    """One epoch's evidence: its exam spec (None when the epoch had no exam
    or its exam is void here), the pick costs that spec was priced at, its
    exam and coverage votes, and the coldkeys flagged this epoch."""

    epoch: int
    spec: ExamSpec | None
    costs_nd: Mapping[str, int]
    votes: tuple[Vote, ...]
    coverage: tuple[Vote, ...]
    flagged: frozenset[str] = frozenset()
    void: str | None = None

    def counted_votes(self, rules: WindowRules | None = None) -> list[Vote]:
        """The exam votes that count (`rules` None: v5's reading, a flagged
        coldkey's votes dropped)."""
        if rules is None or not rules.v51(self.epoch):
            out = [v for v in self.votes if v.coldkey not in self.flagged]
        else:
            drop = disagreeing(self.votes, self.flagged)
            out = [v for v in self.votes if (v.epoch, v.qid, v.entry, v.hotkey) not in drop]
        return out if rules is None else [v for v in out if rules.keep_old(v)]

    def counted_coverage(self, rules: WindowRules | None = None) -> list[Vote]:
        """The coverage votes that count (a flagged coldkey's are dropped: a
        coverage cell has no other vote to check it against)."""
        out = [v for v in self.coverage if v.coldkey not in self.flagged]
        return out if rules is None else [v for v in out if rules.keep_old(v)]

    def to_reveal(self) -> dict:
        return {
            "epoch": int(self.epoch),
            "spec_hash": self.spec.spec_hash() if self.spec is not None else None,
            "void": self.void,
            "flagged": sorted(self.flagged),
            "votes": sorted(_vote_row(v) for v in self.votes),
            "coverage": sorted(_vote_row(v) for v in self.coverage),
        }

    @classmethod
    def from_reveal(cls, doc: Mapping, spec: ExamSpec | None,
                    costs_nd: Mapping[str, int]) -> EpochRecord:
        """The record a reveal published, with the spec (and its costs) the
        reveal of epoch - SPEC_LAG published; the spec must hash to the one
        the record names."""
        epoch = int(doc["epoch"])
        want = doc.get("spec_hash")
        if doc.get("void") is not None or want is None:
            spec = None
        elif spec is None or spec.spec_hash() != want:
            raise ValueError(f"epoch {epoch}'s record names spec {str(want)[:16]}, "
                             "which its spec reveal does not carry")
        return cls(epoch=epoch, spec=spec,
                   costs_nd={str(k): int(v) for k, v in (costs_nd or {}).items()},
                   votes=tuple(_vote_of(epoch, r) for r in doc.get("votes", ())),
                   coverage=tuple(_vote_of(epoch, r) for r in doc.get("coverage", ())),
                   flagged=frozenset(str(c) for c in doc.get("flagged", ())),
                   void=doc.get("void"))


def counted(record: EpochRecord, rules: WindowRules | None = None
            ) -> tuple[list[Vote], list[Vote]]:
    """(exam votes, coverage votes) of a record that count under `rules`
    (`EpochRecord.counted_votes` / `counted_coverage`), and, for a record of
    a v5.2 epoch (`rules.v52`, the record's epoch), without the timed-out
    votes that are not corroborated (exam_v5.timeouts_that_count over both
    lists together). The one place v5.2's corroboration is applied: B*'s
    table and the exam's cells both read their votes from here."""
    exam, cover = record.counted_votes(rules), record.counted_coverage(rules)
    if rules is None or not rules.v52(record.epoch):
        return exam, cover
    counting = exam_v5.timeouts_that_count([*exam, *cover])
    return (exam_v5.drop_lone_timeouts(exam, counting, rules.v52),
            exam_v5.drop_lone_timeouts(cover, counting, rules.v52))


def window_of(records: Iterable[EpochRecord], epoch: int) -> list[EpochRecord]:
    """The records of the WINDOW_EPOCHS epochs up to and including `epoch`,
    oldest first (one per epoch: a repeated epoch is refused)."""
    lo = int(epoch) - WINDOW_EPOCHS + 1
    out = sorted((r for r in records if lo <= r.epoch <= int(epoch)), key=lambda r: r.epoch)
    if len({r.epoch for r in out}) != len(out):
        raise ValueError("two records for one epoch")
    return out


# --- B* --------------------------------------------------------------------------------------


def _arena_exact(acc: Fraction, cost_nd: int) -> Fraction:
    """RouterArena's score (without the 100) of accuracy `acc` at a mean cost
    per query of `cost_nd` nanodollars, exactly (arena_score.cost_score)."""
    c = arena_score.cost_score(int(cost_nd))
    b = arena_score.ARENA_BETA
    den = b * acc + c
    return (1 + b) * acc * c / den if den > 0 else Fraction(0)


def baseline_table(records: Sequence[EpochRecord], full: Iterable[str],
                   rules: WindowRules | None = None) -> dict[str, dict]:
    """{entry: {"n", "accuracy", "cost_nd", "arena"}} over the window's
    coverage votes of FULL entries: one vote per (epoch, question, entry,
    coldkey), failed calls left out; `rules` the deciding epoch's reading.

    v5.1 (`rules` and the vote's epoch under v5.1): a failed coverage call
    counts, as a wrong answer at its run's price (honest_cost; the vote's
    cost, `votes_from_proof(ran=)`): one call is the whole cell, so it is
    v5.1's all-failed cell. B* then pays for its runs as a router's pick does.
    A failed vote of an earlier epoch carries no run's price and stays out.

    Dense coverage (a vote of an epoch where dense_coverage.active, `rules`
    given: from `rules.v511_block`, protocol v5.1.1's block, v0.11.1): one vote per (epoch, question, entry), the
    median label and median cost of its coldkeys' votes: a dense coverage
    cell counts once however many operators answered it, so correlated
    repeats never inflate n.

    v5.2 (`rules.v52_block`, the vote's epoch): a failed vote is a timed-out
    call and counts only when corroborated (`counted`); one that is not is
    left out (neither a wrong answer nor a cost)."""
    from fugal_subnet import dense_coverage as _dense

    full = set(full)
    seen: set[tuple] = set()
    acc: dict[str, list] = {}
    cell: dict[tuple, list[Vote]] = {}
    for r in records:
        for v in counted(r, rules)[1]:
            if v.entry not in full:
                continue
            if v.failed and not (rules is not None and rules.v51(v.epoch)):
                continue
            if rules is not None and _dense.active(v.epoch, rules.v511_block):
                cell.setdefault((v.epoch, v.qid, v.entry), []).append(v)
                continue
            k = (v.epoch, v.qid, v.entry, v.coldkey)
            if k in seen:
                continue
            seen.add(k)
            s = acc.setdefault(v.entry, [0, 0, 0])
            s[0] += 1
            s[1] += 0 if v.failed else int(v.y)
            s[2] += int(v.cost_nd)
    for (_ep, _q, e), vs in sorted(cell.items()):
        by_ck: dict[str, Vote] = {}
        for v in sorted(vs, key=lambda x: (x.coldkey, x.hotkey)):
            by_ck.setdefault(v.coldkey, v)
        ys = sorted(Fraction(v.y) for v in by_ck.values())
        cs = sorted(Fraction(v.cost_nd) for v in by_ck.values())
        s = acc.setdefault(e, [0, 0, 0])
        s[0] += 1
        s[1] += exam_v5._median(ys)
        s[2] += exam_v5._median(cs)
    out = {}
    for e in sorted(acc):
        n, ys, cs = acc[e]
        a = Fraction(ys) / (Y_SCALE * n)
        c = int(Fraction(cs) // n)
        out[e] = {"n": n, "accuracy": a, "cost_nd": c, "arena": _arena_exact(a, c)}
    return out


def baseline_entry(records: Sequence[EpochRecord], full: Iterable[str],
                   rules: WindowRules | None = None) -> tuple[str, dict]:
    """(B*, the table): the full entry with the highest RouterArena score on
    at least BASELINE_MIN_PAIRS coverage votes (ties: the lower id), or ""."""
    table = baseline_table(records, full, rules)
    ok = [(-t["arena"], e) for e, t in table.items() if t["n"] >= BASELINE_MIN_PAIRS]
    return (min(ok)[1] if ok else ""), table


# --- v5.2: the bar ---------------------------------------------------------------------------


def _top(table: Mapping[str, dict]) -> str:
    """The best eligible entry of a B* table (n >= BASELINE_MIN_PAIRS; the
    highest RouterArena score, ties to the lower id), or ""."""
    ok = [(-t["arena"], e) for e, t in table.items() if t["n"] >= BASELINE_MIN_PAIRS]
    return min(ok)[1] if ok else ""


def bar_step(bar: str | None, table: Mapping[str, dict], *, epoch: int, first: int,
             start_entries: Iterable[str], full: Iterable[str]) -> tuple[str | None, dict]:
    """(the bar of deciding epoch `epoch`, its evidence) under v5.2.

    `bar` is the seat state's bar before this epoch; `table` the clean
    window's B* table (`baseline_table`, over the epoch's FULL entries);
    `first` is R, the first v5.2 epoch; `start_entries` the entry ids of the
    v5.2 starting menu; `full` the full entries on the epoch's menu. Eligible
    entries are those of the table with n >= BASELINE_MIN_PAIRS; the top is
    the best of them by arena score (ties to the lower id).

    - No bar yet (warm-up): the bar is set to the top (if there is one) at
      the first epoch where every starting entry still full on the epoch's
      menu has n >= BASELINE_MIN_PAIRS, or from epoch first +
      BAR_READY_MAX_EPOCHS_V5_2, whichever comes first. Entries that joined
      after R are never waited for.
    - A bar that is no longer eligible is replaced by the top at once (kept
      when no entry is eligible, so a set bar is never unset).
    - Otherwise the bar moves to a different top only when its lead
      d = arena_top - arena_bar is > 0 and d^2 > BAR_SWITCH_Z2 x
      (a_t(1 - a_t)/n_t + a_b(1 - a_b)/n_b), a the table accuracy. Exact
      Fractions; no float."""
    full = set(full)
    table = {e: t for e, t in table.items() if e in full}
    top = _top(table)
    doc: dict = {"before": bar, "top": top or None}

    def n_of(e: str) -> int:
        t = table.get(e)
        return int(t["n"]) if t is not None else 0

    if bar is None:
        waiting = sorted(e for e in set(start_entries) if e in full
                         and n_of(e) < BASELINE_MIN_PAIRS)
        timed = int(epoch) >= int(first) + BAR_READY_MAX_EPOCHS_V5_2
        doc["waiting"] = waiting
        if (not waiting or timed) and top:
            doc.update(bar=top, event="set")
            return top, doc
        doc.update(bar=None, event="warmup")
        return None, doc
    eligible = n_of(bar) >= BASELINE_MIN_PAIRS and bar in full
    if not eligible:
        new = top or bar
        doc.update(bar=new, event="left" if top else "kept: nothing eligible")
        return new, doc
    if not top or top == bar:
        doc.update(bar=bar, event="keep")
        return bar, doc
    t, b = table[top], table[bar]
    d = Fraction(t["arena"]) - Fraction(b["arena"])
    at, ab = Fraction(t["accuracy"]), Fraction(b["accuracy"])
    var = at * (1 - at) / int(t["n"]) + ab * (1 - ab) / int(b["n"])
    switch = d > 0 and d * d > BAR_SWITCH_Z2 * var
    doc.update(lead=str(d), lead_sq=str(d * d), need=str(BAR_SWITCH_Z2 * var),
               bar=top if switch else bar, event="switch" if switch else "keep")
    return (top if switch else bar), doc


# --- heads -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class HeadFacts:
    """What the seat knows of a head: its owner (the coldkey of its first
    commitment), the hotkey that committed it then, that block, the last
    epoch it was verified in, and (v5.1) its tie key (`tie_key`; None before
    v5.1)."""

    head: str
    coldkey: str
    hotkey: str
    first_commit_block: int
    last_seen: int
    tie: str | None = None
    # v0.12.0: a format-2 head (head_v2; verified only from the v5.1.1 block, so
    # always False before it). Published as the row's sixth field, 2, only then.
    v2: bool = False

    def to_reveal(self) -> list:
        row = [self.coldkey, self.hotkey, int(self.first_commit_block), int(self.last_seen)]
        if self.v2:
            if self.tie is None:
                raise ValueError("a format-2 head is booked under v5.1, with its tie key")
            return [*row, self.tie, 2]
        return row if self.tie is None else [*row, self.tie]


def heads_from_reveal(doc: Mapping | None) -> dict[str, HeadFacts]:
    """The head book a reveal published: rows of 4 fields (v5), 5 (v5.1,
    with the tie key) or 6 (a format-2 head, v0.12.0: the tie key, then 2)."""
    out = {}
    for h, row in sorted((doc or {}).items()):
        if not isinstance(row, (list, tuple)) or len(row) not in (4, 5, 6):
            raise ValueError("a published head is [coldkey, hotkey, block, last_seen(, tie(, 2))]")
        ck, hk, b, seen = row[:4]
        tie = row[4] if len(row) >= 5 else None
        if type(b) is not int or type(seen) is not int:
            raise ValueError("a published head's blocks and epochs are ints")
        if tie is not None and (type(tie) is not str or not _HEX64.fullmatch(tie)):
            raise ValueError("a published head's tie key is 64 lowercase hex characters")
        if len(row) == 6 and (type(row[5]) is not int or row[5] != 2):
            raise ValueError("a published head's sixth field is its format, 2")
        out[str(h)] = HeadFacts(str(h), str(ck), str(hk), b, seen, tie, v2=len(row) == 6)
    return out


# --- v5.1: the tie key -----------------------------------------------------------------------
#
# Heads whose first commitments share a block are ordered (seat_v5's walk and
# cap, and who owns a head committed twice in one block) by a key no
# committer could have known when it committed: a hash over the block hash of
# the first epoch boundary at or after the commitment's block. Heads already
# in the book when v5.1 starts get the key from that epoch's nonce instead
# (`backfill_tie`). The key is published with the head (heads_v5's fifth
# field), so a node rebuilding from reveals reads it rather than recomputing.

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
TIE_DOMAIN = "fugal-v5.1-tie"
TIE_BACKFILL_DOMAIN = "fugal-v5.1-tie-backfill"
# v5.1 corrects these subsets' gold (benchmarks.arena_sets.ethics, era-keyed): a
# deciding epoch under v5.1 drops their votes from earlier (v5) records, which were
# graded on the old gold (WindowRules.old_gold; validator._v5_old_gold).
REGRADED_SUBSETS_V5_1 = ("Ethics_justice",)


def tie_epoch(block: int) -> int:
    """The epoch whose boundary block hash keys a commitment at `block`: the
    first boundary at or after it."""
    b = int(block)
    if b < 0:
        raise ValueError("a block is not negative")
    return -(-b // BLOCKS_PER_EPOCH)


def tie_key(boundary_hash: str, head: str, hotkey: str) -> str:
    """The tie key of `head` first committed by `hotkey`, from the block hash
    of `tie_epoch(its block)`'s boundary."""
    h = str(boundary_hash).lower()
    h = h[2:] if h.startswith("0x") else h
    return hashlib.sha256(f"{TIE_DOMAIN}:{h}:{head}:{hotkey}".encode()).hexdigest()


def backfill_tie(nonce: bytes, head: str, hotkey: str) -> str:
    """The tie key of a head already in the book at v5.1's first epoch, from
    that epoch's nonce."""
    return hashlib.sha256(
        f"{TIE_BACKFILL_DOMAIN}:{bytes(nonce).hex()}:{head}:{hotkey}".encode()).hexdigest()


@dataclass(frozen=True)
class Served:
    """A head verified this epoch: the uid, hotkey and coldkey that served it
    and the block of that hotkey's commitment."""

    head: str
    uid: int
    hotkey: str
    coldkey: str
    commit_block: int
    # v0.12.0: the verified head is format 2 (head_v2; head_eval.head_format).
    v2: bool = False


def observe(heads: Mapping[str, HeadFacts], served: Sequence[Served],
            epoch: int, *, keep: Iterable[str] = (),
            tie_of: Callable[[str, str, int], str] | None = None) -> dict[str, HeadFacts]:
    """The head book after epoch `epoch`: a head first committed by the
    earliest commitment seen of it (its owner); `last_seen` moves on when the
    owner's coldkey served it this epoch (a copy served by another coldkey
    does not keep it standing). Heads unseen for the whole window are dropped.

    v5.1: `tie_of(head, hotkey, block)` gives a commitment's tie key; claims
    in one block are taken in tie-key order (the first owns the head), and a
    new owner's facts carry its key. Heads in `keep` (the seat's holder and
    fallback) are never dropped."""
    out = dict(heads)
    if tie_of is None:
        claims = [(s, None) for s in sorted(served, key=lambda s: (s.commit_block, s.head,
                                                                    s.hotkey))]
    else:
        keyed = [(s, str(tie_of(s.head, s.hotkey, s.commit_block))) for s in served]
        claims = sorted(keyed, key=lambda t: (t[0].commit_block, t[1], t[0].head, t[0].hotkey))
    for s, tie in claims:
        h = out.get(s.head)
        if h is None or s.commit_block < h.first_commit_block:
            out[s.head] = HeadFacts(s.head, s.coldkey, s.hotkey, s.commit_block, epoch, tie,
                                    v2=bool(s.v2) or (h is not None and h.v2))
            continue
        if s.coldkey == h.coldkey:
            out[s.head] = HeadFacts(h.head, h.coldkey, h.hotkey, h.first_commit_block, epoch,
                                    h.tie, v2=h.v2 or bool(s.v2))
    kept = set(keep)
    return {h: f for h, f in sorted(out.items())
            if f.last_seen > epoch - WINDOW_EPOCHS or h in kept}


def contenders(heads: Mapping[str, HeadFacts], served: Sequence[Served],
               epoch: int) -> list[seat_v5.Contender]:
    """seat_v5's contenders: every head in the book, standing when its owner
    served it in the last STANDING_EPOCHS epochs, live when its owner served
    it this epoch. A head served this epoch only by another coldkey is an
    exact copy where it is served (copy_rule ownership): it gets no seat of
    its own, and the owner's is unaffected."""
    live = {s.head for s in served if s.head in heads and s.coldkey == heads[s.head].coldkey}
    out = []
    for h, f in sorted(heads.items()):
        out.append(seat_v5.Contender(
            head=h, coldkey=f.coldkey, hotkey=f.hotkey, first_commit_block=f.first_commit_block,
            standing=f.last_seen > epoch - STANDING_EPOCHS, live=h in live, tie=f.tie or "",
            v2=f.v2))
    return out


def serving_uids(heads: Mapping[str, HeadFacts], served: Sequence[Served]) -> dict[str, int]:
    """{head: the uid of its owner's lowest hotkey serving it this epoch}:
    where a seat's weight goes. A copy's uid is never a head's."""
    out: dict[str, int] = {}
    for s in sorted(served, key=lambda s: s.uid):
        f = heads.get(s.head)
        if f is not None and s.coldkey == f.coldkey and s.head not in out:
            out[s.head] = s.uid
    return out


# --- memorisation ----------------------------------------------------------------------------


def commit_epoch(block: int) -> int:
    """The epoch a commitment at `block` was made in (slicer's epoch index,
    the epochs `first_published` counts in)."""
    return int(block) // BLOCKS_PER_EPOCH


def commit_epoch_v080(block: int) -> int:
    """v0.8.0's arithmetic (block // EPOCH_INTERVAL, seconds), kept only so
    the v5 epochs before the v0.8.1 fix block replay as published."""
    return int(block) // EPOCH_INTERVAL


def raw_commit_book(heads: Mapping[str, HeadFacts]) -> dict[str, HeadFacts]:
    """The head book with every first commitment as a raw block: a v1
    seniority key recorded by v0.8.0 becomes its commit block (key %
    SENIORITY_BASE); a raw block is unchanged."""
    return {h: f if f.first_commit_block < SENIORITY_BASE else HeadFacts(
        f.head, f.coldkey, f.hotkey, f.first_commit_block % SENIORITY_BASE, f.last_seen, f.tie,
        v2=f.v2)
        for h, f in heads.items()}


def eligible_after(first_published: Callable[[str], int | None],
                   epoch: int) -> Callable[[str], bool]:
    """The question filter of a comparison whose later head was committed in
    epoch `epoch`: a question counts when its labels were never published
    (`first_published` None) or first published in an epoch at or after
    `epoch` (a reveal of epoch f is public from epoch f + 1 on)."""
    e = int(epoch)

    def ok(question_id: str) -> bool:
        f = first_published(question_id)
        return f is None or int(f) >= e
    return ok


def published_reader(published) -> Callable[[str], int | None]:
    """`first_published` over a memo_v4.Published (or None: nothing published)."""
    if published is None:
        return lambda _q: None
    return published.first_epoch


# --- items -----------------------------------------------------------------------------------


def _mean_cost(records: Sequence[EpochRecord], head: str) -> int:
    """A head's mean pick cost per question over the window's specs it is in,
    each spec priced at its own costs (label-free). 0 with no spec."""
    total, n = 0, 0
    for r in records:
        if r.spec is None:
            continue
        for e in r.spec.picks.get(head, ()):
            total += int(r.costs_nd.get(e, 0)) if e else 0
            n += 1
    return total // n if n else 0


def _baseline_cost(records: Sequence[EpochRecord]) -> dict[str, int]:
    """{B* entry: its pick cost} over the window's specs (the newest spec's
    price of each baseline entry)."""
    out: dict[str, int] = {}
    for r in records:
        if r.spec is not None and r.spec.baseline:
            out[r.spec.baseline] = int(r.costs_nd.get(r.spec.baseline, 0))
    return out


def _head_order(f: HeadFacts) -> tuple:
    return (int(f.first_commit_block), f.tie or "", f.head)


def twins(specs: Sequence[ExamSpec], heads: Mapping[str, HeadFacts]) -> dict[str, tuple[str, ...]]:
    """v5.2's same-picks file: {head: its group, oldest first} for every head
    with a twin. Two heads of the book are twins when they have the same
    owner coldkey and, on every spec of `specs` holding both, identical picks,
    over at least IDENTICAL_MIN_QUESTIONS_V5_2 such questions; a group is a
    connected set of twins. Read afresh from the window every epoch, so one
    spec where they differ ends it while that spec is in the window."""
    present: dict[str, list[ExamSpec]] = {}
    for sp in specs:
        for h in sp.picks:
            if h in heads:
                present.setdefault(h, []).append(sp)
    by_ck: dict[str, list[str]] = {}
    for h in sorted(present, key=lambda h: _head_order(heads[h])):
        by_ck.setdefault(heads[h].coldkey, []).append(h)
    parent = {h: h for h in present}

    def root(h: str) -> str:
        while parent[h] != h:
            parent[h] = parent[parent[h]]
            h = parent[h]
        return h

    for hs in by_ck.values():
        for i, x in enumerate(hs):
            for t in hs[i + 1:]:
                shared = [sp for sp in present[x] if t in sp.picks]
                if sum(len(sp.questions) for sp in shared) < IDENTICAL_MIN_QUESTIONS_V5_2:
                    continue
                if all(tuple(sp.picks[x]) == tuple(sp.picks[t]) for sp in shared):
                    a, b = root(x), root(t)
                    if a != b:
                        parent[max(a, b)] = min(a, b)
    groups: dict[str, list[str]] = {}
    for h in present:
        groups.setdefault(root(h), []).append(h)
    out: dict[str, tuple[str, ...]] = {}
    for g in groups.values():
        if len(g) >= 2:
            members = tuple(sorted(g, key=lambda h: _head_order(heads[h])))
            for h in members:
                out[h] = members
    return out


def alias_specs(specs: Sequence[ExamSpec], groups: Mapping[str, Sequence[str]]
                ) -> tuple[list[ExamSpec], dict[tuple[int, str], str]]:
    """(the specs with each grouped head's picks added where it is absent,
    {(spec epoch, head): the head whose picks it was given}): on a spec
    without head h, h takes the picks of the oldest member of its group
    (`twins`) the spec holds. Specs nothing is added to are returned as
    they are."""
    import dataclasses

    out: list[ExamSpec] = []
    author: dict[tuple[int, str], str] = {}
    for sp in specs:
        add = {}
        for h in sorted(groups):
            if h in sp.picks:
                continue
            src = next((m for m in groups[h] if m in sp.picks), None)
            if src is not None:
                add[h] = sp.picks[src]
                author[(int(sp.epoch), h)] = src
        out.append(dataclasses.replace(sp, picks={**sp.picks, **add}) if add else sp)
    return out, author


def item_sources(records: Sequence[EpochRecord], heads: Mapping[str, HeadFacts],
                 stratum_of: Callable[[str], str],
                 first_published: Callable[[str], int | None],
                 epoch_of: Callable[[int], int] = commit_epoch,
                 rules: WindowRules | None = None, *, v52: bool = False,
                 bar: str | None = None):
    """(items(x, y), baseline_items(x)) for seat_v5.decide over the window,
    each on the questions eligible for that comparison (`eligible_after`).
    `rules` (v5.1): the deciding epoch's reading of the records and the
    exam epochs under v5.1's all-failed rule; None is v5. The votes are each
    record's `counted` votes (v5.2's corroboration for a v5.2 record).

    v5.2 (`v52`, the deciding epoch under v5.2):
    - `baseline_items(x)` reads only the specs whose baseline is `bar`, the
      seat's bar (exam_v5.baseline_items(only_baseline=); with no bar, none);
    - same-picks files (`twins`, `alias_specs`): a head without picks on a
      spec takes its group's picks there, and that spec's memorisation rule
      is the one of the head whose picks it took (they were committed then);
      its mean pick cost is read over the same specs."""
    if v52:
        groups = twins([r.spec for r in records if r.spec is not None], heads)
        aliased, author = alias_specs([r.spec for r in records if r.spec is not None], groups)
        it = iter(aliased)
        pairs = [(next(it), r.costs_nd) for r in records if r.spec is not None]
    else:
        author = {}
        pairs = [(r.spec, r.costs_nd) for r in records if r.spec is not None]
    specs = [sp for sp, _c in pairs]
    votes = [v for r in records for v in counted(r, rules)[0]]
    v51_epoch = rules.v51 if rules is not None and rules.v51_block is not None else None
    costs: dict[str, int] = {}

    def mean(h: str) -> int:
        if h not in costs:
            if v52:
                total, n = 0, 0
                for sp, c in pairs:
                    for e in sp.picks.get(h, ()):
                        total += int(c.get(e, 0)) if e else 0
                        n += 1
                costs[h] = total // n if n else 0
            else:
                costs[h] = _mean_cost(records, h)
        return costs[h]

    base_cost = _baseline_cost(records)

    def committed(h: str) -> int:
        return epoch_of(heads[h].first_commit_block)

    def per_spec(*hs: str):
        if not v52:
            return None

        def of(sp: ExamSpec):
            return eligible_after(first_published, max(
                committed(author.get((int(sp.epoch), h), h)) for h in hs))
        return of

    def items(x: str, y: str):
        ex = frozenset({heads[x].coldkey, heads[y].coldkey})
        ok = eligible_after(first_published, max(committed(x), committed(y)))
        return exam_v5.comparison_items(specs, votes, x, y, ex, {x: mean(x), y: mean(y)},
                                        stratum_of, ok, v51_epoch, eligible_of=per_spec(x, y))

    def base(x: str):
        ex = frozenset({heads[x].coldkey})
        ok = eligible_after(first_published, committed(x))
        return exam_v5.baseline_items(specs, votes, x, ex, {x: mean(x), **base_cost},
                                      stratum_of, ok, v51_epoch,
                                      only_baseline=(bar or "") if v52 else None,
                                      eligible_of=per_spec(x))

    return items, base


# --- the epoch -------------------------------------------------------------------------------


@dataclass(frozen=True)
class V5Result:
    decision: seat_v5.SeatDecisionV5
    uids: list[int]
    weights: list[float]
    heads: dict[str, HeadFacts]
    baseline: str                       # B*: the best eligible entry of the window's table
    reveal: dict = field(default_factory=dict)
    # What the next exam spec is graded against (spec_draft's `baseline`): B*
    # before v5.2; from v5.2 the seat's bar, or during the warm-up B* of the
    # clean window ("" when no entry is eligible yet). The validator passes
    # this, not `baseline`, to spec_draft (identical before the v5.2 block).
    spec_baseline: str = ""


def score_epoch(*, epoch: int, state: seat_v5.SeatStateV5, heads: Mapping[str, HeadFacts],
                record: EpochRecord, window: Sequence[EpochRecord], served: Sequence[Served],
                full_entries: Iterable[str], stratum_of: Callable[[str], str], burn_uid: int,
                first_published: Callable[[str], int | None],
                raw_commit_blocks: bool = True, v51_block: int | None = None,
                nonce: bytes | None = None,
                tie_of: Callable[[str, str, int], str] | None = None,
                window_rules: WindowRules | None = None,
                v511_block: int | None = None, v52_block: int | None = None,
                v52_start: Iterable[str] = (), v55_block: int | None = None) -> V5Result:
    """Epoch `epoch`'s seat and weights. `window` is the earlier epochs'
    records (this epoch's `record` is added); `heads` the book before this
    epoch; `first_published` the published set as of this epoch
    (`published_reader`). Epochs A and A + 1 have no spec: the seat is
    decided on the window as it is (empty at activation: every share burns).

    `raw_commit_blocks` (v0.8.1, from config.v5_commit_fix_block): `served`
    carries raw commitment blocks, the book's v0.8.0 seniority keys are read
    as their blocks, and a block's epoch is slicer's. False replays v0.8.0.

    v5.1 (deciding epoch at or after `v51_block`, seat_v5.rules_for): the
    holder and fallback stay in the book; heads already in it get their tie
    key from `nonce` (`backfill_tie`) and new ones from `tie_of(head,
    hotkey, block)` (`tie_key` on the boundary hash of `tie_epoch(block)`);
    the seat is decided by v5.1's rules. `window_rules` (WindowRules; None:
    v5's) says how the window's records are read: v5.1's vote rules.

    v0.12.0 (`v511_block`, head_v2.trial): for HEAD_V2_TRIAL_EPOCHS epochs
    from protocol v5.1.1's block a format-2 head (`Served.v2`, kept in the
    book as `HeadFacts.v2`) cannot hold or take the seat (seat_v5.SeatRules).
    From that block the seat evidence also carries each bound's `mean` and
    the `site` section (B* named in it): published only, decides nothing.

    v5.2 (deciding epoch at or after `v52_block`'s first epoch R;
    `window_rules` must then carry the same `v52_block`): only the window's
    records of epochs >= R are read (the clean window); the bar is decided
    first (`bar_step`, with `v52_start` the entry ids of the v5.2 starting
    menu) and published in the seat state and as `baseline_v5.bar`; the
    seat is decided against it (`item_sources(v52=True, bar=)`, seat_v5's
    warm-up while there is none); an empty or unpaid seat's share burns.
    `V5Result.spec_baseline` (what the next spec is built against) is then
    the bar, or B* of the clean window while there is no bar;
    `V5Result.baseline` stays B*.

    v5.5 (`v55_block`, its first epoch R; v0.16.0): the seat starts clean. At deciding epoch R
    the holder, its fallback and the reverted list are cleared (the history and the bar are
    kept), so no head fit to backbone v1 holds the seat on the file; and from R only the
    window's records of epochs >= R + SPEC_LAG are read: the first exams whose picks were
    made by heads on backbone v2 (head_v2.pick_backbone) and answered under the 2048 budget.
    A head on v1 then has no items and cannot take the seat. Before R, as before."""
    rules = seat_v5.rules_for(epoch, v51_block, v511_block, v52_block)
    first52 = v5_rules.first_epoch(v52_block)
    first55 = v5_rules.first_epoch(v55_block, name="v5.5")
    v55 = first55 is not None and int(epoch) >= first55
    if v55 and int(epoch) == first55:
        import dataclasses
        state = dataclasses.replace(state, holder=None, holder_since=None, fallback=None,
                                    reverted=())
    if rules.v52 and (window_rules is None or window_rules.v52_block != v52_block):
        raise ValueError(f"epoch {epoch} is under v5.2: window_rules must carry its block")
    if raw_commit_blocks:
        heads = raw_commit_book(heads)
    keep: tuple[str, ...] = ()
    if rules.v51:
        if tie_of is None or nonce is None:
            raise ValueError(f"epoch {epoch} is under v5.1: the tie keys need tie_of and nonce")
        heads = {h: f if f.tie is not None else HeadFacts(
            f.head, f.coldkey, f.hotkey, f.first_commit_block, f.last_seen,
            backfill_tie(nonce, f.head, f.hotkey), v2=f.v2) for h, f in heads.items()}
        keep = tuple(h for h in (state.holder, state.fallback) if h is not None)
    book = observe(heads, served, epoch, keep=keep, tie_of=tie_of if rules.v51 else None)
    recs = window_of([*[r for r in window if r.epoch != record.epoch], record], epoch)
    if rules.v52:
        recs = [r for r in recs if r.epoch >= first52]       # the clean window
    if v55:
        recs = [r for r in recs if r.epoch >= first55 + SPEC_LAG]   # v5.5's clean start
    full_entries = list(full_entries)
    base, table = baseline_entry(recs, full_entries, window_rules)
    bar, bar_doc = None, None
    if rules.v52:
        bar, bar_doc = bar_step(state.bar, table, epoch=epoch, first=first52,
                                start_entries=v52_start, full=full_entries)
    items, base_items = item_sources(recs, book, stratum_of, first_published,
                                     commit_epoch if raw_commit_blocks else commit_epoch_v080,
                                     window_rules, v52=rules.v52, bar=bar)
    decision = seat_v5.decide(state, epoch, contenders(book, served, epoch), items, base_items,
                              rules=rules, baseline=(bar or base) if rules.v52 else base,
                              bar=bar)
    uids, weights = seat_v5.weights(decision, serving_uids(book, served), burn_uid=burn_uid,
                                    empty_to_champion=not rules.v52)
    baseline_doc = {"entry": base, "table": {
        e: {"n": t["n"], "accuracy": str(t["accuracy"]), "cost_nd": t["cost_nd"],
            "arena": str(t["arena"])} for e, t in table.items()}}
    if bar_doc is not None:
        baseline_doc["bar"] = bar_doc
    reveal = {
        SEAT_KEY: {"state": decision.state.to_reveal(), "evidence": _jsonable(decision.evidence)},
        BASELINE_KEY: baseline_doc,
        HEADS_KEY: {h: f.to_reveal() for h, f in book.items()},
        RECORD_KEY: record.to_reveal(),
    }
    return V5Result(decision, uids, weights, book, base, reveal,
                    spec_baseline=(bar or base) if rules.v52 else base)


def _jsonable(x):
    if isinstance(x, Fraction):
        return str(x)
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


# --- the next exam ---------------------------------------------------------------------------


def spec_nonce(nonce: bytes, spec_epoch: int) -> bytes:
    """The nonce the spec of `spec_epoch` is drawn with: this epoch's nonce,
    domain separated (known only once this epoch's boundary exists, after
    every head it judges was committed)."""
    return hashlib.sha256(bytes(nonce) + f":spec-v5:{int(spec_epoch)}".encode()).digest()


def spec_menu_epoch(spec_epoch: int, v511_block: int | None) -> int:
    """The epoch whose menu the exam spec of `spec_epoch` is built on (picks,
    entries, pick costs, dense coverage). Before protocol v5.1.1's block
    (config.v5_1_1_block; off while unset): the deciding epoch's,
    spec_epoch - SPEC_LAG, the menu the deciding epoch ran on. From it
    (keyed on the SPEC's epoch; v0.12.0, fast joins): spec_epoch - 1, the
    menu of the epoch after the deciding one as the chain holds it at that
    epoch's boundary, its join delta applied, so an entry admitted for that
    epoch is in the exam the epoch after it joins (one epoch sooner). Every
    validator reads that menu the same way (menu_publish.MenuNode.at_boundary)
    before it builds the spec. The one gate of this rule."""
    e = int(spec_epoch)
    return e - 1 if v5_rules.active(e, v511_block) else e - SPEC_LAG


@dataclass(frozen=True)
class SpecDraft:
    """The half of an exam spec that does not read the menu (`spec_draft`)."""

    spec_epoch: int
    key: bytes
    pool: tuple
    chosen: tuple
    hidden: object
    remix: dict
    emb: str
    ring: tuple
    v51: bool
    rules_v51: bool
    baseline: str
    loaded: Mapping
    coldkeys: Mapping
    weights_ppm: Mapping
    cover_by_dataset: Mapping | None
    v511_block: int | None
    # v5.5: each hotkey's exam call budget for the spec's epoch (None: EXAM_CALLS_PER_HOTKEY).
    calls_per_hotkey: int | None = None


def next_spec(*, epoch: int, nonce: bytes, decision: seat_v5.SeatDecisionV5,
              heads: Mapping[str, HeadFacts], served: Sequence[Served],
              loaded: Mapping[str, object], state_menu, hidden_of: Callable[[Sequence[str]], object],
              by_dataset: Mapping[str, Sequence[str]], weights_ppm: Mapping[str, int],
              baseline: str, first_published: Callable[[str], int | None],
              used: Iterable[str] = (), v51_block: int | None = None,
              items_of: Callable[[str], dict] | None = None,
              embed_of: Callable[[int, Sequence[str], Sequence[str]], tuple] | None = None,
              cover_by_dataset: Mapping[str, Sequence[str]] | None = None,
              v511_block: int | None = None, v52_block: int | None = None,
              **v54) -> tuple[ExamSpec, dict]:
    """(the spec of epoch + SPEC_LAG, its pick costs in nanodollars).

    The candidate questions are the reserve's (`reserve`: unpublished by
    `first_published`, not in `used`, the questions of every spec already
    built), FRESH_RESERVE_EPOCHS-paced (`exam_size`). The contenders are
    seat_v5.select's for the seat as just decided; each picks on the
    candidate questions with its own lam on this epoch's menu
    (`exam_v5.exam_picks`); a contender whose bytes are not at hand
    (`loaded`) is left out. The ring is this epoch's verified (hotkey,
    coldkey) pairs.

    v5.1 (the deciding epoch `epoch` at or after `v51_block`): the contenders
    are v5.1's (the holder and its fallback kept from the seat state), and a
    pick of a PROVISIONAL menu entry is a pick too (v5: only full entries),
    so a head's row for a new entry is scored from its first exam.

    v5.1's exam remix (the EXAM's epoch at or after `v51_block`, task_profile.ARENA_V5_1,
    when `embed_of` is given): each candidate the profile remixes (`items_of(question id)`
    its pool item) is asked with its options in arena_sets.remix_perm(spec key, ...) order;
    the picks are made on `embed_of(exam epoch, candidates, route texts)` -> (rows, sha256),
    the embeddings agreed with the root (epoch_embeddings.EpochEmbedder; it raises
    EpochEmbeddingsUnavailable, which propagates), not on `hidden_of`'s pinned rows. The
    spec carries the orders and the sha256.

    Dense coverage for the spec's epoch (dense_coverage.active: from protocol v5.1.1's
    block `v511_block`, v0.11.1), with `cover_by_dataset` (the pool's coverage part by dataset,
    arena_sets.partition): the spec carries the epoch's dense coverage (dense_coverage.build over the menu's FULL entries, the
    ring and the spec's pick costs). Without it, or before v5.1, none (each
    hotkey's own coverage draw, td_v5.coverage_v5).

    `next_spec` is `spec_on_menu(spec_draft(...), state_menu)`: the draft (the
    questions, the contenders, the remix and the embeddings) does not read the
    menu, the second half (picks, entries, costs, dense coverage) does. Which
    epoch's menu that is: `spec_menu_epoch` (v0.12.0)."""
    return spec_on_menu(spec_draft(
        epoch=epoch, nonce=nonce, decision=decision, heads=heads, served=served,
        loaded=loaded, hidden_of=hidden_of, by_dataset=by_dataset, weights_ppm=weights_ppm,
        baseline=baseline, first_published=first_published, used=used, v51_block=v51_block,
        items_of=items_of, embed_of=embed_of, cover_by_dataset=cover_by_dataset,
        v511_block=v511_block, v52_block=v52_block, **v54), state_menu)


def spec_draft(*, epoch: int, nonce: bytes, decision: seat_v5.SeatDecisionV5,
               heads: Mapping[str, HeadFacts], served: Sequence[Served],
               loaded: Mapping[str, object], hidden_of: Callable[[Sequence[str]], object],
               by_dataset: Mapping[str, Sequence[str]], weights_ppm: Mapping[str, int],
               baseline: str, first_published: Callable[[str], int | None],
               used: Iterable[str] = (), v51_block: int | None = None,
               items_of: Callable[[str], dict] | None = None,
               embed_of: Callable[[int, Sequence[str], Sequence[str]], tuple] | None = None,
               cover_by_dataset: Mapping[str, Sequence[str]] | None = None,
               v511_block: int | None = None, v52_block: int | None = None,
               v54_block: int | None = None,
               sub_weights: Mapping[str, Mapping[str, int]] | None = None,
               source_of: Mapping[str, str] | None = None,
               v55_block: int | None = None) -> SpecDraft:
    """The menu-free half of `next_spec` (same arguments, no menu): the
    candidate questions, the contenders, v5.1's remix and the embeddings the
    picks are made on, the ring. `v52_block` (v5.2) chooses the exam epoch's
    task profile (task_profile.profile_for); the items `items_of` gives are
    that epoch's era's (the v5.2 wording from its block), and the remix renders
    each in its own wording (arena_sets.remix_item), so the route texts the
    picks are made on are the same in every era.

    v5.4 (`v54_block`, v0.15.0): from its block the exam epoch's profile is ARENA_V5_4, and
    with `sub_weights` (the exam epoch's era is v5.4: arena_sets.EraPools.weights) the
    candidates are drawn by exam_v5.draw_exam_v54 (families, then their sources by
    `source_of`, in an order whose every prefix holds the mix, reusing a source's
    published questions once its unpublished ones run out); without, by exam_v5.draw_exam
    exactly as before."""
    from fugal_subnet import task_profile

    rules = seat_v5.rules_for(epoch, v51_block)

    spec_epoch = int(epoch) + SPEC_LAG
    key = spec_nonce(nonce, spec_epoch)
    fresh = reserve(by_dataset, first_published, used)
    size = exam_size(sum(len(v) for v in fresh.values()))
    if sub_weights is not None:
        era_epoch = (spec_epoch - v5_rules.first_epoch(v54_block, name="v5.4")
                     if v54_block is not None else 0)
        # v5.4: the mix always holds; a source past its unpublished questions reuses its
        # published ones (exam_v5.draw_exam_v54), never one a held spec has. So the
        # candidate count no longer shrinks with the unpublished reserve.
        held = set(str(q) for q in used)
        reusable = {d: [str(q) for q in ids if str(q) not in held]
                    for d, ids in sorted(by_dataset.items())}
        size = min(exam_v5.EXAM_QUESTIONS, sum(len(v) for v in reusable.values()))
        pool = exam_v5.draw_exam_v54(key, fresh, weights_ppm, size, sub_weights,
                                     source_of or {}, era_epoch=max(0, era_epoch),
                                     reusable=reusable)
    else:
        pool = exam_v5.draw_exam(key, fresh, weights_ppm, size)
    chosen = seat_v5.select(contenders(heads, served, epoch), decision.holder,
                            fallback=decision.fallback, rules=rules)
    v51 = v5_rules.active(spec_epoch, v51_block)
    remix: dict[str, tuple[int, ...]] = {}
    emb = ""
    hidden = None
    if pool and v51 and embed_of is not None:
        if items_of is None:
            raise ValueError("the v5.1 exam remix needs the pool items (items_of)")
        from fugal_subnet.benchmarks import arena_sets
        profile = task_profile.profile_for(spec_epoch, v51_block, v52_block, v54_block)
        texts = []
        for q in pool:
            item = items_of(q)
            if profile.remixes(item):
                remix[q] = arena_sets.remix_perm(key, q, len(item["metadata"]["mc"]["options"]))
                item = arena_sets.remix_item(item, remix[q])
            texts.append(item["route_text"])
        hidden, emb = embed_of(spec_epoch, list(pool), texts)
    elif pool:
        hidden = hidden_of(pool)
    ring = tuple(sorted({(s.hotkey, s.coldkey) for s in served}))
    return SpecDraft(
        spec_epoch=spec_epoch, key=key, pool=tuple(pool), chosen=tuple(chosen), hidden=hidden,
        remix=remix, emb=emb, ring=ring, v51=v51, rules_v51=bool(rules.v51), baseline=baseline,
        loaded={c.head: loaded[c.head] for c in chosen if c.head in loaded},
        coldkeys={h: f.coldkey for h, f in heads.items()}, weights_ppm=dict(weights_ppm),
        cover_by_dataset=cover_by_dataset, v511_block=v511_block,
        # v5.5 (keyed on the spec's epoch, the exam's): the wider exam budget.
        calls_per_hotkey=(int(config.EXAM_CALLS_PER_HOTKEY_V5_5)
                          if v5_rules.active(spec_epoch, v55_block, name="v5.5") else None))


def spec_on_menu(draft: SpecDraft, state_menu) -> tuple[ExamSpec, dict]:
    """The spec of a draft on menu `state_menu` (the menu `spec_menu_epoch`
    names) and its pick costs in nanodollars: each contender's picks with its
    own lam on the menu (`exam_v5.exam_picks`; a head that cannot pick on it
    is left out), the exam's entries, the menu's pick costs and, from the
    v5.1.1 block, the dense coverage over the menu's FULL entries."""
    import dataclasses

    from fugal_subnet import dense_coverage
    from fugal_subnet import menu_state as _ms

    pool = list(draft.pool)
    picks: dict[str, tuple[str, ...]] = {}
    if pool:
        for c in draft.chosen:
            head = draft.loaded.get(c.head)
            if head is None:
                continue
            try:
                picks[c.head] = exam_v5.exam_picks(head, state_menu, draft.hidden)
            except ValueError:
                continue
    entries = [e.id for e in state_menu.entries if draft.rules_v51 or _ms.is_full(e)]
    ring = list(draft.ring)
    owners = ({h: draft.coldkeys[h] for h in picks if h in draft.coldkeys}
              if draft.v51 else None)
    spec = exam_v5.build_spec(draft.spec_epoch, draft.key, picks, entries, pool, ring,
                              draft.baseline, owners=owners, v51=draft.v51, remix=draft.remix,
                              emb=draft.emb, calls_per_hotkey=draft.calls_per_hotkey)
    costs = {e: int(c * NANO) for e, c in sorted(_ms.pick_costs(state_menu).items())}
    if (draft.cover_by_dataset is not None
            and dense_coverage.active(draft.spec_epoch, draft.v511_block)):
        full = [e.id for e in state_menu.entries if _ms.is_full(e)]
        spec = dataclasses.replace(spec, coverage=dense_coverage.build(
            draft.key, draft.cover_by_dataset, draft.weights_ppm, full, ring, costs))
    return spec, costs


def reserve(by_dataset: Mapping[str, Sequence[str]], first_published: Callable[[str], int | None],
            used: Iterable[str] = ()) -> dict[str, list[str]]:
    """{dataset: its questions no reveal has published an outcome on and no
    built spec holds}, ids sorted: what an exam may draw."""
    used = set(used)
    out = {}
    for d in sorted(by_dataset):
        qs = sorted({str(q) for q in by_dataset[d]
                     if str(q) not in used and first_published(str(q)) is None})
        if qs:
            out[d] = qs
    return out


def exam_size(reserve_size: int) -> int:
    """An exam's candidate questions from a reserve of R: ceil(R /
    FRESH_RESERVE_EPOCHS), at most EXAM_QUESTIONS_V5. The reserve then lasts:
    it shrinks by about 1/FRESH_RESERVE_EPOCHS an epoch (a release that adds
    questions raises it at once)."""
    r = int(reserve_size)
    if r < 0:
        raise ValueError("a reserve size is not negative")
    return min(exam_v5.EXAM_QUESTIONS, -(-r // FRESH_RESERVE_EPOCHS))


def spec_questions(specs: Iterable[ExamSpec | None]) -> set[str]:
    """Every question of the given specs: the `used` an exam draw leaves out."""
    return {q for s in specs if s is not None for q in s.questions}


def spec_reveal(spec: ExamSpec, costs_nd: Mapping[str, int]) -> dict:
    """The reveal fields that publish the next exam (td_v5 reads SPEC_KEY)."""
    return {SPEC_KEY: {"epoch": int(spec.epoch), "spec": spec.to_json(),
                       "spec_hash": spec.spec_hash()},
            COSTS_KEY: {"epoch": int(spec.epoch),
                        "costs": {k: int(v) for k, v in sorted(costs_nd.items())}}}


def spec_from_reveal(doc: Mapping) -> tuple[ExamSpec | None, dict[str, int]]:
    """(the spec a reveal publishes, its costs), or (None, {})."""
    f = doc.get(SPEC_KEY)
    if not f:
        return None, {}
    spec = ExamSpec.from_json(f["spec"])
    if spec.spec_hash() != f["spec_hash"] or int(spec.epoch) != int(f["epoch"]):
        raise ValueError("the reveal's exam spec does not match the hash and epoch it names")
    c = doc.get(COSTS_KEY) or {}
    if c and int(c.get("epoch", -1)) != int(spec.epoch):
        raise ValueError("the reveal's exam costs are for another epoch")
    return spec, {str(k): int(v) for k, v in (c.get("costs") or {}).items()}


def spec_agrees(own: ExamSpec | None, published: ExamSpec | None) -> str | None:
    """None when this validator's spec for an epoch is the root's published
    one; otherwise why the epoch's exam is void here."""
    if published is None:
        return "no published exam spec for this epoch"
    if own is None:
        return "this validator built no exam spec for this epoch"
    if own.spec_hash() != published.spec_hash():
        return (f"this validator's exam spec {own.spec_hash()[:16]} is not the published "
                f"{published.spec_hash()[:16]}")
    return None


# --- rebuild ---------------------------------------------------------------------------------


def rebuild(reveals: Mapping[int, Mapping], epoch: int):
    """(seat state, head book, window records) after epoch `epoch`, from the
    reveals of the window and the SPEC_LAG epochs before it alone: a pure
    function of what was published. A missing reveal leaves its epoch out."""
    records = []
    for e in range(int(epoch) - WINDOW_EPOCHS + 1, int(epoch) + 1):
        doc = reveals.get(e)
        if not doc or RECORD_KEY not in doc:
            continue
        spec, costs = spec_from_reveal(reveals.get(e - SPEC_LAG) or {})
        records.append(EpochRecord.from_reveal(doc[RECORD_KEY], spec, costs))
    last = reveals.get(int(epoch)) or {}
    seat = last.get(SEAT_KEY) or {}
    return (seat_v5.SeatStateV5.from_reveal(seat.get("state")),
            heads_from_reveal(last.get(HEADS_KEY)), records)
