"""Protocol v5.1: dense coverage (INVARIANTS.md, "v5.1: dense coverage").

Before v5.1 each hotkey labels COVERAGE_CALLS_V5 cells of its own: questions
of the pool's coverage part drawn under its private nonce, each sent to ONE
entry by the menu's coverage shares (td_v5.coverage_v5). Every entry's
accuracy is then measured on a different random set of questions, and a
question carries the outcome of one or two entries at most, which is a poor
picture of "which entry wins on which question".

From the v5.1 block the root's exam spec carries the epoch's coverage as a
global, dense set (`ExamSpec.coverage`): K questions of the coverage part,
each labelled by EVERY full entry of the menu the spec was built on. The call
budget is unchanged (COVERAGE_CALLS_V5 per hotkey of the ring, under the same
per-hotkey spend cap, EXPLORE_COVERAGE_SPEND_CAP_USD_V4); only its layout
changes:

1. **Questions.** K = floor(COVERAGE_CALLS_V5 x hotkeys / full entries),
   drawn from the coverage part on the RouterArena mix by exam_v5.draw_exam
   under `coverage_key(spec key)` (domain separated from the exam's draw).
2. **Cells.** (q, e) for every drawn question and every full entry; each
   cell gets ONE hotkey (a coverage cell has one label, as before).
3. **Assignment.** The i-th drawn question's entries, dearest first (pick
   cost, then id), go to the sorted ring's hotkeys from offset (base + i),
   base keyed per epoch, each cell to the next hotkey under its call budget:
   the dearest entry of successive questions lands on successive hotkeys,
   and the base moves every epoch, so who pays for the dear entries rotates.
4. **Spend.** If any hotkey's expected spend (its cells' pick costs) is over
   the cap, K drops by one until none is (down to no dense set).

New (provisional) entries are not in the dense set: a hotkey keeps its
scattered coverage cells on provisional entries (td_v5.coverage_v5 filtered
to them), so the join gates still get their labels in the join epoch.
v0.12.0 (with a dense spec): it also keeps them on a NEWLY FULL entry until
the menu counts PROPOSAL_USEFUL_MIN_PAIRS of its exploration pairs
(`keeps_drawn`), so an entry the gates just decided is not left with no
coverage label in the epochs before a spec built on its full menu covers it.

Pure and deterministic: keyed hashes, sorted orders, integers.
"""
from __future__ import annotations

import hashlib
import hmac
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction

from fugal_subnet import config

COVERAGE_CALLS = int(config.COVERAGE_CALLS_V5)
NANO = 1_000_000_000
# The per-hotkey expected spend cap of coverage, in nanodollars (v4's cap).
SPEND_CAP_ND = int(Fraction(str(config.EXPLORE_COVERAGE_SPEND_CAP_USD_V4)) * NANO)
DOMAIN = b":coverage-v5.1"


def active(epoch: int, v511_block: int | None) -> bool:
    """Whether epoch `epoch`'s exam carries dense coverage (keyed on the
    SPEC's epoch for the spec, on a vote's epoch for B*'s reading): from the
    first epoch at or after protocol v5.1.1's block (v0.11.1,
    config.v5_1_1_block); off while it is unset. The one gate of this rule."""
    from fugal_subnet import v5_rules

    return v5_rules.active(int(epoch), v511_block)


def keeps_drawn(entry) -> bool:
    """v0.12.0: whether a hotkey keeps its drawn (scattered) coverage cells on
    menu entry `entry` (a menu_state.Entry) beside a dense spec's cells: it is
    provisional (the join gates' labels), or it is NEWLY FULL, i.e. it joined
    by a proposal (scored_from after joined_epoch; a seed entry has them
    equal), is at its first revision, and the menu's published count of its
    exploration pairs (`explore_pairs`, refreshed every MENU_REFRESH_EPOCHS)
    is under menu_state.PROPOSAL_USEFUL_MIN_PAIRS, the labels an entry needs
    before the gates compare a new entry with it. A function of the epoch's
    menu alone, so the TD and every validator keep the same cells. Used only
    with a dense spec (from dense_coverage.active's block)."""
    from fugal_subnet import menu_state as ms

    if entry.provisional:
        return True
    return (int(entry.rev) == 1 and int(entry.scored_from) > int(entry.joined_epoch)
            and int(entry.explore_pairs) < ms.PROPOSAL_USEFUL_MIN_PAIRS)


def coverage_key(spec_key: bytes) -> bytes:
    """The key the dense set is drawn and assigned with: the spec's key,
    domain separated (post-commitment, as the spec's)."""
    return hashlib.sha256(bytes(spec_key) + DOMAIN).digest()


def _base(key: bytes, n: int) -> int:
    d = hmac.new(key, b"cov-base", hashlib.sha256).digest()
    return int.from_bytes(d[:8], "big") % n


def _place(key: bytes, questions: Sequence[str], entries: Sequence[str],
           hotkeys: Sequence[str], costs_nd: Mapping[str, int],
           calls: int, cap_nd: int) -> tuple[tuple[str, str, str], ...] | None:
    """The cells of `questions` x `entries` on `hotkeys`, or None when they do
    not fit the call budget or the spend cap."""
    n = len(hotkeys)
    load = dict.fromkeys(hotkeys, 0)
    spend = dict.fromkeys(hotkeys, 0)
    out: list[tuple[str, str, str]] = []
    base = _base(key, n)
    for i, q in enumerate(questions):
        off = (base + i) % n
        for j, e in enumerate(entries):
            for i in range(n):
                hk = hotkeys[(off + j + i) % n]
                if load[hk] < calls:
                    load[hk] += 1
                    spend[hk] += int(costs_nd.get(e, 0))
                    out.append((q, e, hk))
                    break
            else:
                return None
    if any(s > cap_nd for s in spend.values()):
        return None
    return tuple(sorted(out))


def build(spec_key: bytes, cover_by_dataset: Mapping[str, Sequence[str]],
          weights_ppm: Mapping[str, int], entries: Iterable[str],
          ring: Iterable[tuple[str, str]], costs_nd: Mapping[str, int], *,
          calls_per_hotkey: int = COVERAGE_CALLS,
          spend_cap_nd: int = SPEND_CAP_ND) -> tuple[tuple[str, str, str], ...]:
    """The epoch's dense coverage cells, ((question, entry, hotkey), ...)
    sorted: K questions x every entry of `entries` (the FULL entries of the
    spec's menu), each cell to one hotkey of `ring` ((hotkey, coldkey)
    pairs). `costs_nd` is each entry's pick cost in nanodollars (the spec's
    costs). () when there is no hotkey, no entry or no budget."""
    key = coverage_key(spec_key)
    hotkeys = sorted({str(h) for h, _c in ring})
    costs = {str(e): int(c) for e, c in costs_nd.items()}
    ents = sorted({str(e) for e in entries}, key=lambda e: (-costs.get(e, 0), e))
    if not hotkeys or not ents or calls_per_hotkey <= 0:
        return ()
    k = (int(calls_per_hotkey) * len(hotkeys)) // len(ents)
    if k <= 0:
        return ()
    from fugal_subnet.exam_v5 import draw_exam
    qs = draw_exam(key, cover_by_dataset, weights_ppm, k)
    for size in range(len(qs), 0, -1):
        got = _place(key, qs[:size], ents, hotkeys, costs, int(calls_per_hotkey),
                     int(spend_cap_nd))
        if got is not None:
            return got
    return ()


def cells_for(coverage: Iterable[Sequence[str]] | None, hotkey: str) -> list[tuple[str, str]]:
    """The dense cells (question, entry) a hotkey labels, sorted."""
    hk = str(hotkey)
    return sorted((str(q), str(e)) for q, e, h in (coverage or ()) if str(h) == hk)


def questions(coverage: Iterable[Sequence[str]] | None) -> list[str]:
    """The dense set's questions, sorted."""
    return sorted({str(q) for q, _e, _h in (coverage or ())})
