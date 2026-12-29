"""Protocol v6's plan: what epoch E+1 runs on, fixed during epoch E (D12, D26; section 8).

THE CUTOFF. At boundary(E+1) - SPEC_CUTOFF_BLOCKS (minute 66 of a 72-minute epoch; minute 60,
SPEC_CUTOFF_BLOCKS_FALLBACK, if the test chain shows the plan is not reliably committed in
time) the root makes ONE pinned chain read: every hotkey's commitment fields (a miner's head
hash in the first, an optional proposal in the second) and coldkey, and the block's hash.
A head whose commitment is not in that read (committed after the cutoff) is not in the plan.

THE PLAN of E+1, one canonical JSON document named by its sha256:

    menu       MenuState(E+1) = menu.step(MenuState(E), the cutoff's inputs): the listing
               the root read (recorded here, so every follower decides the same), the
               proposals in the read, the holder's exam picks over the trailing specs, the
               health and answer lengths read from the trailing votes
    listing    the root's OpenRouter listing of every model it read at the cutoff
    proposals  the proposals of the read: [model, effort, coldkey, hotkey]
    heads      the contenders, [head, owner, hotkey, first commit block, role, recipe]: the
               holder and history slots of the LAST REVEALED seat state (the state after
               E - 1: E's own decision is not public until E's reveal, so it never shows in
               a plan; it applies when E+1 is scored), and one challenger per committing
               hotkey whose owner coldkey serves (has a hotkey in the plan's ring; exact
               copies, the slots' own heads, heads the root could not fetch and heads whose
               file does not load or pick left out). A slot head stays in the plan without a
               fresh commitment (its facts are the ones recorded when it took its slot); one
               the root holds no bytes of cannot be placed (seat.decide then moves a holder
               to the history). `recipe` is, for a slot head, the ciphertext_sha256 of its
               recorded recipe binding in that revealed state ("" otherwise): its TD sends
               that ciphertext for the publisher. No head weights: validators fetch heads
               from the miners' axons.
    draw       the batch's key and cursor (batch.draw: the key is the cutoff hash of the
               first plan on the batch, the cursor the rows earlier plans released), the
               indices of the rows the epoch uses (the prefix of batch.draw that
               exam.build_epoch decides), and the release document's sha256 (the rows, their
               embeddings and salts, published beside the plan)
    exam       ExamSpec(E+1) (exam.build_epoch on the released rows), needed, starved

Nothing in it is derived from head scores (no evidence, no bound, no weight); the holder and
history roles are the revealed seat state every node holds. Every follower recomputes the plan from
its own pinned read at the cutoff, its own seat and coverage state, the listing recorded
here and the heads it fetches, and compares (`verify`).

THE COMMITMENT. By boundary(E+1) - PLAN_COMMIT_BLOCKS the root commits, in the second field of
its commitment (chain_proposals' pattern: the first stays its reveal pointer),

    plan:<epoch id of E+1>:<plan sha256>

No plan field for E+1 means no plan: the epoch is void (nobody is examined, the seat holds,
every share burns). A MINER's second field may carry a proposal: `propose:<model>@<effort>`.

Exact: integers, strings, sorted orders, canonical JSON. Nothing on the v1-v5 path imports
this module.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from fugal_subnet.benchmarks.slicer import epoch_id_for_block
from fugal_subnet.v6 import batch as B
from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import exam as X
from fugal_subnet.v6 import menu as M
from fugal_subnet.v6 import seat as S

FORMAT = "fugal-plan-v6"
PLAN_FIELD_PREFIX = "plan:"
PROPOSE_FIELD_PREFIX = "propose:"
MAX_PLAN_BYTES = 64 * 1024 * 1024
_PLAN_FIELD = re.compile(r"plan:(e\d{8,12}):([0-9a-f]{64})")
_HEX64 = re.compile(r"[0-9a-f]{64}")
PLAN_KEYS = frozenset({"format", "epoch", "cutoff_block", "cutoff_hash", "batch_id",
                       "batch_key", "cursor", "menu", "listing", "proposals", "heads", "drawn",
                       "release_sha256", "exam", "needed", "starved"})


class PlanRefused(ValueError):
    """A plan, field or recomputation that does not agree."""


# --- timing ------------------------------------------------------------------------------------


def cutoff_blocks(blocks_per_epoch: int, *, fallback: bool = False) -> int:
    """Blocks before the boundary the cutoff read is pinned at: SPEC_CUTOFF_BLOCKS (minute
    66), or the fallback (minute 60), on finney's 360-block epoch; on a shorter epoch (a local
    chain) the same fraction of it, at least two blocks more than the commit slack."""
    full = K.SPEC_CUTOFF_BLOCKS_FALLBACK if fallback else K.SPEC_CUTOFF_BLOCKS
    bpe = int(blocks_per_epoch)
    if bpe >= 360:
        return full
    return max(commit_blocks(bpe) + 2, bpe * full // 360)


def commit_blocks(blocks_per_epoch: int) -> int:
    """Blocks before the boundary by which the root's plan commitment is included."""
    bpe = int(blocks_per_epoch)
    return K.PLAN_COMMIT_BLOCKS if bpe >= 360 else max(1, bpe * K.PLAN_COMMIT_BLOCKS // 360)


def cutoff_block(epoch: int, blocks_per_epoch: int, *, fallback: bool = False) -> int:
    """The cutoff block of the plan of `epoch` (its boundary less cutoff_blocks)."""
    return int(epoch) * int(blocks_per_epoch) - cutoff_blocks(blocks_per_epoch, fallback=fallback)


# --- the commitment fields -----------------------------------------------------------------------


def plan_field(epoch: int, plan_sha256: str) -> str:
    if not isinstance(plan_sha256, str) or not _HEX64.fullmatch(plan_sha256):
        raise PlanRefused("a plan hash is 64 lowercase hex digits")
    return f"{PLAN_FIELD_PREFIX}{epoch_id_for_block(int(epoch))}:{plan_sha256}"


def parse_plan_field(value, epoch: int) -> str | None:
    """The plan hash the root's second field names for `epoch`, or None (absent, malformed,
    or another epoch's)."""
    if not isinstance(value, str):
        return None
    m = _PLAN_FIELD.fullmatch(value)
    if m is None or m.group(1) != epoch_id_for_block(int(epoch)):
        return None
    return m.group(2)


def propose_field(entry: str) -> str:
    M.split_id(entry)
    out = PROPOSE_FIELD_PREFIX + entry
    if len(out.encode("ascii")) > 128:
        raise PlanRefused("a proposal field is at most 128 bytes")
    return out


def parse_propose_field(value) -> tuple[str, str] | None:
    """(model, effort) a miner's second field proposes, or None."""
    if not isinstance(value, str) or not value.startswith(PROPOSE_FIELD_PREFIX) \
            or len(value) > 128 or not value.isascii():
        return None
    try:
        return M.split_id(value[len(PROPOSE_FIELD_PREFIX):])
    except ValueError:
        return None


# --- the cutoff read -----------------------------------------------------------------------------


@dataclass(frozen=True)
class Commit:
    """One hotkey's commitment at the cutoff read."""

    hotkey: str
    coldkey: str
    block: int                    # the block of its commitment
    head: str                     # the head hash of the first field ("" when none)
    second: str = ""              # its second field ("" when none)


@dataclass(frozen=True)
class CutoffRead:
    epoch: int                    # the plan's epoch (E+1)
    block: int
    block_hash: str               # hex, the key of the draw, the spec and the admission order
    commits: tuple[Commit, ...]
    # every registered (hotkey, coldkey) at the cutoff block (the ring's chain read);
    # None when the read does not carry it
    registered: tuple[tuple[str, str], ...] | None = None

    def key(self) -> bytes:
        return bytes.fromhex(self.block_hash.removeprefix("0x"))


def proposals(read: CutoffRead) -> list[M.Proposal]:
    """The proposals of the read (a miner's `propose:` field), committed by the cutoff."""
    out = []
    for c in sorted(read.commits, key=lambda c: c.hotkey):
        got = parse_propose_field(c.second) if c.block <= read.block else None
        if got is not None:
            out.append(M.Proposal(model=got[0], effort=got[1], coldkey=c.coldkey,
                                  hotkey=c.hotkey))
    return out


@dataclass(frozen=True)
class HeadInfo:
    """A contender as the plan names it."""

    head: str
    owner: str
    hotkey: str
    first_commit_block: int
    role: str
    recipe: str = ""              # a slot head's recorded ciphertext_sha256 (revealed state)


def contenders(read: CutoffRead, seat: S.SeatState, *, owner_of: Callable[[str], tuple | None],
               first_block_of: Callable[[str], int | None],
               is_copy: Callable[[str, str, str], bool],
               have: Callable[[str], bool], recipes=None,
               ring: Sequence[tuple[str, str]] | None = None,
               known: Mapping[str, tuple[str, int]] | None = None) -> list[HeadInfo]:
    """The plan's contenders (module docstring): the seat's slots, then one challenger per
    committing hotkey. `owner_of(head)` -> (coldkey, hotkey) of its first committer
    (copy_rule.owner); `first_block_of(head)` its first commit block;
    `is_copy(coldkey, head, hotkey)` copy_rule.is_exact_copy; `have(head)` whether the root
    holds the head's bytes; `recipes` the revealed recipe book (a slot head's recorded
    ciphertext hash); `ring` the plan's ring (a challenger's owner must serve in it; None:
    no check); `known` {slot head: (hotkey, first commit block)} recorded when it took its
    slot, used when the copy rule no longer remembers it. Sorted by head."""
    out: dict[str, HeadInfo] = {}
    slot_heads = set()
    hk_of = {}
    known = known or {}
    serving = None if ring is None else {ck for _hk, ck in ring}
    for c in read.commits:
        if c.head:
            hk_of.setdefault(c.head, c.hotkey)
    for role, s in [(X.ROLE_HOLDER, seat.holder)] + [(X.ROLE_HISTORY, h) for h in seat.history]:
        if s is None:
            continue
        slot_heads.add(s.head)
        rec = known.get(s.head)
        fb = first_block_of(s.head)
        if fb is None and rec is not None:
            fb = rec[1]
        if fb is None or not have(s.head):
            continue
        own = owner_of(s.head)
        hk = hk_of.get(s.head) or (own[1] if own else "") or (rec[0] if rec else "")
        b = recipes.get(s.head) if recipes is not None else None
        out[s.head] = HeadInfo(s.head, s.owner, hk, int(fb), role,
                               b.ciphertext_sha256 if b is not None else "")
    for c in sorted(read.commits, key=lambda c: (c.block, c.hotkey)):
        if not c.head or c.block > read.block or c.head in slot_heads or c.head in out:
            continue
        if not _HEX64.fullmatch(c.head) or is_copy(c.coldkey, c.head, c.hotkey):
            continue
        own = owner_of(c.head)
        fb = first_block_of(c.head)
        if own is None or fb is None or not have(c.head):
            continue
        if serving is not None and own[0] not in serving:
            continue
        out[c.head] = HeadInfo(c.head, own[0], c.hotkey, int(fb), X.ROLE_CHALLENGER)
    return [out[h] for h in sorted(out)]


# --- building the plan ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanInputs:
    """Everything a plan is computed from besides the cutoff read."""

    menu: M.MenuState                       # MenuState(E)
    listing: Mapping[str, M.Listing]
    holder_picks: Mapping[str, int]         # trailing DISPLACE_WINDOW_EPOCHS specs
    health: Mapping[str, M.Health]
    out_means: Mapping[str, int]
    seat: S.SeatState                       # the last revealed seat (after E - 1)
    coverage: S.Coverage                    # through epoch E
    ring: tuple[tuple[str, str], ...]       # epoch E's verified (hotkey, coldkey)
    batch_id: str
    batch_count: int
    recipes: object = None                  # the revealed recipe book (recipe.RecipeBook)
    # The batch's place: its key (hex; "" when no earlier plan used this batch, and the
    # cutoff's hash becomes its key) and how many of its rows earlier plans released.
    batch_key: str = ""
    cursor: int = 0
    # B* (seat.bstar): the pilot's labels as a fixed base (seat.seeded_coverage of the pinned
    # file; empty with none pinned) and the B* of the last plan's spec (the node's state).
    bstar_base: S.Coverage = S.Coverage()
    previous_bstar: str = ""

    def key_and_cursor(self, read: CutoffRead) -> tuple[str, int]:
        if not self.batch_key:
            return read.block_hash.removeprefix("0x"), 0
        return self.batch_key, int(self.cursor)


@dataclass(frozen=True)
class Built:
    doc: dict
    release: bytes                          # the release document (rows + embeddings)
    spec: X.ExamSpec
    menu: M.MenuState

    def plan_bytes(self) -> bytes:
        return canonical(self.doc)

    def plan_hash(self) -> str:
        return hashlib.sha256(self.plan_bytes()).hexdigest()


PicksFn = Callable[[str, Sequence[B.Released], M.MenuState], Sequence[str | None]]
"""`picks(head, rows, menu)`: the head's pick on each row (head.picks on the rows' features and
in_tokens), None where it has no row on the menu. ValueError when the head's file does not
load (head.load); KeyError when this node holds no bytes of it."""


def contender_picks(heads: Sequence[HeadInfo], rows: Sequence[B.Released], menu: M.MenuState,
                    picks: PicksFn) -> list[X.Contender]:
    """The exam's contenders: each head's picks on `rows`; a head whose file does not load
    (ValueError) is left out, as is one with no pick on any row. KeyError (no bytes) is the
    caller's."""
    cons = []
    for h in heads:
        try:
            p = picks(h.head, rows, menu)
        except ValueError:
            continue
        c = X.Contender(head=h.head, owner=h.owner, role=h.role,
                        picks=tuple("" if x is None else str(x) for x in p))
        if any(c.picks):
            cons.append(c)
    return cons


def canonical(doc) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _no_float(text: str):
    raise PlanRefused(f"a plan holds no float ({text})")


def build(read: CutoffRead, inp: PlanInputs, heads: Sequence[HeadInfo],
          rows_of: Callable[[Sequence[int]], Sequence[B.Released]], picks: PicksFn,
          *, release_rows: Sequence[B.Released] | None = None) -> Built:
    """The plan of `read.epoch` (module docstring). `rows_of(indices)` gives the drawn rows
    (the root: from the private batch; a follower: from the release, `release_rows`)."""
    epoch = int(read.epoch)
    if inp.menu.epoch != epoch - 1:
        raise PlanRefused(f"the plan of {epoch} steps the menu of {epoch - 1}, "
                          f"not {inp.menu.epoch}")
    props = proposals(read)
    step = M.step_detail(inp.menu, M.StepInputs(
        listing=inp.listing, order_key=read.key(), proposals=props,
        holder_picks=inp.holder_picks, health=inp.health, out_means=inp.out_means))
    menu = step.state
    bstar = S.bstar(inp.coverage, menu.ids(), epoch - 1, base=inp.bstar_base,
                    previous=inp.previous_bstar)
    ring = tuple(sorted(inp.ring))
    bkey, cursor = inp.key_and_cursor(read)
    if release_rows is None:
        n = B.draw_size(len(ring), len(menu.entries))
        drawn = B.draw(bytes.fromhex(bkey), int(inp.batch_count), cursor, n)
        rows = list(rows_of(drawn))
    else:
        rows = list(release_rows)
    pairs = [(r.qid, r.in_tokens) for r in rows]
    cons = contender_picks(heads, rows, menu, picks)
    ee = X.build_epoch(epoch, read.key(), menu.prices(), pairs, cons, bstar, ring)
    released = rows[:ee.needed]
    release = B.release_bytes(inp.batch_id, epoch, released)
    doc = {
        "format": FORMAT, "epoch": epoch, "cutoff_block": int(read.block),
        "cutoff_hash": read.block_hash.removeprefix("0x"), "batch_id": str(inp.batch_id),
        "batch_key": bkey, "cursor": int(cursor),
        "menu": M.to_dict(menu), "listing": M.listing_to_dict(inp.listing),
        "proposals": [[p.model, p.effort, p.coldkey, p.hotkey] for p in props],
        "heads": [[h.head, h.owner, h.hotkey, int(h.first_commit_block), h.role, h.recipe]
                  for h in heads if h.head in {c.head for c in cons}],
        "drawn": [int(r.index) for r in released],
        "release_sha256": hashlib.sha256(release).hexdigest(),
        "exam": json.loads(ee.spec.to_json()), "needed": int(ee.needed),
        "starved": bool(ee.starved),
    }
    return Built(doc=doc, release=release, spec=ee.spec, menu=menu)


# --- reading and checking a plan -----------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """A parsed plan document."""

    doc: dict
    menu: M.MenuState
    listing: dict[str, M.Listing]
    spec: X.ExamSpec
    heads: tuple[HeadInfo, ...]

    @property
    def epoch(self) -> int:
        return int(self.doc["epoch"])

    def plan_hash(self) -> str:
        return hashlib.sha256(canonical(self.doc)).hexdigest()


def parse(raw: bytes, *, plan_sha256: str | None = None) -> Plan:
    """A plan from its canonical bytes (and, when given, the hash its field names)."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_PLAN_BYTES:
        raise PlanRefused("not a v6 plan")
    if plan_sha256 is not None and hashlib.sha256(bytes(raw)).hexdigest() != plan_sha256:
        raise PlanRefused("the plan does not hash to its commitment")
    try:
        doc = json.loads(bytes(raw).decode("ascii"), parse_float=_no_float,
                         parse_constant=_no_float)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise PlanRefused(f"the plan is not JSON ({e})") from None
    if not isinstance(doc, dict) or set(doc) != PLAN_KEYS or doc["format"] != FORMAT:
        raise PlanRefused(f"a plan has exactly the keys {sorted(PLAN_KEYS)}")
    try:
        menu = M.from_dict(doc["menu"])
        listing = M.listing_from_dict(doc["listing"])
        spec = X.ExamSpec.from_json(json.dumps(doc["exam"], sort_keys=True,
                                               separators=(",", ":"), ensure_ascii=True))
        heads = tuple(HeadInfo(str(h), str(o), str(k), int(b), str(r), str(c))
                      for h, o, k, b, r, c in doc["heads"])
    except (ValueError, TypeError, KeyError) as e:
        raise PlanRefused(f"the plan's contents do not parse ({e})") from None
    epoch = doc["epoch"]
    if type(epoch) is not int or menu.epoch != epoch or spec.epoch != epoch:
        raise PlanRefused("the plan's menu and exam are not of its epoch")
    if {(h.head, h.owner, h.role) for h in heads} != set(spec.contenders):
        raise PlanRefused("the plan's heads are not its exam's contenders")
    if not all(type(i) is int for i in doc["drawn"]) or len(doc["drawn"]) != doc["needed"]:
        raise PlanRefused("the plan's draw is not the rows its exam uses")
    if not isinstance(doc["batch_key"], str) or not _HEX64.fullmatch(doc["batch_key"]) \
            or type(doc["cursor"]) is not int or doc["cursor"] < 0:
        raise PlanRefused("the plan's batch key is 64 hex digits and its cursor a count")
    if canonical(doc) != bytes(raw):
        raise PlanRefused("the plan is not in its canonical form")
    return Plan(doc=doc, menu=menu, listing=listing, spec=spec, heads=heads)


def check_release(plan: Plan, release: bytes, table: B.Table) -> list[B.Released]:
    """The plan's released rows, checked: the bytes are the ones the plan names, of its
    batch and epoch, the rows exactly its draw (the batch's keyed order from the plan's
    cursor), each matching its table entry."""
    if plan.doc["cursor"] + len(plan.doc["drawn"]) > table.manifest.count or \
            plan.doc["drawn"] != B.draw(bytes.fromhex(plan.doc["batch_key"]),
                                        table.manifest.count, plan.doc["cursor"],
                                        len(plan.doc["drawn"])):
        raise PlanRefused("the plan's rows are not its batch's draw at its cursor")
    if hashlib.sha256(bytes(release)).hexdigest() != plan.doc["release_sha256"]:
        raise PlanRefused("the release is not the one the plan names")
    batch_id, epoch, rows = B.parse_release(release)
    if batch_id != plan.doc["batch_id"] or epoch != plan.epoch:
        raise PlanRefused("the release is of another batch or epoch")
    B.check_release(table, rows, plan.doc["drawn"])
    return rows


def verify(plan: Plan, read: CutoffRead, inp: PlanInputs, heads: Sequence[HeadInfo],
           rows: Sequence[B.Released], picks: PicksFn, *, available: int) -> list[str]:
    """How this node's own recomputation of the plan differs from the root's ([] when it
    agrees). `rows` are the plan's checked released rows (check_release), `available` how
    many rows of the batch were unused before this epoch. `inp.batch_key` empty means this
    node holds no earlier plan on the batch: it then takes the plan's key and cursor (a node
    that missed a plan rejoins on the next one); otherwise both must continue its own."""
    out = []
    if plan.doc["cutoff_block"] != read.block or plan.doc["cutoff_hash"] != \
            read.block_hash.removeprefix("0x"):
        out.append("the plan's cutoff is not this node's read")
    if not prefix_ok(plan, inp, read):
        out.append("the plan's rows are not a prefix of the epoch's draw")
    if not inp.batch_key:
        inp = _with_place(inp, plan.doc["batch_key"], plan.doc["cursor"])
    try:
        mine = build(read, inp, heads, lambda _i: rows, picks, release_rows=rows)
    except (ValueError, PlanRefused) as e:
        return out + [f"this node cannot rebuild the plan ({e})"]
    why = X.release_ok(X.EpochExam(mine.spec, mine.doc["needed"], mine.doc["starved"]),
                       len(rows), available)
    if why is not None:
        out.append(why)
    for k in sorted(PLAN_KEYS - {"release_sha256", "needed", "starved", "drawn"}):
        if mine.doc[k] != plan.doc[k]:
            out.append(f"the plan's {k} differs from this node's")
    return out


def _with_place(inp: PlanInputs, batch_key: str, cursor: int) -> PlanInputs:
    from dataclasses import replace
    return replace(inp, batch_key=batch_key, cursor=int(cursor))


def draw_of(plan: Plan, inp: PlanInputs, read: CutoffRead) -> list[int]:
    """The indices the draw gives for the plan's epoch from this node's place in the batch
    (the plan's own key and cursor when it holds none); the released prefix must be a
    prefix of them."""
    if not inp.batch_key:
        inp = _with_place(inp, plan.doc["batch_key"], plan.doc["cursor"])
    bkey, cursor = inp.key_and_cursor(read)
    n = B.draw_size(len(inp.ring), len(plan.menu.entries))
    return B.draw(bytes.fromhex(bkey), int(inp.batch_count), cursor, n)


def prefix_ok(plan: Plan, inp: PlanInputs, read: CutoffRead) -> bool:
    d = draw_of(plan, inp, read)
    return plan.doc["drawn"] == d[:len(plan.doc["drawn"])]


def next_place(plan: Plan) -> tuple[str, int]:
    """(batch key, cursor) of the plan after `plan` on the same batch."""
    return plan.doc["batch_key"], int(plan.doc["cursor"]) + len(plan.doc["drawn"])


def check_exam(plan: Plan, rows: Sequence[B.Released], picks: PicksFn, *,
               available: int) -> str | None:
    """Why the plan's exam is not the exam of its own stated inputs, or None: rebuilt on the
    released rows from the plan's heads (their picks from their files), menu, B* and ring
    at the plan's cutoff key, the spec must be the plan's and the release exactly the rows
    it uses (exam.release_ok; `available` the batch's rows unused before the plan). KeyError
    when this node holds no bytes of a listed head (it cannot check)."""
    pairs = [(r.qid, r.in_tokens) for r in rows]
    cons = contender_picks(plan.heads, rows, plan.menu, picks)
    if {c.head for c in cons} != {h.head for h in plan.heads}:
        return "a head the plan lists does not load or picks nothing"
    try:
        ee = X.build_epoch(plan.epoch, bytes.fromhex(plan.doc["cutoff_hash"]),
                           plan.menu.prices(), pairs, cons, plan.spec.bstar, plan.spec.ring)
    except ValueError as e:
        return f"the plan's exam cannot be rebuilt ({e})"
    if ee.spec.to_json() != plan.spec.to_json():
        return "the plan's exam is not the exam of its heads, menu, B* and ring"
    return X.release_ok(ee, len(rows), int(available))
