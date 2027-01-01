"""Protocol v6: a validator's v6 epochs, the state they carry, and the root's plan at the
cutoff. The chain, the store, the miners' axons and the TD quote check are given to it (`IO`),
so everything here runs the same against a real chain, a local one, or the tests' world.

ONE EPOCH E (`run_epoch`), from the v6 activation block on:

    1. the plan of E: the root's `plan:<E>` field read at the boundary, the plan and its
       release fetched by hash, and checked (`read_plan`): its cutoff is the chain's block
       and hash at E's cutoff; its batch key and cursor continue the plan before it (read
       from this node's state, or from the published plans of the epochs it did not see);
       the release is the batch's draw, checked against the batch table; EMBED_CHECK_ROWS
       of its rows re-embedded on this node's CPU (IO.check_rows); and its exam is the exam
       of its own heads, menu, B* and ring (plan.check_exam, when this node holds every
       listed head's file). No plan, or one that does not check, makes E void.
    2. the proofs of E from every serving axon, each quote checked (IO.collect_proofs): the
       ring's work, and the presence of hotkeys outside it
    3. epoch.score: the seat, the weights, B*'s window, the reveal
    4. the weights set, the reveal published, the state saved (the commit point)
    5. the winners due for publishing published (winner-only, after the hold)

THE CUTOFF of E+1 (`cutoff`), during E at minute 66: the root builds plan:<E+1> from its pinned
read and commits it; a follower rebuilds it from its own read and logs how the two differ
(`audit`: the parts that depend on what each node collected, such as the ring, the heads
fetched and B*'s window, are compared and logged; the parts every node can check exactly
are enforced in `read_plan`). A plan that is not committed by the boundary makes E+1 void:
the seat, the ring and the batch's place are carried, every share burns.

THE RING of E+1: every hotkey with a counted proof (work or presence) in either of the last
two non-void epochs, still registered under the same coldkey at the cutoff block. A void
epoch does not change it, and it is part of the saved state.

CATCH-UP (`caught_up`): a follower that did not score E - 1 (or whose state is behind) takes
the state after E - 1 from the root's published reveal of E - 1 once its hold has passed.

THE STATE (one JSON file beside the validator's): the carry (seat, coverage, recipe book,
publish book), the menu of the last plan, the batch's place (its key and cursor after the
plans through `plan_epoch`: batch.draw), the hotkeys present in the last two non-void epochs
(the ring), the facts of the slot heads (their hotkey and first commit block, as the plan
that examined them listed them), and the trailing votes and specs the next menu step reads
(health over HEALTH_WINDOW_EPOCHS, displacement over the specs of the last
DISPLACE_WINDOW_EPOCHS epochs). The first v6 epoch starts from `epoch.initial_carry` (the pilot's
labels seed B*) and the seed menu.

Nothing on the v1-v5 path imports this module.
"""
from __future__ import annotations

import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from dataclasses import field as dc_field
from typing import Protocol

from fugal_subnet.v6 import batch as B
from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import epoch as EP
from fugal_subnet.v6 import exam as X
from fugal_subnet.v6 import menu as M
from fugal_subnet.v6 import plan as P
from fugal_subnet.v6 import seat as S

logger = logging.getLogger(__name__)

STATE_FORMAT = "fugal-v6-node"
MAX_VOTE_WINDOW = 400_000


class IO(Protocol):
    """What a v6 node reads and writes outside itself."""

    def plan_sha_at(self, epoch: int) -> str | None:
        """The plan hash the root's field names for `epoch` at its boundary, or None."""

    def plan_at(self, epoch: int) -> tuple[bytes, bytes] | None:
        """(plan bytes, release bytes) the root's field names for `epoch`, or None."""

    def cutoff_hash(self, epoch: int) -> tuple[int, str]:
        """(block, block hash) of the cutoff of the plan of `epoch`, read from the chain."""

    def table(self, batch_id: str) -> B.Table | None:
        """The batch's verified table (None: it does not verify or cannot be read)."""

    def collect_proofs(self, epoch: int, plan: P.Plan) -> Sequence[EP.ProofV6]:
        """The epoch's proofs from the ring's axons, each quote-verified, coldkeys filled."""

    def uids(self, epoch: int) -> tuple[Mapping[str, int], int]:
        """({hotkey: uid}, burn uid) at the epoch's boundary."""

    def epoch_start_unix(self, epoch: int) -> int:
        """The time of the epoch's boundary block (0 when it could not be read)."""

    def set_weights(self, uids: list[int], weights: list[float]) -> bool: ...

    def publish_reveal(self, epoch: int, data: bytes) -> None: ...

    def publish_heads(self, heads: Sequence[str]) -> None: ...


class RootIO(IO, Protocol):
    """What the root also needs to build and commit a plan."""

    def cutoff_read(self, epoch: int) -> P.CutoffRead: ...

    def listing(self, models: set[str]) -> Mapping[str, M.Listing]:
        """OpenRouter's listing of `models` now (the root records it in the plan)."""

    def rows(self, indices: Sequence[int]) -> Sequence[B.Released]: ...

    def head_known(self, head: str) -> tuple[tuple[str, str] | None, int | None, bool]:
        """(owner (coldkey, hotkey), first commit block, root has its bytes) of a head."""

    def is_copy(self, coldkey: str, head: str, hotkey: str) -> bool: ...

    def picks(self, head: str, rows: Sequence[B.Released], menu: M.MenuState
              ) -> Sequence[str | None]: ...

    def publish_plan(self, epoch: int, plan: bytes, release: bytes) -> None: ...

    def commit_plan(self, epoch: int, field: str) -> bool: ...


@dataclass
class NodeState:
    carry: EP.Carry
    revealed: EP.Carry                       # the carry before the last epoch (plan roles)
    menu: M.MenuState | None                 # the last plan's menu (None before the first)
    last_epoch: int
    votes: list[tuple[int, X.Vote]]          # (epoch, vote), the health window
    specs: list[X.ExamSpec]                  # the displacement window
    batch_id: str = ""
    batch_key: str = ""                      # the batch's keyed order (plan.next_place)
    cursor: int = 0                          # rows of the batch released so far
    plan_epoch: int = -1                     # the place is after the plans through this
                                             # epoch (-1: not known)
    present: tuple[tuple[int, str, str], ...] = ()   # (epoch, hotkey, coldkey), the ring
    slot_facts: dict = dc_field(default_factory=dict)  # slot head -> (hotkey, first block)
    stale: bool = False                      # behind the root: catch up from its reveals
    revealed_known: bool = True              # False after a catch-up: `revealed` stands in

    def to_json(self) -> bytes:
        doc = {"format": STATE_FORMAT, "carry": self.carry.to_dict(),
               "revealed": self.revealed.to_dict(),
               "menu": None if self.menu is None else M.to_dict(self.menu),
               "last_epoch": self.last_epoch,
               "batch_id": self.batch_id, "batch_key": self.batch_key, "cursor": self.cursor,
               "plan_epoch": self.plan_epoch,
               "present": [list(p) for p in self.present],
               "slot_facts": {h: list(f) for h, f in sorted(self.slot_facts.items())},
               "stale": self.stale, "revealed_known": self.revealed_known,
               "votes": [[e, v.qid, v.entry, v.hotkey, v.coldkey, v.y, v.cost_nd,
                          v.completion_tokens, v.failed] for e, v in self.votes],
               "specs": [s.to_json() for s in self.specs]}
        return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()

    @classmethod
    def from_json(cls, raw: bytes) -> NodeState:
        d = json.loads(raw)
        if d.get("format") != STATE_FORMAT:
            raise ValueError(f"not a {STATE_FORMAT} state")
        votes = [(e, X.Vote(epoch=e, qid=q, entry=x, hotkey=h, coldkey=c, y=y, cost_nd=nd,
                            completion_tokens=ct, failed=f))
                 for e, q, x, h, c, y, nd, ct, f in d["votes"]]
        return cls(carry=EP.Carry.from_dict(d["carry"]),
                   revealed=EP.Carry.from_dict(d["revealed"]),
                   menu=None if d["menu"] is None else M.from_dict(d["menu"]),
                   last_epoch=int(d["last_epoch"]), votes=votes,
                   specs=[X.ExamSpec.from_json(s) for s in d["specs"]],
                   batch_id=str(d["batch_id"]), batch_key=str(d["batch_key"]),
                   cursor=int(d["cursor"]), plan_epoch=int(d["plan_epoch"]),
                   present=tuple((int(e), str(h), str(c)) for e, h, c in d["present"]),
                   slot_facts={str(h): (str(k), int(b)) for h, (k, b) in
                               d["slot_facts"].items()},
                   stale=bool(d["stale"]),
                   revealed_known=bool(d.get("revealed_known", True)))

    def ring(self) -> tuple[tuple[str, str], ...]:
        """The hotkeys present in the last two non-void epochs (THE RING), sorted."""
        return tuple(sorted({(h, c) for _e, h, c in self.present}))


def save(path: str, state: NodeState) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(state.to_json())
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load(path: str) -> NodeState | None:
    try:
        with open(path, "rb") as f:
            return NodeState.from_json(f.read())
    except FileNotFoundError:
        return None


def first_state(first_epoch: int, seed_menu: M.MenuState | None,
                pilot: Mapping[tuple[str, str], tuple[int, int]] | None) -> NodeState:
    """The state before the first v6 epoch: the seed menu (D19) as the menu of
    first_epoch - 1 (the root steps it into the first plan; a follower may start with none
    and takes the first plan's)."""
    if seed_menu is not None and seed_menu.epoch != first_epoch - 1:
        raise ValueError("the seed menu is the menu of the epoch before the first v6 epoch")
    carry = EP.initial_carry(first_epoch, pilot)
    return NodeState(carry=carry, revealed=carry, menu=seed_menu,
                     last_epoch=first_epoch - 1, votes=[], specs=[],
                     plan_epoch=first_epoch - 1)


def bstar_base(first_epoch: int, root_dir: str) -> S.Coverage:
    """B*'s fixed base: the pinned pilot labels as the epoch before the first v6 epoch (the
    rows first_state seeds), read and hash-checked from the file; empty with none pinned."""
    return S.seeded_coverage(first_epoch, load_pilot(root_dir) or {})


def load_pilot(root_dir: str) -> dict[tuple[str, str], tuple[int, int]] | None:
    """The pinned pilot labels (constants.PILOT_LABELS_FILE), or None while none is pinned."""
    if not K.PILOT_LABELS_SHA256:
        return None
    with open(os.path.join(root_dir, K.PILOT_LABELS_FILE), "rb") as f:
        return S.parse_pilot_labels(f.read())


# --- one epoch -----------------------------------------------------------------------------------


# How far back a node reads the published plans to find the batch's place.
PLACE_WALK_EPOCHS = K.PAIR_RESET_EPOCHS


@dataclass(frozen=True)
class PlanRead:
    """The plan of an epoch as this node reads it (`read_plan`)."""

    plan: P.Plan | None                     # None: the epoch is void here
    plan_hash: str
    rows: list
    why: str                                # why it is void ("" when it is not)
    place: tuple[str, str, int, int]        # (batch id, key, cursor, plan epoch) after it


def expected_place(io: IO, state: NodeState, plan: P.Plan, epoch: int
                   ) -> tuple[str, int] | None:
    """The (batch key, cursor) the plan of `epoch` must continue from: the place after the
    plan before it on the same batch (this node's own when it holds the place after the
    epochs before; otherwise read from the published plans of the epochs it did not see),
    or, on a new batch, the plan's own cutoff hash and 0. None when this node cannot tell
    (a plan field it cannot read, or nothing known within PLACE_WALK_EPOCHS)."""
    batch_id = plan.doc["batch_id"]
    fresh = (plan.doc["cutoff_hash"], 0)
    known = state.plan_epoch >= 0
    floor = state.plan_epoch if known else epoch - 1 - PLACE_WALK_EPOCHS
    for m in range(epoch - 1, floor, -1):
        sha = io.plan_sha_at(m)
        if sha is None:
            continue                          # no plan that epoch: the place did not move
        got = io.plan_at(m)
        if got is None:
            return None
        try:
            prev = P.parse(got[0], plan_sha256=sha)
        except P.PlanRefused:
            return None
        if prev.epoch != m:
            return None
        return P.next_place(prev) if prev.doc["batch_id"] == batch_id else fresh
    if not known:
        return None
    if state.batch_id == batch_id and state.batch_key:
        return state.batch_key, state.cursor
    return fresh


def read_plan(io: IO, state: NodeState, epoch: int) -> PlanRead:
    """The plan of `epoch`, checked (module docstring, step 1)."""
    held = (state.batch_id, state.batch_key, state.cursor, state.plan_epoch)
    sha = io.plan_sha_at(epoch)
    if sha is None:
        # no plan: the place did not move (and stays unknown when it was)
        return PlanRead(None, "", [], "no plan field for the epoch",
                        held[:3] + (epoch if state.plan_epoch >= 0 else -1,))
    got = io.plan_at(epoch)
    if got is None:
        return PlanRead(None, "", [], "the plan or its release could not be read", held)
    raw, release = got
    try:
        plan = P.parse(raw, plan_sha256=sha)
    except P.PlanRefused as e:
        return PlanRead(None, "", [], f"the plan does not check ({e})", held)
    if plan.epoch != int(epoch):
        return PlanRead(None, "", [], f"the plan is of epoch {plan.epoch}", held)

    def void(why: str, place=None) -> PlanRead:
        return PlanRead(None, "", [], why, place or (plan.doc["batch_id"],
                                                     *P.next_place(plan), epoch))
    want = expected_place(io, state, plan, epoch)
    if want is not None and (plan.doc["batch_key"], plan.doc["cursor"]) != tuple(want):
        return void("the plan's batch key and cursor do not continue the plan before it",
                    (plan.doc["batch_id"], want[0], int(want[1]), epoch))
    if want is None:
        logger.warning("v6 epoch %d: the batch's place before the plan is not known here; "
                       "the plan's is taken", epoch)
    block, bh = io.cutoff_hash(epoch)
    if plan.doc["cutoff_block"] != int(block) or \
            plan.doc["cutoff_hash"] != str(bh).removeprefix("0x"):
        return void("the plan's cutoff is not the chain's block at the epoch's cutoff")
    try:
        table = io.table(plan.doc["batch_id"])
        if table is None:
            return void("no batch table verifies")
        rows = P.check_release(plan, release, table)
    except (ValueError, P.PlanRefused, B.BatchRefused) as e:
        return void(f"the plan does not check ({e})")
    check = getattr(io, "check_rows", None)
    if callable(check):
        why = check(epoch, rows)
        if why:
            return void(f"the released embeddings do not check ({why})")
    picks = getattr(io, "picks", None)
    why = slot_roles_why(state, plan, rows, picks if callable(picks) else None, epoch)
    if why:
        return void(why)
    if callable(picks):
        try:
            why = P.check_exam(plan, rows, picks,
                               available=table.manifest.count - plan.doc["cursor"])
        except KeyError as e:
            why = None
            logger.warning("v6 epoch %d: the plan's exam is not checked here (no file of "
                           "head %s)", epoch, str(e)[:18])
        if why:
            return void(f"the plan's exam does not check ({why})")
    return PlanRead(plan, plan.plan_hash(), rows, "",
                    (plan.doc["batch_id"], *P.next_place(plan), epoch))


def slot_roles_why(state: NodeState, plan: P.Plan, rows: Sequence[B.Released], picks,
                   epoch: int) -> str | None:
    """Why the plan's holder and history roles are not the revealed seat state's, or None.
    The roles come from the revealed state (the carry before the last epoch), which every
    node holds: a head the plan lists as holder or history must hold that slot there, under
    its owner; and every slot head of it that this node can place must be listed, in its
    role. This node can place a slot head when it holds the head's recorded facts and its
    bytes, its file loads, and it picks on at least one of the plan's rows (the conditions
    under which plan.contenders and plan.contender_picks keep it). A head it holds no bytes
    of is not judged here (logged). After a catch-up the revealed state is not known
    exactly, and nothing is checked."""
    if not state.revealed_known:
        logger.warning("v6 epoch %d: the plan's slot roles are not checked here (the state "
                       "was caught up from a reveal)", epoch)
        return None
    seat = state.revealed.seat
    want = {}
    if seat.holder is not None:
        want[seat.holder.head] = (seat.holder.owner, X.ROLE_HOLDER)
    for s in seat.history:
        want.setdefault(s.head, (s.owner, X.ROLE_HISTORY))
    listed = {h.head: h for h in plan.heads}
    for h in plan.heads:
        if h.role in (X.ROLE_HOLDER, X.ROLE_HISTORY) and want.get(h.head) != (h.owner, h.role):
            return f"the plan lists head {h.head[:16]} as {h.role}, not its revealed role"
    for head, (owner, role) in sorted(want.items()):
        h = listed.get(head)
        if h is not None:
            if (h.owner, h.role) != (owner, role):
                return f"the plan lists the {role} head {head[:16]} in another role"
            continue
        if head not in state.slot_facts or picks is None:
            continue
        try:
            got = picks(head, rows, plan.menu)
        except KeyError:
            logger.warning("v6 epoch %d: the plan leaves out the %s head %s, which this node "
                           "holds no file of", epoch, role, head[:16])
            continue
        except ValueError:
            continue                          # its file does not load: not placeable
        if any(x is not None and str(x) for x in got):
            return f"the plan leaves out the {role} head {head[:16]}, which can be placed"
    return None


def _present(state: NodeState, epoch: int, served) -> tuple[tuple[int, str, str], ...]:
    """The ring's record after a non-void `epoch`: its served hotkeys and those of the last
    non-void epoch before it."""
    before = max((e for e, _h, _c in state.present if e < epoch), default=None)
    keep = [p for p in state.present if p[0] == before]
    return tuple(sorted(keep + [(int(epoch), h, c) for h, c in served]))


def _slot_facts(state: NodeState, plan: P.Plan | None, carry: EP.Carry) -> dict:
    """The facts of the slot heads of `carry` and of the state's carry (the next plan's
    roles): those the plan listed, else the ones held."""
    listed = {h.head: (h.hotkey, int(h.first_commit_block))
              for h in (plan.heads if plan is not None else ())}
    out = {}
    for seat in (carry.seat, state.carry.seat):
        for s in seat.slots():
            if s is None:
                continue
            f = listed.get(s.head) or state.slot_facts.get(s.head)
            if f is not None:
                out[s.head] = f
    return out


def _carried(menu: M.MenuState | None, epoch: int) -> M.MenuState | None:
    """The menu carried unchanged through a void epoch, as the menu of that epoch (the next
    plan steps it)."""
    return None if menu is None else replace(menu, epoch=int(epoch))


def run_epoch(state: NodeState, io: IO, epoch: int) -> tuple[NodeState, EP.EpochResult]:
    """One v6 epoch (module docstring). Returns the new state (saved by the caller) and the
    epoch's result."""
    if epoch <= state.last_epoch:
        raise ValueError(f"epoch {epoch} is already scored (last {state.last_epoch})")
    got = read_plan(io, state, epoch)
    plan, plan_hash, rows, why = got.plan, got.plan_hash, got.rows, got.why
    start = io.epoch_start_unix(epoch)
    if plan is not None and int(start) <= 0:
        plan, plan_hash, rows = None, "", []
        why = "the time of the epoch's boundary block could not be read"
    proofs = io.collect_proofs(epoch, plan) if plan is not None else ()
    uid_of, burn = io.uids(epoch)
    res = EP.score(state.carry, EP.EpochInputs(
        epoch=epoch, plan=plan, plan_sha256=plan_hash, rows=rows, proofs=list(proofs),
        uid_of_hotkey=uid_of, burn_uid=burn, epoch_start_unix=int(start),
        verify_quote=getattr(io, "verify_quote", None)))
    if why:
        logger.warning("v6 epoch %d is void: %s", epoch, why)
        res.reveal["void_reason"] = why
    uids, weights = S.weight_vector(res.weights)
    io.set_weights(uids, weights)
    digest = getattr(io, "consensus_digest", None)
    if callable(digest):
        res.reveal["consensus_digest"] = digest()
    io.publish_reveal(epoch, EP.reveal_bytes(res.reveal))
    votes = state.votes + [(epoch, v) for v, _o in res.votes]
    lo = epoch - K.HEALTH_WINDOW_EPOCHS + 1
    votes = [(e, v) for e, v in votes if e >= lo][-MAX_VOTE_WINDOW:]
    specs = state.specs + ([plan.spec] if plan is not None else [])
    specs = [s for s in specs if s.epoch > epoch - K.DISPLACE_WINDOW_EPOCHS]
    batch_id, batch_key, cursor, plan_epoch = got.place
    new = NodeState(carry=res.carry, revealed=state.carry,
                    menu=plan.menu if plan is not None else _carried(state.menu, epoch),
                    last_epoch=epoch, votes=votes, specs=specs,
                    batch_id=batch_id, batch_key=batch_key, cursor=int(cursor),
                    plan_epoch=int(plan_epoch),
                    present=state.present if res.void else _present(state, epoch, res.served),
                    slot_facts=_slot_facts(state, plan, res.carry), stale=state.stale)
    if res.due_heads:
        io.publish_heads(res.due_heads)
    return new, res


def caught_up(state: NodeState, reveal, epoch: int) -> NodeState:
    """The state after epoch - 1 from the root's reveal of it (CATCH-UP): its carry, its
    menu, its votes and its counted proofs (the ring). The batch's place is then read from
    the published plans (plan_epoch -1). The carry before it is not in the reveal; this
    node's own stands in for it, which only its audit of the plan of `epoch` reads."""
    if not isinstance(reveal, Mapping) or reveal.get("epoch") != int(epoch) - 1:
        raise ValueError(f"not the reveal of epoch {int(epoch) - 1}")
    carry = EP.carry_from_reveal(reveal)
    prev = int(epoch) - 1
    votes = [(e, v) for e, v in state.votes if e < prev]
    for v in reveal.get("votes") or ():
        votes.append((prev, X.Vote(epoch=prev, qid=v["qid"], entry=v["entry"],
                                   hotkey=v["hotkey"], coldkey=v["coldkey"], y=v["y"],
                                   cost_nd=v["cost_nd"],
                                   completion_tokens=v["completion_tokens"],
                                   failed=v["failed"])))
    lo = prev - K.HEALTH_WINDOW_EPOCHS + 1
    votes = [(e, v) for e, v in votes if e >= lo][-MAX_VOTE_WINDOW:]
    present = state.present
    if not reveal.get("void"):
        served = [(p["hotkey"], p["coldkey"]) for p in reveal.get("proofs") or ()
                  if p.get("counted")]
        present = _present(replace(state, present=tuple(
            x for x in state.present if x[0] < prev)), prev, served)
    facts = dict(state.slot_facts)
    for h, d in ((reveal.get("seat") or {}).get("evidence") or {}).get("heads", {}).items():
        if "first_commit_block" in d and h not in facts:
            hk = ""
            for p in reveal.get("proofs") or ():
                if p.get("head_sha256") == h:
                    hk = p["hotkey"]
                    break
            facts[h] = (hk, int(d["first_commit_block"]))
    menu = M.from_dict(reveal["menu"]) if reveal.get("menu") else _carried(state.menu, prev)
    return NodeState(carry=carry, revealed=state.carry, menu=menu, last_epoch=prev,
                     votes=votes, specs=[s for s in state.specs if s.epoch < prev],
                     batch_id=state.batch_id, batch_key=state.batch_key, cursor=state.cursor,
                     plan_epoch=-1, present=present, slot_facts=facts, stale=False,
                     revealed_known=False)


# --- the cutoff ----------------------------------------------------------------------------------


def previous_bstar(state: NodeState) -> str:
    """The B* of the last plan this node scored on (the newest spec of the state; a void
    epoch has none, so the plan before it counts); "" before the first plan."""
    return state.specs[-1].bstar if state.specs else ""


def plan_inputs(state: NodeState, listing: Mapping[str, M.Listing],
                ring: Sequence[tuple[str, str]], batch_id: str, batch_count: int,
                bstar_base: S.Coverage | None = None) -> P.PlanInputs:
    if state.menu is None:
        raise ValueError("no menu to step: the seed menu (D19) is missing")
    hp, health, outs = EP.menu_window_inputs(state.menu, [v for _e, v in state.votes],
                                             state.specs)
    same = batch_id == state.batch_id and bool(state.batch_key)
    return P.PlanInputs(menu=state.menu, listing=dict(listing), holder_picks=hp,
                        health=health, out_means=outs, seat=state.revealed.seat,
                        recipes=state.revealed.recipes,
                        coverage=state.carry.coverage, ring=tuple(sorted(ring)),
                        batch_id=batch_id, batch_count=int(batch_count),
                        batch_key=state.batch_key if same else "",
                        cursor=state.cursor if same else 0,
                        bstar_base=S.Coverage() if bstar_base is None else bstar_base,
                        previous_bstar=previous_bstar(state))


def ring_for(state: NodeState, read: P.CutoffRead) -> tuple[tuple[str, str], ...]:
    """THE RING of the plan at `read`: the state's present hotkeys still registered under
    the same coldkey at the cutoff block."""
    ring = state.ring()
    if read.registered is None:
        return ring
    reg = set(read.registered)
    return tuple(r for r in ring if r in reg)


def heads_for(read: P.CutoffRead, state: NodeState, io: RootIO,
              ring: Sequence[tuple[str, str]]) -> list[P.HeadInfo]:
    def owner(h):
        return io.head_known(h)[0]

    def first(h):
        return io.head_known(h)[1]

    def have(h):
        return io.head_known(h)[2]
    return P.contenders(read, state.revealed.seat, owner_of=owner, first_block_of=first,
                        is_copy=io.is_copy, have=have, recipes=state.revealed.recipes,
                        ring=ring, known=state.slot_facts)


def cutoff(state: NodeState, io: RootIO, epoch: int,
           ring: Sequence[tuple[str, str]] | None = None, *,
           batch_id: str, batch_count: int, bstar_base: S.Coverage | None = None) -> P.Built:
    """The root, at the cutoff of `epoch` (= E+1, during E): build, publish and commit the
    plan. The state must be after epoch - 1. `ring` None: THE RING (`ring_for`); the
    first v6 plan is given the last v5 epoch's verified hotkeys."""
    if state.last_epoch != epoch - 1:
        raise ValueError(f"the plan of {epoch} is built after epoch {epoch - 1} is scored "
                         f"(the state is after {state.last_epoch})")
    read = io.cutoff_read(epoch)
    ring = ring_for(state, read) if ring is None else tuple(sorted(ring))
    models = {e.model for e in (state.menu.entries if state.menu else ())} | {
        p.model for p in P.proposals(read)}
    inp = plan_inputs(state, io.listing(models), ring, batch_id, batch_count, bstar_base)
    built = P.build(read, inp, heads_for(read, state, io, ring), io.rows, io.picks)
    io.publish_plan(epoch, built.plan_bytes(), built.release)
    if not io.commit_plan(epoch, P.plan_field(epoch, built.plan_hash())):
        logger.error("v6: the plan of %d was not committed", epoch)
    return built


def audit(state: NodeState, io: RootIO, epoch: int,
          ring: Sequence[tuple[str, str]] | None = None, *, batch_count: int,
          bstar_base: S.Coverage | None = None) -> list[str]:
    """A follower, once the root's plan of `epoch` is published: how its own recomputation
    differs ([] when it agrees). Logged: what is enforced is read_plan's."""
    if state.menu is None:
        return ["no menu yet to recompute the plan from (the seed menu or a first plan)"]
    got = io.plan_at(epoch)
    if got is None:
        return ["no plan published"]
    raw, release = got
    try:
        plan = P.parse(raw)
        table = io.table(plan.doc["batch_id"])
        if table is None:
            return ["no batch table verifies"]
        rows = P.check_release(plan, release, table)
    except (ValueError, P.PlanRefused, B.BatchRefused) as e:
        return [f"the plan does not check ({e})"]
    read = io.cutoff_read(epoch)
    ring = ring_for(state, read) if ring is None else tuple(sorted(ring))
    inp = plan_inputs(state, plan.listing, ring, plan.doc["batch_id"], batch_count,
                      bstar_base)
    _key, cursor = (inp.batch_key, inp.cursor) if inp.batch_key else (
        plan.doc["batch_key"], plan.doc["cursor"])
    return P.verify(plan, read, inp, heads_for(read, state, io, ring), rows, io.picks,
                    available=int(batch_count) - int(cursor))
