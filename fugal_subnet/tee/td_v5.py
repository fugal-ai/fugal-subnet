"""Protocol v5, the TD side (~/projects/fugal-v2-handoff/v5/DESIGN.md sections 5 and 7).

What a miner's TD does in a v5 epoch. v5 keeps v4's menu machinery (the
live menu, read and checked by `td_v4.V4Session` exactly as under v4) and
replaces its challenge and its random exploration with two kinds of calls:

1. **Exam cells.** The root publishes epoch E's exam spec (`exam_v5.ExamSpec`)
   in its reveal of E - SPEC_LAG. At E's boundary the TD reads the newest
   root reveal named by the root's on-chain commitment, checks its bytes
   against the committed sha256 and its epoch, parses the spec, checks the
   spec's own hash, and calls exactly the (question, entry) cells the spec
   assigns to this hotkey (`exam_v5.assigned_cells`). The TD makes no picks
   and needs no head but its own (which the proof binds, as before): the
   cells are the union of every contender's differing picks, which every
   validator recomputes from the same published inputs.
2. **Coverage cells.** COVERAGE_CALLS cells of the pool's coverage part,
   drawn for this hotkey (`coverage_v5`): the training labels that let a new
   or unpicked entry be learned at all. With dense coverage (the spec's
   `coverage`, dense_coverage; `coverage_plan`), the spec's dense cells
   assigned to this hotkey instead, plus its drawn cells on provisional
   entries only.

Every v5 call is on the v5 pool (benchmarks/arena_sets.py), sent the
question's templated prompt and graded by graders_arena (`grade_y`).

The first SPEC_LAG epochs from the activation are coverage only: no reveal
before them can carry a spec. An epoch whose spec cannot be read or checked
is coverage only too (logged), never an exam of cells the TD could not
verify.

Timing: exam and coverage calls are started in that order and none is
started more than EXAM_BUDGET_S after the first call (`not_started`), and
each call is held to at most EXAM_CALL_DEADLINE_S, so the proof is ready
before the validators' collection at boundary + EPOCH_COLLECT_FRACTION of
the epoch whatever an entry's host does.

v4's challenge is not part of v5: `gate_challenge` makes a v4 challenge
policy (the miner's --v4-challenge) answer nothing from the v5 activation,
with a log line.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass

from fugal_subnet import config
from fugal_subnet.reveal_sync import MAX_REVEAL_BYTES

logger = logging.getLogger(__name__)

# The v5 constants this module reads (fugal_subnet/config.py, the v5 block).
SPEC_LAG = int(config.SPEC_LAG_V5)
COVERAGE_CALLS = int(config.COVERAGE_CALLS_V5)
Y_SCALE = int(config.Y_SCALE_V5)
# No exam or coverage call is started later than this after the epoch's first
# call, and none waits longer than EXAM_CALL_DEADLINE_S: the last reply is in
# by about 30 minutes after the first call, inside the 36-minute window to the
# validators' collection (boundary + 0.5 of a 360-block epoch).
EXAM_BUDGET_S = float(config.EXAM_BUDGET_S_V5)
EXAM_CALL_DEADLINE_S = int(config.EXAM_CALL_DEADLINE_S_V5)

# Where the root's reveal of E - SPEC_LAG carries epoch E's spec:
# {"epoch": E, "spec": <ExamSpec.to_json()>, "spec_hash": <ExamSpec.spec_hash()>}.
REVEAL_SPEC_KEY = "exam_spec_v5"
MAX_SPEC_REVEAL_BYTES = MAX_REVEAL_BYTES

# The call kinds of a v5 epoch, in the order they are started.
EXAM_KINDS = ("exam", "coverage")


def _exam_v5():
    """The exam module (fugal_subnet/exam_v5.py: ExamSpec, assigned_cells)."""
    from fugal_subnet import exam_v5
    return exam_v5


def _hex64(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def exam_spec_from_reveal(raw: bytes, epoch_id: str, sha256: str):
    """The exam spec a root reveal carries (`REVEAL_SPEC_KEY`), or None when
    it carries none. The bytes must hash to the `sha256` the root committed
    and be the reveal of `epoch_id`, and the spec's recomputed hash must be
    the one the reveal names; otherwise ValueError."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_SPEC_REVEAL_BYTES:
        raise ValueError("not a reveal's bytes")
    if hashlib.sha256(bytes(raw)).hexdigest() != sha256:
        raise ValueError("the bytes are not the reveal the root committed")
    doc = json.loads(bytes(raw))
    if not isinstance(doc, dict) or doc.get("epoch_id") != epoch_id:
        raise ValueError(f"the bytes are not the reveal of {epoch_id}")
    field = doc.get(REVEAL_SPEC_KEY)
    if field is None:
        return None
    if (not isinstance(field, dict) or set(field) != {"epoch", "spec", "spec_hash"}
            or type(field["epoch"]) is not int or not isinstance(field["spec"], str)
            or not _hex64(field["spec_hash"])):
        raise ValueError(f"the reveal's {REVEAL_SPEC_KEY} is not an exam spec record")
    spec = _exam_v5().ExamSpec.from_json(field["spec"])
    if spec.spec_hash() != field["spec_hash"]:
        raise ValueError("the reveal's exam spec does not hash to the hash it names")
    if int(spec.epoch) != field["epoch"]:
        raise ValueError("the reveal's exam spec is not for the epoch it names")
    return spec


@dataclass(frozen=True)
class ExamTask:
    """Epoch `epoch`'s exam as this TD answers it: the root's spec, its hash
    (bound into the proof) and this hotkey's assigned cells, (question id,
    entry id), sorted."""

    epoch: int
    spec: object
    spec_hash: str
    cells: tuple[tuple[str, str], ...]


class ExamPolicy:
    """This TD's exam in epoch E, or None for a coverage-only epoch.

    `read_spec(E)` returns (k, spec or None) from the newest root reveal
    verified at E's boundary (`exam_spec_from_reveal`), k its epoch; None
    when the root has no commitment; it raises when the chain or the reveal
    cannot be read. The epoch's spec is the one in the reveal of
    E - SPEC_LAG: any other newest reveal means no exam this epoch."""

    def __init__(self, *, first_epoch: int, hotkey: str,
                 read_spec: Callable[[int], tuple[int, object | None] | None]):
        if not hotkey:
            raise ValueError("an exam is answered for a hotkey")
        self.first_epoch = int(first_epoch)
        self.hotkey = hotkey
        self.read_spec = read_spec

    def __call__(self, epoch: int) -> ExamTask | None:
        epoch = int(epoch)
        if epoch < self.first_epoch:
            raise ValueError(f"epoch {epoch} is before the first v5 epoch {self.first_epoch}")
        if epoch < self.first_epoch + SPEC_LAG:
            logger.info("Epoch %d: the first %d v5 epochs are coverage only (no reveal before "
                        "them carries an exam spec)", epoch, SPEC_LAG)
            return None
        want = epoch - SPEC_LAG
        try:
            got = self.read_spec(epoch)
        except Exception as e:  # noqa: BLE001 - coverage only this epoch; logged
            logger.warning("Epoch %d: the exam spec could not be read (%s): coverage only this "
                           "epoch", epoch, type(e).__name__)
            return None
        if got is None or int(got[0]) != want:
            logger.warning("Epoch %d: the root's newest reveal at the boundary is not of epoch "
                           "%d: no exam spec, coverage only this epoch", epoch, want)
            return None
        spec = got[1]
        if spec is None:
            logger.warning("Epoch %d: the root's reveal of epoch %d carries no exam spec: "
                           "coverage only this epoch", epoch, want)
            return None
        if int(spec.epoch) != epoch:
            logger.warning("Epoch %d: the exam spec in the reveal of epoch %d is for epoch %d: "
                           "coverage only this epoch", epoch, want, int(spec.epoch))
            return None
        cells = tuple(sorted((str(q), str(e))
                             for q, e in _exam_v5().assigned_cells(spec, self.hotkey)))
        return ExamTask(epoch=epoch, spec=spec, spec_hash=spec.spec_hash(), cells=cells)


def gate_challenge(policy, first_v5_epoch: int):
    """A v4 challenge policy (td_v4.ChallengePolicy, or None) that answers
    nothing from the v5 activation on: v5 has no challenge. The operator's
    --v4-challenge options become no-ops there, said once in the log."""
    first = int(first_v5_epoch)
    said = [False]

    def gated(epoch: int):
        if int(epoch) >= first:
            if policy is not None and getattr(policy, "size", 0) and not said[0]:
                said[0] = True
                logger.info("Protocol v5 from epoch %d: there is no challenge; the --v4-challenge "
                            "options are not used", first)
            return None
        return None if policy is None else policy(epoch)
    return gated


def coverage_v5(nonce: bytes, pool: list[dict], excluded_ids: set[str], state, hotkey: str,
                index=None) -> dict[str, str]:
    """This hotkey's coverage cells, {question id: entry id}: COVERAGE_CALLS
    questions of the v5 pool's COVERAGE part (arena_sets.in_coverage; never an
    exam question, so coverage labels never shrink the exam's reserve), drawn
    on the RouterArena mix by exam_v5.draw_exam under this hotkey's private
    nonce (exploration.private_nonce), outside `excluded_ids`, each sent to an
    entry by the menu's coverage shares (epoch_plan.explore_shares_v4(state).
    coverage, explore_weights.assign_by_share under exploration.coverage_nonce).
    The coverage part is reused freely: it trains routers and decides no
    comparison. Every validator draws the same. `index` is unused (kept for
    the callers' signature)."""
    from fugal_subnet import epoch_plan
    from fugal_subnet.benchmarks import arena_sets
    from fugal_subnet.exploration import coverage_nonce, private_nonce
    from fugal_subnet.explore_weights import assign_by_share

    del index
    n = COVERAGE_CALLS
    if not hotkey or n <= 0:
        return {}
    excluded = {str(q) for q in excluded_ids}
    by_id = {str(q["question_id"]): q for q in pool}
    _exam, cover = arena_sets.partition(pool)
    cover = {d: [q for q in ids if q not in excluded] for d, ids in cover.items()}
    mine = private_nonce(nonce, hotkey)
    chosen_ids = _exam_v5().draw_exam(mine, cover, arena_sets.weights_ppm(), n)
    if not chosen_ids:
        return {}
    shares = epoch_plan.explore_shares_v4(state)
    return assign_by_share(coverage_nonce(mine), [by_id[q] for q in chosen_ids], shares.coverage)


def coverage_plan(nonce: bytes, pool: list[dict], excluded_ids: set[str], state, hotkey: str,
                  spec=None, index=None) -> tuple[list[tuple[str, str]], dict[str, str]]:
    """(dense cells, scattered cells) this hotkey labels as coverage.

    Before v5.1, or with no spec, or a spec without dense coverage
    (`ExamSpec.coverage` None): no dense cells and `coverage_v5`'s draw.
    With the spec's dense coverage (v5.1, dense_coverage): the spec's cells
    assigned to this hotkey whose question is in the pool and whose entry is
    on the epoch's menu (as exam cells: an entry retired since the spec was
    built is not called), and of `coverage_v5`'s draw only the cells on
    PROVISIONAL entries (a new entry's join labels) and, v0.12.0, on NEWLY
    FULL entries still under PROPOSAL_USEFUL_MIN_PAIRS pairs
    (dense_coverage.keeps_drawn), less any (question, entry) cell this
    hotkey already labels as a dense cell (each cell is answered once). The
    TD and every validator call this one function."""
    scattered = coverage_v5(nonce, pool, excluded_ids, state, hotkey, index=index)
    dense_cov = getattr(spec, "coverage", None) if spec is not None else None
    if dense_cov is None:
        return [], scattered
    from fugal_subnet import dense_coverage

    in_pool = {str(q["question_id"]) for q in pool}
    on_menu = set(state.ids())
    kept = {e.id for e in state.entries if dense_coverage.keeps_drawn(e)}
    dense = [(q, e) for q, e in dense_coverage.cells_for(dense_cov, hotkey)
             if q in in_pool and e in on_menu]
    mine = set(dense)
    return dense, {q: e for q, e in scattered.items() if e in kept and (q, e) not in mine}


def grade_y(question: dict, text: str) -> int:
    """One reply's label, an integer 0..Y_SCALE: the pinned arena grader
    (graders_arena.grade, RouterArena's metrics; METEOR is fractional). A code
    question (its metadata carries a graders_code checker) is graded in the
    code sandbox, which must have passed its self-test, as v3's code questions
    are (harness.require_code_sandbox)."""
    from fugal_subnet import graders_arena

    code = bool((question.get("metadata") or {}).get("checker"))
    if code:
        from fugal_subnet.tee.harness import require_code_sandbox
        require_code_sandbox()
    y = graders_arena.grade(question, text, allow_exec=code)
    if type(y) is not int or not 0 <= y <= Y_SCALE:
        raise ValueError(f"an arena grade is an int on 0..{Y_SCALE}, got {y!r}")
    return y


# --- the epoch's inputs, as the harness takes them ------------------------------------------


@dataclass(frozen=True)
class V5EpochInputs:
    """Everything a v5 epoch needs: the v4 inputs that give its menu (never
    with a challenge) and its exam (None: coverage only)."""

    epoch: int
    v4: object                       # td_v4.V4EpochInputs, challenge None
    exam: ExamTask | None
    pool: tuple = ()                 # the v5 pool (arena_sets), every v5 call's question
    budget_s: float = EXAM_BUDGET_S
    call_deadline_s: int = EXAM_CALL_DEADLINE_S
    # The epoch's task profile's answer budget (task_profile; None: each entry's max_tokens).
    answer_budget: int | None = None
    # v0.12.0 (head_v2.active: from protocol v5.1.1's block): the head is read
    # under the v2 rules (format 2 accepted, every head's rows capped), as
    # every validator reads it (tee/verify.expected_v5).
    head_v2_rules: bool = False
    head_v2_hidden_max: int | None = None
    # v0.16.0 (v5.5, head_v2.proof_backbones): the backbones the head may name (None: v1
    # alone, as before), as every validator reads it (tee/verify.expected_v5).
    head_backbones: tuple | None = None

    def menu(self):
        return self.v4.menu()


class V5Session:
    """A miner's v5 state across epochs: its v4 session (the menu it last
    accepted, read and checked as under v4) and its exam policy."""

    def __init__(self, *, v4_session, exam: ExamPolicy, first_epoch: int,
                 protocol_of=None, blocks_per_epoch: int | None = None, pool=(),
                 v51_block: int | None = None, v511_block: int | None = None,
                 v52_block: int | None = None, v53_block: int | None = None,
                 v54_block: int | None = None, added_v5_4=None, excluded_v5_4=(),
                 v55_block: int | None = None):
        self.v4 = v4_session
        # v0.16.0: protocol v5.5's block (the answer budget, the head's backbones and the
        # exam's call budget; config.v5_5_block).
        self.v55_block = v55_block
        # v0.12.0: protocol v5.1.1's block (head_v2.active: the head rules).
        self.v511_block = v511_block
        self.v53_block = v53_block
        self.exam = exam
        # The v5.1 pool (loader.load_pool(5), verified against both manifests):
        # the exam cells' and coverage's questions. Each epoch reads the pool
        # of its era (arena_sets.era_of: the v5 view before the v5.1 block,
        # with v5's gold and caps), so coverage draws and grades are a v5
        # node's until the block. The v4 session keeps the v3 pool its menu
        # plan draws on.
        # v5.2: with a v5.2 block, `pool` is the stored pool (loader.load_pool(5,
        # v52_block=...)) and from the block the calls read its v5.2 view (the same
        # questions in Fugal's own wording, arena_sets.view_v5_2).
        self.pool = tuple(pool)
        self.v51_block = v51_block
        self.v52_block = v52_block
        # v0.15.0: protocol v5.4's block and its pool's added questions (loader.
        # load_pool_v5_4_added, verified against pool_manifest_v5_4): from the block the
        # calls read the v5.4 view (arena_sets.view_v5_4). v5.3's block (above) sets only
        # the format-2 head's hidden-unit limit (head_v2.max_hidden).
        self.v54_block = v54_block
        if v54_block is not None and added_v5_4 is None:
            raise ValueError("protocol v5.4 needs its pool's added questions")
        self.added_v5_4 = None if added_v5_4 is None else tuple(added_v5_4)
        self.excluded_v5_4 = tuple(excluded_v5_4)
        self._era_pools: dict[str, tuple] = {}
        self.first_epoch = int(first_epoch)
        # `protocol_of(boundary_block) -> int` is the one source of an epoch's
        # protocol, slicer.protocol_version_for_boundary (the miner binds it
        # to the chain's activation blocks); without it, the first v5 epoch.
        self.protocol_of = protocol_of
        self.blocks_per_epoch = None if blocks_per_epoch is None else int(blocks_per_epoch)

    def is_v5(self, epoch: int) -> bool:
        if self.protocol_of is not None and self.blocks_per_epoch:
            return int(self.protocol_of(int(epoch) * self.blocks_per_epoch)) >= 5
        return int(epoch) >= self.first_epoch

    def inputs_for(self, epoch: int) -> V5EpochInputs:
        """Epoch E's inputs: the v4 session's (MenuUnavailable or
        MenuRejected propagate: no proof), with no challenge, and the exam
        policy's task. Raises before the first v5 epoch. The v4 inputs carry
        no plan (`with_plan=False`): a v5 proof never reads it, so the TD
        does not replay the published set's boundaries."""
        epoch = int(epoch)
        if not self.is_v5(epoch):
            raise ValueError(f"epoch {epoch} is before the first v5 epoch {self.first_epoch}")
        v4_inputs = self.v4.inputs_for(epoch, with_plan=False)
        if getattr(v4_inputs, "challenge", None) is not None:
            v4_inputs = dataclasses.replace(v4_inputs, challenge=None)
        from fugal_subnet import task_profile
        profile = task_profile.profile_for(epoch, self.v51_block, self.v52_block,
                                           self.v54_block, self.v55_block)
        from fugal_subnet import head_v2
        return V5EpochInputs(epoch=epoch, v4=v4_inputs, exam=self.exam(epoch),
                             pool=self.pool_for(epoch), call_deadline_s=profile.deadline_s,
                             answer_budget=profile.answer_budget,
                             head_v2_rules=head_v2.active(epoch, self.v511_block),
                             head_v2_hidden_max=head_v2.max_hidden(epoch, self.v53_block),
                             head_backbones=head_v2.proof_backbones(epoch, self.v55_block))

    def pool_for(self, epoch: int) -> tuple:
        """The pool epoch `epoch`'s calls are made and graded on: the v5.4
        view (arena_sets.view_v5_4) from the v5.4 block, the v5.2
        view (arena_sets.view_v5_2) from the v5.2 block, the v5.1 pool
        (arena_sets.view_v5_1: a stored pool's rows dropped) from the v5.1
        block, its v5 view (arena_sets.view_v5) before."""
        from fugal_subnet.benchmarks import arena_sets

        era = arena_sets.era_of(int(epoch), self.v51_block, self.v52_block, self.v54_block)
        if not self.pool:
            return self.pool
        if era not in self._era_pools:
            self._era_pools[era] = tuple(arena_sets.era_view(
                list(self.pool), era,
                added=None if self.added_v5_4 is None else list(self.added_v5_4),
                excluded=self.excluded_v5_4))
        return self._era_pools[era]

    def ran(self, inputs: V5EpochInputs, proof) -> object:
        """Record the menu `proof` ran on (td_v4.V4Session.ran)."""
        return self.v4.ran(inputs.v4, proof)
