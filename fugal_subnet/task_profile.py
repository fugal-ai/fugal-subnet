"""The task profile: what kind of question an epoch's exam asks, as one swappable unit.

A profile names, in one place, the parts of an exam a later task (agentic work, new
question sources) changes together:

    pool_era        the question pool (benchmarks/arena_sets: era_of, EraPools)
    remix           the datasets whose items are asked as a variant drawn after the heads
                    were committed (arena_sets.remix_item), empty for none
    grader          the grader of a reply (graders_arena for "arena")
    answer_budget   the most completion tokens a call may ask for; None is the menu
                    entry's own limit (its max_tokens), unchanged
    deadline_s      how long the TD waits for one call
    coverage_layout how coverage cells are laid out ("scattered": td_v5.coverage_v5)

Today there are three profiles, all RouterArena-style: ARENA_V5 (protocol v5, no remix),
ARENA_V5_1 (from the v5.1 block: the exam remix) and ARENA_V5_2 (from the v5.2 block: the
remix, on the v5.2 pool, Fugal's own wording). Their budget and deadline are today's
values, so choosing a profile changes nothing but the remix and the pool era. `profile_for`
gives an epoch's profile; it is keyed on the epoch whose calls are made and graded (the
exam's epoch), as the pool era is.
"""
from __future__ import annotations

from dataclasses import dataclass

from fugal_subnet import config
from fugal_subnet.benchmarks import arena_sets


@dataclass(frozen=True)
class TaskProfile:
    id: str
    pool_era: str
    remix: frozenset
    grader: str
    answer_budget: int | None
    deadline_s: int
    coverage_layout: str

    def answer_limit(self, max_tokens: int) -> int:
        """The completion tokens a call to an entry with `max_tokens` asks for."""
        m = int(max_tokens)
        return m if self.answer_budget is None else min(m, int(self.answer_budget))

    def remixes(self, item: dict) -> bool:
        """True when this profile asks `item` as a remixed variant."""
        return (bool(self.remix)
                and (item.get("metadata") or {}).get("ra_dataset") in self.remix
                and arena_sets.remixable(item))


ARENA_V5 = TaskProfile(
    id="arena-v5", pool_era=arena_sets.ERA_V5, remix=frozenset(), grader="arena",
    answer_budget=None, deadline_s=int(config.EXAM_CALL_DEADLINE_S_V5),
    coverage_layout="scattered")

ARENA_V5_1 = TaskProfile(
    id="arena-v5.1", pool_era=arena_sets.ERA_V5_1, remix=arena_sets.REMIX_DATASETS,
    grader="arena", answer_budget=None, deadline_s=int(config.EXAM_CALL_DEADLINE_S_V5),
    coverage_layout="scattered")

ARENA_V5_2 = TaskProfile(
    id="arena-v5.2", pool_era=arena_sets.ERA_V5_2, remix=arena_sets.REMIX_DATASETS,
    grader="arena", answer_budget=None, deadline_s=int(config.EXAM_CALL_DEADLINE_S_V5),
    coverage_layout="scattered")

# v0.15.0 (v5.4): v5.2's profile on the v5.4 pool view (same wording, remix, grader, budget
# and deadline). Protocol v5.3 changed no task: its epochs read ARENA_V5_2.
ARENA_V5_4 = TaskProfile(
    id="arena-v5.4", pool_era=arena_sets.ERA_V5_4, remix=arena_sets.REMIX_DATASETS,
    grader="arena", answer_budget=None, deadline_s=int(config.EXAM_CALL_DEADLINE_S_V5),
    coverage_layout="scattered")

# v0.16.0 (v5.5, owner decision 2026-12-13): v5.4's profile with RouterArena's answer limit,
# every exam and coverage call capped at config.ANSWER_BUDGET_V5_5 completion tokens
# (reasoning included). Same pool view, wording, remix, grader and deadline.
ARENA_V5_5 = TaskProfile(
    id="arena-v5.5", pool_era=arena_sets.ERA_V5_4, remix=arena_sets.REMIX_DATASETS,
    grader="arena", answer_budget=int(config.ANSWER_BUDGET_V5_5),
    deadline_s=int(config.EXAM_CALL_DEADLINE_S_V5), coverage_layout="scattered")

PROFILES = {p.id: p for p in (ARENA_V5, ARENA_V5_1, ARENA_V5_2, ARENA_V5_4, ARENA_V5_5)}


def profile_for(epoch: int, v51_block: int | None,
                v52_block: int | None = None,
                v54_block: int | None = None,
                v55_block: int | None = None) -> TaskProfile:
    """Epoch `epoch`'s task profile, by its pool era (arena_sets.era_of): ARENA_V5_5 from the
    v5.5 block (keyed on the exam's epoch, as the era), ARENA_V5_4 from the v5.4 block,
    ARENA_V5_2 from the v5.2 block, ARENA_V5_1 from the v5.1 block, ARENA_V5 before."""
    era = arena_sets.era_of(int(epoch), v51_block, v52_block, v54_block)
    if era == arena_sets.ERA_V5_4 and v55_block is not None:
        from fugal_subnet import v5_rules
        if v5_rules.active(int(epoch), v55_block, name="v5.5"):
            return ARENA_V5_5
    return {arena_sets.ERA_V5_4: ARENA_V5_4, arena_sets.ERA_V5_2: ARENA_V5_2,
            arena_sets.ERA_V5_1: ARENA_V5_1}.get(era, ARENA_V5)
