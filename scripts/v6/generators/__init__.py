"""Template question generators for the v6 mix (D16, D23). No LLM, $0, deterministic.

Each generator is a function `gen(rng, target_tokens) -> Item`. An Item holds
the schema row (without qid / in_tokens, which the batch builder adds), a
reference answer and planted wrong answers. `self_test(item)` grades both with
the reference graders: the reference must score 1 and every wrong answer 0,
so a broken answer key never reaches a batch; and every regex the grader runs
must search in time linear in the answer (regex_probe).

Families and the D23 groups they fill:
  tool   (~35%) shell / file / browser tool turns, including when not to act
  patch  (~25%) repo debugging, surgical patches, error recovery
  chat   (~25%) multi-turn chat and structured-output constraints
  code   (~9%)  standalone code (function and stdin programs)
  reason (~6%)  hard reasoning with exact answers
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

from .. import common, refgrade


@dataclass
class Item:
    """`right` holds more answers that must grade 1: the other valid ways a model answers
    (parallel read-only calls, a note after the email, a confirmation request without a
    question mark), so a grader too narrow for them fails the self-test."""
    row: dict
    reference: dict
    wrong: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    right: list = field(default_factory=list)


@dataclass
class Generator:
    name: str
    family: str
    fn: object
    weight: float = 1.0


REGISTRY: dict[str, Generator] = {}


def register(name: str, family: str, weight: float = 1.0):
    if family not in common.FAMILIES:
        raise ValueError(family)

    def deco(fn):
        if name in REGISTRY:
            raise ValueError(f"duplicate generator {name}")
        REGISTRY[name] = Generator(name, family, fn, weight)
        return fn
    return deco


def _load():
    from . import chat, code_reason, repo_tasks, tool_turns  # noqa: F401


def generators(family: str | None = None) -> list[Generator]:
    _load()
    return [g for _, g in sorted(REGISTRY.items()) if family is None or g.family == family]


def rng_for(seed: bytes, *parts) -> random.Random:
    """A Random seeded from sha256(seed || parts): independent streams per row."""
    h = hashlib.sha256(seed)
    for p in parts:
        h.update(b"\x00" + str(p).encode())
    return random.Random(int.from_bytes(h.digest(), "big"))


def generate(name: str, rng: random.Random, target_tokens: int = 1000) -> Item:
    _load()
    g = REGISTRY[name]
    item = g.fn(rng, target_tokens)
    item.row.setdefault("source", "generated")
    item.row["family"] = g.family
    item.meta["generator"] = name
    return item


class SelfTestError(AssertionError):
    pass


def self_test(item: Item, *, allow_exec: bool = True) -> None:
    """Raise SelfTestError unless the row is well formed, every regex its grader runs is
    linear in the answer (regex_probe), the reference answer and every other right answer
    grade 1 and every planted wrong answer grades 0."""
    from . import regex_probe
    try:
        common.validate_row(item.row, require_final=False)
    except ValueError as e:
        raise SelfTestError(f"{item.meta.get('generator')}: bad row: {e}") from e
    try:
        regex_probe.check(item.row["grader"])
    except regex_probe.SlowRegex as e:
        raise SelfTestError(f"{item.meta.get('generator')}: {e}") from e
    common.check_answer(item.reference)
    g = item.row["grader"]
    if refgrade.grade(g, item.reference, allow_exec=allow_exec) != 1:
        raise SelfTestError(f"{item.meta.get('generator')}: reference answer grades 0")
    for i, r in enumerate(item.right):
        common.check_answer(r)
        if refgrade.grade(g, r, allow_exec=allow_exec) != 1:
            raise SelfTestError(f"{item.meta.get('generator')}: right answer {i} grades 0")
    if not item.wrong:
        raise SelfTestError(f"{item.meta.get('generator')}: no planted wrong answer")
    for i, w in enumerate(item.wrong):
        common.check_answer(w)
        if refgrade.grade(g, w, allow_exec=allow_exec) != 0:
            raise SelfTestError(f"{item.meta.get('generator')}: wrong answer {i} grades 1")
