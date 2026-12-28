"""Realistic earlier context: source files, logs, listings, test runs, prior chat.

Real agent turns arrive after a long session (files read, commands run, side
quests finished); real chats carry earlier topics. Padding puts that history
before the live task, so prompts span short chats to ~50k-token transcripts
(the live task stays at the end, as D5's window expects). Nothing here is
graded.
"""
from __future__ import annotations

import random

from . import text as T
from .harness import Action, Transcript, chars_of

NOUNS = ("order", "invoice", "customer", "shipment", "ticket", "account", "session", "report",
         "payment", "refund", "coupon", "address", "product", "warehouse", "token", "webhook",
         "subscription", "batch", "job", "event")
VERBS = ("load", "save", "build", "parse", "validate", "sync", "render", "compute", "fetch",
         "merge", "resolve", "apply", "format", "reconcile", "schedule", "notify")
ADJ = ("pending", "active", "stale", "primary", "draft", "archived", "partial", "default")
LEVELS = ("INFO", "INFO", "INFO", "DEBUG", "WARN", "ERROR")


def _fn_name(rng):
    return f"{rng.choice(VERBS)}_{rng.choice(NOUNS)}{rng.choice(('', 's', '_' + rng.choice(ADJ)))}"


def python_module(rng: random.Random, n_funcs: int = 6) -> str:
    noun = rng.choice(NOUNS)
    cls = noun.capitalize() + rng.choice(("", "Record", "Service", "Repo", "Summary"))
    lines = ['"""' + f"{noun.capitalize()} helpers for the {rng.choice(T.PROJECTS)} service." + '"""',
             "from __future__ import annotations", "", "import logging",
             rng.choice(("from datetime import datetime, timedelta", "import json", "import os")),
             "from dataclasses import dataclass, field", "",
             "log = logging.getLogger(__name__)", "", "",
             "@dataclass", f"class {cls}:", "    id: str", f"    status: str = \"{rng.choice(ADJ)}\"",
             "    amount_cents: int = 0", "    tags: list[str] = field(default_factory=list)", ""]
    for _ in range(n_funcs):
        f = _fn_name(rng)
        arg = rng.choice(NOUNS)
        lines += ["", f"def {f}({arg}, *, strict: bool = False):",
                  f'    """{rng.choice(VERBS).capitalize()} the {arg} and return the result."""',
                  f"    if {arg} is None:",
                  f"        raise ValueError(\"{arg} is required\")",
                  f"    log.debug(\"{f} %s\", getattr({arg}, 'id', {arg}))",
                  f"    result = dict(getattr({arg}, '__dict__', {{}}))",
                  f"    result[\"{rng.choice(ADJ)}\"] = {rng.randrange(1, 500)}",
                  "    if strict and not result:",
                  f"        raise RuntimeError(\"empty {arg}\")",
                  "    return result", ""]
    return "\n".join(lines)


def ts_module(rng: random.Random, n_funcs: int = 5) -> str:
    noun = rng.choice(NOUNS)
    out = ["import { z } from \"zod\";", "import { db } from \"../db\";", "",
           f"export const {noun.capitalize()}Schema = z.object({{",
           "  id: z.string().uuid(),", f"  status: z.enum([\"{ADJ[0]}\", \"{ADJ[1]}\", \"{ADJ[2]}\"]),",
           "  amountCents: z.number().int().nonnegative(),", "});", ""]
    for _ in range(n_funcs):
        f = rng.choice(VERBS) + rng.choice(NOUNS).capitalize()
        out += [f"export async function {f}(id: string) {{",
                f"  const row = await db.{noun}.findUnique({{ where: {{ id }} }});",
                f"  if (!row) throw new Error(`{noun} ${{id}} not found`);",
                "  return { ...row, checkedAt: Date.now() };", "}", ""]
    return "\n".join(out)


def log_text(rng: random.Random, n: int = 40) -> str:
    h, m, s = rng.randrange(0, 24), rng.randrange(60), rng.randrange(60)
    out = []
    for _ in range(n):
        s += rng.randrange(0, 9)
        m += s // 60; s %= 60
        h = (h + m // 60) % 24; m %= 60
        lvl = rng.choice(LEVELS)
        what = rng.choice((
            f"GET /api/{rng.choice(NOUNS)}s/{rng.randrange(1000, 99999)} 200 {rng.randrange(3, 900)}ms",
            f"POST /api/{rng.choice(NOUNS)}s 201 {rng.randrange(10, 1500)}ms",
            f"worker[{rng.randrange(1, 9)}] picked job {T.ident(rng, 12)}",
            f"cache miss for {rng.choice(NOUNS)}:{rng.randrange(100, 9999)}",
            f"retrying {rng.choice(VERBS)}_{rng.choice(NOUNS)} (attempt {rng.randrange(1, 5)})",
            f"slow query {rng.randrange(200, 4000)}ms: SELECT * FROM {rng.choice(NOUNS)}s WHERE ...",
            f"connection pool size={rng.randrange(5, 50)} idle={rng.randrange(0, 5)}"))
        out.append(f"2026-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}T{h:02d}:{m:02d}:{s:02d}Z {lvl:5s} {what}")
    return "\n".join(out)


def listing(paths) -> str:
    return "\n".join(sorted(paths))


def git_log(rng: random.Random, n: int = 12) -> str:
    msgs = ("fix flaky test", "bump deps", "add retry to webhook sender", "refactor config loader",
            "docs: update README", "handle empty cart", "speed up report export", "lint",
            "revert 'cache everything'", "add index on created_at", "wire up feature flag")
    return "\n".join(f"{T.ident(rng, 7)} {rng.choice(msgs)} ({T.first(rng)})" for _ in range(n))


def pytest_ok(rng: random.Random, n: int) -> str:
    return (f"============================= test session starts ==============================\n"
            f"collected {n} items\n\n" + "".join("." for _ in range(n)) + f"\n\n"
            f"============================== {n} passed in {rng.randrange(1, 40) / 10:.1f}s ===============================")


def project_paths(rng: random.Random, pkg: str, n: int = 18) -> list[str]:
    paths = {"README.md", "pyproject.toml", ".gitignore", f"src/{pkg}/__init__.py"}
    while len(paths) < n:
        d = rng.choice(("src/" + pkg, "src/" + pkg + "/api", "src/" + pkg + "/models", "tests",
                        "scripts", "docs"))
        ext = ".md" if d == "docs" else ".py"
        stem = rng.choice(NOUNS) + rng.choice(("", "s", "_utils", "_service", "_views"))
        paths.add(f"{d}/{'test_' if d == 'tests' else ''}{stem}{ext}")
    return sorted(paths)


def pad_agent(rng: random.Random, tr: Transcript, target_chars: int, pkg: str) -> None:
    """Append earlier, finished agent work until the transcript reaches `target_chars`."""
    h = tr.h
    paths = project_paths(rng, pkg, 24)
    tasks = ("the README badge is broken", "CI is slow on the lint step",
             "the export endpoint times out", "a test is flaky on Mondays",
             "the logs are too noisy", "we need a CHANGELOG entry", "the docker build fails",
             "the config loader ignores env vars")
    while chars_of(tr.messages) < target_chars:
        tr.user(T.user_turn(rng, f"can you look into why {rng.choice(tasks)}?"))
        for _ in range(rng.randrange(2, 5)):
            kind = rng.choice(("read", "read", "run_log", "run_tests", "ls", "git"))
            if kind == "read":
                p = rng.choice([x for x in paths if x.endswith(".py")])
                body = python_module(rng, rng.randrange(4, 14)) if rng.random() < .8 else ts_module(rng)
                tr.step([Action("read", {"path": p})], [body],
                        rng.choice(("", "Let me look at the code first.", "Checking this file.")))
            elif kind == "run_log":
                tr.step([Action("run", {"command": f"tail -n 200 logs/{rng.choice(NOUNS)}.log"})],
                        [log_text(rng, rng.randrange(30, 120))])
            elif kind == "run_tests":
                tr.step([Action("run", {"command": "pytest -q"})], [pytest_ok(rng, rng.randrange(20, 300))])
            elif kind == "ls":
                tr.step([Action("run", {"command": "git ls-files"})], [listing(paths)])
            else:
                tr.step([Action("run", {"command": "git log --oneline -n 15"})], [git_log(rng, 15)])
        tr.assistant(rng.choice((
            "Found it and fixed it; the tests pass now.",
            "That was a config typo. Fixed and verified locally.",
            "Done. I left a note in the PR description about why.",
            "It's fixed. The root cause was a stale cache key; I added a regression test.")))
        tr.user(rng.choice(("great, thanks", "perfect", "nice one", "ok cool, next thing")))
        tr.assistant(rng.choice(("Sure, what's next?", "Happy to help. What's next?", "👍")))
    _ = h


def pad_chat(rng: random.Random, messages: list, target_chars: int) -> None:
    """Append earlier, unrelated chat turns (pasted notes and small asks)."""
    while chars_of(messages) < target_chars:
        what, things = T.topic(rng)
        people = T.distinct_firsts(rng, 4)
        paras = "\n\n".join(T.filler_paragraph(rng, people, things, rng.randrange(3, 8))
                            for _ in range(rng.randrange(2, 9)))
        messages.append({"role": "user", "content": T.user_turn(
            rng, f"here are my rough notes on {what}, can you tell me what the main open "
                 f"questions are?") + "\n\n" + paras})
        open_q = rng.sample(things, 2)
        messages.append({"role": "assistant", "content":
                         f"The main open questions look like {open_q[0]} and {open_q[1]}. "
                         f"{rng.choice(people)} seems to own most of the follow-ups."})
        messages.append({"role": "user", "content": rng.choice((
            "ok thanks, that helps", "makes sense", "cool. different topic now", "got it"))})
        messages.append({"role": "assistant", "content": rng.choice((
            "Sure, go ahead.", "Happy to help. What's next?", "Of course."))})
