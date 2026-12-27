"""v6 template generators (scripts/v6/generators): schema rows, self-tested answer keys,
determinism, and the variety the owner asked for (natural multi-turn text across harness styles)."""
import random
from collections import Counter

import pytest

from scripts.v6 import common
from scripts.v6 import generators as G
from scripts.v6.generators import repo_tasks

GENS = [g.name for g in G.generators()]
SEEDS = range(6)


def test_every_family_has_generators():
    fams = {g.family for g in G.generators()}
    assert fams == set(common.FAMILIES)
    assert len(GENS) >= 20


@pytest.mark.parametrize("name", GENS)
def test_generator_self_tests_and_schema(name):
    for s in SEEDS:
        it = G.generate(name, G.rng_for(b"test", name, s), [300, 2500, 9000][s % 3])
        G.self_test(it)
        row = common.finalize_row(it.row, 100)
        common.validate_row(row)
        assert row["source"] == "generated"


@pytest.mark.parametrize("name", GENS)
def test_generator_is_deterministic(name):
    a = G.generate(name, G.rng_for(b"det", name, 1), 1500)
    b = G.generate(name, G.rng_for(b"det", name, 1), 1500)
    assert common.canonical(a.row) == common.canonical(b.row)
    assert a.reference == b.reference


def test_self_test_catches_a_broken_key():
    it = G.generate("reason.grid_paths", G.rng_for(b"x", 1), 300)
    it.row["grader"]["answer"] = "999999"
    with pytest.raises(G.SelfTestError):
        G.self_test(it)


def test_every_planted_repo_bug_fails_a_test():
    from scripts.v6 import refgrade
    for t in repo_tasks.TEMPLATES:
        repo, pre = t(random.Random(3))
        repo = repo_tasks._with_prelude(repo, pre)
        more, pre2 = t(random.Random(4))
        more = repo_tasks._with_prelude(more, pre2)
        base = {"src/pk/__init__.py": ""}
        good = dict(base, **{f"src/pk/{repo.module}.py": repo.correct})
        tests = repo_tasks.make_tests("pk", repo, more.cases, good)
        assert len(tests["cases"]) >= len(repo.cases), t.__name__
        assert all(refgrade.case_detail(good, tests)), t.__name__
        for _, ch in repo.bugs:
            bad = refgrade.case_detail(
                dict(base, **{f"src/pk/{repo.module}.py": repo_tasks.apply_bug(repo.correct, ch)}), tests)
            assert bad is not None and not all(bad[:len(repo.cases)]), (t.__name__, ch)


def test_patch_rows_check_more_cases_than_the_prompt_shows():
    for s in range(6):
        it = G.generate("patch.fix_bug", G.rng_for(b"more", s), 800)
        cases = it.row["grader"]["tests"]["cases"]
        shown = it.row["messages"][-1]["content"].count("\ndef test_")
        assert 0 < shown < len(cases), it.meta
        assert all(set(c["expect"]) in ({"value"}, {"raises"}) for c in cases)


def test_variety_harnesses_turns_and_lengths():
    harness, first_user, turns, lengths = Counter(), set(), [], []
    for name in GENS:
        for s in range(4):
            it = G.generate(name, G.rng_for(b"var", name, s), [300, 6000][s % 2])
            if "harness" in it.meta:
                harness[it.meta["harness"]] += 1
            users = [m["content"] for m in it.row["messages"] if m["role"] == "user"]
            first_user.add(users[0][:60] if users else "")
            turns.append(len(it.row["messages"]))
            lengths.append(sum(len(m["content"]) for m in it.row["messages"]))
    assert set(harness) == {"openclaw", "claude_code", "codex", "hermes"}
    assert len(first_user) > 0.8 * len(GENS) * 4          # few repeated openings
    assert sum(t >= 4 for t in turns) > 0.6 * len(turns)  # mostly multi-turn transcripts
    assert max(lengths) > 15_000 and min(lengths) < 3_000


def test_padding_reaches_long_prompts():
    it = G.generate("tool.read_after_listing", G.rng_for(b"long", 0), 40_000)
    chars = sum(len(m["content"]) for m in it.row["messages"])
    assert chars > 100_000
    assert it.row["messages"][-1]["role"] in ("user", "tool")


# ---------- review round 2 (#4, #8) ----------
def _sample(name, n=6):
    return [G.generate(name, G.rng_for(b"round2", name, i), 800) for i in range(n)]


@pytest.mark.parametrize("name", [g.name for g in G.generators()])
def test_every_grader_regex_is_linear_in_the_answer(name):
    """#4: the self-test refuses a grader regex whose search time grows faster than the
    answer; every generator's regexes pass it."""
    from scripts.v6.generators import regex_probe as RP
    for it in _sample(name, 4):
        RP.check(it.row["grader"])


@pytest.mark.parametrize("pattern", [
    r"^\W*(Hi|Hello|Dear|Hey)?\W*Ines\b",
    r'(?s)"owner"\s*:\s*"Ines"[^{}]*"due"\s*:\s*"2027-06-24"|"due"\s*:\s*"2027-06-24"[^{}]*"owner"\s*:\s*"Ines"',
    r"\b(cat|sed|head)\b[^|;&]*(\./)?src/app\.py(?![\w./-])",
    r"(?m)^\s*v?22\.1\.0\s*$",
])
def test_the_regex_probe_refuses_quadratic_patterns(pattern):
    from scripts.v6.generators import regex_probe as RP
    RP._SHAPE_OK.pop(RP.shape(pattern), None)
    with pytest.raises(RP.SlowRegex):
        RP.check_pattern(pattern)


def test_notes_to_json_states_the_year():
    """#8: the notes header carries the year, so the due dates have one answer."""
    for it in _sample("chat.notes_to_json"):
        prompt = it.row["messages"][-1]["content"]
        header = next(ln for ln in prompt.splitlines() if ln.startswith("notes "))
        date = it.row["grader"]["checks"][0]["schema"]["properties"]["meeting_date"]["const"]
        assert header.endswith(date[:4]), header


def test_support_refund_greeting_still_accepts_the_usual_openings():
    import re
    it = _sample("chat.support_refund", 1)[0]
    rx = next(c["pattern"] for c in it.row["grader"]["checks"] if c["type"] == "regex")
    name = rx.split(")?")[-1][:-2]
    for opening in (f"Hi {name},", f"Hello, {name}!", f"**Dear {name}**", f"{name}, thanks"):
        assert re.search(rx, opening + " more text"), opening
    assert not re.search(rx, "Hello,\n\nThanks " + name)
