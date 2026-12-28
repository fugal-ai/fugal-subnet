"""Repo work (~25%): debug a small repo, write a surgical patch, recover from a bad fix.

Each template is a tiny, self-contained package with pytest-style tests. A bug
is planted by a one-line change; the failing test output shown to the model
comes from actually running the cases on the buggy code in the sandbox. The
answer key is a list of cases (schema section 2, `patch`): the shown tests plus
more cases drawn from the same template with other values. Each case's expected
outcome is computed here by running the reference solution, and the grader
compares outcomes outside the sandbox run: a patch scores 1 iff every case
matches.
"""
from __future__ import annotations

import ast
import json
import random
from dataclasses import dataclass, field

from .. import common, refgrade
from . import Item, register
from . import filler as F
from . import harness as H
from . import text as T


@dataclass
class Case:
    name: str
    expr: str
    want: str = ""                  # Python expression; empty when `raises` is set
    setup: list = field(default_factory=list)
    raises: str = ""


@dataclass
class Repo:
    module: str                     # e.g. "pagination"
    imports: str                    # names the tests import
    correct: str
    bugs: list                      # [(symptom, (old_line, new_line))]
    cases: list
    story: str                      # what the feature is, in a user's words


def render_tests(pkg: str, r: Repo) -> str:
    out = [f"import pytest\n\nfrom {pkg}.{r.module} import {r.imports}\n"]
    for c in r.cases:
        out.append(f"\ndef test_{c.name}():")
        out += ["    " + s for s in c.setup]
        if c.raises:
            out.append(f"    with pytest.raises({c.raises}):\n        {c.expr}")
        else:
            out.append(f"    assert {c.expr} == {c.want}")
        out.append("")
    return "\n".join(out)


def apply_bug(src: str, change) -> str:
    old, new = change
    if src.count(old) != 1:
        raise ValueError(f"bug anchor not unique: {old!r}")
    return src.replace(old, new)


# ---------------------------------------------------------------------------
def t_pagination(rng):
    per = rng.randrange(2, 6)
    n = per * rng.randrange(3, 6) + rng.randrange(1, per)
    items = list(range(1, n + 1))
    page = rng.randrange(2, n // per + 1)
    last = -(-n // per)
    src = '''"""Page through a list the way the API does: pages start at 1."""


def paginate(items, page, per_page):
    if page < 1 or per_page < 1:
        raise ValueError("page and per_page must be positive")
    start = (page - 1) * per_page
    end = start + per_page
    return items[start:end]


def page_count(total, per_page):
    return -(-total // per_page)
'''
    cases = [
        Case("first_page", f"paginate(ITEMS, 1, {per})", repr(items[:per])),
        Case("middle_page", f"paginate(ITEMS, {page}, {per})", repr(items[(page - 1) * per: page * per])),
        Case("last_page_is_partial", f"paginate(ITEMS, {last}, {per})", repr(items[(last - 1) * per:])),
        Case("page_count", f"page_count({n}, {per})", str(last)),
        Case("rejects_page_zero", f"paginate(ITEMS, 0, {per})", raises="ValueError"),
    ]
    return Repo("pagination", "page_count, paginate", src, [
        ("page 2 repeats the last item of page 1 and the last page is missing an item",
         ("    start = (page - 1) * per_page", "    start = (page - 1) * per_page - 1")),
        ("every page after the first skips ahead a whole page",
         ("    start = (page - 1) * per_page", "    start = page * per_page")),
        ("asking for page 0 returns data instead of an error",
         ("    if page < 1 or per_page < 1:", "    if per_page < 1:")),
    ], cases, "the list endpoint's pagination"), f"ITEMS = {items!r}"


def t_discount(rng):
    price = rng.randrange(101, 9999) | 1
    pct = rng.choice((10, 15, 20, 25, 30, 35))
    half_up = (125, 50, 63)
    src = '''"""Discounts on prices held in integer cents. Half a cent rounds up."""


def apply_discount(cents, percent):
    if not 0 <= percent <= 100:
        raise ValueError("percent must be between 0 and 100")
    return (cents * (100 - percent) + 50) // 100


def total_after_discount(lines, percent):
    return sum(apply_discount(c * q, percent) for c, q in lines)
'''
    want = (price * (100 - pct) + 50) // 100
    lines = [(rng.randrange(100, 3000), rng.randrange(1, 4)) for _ in range(3)]
    cases = [
        Case("simple", f"apply_discount({price}, {pct})", str(want)),
        Case("half_cent_rounds_up", f"apply_discount({half_up[0]}, {half_up[1]})", str(half_up[2])),
        Case("no_discount", f"apply_discount({price}, 0)", str(price)),
        Case("basket", f"total_after_discount({lines!r}, {pct})",
             str(sum((c * q * (100 - pct) + 50) // 100 for c, q in lines))),
        Case("rejects_over_100", f"apply_discount({price}, 120)", raises="ValueError"),
    ]
    return Repo("discounts", "apply_discount, total_after_discount", src, [
        ("totals are sometimes a cent short",
         ("    return (cents * (100 - percent) + 50) // 100", "    return cents * (100 - percent) // 100")),
        ("half-cent totals round down to even instead of up",
         ("    return (cents * (100 - percent) + 50) // 100", "    return round(cents * (100 - percent) / 100)")),
        ("a 120% discount is accepted and gives negative prices",
         ("    if not 0 <= percent <= 100:", "    if percent < 0:")),
    ], cases, "the checkout discount maths"), ""


def t_slugify(rng):
    words = rng.sample(("Quarterly", "Report", "Draft", "Final", "Sales", "Q3", "Team", "Offsite",
                        "Plan", "Notes", "Budget", "Review"), 3)
    title = f"  {words[0]}  -- {words[1]}!! ({words[2]}) "
    slug = "-".join(w.lower() for w in words)
    src = '''"""URL slugs for post titles."""
import re


def slugify(title, max_len=60):
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower())
    slug = slug.strip("-")
    return slug[:max_len].rstrip("-")
'''
    long_title = "word " * 20
    cases = [
        Case("collapses_runs", f"slugify({title!r})", repr(slug)),
        Case("strips_edges", "slugify('--Hello World--')", "'hello-world'"),
        Case("truncates_cleanly", f"slugify({long_title!r}, max_len=10)", "'word-word'"),
        Case("digits_kept", "slugify('Top 10 Tips')", "'top-10-tips'"),
    ]
    return Repo("slugs", "slugify", src, [
        ("titles with punctuation get double dashes in the URL",
         ('    slug = re.sub(r"[^a-z0-9]+", "-", title.lower())', '    slug = re.sub(r"[^a-z0-9]", "-", title.lower())')),
        ("slugs start or end with a dash",
         ('    slug = slug.strip("-")', '    slug = slug')),
        ("long titles get cut and leave a trailing dash",
         ('    return slug[:max_len].rstrip("-")', '    return slug[:max_len]')),
    ], cases, "post URL slugs"), ""


def t_merge(rng):
    port = rng.randrange(3000, 9000)
    region = rng.choice(("eu-west-1", "us-east-2", "ap-south-1"))
    src = '''"""Settings: defaults deep-merged with an environment override."""
import copy


def deep_merge(base, override):
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out
'''
    setup = ["base = {'db': {'host': 'localhost', 'port': 5432}, 'region': 'us-east-1', 'debug': False}",
             f"override = {{'db': {{'port': {port}}}, 'region': {region!r}}}"]
    cases = [
        Case("nested_keys_survive", "deep_merge(base, override)['db']",
             f"{{'host': 'localhost', 'port': {port}}}", setup),
        Case("top_level_override", "deep_merge(base, override)['region']", repr(region), setup),
        Case("base_not_mutated", "(deep_merge(base, override), base['db']['port'])[1]", "5432", setup),
        Case("untouched_keys_kept", "deep_merge(base, override)['debug']", "False", setup),
    ]
    return Repo("settings", "deep_merge", src, [
        ("setting one nested value wipes out its siblings (the db host disappears)",
         ("        if isinstance(value, dict) and isinstance(out.get(key), dict):",
          "        if isinstance(value, dict) and key not in out:")),
        ("loading the override changes the shared defaults for every later caller",
         ("    out = copy.deepcopy(base)", "    out = base")),
    ], cases, "the config loader"), ""


def t_backoff(rng):
    base = rng.choice((0.5, 1, 2))
    cap = rng.choice((30, 60, 120))
    src = '''"""Retry delays: exponential backoff from attempt 0, capped."""


def backoff_delay(attempt, base=1.0, cap=60.0):
    if attempt < 0:
        raise ValueError("attempt must be >= 0")
    return min(cap, base * 2 ** attempt)


def schedule(attempts, base=1.0, cap=60.0):
    return [backoff_delay(a, base, cap) for a in range(attempts)]
'''
    k = rng.randrange(2, 5)
    cases = [
        Case("first_retry_waits_base", f"backoff_delay(0, {base}, {cap})", repr(min(cap, base))),
        Case("doubles", f"backoff_delay({k}, {base}, {cap})", repr(min(cap, base * 2 ** k))),
        Case("capped", f"backoff_delay(20, {base}, {cap})", repr(float(cap) if isinstance(cap, float) else cap)),
        Case("schedule_len", f"len(schedule(5, {base}, {cap}))", "5"),
        Case("negative_attempt", f"backoff_delay(-1, {base}, {cap})", raises="ValueError"),
    ]
    return Repo("retry", "backoff_delay, schedule", src, [
        ("the first retry already waits twice the base delay",
         ("    return min(cap, base * 2 ** attempt)", "    return min(cap, base * 2 ** (attempt + 1))")),
        ("after a few failures the delay grows without limit",
         ("    return min(cap, base * 2 ** attempt)", "    return base * 2 ** attempt")),
    ], cases, "the webhook retry schedule"), ""


def t_dedupe(rng):
    people = T.distinct_firsts(rng, 4)
    doms = rng.sample(("example.com", "acme.io", "mail.test", "corp.example"), 2)
    emails = [f"{p.lower()}@{rng.choice(doms)}" for p in people]
    messy = [emails[0], " " + emails[1].upper(), emails[2], emails[0].title(), emails[3] + " ", emails[1]]
    src = '''"""Mailing-list helpers."""


def normalize(email):
    return email.strip().lower()


def dedupe_emails(emails):
    seen = set()
    out = []
    for e in emails:
        n = normalize(e)
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out
'''
    cases = [
        Case("keeps_first_order", f"dedupe_emails({messy!r})", repr(emails)),
        Case("empty", "dedupe_emails([])", "[]"),
        Case("normalize_trims", f"normalize(' {emails[2].upper()} ')", repr(emails[2])),
    ]
    return Repo("mailing", "dedupe_emails, normalize", src, [
        ("the same person gets the newsletter twice when they typed their address in capitals",
         ("    return email.strip().lower()", "    return email.strip()")),
        ("addresses with a trailing space are treated as new people",
         ("    return email.strip().lower()", "    return email.lower()")),
        ("the export comes out in a random order",
         ("    for e in emails:", "    for e in sorted(set(emails)):")),
    ], cases, "newsletter list cleanup"), ""


def t_duration(rng):
    h, m, s = rng.randrange(1, 5), rng.randrange(1, 60), rng.randrange(1, 60)
    src = '''"""Parse durations like 1h30m or 45s into seconds."""
import re

_PART = re.compile(r"(\\d+)([hms])")
_UNIT = {"h": 3600, "m": 60, "s": 1}


def parse_duration(text):
    text = text.strip().lower()
    parts = _PART.findall(text)
    if not text or "".join(n + u for n, u in parts) != text:
        raise ValueError(f"bad duration: {text!r}")
    return sum(int(n) * _UNIT[u] for n, u in parts)
'''
    cases = [
        Case("full", f"parse_duration('{h}h{m}m{s}s')", str(h * 3600 + m * 60 + s)),
        Case("minutes_only", f"parse_duration('{m}m')", str(m * 60)),
        Case("spaces_and_case", f"parse_duration(' {h}H ')", str(h * 3600)),
        Case("empty_is_error", "parse_duration('')", raises="ValueError"),
        Case("junk_is_error", "parse_duration('5 minutes')", raises="ValueError"),
    ]
    return Repo("durations", "parse_duration", src, [
        ("'90m' comes out as 9000 seconds",
         ('_UNIT = {"h": 3600, "m": 60, "s": 1}', '_UNIT = {"h": 3600, "m": 100, "s": 1}')),
        ("an empty timeout field silently means zero instead of an error",
         ('    if not text or "".join(n + u for n, u in parts) != text:',
          '    if "".join(n + u for n, u in parts) != text:')),
        ("uppercase units like 2H are rejected",
         ("    text = text.strip().lower()", "    text = text.strip()")),
    ], cases, "timeout settings parsing"), ""


def t_inventory(rng):
    stock = rng.randrange(5, 40)
    take = rng.randrange(1, stock)
    src = '''"""In-memory stock reservations."""


class InsufficientStock(Exception):
    pass


class Inventory:
    def __init__(self, stock):
        self._stock = dict(stock)
        self._reserved = {}

    def available(self, sku):
        return self._stock.get(sku, 0) - self._reserved.get(sku, 0)

    def reserve(self, sku, qty):
        if qty <= 0:
            raise ValueError("qty must be positive")
        if qty > self.available(sku):
            raise InsufficientStock(sku)
        self._reserved[sku] = self._reserved.get(sku, 0) + qty

    def release(self, sku, qty):
        held = self._reserved.get(sku, 0)
        self._reserved[sku] = max(0, held - qty)
'''
    setup = [f"inv = Inventory({{'SKU-1': {stock}}})"]
    cases = [
        Case("reserve_reduces", f"(inv.reserve('SKU-1', {take}), inv.available('SKU-1'))[1]", str(stock - take), setup),
        Case("exact_amount_ok", f"(inv.reserve('SKU-1', {stock}), inv.available('SKU-1'))[1]", "0", setup),
        Case("too_much", f"inv.reserve('SKU-1', {stock + 1})", raises="InsufficientStock", setup=setup),
        Case("release_never_negative",
             f"(inv.reserve('SKU-1', {take}), inv.release('SKU-1', {take + 5}), inv.available('SKU-1'))[2]",
             str(stock), setup),
        Case("zero_qty", "inv.reserve('SKU-1', 0)", raises="ValueError", setup=setup),
    ]
    return Repo("inventory", "InsufficientStock, Inventory", src, [
        ("you can't buy the last unit: ordering exactly what's left fails",
         ("        if qty > self.available(sku):", "        if qty >= self.available(sku):")),
        ("releasing more than was held makes stock go above what we have",
         ("        self._reserved[sku] = max(0, held - qty)", "        self._reserved[sku] = held - qty")),
        ("a zero-quantity reservation goes through",
         ("        if qty <= 0:", "        if qty < 0:")),
    ], cases, "stock reservations at checkout"), ""


def t_lru(rng):
    cap = rng.randrange(2, 4)
    src = '''"""A small LRU cache for rendered fragments."""
from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self._data = OrderedDict()

    def get(self, key, default=None):
        if key not in self._data:
            return default
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key, value):
        self._data[key] = value
        self._data.move_to_end(key)
        if len(self._data) > self.capacity:
            self._data.popitem(last=False)

    def keys(self):
        return list(self._data)
'''
    keys = [f"k{i}" for i in range(cap + 1)]
    fill = [f"c.put({k!r}, {i})" for i, k in enumerate(keys[:cap])]
    setup = [f"c = LRUCache({cap})"] + fill
    cases = [
        Case("evicts_oldest", f"(c.put({keys[cap]!r}, 99), c.get({keys[0]!r}))[1]", "None", setup),
        Case("get_refreshes", f"(c.get({keys[0]!r}), c.put({keys[cap]!r}, 99), c.get({keys[0]!r}))[2]", "0", setup),
        Case("size_bounded", f"(c.put({keys[cap]!r}, 99), len(c.keys()))[1]", str(cap), setup),
    ]
    return Repo("cache", "LRUCache", src, [
        ("a fragment we read constantly still gets evicted",
         ("        self._data.move_to_end(key)\n        return self._data[key]", "        return self._data[key]")),
        ("the newest entry is the one thrown out",
         ("            self._data.popitem(last=False)", "            self._data.popitem(last=True)")),
    ], cases, "the fragment cache"), ""


def t_chunk(rng):
    n = rng.randrange(7, 20)
    size = rng.randrange(2, 6)
    while n % size == 0:
        n += 1
    src = '''"""Batch helpers for the bulk upload job."""


def chunk(seq, size):
    if size < 1:
        raise ValueError("size must be >= 1")
    return [seq[i:i + size] for i in range(0, len(seq), size)]
'''
    data = list(range(n))
    cases = [
        Case("keeps_remainder", f"chunk({data!r}, {size})", repr([data[i:i + size] for i in range(0, n, size)])),
        Case("exact_fit", "chunk([1, 2, 3, 4], 2)", "[[1, 2], [3, 4]]"),
        Case("bad_size", "chunk([1], 0)", raises="ValueError"),
    ]
    return Repo("batching", "chunk", src, [
        ("the last few rows of every upload are silently dropped",
         ("    return [seq[i:i + size] for i in range(0, len(seq), size)]",
          "    return [seq[i:i + size] for i in range(0, len(seq) - size + 1, size)]")),
        ("rows at the batch boundaries get uploaded twice",
         ("    return [seq[i:i + size] for i in range(0, len(seq), size)]",
          "    return [seq[i:i + size + 1] for i in range(0, len(seq), size)]")),
    ], cases, "the bulk upload batching"), ""


TEMPLATES = (t_pagination, t_discount, t_slugify, t_merge, t_backoff, t_dedupe, t_duration,
             t_inventory, t_lru, t_chunk)


# ---------------------------------------------------------------------------
def _with_prelude(r: Repo, prelude: str) -> Repo:
    if prelude:
        for c in r.cases:
            c.setup = [prelude] + c.setup
    return r


def make_tests(pkg: str, r: Repo, more: list, fixed_files: dict) -> dict:
    """The grader's `tests`: the shown cases of `r`, then the cases of `more` that differ
    from them, each with the outcome the reference solution (`fixed_files`) gives. The
    shown test file and the grader agree: every shown value equals the test's literal."""
    setup = f"from {pkg}.{r.module} import {r.imports}"
    raw = [{"setup": "\n".join(c.setup), "call": c.expr, "raises": c.raises} for c in r.cases]
    seen = {(x["setup"], x["call"]) for x in raw}
    for c in more:
        key = ("\n".join(c.setup), c.expr)
        if key not in seen:
            seen.add(key)
            raw.append({"setup": key[0], "call": c.expr, "raises": c.raises})
    expects = refgrade.expected_outcomes(fixed_files, setup, raw)
    for c, e in zip(r.cases, expects):
        if not c.raises:
            want = json.loads(json.dumps(ast.literal_eval(c.want)))
            if not refgrade.values_equal(e["value"], want):
                raise RuntimeError(f"case {c.name}: the reference gives {e['value']!r}, the test says {c.want}")
    return {"setup": setup,
            "cases": [{"setup": x["setup"], "call": x["call"], "expect": e} for x, e in zip(raw, expects)]}


def failing_report(files: dict, tests: dict, r: Repo, test_path: str,
                   rng: random.Random) -> tuple[str, int]:
    """Run the cases on `files` in the sandbox; render a pytest-style summary of which
    shown tests failed (as CI prints it) and return the failure count."""
    detail = refgrade.case_detail(files, tests)
    if detail is None:
        raise RuntimeError("test run failed")
    shown = [(f"test_{c.name}", ok) for c, ok in zip(r.cases, detail)]
    fails = [n for n, ok in shown if not ok]
    lines = ["============================= test session starts ==============================",
             f"collected {len(shown)} items", "",
             f"{test_path} " + "".join("." if ok else "F" for _, ok in shown), "",
             "=========================== short test summary info ============================"]
    lines += [f"FAILED {test_path}::{n}" for n in fails]
    lines.append(f"========================= {len(fails)} failed, {len(shown) - len(fails)} passed in "
                 f"{rng.randrange(5, 90) / 100:.2f}s =========================")
    return "\n".join(lines), len(fails)


SYSTEM_FULL = (
    "You are a code assistant embedded in a team's chat. When you change code, reply with each "
    "changed file in full, in its own fenced code block whose first line is `# file: <path>`. "
    "Do not change the tests.")
SYSTEM_DIFF = (
    "You are a code assistant. When you change code, reply with a unified diff (the format "
    "`git diff` prints, paths prefixed a/ and b/) that applies cleanly with `git apply`. "
    "Do not change the tests.")


def _build(rng: random.Random, target_tokens: int, recovery: bool) -> Item:
    tmpl = rng.choice(TEMPLATES)
    repo, prelude = tmpl(rng)
    repo = _with_prelude(repo, prelude)
    more, more_prelude = tmpl(random.Random(rng.getrandbits(64)))
    more = _with_prelude(more, more_prelude)
    if more.correct != repo.correct:
        raise RuntimeError(f"{tmpl.__name__}: the module text depends on the draw")
    pkg = rng.choice(T.PKGS)
    mod_path = f"src/{pkg}/{repo.module}.py"
    test_path = f"tests/test_{repo.module}.py"
    shown_tests = render_tests(pkg, repo)
    k = rng.randrange(len(repo.bugs))
    symptom, change = repo.bugs[k]
    buggy_src = apply_bug(repo.correct, change)
    files = {f"src/{pkg}/__init__.py": "", mod_path: buggy_src}
    fmt = rng.choice(("full_files", "unified_diff"))
    tests = make_tests(pkg, repo, more.cases, dict(files, **{mod_path: repo.correct}))
    report, n_fail = failing_report(files, tests, repo, test_path, rng)
    if n_fail == 0:
        raise RuntimeError(f"planted bug does not fail any test ({tmpl.__name__}, {k})")
    msgs = [{"role": "system", "content": SYSTEM_FULL if fmt == "full_files" else SYSTEM_DIFF}]
    pad = int(max(0, target_tokens - 1500) * H.CHARS_PER_TOKEN)
    if pad:
        F.pad_chat(rng, msgs, pad)
    who = T.first(rng)
    show = (f"`{mod_path}`:\n```python\n{buggy_src}```\n\n`{test_path}`:\n```python\n{shown_tests}```")
    intro = T.user_turn(rng, rng.choice((
        f"{who} from support says {symptom}.",
        f"bug report on {repo.story}: {symptom}.",
        f"so apparently {symptom}. this is {repo.story}.")),
        rng.choice(("CI is red too.", "here's the code and the failing run.",
                    "can you find the bug and fix it? smallest change possible please.")))
    other = [b for i, b in enumerate(repo.bugs) if i != k]
    if recovery and other:
        wrong_try = apply_bug(repo.correct, other[0][1])
        wrong_try_files = dict(files, **{mod_path: wrong_try})
        msgs.append({"role": "user", "content": intro + "\n\n" + show + "\n\n```\n" + report + "\n```"})
        if fmt == "full_files":
            attempt = f"Here's a fix:\n\n```python\n# file: {mod_path}\n{wrong_try}```"
        else:
            attempt = "Here's a fix:\n\n```diff\n" + refgrade.make_unified_diff(files, wrong_try_files) + "```"
        msgs.append({"role": "assistant", "content": attempt})
        report2, _ = failing_report(wrong_try_files, tests, repo, test_path, rng)
        msgs.append({"role": "user", "content": T.user_turn(rng, rng.choice((
            "that made it worse, other tests fail now. I reverted your change so the code is back to what I pasted.",
            "nope, CI still red (different failures). reverted it, the file is as above again.",
            "hmm that broke something else. I've rolled it back. try again from the original?")),
            greet=False) +
            "\n\n```\n" + report2 + "\n```"})
    else:
        msgs.append({"role": "user", "content": intro + "\n\n" + show + "\n\n```\n" + report + "\n```"})
    fixed = {mod_path: repo.correct}
    grader = {"kind": "patch", "files": files, "tests": tests, "format": fmt}

    def as_answer(new_files):
        if fmt == "full_files":
            body = "\n\n".join(f"```python\n# file: {p}\n{src}```" for p, src in new_files.items())
            return common.answer("Found it. " + body)
        return common.answer("The fix:\n\n```diff\n" + refgrade.make_unified_diff(files, dict(files, **new_files)) + "```")

    wrongs = [common.answer("Looks like an off-by-one somewhere in there.")]
    if other:
        wrongs.append(as_answer({mod_path: apply_bug(repo.correct, other[0][1])}))
    # Other ways a model writes a right answer: the `# file:` line just above the fence, and
    # an explanation and a note around the fix.
    if fmt == "full_files":
        right = [common.answer(f"The bug is in `{mod_path}`.\n\n# file: {mod_path}\n```python\n"
                               f"{repo.correct}```\n\nThis should turn the failing tests green; I haven't run them.")]
    else:
        right = [common.answer("The fix:\n\n```diff\ndiff --git a/" + mod_path + " b/" + mod_path + "\n"
                               + refgrade.make_unified_diff(files, dict(files, **fixed)) + "```\n\n"
                               "I haven't run the tests.")]
    row = {"family": "patch", "source": "generated", "messages": msgs, "tools": [], "grader": grader}
    return Item(row, as_answer(fixed), wrongs,
                {"template": tmpl.__name__, "bug": k, "format": fmt, "recovery": recovery}, right=right)


@register("patch.fix_bug", "patch", weight=2.0)
def fix_bug(rng, target_tokens):
    return _build(rng, target_tokens, recovery=False)


@register("patch.recover_after_bad_fix", "patch", weight=1.0)
def recover_after_bad_fix(rng, target_tokens):
    return _build(rng, target_tokens, recovery=True)
