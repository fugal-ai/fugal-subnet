"""Standalone code (~9%) and hard reasoning (~6%).

Code: parametric problems stated the way a colleague would ask, with a few
examples shown; the hidden tests are more inputs whose outputs the reference
implementation computes. Reasoning: scheduling, counting, calendar and logic
puzzles whose single answer is computed (and, for puzzles, proved unique) by
code.
"""
from __future__ import annotations

import datetime as dt
import itertools
import json
from fractions import Fraction

from .. import common
from . import Item, register
from . import filler as F
from . import harness as H
from . import text as T

CODE_SYSTEMS = ("You are a senior software engineer helping a colleague. Answer with working Python.",
                "You are a coding assistant. Put the complete solution in one ```python block.",
                "You are a helpful assistant.")
REASON_SYSTEM = ("You are a careful assistant. When a question has a single final answer, end your reply "
                 "with a line of the form `Answer: <answer>`.")


def _msgs(rng, system, target_tokens):
    msgs = [{"role": "system", "content": system}]
    pad = int(max(0, target_tokens - 700) * H.CHARS_PER_TOKEN)
    if pad:
        F.pad_chat(rng, msgs, pad)
    return msgs


# ---------------------------------------------------------------------------
# code_io problems: (description, function name, reference, input generator)

def merge_gap(intervals, gap):
    out = []
    for s, e in sorted(intervals):
        if out and s - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _gen_merge(rng):
    n = rng.randrange(1, 9)
    iv = []
    for _ in range(n):
        s = rng.randrange(0, 60)
        iv.append([s, s + rng.randrange(0, 10)])
    return [iv, rng.randrange(0, 4)]


def window_max(nums, w):
    best = cur = sum(nums[:w])
    for i in range(w, len(nums)):
        cur += nums[i] - nums[i - w]
        best = max(best, cur)
    return best


def _gen_window(rng):
    n = rng.randrange(3, 30)
    return [[rng.randrange(-50, 100) for _ in range(n)], rng.randrange(1, n + 1)]


def rle(s, keep_ones):
    out = []
    for ch, grp in itertools.groupby(s):
        k = len(list(grp))
        out.append(ch + (str(k) if keep_ones or k > 1 else ""))
    return "".join(out)


def _gen_rle(rng):
    return ["".join(rng.choice("aab") * rng.randrange(1, 5) for _ in range(rng.randrange(0, 7)))]


def balanced(s, pairs):
    close = {b: a for a, b in pairs}
    opens = {a for a, _ in pairs}
    st = []
    for ch in s:
        if ch in opens:
            st.append(ch)
        elif ch in close:
            if not st or st.pop() != close[ch]:
                return False
    return not st


def _gen_bal(rng, pairs):
    chars = "".join(a + b for a, b in pairs) + "xy"
    if rng.random() < .5:
        s = ""
        for _ in range(rng.randrange(1, 6)):
            a, b = rng.choice(pairs)
            s = rng.choice((a + s + b, s + a + b))
        return [s]
    return ["".join(rng.choice(chars) for _ in range(rng.randrange(0, 10)))]


def version_key_sort(versions):
    return sorted(versions, key=lambda v: (tuple(int(x) for x in v.split(".")), v))


def _gen_versions(rng):
    return [[".".join(str(rng.randrange(0, 13)) for _ in range(rng.randrange(1, 4)))
             for _ in range(rng.randrange(1, 8))]]


def avg_latency_top(lines, k):
    tot, cnt = {}, {}
    for ln in lines:
        method, path, status, ms = ln.split()
        if not status.startswith("2"):
            continue
        tot[path] = tot.get(path, 0) + int(ms)
        cnt[path] = cnt.get(path, 0) + 1
    avg = {p: tot[p] // cnt[p] for p in tot}
    return [p for p, _ in sorted(avg.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def _gen_lat(rng):
    paths = ["/api/" + rng.choice(F.NOUNS) + "s" for _ in range(4)]
    lines = [f"{rng.choice(('GET', 'POST'))} {rng.choice(paths)} {rng.choice((200, 200, 201, 404, 500))} "
             f"{rng.randrange(5, 900)}" for _ in range(rng.randrange(1, 14))]
    return [lines, rng.randrange(1, 4)]


CODE_PROBLEMS = [
    ("merge_bookings",
     "I've got room bookings as [start, end] minute offsets. Write `merge_bookings(intervals, gap)` that merges "
     "bookings that overlap or are separated by at most `gap` minutes, and returns the merged list sorted by start "
     "(each item a [start, end] list).",
     merge_gap, _gen_merge),
    ("best_window",
     "For the dashboard I need `best_window(nums, w)`: the largest sum of any `w` consecutive values in `nums` "
     "(1 <= w <= len(nums)). Values can be negative.",
     window_max, _gen_window),
    ("compress",
     "Write `compress(s)` for our log shrinker: run-length encode the string, writing each character followed by "
     "its run length, {ones}. Empty string gives empty string.",
     None, _gen_rle),
    ("is_balanced",
     "Write `is_balanced(s)` that returns True iff every bracket in `s` is closed in the right order. The bracket "
     "pairs in our template language are {pairs_txt}; every other character is ignored.",
     None, None),
    ("sort_versions",
     "Write `sort_versions(versions)` that sorts dotted version strings numerically segment by segment "
     "(so 1.10 comes after 1.9, and 1.2 comes before 1.2.0). Return a new list.",
     version_key_sort, _gen_versions),
    ("slowest_endpoints",
     "Our access log lines look like `GET /api/orders 200 123` (method, path, status, milliseconds). Write "
     "`slowest_endpoints(lines, k)`: only 2xx lines count; average each path's latency with integer floor "
     "division; return the k paths with the highest average, ties broken by path name ascending.",
     avg_latency_top, _gen_lat),
]


@register("code.function", "code", weight=2.0)
def code_function(rng, target_tokens):
    name, desc, ref, gen = rng.choice(CODE_PROBLEMS)
    if name == "compress":
        keep = rng.random() < .5
        desc = desc.format(ones="including runs of 1 (\"abb\" -> \"a1b2\")" if keep
                           else "but leave out the count when it is 1 (\"abb\" -> \"ab2\")")
        ref = (lambda s, _k=keep: rle(s, _k))
    elif name == "is_balanced":
        pairs = rng.sample([("(", ")"), ("[", "]"), ("{", "}"), ("<", ">")], rng.randrange(2, 4))
        desc = desc.format(pairs_txt=", ".join(a + b for a, b in pairs))
        ref = (lambda s, _p=pairs: balanced(s, _p))
        gen = (lambda r, _p=pairs: _gen_bal(r, _p))
    inputs = list(_EDGE.get(name, lambda r: [])(rng))
    if name == "is_balanced":
        a, b = pairs[0]
        inputs += [[b + a], [a], [a + b]]
    seen = {json.dumps(x) for x in inputs}
    while len(inputs) < 12:
        x = gen(rng)
        key = json.dumps(x)
        if key not in seen:
            seen.add(key)
            inputs.append(x)
    tests = [{"input": x, "output": ref(*json.loads(json.dumps(x)))} for x in inputs]
    rng.shuffle(tests)
    shown = tests[:3]
    ex = "\n".join(f"  {name}({', '.join(json.dumps(a) for a in t['input'])}) -> {json.dumps(t['output'])}"
                   for t in shown)
    msgs = _msgs(rng, rng.choice(CODE_SYSTEMS), target_tokens)
    msgs.append({"role": "user", "content": T.user_turn(rng, desc) + f"\n\nExamples:\n{ex}\n\n" +
                 rng.choice(("Standard library only.", "No external packages please.", "Keep it simple."))})
    g = {"kind": "code_io", "entry": f"function:{name}", "tests": tests}
    src = _REFERENCE_SRC[name](desc)
    good = common.answer(f"```python\n{src}\n```")
    bad = common.answer(f"```python\ndef {name}(*args):\n    return None\n```")
    almost = common.answer("```python\n" + _ALMOST_SRC[name] + "\n```")
    return Item({"family": "code", "source": "generated", "messages": msgs, "tools": [], "grader": g},
                good, [bad, almost], {"problem": name})


# Boundary inputs every instance carries, so a near-miss solution cannot pass.
_EDGE = {
    "merge_bookings": lambda r: [[[[1, 3], [3 + g, 8], [20, 21]], g] for g in (0, r.randrange(1, 4))],
    "best_window": lambda r: [[[-5, -2, -9], 1], [[4, -1, 4], 3]],
    "sort_versions": lambda r: [[["1.10", "1.9", "1.2.0", "1.2"]]],
    "slowest_endpoints": lambda r: [[["GET /a 200 10", "GET /b 200 10", "GET /c 500 900", "GET /a 200 11"], 2]],
    "is_balanced": lambda r: [["(]"], [""]],
    "compress": lambda r: [["abb"], [""], ["aaab"]],
}


def _src_compress(desc):
    keep = "a1b2" in desc
    return ("import itertools\n\ndef compress(s):\n    out = []\n    for ch, grp in itertools.groupby(s):\n"
            "        k = len(list(grp))\n" + (
                "        out.append(ch + str(k))\n" if keep else
                "        out.append(ch + (str(k) if k > 1 else ''))\n") + "    return ''.join(out)")


def _src_balanced(desc):
    pairs_txt = desc.split("are ")[1].split(";")[0]
    pairs = [p.strip() for p in pairs_txt.split(",")]
    return ("def is_balanced(s):\n    pairs = {" + ", ".join(f"{p[1]!r}: {p[0]!r}" for p in pairs) + "}\n"
            "    opens = set(pairs.values())\n    st = []\n    for ch in s:\n        if ch in opens:\n"
            "            st.append(ch)\n        elif ch in pairs:\n            if not st or st.pop() != pairs[ch]:\n"
            "                return False\n    return not st")


_REFERENCE_SRC = {
    "merge_bookings": lambda d: ("def merge_bookings(intervals, gap):\n    out = []\n    for s, e in sorted(intervals):\n"
                                 "        if out and s - out[-1][1] <= gap:\n            out[-1][1] = max(out[-1][1], e)\n"
                                 "        else:\n            out.append([s, e])\n    return out"),
    "best_window": lambda d: ("def best_window(nums, w):\n    best = cur = sum(nums[:w])\n    for i in range(w, len(nums)):\n"
                              "        cur += nums[i] - nums[i - w]\n        best = max(best, cur)\n    return best"),
    "compress": _src_compress,
    "is_balanced": _src_balanced,
    "sort_versions": lambda d: ("def sort_versions(versions):\n"
                                "    return sorted(versions, key=lambda v: (tuple(int(x) for x in v.split('.')), v))"),
    "slowest_endpoints": lambda d: (
        "def slowest_endpoints(lines, k):\n    tot, cnt = {}, {}\n    for ln in lines:\n"
        "        method, path, status, ms = ln.split()\n        if not status.startswith('2'):\n            continue\n"
        "        tot[path] = tot.get(path, 0) + int(ms)\n        cnt[path] = cnt.get(path, 0) + 1\n"
        "    avg = {p: tot[p] // cnt[p] for p in tot}\n"
        "    return [p for p, _ in sorted(avg.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]"),
}
_ALMOST_SRC = {
    "merge_bookings": ("def merge_bookings(intervals, gap):\n    out = []\n    for s, e in sorted(intervals):\n"
                       "        if out and s - out[-1][1] < gap:\n            out[-1][1] = max(out[-1][1], e)\n"
                       "        else:\n            out.append([s, e])\n    return out"),
    "best_window": "def best_window(nums, w):\n    return max(nums) * w",
    "compress": "def compress(s):\n    return s",
    "is_balanced": "def is_balanced(s):\n    return s.count('(') == s.count(')')",
    "sort_versions": "def sort_versions(versions):\n    return sorted(versions)",
    "slowest_endpoints": ("def slowest_endpoints(lines, k):\n    tot = {}\n    for ln in lines:\n"
                          "        m, p, st, ms = ln.split()\n        tot[p] = max(tot.get(p, 0), int(ms))\n"
                          "    return sorted(tot, key=lambda p: -tot[p])[:k]"),
}


@register("code.stdin_balances", "code", weight=1.0)
def stdin_balances(rng, target_tokens):
    """A whole program: read transfers from stdin, print final balances."""
    people = T.distinct_firsts(rng, rng.randrange(3, 6))
    fmt_cents = rng.random() < .5

    def solve(text):
        bal = {}
        lines = text.strip().split("\n")
        for ln in lines[1:]:
            a, b, amt = ln.split()
            bal[a] = bal.get(a, 0) - int(amt)
            bal[b] = bal.get(b, 0) + int(amt)
        out = []
        for p in sorted(bal):
            v = bal[p]
            out.append(f"{p} {'-' if v < 0 else ''}{abs(v) // 100}.{abs(v) % 100:02d}" if fmt_cents
                       else f"{p} {v}")
        return "\n".join(out)

    def make_input():
        n = rng.randrange(1, 8)
        rows = []
        for _ in range(n):
            a, b = rng.sample(people, 2)
            rows.append(f"{a} {b} {rng.randrange(1, 5000)}")
        return f"{n}\n" + "\n".join(rows) + "\n"

    tests = []
    for _ in range(6):
        x = make_input()
        tests.append({"input": x, "output": solve(x)})
    spec = ("print each person's balance as `name dollars.cents` (amounts are in cents; negative balances get a "
            "leading minus)" if fmt_cents else "print each person's balance in cents as `name amount`")
    msgs = _msgs(rng, rng.choice(CODE_SYSTEMS), target_tokens)
    msgs.append({"role": "user", "content": T.user_turn(
        rng, "need a little script for splitting trip costs. stdin: first line n, then n lines `payer payee amount` "
             f"meaning payer sent payee that many cents. {spec}, one per line, sorted by name. only people who "
             "appear in the input.") + f"\n\nexample input:\n```\n{tests[0]['input']}```\nexpected output:\n```\n"
             f"{tests[0]['output']}\n```"})
    src = ("import sys\n\ndef main():\n    lines = sys.stdin.read().strip().split('\\n')\n    bal = {}\n"
           "    for ln in lines[1:]:\n        a, b, amt = ln.split()\n        bal[a] = bal.get(a, 0) - int(amt)\n"
           "        bal[b] = bal.get(b, 0) + int(amt)\n    for p in sorted(bal):\n        v = bal[p]\n" +
           ("        sign = '-' if v < 0 else ''\n        print(f'{p} {sign}{abs(v) // 100}.{abs(v) % 100:02d}')\n"
            if fmt_cents else "        print(p, v)\n") + "\nmain()")
    g = {"kind": "code_io", "entry": "stdin", "tests": tests}
    return Item({"family": "code", "source": "generated", "messages": msgs, "tools": [], "grader": g},
                common.answer(f"```python\n{src}\n```"),
                [common.answer("```python\nprint('ok')\n```"),
                 common.answer("```python\n" + src.replace("bal[a] = bal.get(a, 0) - int(amt)",
                                                         "bal[a] = bal.get(a, 0) + int(amt)") + "\n```")])


# ---------------------------------------------------------------------------
def _hm(m):
    return f"{m // 60:02d}:{m % 60:02d}"


@register("reason.meeting_slot", "reason", weight=1.0)
def meeting_slot(rng, target_tokens):
    """Earliest common free slot of a given length across three calendars."""
    people = T.distinct_firsts(rng, 3)
    length = rng.choice((30, 45, 60, 90))
    for _ in range(100):
        busy = {}
        for p in people:
            blocks = []
            for _ in range(rng.randrange(2, 5)):
                s = rng.randrange(9 * 4, 16 * 4) * 15
                blocks.append((s, s + rng.choice((30, 45, 60, 90, 120))))
            busy[p] = sorted(blocks)
        slot = None
        for start in range(9 * 60, 17 * 60 - length + 1, 15):
            if all(not (start < e and s < start + length) for b in busy.values() for s, e in b):
                slot = start
                break
        if slot is not None and slot > 9 * 60:
            break
    if slot is None:
        raise RuntimeError("no free slot found")
    msgs = _msgs(rng, REASON_SYSTEM, target_tokens)
    cal = "\n".join(f"{p}: busy " + ", ".join(f"{_hm(s)}-{_hm(min(e, 17 * 60))}" for s, e in b)
                    for p, b in busy.items())
    msgs.append({"role": "user", "content": T.user_turn(
        rng, f"I need a {length}-minute slot with {', '.join(people[:2])} and {people[2]} today, working hours "
             "09:00-17:00, starting on a quarter hour. what's the earliest start time that works? give it as "
             "HH:MM (24h).") + "\n\n" + cal})
    ans = _hm(slot)
    later = _hm(slot + 15) if slot + 15 + length <= 17 * 60 else "09:00"
    return Item({"family": "reason", "source": "generated", "messages": msgs, "tools": [],
                 "grader": {"kind": "exact", "answer": ans, "normalize": "text"}},
                common.answer(f"Checking each calendar, the first gap long enough is at {ans}.\n\nAnswer: {ans}"),
                [common.answer(f"Answer: {later}"), common.answer("Answer: 09:00" if ans != "09:00" else "Answer: 09:15")])


@register("reason.grid_paths", "reason", weight=0.8)
def grid_paths(rng, target_tokens):
    """Count monotone paths through a warehouse grid with blocked aisles."""
    r, c = rng.randrange(3, 7), rng.randrange(3, 7)
    while True:
        blocked = set()
        want = rng.randrange(1, 5)
        while len(blocked) < want:
            cell = (rng.randrange(r), rng.randrange(c))
            if cell not in ((0, 0), (r - 1, c - 1)):
                blocked.add(cell)
        ways = [[0] * c for _ in range(r)]
        for i in range(r):
            for j in range(c):
                if (i, j) in blocked:
                    continue
                ways[i][j] = 1 if (i, j) == (0, 0) else (ways[i - 1][j] if i else 0) + (ways[i][j - 1] if j else 0)
        if ways[r - 1][c - 1] > 0:
            break
    grid = "\n".join("".join("#" if (i, j) in blocked else "." for j in range(c)) for i in range(r))
    msgs = _msgs(rng, REASON_SYSTEM, target_tokens)
    msgs.append({"role": "user", "content": T.user_turn(
        rng, f"our picking robot starts top-left and ends bottom-right of this {r}x{c} floor grid, moving only "
             "right or down, and it can't enter # cells. how many distinct routes are there?") +
        f"\n\n```\n{grid}\n```"})
    n = ways[r - 1][c - 1]
    return Item({"family": "reason", "source": "generated", "messages": msgs, "tools": [],
                 "grader": {"kind": "exact", "answer": str(n), "normalize": "number"}},
                common.answer(f"Counting with dynamic programming over the grid gives {n} routes.\n\nAnswer: {n}"),
                [common.answer(f"Answer: {n + 1}"), common.answer(f"There are {n * 2} routes.")])


@register("reason.business_days", "reason", weight=0.8)
def business_days(rng, target_tokens):
    """Business days between two dates, skipping weekends and named holidays."""
    start = dt.date(2027, rng.randrange(1, 12), rng.randrange(1, 28))
    end = start + dt.timedelta(days=rng.randrange(10, 60))
    span = (end - start).days
    hol = sorted({start + dt.timedelta(days=rng.randrange(1, span)) for _ in range(rng.randrange(1, 4))})
    n = sum(1 for k in range(span) if (start + dt.timedelta(days=k)).weekday() < 5
            and (start + dt.timedelta(days=k)) not in hol)
    msgs = _msgs(rng, REASON_SYSTEM, target_tokens)
    msgs.append({"role": "user", "content": T.user_turn(
        rng, f"contract work starts {start.isoformat()} ({start.strftime('%A')}) and the deadline is "
             f"{end.isoformat()} (not counting that day). office holidays in between: "
             f"{', '.join(h.isoformat() for h in hol)}. how many working days (Mon-Fri, minus holidays) do we have?")})
    return Item({"family": "reason", "source": "generated", "messages": msgs, "tools": [],
                 "grader": {"kind": "exact", "answer": str(n), "normalize": "number"}},
                common.answer(f"Answer: {n}"), [common.answer(f"Answer: {n + 1}"), common.answer(f"Answer: {span}")])


@register("reason.logic_puzzle", "reason", weight=0.8)
def logic_puzzle(rng, target_tokens):
    """Four people, two attributes, clues added until exactly one assignment fits."""
    people = T.distinct_firsts(rng, 4)
    a_name, a_vals = rng.choice((("drink", ["tea", "coffee", "juice", "water"]),
                                 ("desk", ["window", "door", "corner", "middle"])))
    b_name, b_vals = rng.choice((("pet", ["cat", "dog", "parrot", "fish"]),
                                 ("project", ["billing", "search", "mobile", "infra"])))
    pa = rng.sample(a_vals, 4)
    pb = rng.sample(b_vals, 4)
    truth = (tuple(pa), tuple(pb))
    all_a = list(itertools.permutations(a_vals))
    all_b = list(itertools.permutations(b_vals))

    def clue_holds(cl, A, B):
        t, x, y = cl
        if t == "has_a":
            return A[people.index(x)] == y
        if t == "not_a":
            return A[people.index(x)] != y
        if t == "not_b":
            return B[people.index(x)] != y
        if t == "a_b":
            return B[A.index(x)] == y
        return True

    def candidates(clues):
        return [(A, B) for A in all_a for B in all_b if all(clue_holds(cl, A, B) for cl in clues)]

    clues = []
    target_person = rng.randrange(4)
    pool = ([("not_a", p, v) for i, p in enumerate(people) for v in a_vals if pa[i] != v]
            + [("not_b", p, v) for i, p in enumerate(people) for v in b_vals if pb[i] != v]
            + [("a_b", pa[i], pb[i]) for i in range(4)]
            + [("has_a", people[i], pa[i]) for i in range(4) if i != target_person])
    rng.shuffle(pool)
    cands = candidates(clues)
    for cl in pool:
        if len(cands) == 1:
            break
        new = [cd for cd in cands if clue_holds(cl, *cd)]
        if len(new) < len(cands):
            clues.append(cl)
            cands = new
    assert cands == [truth]

    def say(cl):
        t, x, y = cl
        return {"has_a": f"{x}'s {a_name} is {y}.", "not_a": f"{x}'s {a_name} is not {y}.",
                "not_b": f"{x} is not on {y}." if b_name == "project" else f"{x} doesn't have the {y}.",
                "a_b": (f"Whoever has the {x} {a_name} is on {y}." if b_name == "project"
                        else f"Whoever's {a_name} is {x} has the {y}.")}[t]
    ask_val = pb[target_person]
    q = (f"Who is on {ask_val}?" if b_name == "project" else f"Who has the {ask_val}?")
    msgs = _msgs(rng, REASON_SYSTEM, target_tokens)
    msgs.append({"role": "user", "content": T.user_turn(
        rng, f"team offsite puzzle, I'm stuck. {', '.join(people[:3])} and {people[3]} each have a different "
             f"{a_name} ({', '.join(a_vals)}) and a different {b_name} ({', '.join(b_vals)}).") +
        "\n\n" + "\n".join(f"{i + 1}. {say(c)}" for i, c in enumerate(clues)) + f"\n\n{q}"})
    ans = people[target_person]
    wrong = people[(target_person + 1) % 4]
    return Item({"family": "reason", "source": "generated", "messages": msgs, "tools": [],
                 "grader": {"kind": "exact", "answer": ans, "normalize": "text"}},
                common.answer(f"Working through the clues leaves one arrangement.\n\nAnswer: {ans}"),
                [common.answer(f"Answer: {wrong}")], {"clues": len(clues)})


@register("reason.probability", "reason", weight=0.6)
def probability(rng, target_tokens):
    """Exact probability of drawing two of a colour without replacement."""
    k = {c: rng.randrange(1, 8) for c in ("red", "blue", "green")}
    col = rng.choice(list(k))
    n = sum(k.values())
    p = Fraction(k[col], n) * Fraction(k[col] - 1, n - 1)
    msgs = _msgs(rng, REASON_SYSTEM, target_tokens)
    msgs.append({"role": "user", "content": T.user_turn(
        rng, f"a raffle box has {k['red']} red, {k['blue']} blue and {k['green']} green tickets. we draw two without "
             f"putting the first back. what's the probability both are {col}? exact fraction please.")})
    ans = f"{p.numerator}/{p.denominator}" if p else "0"
    wrong = Fraction(k[col], n) ** 2
    return Item({"family": "reason", "source": "generated", "messages": msgs, "tools": [],
                 "grader": {"kind": "exact", "answer": ans, "normalize": "number"}},
                common.answer(f"P = {k[col]}/{n} x {k[col] - 1}/{n - 1}.\n\nAnswer: {ans}"),
                [common.answer(f"Answer: {wrong.numerator}/{wrong.denominator}"),
                 common.answer(f"Answer: \\(\\frac{{{wrong.numerator}}}{{{wrong.denominator}}}\\)")],
                right=[common.answer(f"The probability is \\(\\frac{{{k[col]}}}{{{n}}}\\times"
                                     f"\\frac{{{k[col] - 1}}}{{{n - 1}}}\\).\n\nAnswer: "
                                     f"\\(\\frac{{{p.numerator}}}{{{p.denominator}}}\\)")] if p else [])
