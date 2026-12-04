#!/usr/bin/env python3
"""Side-by-side check of the v5.2 wording against RouterArena's: the same questions, asked in
both wordings to the same models with the pinned request, graded by graders_arena.

    uv run python scripts/experiments/wording_ab.py --pool <stored pool_v5.json.gz> --dry-run
    uv run python scripts/experiments/wording_ab.py --pool <stored pool> --live      [PAID]

[PAID ~$1 with the defaults: 200 questions x 2 models x 2 wordings = 800 calls to cheap
entries. Never run without the owner's approval; --dry-run (the default) calls nothing and
prints the plan and an upper bound on the cost.]

Questions: N (default 200) non-code questions drawn across datasets by the exam mix
(arena_sets.weights_ppm, largest remainder, at least one per dataset that has questions), in
each dataset the first by sha256("wording-ab:<id>"): deterministic. Multiple-choice items are
asked as stored (no remix). Code items are left out: their prompt is the same in every era.

Requests: each model is a menu entry of the pinned v4 seed (menu_state.load_seed); the request
is td_v4.entry_request (model, reasoning, max_tokens, provider order, no fallbacks) with the
system prompt every exam call carries (config.HARNESS_SYSTEM_PROMPT_V3), as tee/harness.py
sends it. --max-tokens caps the completion (a change to the pinned request; the bound uses it).

Output: per dataset, accuracy (mean label / Y_SCALE) under each wording and the agreement of
the two labels (both right or both wrong; METEOR: within 0.1), and the totals; with --out,
every call's prompt, reply and label as JSON lines.

The OpenRouter key is read in-process from ~/.fugal/openrouter.key only on --live, never
printed or logged.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from fugal_subnet import config  # noqa: E402
from fugal_subnet import graders_arena as G  # noqa: E402
from fugal_subnet import menu_state as ms  # noqa: E402
from fugal_subnet.benchmarks import arena_sets as A  # noqa: E402

DEFAULT_MODELS = ("openai/gpt-6-luna@low", "deepseek/deepseek-v4-flash@low")
URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_PATH = os.path.expanduser("~/.fugal/openrouter.key")
CHARS_PER_TOKEN = 3          # a cautious (high) token count for the prompt bound


def pick(pool: list[dict], n: int) -> list[str]:
    """`n` non-code question ids spread across datasets by the exam mix."""
    by_ds: dict[str, list[str]] = defaultdict(list)
    for q in pool:
        if A.dataset_key(q) != "LiveCodeBench":
            by_ds[A.dataset_key(q)].append(q["question_id"])
    w = {k: v for k, v in A.weights_ppm().items() if k in by_ds}
    total = sum(w.values())
    quota = {k: max(1, (n * v) // total) for k, v in w.items()}
    rest = sorted(w, key=lambda k: (-((n * w[k]) % total), k))
    i = 0
    while sum(quota.values()) < n:
        quota[rest[i % len(rest)]] += 1
        i += 1
    while sum(quota.values()) > n:                  # floors of 1 can overshoot
        k = max(quota, key=lambda k: (quota[k], k))
        quota[k] -= 1
    out = []
    for k in sorted(quota):
        ids = sorted(by_ds[k], key=lambda q: hashlib.sha256(f"wording-ab:{q}".encode()).digest())
        out.extend(ids[:quota[k]])
    return out


def requests_for(models) -> dict[str, dict]:
    from fugal_subnet.tee import td_v4
    seed = ms.load_seed()
    return {m: td_v4.entry_request(seed, m) for m in models}


def price(models) -> dict[str, tuple[Fraction, Fraction]]:
    """Dollars per input and output token, from the pinned seed."""
    seed = ms.load_seed()
    return {m: (Fraction(seed.entry(m).price_in, ms.PICO), Fraction(seed.entry(m).price_out,
                                                                    ms.PICO)) for m in models}


def bound(items, models, reqs, max_tokens) -> Fraction:
    """An upper bound on the spend: every prompt at CHARS_PER_TOKEN, every completion at its
    cap, both wordings, no retries."""
    p = price(models)
    sys_chars = len(config.HARNESS_SYSTEM_PROMPT_V3 or "")
    total = Fraction(0)
    for m in models:
        cap = min(int(reqs[m]["max_tokens"]), max_tokens) if max_tokens else int(
            reqs[m]["max_tokens"])
        for a, b in items:
            for q in (a, b):
                tin = (len(q["prompt"]) + sys_chars) // CHARS_PER_TOKEN + 50
                total += p[m][0] * tin + p[m][1] * cap
    return total


def call(key: str, req: dict, prompt: str, max_tokens: int | None) -> tuple[str | None, dict]:
    import urllib.request
    body = dict(req)
    if max_tokens:
        body["max_tokens"] = min(int(body["max_tokens"]), int(max_tokens))
    messages = [{"role": "user", "content": prompt}]
    if config.HARNESS_SYSTEM_PROMPT_V3:
        messages.insert(0, {"role": "system", "content": config.HARNESS_SYSTEM_PROMPT_V3})
    body["messages"] = messages
    r = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST",
                               headers={"Authorization": f"Bearer {key}",
                                        "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=600) as resp:
            d = json.loads(resp.read())
    except Exception as e:  # noqa: BLE001 - a failed call is reported, not graded
        return None, {"error": type(e).__name__}
    try:
        return d["choices"][0]["message"].get("content") or "", d.get("usage") or {}
    except (KeyError, IndexError, TypeError):
        return None, {"error": "no choices"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pool", required=True, help="the stored v5 pool (scripts/build_pool_v5.py)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS),
                    help="comma-separated menu entry ids of the pinned seed")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="completion cap per call (0, the default: the entry's own, the pinned "
                         "request exactly; a cap changes the request and bounds the spend)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None, help="JSON lines of every call (with --live)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True)
    mode.add_argument("--live", action="store_true", help="[PAID] call the models")
    args = ap.parse_args()

    opener = gzip.open if args.pool.endswith(".gz") else open
    with opener(args.pool, "rt", encoding="utf-8") as f:
        pool = json.load(f)
    ids = set(pick(pool, args.n))
    old = {q["question_id"]: q for q in A.view_v5_1(pool) if q["question_id"] in ids}
    new = {q["question_id"]: q for q in A.view_v5_2([q for q in pool if q["question_id"] in ids])}
    items = [(old[q], new[q]) for q in sorted(ids)]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    reqs = requests_for(models)
    cost = bound(items, models, reqs, args.max_tokens)
    mix = Counter(A.dataset_key(a) for a, _b in items)
    print(f"plan: {len(items)} questions x {len(models)} models x 2 wordings = "
          f"{len(items) * len(models) * 2} calls")
    print("models: " + ", ".join(f"{m} (max_tokens {min(int(reqs[m]['max_tokens']), args.max_tokens) if args.max_tokens else reqs[m]['max_tokens']})" for m in models))  # noqa: E501
    print("datasets: " + ", ".join(f"{k} {v}" for k, v in sorted(mix.items())))
    typical = bound(items, models, reqs, 1500)
    print(f"upper bound on spend: ${float(cost):.2f} (every completion at its cap, no retries); "
          f"at 1,500 completion tokens a call: ${float(typical):.2f}")
    if not args.live:
        print("dry run: nothing called (--live calls the models: PAID, needs the owner's approval)")
        return 0

    with open(KEY_PATH, encoding="utf-8") as f:
        key = f.read().strip()
    if not key:
        raise SystemExit("no key at ~/.fugal/openrouter.key")
    jobs = [(m, w, a if w == "v5.1" else b) for m in models for a, b in items
            for w in ("v5.1", "v5.2")]
    results: dict = {}
    out = open(args.out, "w", encoding="utf-8") if args.out else None
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(call, key, reqs[m], q["prompt"], args.max_tokens): (m, w, q)
                for m, w, q in jobs}
        for fut in cf.as_completed(futs):
            m, w, q = futs[fut]
            reply, usage = fut.result()
            label = None if reply is None else G.grade(q, reply)
            results[(m, w, q["question_id"])] = label
            if out:
                out.write(json.dumps({"model": m, "wording": w, "question_id": q["question_id"],
                                      "dataset": A.dataset_key(q), "prompt": q["prompt"],
                                      "reply": reply, "label": label, "usage": usage}) + "\n")
    if out:
        out.close()
    print(f"{len(jobs)} calls in {time.time() - t0:.0f} s")
    for m in models:
        rows: dict[str, Counter] = defaultdict(Counter)
        for a, _b in items:
            qid, ds = a["question_id"], A.dataset_key(a)
            x, y = results.get((m, "v5.1", qid)), results.get((m, "v5.2", qid))
            r = rows[ds]
            r["n"] += 1
            if x is None or y is None:
                r["failed"] += 1
                continue
            r["graded"] += 1
            r["old"] += x
            r["new"] += y
            r["agree"] += int(abs(x - y) <= G.Y_SCALE // 10)
        print(f"\n{m}\n{'dataset':28s} {'n':>4s} {'acc old':>8s} {'acc new':>8s} "
              f"{'agree':>6s} {'failed':>6s}")
        tot = Counter()
        for ds, r in sorted(rows.items()):
            tot.update(r)
            g = max(r["graded"], 1)
            print(f"{ds:28s} {r['n']:4d} {r['old'] / g / G.Y_SCALE:8.3f} "
                  f"{r['new'] / g / G.Y_SCALE:8.3f} {r['agree'] / g:6.2f} {r['failed']:6d}")
        g = max(tot["graded"], 1)
        print(f"{'TOTAL':28s} {tot['n']:4d} {tot['old'] / g / G.Y_SCALE:8.3f} "
              f"{tot['new'] / g / G.Y_SCALE:8.3f} {tot['agree'] / g:6.2f} {tot['failed']:6d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
