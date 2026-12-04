#!/usr/bin/env python3
"""Measure menu entries that have no published history, for the v5.2 seed's `--new` file
(scripts/build_menu_v5_2_seed.py).

    uv run python scripts/experiments/measure_new_entries.py                       # dry run
    uv run python scripts/experiments/measure_new_entries.py --live --max-spend 5 \\
        --out data/menu_v5_2_new_entries.json                                        [PAID]

[PAID with --live: N calls (default 40) per candidate at its pinned request. Never run
without the owner's approval; --dry-run (the default) calls nothing and prints each
candidate's request, its listing facts and an upper bound on the spend.]

Candidates: `model@effort` (that reasoning effort), `model` (reasoning {"enabled": true}) or
`model@auto` (auto_propose's own choice: the default effort when every host takes one, else
enabled). Each request is built from the listing snapshot the seed builder prices from
(--listing, default the builder's) by auto_propose.candidate, the function a miner's
automatic proposal uses: hosts on the shipped signed list, healthy, first-party or with a
pinned quantization, ranked first-party, then 8 bits or more, then cheapest; the answer limit
of the pinned hosts; every rule a proposal must pass. Then the seed builder's own check of a
new entry (build_menu_v5_2_seed.new_entry) is run on it, so a request this prints as
admissible is one the builder takes. Cooldown records are reported, not applied (the seed
drops the seeded ids' records).

Lab and host list: the signed list the shipped seed names, or the release's shipped list when
the seed names an older one. `--list FILE` builds the requests under an unsigned draft list
instead (parsed, not verified: the next serial before the owner signs it); the seed builder
later checks every measured request under the list the release ships.

Questions: N exam-part questions of the v5.2 pool (arena_sets.view_v5_2 of the stored pool,
--pool) spread across datasets by the exam mix (arena_sets.weights_ppm, largest remainder),
in each dataset the first by sha256("measure-new:<id>"): the same questions for every
candidate. Prompts are as stored in the v5.2 wording (no per-epoch option remix: it moves
the options, not the length). Each call sends the entry's wire request (td_v4.wire_request)
with the system prompt every exam call carries (config.HARNESS_SYSTEM_PROMPT_V3), and waits
the proxy's deadline for it (config.call_deadline_s): a call that does not complete in time
is a failure, as in the harness.

Output (--live): per candidate the answered rate, accuracy over graded answers (code items
only with --exec-code, in graders_code's sandbox) and cost; and --out, the `--new` JSON: the
request and token means in the menu's units (milli-tokens a call, the mean prompt and
completion tokens OpenRouter reports for the answered calls, rounded half up) with
token_pairs = the answered calls they come from. --log writes every call as JSON lines.

Spend: --max-spend (dollars) is a hard cap. Before each call its upper bound (prompt at
CHARS_PER_TOKEN, completion at the answer limit, at the dearer pinned host's listed price)
is reserved; a call whose reservation would pass the cap is not made. A finished call's
reservation is replaced by its cost (usage.cost when OpenRouter reports it, else its tokens at
the dearer listed price).

The OpenRouter key is read in-process from ~/.fugal/openrouter.key only with --live, and is
never printed or logged; a failed call is reported by its exception type and HTTP status
only, never by upstream text.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses
import gzip
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from fractions import Fraction

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from fugal_subnet import auto_propose as ap  # noqa: E402
from fugal_subnet import chain_proposals as cp  # noqa: E402
from fugal_subnet import config, ra_pricing  # noqa: E402
from fugal_subnet import menu_publish as mp  # noqa: E402
from fugal_subnet import menu_rules as mr  # noqa: E402
from fugal_subnet import menu_state as ms  # noqa: E402

URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_PATH = os.path.expanduser("~/.fugal/openrouter.key")
DEFAULT_POOL = os.path.expanduser("~/fugal-deploy/v013-W/pool_v5_stored.json.gz")
CHARS_PER_TOKEN = 3          # a cautious (high) token count for the prompt bound
TYPICAL_OUT = 1500           # completion tokens a call, for the "typical" figure
# The candidates (2026-12-04): each at the cheapest reasoning setting its hosts take.
DEFAULT_CANDIDATES = (
    "amazon/ergo-1.0",
    "qwen/qwen4-35b-a3b@low",
    "tencent/hy4-flash",
    "google/gemini-3.7-flash@low",
    "google/gemini-3.5-flash-lite@low",
    "z-ai/glm-5.3-flash@low",
    "xiaomi/mimo-v2.6-flash-mopd",
)


def _builder():
    path = os.path.join(ROOT, "scripts", "build_menu_v5_2_seed.py")
    spec = importlib.util.spec_from_file_location("build_menu_v5_2_seed", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_candidate(text: str) -> tuple[str, tuple | None]:
    """(model, the fixed reasoning setting or None for auto_propose's choice)."""
    model, _, setting = text.strip().partition("@")
    if not setting:
        return model, ("enabled", True)
    if setting == "auto":
        return model, None
    return model, ("effort", setting)


# --- the request and the listing facts ----------------------------------------------------


@dataclasses.dataclass
class Plan:
    name: str
    model: str
    facts: list[str]
    choice: ap.Choice | None = None
    why: str = ""
    item: dict | None = None            # the --new item, token means still to measure
    request: dict | None = None         # the wire request
    price: tuple[Fraction, Fraction] = (Fraction(0), Fraction(0))   # dollars a token, dearer host
    max_tokens: int = 0


def host_facts(model: str, page: bytes, allow) -> list[str]:
    """One line per listed endpoint: price, limit, quantization, health, reasoning, and what
    the signed list and the first-party/quantization rules say of it."""
    lab = model.split("/", 1)[0]
    doc = json.loads(page)
    health = ap._endpoint_health(page)
    out = []
    for ep in doc["data"]["endpoints"]:
        tag = ep.get("tag")
        if not isinstance(tag, str):
            continue
        params = ep.get("supported_parameters") or []
        quant = mr.pinned_quantization([tag])
        if any(s in mr.HOST_TIER_SUFFIXES for s in tag.split("/")[1:]):
            verdict = "a service tier (never proposed automatically)"
        else:
            refusal = (mr._check_host(tag, quant, lab, allow) if quant is not None
                       else mr.Refusal("quantization", "two quantization segments"))
            verdict = "allowed" if refusal is None else str(refusal)
        p = ep.get("pricing") or {}
        out.append(f"    {tag:34s} {str(ep.get('quantization')):8s} "
                   f"in {p.get('prompt')} out {p.get('completion')} "
                   f"limit {ep.get('max_completion_tokens')} "
                   f"{'healthy' if health.get(tag) else 'UNHEALTHY'} "
                   f"effort={'yes' if 'reasoning_effort' in params else 'no'} "
                   f"reasoning={'yes' if 'reasoning' in params else 'no'}: {verdict}")
    return out


def plan_for(text: str, pages: dict, allow, menu: ms.MenuState, retired: dict, b) -> Plan:
    model, fixed = parse_candidate(text)
    plan = Plan(text, model, [])
    lab = model.split("/", 1)[0]
    plan.facts.append(f"  lab {lab!r} on the signed list (serial {allow.serial}): "
                      f"{'yes' if lab in allow.labs else 'NO'}; first-party hosts for it: "
                      f"{sorted(allow.first_party_of(lab)) or 'none'}")
    page = pages.get(model)
    if page is None:
        plan.why = "the listing snapshot has no page for it (re-snapshot with it)"
        return plan
    rule = ra_pricing.rule_price(model, ra_pricing.endpoints_of_page(page, model))
    plan.facts.append("  rule price: " + ("none" if rule is None else
                      f"{rule.price_in}/{rule.price_out} pico a token ({rule.basis}"
                      + (f", {rule.provider})" if rule.provider else f" of {rule.hosts})")))
    plan.facts.append("  endpoints:")
    plan.facts += host_facts(model, page, allow)
    choice, why = ap.candidate(ap.CatalogModel(model, 0), page, allow, menu, epoch=0,
                               reasoning=fixed)
    plan.choice, plan.why = choice, why
    if choice is None:
        return plan
    eid = choice.id
    if eid in retired:
        r = retired[eid]
        plan.facts.append(f"  newest menu's record: {r.reason} at e{r.epoch}, cooldown until "
                          f"e{r.cooldown_until} (not applied: the seed drops it)")
    listing = cp.listing_from_page(model, page, choice.provider_order)
    doc = cp.ProposalDoc(proposer="", model=model, reasoning=tuple(choice.reasoning),
                         provider_order=tuple(choice.provider_order),
                         quantization=choice.quantization)
    _pin, _pout, limit = cp.priced(doc, listing)
    plan.max_tokens = limit
    plan.price = (Fraction(choice.price_in, ms.PICO), Fraction(choice.price_out, ms.PICO))
    plan.item = {"id": eid, "model": model, "reasoning": {choice.reasoning[0]: choice.reasoning[1]},
                 "provider": {"order": list(choice.provider_order), "allow_fallbacks": False},
                 "quantization": choice.quantization}
    from fugal_subnet.tee import td_v4
    plan.request = td_v4.wire_request(doc.request(limit))
    # The seed builder's own check, with placeholder means (the measurement replaces them).
    probe = dict(plan.item, mean_in=1, mean_out=1, token_pairs=ms.TOKEN_MIN_PAIRS)
    e, note = b.new_entry(probe, pages, allow)
    plan.facts.append(f"  request: {json.dumps(plan.request, sort_keys=True)}")
    plan.facts.append(f"  listed (dearer pinned host): {choice.price_in}/{choice.price_out} "
                      f"pico a token; answer limit {limit}")
    plan.facts.append("  seed builder's check: " + ("passes; price "
                      f"{e.price_in}/{e.price_out}" if e is not None else f"REFUSED {note}"))
    return plan


# --- questions --------------------------------------------------------------------------


def load_questions(pool_path: str, n: int) -> list[dict]:
    """`n` exam-part questions of the v5.2 pool spread by the exam mix (module docstring)."""
    from fugal_subnet.benchmarks import arena_sets as A

    opener = gzip.open if pool_path.endswith(".gz") else open
    with opener(pool_path, "rt", encoding="utf-8") as f:
        stored = json.load(f)
    exam, _cover = A.partition(stored)
    w = {k: v for k, v in A.weights_ppm().items() if exam.get(k)}
    total = sum(w.values())
    quota = {k: (n * v) // total for k, v in w.items()}
    rest = sorted(w, key=lambda k: (-((n * w[k]) % total), k))
    for k in rest[:n - sum(quota.values())]:
        quota[k] += 1
    ids = set()
    for k, q in quota.items():
        order = sorted(exam[k], key=lambda i: hashlib.sha256(f"measure-new:{i}".encode()).digest())
        ids.update(order[:q])
    chosen = [q for q in stored if q["question_id"] in ids]
    return sorted(A.view_v5_2(chosen), key=lambda q: q["question_id"])


def prompt_bound(q: dict) -> int:
    return (len(q["prompt"]) + len(config.HARNESS_SYSTEM_PROMPT_V3 or "")) // CHARS_PER_TOKEN + 50


def call_bound(plan: Plan, q: dict, out_tokens: int | None = None) -> Fraction:
    out = plan.max_tokens if out_tokens is None else min(plan.max_tokens, out_tokens)
    return plan.price[0] * prompt_bound(q) + plan.price[1] * out


# --- live --------------------------------------------------------------------------------


class Budget:
    """The hard cap: reservations of in-flight calls plus what finished calls cost."""

    def __init__(self, cap: Fraction):
        self.cap, self.spent, self.reserved = cap, Fraction(0), Fraction(0)
        self.cv = threading.Condition()

    def reserve(self, amount: Fraction) -> bool:
        with self.cv:
            while self.spent + self.reserved + amount > self.cap:
                if self.reserved == 0:
                    return False
                self.cv.wait()
            self.reserved += amount
            return True

    def settle(self, reserved: Fraction, cost: Fraction) -> None:
        with self.cv:
            self.reserved -= reserved
            self.spent += cost
            self.cv.notify_all()


def call(key: str, request: dict, prompt: str) -> tuple[str | None, dict, str]:
    """(the reply text or None, usage, error name or "")."""
    import urllib.error
    import urllib.request

    messages = [{"role": "user", "content": prompt}]
    if config.HARNESS_SYSTEM_PROMPT_V3:
        messages.insert(0, {"role": "system", "content": config.HARNESS_SYSTEM_PROMPT_V3})
    body = json.dumps({**request, "messages": messages}).encode()
    r = urllib.request.Request(URL, data=body, method="POST",
                               headers={"Authorization": f"Bearer {key}",
                                        "Content-Type": "application/json",
                                        "User-Agent": "fugal-measure"})
    try:
        with urllib.request.urlopen(r, timeout=config.call_deadline_s(request)) as resp:
            d = json.loads(resp.read())
    except urllib.error.HTTPError as e:      # status only: the body may quote the request
        return None, {}, f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001 - a failed call is reported by its type only
        return None, {}, type(e).__name__
    try:
        choice = d["choices"][0]
        text = (choice.get("message") or {}).get("content") or ""
    except (KeyError, IndexError, TypeError, AttributeError):
        usage = d.get("usage") if isinstance(d, dict) else None
        return None, usage if isinstance(usage, dict) else {}, "no choices"
    usage = d.get("usage")
    return text, usage if isinstance(usage, dict) else {}, ""


def cost_of(plan: Plan, usage: dict) -> Fraction:
    c = usage.get("cost")
    if isinstance(c, (int, float)) and not isinstance(c, bool) and c >= 0:
        return Fraction(str(c))
    tin, tout = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if isinstance(tin, int) and isinstance(tout, int):
        return plan.price[0] * tin + plan.price[1] * tout
    return Fraction(0)


def run_live(plans: list[Plan], questions: list[dict], args) -> int:
    from fugal_subnet import graders_arena as G
    from fugal_subnet.benchmarks import arena_sets as A

    with open(KEY_PATH, encoding="utf-8") as f:
        key = f.read().strip()
    if not key:
        raise SystemExit("no key at ~/.fugal/openrouter.key")
    budget = Budget(Fraction(str(args.max_spend)))
    jobs = [(p, q) for p in plans for q in questions]
    rows: dict[str, list[dict]] = defaultdict(list)
    log = open(args.log, "w", encoding="utf-8") if args.log else None
    lock = threading.Lock()

    def one(p: Plan, q: dict) -> None:
        bound = call_bound(p, q)
        if not budget.reserve(bound):
            row = {"skipped": "spend cap"}
        else:
            reply, usage, err = call(key, p.request, q["prompt"])
            cost = cost_of(p, usage)
            budget.settle(bound, cost)
            code = A.dataset_key(q) == "LiveCodeBench"
            label = None
            if reply is not None and (not code or args.exec_code):
                label = G.grade(q, reply, allow_exec=args.exec_code)
            row = {"answered": reply is not None, "error": err, "label": label,
                   "prompt_tokens": usage.get("prompt_tokens"),
                   "completion_tokens": usage.get("completion_tokens"),
                   "cost": float(cost)}
        row.update(candidate=p.name, question_id=q["question_id"], dataset=A.dataset_key(q))
        with lock:
            rows[p.name].append(row)
            if log:
                log.write(json.dumps(row, sort_keys=True) + "\n")

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for fut in cf.as_completed([ex.submit(one, p, q) for p, q in jobs]):
            fut.result()
    if log:
        log.close()
    print(f"\n{len(jobs)} calls planned in {time.time() - t0:.0f} s; spent ${float(budget.spent):.4f} "
          f"of the ${args.max_spend} cap")

    out = []
    print(f"\n{'candidate':40s} {'calls':>5s} {'answered':>8s} {'acc':>6s} {'graded':>6s} "
          f"{'pairs':>5s} {'mean_in':>9s} {'mean_out':>9s} {'cost $':>8s}  errors")
    for p in plans:
        rs = rows[p.name]
        made = [r for r in rs if "skipped" not in r]
        ans = [r for r in made if r["answered"]]
        tok = [r for r in ans if isinstance(r["prompt_tokens"], int)
               and isinstance(r["completion_tokens"], int)]
        graded = [r for r in ans if r["label"] is not None]
        acc = (sum(r["label"] for r in graded) / len(graded) / G.Y_SCALE) if graded else 0.0
        pairs = len(tok)
        mean_in = ms._round_half_up(Fraction(sum(r["prompt_tokens"] for r in tok) * ms.MILLI,
                                             pairs)) if pairs else 0
        mean_out = ms._round_half_up(Fraction(sum(r["completion_tokens"] for r in tok) * ms.MILLI,
                                              pairs)) if pairs else 0
        cost = sum(r["cost"] for r in made)
        errs = Counter(r["error"] for r in made if r["error"])
        skipped = len(rs) - len(made)
        print(f"{p.name:40s} {len(made):5d} {len(ans) / max(len(made), 1):8.2%} {acc:6.3f} "
              f"{len(graded):6d} {pairs:5d} {mean_in:9d} {mean_out:9d} {cost:8.4f}  "
              f"{dict(errs) or ''}{f' skipped {skipped} (cap)' if skipped else ''}")
        if pairs < ms.TOKEN_MIN_PAIRS:
            print(f"  WARNING: {pairs} answered calls with usage, fewer than "
                  f"{ms.TOKEN_MIN_PAIRS}: the seed builder refuses it")
        if not pairs:
            continue
        out.append(dict(p.item, mean_in=mean_in, mean_out=mean_out, token_pairs=pairs, measured={
            "calls": len(made), "answered": len(ans), "graded": len(graded),
            "accuracy": round(acc, 4), "cost_usd": round(cost, 6),
            "questions": len(questions), "wording": "v5.2", "listing": args.listing_fetched,
            "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
        print(f"\nwrote {len(out)} new entries to {args.out}")
    return 0


def main(argv=None) -> int:
    b = _builder()
    ap_ = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap_.add_argument("--candidates", default=",".join(DEFAULT_CANDIDATES),
                     help="comma-separated model[@effort|@auto]")
    ap_.add_argument("--listing", default=str(b.DEFAULT_LISTING),
                     help="the listing snapshot (the seed builder's by default)")
    ap_.add_argument("--pool", default=DEFAULT_POOL, help="the stored v5 pool (.json.gz)")
    ap_.add_argument("--n", type=int, default=40, help="calls per candidate")
    ap_.add_argument("--workers", type=int, default=4)
    ap_.add_argument("--max-spend", type=float, default=None,
                     help="hard cap in dollars over the whole run (required with --live)")
    ap_.add_argument("--exec-code", action="store_true",
                     help="grade code answers in graders_code's sandbox (else code is measured "
                          "for tokens, not graded)")
    ap_.add_argument("--out", default=None, help="the --new JSON to write (with --live)")
    ap_.add_argument("--log", default=None, help="JSON lines of every call (with --live)")
    ap_.add_argument("--list", default=None, metavar="FILE",
                     help="an unsigned DRAFT lab and host list (parsed, not verified) to build "
                          "the requests under, e.g. the next serial before it is signed "
                          "(default: the signed list the release ships, verified)")
    mode = ap_.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True)
    mode.add_argument("--live", action="store_true", help="[PAID] call the models")
    args = ap_.parse_args(argv)

    pages = b.read_listing(args.listing)
    with open(args.listing, encoding="utf-8") as f:
        args.listing_fetched = json.load(f).get("fetched_utc")
    seed = ms.load_reseed()
    if args.list:
        allow = b.shipped_or_draft(args.list)
    else:
        allow = mp.ListBook(None).get(mr.KIND_MENU_ALLOWLIST, seed.labs)
        if allow is None:
            # The release ships a newer list than the one the shipped seed names (the seed
            # is rebuilt under it at freeze): requests are built under the shipped list.
            allow = b.shipped_or_draft(None)
    menu = dataclasses.replace(seed, retired=())
    retired = {r.id: r for r in seed.retired}
    print(f"listing {args.listing} (fetched {args.listing_fetched}); signed list serial "
          f"{allow.serial}" + (f" (UNSIGNED DRAFT {args.list})" if args.list else ""))
    plans = [plan_for(c, pages, allow, menu, retired, b)
             for c in args.candidates.split(",") if c.strip()]
    ok = [p for p in plans if p.choice is not None and p.request is not None]
    for p in plans:
        head = (f"{p.choice.id}: ADMISSIBLE" if p.choice is not None
                else f"{p.name}: NO REQUEST ({p.why})")
        print(f"\n{head}")
        print("\n".join(p.facts))

    if not os.path.exists(args.pool):
        print(f"\nno pool at {args.pool}: no spend bound")
        return 0 if not args.live else 1
    questions = load_questions(args.pool, args.n)
    from fugal_subnet.benchmarks import arena_sets as A
    mix = Counter(A.dataset_key(q) for q in questions)
    print(f"\nplan: {len(questions)} questions x {len(ok)} candidates = "
          f"{len(questions) * len(ok)} calls; datasets: "
          + ", ".join(f"{k} {v}" for k, v in sorted(mix.items())))
    total = typical = Fraction(0)
    for p in ok:
        bound = sum(call_bound(p, q) for q in questions)
        typ = sum(call_bound(p, q, TYPICAL_OUT) for q in questions)
        total += bound
        typical += typ
        print(f"  {p.choice.id:40s} max_tokens {p.max_tokens:6d}  bound ${float(bound):8.2f}  "
              f"at {TYPICAL_OUT} out ${float(typ):.3f}")
    print(f"upper bound on spend: ${float(total):.2f} (every completion at its answer limit, "
          f"no retries); at {TYPICAL_OUT} completion tokens a call: ${float(typical):.2f}")
    if not args.live:
        print("dry run: nothing called (--live --max-spend D calls the models: PAID, needs the "
              "owner's approval)")
        return 0
    if args.max_spend is None or args.max_spend <= 0:
        raise SystemExit("--live needs --max-spend (dollars, the hard cap)")
    return run_live(ok, questions, args)


if __name__ == "__main__":
    raise SystemExit(main())
