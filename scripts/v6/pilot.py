#!/usr/bin/env python3
"""The v6 pilot (DESIGN section 7b): generator quality, L, W, head inputs, N0 / N_MIN, seed menu.

    # $0 dry run on fake answers (what tests run)
    python scripts/v6/pilot.py --mock --listing scripts/v6/data/listing.sample.json \\
        --out /tmp/pilot-mock.json

    # the real run [PAID, the estimate it prints first]: needs the owner's approval for this
    # run, the key in the environment (never on the command line), and a typed confirmation
    python scripts/v6/pilot.py --live --approval-ref "<who approved, when>" \\
        --entries pilot_entries.json --listing live_listing.json \\
        --model-dir <pinned backbone dir> --embedder qwen --device cuda --out pilot-results.json

    # then write its output into the release (constants, seed menu, day-1 B* seed)
    python scripts/v6/apply_pilot.py --pilot pilot-results.json

THE SHAPE (board log 52). Dense and small: 200 questions (default; ~200-250) stratified by
family and length bucket, every pilot entry (5-6, Fable@medium among them) on every
question, so the cross-validation never meets a missing cell; a question left incomplete (a failed call, the
cap) is dropped from the analysis and reported, and a rerun asks only its missing cells. The
run stops at a hard cap (--max-usd, default $35) and prints its estimate before anything is
called.

    # the $0 analysis again on labels already paid for (no key, no calls)
    python scripts/v6/pilot.py --labels-in pilot-results.json.labels.json --model-dir <dir> \\
        --embedder qwen --device cuda --out pilot-results-2.json

EVERY PAID ANSWER IS SAVED AS IT ARRIVES (--live). Each finished call is appended to
--answers (default <out>.answers.jsonl) at once: the canonical answer (graders_v6's
conversion, exactly the TD's), the usage the provider reported, the status, the list-price
cost and what was spent. A run that stops (Ctrl-C, a kill, an outage) is resumed by running
the same command again: the cells already answered are not called again. `--labels-in
<answers file>` re-grades every saved answer with the current graders ($0), so a grader or
answer-key fix never needs a second paid run.

THE SPEND IS CAPPED WHILE IT RUNS. Besides the estimate check, the labeller keeps a running,
locked total and starts a call only while spent + the worst case of every call in flight
(prompt x 1.3 x input price + the 32,000-token answer cap x output price) stays within
--max-usd; it prints that worst-case bound next to the estimate. 429 and 5xx answers (and
transport errors) are retried, at most RETRIES times, with backoff.

THE LABELS ARE SAVED BEFORE THE ANALYSIS. The moment labelling ends (before any embedding or
analysis), every label, cost, token count and the question rows are written to --labels-raw
(default <out>.labels.json). If anything fails after that, `--labels-in <that file>` reruns
the whole $0 analysis on them; nothing is paid twice.

THE DAY-ONE DATASET. With --emb-out the pilot also writes each question's embedding at the
window and pooling it chose (the consensus embedder, scripts/v6/embed.py), keyed by qid, so
`scripts/v6/build_dataset.py --pilot-raw <labels.json> --pilot-emb <emb.npz>` can publish a
signed epoch-0 D28 dataset from the pilot's labels before activation.

Steps (both modes):
 1. draw ~200-250 questions stratified by family and length bucket (D34: a heavy-tailed chat +
    agent mix, prompts up to 80,000 tokens) with the template generators, every answer key
    self-tested;
 2. label every question with every pilot entry (mock: a seeded simulator answers with the
    reference or a planted wrong answer; live: OpenRouter, graded by code); only complete
    questions go on;
 3. per generator, admission (D37, board log 57): a generator is refused only when it looks
    broken, i.e. the frontier entries' accuracy on it is below FRONTIER_MIN (0.5) or every entry
    scores 0 on every question; easy generators that every entry solves stay (they teach a
    router to pick the cheap entry when it is enough). The cheap-vs-frontier disagreement rate
    is still reported, but no longer decides anything (it replaced D16's >= 15% rule);
 4. L (D35, board log 56): heads trained in 5-fold CV, picks swept over lambda; L is the largest
    lambda whose router accuracy stays at the peak (within one standard error), subject to router
    spend <= Fable's spend / 10; `L.case` says whether the cap or the peak decided (solve_L);
 5. W (section 7b): 5-fold CV of mean u = y - L * cost at W in {1024, 2048, 4096, 8192}; the
    smallest W not measurably below the peak (2,048 is the reference the report compares to);
 6. head inputs: plain mean pooling vs +3 inputs vs tail-weighted pooling at that W; a variant
    ships only if it measurably beats plain (mean paired gain > 2 standard errors);
 7. N0 and N_MIN (D33): the measured exam cost per question is the mean, over the pilot's
    questions, of the cells an exam labels there with one vote each (D32): B* (the best single
    pilot entry by mean u at L, seat.bstar's rule) and the CV head's pick at the target spend
    (the holder's stand-in, picking at L), priced as the exam prices them (in_tokens x price_in + the
    measured mean completion x price_out). N0 = floor(5 x EXAM_BUDGET_ND_PER_HOTKEY / that
    cost), the exam questions one epoch holds at 5 operators (the call ceiling's bound
    instead, when it binds first); N_MIN = floor(0.75 x N0);
 8. a seed menu of 18-22 entries (--menu-size, default 20) meeting the entry rule (tools,
    >= 131,072 context, thinking on): every pilot-labelled entry (they seed B* on day 1), Fable
    and Opus (D19), then the Pareto fronts of price against quality from the live listing
    passed in (--listing), each entry at its measured (pilot) or listed mean completion.

Writes the results JSON (--out; its `constants` block is what apply_pilot.py writes), the raw
labels (--labels-raw), the labels as D28 rows (--labels-out, origin "coverage") and the day-1
B* seed (--seed-labels-out, default <out>.seed_labels.json: the `fugal-v6-pilot-labels` file
whose sha256 goes in constants.PILOT_LABELS_SHA256). Costs are list price x the attested
token counts (D9), as scoring counts them. Code answers are graded in the sandbox only after
its self-test passes on this machine; otherwise code questions are graded 0 and the report
says so. It never edits the release itself: scripts/v6/apply_pilot.py does, from its output.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from scripts.v6 import common, embed, refgrade  # noqa: E402
from scripts.v6 import generators as G  # noqa: E402
from scripts.v6 import train_lib as tl  # noqa: E402
from scripts.v6.build_batch import _weighted, read_weights, target_tokens  # noqa: E402
from scripts.v6.tokens import TokenCounter  # noqa: E402

WINDOWS = (1024, 2048, 4096, 8192)
DEFAULT_W = 2048
MENU_MAX = 22                # constants.MENU_CAP - JOINS_PER_EPOCH: what a seed menu may hold
MENU_MIN = 18                # board log 52: the seed menu stays 18-22 entries
MENU_DEFAULT = 20
CONTEXT_MIN = 131_072
FRONTIER_MIN = 0.5           # D37: below this frontier accuracy a generator looks broken
DEFAULT_QUESTIONS = 200      # board log 52: ~200-250 stratified questions (the sample fits $35)
DEFAULT_MAX_USD = 35.0       # board log 52: the pilot's hard cap
OPERATORS = 5                # D33: N0 is one exam epoch at 5 operators
SAMPLE_ENTRIES = ROOT / "scripts" / "v6" / "data" / "pilot_entries_dense.sample.json"
SAMPLE_LISTING = ROOT / "scripts" / "v6" / "data" / "listing.sample.json"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
ANSWER_CAP = 32_000


# ---------- entries ----------
def load_entries(path) -> list[dict]:
    """Candidate entries: {id, p_in_per_mtok, p_out_per_mtok, out_mean, tier?, context_length?,
    supports_tools?, thinking?}, or a menu file in the subnet's menu format (prices in
    picodollars per token, mean_out in milli-tokens)."""
    doc = json.loads(Path(path).read_text())
    rows = doc["entries"] if isinstance(doc, dict) else doc
    out = []
    for r in rows:
        if "p_in_per_mtok" in r:
            e = dict(r)
        else:
            e = {"id": r["id"], "p_in_per_mtok": r["price_in"] / 1e6, "p_out_per_mtok": r["price_out"] / 1e6,
                 "out_mean": r["mean_out"] / 1000, "context_length": r.get("context_length"),
                 "supports_tools": r.get("supports_tools"),
                 "thinking": bool(r.get("reasoning", {}).get("effort") or r.get("reasoning", {}).get("enabled"))}
        out.append(e)
    ranked = sorted(out, key=lambda e: e["p_in_per_mtok"] * 0.3 + e["p_out_per_mtok"])
    for k, e in enumerate(ranked):
        if not e.get("tier"):
            e["tier"] = ("cheap", "mid", "frontier")[min(2, 3 * k // max(1, len(ranked)))]
    return out


def pick_cost(in_tokens: np.ndarray, entries: list[dict]) -> np.ndarray:
    """D21: in_tokens(q) * p_in + out_mean(e) * p_out, in dollars, (nq, M)."""
    p_in = np.array([e["p_in_per_mtok"] for e in entries]) / 1e6
    p_out = np.array([e["p_out_per_mtok"] for e in entries]) / 1e6
    out_mean = np.array([e["out_mean"] for e in entries], dtype=float)
    return in_tokens[:, None] * p_in[None, :] + (out_mean * p_out)[None, :]


def estimate_usd(in_tokens: np.ndarray, entries: list[dict], margin: float = 1.3) -> float:
    return float(pick_cost(in_tokens, entries).sum() * margin)


PROMPT_MARGIN = 1.3          # provider tokenizers may count the prompt longer than ours


def worst_call_usd(in_tokens: float, e: dict) -> float:
    """The most one call can cost: the prompt (with PROMPT_MARGIN) and a full answer cap."""
    return (in_tokens * PROMPT_MARGIN * e["p_in_per_mtok"] + ANSWER_CAP * e["p_out_per_mtok"]) / 1e6


def worst_case_usd(in_tokens: np.ndarray, entries: list[dict]) -> float:
    return float(sum(worst_call_usd(float(t), e) for t in in_tokens for e in entries))


# ---------- questions ----------
def strata(n: int, fam_w: dict, bucket_w: dict) -> list[tuple[str, str]]:
    """n (family, length bucket) slots: families apportioned exactly by their weights, and
    each family's count by its length-bucket weights (common.split_counts)."""
    slots = []
    for f, k in sorted(common.split_counts(n, fam_w).items()):
        for b, kb in sorted(common.split_counts(k, bucket_w[f]).items()):
            slots += [(f, b)] * kb
    return slots


def draw_questions(n: int, seed: bytes, weights_path, counter: TokenCounter):
    """n questions stratified by family and length bucket (D34), in a seeded order."""
    fam_w, bucket_w = read_weights(weights_path)
    slots = strata(n, fam_w, bucket_w)
    G.rng_for(seed, "pilot-order").shuffle(slots)
    items, rows = [], []
    for i, (fam, bucket) in enumerate(slots):
        for attempt in range(6):
            rng = G.rng_for(seed, "pilot-row", i, attempt)
            gens = G.generators(fam)
            name = _weighted(rng, {g.name: g.weight for g in gens})
            tt = max(250, target_tokens(rng, bucket) // (2 ** attempt))
            it = G.generate(name, rng, tt)
            G.self_test(it)
            row = common.finalize_row(it.row, counter.count(it.row))
            if row["in_tokens"] <= common.PROMPT_TOKEN_CAP:
                break
        items.append(it)
        rows.append(row)
    return items, rows


# ---------- labelling ----------
class MockLabeler:
    """A seeded simulator. Each entry has a skill by tier and per-family affinity; each
    question a difficulty that grows with its generator, its length and a latent factor.
    The simulated model answers with the reference answer (right) or a planted wrong
    one, and the answer is graded by code, as the live path does."""

    TIER_SKILL = {"cheap": -0.2, "mid": 0.9, "frontier": 1.8}

    def __init__(self, entries, seed: bytes):
        self.entries = entries
        self.seed = seed
        self.aff = {}
        for e in entries:
            r = G.rng_for(seed, "mock-entry", e["id"])
            self.aff[e["id"]] = {f: r.gauss(0, 0.5) for f in common.FAMILIES}

    def latent(self, qi: int, row: dict) -> np.ndarray:
        r = np.random.default_rng(int.from_bytes(G.rng_for(self.seed, "mock-q", row["qid"]).randbytes(8), "little"))
        return r.standard_normal(8)

    def difficulty(self, qi, row):
        z = self.latent(qi, row)
        base = {"tool": 0.2, "patch": 1.0, "chat": -0.2, "code": 0.6, "reason": 0.8}[row["family"]]
        return base + 0.35 * math.log2(max(row["in_tokens"], 256) / 256) + 0.9 * z[0]

    def label(self, items, rows):
        nq, m = len(rows), len(self.entries)
        Y = np.zeros((nq, m), np.float32)
        C = np.zeros((nq, m))
        OUT = np.zeros((nq, m))
        for i, (it, row) in enumerate(zip(items, rows)):
            d = self.difficulty(i, row)
            z = self.latent(i, row)
            for j, e in enumerate(self.entries):
                r = G.rng_for(self.seed, "mock-cell", row["qid"], e["id"])
                skill = self.TIER_SKILL[e["tier"]] + self.aff[e["id"]][row["family"]] + 0.6 * z[1 + j % 7]
                p = 1 / (1 + math.exp(-(skill - d + 1.0)))
                ans = it.reference if r.random() < p else it.wrong[r.randrange(len(it.wrong))]
                Y[i, j] = refgrade.grade(it.row["grader"], ans)
                out_tok = e["out_mean"] * math.exp(r.gauss(0, 0.4))
                OUT[i, j] = out_tok
                C[i, j] = (row["in_tokens"] * e["p_in_per_mtok"] + out_tok * e["p_out_per_mtok"]) / 1e6
        return Y, C, OUT


_SANDBOX: dict = {}


def sandbox_ok() -> bool:
    """Whether the code sandbox's self-test passes here (graders_code.sandbox_selftest),
    checked once; code answers are executed only when it does."""
    if "ok" not in _SANDBOX:
        from fugal_subnet import graders_code
        ok, why = graders_code.sandbox_selftest()
        _SANDBOX["ok"], _SANDBOX["why"] = bool(ok), str(why)
        if not ok:
            print(f"WARNING: the code sandbox is unavailable here ({why}); code answers are "
                  "graded 0", file=sys.stderr)
    return _SANDBOX["ok"]


def grade_answer(row, ans) -> int:
    """The TD's grade (graders_v6), executing code only inside a sandbox that passed its
    self-test on this machine."""
    from fugal_subnet import graders_v6
    allow = (not graders_v6.kind_runs_code(row["grader"])) or sandbox_ok()
    return int(graders_v6.grade(row["grader"], ans, allow_exec=allow))


ANSWERS_FORMAT = "fugal-v6-pilot-answers"
RETRIES = 3
RETRY_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class BudgetStop(Exception):
    pass


def answers_header(entries, rows, names, tokens) -> dict:
    return {"format": ANSWERS_FORMAT, "entries": entries, "rows": rows, "generators": names,
            "tokens": tokens}


def read_answers(path) -> tuple[dict, list[dict]]:
    """(header, cell records) of an answers file; a torn last line (a kill mid-write) is
    dropped."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines:
        raise SystemExit(f"{path} is empty")
    head = json.loads(lines[0])
    if head.get("format") != ANSWERS_FORMAT:
        raise SystemExit(f"{path} is not a {ANSWERS_FORMAT} file")
    recs = []
    for ln in lines[1:]:
        try:
            recs.append(json.loads(ln))
        except ValueError:
            continue
    return head, recs


def list_cost(row, e, usage) -> float:
    """D9: list price x the attested tokens, dollars."""
    in_tok = float(usage.get("prompt_tokens") or row["in_tokens"])
    out_tok = float(usage.get("completion_tokens") or 0)
    return (in_tok * e["p_in_per_mtok"] + out_tok * e["p_out_per_mtok"]) / 1e6


def matrices(rows, entries, recs, *, regrade: bool):
    """Y, C, OUT, PT from the latest answered record of each cell; `regrade` grades the saved
    answer again with the current graders."""
    nq, m = len(rows), len(entries)
    Y = np.full((nq, m), np.nan, np.float32)
    C = np.full((nq, m), np.nan)
    OUT = np.full((nq, m), np.nan)
    PT = np.full((nq, m), np.nan)
    for r in recs:
        if r.get("status") != "ok":
            continue
        i, j = int(r["i"]), int(r["j"])
        usage = r.get("usage") or {}
        Y[i, j] = grade_answer(rows[i], r["answer"]) if regrade else float(r["y"])
        C[i, j] = list_cost(rows[i], entries[j], usage)
        OUT[i, j] = float(usage.get("completion_tokens") or 0)
        PT[i, j] = float(usage.get("prompt_tokens") or rows[i]["in_tokens"])
    return Y, C, OUT, PT


class LiveLabeler:
    """[PAID] OpenRouter calls. Never logs the key. Every finished call is appended to
    `answers_path` as it arrives (resumable); a call starts only while the spend so far plus
    the worst case of every call in flight stays within `max_usd` (module docstring)."""

    def __init__(self, entries, key: str, workers: int = 8, transport=None, timeout=600.0,
                 answers_path=None, max_usd: float | None = None, retries: int = RETRIES,
                 sleep=time.sleep):
        import httpx
        self.entries = entries
        self._client = httpx.Client(timeout=timeout, transport=transport,
                                    headers={"Authorization": f"Bearer {key}",
                                             "X-Title": "fugal-v6-pilot"})
        self.workers = workers
        self.answers_path = answers_path
        self.max_usd = max_usd
        self.retries = retries
        self.sleep = sleep
        self.spent = 0.0
        self.reserved = 0.0
        self.resumed = 0
        self.stopped_at_cap = 0
        self.PT = None
        self._lock = threading.Lock()

    def _post(self, body):
        """The reply document of one call, or (None, status) after the retries."""
        import httpx
        status = None
        for attempt in range(self.retries + 1):
            try:
                r = self._client.post(OPENROUTER_URL, json=body)
                status = r.status_code
                if r.status_code == 200:
                    return r.json(), 200
                if r.status_code not in RETRY_STATUSES:
                    return None, status
                wait = r.headers.get("retry-after")
                delay = float(wait) if wait and wait.replace(".", "", 1).isdigit() else 2.0 ** attempt
            except (httpx.TransportError, ValueError):
                status, delay = "transport", 2.0 ** attempt
            if attempt < self.retries:
                self.sleep(min(30.0, delay))
        return None, status

    def _call(self, row, e) -> dict:
        from fugal_subnet import graders_v6
        from fugal_subnet.v6 import menu as M6
        model, effort = M6.split_id(e["id"])
        body = {"model": model, "messages": row["messages"], "max_tokens": ANSWER_CAP,
                "usage": {"include": True}, "reasoning": M6.reasoning_param(effort)}
        if row["tools"]:
            body["tools"] = row["tools"]
        try:
            doc, status = self._post(body)
        except Exception:                     # noqa: BLE001 - a failed call is a missing label
            doc, status = None, "error"
        if not isinstance(doc, dict) or not doc.get("choices"):
            usage = (doc or {}).get("usage") or {} if isinstance(doc, dict) else {}
            spent = float(usage["cost"]) if isinstance(usage.get("cost"), (int, float)) else 0.0
            return {"status": "failed", "http": status, "usage": usage, "spent": spent,
                    "answer": None}
        usage = doc.get("usage") or {}
        # The TD's conversion (graders_v6.answer_of_reply): the pilot grades what the TD grades.
        answer = graders_v6.answer_of_reply(doc)
        cost = list_cost(row, e, usage)
        spent = float(usage["cost"]) if isinstance(usage.get("cost"), (int, float)) else cost
        return {"status": "ok", "http": 200, "usage": usage, "spent": spent, "answer": answer,
                "y": grade_answer(row, answer), "cost_list": cost}

    def label(self, items, rows, names=None, tokens=None):
        nq, m = len(rows), len(self.entries)
        header = answers_header(self.entries, rows, names or [], tokens or {})
        recs = []
        path = self.answers_path
        if path and Path(path).exists() and Path(path).stat().st_size:
            head, recs = read_answers(path)
            if ([r["qid"] for r in head["rows"]] != [r["qid"] for r in rows]
                    or [e["id"] for e in head["entries"]] != [e["id"] for e in self.entries]):
                raise SystemExit(f"{path} holds another run's answers (other questions or "
                                 "entries); move it away or pass another --answers")
            self.spent = sum(float(r.get("spent") or 0.0) for r in recs)
        elif path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps(header) + "\n")
        done = {(int(r["i"]), int(r["j"])) for r in recs if r.get("status") == "ok"}
        self.resumed = len(done)
        jobs = [(i, j) for i in range(nq) for j in range(m) if (i, j) not in done]
        out_f = open(path, "a", encoding="utf-8") if path else None
        gate = threading.Semaphore(max(1, self.workers))

        settled = threading.Condition(self._lock)

        def finish(i, j, worst, res):
            rec = {"i": i, "j": j, "qid": rows[i]["qid"], "entry": self.entries[j]["id"], **res,
                   "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            with settled:
                self.reserved -= worst
                self.spent += float(res.get("spent") or 0.0)
                recs.append(rec)
                if out_f is not None:
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    os.fsync(out_f.fileno())
                settled.notify_all()
            gate.release()

        def admit(worst) -> bool:
            """Reserve `worst` once spent + the calls in flight leave room for it (waiting for
            calls in flight to settle); False once it can never fit."""
            if self.max_usd is None:
                return True
            with settled:
                while True:
                    if self.spent + worst > self.max_usd:
                        return False
                    if self.spent + self.reserved + worst <= self.max_usd:
                        self.reserved += worst
                        return True
                    settled.wait()

        try:
            with ThreadPoolExecutor(max(1, self.workers)) as ex:
                for k, (i, j) in enumerate(jobs):
                    gate.acquire()
                    worst = worst_call_usd(float(rows[i]["in_tokens"]), self.entries[j])
                    if not admit(worst):
                        gate.release()
                        self.stopped_at_cap = len(jobs) - k
                        print(f"pilot: stopping at the --max-usd cap (${self.max_usd:.2f}): spent "
                              f"${self.spent:.2f}; {self.stopped_at_cap} cells not asked",
                              file=sys.stderr)
                        break
                    if self.max_usd is None:
                        worst = 0.0
                    fut = ex.submit(self._call, rows[i], self.entries[j])
                    fut.add_done_callback(
                        lambda f, i=i, j=j, w=worst: finish(i, j, w, f.result() if not f.exception()
                                                            else {"status": "failed", "http": "error",
                                                                  "usage": {}, "spent": 0.0,
                                                                  "answer": None}))
        finally:
            if out_f is not None:
                out_f.close()
        Y, C, OUT, PT = matrices(rows, self.entries, recs, regrade=False)
        self.PT = PT
        return Y, C, OUT


# ---------- embeddings ----------
class MockEmbedder:
    """Fake embeddings that carry the simulator's latent factors, degraded when the
    window truncates a long prompt and slightly diluted as the window grows, so the
    W sweep has something to find. Dry runs only."""

    def __init__(self, labeler: MockLabeler, seed: bytes):
        self.lab, self.seed = labeler, seed
        r = np.random.default_rng(int.from_bytes(G.rng_for(seed, "mock-proj").randbytes(8), "little"))
        self.P = r.standard_normal((8 + len(common.FAMILIES), embed.DIM)) / 4

    def embed(self, rows, window: int, pooling: str = "mean") -> np.ndarray:
        out = np.empty((len(rows), embed.DIM), np.float32)
        for i, row in enumerate(rows):
            z = self.lab.latent(i, row)
            fam = np.eye(len(common.FAMILIES))[common.FAMILIES.index(row["family"])]
            kept = min(1.0, window / max(row["in_tokens"], 1))
            noise = 0.6 + 2.0 * (1 - kept) + 0.08 * math.log2(window / 1024)
            if pooling == "tail":
                noise *= 1.02
            r = np.random.default_rng(int.from_bytes(G.rng_for(self.seed, "mock-noise", row["qid"], window,
                                                                pooling).randbytes(8), "little"))
            v = np.concatenate([z * kept, fam]) @ self.P + noise * r.standard_normal(embed.DIM) / 8
            out[i] = (v / np.linalg.norm(v)).astype(np.float32)
        return out


class RealEmbedder:
    """The consensus embedding (scripts/v6/embed.QwenEmbedder: router_input.encode, the
    pinned backbone loaded once, backbone.pool) at each window and pooling the sweep asks
    for, each computed once."""

    def __init__(self, device, model_dir=None):
        self.device, self.model_dir = device, model_dir
        self._cache = {}

    def embed(self, rows, window: int, pooling: str = "mean") -> np.ndarray:
        key = (window, pooling)
        if key not in self._cache:
            self._cache[key] = embed.QwenEmbedder(window=window, pooling=pooling, device=self.device,
                                                  model_dir=self.model_dir).embed(rows)
        return self._cache[key]


# ---------- analysis ----------
def admission(acc_f, acc_all) -> tuple[bool, str]:
    """D37 (board log 57): (admitted, why). Refused only when the generator looks broken: the
    frontier entries' accuracy on it is below FRONTIER_MIN, or every entry scores 0 on all of
    its questions. Easy generators stay; the batch mix comes from the traffic shares."""
    if acc_all is None or not np.isfinite(acc_all):
        return False, "no complete labels"
    if acc_all == 0.0:
        return False, "every entry scores 0"
    if acc_f is not None and np.isfinite(acc_f) and acc_f < FRONTIER_MIN:
        return False, f"frontier accuracy {acc_f:.3f} < {FRONTIER_MIN}"
    return True, "ok"


def generator_split(meta_names, Y, entries) -> dict:
    cheap = [j for j, e in enumerate(entries) if e["tier"] == "cheap"]
    front = [j for j, e in enumerate(entries) if e["tier"] == "frontier"]
    out = {}
    for name in sorted(set(meta_names)):
        idx = [i for i, n in enumerate(meta_names) if n == name]
        dis, n = 0.0, 0
        for i in idx:
            for c in cheap:
                for f in front:
                    if np.isfinite(Y[i, c]) and np.isfinite(Y[i, f]):
                        dis += float(Y[i, c] != Y[i, f])
                        n += 1
        acc_c = float(np.nanmean(Y[np.ix_(idx, cheap)])) if cheap else None
        acc_f = float(np.nanmean(Y[np.ix_(idx, front)])) if front else None
        rate = dis / n if n else None
        sub = Y[idx]
        acc_all = float(np.nanmean(sub)) if np.isfinite(sub).any() else None
        ok, why = admission(acc_f, acc_all)
        out[name] = {"questions": len(idx), "disagreement": rate, "cheap_accuracy": acc_c,
                     "frontier_accuracy": acc_f, "accuracy": acc_all, "admitted": ok,
                     "admission": why}
    return out


def cv_probs(X, Y, folds, seed, hidden=32, epochs=150) -> np.ndarray:
    """Out-of-fold P(right) for every cell: heads trained on the other folds (all
    pilot labels are unbiased, so they train as coverage rows)."""
    P = np.zeros(Y.shape)
    n = len(X)
    for k, va in enumerate(folds):
        tr = np.setdiff1d(np.arange(n), va)
        inner = tr[: max(1, len(tr) // 5)]
        core = np.setdiff1d(tr, inner)
        data = tl.Data([str(i) for i in range(n)], [str(j) for j in range(Y.shape[1])], X, Y,
                       np.isfinite(Y), np.zeros(Y.shape))
        arrays, _, _ = tl.fit_v6(data, core, inner, hidden=hidden, epochs=epochs, lr=0.01, seed=seed + k)
        P[va] = tl.sigmoid(tl.logits(arrays, X[va]))
    return P


def sweep(P, Y, C, est_cost, lams):
    """For each lambda: mean accuracy and mean realized dollars of the picks."""
    Yz, Cz = np.nan_to_num(Y), np.nan_to_num(C)
    rows = np.arange(len(P))
    out = []
    for lam in lams:
        pick = tl.route(P, est_cost, lam)
        out.append((float(lam), float(Yz[rows, pick].mean()), float(Cz[rows, pick].mean())))
    return out


def solve_L(curve, fable_spend: float, n_questions: int) -> dict:
    """L by the owner's rule (board log 56, D35): the largest L whose router accuracy stays at
    the peak (within one standard error), subject to router spend <= Fable's spend / 10.

    The curve's points are (lambda, mean accuracy, mean realized dollars per question) of the
    CV picks at head lambda = L (u = y - L * cost). Among the points whose spend is within the
    target (Fable / 10), the peak is the best accuracy; its standard error is the binomial one
    over the questions, sqrt(p (1 - p) / n). L is the largest lambda on the grid whose
    accuracy is at least peak - SE and whose spend is within the target, so the router takes
    the cheapest route that still reaches the top. `case` says which bound decided:
    "peak_under_cap" (the best accuracy anywhere already costs at most Fable / 10, the first
    pilot pass), "cap_binds" (a better accuracy exists only above the target spend), or
    "cap_unreachable" (no point is within the target: the cheapest point is taken). The head
    lambda that lands exactly on the target spend (log-linear interpolation) and the slope of
    accuracy against spend there are reported beside it, as before."""
    target = fable_spend / 10
    lam_t, acc_t, bracketed = None, None, False
    for (l0, a0, s0), (l1, a1, s1) in zip(curve, curve[1:]):
        if s0 >= target >= s1 and s0 != s1:
            t = (s0 - target) / (s0 - s1)
            lam_t = math.exp(math.log(l0) + t * (math.log(l1) - math.log(l0)))
            acc_t = a0 + t * (a1 - a0)
            bracketed = True
            break
    if not bracketed:
        best = min(curve, key=lambda c: abs(c[2] - target))
        lam_t, acc_t = best[0], best[1]
    pts = sorted((s, a) for _, a, s in curve)
    sp = np.array([p[0] for p in pts])
    ac = np.maximum.accumulate(np.array([p[1] for p in pts]))      # the frontier is monotone
    lo, hi = target / math.sqrt(2), target * math.sqrt(2)
    slope = None
    if bracketed and sp[0] <= lo and hi <= sp[-1]:
        slope = float((np.interp(hi, sp, ac) - np.interp(lo, sp, ac)) / (hi - lo))

    feasible = [c for c in curve if c[2] <= target]
    overall_peak = max(curve, key=lambda c: (c[1], c[0]))
    if not feasible:
        chosen = min(curve, key=lambda c: (c[2], -c[0]))
        case, peak, se = "cap_unreachable", chosen[1], 0.0
    else:
        peak = max(c[1] for c in feasible)
        se = math.sqrt(max(peak * (1 - peak), 0.0) / max(n_questions, 1))
        chosen = max((c for c in feasible if c[1] >= peak - se - 1e-12), key=lambda c: c[0])
        case = "peak_under_cap" if overall_peak[1] <= peak + 1e-12 else "cap_binds"
    lam_max = max(c[0] for c in curve)
    return {"L": chosen[0], "L_source": "peak_accuracy", "case": case,
            "router_accuracy": chosen[1], "router_spend_per_q": chosen[2],
            "peak_accuracy": peak, "peak_se": se, "overall_peak_accuracy": overall_peak[1],
            "overall_peak_spend_per_q": overall_peak[2], "at_grid_edge": chosen[0] >= lam_max,
            "target_spend_per_q": target, "fable_spend_per_q": fable_spend,
            "head_lambda_at_target": lam_t, "accuracy_at_target": acc_t,
            "slope_acc_per_dollar": slope, "bracketed": bracketed}


def to_rational(x: float, sig: int = 3) -> tuple[int, int]:
    """x as L_NUM / L_DEN, L_DEN a power of ten (>= 1), keeping at least `sig` significant figures."""
    if x <= 0:
        raise ValueError("L must be positive")
    e = math.floor(math.log10(x))
    den = 10 ** max(0, sig - 1 - e)
    return round(x * den), den


def fold_u(P, Y, C, est_cost, lam, L, folds):
    """Per-fold mean u = y - L * realized cost of the picks."""
    Yz, Cz = np.nan_to_num(Y), np.nan_to_num(C)
    out = []
    for va in folds:
        pick = tl.route(P[va], est_cost[va], lam)
        out.append(float((Yz[va, pick] - L * Cz[va, pick]).mean()))
    return np.array(out)


def paired(a, b):
    d = np.asarray(a) - np.asarray(b)
    se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("inf")
    return float(d.mean()), se


def entry_rule(e) -> tuple[bool, str]:
    if e.get("supports_tools") is not True:
        return False, "tools support not confirmed"
    if not isinstance(e.get("context_length"), (int, float)) or e["context_length"] < CONTEXT_MIN:
        return False, f"context below {CONTEXT_MIN} or unknown"
    if e.get("thinking") is False:
        return False, "thinking off"
    from fugal_subnet.v6 import constants as K
    if e.get("p_in_per_mtok", 0) * 1e6 > K.MAX_PRICE_IN_PICO or \
            e.get("p_out_per_mtok", 0) * 1e6 > K.MAX_PRICE_OUT_PICO:
        return False, "price above the ceiling"
    if "id" in e:
        from fugal_subnet.v6 import menu as M6
        try:
            model, _effort = M6.split_id(e["id"])
        except ValueError as exc:
            return False, str(exc)
        if M6.lab_of(model) not in M6.admission_allowlist().labs:
            return False, f"lab {M6.lab_of(model)!r} is not on the signed allowlist"
    return True, "ok"


def complete_questions(Y, C) -> np.ndarray:
    """The questions every entry answered (a dense matrix: no missing cell)."""
    return np.isfinite(np.asarray(Y, float)).all(axis=1) & np.isfinite(np.asarray(C, float)).all(axis=1)


def measured_entries(entries, OUT) -> list[dict]:
    """The entries with out_mean replaced by the mean completion the pilot measured (the
    seed menu's out_mean, so what the exam prices); the listed value kept beside it."""
    out = []
    for j, e in enumerate(entries):
        col = np.asarray(OUT, float)[:, j]
        col = col[np.isfinite(col)]
        m = dict(e)
        if len(col):
            m["out_mean_listed"] = e["out_mean"]
            m["out_mean"] = float(col.mean())
        out.append(m)
    return out


def pilot_bstar(Y, C, L: Fraction, entries) -> int:
    """seat.bstar's rule on the pilot's labels: the best mean u = y - L * cost, ties to the
    lower mean cost, then the id."""
    u = (np.asarray(Y, float) - float(L) * np.asarray(C, float)).mean(axis=0)
    c = np.asarray(C, float).mean(axis=0)
    best = None
    for j in sorted(range(len(entries)), key=lambda j: entries[j]["id"]):
        key = (u[j], -c[j])
        if best is None or key > best[0]:
            best = (key, j)
    return best[1]


def exam_cost_per_question(in_tok, est_cost, picks, bstar_j) -> dict:
    """D33's measured cost: per question, the cells an exam labels with the field's two
    contenders, B* and the holder (the CV head's pick), at VOTES calls each (D32: one),
    priced as exam.cost_nd prices a cell (nanodollars, rounded up)."""
    from fugal_subnet.v6 import constants as K
    total_nd, cells = 0, 0
    for i in range(len(in_tok)):
        need = {int(bstar_j), int(picks[i])}
        cells += len(need)
        total_nd += sum(K.VOTES * int(math.ceil(est_cost[i, j] * 1e9 - 1e-9)) for j in need)
    n = max(1, len(in_tok))
    return {"exam_cost_nd_per_question": Fraction(total_nd, n), "cells_per_question": Fraction(cells, n)}


def n0_from_cost(cost_nd_per_q: Fraction, cells_per_q: Fraction) -> dict:
    """D33: N0 = the exam questions one epoch holds at OPERATORS operators: floor(OPERATORS x
    EXAM_BUDGET_ND_PER_HOTKEY / the exam cost per question), or the call ceiling's bound
    when that is smaller; N_MIN = floor(0.75 x N0)."""
    from fugal_subnet.v6 import constants as K
    budget = math.floor(Fraction(OPERATORS * K.EXAM_BUDGET_ND_PER_HOTKEY) / cost_nd_per_q) \
        if cost_nd_per_q > 0 else None
    calls = math.floor(Fraction(OPERATORS * K.EXAM_MAX_CALLS_PER_HOTKEY) / (cells_per_q * K.VOTES)) \
        if cells_per_q > 0 else None
    n0 = min(x for x in (budget, calls) if x is not None)
    n_min = (n0 * K.N_MIN_PER_N0.numerator) // K.N_MIN_PER_N0.denominator
    if n0 < 2 or n_min < 1:
        raise SystemExit(f"pilot: N0 = {n0} is too small to set N_MIN (the exam cost per "
                         f"question is {float(cost_nd_per_q) / 1e9:.4f} USD)")
    return {"N0": int(n0), "N_MIN": int(n_min), "operators": OPERATORS,
            "budget_bound": budget, "call_bound": calls,
            "bound_used": "budget" if budget is not None and n0 == budget else "calls",
            "exam_budget_nd_per_hotkey": K.EXAM_BUDGET_ND_PER_HOTKEY,
            "exam_max_calls_per_hotkey": K.EXAM_MAX_CALLS_PER_HOTKEY, "votes": K.VOTES,
            "rule": "D33: N0 = floor(5 x exam budget per hotkey / measured exam cost per "
                    "question) (or the call ceiling's bound if smaller); N_MIN = floor(0.75 N0)"}


def typical_call_usd(e, mean_in: float) -> float:
    return (mean_in * e["p_in_per_mtok"] + e["out_mean"] * e["p_out_per_mtok"]) / 1e6


def _milli(tokens: float) -> int:
    return max(1, int(round(float(tokens) * 1000)))


def propose_seed_menu(pilot_entries, listing, *, mean_in: float, size: int = MENU_DEFAULT,
                      bstar_id: str = "", pick_share=None) -> tuple[list[dict], list[dict], list[str]]:
    """(seed menu rows, rows left out, warnings). The seed menu: every pilot-labelled entry
    meeting the entry rule (they seed epoch-1 B*), then Fable and Opus (D19) if the pilot did
    not label them, then the listing's Pareto fronts of typical call price (at the pilot's mean
    prompt) against its `quality` number, front by front, cheapest first, up to `size`
    entries. Each row is {id, out_mean (milli-tokens, the seed file's unit), source, reason}."""
    if not MENU_MIN <= size <= MENU_MAX:
        raise SystemExit(f"--menu-size must be {MENU_MIN}..{MENU_MAX}")
    chosen, left, warnings = [], [], []
    have = set()
    share = pick_share or {}

    def take(e, source, reason):
        chosen.append({"id": e["id"], "out_mean": _milli(e["out_mean"]), "source": source,
                       "reason": reason, "p_in_per_mtok": e["p_in_per_mtok"],
                       "p_out_per_mtok": e["p_out_per_mtok"],
                       "typical_call_usd": typical_call_usd(e, mean_in),
                       "quality": e.get("quality"), "pick_share": share.get(e["id"])})
        have.add(e["id"])

    for e in pilot_entries:
        ok, why = entry_rule(e)
        if ok:
            take(e, "pilot", "pilot-labelled: seeds B* on day 1"
                 + (" (the pilot's B*)" if e["id"] == bstar_id else ""))
        else:
            left.append({"id": e["id"], "source": "pilot", "reason": why})
            warnings.append(f"pilot entry {e['id']} fails the entry rule ({why}): its labels "
                            "cannot seed B*")
    elig = []
    for e in listing:
        if e["id"] in have:
            continue
        ok, why = entry_rule(e)
        if ok:
            elig.append(e)
        else:
            left.append({"id": e["id"], "source": "listing", "reason": why})
    for must in ("fable", "opus"):
        if any(must in c["id"] for c in chosen):
            continue
        cands = sorted((e for e in elig if must in e["id"] and e["id"] not in have),
                       key=lambda e: (-(e.get("quality") or 0), typical_call_usd(e, mean_in), e["id"]))
        if cands:
            take(cands[0], "listing", "required (D19)")
        else:
            warnings.append(f"no {must} entry meeting the entry rule in the pilot or the listing (D19)")
    rest = [e for e in elig if e["id"] not in have]
    rated = [e for e in rest if isinstance(e.get("quality"), (int, float)) and not isinstance(e.get("quality"), bool)]
    for e in rest:
        if e not in rated:
            left.append({"id": e["id"], "source": "listing", "reason": "no quality number for the Pareto pick"})

    def dominates(a, b):
        ca, cb = typical_call_usd(a, mean_in), typical_call_usd(b, mean_in)
        return ca <= cb and a["quality"] >= b["quality"] and (ca < cb or a["quality"] > b["quality"])

    layer = 0
    while rated:
        layer += 1
        front = sorted((a for a in rated if not any(dominates(b, a) for b in rated)),
                       key=lambda e: (typical_call_usd(e, mean_in), -e["quality"], e["id"]))
        for a in front:
            if len(chosen) < size:
                take(a, "listing", f"Pareto front {layer} (price against quality)")
            else:
                left.append({"id": a["id"], "source": "listing",
                             "reason": f"Pareto front {layer}: over the {size}-entry menu"})
        rated = [a for a in rated if a not in front]
    if len(chosen) > MENU_MAX:
        raise SystemExit(f"pilot: {len(chosen)} required entries exceed the {MENU_MAX}-entry seed menu")
    if len(chosen) < MENU_MIN:
        warnings.append(f"the seed menu has {len(chosen)} entries, fewer than {MENU_MIN} "
                        "(pass the live listing with --listing)")
    return chosen, left, warnings


# ---------- main ----------
RAW_FORMAT = "fugal-v6-pilot-raw-labels"


def save_raw(path, *, mode, entries, rows, names, Y, C, OUT, tokens, spent, PT=None) -> None:
    """Every paid-for label, written before anything else can fail (module docstring). PT:
    the attested prompt tokens of each cell (default: the row's in_tokens)."""
    def arr(a):
        return [[None if not np.isfinite(x) else float(x) for x in r] for r in np.asarray(a, float)]
    if PT is None:
        PT = np.where(np.isfinite(np.asarray(Y, float)),
                      np.array([[r["in_tokens"]] for r in rows], float), np.nan)
    doc = {"format": RAW_FORMAT, "mode": mode, "entries": entries, "rows": rows,
           "generators": names, "Y": arr(Y), "C": arr(C), "OUT": arr(OUT), "PT": arr(PT),
           "tokens": tokens, "spent_usd": spent,
           "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(doc) + "\n")
    os.replace(tmp, path)


def load_raw(path):
    doc = json.loads(Path(path).read_text())
    if doc.get("format") != RAW_FORMAT:
        raise SystemExit(f"{path} is not a {RAW_FORMAT} file")

    def arr(a, dtype=float):
        return np.array([[np.nan if x is None else x for x in r] for r in a], dtype=dtype)
    return doc, arr(doc["Y"], np.float32), arr(doc["C"]), arr(doc["OUT"])


def seed_labels_doc(rows, entries, Y, C) -> bytes:
    """The day-1 B* seed (seat.parse_pilot_labels' format): every labelled cell as
    [qid, entry, y x Y_SCALE, cost_nd], sorted, canonical bytes."""
    from fugal_subnet.v6 import constants as K
    from fugal_subnet.v6 import seat as S
    labels = []
    for i, r in enumerate(rows):
        for j, e in enumerate(entries):
            if np.isfinite(Y[i, j]) and np.isfinite(C[i, j]):
                labels.append([r["qid"], e["id"], int(Y[i, j]) * K.Y_SCALE,
                               int(math.ceil(C[i, j] * 1e9 - 1e-9))])
    labels.sort()
    return json.dumps({"format": S.PILOT_FORMAT, "labels": labels}, sort_keys=True,
                      separators=(",", ":")).encode()


def run(args) -> dict:
    seed = bytes.fromhex(args.seed_hex)
    if args.labels_in and _is_answers_file(args.labels_in):
        # Re-grade every saved answer with the current graders ($0, no calls).
        head, recs = read_answers(args.labels_in)
        entries, rows, names = head["entries"], head["rows"], head["generators"]
        Y, C, OUT, PT = matrices(rows, entries, recs, regrade=True)
        spent = sum(float(r.get("spent") or 0.0) for r in recs)
        raw_path = args.labels_raw or (str(args.out) + ".labels.json")
        save_raw(raw_path, mode="live", entries=entries, rows=rows, names=names, Y=Y, C=C,
                 OUT=OUT, tokens=head.get("tokens") or {}, spent=spent, PT=PT)
        print(f"pilot: {len(recs)} saved answers re-graded ($0); labels saved to {raw_path}",
              file=sys.stderr)
        args.labels_in = raw_path
    if args.labels_in:
        raw, Y, C, OUT = load_raw(args.labels_in)
        entries, rows, names = raw["entries"], raw["rows"], raw["generators"]
        fable = args.fable_entry or next((e["id"] for e in entries if "fable" in e["id"]), None)
        tokens = raw["tokens"]
        in_tok = np.array([r["in_tokens"] for r in rows], float)
        est, by_entry, spent = 0.0, {}, float(raw.get("spent_usd") or 0.0)
        mode = raw["mode"]
        embedder = (RealEmbedder(args.device, args.model_dir) if args.embedder == "qwen" else
                    MockEmbedder(MockLabeler(entries, seed), seed))
        print(f"pilot: the $0 analysis on {len(rows)} saved questions x {len(entries)} entries "
              f"({args.labels_in}); nothing is called", file=sys.stderr)
        return analyse(args, mode, entries, fable, rows, names, Y, C, OUT, in_tok, est, by_entry,
                       spent, tokens, embedder)
    entries = load_entries(args.entries)
    fable = args.fable_entry or next((e["id"] for e in entries if "fable" in e["id"]), None)
    if fable is None or fable not in [e["id"] for e in entries]:
        raise SystemExit("no Fable entry among the candidates (--fable-entry)")
    tok_path = args.tokenizer or args.model_dir
    counter = TokenCounter(tok_path, estimate=args.mock and not tok_path)
    if args.live and counter.method == "estimate":
        raise SystemExit("--live needs the pinned tokenizer (in_tokens drive the costs)")
    items, rows = draw_questions(args.questions, seed, args.weights, counter)
    in_tok = np.array([r["in_tokens"] for r in rows], float)
    est = estimate_usd(in_tok, entries)
    worst = worst_case_usd(in_tok, entries)
    print(f"[PAID ~${est:.2f}] pilot: {len(rows)} questions x {len(entries)} entries "
          f"(mean prompt {in_tok.mean():.0f} tokens; worst case if every answer used the "
          f"{ANSWER_CAP:,}-token cap: ${worst:.2f}; the run stops at --max-usd "
          f"${args.max_usd:.2f}; {'mock: nothing is spent' if args.mock else 'live'})",
          file=sys.stderr)
    by_entry = {e["id"]: float(v) for e, v in zip(entries, pick_cost(in_tok, entries).sum(axis=0) * 1.3)}
    if args.live and est > args.max_usd:
        raise SystemExit(f"estimate ${est:.2f} is over --max-usd {args.max_usd:.2f}; fewer questions, fewer "
                         "entries or a shorter length mix (--weights) brings it down. Nothing spent.")
    if args.live:
        key = os.environ.get("OPENROUTER_API_KEY")
        print("Key is set." if key else "Key not set.", file=sys.stderr)
        if not key:
            raise SystemExit("--live needs OPENROUTER_API_KEY in the environment")
        if input(f"Spend about ${est:.2f} on OpenRouter? Type yes to continue: ").strip() != "yes":
            raise SystemExit("not confirmed; nothing spent")
        answers = args.answers or (str(args.out) + ".answers.jsonl")
        if Path(answers).exists():
            print(f"pilot: resuming from {answers} (answered cells are not called again)",
                  file=sys.stderr)
        labeler = LiveLabeler(entries, key, workers=args.workers, answers_path=answers,
                              max_usd=args.max_usd)
        embedder = RealEmbedder(args.device, args.model_dir) if args.embedder == "qwen" else None
    else:
        labeler = MockLabeler(entries, seed)
        embedder = MockEmbedder(labeler, seed) if args.embedder == "mock" else (
            RealEmbedder(args.device, args.model_dir) if args.embedder == "qwen" else None)
    if embedder is None:
        raise SystemExit("--embedder must be mock (with --mock) or qwen")
    names = [it.meta["generator"] for it in items]
    if isinstance(labeler, LiveLabeler):
        Y, C, OUT = labeler.label(items, rows, names, counter.describe())
    else:
        Y, C, OUT = labeler.label(items, rows)
    spent = float(getattr(labeler, "spent", 0.0))
    raw_path = args.labels_raw or (str(args.out) + ".labels.json")
    save_raw(raw_path, mode="mock" if args.mock else "live", entries=entries, rows=rows,
             names=names, Y=Y, C=C, OUT=OUT, tokens=counter.describe(), spent=spent,
             PT=getattr(labeler, "PT", None))
    print(f"pilot: labels saved to {raw_path} (rerun the analysis with --labels-in)",
          file=sys.stderr)
    return analyse(args, "mock" if args.mock else "live", entries, fable, rows, names, Y, C, OUT,
                   in_tok, est, by_entry, spent, counter.describe(), embedder)


def _is_answers_file(path) -> bool:
    try:
        with open(path, encoding="utf-8") as f:
            first = f.readline()
        return json.loads(first).get("format") == ANSWERS_FORMAT
    except (OSError, ValueError, AttributeError):
        return False


def save_embeddings(path, rows, X, *, window: int, pooling: str) -> dict:
    """Each question's embedding at the chosen window and pooling, keyed by qid (the input of
    build_dataset.py --pilot-emb)."""
    from fugal_subnet.v6 import backbone
    with open(path, "wb") as f:
        np.savez(f, qid=np.asarray([r["qid"] for r in rows]), emb=np.asarray(X, "<f4"),
                 w_tokens=np.asarray(window), pooling=np.asarray(pooling),
                 backbone_revision=np.asarray(backbone.REVISION))
    return {"path": str(path), "w_tokens": window, "pooling": pooling,
            "sha256": __import__("hashlib").sha256(Path(path).read_bytes()).hexdigest()}


def analyse(args, mode, entries, fable, rows, names, Y, C, OUT, in_tok, est, by_entry, spent,
            tokens, embedder) -> dict:
    """Steps 3 to 8 on labels in hand ($0), over the complete questions only (dense)."""
    drawn = len(rows)
    keep = complete_questions(Y, C)
    if not keep.all():
        idx = np.flatnonzero(keep)
        print(f"pilot: {drawn - len(idx)} of {drawn} questions miss a cell (a failed call or the "
              "cap) and are left out; a rerun of the same command asks only the missing cells",
              file=sys.stderr)
        rows = [rows[i] for i in idx]
        names = [names[i] for i in idx]
        Y, C, OUT, in_tok = Y[idx], C[idx], OUT[idx], in_tok[idx]
    if len(rows) < 10:
        raise SystemExit(f"pilot: only {len(rows)} complete questions; the analysis needs more")
    split = generator_split(names, Y, entries)
    measured = measured_entries(entries, OUT)
    est_cost = pick_cost(in_tok, measured)        # priced as the seed menu will price them
    fj = [e["id"] for e in entries].index(fable)
    fable_spend = float(np.nanmean(C[:, fj]))
    folds = tl.grouped_folds([r["qid"] for r in rows], 5, args.seed)

    # L at the default window
    X0 = embedder.embed(rows, 2048, "mean")
    P0 = cv_probs(X0, Y, folds, args.seed, epochs=args.epochs)
    lams = np.logspace(-2, 5, 141)
    curve = sweep(P0, Y, C, est_cost, lams)
    Lres = solve_L(curve, fable_spend, len(rows))
    L = Lres["L"]
    Lres["L_NUM"], Lres["L_DEN"] = to_rational(L)

    lam_route = L                     # the picks at L: the cheapest route at peak accuracy (D35)
    # W sweep at L
    wres, fu = {}, {}
    probs = {2048: P0}
    for w in WINDOWS:
        Pw = probs.get(w)
        if Pw is None:
            Pw = cv_probs(embedder.embed(rows, w, "mean"), Y, folds, args.seed, epochs=args.epochs)
            probs[w] = Pw
        fu[w] = fold_u(Pw, Y, C, est_cost, lam_route, L, folds)
        wres[str(w)] = {"mean_u": float(fu[w].mean()), "folds": fu[w].tolist()}
    peak = max(WINDOWS, key=lambda w: fu[w].mean())
    smallest_at_peak = peak
    for w in WINDOWS:
        d, se = paired(fu[w], fu[peak])
        wres[str(w)]["vs_peak"] = {"diff": d, "se": se}
        d2, se2 = paired(fu[w], fu[DEFAULT_W])
        wres[str(w)]["vs_default"] = {"diff": d2, "se": se2, "measurably_better": d2 > 2 * se2}
        if w < smallest_at_peak and d + 2 * se >= 0:
            smallest_at_peak = w
    # Section 7b (the lead's decision): the smallest W not measurably below the peak.
    chosen_w = smallest_at_peak
    # head inputs and pooling at the chosen W
    Xw = embedder.embed(rows, chosen_w, "mean")
    Pw = probs[chosen_w]
    extra = np.stack([tl.extra_inputs(r) for r in rows])       # router_input.extra_inputs
    variants = {"plain": fu[chosen_w]}
    P_extra = cv_probs(np.concatenate([Xw, extra], axis=1), Y, folds, args.seed, epochs=args.epochs)
    variants["extra3"] = fold_u(P_extra, Y, C, est_cost, lam_route, L, folds)
    P_tail = cv_probs(embedder.embed(rows, chosen_w, "tail"), Y, folds, args.seed, epochs=args.epochs)
    variants["tail_pool"] = fold_u(P_tail, Y, C, est_cost, lam_route, L, folds)
    hres = {}
    ship = "plain"
    best_gain = 0.0
    for k, v in variants.items():
        d, se = paired(v, variants["plain"])
        hres[k] = {"mean_u": float(v.mean()), "gain_vs_plain": d, "se": se,
                   "measurable": k != "plain" and d > 2 * se}
        if hres[k]["measurable"] and d > best_gain:
            ship, best_gain = k, d
    # N0 / N_MIN from the measured exam cost per question (D33)
    L_frac = Fraction(Lres["L_NUM"], Lres["L_DEN"])
    picks = tl.route(Pw, est_cost, lam_route)
    bj = pilot_bstar(Y, C, L_frac, entries)
    xc = exam_cost_per_question(in_tok, est_cost, picks, bj)
    n0 = n0_from_cost(xc["exam_cost_nd_per_question"], xc["cells_per_question"])
    share = {e["id"]: float(v) for e, v in
             zip(entries, np.bincount(picks, minlength=len(entries)) / len(picks))}
    listing = load_entries(args.listing) if getattr(args, "listing", None) else []
    menu, left, menu_warn = propose_seed_menu(
        measured, listing, mean_in=float(in_tok.mean()),
        size=getattr(args, "menu_size", MENU_DEFAULT), bstar_id=entries[bj]["id"], pick_share=share)
    pool = "tail" if ship == "tail_pool" else "mean"
    extra_n = 3 if ship == "extra3" else 0
    res = {
        "format": "fugal-v6-pilot-1", "mode": mode, "labels_in": args.labels_in,
        "approval_ref": args.approval_ref, "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "questions": len(rows), "entries": [e["id"] for e in entries], "fable_entry": fable,
        "estimate_usd": est, "estimate_usd_by_entry": by_entry,
        "mean_in_tokens": float(in_tok.mean()), "spent_usd": spent if mode == "live" else 0.0,
        "labels_missing": int(np.isnan(Y).sum()), "tokens": tokens,
        "dense": {"questions_drawn": drawn, "questions_complete": len(rows),
                  "questions_left_out_incomplete": drawn - len(rows), "entries": len(entries)},
        "length_buckets": dict(sorted(
            {b: sum(1 for r in rows if common.bucket_of(r["in_tokens"]) == b)
             for b, _lo, _hi in common.LENGTH_BUCKETS}.items())),
        "code_sandbox": _SANDBOX.get("why", "not needed"),
        "families": dict(sorted({f: sum(1 for r in rows if r["family"] == f) for f in common.FAMILIES}.items())),
        "generator_split": split,
        "generators_failing_admission": sorted(k for k, v in split.items() if not v["admitted"]),
        "admission_rule": f"D37: refused only when frontier accuracy < {FRONTIER_MIN} or every "
                          "entry scores 0; easy generators stay",
        "L": Lres, "lambda_curve": [{"lam": a, "accuracy": b, "spend_per_q": c} for a, b, c in curve[::10]],
        "W": {"candidates": list(WINDOWS), "peak": peak, "chosen": chosen_w,
              "smallest_not_below_peak": smallest_at_peak,
              "rule": "section 7b: the smallest W not measurably below the peak",
              "cv": wres},
        "head_inputs": {"variants": hres, "ship": ship,
                        "input_spec": tl.input_spec(chosen_w, pool, extra_n)},
        "cost_per_question": {
            "exam_usd": float(xc["exam_cost_nd_per_question"]) / 1e9,
            "exam_cost_nd": float(xc["exam_cost_nd_per_question"]),
            "cells_per_question": float(xc["cells_per_question"]),
            "bstar": entries[bj]["id"], "holder_stand_in": "the CV head's picks at L (D35)",
            "out_mean_measured": {e["id"]: e["out_mean"] for e in measured}},
        "N0": n0,
        "constants": {"L_NUM": int(Lres["L_NUM"]), "L_DEN": int(Lres["L_DEN"]),
                      "W_TOKENS": int(chosen_w), "EXTRA_INPUTS": extra_n, "POOLING": pool,
                      "N0": n0["N0"], "N_MIN": n0["N_MIN"]},
        "pilot_labelled": [e["id"] for e in entries],
        "listing": getattr(args, "listing", None),
        "seed_menu": menu, "not_in_menu": left, "seed_menu_warnings": menu_warn,
        "notes": ["mock mode: simulated answers and embeddings; numbers show the pipeline works, "
                  "not what v6 should use"] if mode == "mock" else [],
    }
    if args.labels_out:
        with open(args.labels_out, "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                for j, e in enumerate(entries):
                    if np.isfinite(Y[i, j]):
                        f.write(json.dumps({"qid": r["qid"], "family": r["family"], "source": r["source"],
                                            "entry": e["id"], "y": int(Y[i, j]),
                                            "cost_nd": int(math.ceil(C[i, j] * 1e9 - 1e-9)),
                                            "prompt_tokens": r["in_tokens"], "completion_tokens": int(OUT[i, j]),
                                            "origin": "coverage", "batch_id": "pilot", "epoch": -1}) + "\n")
    if getattr(args, "emb_out", None):
        res["embeddings"] = save_embeddings(args.emb_out, rows, embedder.embed(rows, chosen_w, pool),
                                            window=chosen_w, pooling=pool)
    if args.seed_labels_out:
        data = seed_labels_doc(rows, entries, Y, C)
        Path(args.seed_labels_out).write_bytes(data)
        res["seed_labels"] = {"path": str(args.seed_labels_out),
                              "sha256": __import__("hashlib").sha256(data).hexdigest()}
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="$0: simulated answers (default)")
    mode.add_argument("--live", action="store_true", help="[PAID] OpenRouter calls")
    p.add_argument("--approval-ref", help="--live: reference to the owner's approval of this run")
    p.add_argument("--entries", default=str(SAMPLE_ENTRIES))
    p.add_argument("--fable-entry")
    p.add_argument("--questions", type=int, default=DEFAULT_QUESTIONS,
                   help="questions, stratified by family and length bucket (every entry answers all)")
    p.add_argument("--listing", help="the live listing (pilot entries format, with a quality "
                   "number per entry): the seed menu's Pareto entries come from it")
    p.add_argument("--menu-size", type=int, default=MENU_DEFAULT,
                   help=f"seed menu entries, {MENU_MIN}..{MENU_MAX}")
    p.add_argument("--weights")
    p.add_argument("--seed-hex", default="7069" + "6c6f74")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tokenizer", help="the pinned tokenizer.json or backbone dir (default: --model-dir)")
    p.add_argument("--model-dir", help="the pinned backbone's directory (default: the local hub snapshot)")
    p.add_argument("--labels-in", help="rerun the $0 analysis on a saved --labels-raw file (no calls)")
    p.add_argument("--labels-raw", help="where the labels are saved right after labelling "
                   "(default: <out>.labels.json)")
    p.add_argument("--seed-labels-out", help="the day-1 B* seed file (fugal-v6-pilot-labels; "
                   "default <out>.seed_labels.json)")
    p.add_argument("--embedder", choices=("mock", "qwen"), default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD,
                   help="--live refuses when the estimate is higher, and stops starting calls "
                        "once spent + the worst case of the calls in flight would pass it")
    p.add_argument("--answers", help="--live: where every answer is appended as it arrives "
                   "(default <out>.answers.jsonl); an existing file is resumed")
    p.add_argument("--emb-out", help="write each question's embedding at the chosen W and "
                   "pooling (input of build_dataset.py --pilot-emb)")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--out", required=True)
    p.add_argument("--labels-out")
    args = p.parse_args(argv)
    if not args.live:
        args.mock = True
    if args.live and args.labels_in:
        p.error("--labels-in reruns the analysis only; it never calls a model (drop --live)")
    if args.live and not args.approval_ref:
        p.error("--live refuses to run without --approval-ref (the owner approves each paid run)")
    if args.embedder is None:
        args.embedder = "mock" if args.mock else "qwen"
    if not MENU_MIN <= args.menu_size <= MENU_MAX:
        p.error(f"--menu-size must be {MENU_MIN}..{MENU_MAX}")
    if args.seed_labels_out is None:
        args.seed_labels_out = str(args.out) + ".seed_labels.json"
    if args.live and args.embedder == "mock":
        p.error("--live needs --embedder qwen")
    res = run(args)
    Path(args.out).write_text(json.dumps(res, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: res[k] for k in ("mode", "questions", "estimate_usd", "generators_failing_admission",
                                          "constants", "seed_menu_warnings")}
                     | {"L": {k: res["L"][k] for k in ("L", "L_NUM", "L_DEN", "case", "router_accuracy",
                                                     "router_spend_per_q", "target_spend_per_q")},
                        "W": res["W"]["chosen"], "head_inputs": res["head_inputs"]["ship"],
                        "exam_usd_per_question": res["cost_per_question"]["exam_usd"],
                        "seed_menu": [m["id"] for m in res["seed_menu"]]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
