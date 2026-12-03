#!/usr/bin/env python3
"""Add a newly listed menu model to an existing head in one step.

For a seat holder who wants its router to use a new model within one epoch
of it joining the menu (docs/MINER_GUIDE.md, "New model in one epoch:
add_model_row.py"). It:

1. reads an existing head (.npz, format 1 or format 2) as validators read it
   from the v5.1.1 block (`head_eval.load_head_v4(v2_rules=True)`);
2. draws `--sample` questions (default 200) from the public v5.1 pool on the
   exam's mix (`exam_v5.draw_exam`: each RouterArena dataset's quota by its
   weight, `arena_sets.weights_ppm`), keyed by the entry id and `--seed`;
3. **dry run (the default):** prints the plan, the request every call would
   send and the estimated cost, and exits. Nothing is called, no key is read.
   **`--live` [PAID]:** calls the new entry on each question through
   OpenRouter exactly as the TD's harness does (the entry's request fields,
   `menu_state.request_for`'s shape, checked by `td_v4.check_wire_request`;
   the harness system prompt; the question's templated prompt; the body sent
   as the TD's proxy forwards it) and grades each reply with the subnet's
   arena graders (`td_v5.grade_y`). The key is read from
   ~/.fugal/openrouter.key in process and never printed. `--max-usd`
   (default 2) is a hard ceiling: no call starts unless the spend so far plus
   every in-flight call's worst case (prompt and the entry's full answer
   budget at `--price-in` / `--price-out`) stays within it;
4. fits ONLY the new entry's row: for a linear head, a logistic row on the
   question embeddings with its L2 norm within HEAD_ROW_NORM_CAP_LINEAR; for
   a format-2 head, a new row of W2 (and b2) on the FROZEN hidden layer's
   activations (computed exactly, head_v2.activations_exact), within
   HEAD_ROW_NORM_CAP_HIDDEN. Every other row is copied bit for bit, so every
   existing pick's odds are unchanged;
5. writes a new head with the row appended (`models` extended) and reloads it
   with the validators' loader (`head_eval.load_head_v4(v2_rules=True)`).

    # the plan and the estimate ($0)
    python scripts/add_model_row.py --head my_head.npz --model lab/new-model \\
        --hosts host-a --reasoning effort=medium --price-in 0.4 --price-out 1.6
    # [PAID ~$1-2] the calls, the fit and the new head
    python scripts/add_model_row.py ... --live --max-usd 2 --out my_head_plus.npz

Embeddings: `--embeddings FILE` (an .npz with `question_ids` and `H`, e.g.
the pinned v5 pool file; only questions it covers are drawn) or, without it,
the pinned backbone embeds the drawn questions' route texts locally ($0).
Labels can be reused: `--labels FILE` (written by an earlier --live run, the
same entry) skips the calls.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fugal_subnet import config  # noqa: E402

KEY_PATH = Path.home() / ".fugal" / "openrouter.key"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_SAMPLE = 200
DEFAULT_MAX_USD = 2.0
DEFAULT_MAX_TOKENS = 32000
MIN_LABELS = 30                     # fewer graded replies than this: no row is fitted
CHARS_PER_TOKEN = 3                 # a conservative prompt-size estimate (bytes / 3)
TEMPLATE_TOKENS = 64                # chat template overhead per call


class Refused(Exception):
    """A step refused, with the reason to print."""


# --- the head -------------------------------------------------------------------------------


def load_head(data: bytes) -> tuple[dict, object]:
    """(the head's arrays, its HeadArtifact) as validators read it from the v5.1.1 block."""
    from fugal_subnet import head_eval

    try:
        head = head_eval.load_head_v4(data, v2_rules=True)
    except ValueError as e:
        raise Refused(f"the head does not load as validators read it (v2 rules): {e}") from e
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        arrays = {k: np.array(z[k]) for k in z.files}
    return arrays, head


# --- the request ----------------------------------------------------------------------------


def parse_reasoning(text: str | None) -> dict | None:
    """'effort=high' -> {"effort": "high"}; 'enabled=true' -> {"enabled": True}; None/'none'."""
    if text is None or text.strip().lower() in ("", "none"):
        return None
    if "=" not in text:
        raise Refused(f"--reasoning is key=value (effort=high, enabled=true), not {text!r}")
    k, v = (s.strip() for s in text.split("=", 1))
    if v.lower() in ("true", "false"):
        return {k: v.lower() == "true"}
    if v.isdigit():
        return {k: int(v)}
    return {k: v}


def build_request(model: str, hosts: list[str], reasoning: dict | None,
                  max_tokens: int) -> dict:
    """The request fields a menu entry's call sends (menu_state.request_for's shape: model,
    max_tokens, reasoning when set, provider order with no fallbacks), checked by the TD's
    own wire check."""
    from fugal_subnet.tee import td_v4

    req = {"model": model, "max_tokens": int(max_tokens)}
    if reasoning is not None:
        req["reasoning"] = dict(reasoning)
    req["provider"] = {"order": list(hosts), "allow_fallbacks": False}
    try:
        td_v4.check_wire_request(req)
    except Exception as e:  # noqa: BLE001 - the TD's refusal, with its reason
        raise Refused(f"the request is not one the TD sends: {e}") from e
    return req


def entry_id_of(model: str, reasoning: dict | None) -> str:
    from fugal_subnet import menu_rules

    return menu_rules.entry_id(model, reasoning or {})


def messages_for(question: dict) -> list[dict]:
    """The harness's messages (harness._call_model): the pinned system prompt, then the
    question's templated prompt."""
    msgs = [{"role": "user", "content": question["prompt"]}]
    if config.HARNESS_SYSTEM_PROMPT_V3:
        msgs.insert(0, {"role": "system", "content": config.HARNESS_SYSTEM_PROMPT_V3})
    return msgs


def body_for(request: dict, question: dict) -> bytes:
    """The bytes the TD's proxy forwards upstream for this call."""
    return json.dumps({**request, "messages": messages_for(question)}).encode()


# --- the sample -----------------------------------------------------------------------------


def is_code(q: dict) -> bool:
    return bool((q.get("metadata") or {}).get("checker"))


def draw_sample(pool: list[dict], n: int, key: bytes, *, covered=None,
                exclude_code: bool = False) -> list[dict]:
    """`n` pool questions on the exam's mix (exam_v5.draw_exam over the pool's questions by
    RouterArena dataset), in keyed order. `covered`: only ids it holds (an embeddings file);
    `exclude_code`: no code question (no sandbox here to grade it)."""
    from fugal_subnet import exam_v5
    from fugal_subnet.benchmarks import arena_sets

    by_dataset: dict[str, list[str]] = {}
    by_id = {}
    for q in pool:
        qid = str(q["question_id"])
        if covered is not None and qid not in covered:
            continue
        if exclude_code and is_code(q):
            continue
        by_id[qid] = q
        by_dataset.setdefault(arena_sets.dataset_key(q), []).append(qid)
    ids = exam_v5.draw_exam(key, by_dataset, arena_sets.weights_ppm(), int(n))
    return [by_id[q] for q in ids]


def sample_key(entry: str, seed: int) -> bytes:
    return hashlib.sha256(f"add_model_row:{entry}:{int(seed)}".encode()).digest()


def prompt_tokens_est(question: dict) -> int:
    chars = sum(len(m["content"].encode("utf-8")) for m in messages_for(question))
    return chars // CHARS_PER_TOKEN + TEMPLATE_TOKENS


def worst_cost(question: dict, request: dict, price_in: float, price_out: float) -> float:
    """The most one call can cost: its prompt (over-estimated) and its full answer budget,
    at the given USD per million tokens."""
    return (prompt_tokens_est(question) * price_in
            + int(request["max_tokens"]) * price_out) / 1e6


def estimate(sample: list[dict], request: dict, price_in, price_out, expect_out: int) -> dict:
    if price_in is None or price_out is None:
        return {"questions": len(sample), "priced": False}
    tin = sum(prompt_tokens_est(q) for q in sample)
    return {"questions": len(sample), "priced": True,
            "prompt_tokens": tin,
            "expected_usd": (tin * price_in + len(sample) * expect_out * price_out) / 1e6,
            "worst_usd": sum(worst_cost(q, request, price_in, price_out) for q in sample)}


# --- the calls (live only) --------------------------------------------------------------------


def read_key(path: Path = KEY_PATH) -> str:
    """The OpenRouter key, read in process. Never printed or logged."""
    try:
        key = path.read_text(encoding="utf-8").strip()
    except OSError as e:
        raise Refused(f"no OpenRouter key at {path} ({e.strerror})") from None
    if not key:
        raise Refused(f"the key file {path} is empty")
    return key


def openrouter_call(request: dict, question: dict, key: str) -> tuple[str | None, float | None]:
    """One call, as the TD's harness makes it: (reply text or None when no reply came back,
    the billed USD from usage.cost or None)."""
    req = urllib.request.Request(
        OPENROUTER_URL, data=body_for(request, question), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=config.call_deadline_s(request)) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None, None
    usage = data.get("usage") if isinstance(data, dict) else None
    cost = usage.get("cost") if isinstance(usage, dict) else None
    choices = data.get("choices") if isinstance(data, dict) else None
    if not choices:
        return None, float(cost) if isinstance(cost, (int, float)) else None
    msg = (choices[0] or {}).get("message") or {}
    text = msg.get("content")
    return (text if isinstance(text, str) else ""), (float(cost) if isinstance(cost, (int, float))
                                                    else None)


class Budget:
    """The hard spend ceiling: a call starts only if spent + every in-flight call's worst
    case + its own worst case <= max_usd. A reply's cost is its billed usage.cost, or its
    worst case when the provider reports none."""

    def __init__(self, max_usd: float):
        self.max_usd = float(max_usd)
        self.spent = 0.0
        self.held = 0.0
        self.lock = threading.Lock()

    def hold(self, worst: float) -> bool:
        with self.lock:
            if self.spent + self.held + worst > self.max_usd:
                return False
            self.held += worst
            return True

    def settle(self, worst: float, billed: float | None) -> None:
        with self.lock:
            self.held -= worst
            self.spent += worst if billed is None else float(billed)


def collect(sample, request, call, *, price_in, price_out, max_usd, concurrency=4, log=print):
    """[(question, reply text or None)] for the sample, never spending past `max_usd`.
    `call(request, question) -> (text | None, billed USD | None)`. Questions not started
    under the ceiling get None (not called)."""
    budget = Budget(max_usd)
    out: list = [None] * len(sample)
    stopped = threading.Event()

    def one(i):
        q = sample[i]
        worst = worst_cost(q, request, price_in, price_out)
        if stopped.is_set() or not budget.hold(worst):
            stopped.set()
            return i, q, None, False
        try:
            text, billed = call(request, q)
        except Exception:  # noqa: BLE001 - a call that raised is a failed call, billed at worst
            text, billed = None, None
        budget.settle(worst, billed)
        return i, q, text, True

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as ex:
        for i, q, text, started in ex.map(one, range(len(sample))):
            out[i] = (q, text, started)
    started = sum(1 for _, _, s in out if s)
    log(f"  calls: {started} of {len(sample)} made, ${budget.spent:.4f} spent "
        f"(ceiling ${budget.max_usd:.2f})"
        + ("; the ceiling stopped the rest" if started < len(sample) else ""))
    return [(q, t) for q, t, s in out if s], budget.spent


def grade_all(replies, grade=None, log=print) -> list[tuple[str, float]]:
    """[(question id, label in [0, 1])] from (question, text) pairs: the TD's grade
    (td_v5.grade_y / Y_SCALE). A failed call (None) or a question this box cannot grade is
    dropped (no label), never counted as wrong."""
    from fugal_subnet.tee import td_v5

    grade = grade or td_v5.grade_y
    out, failed, ungraded = [], 0, 0
    for q, text in replies:
        if text is None:
            failed += 1
            continue
        try:
            y = grade(q, text)
        except Exception:  # noqa: BLE001 - e.g. the code sandbox is unavailable here
            ungraded += 1
            continue
        out.append((str(q["question_id"]), y / td_v5.Y_SCALE))
    log(f"  graded: {len(out)} labels ({failed} failed calls and {ungraded} ungradable "
        "replies dropped)")
    return out


# --- the fit --------------------------------------------------------------------------------


def features(head, H: np.ndarray) -> np.ndarray:
    """What the new row reads: the embeddings (a linear head) or the frozen hidden layer's
    exact activations (format 2, head_v2.activations_exact)."""
    if getattr(head, "mlp", None) is None:
        return np.asarray(H, dtype=np.float64)
    from fugal_subnet import head_v2

    return np.array([head_v2.activations_exact(head.mlp, h) for h in np.asarray(H)],
                    dtype=np.float64)


def fit_row(X: np.ndarray, y: np.ndarray, cap: float, *, steps: int = 800, lr: float = 0.01,
            l2: float = 1e-3, seed: int = 0) -> tuple[np.ndarray, float, dict]:
    """A logistic row (w, b) on features X for labels y in [0, 1], by projected Adam: after
    every step w is scaled back onto the L2 ball of radius cap (1 - 2^-20). With 50 or more
    labels a keyed fifth is held out and the step with the lowest held-out loss is kept."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    rs = np.random.RandomState(seed)
    order = rs.permutation(n)
    val = order[: n // 5] if n >= 50 else np.array([], dtype=int)
    tr = np.setdiff1d(np.arange(n), val)
    radius = float(cap) * (1 - 2.0 ** -20)
    p0 = float(np.clip(y[tr].mean(), 1e-3, 1 - 1e-3))
    w, b = np.zeros(d), math.log(p0 / (1 - p0))
    m = np.zeros(d + 1)
    v = np.zeros(d + 1)

    def loss(idx):                  # the held-out criterion: cross-entropy alone
        z = X[idx] @ w + b
        return float(np.mean(np.logaddexp(0, z) - y[idx] * z))

    best = (loss(val) if len(val) else loss(tr), w.copy(), b, 0)
    for t in range(1, steps + 1):
        z = X[tr] @ w + b
        g = 1 / (1 + np.exp(-z)) - y[tr]
        grad = np.concatenate([X[tr].T @ g / len(tr) + 2 * l2 * w, [g.mean()]])
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        step = lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        w, b = w - step[:d], b - float(step[d])
        nrm = float(np.linalg.norm(w))
        if nrm > radius:
            w *= radius / nrm
        cur = loss(val) if len(val) else loss(tr)
        if cur < best[0]:
            best = (cur, w.copy(), b, t)
    _, w, b, chosen = best
    return w, float(b), {"train": int(len(tr)), "held_out": int(len(val)), "step": int(chosen),
                         "loss": float(best[0]), "base_rate": float(y.mean())}


def within_cap(row: np.ndarray, dtype, cap) -> np.ndarray:
    """The row in the head's dtype, scaled down until it is within the cap EXACTLY as the
    validators check it (head_v2.row_over_cap, on the stored values)."""
    from fugal_subnet import head_v2

    r = np.asarray(row, dtype=np.float64)
    for _ in range(64):
        stored = r.astype(dtype)
        if head_v2.row_over_cap(stored[None, :], cap) is None:
            return stored
        r = r * (1 - 2.0 ** -20)
    raise Refused("could not bring the row within its cap")


def append_row(arrays: dict, head, entry: str, w: np.ndarray, b: float, note: dict) -> dict:
    """The head's arrays with the entry's row appended: W, b (linear) or W2, b2 (format 2)
    extended in the head's own dtypes, `models` extended, provenance noted. The optional
    token means and cost profile are dropped (never read from protocol v4 on, and they
    would no longer describe the rows)."""
    from fugal_subnet import head_v2

    out = {k: v for k, v in arrays.items()
           if k not in ("mean_in_tokens", "mean_out_tokens", "cost_profile_id")}
    if getattr(head, "mlp", None) is None:
        wk, bk, cap = "W", "b", head_v2.ROW_NORM_CAP_LINEAR
    else:
        wk, bk, cap = "W2", "b2", head_v2.ROW_NORM_CAP_HIDDEN
    row = within_cap(w, arrays[wk].dtype, cap)
    out[wk] = np.concatenate([arrays[wk], row[None, :]]).astype(arrays[wk].dtype)
    out[bk] = np.concatenate([arrays[bk], np.asarray([b], dtype=arrays[bk].dtype)])
    models = [str(m) for m in arrays["models"].tolist()] + [entry]
    out["models"] = np.asarray(models)
    prev = str(arrays["provenance"])
    out["provenance"] = np.asarray(json.dumps({"from": prev, "add_model_row": note},
                                              sort_keys=True))
    return out


def head_bytes(arrays: dict) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


# --- embeddings -----------------------------------------------------------------------------


def load_embeddings(path: str | None):
    """An Embeddings file (question_ids, H), or None (the backbone embeds instead)."""
    if not path:
        return None
    from fugal_subnet.embeddings_file import Embeddings

    pin = config.EMBEDDINGS_V5_SHA256 if os.path.basename(path) == "pool_v5.npz" else None
    try:
        return Embeddings.load(path, pin)
    except (OSError, ValueError, KeyError) as e:
        raise Refused(f"embeddings {path}: {e}") from e


def backbone_embed(texts: list[str]) -> np.ndarray:
    from fugal_subnet.backbone import compute_hidden_states

    return np.asarray(compute_hidden_states(texts), dtype=np.float32)


# --- main -----------------------------------------------------------------------------------


def build_parser():
    p = argparse.ArgumentParser(prog="python scripts/add_model_row.py",
                                description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__.split("\n", 2)[2])
    p.add_argument("--head", required=True, help="the existing head (.npz, format 1 or 2)")
    p.add_argument("--model", required=True, help="the OpenRouter model id of the new entry")
    p.add_argument("--hosts", required=True,
                   help="its pinned host(s), comma-separated, in order (the menu entry's)")
    p.add_argument("--reasoning", default=None,
                   help="its reasoning setting: effort=high, enabled=true, or none")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                   help="its answer budget (the menu entry's max_tokens)")
    p.add_argument("--entry", default=None,
                   help="the entry id (default: menu_rules.entry_id(model, reasoning))")
    p.add_argument("--sample", type=int, default=DEFAULT_SAMPLE, help="questions to draw")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--price-in", type=float, default=None, help="USD per million prompt tokens")
    p.add_argument("--price-out", type=float, default=None,
                   help="USD per million completion tokens")
    p.add_argument("--expect-out", type=int, default=800,
                   help="the dry run's expected completion tokens a call (estimate only)")
    p.add_argument("--embeddings", default=None, help="an embeddings .npz (question_ids, H)")
    p.add_argument("--labels", default=None,
                   help="reuse labels from an earlier --live run of this entry (no calls)")
    p.add_argument("--out", default=None, help="the new head (default: <head>.plus.npz)")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--live", action="store_true",
                   help="[PAID] call the model; without it nothing is called (dry run)")
    p.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD,
                   help="--live: the hard spend ceiling in USD (default 2)")
    p.add_argument("--allow-code", action="store_true",
                   help="draw code questions too (needs the code sandbox to grade them)")
    return p


def main(argv=None, *, call=None, embed=None, pool=None, grade=None, key_reader=read_key,
         log=print) -> int:
    """Run the steps (module docstring). `call`, `embed`, `pool`, `grade` and `key_reader`
    replace the network, the backbone, the pool loader, the grader and the key file (tests)."""
    args = build_parser().parse_args(argv)
    try:
        return _run(args, call=call, embed=embed, pool=pool, grade=grade, key_reader=key_reader,
                    log=log)
    except Refused as e:
        log(f"REFUSED: {e}")
        return 2


def _run(args, *, call, embed, pool, grade, key_reader, log) -> int:
    from fugal_subnet.head_eval import HEAD_MAX_ROWS_V4

    if args.sample < 1:
        raise Refused("--sample must be at least 1")
    if args.max_usd <= 0:
        raise Refused("--max-usd must be positive")
    data = Path(args.head).read_bytes()
    arrays, head = load_head(data)
    fmt = 1 if getattr(head, "mlp", None) is None else 2
    reasoning = parse_reasoning(args.reasoning)
    entry = args.entry or entry_id_of(args.model, reasoning)
    hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]
    request = build_request(args.model, hosts, reasoning, args.max_tokens)
    if entry in head.models:
        raise Refused(f"the head already has a row for {entry}")
    if len(head.models) >= HEAD_MAX_ROWS_V4:
        raise Refused(f"the head has {len(head.models)} rows, the most a head may carry")

    emb = load_embeddings(args.embeddings)
    if pool is None:
        from fugal_subnet.benchmarks.loader import load_pool
        pool = load_pool(5)
    exclude_code = not args.allow_code
    sample = draw_sample(pool, args.sample, sample_key(entry, args.seed),
                         covered=None if emb is None else emb.row, exclude_code=exclude_code)
    if not sample:
        raise Refused("no question could be drawn")
    est = estimate(sample, request, args.price_in, args.price_out, args.expect_out)
    head_sha = hashlib.sha256(data).hexdigest()
    log(f"add_model_row: {entry} -> head {head_sha[:16]} (format {fmt}, {len(head.models)} rows)")
    log(f"  request: {json.dumps(request, sort_keys=True)}")
    log(f"  sample: {len(sample)} questions of the v5.1 pool on the exam's mix"
        + (" (code questions left out: --allow-code to include them)" if exclude_code else ""))
    if est["priced"]:
        log(f"  estimate: ~{est['prompt_tokens']:,} prompt tokens; expected "
            f"~${est['expected_usd']:.2f} at {args.expect_out} completion tokens a call; "
            f"worst case ${est['worst_usd']:.2f} (every call at its full answer budget)")
    else:
        log("  estimate: unpriced (pass --price-in/--price-out, USD per million tokens, from "
            "the model's OpenRouter page)")
    cap = "HEAD_ROW_NORM_CAP_LINEAR" if fmt == 1 else "HEAD_ROW_NORM_CAP_HIDDEN"
    log(f"  fit: one {'logistic row on the embeddings' if fmt == 1 else 'W2 row on the frozen hidden layer'}, "
        f"within {cap}; every other row unchanged")

    if args.labels:
        labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
        if labels.get("entry") != entry or labels.get("request") != request:
            raise Refused(f"{args.labels} holds labels of another entry or request")
        got = [(str(q), float(y)) for q, y in labels["labels"]]
        spent = 0.0
    elif not args.live:
        log(f"DRY RUN: nothing called. Add --live [PAID, ceiling --max-usd "
            f"${args.max_usd:.2f}] to make the calls, fit the row and write the head.")
        return 0
    else:
        if args.price_in is None or args.price_out is None:
            raise Refused("--live needs --price-in and --price-out: the spend ceiling is "
                          "enforced on each call's worst case before it starts")
        key = key_reader()
        log(f"  LIVE [PAID]: up to {len(sample)} calls, ceiling ${args.max_usd:.2f}")

        def do_call(req, q):
            return call(req, q) if call is not None else openrouter_call(req, q, key)
        t0 = time.time()
        replies, spent = collect(sample, request, do_call, price_in=args.price_in,
                                 price_out=args.price_out, max_usd=args.max_usd,
                                 concurrency=args.concurrency, log=log)
        log(f"  calls took {time.time() - t0:.0f}s")
        got = grade_all(replies, grade=grade, log=log)
        out_labels = Path(args.out or _default_out(args.head)).with_suffix(".labels.json")
        out_labels.write_text(json.dumps({"entry": entry, "request": request, "head": head_sha,
                                          "spent_usd": spent, "labels": got}, indent=0))
        log(f"  labels written to {out_labels} (reuse with --labels)")
    if len(got) < MIN_LABELS:
        raise Refused(f"{len(got)} graded labels; at least {MIN_LABELS} are needed to fit a row")

    qids = [q for q, _ in got]
    y = np.array([v for _, v in got], dtype=np.float64)
    if emb is not None:
        H = emb.aligned(qids)
    else:
        by_id = {str(q["question_id"]): q for q in pool}
        H = (embed or backbone_embed)([by_id[q]["route_text"] for q in qids])
    X = features(head, H)
    from fugal_subnet import head_v2
    capv = float(head_v2.ROW_NORM_CAP_LINEAR if fmt == 1 else head_v2.ROW_NORM_CAP_HIDDEN)
    w, b, rep = fit_row(X, y, capv, seed=args.seed)
    note = {"entry": entry, "request": request, "labels": len(got), "spent_usd": round(spent, 6),
            "source_head": head_sha, "fit": rep}
    new = append_row(arrays, head, entry, w, b, note)
    raw = head_bytes(new)
    _, check = load_head(raw)                      # as validators read it
    if check.models[-1] != entry or len(check.models) != len(head.models) + 1:
        raise Refused("the written head does not carry the new row last")
    out = Path(args.out or _default_out(args.head))
    out.write_bytes(raw)
    log(f"  row: |w| {float(np.linalg.norm(w)):.3f} (cap {capv:g}), b {b:+.3f}, base rate "
        f"{rep['base_rate']:.3f}, step {rep['step']} ({rep['train']} train, "
        f"{rep['held_out']} held out)")
    log(f"WROTE {out} sha256 {hashlib.sha256(raw).hexdigest()} ({len(check.models)} rows, "
        f"format {fmt}); it loads as validators read it")
    return 0


def _default_out(head_path: str) -> str:
    p = str(head_path)
    return (p[:-4] if p.endswith(".npz") else p) + ".plus.npz"


if __name__ == "__main__":
    sys.exit(main())
