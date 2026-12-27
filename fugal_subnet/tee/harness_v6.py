"""Protocol v6 model calls inside the TD: messages and tools in, the canonical answer out.

For each (question, entry) cell the TD must label, this module:

1. sends the question's own `messages` and `tools` (schema section 1, multi-turn and tool
   turns as they are) to the entry through the MeteringProxy, with the answer cap
   ANSWER_CAP and the entry's reasoning effort;
2. reads the reply's first message as the canonical answer {content, tool_calls}
   (graders_v6.canonical_answer: a tool-only reply is an answer, not "");
3. grades it with graders_v6 (deterministic code, the sandbox for code kinds) as soon as it
   arrives, in a worker process with a time limit per cell (tee/grade_worker.py), all by one
   grading deadline per run: a cell that gets no grade in time is a failed cell (no vote), so
   no single answer can hold back the rest of the epoch's proof;
4. reports the cell: label, attested tokens and cost at the epoch's list prices (integer
   picodollars) of the one metered completion whose answer was graded (a billed completion
   that carried no answer, and an upstream that failed before the answer, are not part of
   the vote), which fixed upstream answered, and sha256 of the canonical answer, which the
   proof carries so an answer can be checked against its label.

The proxy for v6 is started with failover on (runtime.fetch_with_failover, design D13):
the gateway first under the miner's gateway key, OpenRouter on any non-2xx or timeout. One
proxy serves one run of cells (`run_epoch_cells`): it is priced on that epoch's menu, so an
entry admitted this epoch is priced like every other, and its gateway breaker and call
records start empty. Nothing here changes the harness of earlier protocols (tee/harness.py).
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from fugal_subnet import graders_v6
from fugal_subnet.tee import grade_worker
from fugal_subnet.tee import harness as _v5_harness
from fugal_subnet.tee.runtime import (
    V6_CALL_DEADLINE_S,
    MeteringProxy,
    TEERuntime,
    reply_has_choices,
)
from fugal_subnet.v6 import batch as B
from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import menu as M

logger = logging.getLogger(__name__)

# The answer cap (D7 / D24) and the efforts (D27) are the v6 constants'.
ANSWER_CAP = K.ANSWER_CAP
EFFORTS = K.EFFORTS
# The harness waits this much longer than the proxy's deadline, so the proxy's own
# failure reaches it first (as config.HARNESS_WAIT_MARGIN_S for earlier protocols).
WAIT_MARGIN_S = 30.0
# Calls in flight at once.
CONCURRENCY = 40
# Day-0 labelling (D31) runs beside the epoch's exam calls under the same keys, so it keeps
# fewer calls in flight.
DAY0_CONCURRENCY = 8
PICO = 10**12
# Grading. Each cell is graded in a worker process (tee/grade_worker.py) within this many
# seconds: GRADE_CELL_S for the kinds that read the answer only, GRADE_CODE_CELL_S for the
# kinds that run it in the sandbox (whose own wall bound, graders_code.QUESTION_WALL_SECS, is
# shorter). Every grade of one run also ends by its grading deadline, GRADE_TAIL_S after the
# latest a call can end. A cell with no grade by then is a failed cell: no vote.
GRADE_CELL_S = 10.0
GRADE_CODE_CELL_S = 120.0
GRADE_TAIL_S = 120.0
GRADE_WORKERS = 4

ROLES = B.ROLES


class QuestionRefused(ValueError):
    """A question row that does not have the v6 shape, or whose qid is not its hash."""


# ---------- entries ----------

def parse_entry(entry_id: str) -> tuple[str, str]:
    """(model, effort) of a v6 entry id (v6/menu.split_id: the one grammar the menu admits);
    ValueError otherwise."""
    try:
        return M.split_id(entry_id)
    except ValueError:
        raise ValueError(f"not a v6 entry id: {entry_id!r:.120}") from None


# ---------- questions ----------

def canonical_json(obj) -> str:
    """The schema's canonical form (sort_keys, compact separators, UTF-8 as is)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def qid_of(row: dict) -> str:
    """sha256 of the canonical row without `qid` and `in_tokens` (schema section 1)."""
    body = {k: v for k, v in row.items() if k not in ("qid", "in_tokens")}
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()


def check_question(row) -> dict:
    """The row, when it has the v6 question shape (v6/batch.check_row: the one row grammar a
    batch admits) and its qid is its own hash; else QuestionRefused. A row whose text was
    changed after the batch committed to it fails the qid check, wherever it came from."""
    try:
        B.check_row(row)
    except B.BatchRefused as e:
        raise QuestionRefused(str(e)) from None
    return row


def request_body(question: dict, entry_id: str) -> dict:
    """The chat-completions body for one cell: the entry's model and effort, the question's
    messages and tools exactly as the batch holds them, and the answer cap. No grader data
    and no other field of the row is sent."""
    model, effort = parse_entry(entry_id)
    body = {
        "model": model,
        "messages": question["messages"],
        "max_tokens": ANSWER_CAP,
        "reasoning": M.reasoning_param(effort),
    }
    if question["tools"]:
        body["tools"] = question["tools"]
    return body


# ---------- prices ----------

@dataclass(frozen=True)
class Price:
    """An entry's list prices, integer picodollars per token (the menu's units)."""
    price_in: int
    price_out: int

    def __post_init__(self):
        for v in (self.price_in, self.price_out):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError("a price is a non-negative integer of picodollars per token")

    def cost_pd(self, prompt_tokens: int, completion_tokens: int) -> int:
        return prompt_tokens * self.price_in + completion_tokens * self.price_out


def _proxy_prices(prices: dict) -> dict:
    """The proxy's float table (dollars per token), for its own log fields only; a v6 cell's
    cost is the integer Price.cost_pd."""
    return {e: (p.price_in / PICO, p.price_out / PICO) for e, p in prices.items()}


def start_proxy(openrouter_key: str, gateway_key: str, prices: dict,
                port: int = 0) -> tuple[TEERuntime, MeteringProxy]:
    """A MeteringProxy with v6 failover on, priced on the epoch's entries. The caller tears
    it down (TEERuntime.teardown); `run_epoch_cells` does both."""
    runtime = TEERuntime(mock=False)
    proxy = runtime.setup(api_key=openrouter_key, proxy_port=port,
                          prices=_proxy_prices(prices), failover=True, gateway_key=gateway_key)
    return runtime, proxy


def run_epoch_cells(items, epoch_id: int, prices: dict, *, openrouter_key: str,
                    gateway_key: str, concurrency: int = CONCURRENCY,
                    answers: dict | None = None) -> list[CellResult]:
    """`run_cells` on a proxy of its own: started for these cells, priced on this epoch's
    `prices`, torn down when they are done (whatever happens). So every entry of the epoch's
    menu is priced, a newly admitted one included, the gateway breaker starts closed, and the
    call records hold this run's calls only."""
    runtime, proxy = start_proxy(openrouter_key, gateway_key, prices)
    try:
        return run_cells(proxy, items, epoch_id, prices, concurrency=concurrency,
                         answers=answers)
    finally:
        runtime.teardown()


# ---------- calls ----------

def call_entry(proxy: MeteringProxy, entry_id: str, question: dict, request_id: str,
               deadline_s: int | None = None):
    """One cell's call through the proxy. Returns (the decoded reply, sha256 hex of the
    reply's bytes) when it carries `choices`, else None (no reply to grade: the call
    failed). The proxy records that sha256 as the metered completion's response_hash."""
    from urllib.request import Request

    payload = json.dumps(request_body(question, entry_id)).encode()
    headers = {"Content-Type": "application/json", "X-Fugal-Request": request_id,
               "X-Fugal-Entry": entry_id}
    wait_s = V6_CALL_DEADLINE_S + WAIT_MARGIN_S
    if deadline_s is not None and 0 < int(deadline_s) < V6_CALL_DEADLINE_S:
        headers["X-Fugal-Deadline"] = str(int(deadline_s))
        wait_s = int(deadline_s) + WAIT_MARGIN_S
    req = Request(f"http://127.0.0.1:{proxy.port}/chat/completions", data=payload,
                  headers=headers, method="POST")
    reconnected = False
    while True:
        try:
            with _v5_harness.urlopen(req, timeout=wait_s) as resp:
                raw = resp.read()
            data = json.loads(raw)
            break
        except Exception as e:
            # One reconnect, only when not a byte of a reply arrived (the proxy did not
            # serve that connection, so asking again cannot bill the cell twice).
            if not reconnected and _v5_harness._proxy_never_answered(e):
                reconnected = True
                time.sleep(_v5_harness.PROXY_RECONNECT_WAIT_S)
                continue
            logger.warning("v6 call for %s failed (%s)", entry_id, type(e).__name__)
            return None
    return (data, hashlib.sha256(raw).hexdigest()) if reply_has_choices(data) else None


def graded_record(records, request_id: str, reply_sha256: str):
    """The metered record of the completion whose answer is graded: the one under this
    request id whose response_hash is the reply's sha256 (the last such, should a reply
    repeat). None when there is none."""
    mine = [r for r in records if r.request_id == request_id and r.response_hash == reply_sha256]
    return mine[-1] if mine else None


@dataclass(frozen=True)
class CellResult:
    """One labelled cell as the TD attests it."""
    qid: str
    entry: str
    failed: bool               # no reply to grade: no vote
    y: int                     # 0 or 1 (0 when failed)
    answer_sha256: str         # sha256 of the canonical answer; "" when failed
    prompt_tokens: int         # of the graded completion only; 0 when failed
    completion_tokens: int
    cost_pd: int               # those tokens x the entry's list prices, picodollars
    upstream: str              # "gateway", "openrouter", or "" when failed
    latency_ms: int

    def record(self) -> dict:
        return asdict(self)


def results_sha256(results) -> str:
    """sha256 over the cells' canonical records, one line each, in order."""
    h = hashlib.sha256()
    for r in results:
        h.update(canonical_json(r.record()).encode("utf-8") + b"\n")
    return h.hexdigest()


def _needs_sandbox(items) -> bool:
    return any(graders_v6.kind_runs_code(q["grader"]) for q, _ in items)


def _grade_limit(grader) -> float:
    return GRADE_CODE_CELL_S if graders_v6.kind_runs_code(grader) else GRADE_CELL_S


def run_cells(proxy: MeteringProxy, items, epoch_id: int, prices: dict, *,
              concurrency: int = CONCURRENCY, answers: dict | None = None,
              grade_by: float | None = None, grade_workers: int = GRADE_WORKERS
              ) -> list[CellResult]:
    """Call, grade and cost every (question, entry) cell, `concurrency` at a time, and
    return the results in the order given (never completion order).

    A cell whose question fails check_question, or whose entry is not an entry id or has no
    price this epoch, is not called: it is a failed cell (no vote), and every other cell is
    called as usual. A set with any code-grading question needs the code sandbox's self-test
    to have passed on this machine (CodeSandboxUnavailable otherwise), as in earlier
    protocols. `answers`, when given, receives {request id: canonical answer}.

    A call that returns an answer whose completion the proxy did not meter is a failed
    cell: a vote's cost is always the metered record of the graded answer.

    Each answer is graded as soon as it arrives, in a worker process (tee/grade_worker.py),
    within GRADE_CELL_S (GRADE_CODE_CELL_S for code kinds) and by `grade_by`
    (time.monotonic(); default: GRADE_TAIL_S after the latest a call can end). A cell with no
    grade by then is a failed cell (no vote).
    """
    items = list(items)
    if not items:
        return []
    started = time.monotonic()
    if grade_by is None:
        grade_by = started + V6_CALL_DEADLINE_S + WAIT_MARGIN_S + GRADE_TAIL_S
    # The proxy prices every entry of this epoch (an entry admitted after the proxy started
    # included): its float table is for log fields only, the vote's cost is Price.cost_pd.
    with proxy._lock:
        proxy.prices = {**proxy.prices, **_proxy_prices(prices)}
    ok = []
    for q, e in items:
        try:
            check_question(q)
            parse_entry(e)
            good = e in prices
        except (QuestionRefused, ValueError):
            good = False
        if not good:
            logger.warning("v6: a cell for %.80r is not asked (refused row or entry)", e)
        ok.append(good)
    if _needs_sandbox([it for it, g in zip(items, ok) if g]):
        _v5_harness.require_code_sandbox()
        # Answer code runs under a grading worker, a child of this process: this process is
        # made non-dumpable first, as it was when it graded code itself (graders_code).
        from fugal_subnet import graders_code
        graders_code._harden_parent()
    lock = threading.Lock()
    failed_cell = lambda q, e, latency_ms=0: CellResult(  # noqa: E731
        qid=str(q.get("qid", "") if isinstance(q, dict) else ""), entry=str(e), failed=True,
        y=0, answer_sha256="", prompt_tokens=0, completion_tokens=0, cost_pd=0, upstream="",
        latency_ms=latency_ms)

    def one(item, pool: grade_worker.GraderPool) -> CellResult:
        (q, e), good = item
        if not good:
            return failed_cell(q, e)
        rid = f"{epoch_id}:{q['qid']}:{e}"
        t0 = time.monotonic()
        got = call_entry(proxy, e, q, rid)
        latency_ms = int(round((time.monotonic() - t0) * 1000))
        if got is None:
            return failed_cell(q, e, latency_ms)
        data, reply_sha = got
        answer = graders_v6.answer_of_reply(data)
        if answers is not None:
            with lock:
                answers[rid] = answer
        rec = graded_record(proxy.records, rid, reply_sha)
        if rec is None:
            logger.warning("v6 call for %s returned an answer the proxy did not meter; "
                           "recorded as failed", e)
            return failed_cell(q, e, latency_ms)
        y = pool.grade(q["grader"], answer, True, _grade_limit(q["grader"]), deadline=grade_by)
        if y is None:
            logger.warning("v6: the answer of %s for %s got no grade in time; recorded as "
                           "failed", e, q["qid"][:16])
            return failed_cell(q, e, latency_ms)
        pt = int(rec.prompt_tokens or 0)
        ct = int(rec.completion_tokens or 0)
        return CellResult(
            qid=q["qid"], entry=e, failed=False, y=int(y),
            answer_sha256=graders_v6.answer_sha256(answer), prompt_tokens=pt,
            completion_tokens=ct, cost_pd=prices[e].cost_pd(pt, ct), upstream=rec.upstream,
            latency_ms=latency_ms)

    with grade_worker.GraderPool(grade_workers) as pool, \
            ThreadPoolExecutor(max_workers=max(1, concurrency)) as ex:
        return list(ex.map(lambda it: one(it, pool), zip(items, ok)))
