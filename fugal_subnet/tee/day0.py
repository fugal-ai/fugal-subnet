"""Protocol v6 day-0 labels (design D31): labels for entries the public dataset lacks, made
by the TD, chosen by hash.

The miner names at most MAX_ENTRIES entries and a count (at most MAX_COUNT); nothing else.
For each named entry the TD draws `count` questions of the public D28 dataset by

    seed     = sha256("fugal-day0-v6" || d28_sha256 || entry_id)
    key(qid) = sha256(seed || qid)          the `count` smallest keys are drawn

(d28_sha256 and qid as their 32 raw bytes, entry_id as UTF-8), calls them through its
normal metered path (harness_v6, gateway first) and grades them by code (graders_v6). The
miner chooses no question and writes no text: the draw is a function of public values, and
each question row is checked against its qid before it is sent.

The labels are written in the D28 row format with origin "day0" (day0_jsonl) and become
one of train.py's inputs (tee/trainer.py); their sha256 is bound in the recipe quote.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from fugal_subnet.tee import harness_v6
from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import items as I

MAX_ENTRIES = K.DAY0_MAX_ENTRIES
MAX_COUNT = K.DAY0_MAX_COUNT
DOMAIN = b"fugal-day0-v6"
ORIGIN = "day0"


class Day0Refused(ValueError):
    """A day-0 request outside its rule."""


@dataclass(frozen=True)
class Day0Request:
    entries: tuple[str, ...]
    count: int                 # questions drawn per named entry

    def doc(self) -> dict:
        return {"entries": list(self.entries), "count": self.count}


def parse_request(text: str) -> Day0Request:
    """A day-0 request from its JSON text {"entries": [entry ids], "count": n}: 1 to
    MAX_ENTRIES distinct v6 entry ids and 1 <= n <= MAX_COUNT, nothing else."""
    try:
        doc = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        raise Day0Refused("a day-0 request is JSON") from None
    if not isinstance(doc, dict) or set(doc) != {"entries", "count"}:
        raise Day0Refused('a day-0 request is exactly {"entries": [...], "count": n}')
    entries, count = doc["entries"], doc["count"]
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_ENTRIES:
        raise Day0Refused(f"a day-0 request names 1 to {MAX_ENTRIES} entries")
    for e in entries:
        try:
            harness_v6.parse_entry(e)
        except ValueError:
            raise Day0Refused("a day-0 entry is <lab>/<model>@<effort>") from None
    if len(set(entries)) != len(entries):
        raise Day0Refused("a day-0 request names each entry once")
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= MAX_COUNT:
        raise Day0Refused(f"a day-0 count is 1 to {MAX_COUNT}")
    return Day0Request(tuple(entries), count)


def _raw32(hex64: str, what: str) -> bytes:
    if not isinstance(hex64, str) or len(hex64) != 64:
        raise ValueError(f"{what} is 64 hex characters")
    b = bytes.fromhex(hex64)
    if b.hex() != hex64:
        raise ValueError(f"{what} is lowercase hex")
    return b


def entry_seed(d28_sha256: str, entry_id: str) -> bytes:
    return hashlib.sha256(DOMAIN + _raw32(d28_sha256, "d28_sha256")
                          + entry_id.encode("utf-8")).digest()


def draw(d28_sha256: str, entry_id: str, qids, count: int) -> list[str]:
    """The `count` qids of the dataset (all of them when it has fewer) with the smallest
    sha256(seed || qid), in that order. Depends only on the dataset's hash, the entry and
    the dataset's qid set."""
    seed = entry_seed(d28_sha256, entry_id)
    pool = sorted(set(qids))
    keyed = sorted((hashlib.sha256(seed + _raw32(q, "qid")).digest(), q) for q in pool)
    return [q for _, q in keyed[:count]]


def plan(request: Day0Request, d28_sha256: str, qids) -> list[tuple[str, str]]:
    """Every (qid, entry) cell the request labels, entry by entry in the request's order."""
    pool = sorted(set(qids))
    return [(q, e) for e in request.entries for q in draw(d28_sha256, e, pool, request.count)]


def label(request: Day0Request, d28_sha256: str, qids, rows_by_qid: dict, proxy, prices: dict,
          *, batch_of: dict | None = None,
          run_cells=harness_v6.run_cells) -> list[dict]:
    """Label the drawn cells through the metered path and return the D28-format rows
    (failed calls give no row). Every drawn qid needs its question row in `rows_by_qid`,
    and each row must hash to its qid (harness_v6.check_question); otherwise Day0Refused
    before any call."""
    cells = plan(request, d28_sha256, qids)
    items = []
    for q, e in cells:
        row = rows_by_qid.get(q)
        if row is None:
            raise Day0Refused("a drawn question has no released row")
        try:
            harness_v6.check_question(row)
        except harness_v6.QuestionRefused:
            raise Day0Refused("a released row does not hash to its qid") from None
        if row["qid"] != q:
            raise Day0Refused("a released row is filed under another qid")
        items.append((row, e))
    results = run_cells(proxy, items, 0, prices)
    out = []
    for (row, _), r in zip(items, results):
        if r.failed:
            continue
        out.append({
            "qid": r.qid, "family": row["family"], "source": row["source"], "entry": r.entry,
            "y": r.y, "cost_nd": I.cost_nd_of_pd(r.cost_pd),
            "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
            "origin": ORIGIN, "batch_id": (batch_of or {}).get(r.qid, ""), "epoch": None,
        })
    return out


def day0_jsonl(rows: list[dict]) -> bytes:
    """The labels as train.py reads them: one canonical JSON row per line, in plan order."""
    return b"".join(harness_v6.canonical_json(r).encode("utf-8") + b"\n" for r in rows)
