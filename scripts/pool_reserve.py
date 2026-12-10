#!/usr/bin/env python3
"""How long each exam stratum lasts: the published-question reserve of a v5 pool, from public data.

Reads only public inputs: a v5 pool file (a local .json.gz, or the pinned stored pool's public URL)
and the public reveals of netuid 70 (gs://fugal-reveals/70/e000NNNNN/reveal.json, listed with
the GCS JSON API). For every reveal it keeps only what the reserve needs (memo_v4.published_ids:
the questions the reveal publishes an outcome on; the questions of the exam spec it publishes;
the epoch), caches that compact record per epoch, and discards the reveal. Nothing is held for
more than one reveal at a time.

Per dataset (metadata.ra_dataset) and per RouterArena family (metadata.family, else the
dataset), it reports: questions in the pool, in its exam part (arena_sets.partition), exam-part
questions already published or held by a published spec, those remaining, the measured draw
(spec questions of the last --window reveals, per epoch), the draw the exam rule gives at that
size (exam_v5.draw_exam's quota: n x w / W over strata that still have questions), and the
days until empty at --epochs-per-day.

    python scripts/pool_reserve.py --pool pool_v5_stored.json.gz --v52-view \
        --cache-dir /tmp/reveals --out-json reserve.json --out-md reserve.md
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import sys
import tempfile
import urllib.parse
import urllib.request
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fugal_subnet import memo_v4  # noqa: E402
from fugal_subnet.benchmarks import arena_sets  # noqa: E402

BUCKET = "fugal-reveals"
NETUID = 70
BLOCKS_PER_EPOCH = 360
CACHE_FORMAT = 1


def _get(url: str, timeout: int = 60) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:     # public GCS, no credentials
        return r.read()


def list_reveals(prefix: str = f"{NETUID}/e000") -> list[str]:
    """Object names of every reveal.json under `prefix`, oldest epoch first."""
    names, token = [], None
    while True:
        q = {"prefix": prefix, "fields": "nextPageToken,items(name)", "maxResults": "1000"}
        if token:
            q["pageToken"] = token
        d = json.loads(_get(f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?"
                            + urllib.parse.urlencode(q)))
        names += [i["name"] for i in d.get("items", []) if i["name"].endswith("/reveal.json")]
        token = d.get("nextPageToken")
        if not token:
            return sorted(names)


def compact(reveal: dict) -> dict:
    """What the reserve needs from one reveal."""
    spec_ids: list[str] = []
    s = reveal.get("exam_spec_v5")
    if isinstance(s, dict) and s.get("spec"):
        spec = json.loads(s["spec"]) if isinstance(s["spec"], str) else s["spec"]
        spec_ids = sorted(str(q) for q in (spec.get("questions") or []))
    return {"format": CACHE_FORMAT, "epoch": memo_v4.epoch_index(reveal["epoch_id"]),
            "published": sorted(memo_v4.published_ids(reveal)), "spec_epoch":
            (int(s["epoch"]) if isinstance(s, dict) and "epoch" in s else None),
            "spec": spec_ids}


def load_compact(name: str, cache_dir: str) -> dict:
    path = os.path.join(cache_dir, name.replace("/", "_") + ".compact.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
        if rec.get("format") == CACHE_FORMAT:
            return rec
    raw = _get(f"https://storage.googleapis.com/{BUCKET}/{name}")
    rec = compact(json.loads(raw))
    del raw
    fd, tmp = tempfile.mkstemp(dir=cache_dir)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(rec, f, separators=(",", ":"))
    os.replace(tmp, path)
    return rec


def load_pool(path: str, v52_view: bool) -> list[dict]:
    if path.startswith("http"):
        data = _get(path, timeout=600)
        pool = json.loads(gzip.decompress(data))
    else:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            pool = json.load(f)
    pool = pool["pool"] if isinstance(pool, dict) else pool
    return arena_sets.view_v5_2(pool) if v52_view else pool


def family_of(item: dict) -> str:
    meta = item.get("metadata") or {}
    return str(meta.get("family") or meta.get("ra_dataset", ""))


def quota_per_epoch(n: float, weights: dict[str, int], live: set[str]) -> dict[str, float]:
    """draw_exam's expected quota at n candidates: n x w / W over the live strata."""
    total = sum(w for k, w in weights.items() if k in live and w > 0)
    return {k: (n * w / total if k in live and total else 0.0) for k, w in weights.items()}


def reserve(pool: list[dict], records: list[dict], weights: dict[str, int], *, window: int,
            epochs_per_day: int, key=arena_sets.dataset_key, excluded: frozenset = frozenset()):
    """The reserve table, per stratum `key(item)`."""
    in_pool = {q["question_id"]: key(q) for q in pool if q["question_id"] not in excluded}
    exam_ids = {q for q in in_pool if not arena_sets.in_coverage(q)}
    used: set[str] = set()
    for r in records:
        used.update(r["published"])
        used.update(r["spec"])
    n_pool, n_exam, n_used = Counter(), Counter(), Counter()
    for q, k in in_pool.items():
        n_pool[k] += 1
        if q in exam_ids:
            n_exam[k] += 1
            if q in used:
                n_used[k] += 1
    recent = [r for r in records if r["spec"]][-window:]
    drawn = Counter()
    for r in recent:
        for q in r["spec"]:
            drawn[in_pool.get(q, "(not in this pool)")] += 1
    s_mean = (sum(len(r["spec"]) for r in recent) / len(recent)) if recent else 0.0
    remaining = {k: n_exam[k] - n_used[k] for k in n_exam}
    live = {k for k, v in remaining.items() if v > 0}
    rule = quota_per_epoch(s_mean, weights, live)
    rows = {}
    for k in sorted(set(weights) | set(n_pool)):
        per_epoch = rule.get(k, 0.0)
        per_day = per_epoch * epochs_per_day
        rem = remaining.get(k, 0)
        rows[k] = {"weight_ppm": int(weights.get(k, 0)), "pool": n_pool[k], "exam_part": n_exam[k],
                   "used": n_used[k], "remaining": rem,
                   "measured_per_epoch": round(drawn[k] / len(recent), 2) if recent else 0.0,
                   "rule_per_epoch": round(per_epoch, 2),
                   "days_left": (round(rem / per_day, 1) if per_day > 0 else None)}
    return {"spec_mean": round(s_mean, 2), "window": len(recent), "rows": rows,
            "not_in_pool_drawn": drawn.get("(not in this pool)", 0)}


def to_md(res: dict, head: str) -> str:
    out = [head, "", f"Mean spec size over the last {res['window']} reveals with a spec: "
           f"**{res['spec_mean']}** questions per epoch.", "",
           "| Stratum | RA weight ppm | Pool | Exam part | Used | Remaining | Drawn/epoch "
           "(measured) | Drawn/epoch (rule, all live) | Days left |", "|---|---|---|---|---|---|---|---|---|"]
    for k, r in res["rows"].items():
        days = "-" if r["days_left"] is None else f"{r['days_left']}"
        out.append(f"| {k} | {r['weight_ppm']} | {r['pool']} | {r['exam_part']} | {r['used']} | "
                   f"{r['remaining']} | {r['measured_per_epoch']} | {r['rule_per_epoch']} | {days} |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pool", required=True, help="v5 pool .json.gz (path or public URL)")
    ap.add_argument("--v52-view", action="store_true",
                    help="--pool is the stored pool: take its v5.2 view (the live pool)")
    ap.add_argument("--manifest", default=None,
                    help="Pool manifest whose weights_ppm (and excluded ids) to use; "
                         "default pool_manifest_v5_2.json")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--window", type=int, default=20, help="Reveals the draw is measured over")
    ap.add_argument("--epochs-per-day", type=int, default=20)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    names = list_reveals()
    records = []
    for i, name in enumerate(names):
        records.append(load_compact(name, args.cache_dir))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(names)} reveals", file=sys.stderr)
    records.sort(key=lambda r: r["epoch"])

    if args.manifest:
        with open(args.manifest, encoding="utf-8") as f:
            man = json.load(f)
    else:
        man = arena_sets.manifest_v5_2()
    excluded = frozenset(man.get("excluded_from_v5_4") or ())
    pool = load_pool(args.pool, args.v52_view)
    newest = records[-1]["epoch"]
    when = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = {"read_at_utc": when, "reveals": len(records), "first_epoch": records[0]["epoch"],
           "newest_epoch": newest, "newest_boundary_block": newest * BLOCKS_PER_EPOCH,
           "epochs_per_day": args.epochs_per_day, "pool_questions": len(pool)}
    out["by_dataset"] = reserve(pool, records, {k: int(v) for k, v in man["weights_ppm"].items()},
                                window=args.window, epochs_per_day=args.epochs_per_day,
                                excluded=excluded)
    fam_w = man.get("family_weights_ppm") or man["weights_ppm"]
    out["by_family"] = reserve(pool, records, {k: int(v) for k, v in fam_w.items()},
                               window=args.window, epochs_per_day=args.epochs_per_day,
                               key=family_of, excluded=excluded)
    del pool
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    if args.out_md:
        head = (f"# Exam reserve, read {when} (reveals e{records[0]['epoch']:08d}.."
                f"e{newest:08d}, boundary block {newest * BLOCKS_PER_EPOCH:,}; "
                f"{len(records)} reveals; pool {out['pool_questions']:,} questions)")
        with open(args.out_md, "w", encoding="utf-8") as f:
            f.write(to_md(out["by_family"], head + "\n\n## By RouterArena family"))
            f.write("\n" + to_md(out["by_dataset"], "## By dataset (metadata.ra_dataset)"))
    print(f"wrote {args.out_json}; spec mean {out['by_dataset']['spec_mean']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
