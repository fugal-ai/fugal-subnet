#!/usr/bin/env python3
"""Check a built v5.4 pool (scripts/build_pool_v5_4.py) against its manifest and the rules.

Checks: counts and ids; every v5.2 item present and byte-identical by id; RouterArena overlap
(exact, 12-word shingle across all RouterArena datasets, letters-only) over EVERY row, base
and new, reported; every row valid for the grader (gold parses for its metric, an exact-answer
reply grades full marks, multiple choice remixes); and a dry draw: --epochs simulated epochs
of the real exam rule (v5_epoch.reserve, v5_epoch.exam_size, exam_v5.draw_exam_v54; the spec is
the first --spec candidates of the draw, as exam_v5.build_spec takes a prefix) from the
published set of the public reveals (scripts/pool_reserve.py's cache), with the family mix it
produces next to RouterArena's.

    python scripts/check_pool_v5_4.py --added pool_v5_4_added.json.gz --v52-pool pool_v5_stored.json.gz \
        --reveals-cache /tmp/reveals --out-json check.json --out-md check.md
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from build_pool_v5_4 import (  # noqa: E402
    CODE_COPY_SHARE,
    MANIFEST_V5_4,
    PKG,
    ExclusionV54,
    ra_rows_full,
)

from fugal_subnet import exam_v5, graders_arena, v5_epoch  # noqa: E402
from fugal_subnet.benchmarks import arena_sets as A  # noqa: E402
from fugal_subnet.benchmarks import loader  # noqa: E402


def family(q):
    m = q["metadata"]
    return m.get("family") or m["ra_dataset"]


def source(q):
    return A.source_of(q)


def _reply_for(q) -> str:
    return "\\boxed{" + (graders_arena._gold_letter(q["gold"])
                         if graders_arena.METRIC_BY_DATASET[q["metadata"]["ra_dataset"]]
                         == graders_arena.MCQ else str(q["gold"])) + "}"


def validate_item(q) -> str | None:
    """None when the item is valid for the exam, else the reason."""
    try:
        for k in ("question_id", "prompt", "route_text", "gold", "grader_id", "benchmark", "metadata"):
            if k not in q:
                return f"missing {k}"
        m = q["metadata"]
        key = m["ra_dataset"]
        if q["grader_id"] != "arena" or q["benchmark"] != f"arena_{key}":
            return "grader/benchmark"
        if key not in graders_arena.METRIC_BY_DATASET:
            return f"unknown dataset {key}"
        if "family" in m and m["family"] != key:
            return "family != ra_dataset"
        if m.get("wording") != A.WORDING_V5_2:
            return "wording"
        if not q["prompt"].strip() or not q["route_text"].strip():
            return "empty prompt/route_text"
        metric = graders_arena.METRIC_BY_DATASET[key]
        if metric == graders_arena.MCQ:
            mc = m.get("mc")
            if A.remixable(q):
                n = len(mc["options"])
                if not 0 <= A._gold_index(key, q["gold"]) < n:
                    return "gold out of range"
                row = A.stored_row(q)
                if A.route_text(row) != q["route_text"] or A.format_prompt(row, A.ERA_V5_2) != q["prompt"]:
                    return "prompt/route_text not its row's"
                perm = A.remix_perm(b"check", q["question_id"], n)
                r = A.remix_item(q, perm)
                if graders_arena.grade(r, _reply_for(r)) != graders_arena.Y_SCALE:
                    return "remixed exact reply does not grade full marks"
        if metric != graders_arena.CODE:
            units = graders_arena.grade(q, _reply_for(q))
            # METEOR gives an exact reply less than full marks (its fragmentation penalty)
            if units == 0 or (metric != graders_arena.METEOR and units != graders_arena.Y_SCALE):
                return f"exact reply grades {units}"
        return None
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def load_published(cache_dir):
    used, spec_sizes = set(), []
    recs = []
    for p in sorted(glob.glob(os.path.join(cache_dir, "*.compact.json"))):
        with open(p, encoding="utf-8") as f:
            recs.append(json.load(f))
    recs.sort(key=lambda r: r["epoch"])
    for r in recs:
        used.update(r["published"])
        used.update(r["spec"])
        if r["spec"]:
            spec_sizes.append(len(r["spec"]))
    return used, spec_sizes, (recs[-1]["epoch"] if recs else None)


def interleave(cands, fam_of):
    """PROPOSED order (not consensus): the k-th pick of a family of q picks at (k + 0.5) / q,
    so any prefix of the list keeps the family quotas."""
    seen, total = Counter(), Counter(fam_of[q] for q in cands)
    keyed = []
    for i, q in enumerate(cands):
        f = fam_of[q]
        keyed.append(((seen[f] + 0.5) / total[f], i, q))
        seen[f] += 1
    return [q for _k, _i, q in sorted(keyed)]


def dry_draw(pool, weights, used, *, epochs, spec, start_epoch, sub_weights, order=None):
    exam = defaultdict(list)
    for q in pool:
        if not A.in_coverage(q["question_id"]):
            exam[family(q)].append(q["question_id"])
    fam_of = {q["question_id"]: family(q) for q in pool}
    src_of = {q["question_id"]: source(q) for q in pool}
    used = set(used)
    by_fam, by_src = Counter(), Counter()
    sizes = []
    drained_at = {}
    for e in range(epochs):
        fresh = v5_epoch.reserve(exam, lambda _q: None, used)
        n = v5_epoch.exam_size(sum(len(v) for v in fresh.values()))
        cands = exam_v5.draw_exam_v54(f"dry-draw-{start_epoch + e}".encode(), fresh, weights, n,
                                      sub_weights, src_of)
        if order is not None:
            cands = order(cands, fam_of)
        took = cands[:spec]
        sizes.append(len(took))
        for q in took:
            by_fam[fam_of[q]] += 1
            by_src[(fam_of[q], src_of[q])] += 1
        used.update(took)
        for f in weights:
            if weights[f] > 0 and f not in fresh and f not in drained_at:
                drained_at[f] = e
    return by_fam, by_src, sizes, drained_at


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--added", required=True, help="The v5.4 added-questions .json.gz")
    ap.add_argument("--v52-pool", required=True, help="The pinned v5.2 stored pool")
    ap.add_argument("--manifest", default=os.path.join(PKG, MANIFEST_V5_4))
    ap.add_argument("--reveals-cache", required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--spec", type=int, default=0, help="Spec size; 0 = mean of the last 20")
    ap.add_argument("--epochs-per-day", type=int, default=20)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    fails: list[str] = []
    with open(args.manifest, encoding="utf-8") as f:
        man = json.load(f)
    with open(args.added, "rb") as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != man["added_sha256"]:
        fails.append("added file sha256 != manifest added_sha256")
    added = json.loads(gzip.decompress(raw))
    del raw
    with gzip.open(args.v52_pool, "rt", encoding="utf-8") as f:
        stored = json.load(f)
    stored = stored["pool"] if isinstance(stored, dict) else stored
    # the real loader check (wiring branch): manifest, labels, rows, count, content hash
    view = None
    try:
        view = loader.verify_v5_4(stored, added, man)
    except ValueError as e:
        fails.append(f"loader.verify_v5_4: {e}")
    v52 = A.view_v5_2(stored)
    if A.content_hash(v52) != A.manifest_v5_2()["content_hash"]:
        fails.append("--v52-pool is not the pinned v5.2 pool")
    pool = A.view_v5_2(stored + added)          # every row, the excluded included
    if view is None:
        view = [q for q in pool if q["question_id"] not in set(man.get("excluded_from_v5_4", []))]
    by_id = {q["question_id"]: q for q in pool}
    view_ids = {q["question_id"] for q in view}
    base_ids = set()
    changed = missing = 0
    for q in v52:
        base_ids.add(q["question_id"])
        got = by_id.get(q["question_id"])
        if got is None:
            missing += 1
        elif json.dumps(got, sort_keys=True) != json.dumps(q, sort_keys=True):
            changed += 1
    if missing or changed:
        fails.append(f"v5.2 base: {missing} missing, {changed} changed")
    lost = base_ids - view_ids - set(man.get("excluded_from_v5_4", []))
    if lost:
        fails.append(f"{len(lost)} v5.2 questions missing from the v5.4 view")
    base_rows = {}
    for q in stored + added:
        r = A.stored_row(q)
        base_rows[q["question_id"]] = ((r["Context"], r["Question"]) if r else ("", q["route_text"]))
    del stored, v52, added

    fx = A.Fetcher()
    excl = ExclusionV54(ra_rows_full(fx))
    overlap = {"base": defaultdict(Counter), "new": defaultdict(Counter)}
    overlap_ids = {"base": [], "new": []}
    invalid = Counter()
    invalid_ex = {}
    for q in pool:
        part = "base" if q["question_id"] in base_ids else "new"
        ctx, ques = base_rows[q["question_id"]]
        hit = excl.hit(ctx, ques)
        if hit:
            overlap[part][f"{family(q)}/{source(q)}"][hit] += 1
            overlap_ids[part].append(q["question_id"])
        if part == "new":
            why = validate_item(q)
            if why:
                invalid[source(q)] += 1
                invalid_ex.setdefault(source(q), (q["question_id"], why))
    if overlap_ids["new"]:
        fails.append(f"{len(overlap_ids['new'])} new rows overlap RouterArena")
    excl_set = set(man.get("excluded_from_v5_4", []))
    in_view = [q for q in overlap_ids["base"] if q not in excl_set]
    code_boiler = []
    for q in in_view:
        if by_id[q]["metadata"]["ra_dataset"] == "LiveCodeBench":
            own = A._shingles(by_id[q]["route_text"])
            if own and len(own & excl.sh) / len(own) < CODE_COPY_SHARE:
                code_boiler.append(q)
    if len(in_view) != len(code_boiler):
        fails.append(f"{len(in_view) - len(code_boiler)} v5.2 rows hit RouterArena and are not "
                     "in excluded_from_v5_4")
    if invalid:
        fails.append(f"invalid new rows: {dict(invalid)}")
    for k in man.get("excluded_from_v5_4", []):
        if k not in by_id:
            fails.append(f"excluded id {k} not in the file (base rows must stay)")

    # base sample validity (grader) - every base row would be slow to remix; check all golds
    base_invalid = Counter()
    for q in pool:
        if q["question_id"] in base_ids and q["metadata"]["ra_dataset"] != "LiveCodeBench":
            if graders_arena.grade(q, _reply_for(q)) == 0:
                base_invalid[family(q)] += 1

    weights = {k: int(v) for k, v in man["weights_ppm"].items()}
    draw_pool = view
    used, sizes, newest = load_published(args.reveals_cache)
    spec = args.spec or round(sum(sizes[-20:]) / max(1, len(sizes[-20:])))
    fam_n, fam_exam, fam_rem = Counter(), Counter(), Counter()
    for q in draw_pool:
        f = family(q)
        fam_n[f] += 1
        if not A.in_coverage(q["question_id"]):
            fam_exam[f] += 1
            if q["question_id"] not in used:
                fam_rem[f] += 1
    by_fam, by_src, drawn_sizes, drained = dry_draw(draw_pool, weights, used, epochs=args.epochs,
                                                     spec=spec, start_epoch=(newest or 0) + 1,
                                                     sub_weights=man.get("sub_weights") or {})
    by_fam_i, _s, _z, _d = dry_draw(draw_pool, weights, used, epochs=args.epochs, spec=spec,
                                    start_epoch=(newest or 0) + 1,
                                    sub_weights=man.get("sub_weights") or {}, order=interleave)
    total_i = sum(by_fam_i.values())
    total_drawn = sum(by_fam.values())
    total_rem = sum(fam_rem.values())
    rows = {}
    for f in sorted(weights):
        per_day = spec * args.epochs_per_day * weights[f] / 1_000_000
        rows[f] = {"routerarena_ppm": weights[f], "pool": fam_n[f], "exam_part": fam_exam[f],
                   "remaining": fam_rem[f],
                   "pool_share_remaining_pct": round(100 * fam_rem[f] / total_rem, 2) if total_rem else 0,
                   "simulated_pct": round(100 * by_fam[f] / total_drawn, 2) if total_drawn else 0,
                   "simulated_interleaved_pct": round(100 * by_fam_i[f] / total_i, 2) if total_i else 0,
                   "days_at_ra_share": round(fam_rem[f] / per_day, 1) if per_day else None,
                   "drained_at_sim_epoch": drained.get(f)}
    res = {"fails": fails, "n": len(pool), "base_ids": len(base_ids),
           "new": len(pool) - len(base_ids), "spec": spec, "epochs": args.epochs,
           "newest_reveal_epoch": newest,
           "overlap": {p: {k: dict(v) for k, v in sorted(d.items())} for p, d in overlap.items()},
           "overlap_ids": {p: sorted(v) for p, v in overlap_ids.items()},
           "base_hits_kept_in_view_code_boilerplate": len(code_boiler),
           "invalid_new": dict(invalid), "invalid_examples": invalid_ex,
           "base_grade_check_failures": dict(base_invalid),
           "families": rows,
           "simulated_by_source": {f"{f}/{s}": n for (f, s), n in sorted(by_src.items())},
           "simulated_spec_sizes": {"min": min(drawn_sizes), "max": max(drawn_sizes)}}
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    md = [f"# v5.4 pool check: {'PASS' if not fails else 'FAIL'}", "",
          f"{len(pool):,} questions ({len(base_ids):,} v5.2 + {res['new']:,} new). "
          f"Dry draw: {args.epochs} epochs, {spec} spec questions each, from the published set "
          f"through e{newest:08d}.", ""]
    md += [f"- FAIL: {x}" for x in fails]
    md += ["", "| Family | RouterArena share % | Pool | Exam part | Unpublished exam part | "
           "Share of unpublished % | Simulated exam share % (draw_exam_v54, spec = prefix) | "
           "Simulated % (proposed interleaved order) | Days at RA share | Ran dry at sim epoch |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for f, r in rows.items():
        md.append(f"| {f} | {r['routerarena_ppm'] / 10000:.2f} | {r['pool']} | {r['exam_part']} | "
                  f"{r['remaining']} | {r['pool_share_remaining_pct']} | {r['simulated_pct']} | "
                  f"{r['simulated_interleaved_pct']} | "
                  f"{r['days_at_ra_share']} | {'' if r['drained_at_sim_epoch'] is None else r['drained_at_sim_epoch']} |")
    md += ["", "RouterArena overlap (rows hit, by rule):", "",
           f"- new rows: {sum(sum(v.values()) for v in overlap['new'].values())}",
           f"- v5.2 rows: {sum(sum(v.values()) for v in overlap['base'].values())} "
           f"({json.dumps(res['overlap']['base'])}); {len(excl_set)} listed in excluded_from_v5_4, "
           f"{len(code_boiler)} code tasks kept (input-format boilerplate only)",
           f"- invalid new rows: {dict(invalid)}; v5.2 rows whose exact reply grades 0: "
           f"{dict(base_invalid)}", ""]
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("PASS" if not fails else "FAIL: " + "; ".join(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
