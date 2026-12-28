#!/usr/bin/env python3
"""Leaderboard sidecar for v6 (offline, $0): the seat holder against B*, pick shares, links,
and the D29 generator-overfit gap, computed from public reveals only.

    python scripts/v6/leaderboard.py --reveals-dir reveals/ --out leaderboard.json

Per epoch it reads the reveal's `seat` block:
  {"holder": {"head_sha256", "hotkey", "coldkey", "url"?}, "b_star": entry,
   "L_num": int, "L_den": int,
   "items": [{"qid", "holder_entry", "b_star_entry"}]}
and the epoch's votes and questions (as scripts/v6/build_dataset.py reads them). Per exam
item, u = y - L * cost (the median vote of each cell); holder - B* is reported in points
(1 point = 0.01 of u). The D29 gap is the holder's mean (holder - B*) on tagged items
(source not "generated") minus the same on generated items, over the window: a growing
gap says the generators are being fit rather than the traffic, and the next batch
rebalances. Nothing here is consensus code; validators never run it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.v6.build_dataset import read_reveals  # noqa: E402

REVEAL_URL = "https://storage.googleapis.com/fugal-reveals/70/e{epoch:08d}/reveal.json"


def _cells(doc):
    """{(qid, entry): (y in {0, 1}, cost_nd)}: each cell's label and cost as scoring reads
    them (fugal_subnet.v6.exam.cell_label over the answered votes, one per hotkey)."""
    from fugal_subnet.v6 import constants as K
    from fugal_subnet.v6 import exam as X
    by = {}
    flagged = set(doc.get("flagged") or [])
    for v in doc.get("votes", []):
        if v["coldkey"] in flagged or v.get("failed"):
            continue
        by.setdefault((v["qid"], v["entry"]), {}).setdefault(v.get("hotkey", v["coldkey"]), v)
    out = {}
    for (q, e), d in by.items():
        votes = [X.Vote(epoch=int(doc["epoch"]), qid=q, entry=e, hotkey=hk, coldkey=v["coldkey"],
                        y=int(v["y"]), cost_nd=int(v["cost_nd"])) for hk, v in d.items()]
        lab = X.cell_label(votes, frozenset())
        if lab is not None:
            out[(q, e)] = (lab[0] // K.Y_SCALE, lab[1])
    return out


def epoch_summary(doc, url_tmpl: str) -> dict | None:
    seat = doc.get("seat")
    if not seat or doc.get("void"):
        return None
    L = Fraction(int(seat.get("L_num", 12)), int(seat.get("L_den", 1)))
    cells = _cells(doc)
    src = {q["row"]["qid"]: q["row"]["source"] for q in doc.get("questions", [])}
    diffs = {"all": [], "tagged": [], "generated": []}
    picks = Counter()
    for it in seat.get("items", []):
        h, b = cells.get((it["qid"], it["holder_entry"])), cells.get((it["qid"], it["b_star_entry"]))
        picks[it["holder_entry"]] += 1
        if h is None or b is None:
            continue
        uh = Fraction(h[0]) - L * Fraction(h[1], 10 ** 9)
        ub = Fraction(b[0]) - L * Fraction(b[1], 10 ** 9)
        d = float((uh - ub) * 100)
        diffs["all"].append(d)
        diffs["generated" if src.get(it["qid"], "generated") == "generated" else "tagged"].append(d)
    n = sum(picks.values())
    holder = seat.get("holder") or {}
    return {"epoch": int(doc["epoch"]), "holder": holder, "b_star": seat.get("b_star"),
            "items": len(diffs["all"]),
            "holder_minus_bstar_pt": statistics.fmean(diffs["all"]) if diffs["all"] else None,
            "pick_shares": {e: c / n for e, c in sorted(picks.items())} if n else {},
            "_diffs": diffs,
            "links": {"reveal": url_tmpl.format(epoch=int(doc["epoch"])), "head": holder.get("url"),
                      "recipe": holder.get("recipe_url")}}


def build(reveals, window: int = 20, url_tmpl: str = REVEAL_URL) -> dict:
    eps = [s for s in (epoch_summary(d, url_tmpl) for d in reveals) if s]
    recent = eps[-window:]
    tag = [x for e in recent for x in e["_diffs"]["tagged"]]
    gen = [x for e in recent for x in e["_diffs"]["generated"]]
    d29 = {"window_epochs": len(recent), "tagged_items": len(tag), "generated_items": len(gen),
           "tagged_pt": statistics.fmean(tag) if tag else None,
           "generated_pt": statistics.fmean(gen) if gen else None}
    d29["gap_pt"] = (d29["generated_pt"] - d29["tagged_pt"]) if tag and gen else None
    for e in eps:
        e.pop("_diffs")
    return {"format": "fugal-leaderboard-v6",
            "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "current": eps[-1] if eps else None, "epochs": eps, "d29": d29}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reveals-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--reveal-url", default=REVEAL_URL)
    args = p.parse_args(argv)
    doc = build(read_reveals(Path(args.reveals_dir)), args.window, args.reveal_url)
    Path(args.out).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"current": doc["current"], "d29": doc["d29"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
