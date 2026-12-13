#!/usr/bin/env python3
"""Replay real mainnet (SN70) v5 epochs from public data with THIS checkout's code.

NETWORK: reads the public reveal bucket (storage.googleapis.com/fugal-reveals/70/...), the
public stored v5 pool (config.POOL_V5_URL, verified against the pinned manifests) and one
block hash per epoch from a public finney RPC. No key, no paid call. One reveal is held at a
time; the published set is folded as they stream past.

    python scripts/replay_mainnet_v5.py 26914 26918     # epochs whose published spec to check

For each epoch E it checks, against what the root published in E's reveal:

1. era    the spec's epoch (E + SPEC_LAG) is in the v5.2 pool era on this code with the
          v5.4 block unset, on both sides of the v5.3 block; its profile is ARENA_V5_2.
2. spec   the published exam spec of E + SPEC_LAG parses and hashes to its published hash
          (v5_epoch.spec_from_reveal).
3. draw   the exam's candidate questions are re-drawn here (v5_epoch.reserve over the v5.2
          view's exam part less the published set and the questions of held specs,
          exam_v5.draw_exam at v5_epoch.exam_size, keyed by spec_nonce of E's nonce from
          its boundary block hash): every spec question is a candidate, in candidate order.
4. remix  every remix order in the spec is arena_sets.remix_perm's for its question.
5. emb    the spec's embeddings sha256 is the published artifact's (70/emb/).
6. votes  every question E's record voted on is in E's era pool.
7. pay    seat_v5.weights on the published decision gives the published weights (burn uid
          0; a head's uid is taken as the lowest uid serving it, since the uid-to-coldkey
          map is the chain's, not the reveal's).

Not checked here (needs data that is not public, or a node's private state): the votes
themselves (the miners' attested proofs), the picks of each contender (the head bytes of
every contender and the menu step), the seat decision's evidence recomputed from the
window (score_epoch needs each serving uid's hotkey and commit block from the chain's
commitments at the boundary). Those are covered in process by scripts/rehearsal_v015.py
against the last release's own code.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# finney's 72-minute epoch (360 blocks), read at import by config and v5_rules
os.environ.setdefault("FUGAL_EPOCH_INTERVAL", "4320")

BUCKET = "https://storage.googleapis.com/fugal-reveals/70"
LIST = "https://storage.googleapis.com/storage/v1/b/fugal-reveals/o"
RPC = os.getenv("FUGAL_REPLAY_RPC", "https://archive.chain.opentensor.ai")
BPE = 360

# Known divergences of the live root from this code, each with the evidence that explains
# it. An epoch here passes only if the evidence reproduces: (epoch, check) -> (the held
# specs whose absence reproduces the published spec exactly, the reason).
# e00026916 (the first v5.3 epoch, the v0.14.0 upgrade): its published spec of e00026918
# has one question this code's draw does not give with every held spec in `used`; it is
# reproduced exactly when the spec of e00026916 or of e00026917 is left out of `used`,
# i.e. the root did not hold one of its own specs ahead when it drew (its state across the
# upgrade restart), not a difference in the draw. Falsified if no single held spec's
# absence reproduces it, or if the same mismatch appears at an epoch with no restart.
KNOWN_DIVERGENCES = {
    (26916, "draw"): ((26916, 26917), "the live root's held specs at the v0.14.0 upgrade"),
}


def _get(url: str, timeout: float = 120.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "fugal-replay"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - public https
        data = r.read()
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


def reveal(e: int) -> dict | None:
    try:
        return json.loads(_get(f"{BUCKET}/e{e:08d}/reveal.json"))
    except Exception:  # noqa: BLE001 - a missing epoch is skipped, as a node skips it
        return None


def block_hash(block: int) -> str:
    body = json.dumps({"id": 1, "jsonrpc": "2.0", "method": "chain_getBlockHash",
                       "params": [int(block)]}).encode()
    req = urllib.request.Request(RPC, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - public https
        return json.loads(r.read())["result"]


def latest_snapshot(before: int):
    """(Published) the newest public published-set snapshot folded through < `before`."""
    from fugal_subnet import memo_v4
    q = f"{LIST}?prefix=70/published/&maxResults=1000&fields=items(name)"
    names = [i["name"] for i in json.loads(_get(q))["items"]]
    best = None
    for name in names:
        raw = _get(f"https://storage.googleapis.com/fugal-reveals/{name}")
        digest = name.rsplit("/", 1)[1][:-len(".json")]
        p = memo_v4.published_from_snapshot(raw, digest)
        if p.through < before and (best is None or p.through > best.through):
            best = p
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    ap.add_argument("--lag", type=int, default=None,
                    help="the newest reveal folded into E's published set is E - lag "
                         "(default: try 1, 2 and 3 and report the one that reproduces)")
    ap.add_argument("--pool-file", default=os.getenv("FUGAL_POOL_FILE_V5", ""),
                    help="the stored v5 pool (downloaded here when missing)")
    a = ap.parse_args(argv)
    if a.pool_file:
        os.environ["FUGAL_POOL_FILE_V5"] = a.pool_file

    from fugal_subnet import config, exam_v5, memo_v4, seat_v5, task_profile, v5_epoch
    from fugal_subnet.benchmarks import arena_sets, loader
    from fugal_subnet.benchmarks.slicer import derive_nonce, epoch_id_for_block

    fin = config.FINNEY_GENESIS_HASH
    v51, v52, v53 = config.v5_1_block(fin), config.v5_2_block(fin), config.v5_3_block(fin)
    v54 = config.v5_4_block(fin)
    # v0.16.0: with the v5.5 block compiled, every published (pre-v5.5) epoch must still
    # read the profile it was graded under (task_profile.profile_for: ARENA_V5_5 only from
    # the block), so the replay passes the block and expects nothing to change.
    v55 = config.v5_5_block(fin)
    print(f"blocks: v5.1 {v51}, v5.2 {v52}, v5.3 {v53}, v5.4 {v54}, v5.5 {v55}", flush=True)
    stored = loader.load_pool(5, v52_block=v52)
    eras = arena_sets.EraPools(stored, v51, v52, v54_block=v54)
    del stored
    weights = arena_sets.weights_ppm()
    lo = a.first - v5_epoch.WINDOW_EPOCHS - 4
    start = latest_snapshot(lo)
    print(f"published-set snapshot through e{start.through:08d}; folding reveals to "
          f"e{a.last:08d}", flush=True)
    published = start
    held: dict[int, list[str]] = {}        # spec epoch -> its questions
    fails = 0
    folded: dict[int, memo_v4.Published] = {}
    for e in range(start.through + 1, a.last + 1):
        doc = reveal(e)
        if doc is None:
            continue
        spec, _costs = v5_epoch.spec_from_reveal(doc) if e >= lo else (None, {})
        if spec is not None:
            held[int(spec.epoch)] = list(spec.questions)
        if e >= a.first - 4:
            folded[e] = published          # the set before folding e
        published = memo_v4.fold_reveal(published, doc)
        if e < a.first:
            continue
        E = e
        se = E + v5_epoch.SPEC_LAG
        line = []
        # 1. era and profile
        era = eras.era(se)
        prof = task_profile.profile_for(se, v51, v52, v54, v55)
        ok_era = era == arena_sets.ERA_V5_2 and prof is task_profile.ARENA_V5_2
        line.append(("era", ok_era, f"{era}/{prof.id}"))
        pool_se, items, exam_part = eras.view(se)
        # 6. votes in E's era pool
        ids_e = set(eras.view(E)[1])
        rec = doc.get(v5_epoch.RECORD_KEY) or {}
        voted = {r[0] for k in ("votes", "coverage") for r in rec.get(k) or ()}
        line.append(("votes", voted <= ids_e, f"{len(voted)} questions"))
        if spec is None:
            line.append(("spec", False, "no spec published"))
        else:
            line.append(("spec", True, f"e{se:08d} {len(spec.questions)} questions"))
            # 3. draw
            nonce = derive_nonce(epoch_id_for_block(E), block_hash(E * BPE))
            key = v5_epoch.spec_nonce(nonce, se)
            # the questions of every spec a node holds when it draws: the window's
            # records (E - WINDOW + 1 .. E) and the specs ahead (E + 1)
            used = {q for s_e, qs in held.items()
                    if E - v5_epoch.WINDOW_EPOCHS < s_e <= E + 1 for q in qs}
            lags = [a.lag] if a.lag is not None else [1, 2, 3]
            got = None
            for lag in lags:
                view = folded.get(E - lag + 1)
                if view is None:
                    continue
                fresh = v5_epoch.reserve(exam_part, view.first_epoch, used)
                cand = exam_v5.draw_exam(key, fresh, weights,
                                         v5_epoch.exam_size(sum(len(v) for v in fresh.values())))
                sq = list(spec.questions)
                pos = {q: i for i, q in enumerate(cand)}
                if set(sq) <= set(cand) and [pos[q] for q in sq] == sorted(pos[q] for q in sq):
                    got = (lag, len(cand))
                    break
            explained = set()
            if got is None:                # say what would reproduce it
                for lag in lags:
                    view = folded.get(E - lag + 1)
                    fresh = v5_epoch.reserve(exam_part, view.first_epoch, used)
                    n = v5_epoch.exam_size(sum(len(v) for v in fresh.values()))
                    cand = exam_v5.draw_exam(key, fresh, weights, n)
                    miss = [q for q in spec.questions if q not in set(cand)]
                    print(f"  debug lag {lag}: reserve {sum(len(v) for v in fresh.values())}, "
                          f"n {n}, missing {len(miss)} {miss[:3]}; "
                          f"{[(q in used, view.first_epoch(q), [k for k, v in held.items() if q in v]) for q in miss[:3]]}",
                          flush=True)
                    for drop in sorted(k for k in held if E - v5_epoch.WINDOW_EPOCHS < k <= E + 1):
                        u2 = {q for s_e, qs in held.items()
                              if E - v5_epoch.WINDOW_EPOCHS < s_e <= E + 1 and s_e != drop
                              for q in qs}
                        f2 = v5_epoch.reserve(exam_part, view.first_epoch, u2)
                        c2 = exam_v5.draw_exam(key, f2, weights, v5_epoch.exam_size(
                            sum(len(v) for v in f2.values())))
                        if set(spec.questions) <= set(c2):
                            explained.add(drop)
                            print(f"  debug: reproduced without the spec of e{drop:08d}",
                                  flush=True)
            known = KNOWN_DIVERGENCES.get((E, "draw"))
            if got is None and known is not None and explained & set(known[0]):
                line.append(("draw", True, f"KNOWN DIVERGENCE: {known[1]}; reproduced "
                                           f"without the spec of {sorted(explained)}"))
            else:
                line.append(("draw", got is not None,
                             f"lag {got[0]}, {got[1]} candidates" if got else "not reproduced"))
            # 4. remix
            bad = [q for q, perm in spec.remix.items()
                   if tuple(arena_sets.remix_perm(key, q, len(
                       items[q]["metadata"]["mc"]["options"]))) != tuple(perm)]
            line.append(("remix", not bad, f"{len(spec.remix)} orders"))
            # 5. emb
            try:
                sha = hashlib.sha256(_get(f"{BUCKET}/emb/e{se:08d}.bin")).hexdigest()
                line.append(("emb", sha == spec.emb, sha[:12]))
            except Exception as ex:  # noqa: BLE001
                line.append(("emb", False, f"unreadable: {ex}"))
        # 7. pay
        seat = (doc.get(v5_epoch.SEAT_KEY) or {}).get("evidence") or {}
        try:
            d = seat_v5.SeatDecisionV5(
                epoch=E, event=seat["event"], holder=seat.get("holder"),
                holder_since=seat.get("holder_since"), history=tuple(seat.get("history") or ()),
                payable=tuple(seat.get("payable") or ()), fallback=seat.get("fallback"),
                bar=(doc.get(v5_epoch.SEAT_KEY) or {}).get("state", {}).get("bar"))
            uid_of = {}
            for uid, h in sorted((doc.get("head_hashes") or {}).items(), key=lambda x: int(x[0])):
                uid_of.setdefault(h, int(uid))
            uids, ws = seat_v5.weights(d, uid_of, burn_uid=0, empty_to_champion=False)
            mine = {str(u): float(w) for u, w in zip(uids, ws) if w}
            pub = {k: float(v) for k, v in (doc.get("weights") or {}).items() if v}
            line.append(("pay", mine == pub, json.dumps(pub)))
        except Exception as ex:  # noqa: BLE001
            line.append(("pay", False, f"{type(ex).__name__}: {ex}"))
        for name, ok, detail in line:
            fails += not ok
            print(f"{'PASS' if ok else 'FAIL'}  e{E:08d} {name:<6} {detail}", flush=True)
        del doc
    print(f"{'ALL PASS' if not fails else f'{fails} FAIL'}", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
