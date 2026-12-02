"""Scenario v011_resume of scripts/dress_rehearsal.py: release v0.11.0 ending the pause at
the v5.1 block, with the shipped neurons running against the real local chain.

    python scripts/dress_rehearsal.py --scenario v011_resume

The in-process rehearsal (scripts/rehearsal_v011.py) runs each v0.11.0 piece on its own.
This scenario runs them together, with the shipped validator and miner as OS processes,
against a real subtensor node. It reuses scenario v5_flip's world
(scripts/dress_rehearsal_v5.py on top of dress_rehearsal_v4.py): the local public store,
the model and listing stub, the archive node, the signed list, and the real pinned v5
pool and embeddings.

Timeline (S is the epoch the scenario starts in; epochs of --v4-epoch-seconds, 600 s by
default here, because from B-2 each exam is embedded with the real backbone on CPU):

    S          protocol v4: a root (val1), a follower (val2), four miners.
    A = S+1    protocol v5, SUBNET_PAUSED (compiled on): every epoch burns the whole
               miner weight ("Paused until the v5.1 block").
    B-2 = A+1  the warm-up: the root's reveal publishes the spec of B. It is the first
               v5.1 exam, so it is remixed and carries `emb`, the sha256 of the root's
               embeddings artifact <netuid>/emb/<B>.bin. The follower fetches that
               artifact, checks it against its own rows and builds the same spec.
    B = A+3    the v5.1 block: the pause override stops, and weights are the v5
               decision (a burn while the seat is empty; a real chain would need
               N_MIN_V5_1 questions before it fills).
    to B+END

Checks:
  - `--check` with the v5.1 block set prints READY with the v5.1 backbone ok;
  - every epoch before B burns under the pause, and none from B does;
  - specs before B carry no remix or emb; the spec of B carries both, and its emb is the
    sha256 of the artifact in the root's bucket;
  - the follower logs no void exam and no embeddings refusal;
  - root and follower publish the same seat every v5 epoch;
  - no process raised.

Needs Docker (the local chain), the pinned backbone (FUGAL_BACKBONE may name a local copy
of the pinned files; the default downloads it at the pinned revision), and the v5.1 pool
file FUGAL_REHEARSAL_V5_POOL (default: the v0.11.0 exam lane's rebuilt pool). Spends
nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time

S_NAME = "v011_resume"
V5_AT = 1                      # A = S + 1
V51_AFTER_V5 = 3               # B = A + 3: the warm-up spec of B is built at A + 1
END = 2                        # through B + 2
EPOCH_SECONDS = 600
MINERS = ("dr_m1", "dr_m2", "dr_m3", "dr_m4")
NAMES = ("v011_val1", "v011_val2")
POOL = os.path.expanduser(os.getenv("FUGAL_REHEARSAL_V5_POOL",
                                    "~/fugal-deploy/v0110-exam/pool_v5_1.json.gz"))
PAUSE_LINE = "Paused until the v5.1 block"


def epoch_sections(text: str) -> dict[int, str]:
    """{epoch index: that epoch's part of a validator log}, split at the validator's own
    `=== Epoch eN (...) ===` lines."""
    out: dict[int, str] = {}
    marks = list(re.finditer(r"=== Epoch e(\d+) \(", text))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        out[int(m.group(1))] = out.get(int(m.group(1)), "") + text[m.start():end]
    return out


def spec_of(rv: dict | None) -> dict | None:
    """The exam spec (decoded JSON) a reveal publishes, or None."""
    f = (rv or {}).get("exam_spec_v5") or {}
    s = f.get("spec")
    return json.loads(s) if isinstance(s, str) else s


def scenario_v011_resume(dr, report, subtensor, netuid, wallets, procs_out, args):
    from fugal_subnet.benchmarks.slicer import blocks_per_epoch, epoch_id_for_block
    from scripts import dress_rehearsal_v4 as w4
    from scripts import dress_rehearsal_v5 as d5

    S = S_NAME
    results = dr.RESULTS
    print("\n[Scenario v011_resume] v0.11.0: the pause, the warm-up and the v5.1 block",
          flush=True)
    d5.V5_POOL = POOL
    v5_env = d5.v5_inputs(report, S)
    if v5_env is None:
        return
    bpe = blocks_per_epoch(int(dr.EPOCH_INTERVAL_S))
    archive = w4.start_archive_node(dr.CHAIN_NAME)
    report.check(S, "an archive node joins the local chain", archive,
                 w4.ARCHIVE_ENDPOINT if archive else "no archive node")

    start_idx = subtensor.get_current_block() // bpe
    A = start_idx + V5_AT
    B = A + V51_AFTER_V5
    fx = w4.write_fixtures(results, through=start_idx)
    stub = w4.V4Stub(fx["pool"], fx["hidden"], w4.seed_menu_doc())
    stub.start()
    store_dir = os.path.join(results, "store")
    os.makedirs(os.path.join(store_dir, w4.BUCKET), exist_ok=True)
    store = w4.LocalStore(store_dir)
    store.start()
    no_gcloud = os.path.join(results, "no-gcloud")
    os.makedirs(no_gcloud, exist_ok=True)
    path = os.pathsep.join(p for p in os.environ.get("PATH", "").split(os.pathsep)
                           if not os.path.exists(os.path.join(p, "gcloud")))

    first = str(start_idx * bpe)
    blocks = {"FUGAL_V2_ACTIVATION_BLOCK": first, "FUGAL_V3_ACTIVATION_BLOCK": first,
              "FUGAL_V4_ACTIVATION_BLOCK": first, "FUGAL_V5_ACTIVATION_BLOCK": str(A * bpe),
              "FUGAL_V5_1_BLOCK": str(B * bpe),
              # v0.12.0: v5.1 and v5.1.1 switch at the same block (one switch).
              "FUGAL_V5_1_1_BLOCK": str(B * bpe)}
    base = {**blocks,
            "PATH": path, "CLOUDSDK_CONFIG": no_gcloud,
            "FUGAL_OPENROUTER_BASE": f"http://127.0.0.1:{w4.STUB_PORT}/v1",
            "FUGAL_BENCHMARK_POOL_V3": fx["pool_path"], "FUGAL_EMBEDDINGS_FILE": fx["emb"],
            **v5_env,
            "FUGAL_ROOT_HOTKEY": wallets["dr_val1"].hotkey.ss58_address,
            "FUGAL_REFERENCE_BUCKET": w4.BUCKET,
            "FUGAL_REHEARSAL_STORE_DIR": store_dir, "FUGAL_REHEARSAL_STORE_URL": store.url,
            "FUGAL_REHEARSAL_PUBLISHED_SEED": fx["seed_path"],
            **w4.write_signed_list(results),
            **({"FUGAL_BACKBONE": os.environ["FUGAL_BACKBONE"]}
               if os.environ.get("FUGAL_BACKBONE") else {}),
            **({"FUGAL_ARCHIVE_ENDPOINTS": w4.ARCHIVE_ENDPOINT} if archive else {})}
    root_env = {"FUGAL_ROOT": "1", "FUGAL_REVEAL_BUCKET": w4.BUCKET, "FUGAL_REFERENCE_BUCKET": ""}
    print(f"    S = {epoch_id_for_block(start_idx)}, A = {epoch_id_for_block(A)}, "
          f"B = {epoch_id_for_block(B)} (block {B * bpe})", flush=True)

    procs = w4.Procs(dr, netuid, base, results)
    coord = stub.coord
    heads = {"dr_m1": _capped(w4.v4_head(os.path.join(results, "head_v011_a.npz"), coord, w4.SHARP, "a")),
             "dr_m2": _capped(w4.v4_head(os.path.join(results, "head_v011_b.npz"), coord, w4.SHARPER,
                                 "b")),
             "dr_m3": w4.v4_head(os.path.join(results, "head_v011_l1.npz"), coord, None, "l1"),
             "dr_m4": w4.v4_head(os.path.join(results, "head_v011_l2.npz"), coord, None, "l2")}
    ports = {"dr_m1": 8291, "dr_m2": 8292, "dr_m3": 8293, "dr_m4": 8294}

    import bittensor as bt
    watch = w4.ChainWatch(bt.Subtensor(network=dr.ENDPOINT,
                                       archive_endpoints=[w4.ARCHIVE_ENDPOINT])
                          if archive else subtensor, netuid, bpe, plain=subtensor)
    t0 = time.time()
    try:
        chk = procs.validator("v011_check", "dr_val1", root_env, check=True)
        ready = [ln for ln in chk.stdout.splitlines()
                 if "READY" in ln or "v5.1 backbone:" in ln]
        # A mock local chain has no signed image entries, so --check says "no approved
        # entries" there whatever the release; what this scenario checks is the backbone.
        report.check(S, "--check with the v5.1 block set: v5.1 backbone ok",
                     any("v5.1 backbone: ok" in ln for ln in ready),
                     (ready[-1][:240] if ready else f"rc {chk.returncode}, no READY line")
                     + f" ({chk.seconds} s)")
        # Staggered starts: loading the v5.1 pool peaks at ~2 GB for ~15 s (0.46 GB after),
        # and six processes loading it at once overran an 11 GB host (the follower was
        # OOM-killed on 2026-12-01). A real host never starts six neurons at once.
        stagger = int(os.getenv("FUGAL_REHEARSAL_STAGGER_S", "45"))
        procs.validator(NAMES[0], "dr_val1", root_env)
        time.sleep(stagger)
        procs.validator(NAMES[1], "dr_val2", {})
        for ck in MINERS:
            time.sleep(stagger)
            procs.miner(f"v011_{ck}", ck, heads[ck], ports[ck],
                        {"FUGAL_V4_CHALLENGE": "0",
                         "FUGAL_V4_STATE_DIR": os.path.join(results, f"td011_{ck}")})
        _drive(procs, watch, A, B, bpe, results, args)
    finally:
        procs.stop_all()
        stub.stop()
        store.stop()
    _checks(report, S, results, store_dir, netuid, A, B, w4, time.time() - t0)



def _capped(path: str) -> str:
    """The v4 world's sharp heads have rows far above v0.12.0's row-norm cap, which
    validators enforce from the v5.1.1 block: scale each over-cap row to just under
    it (2026-12-02 rehearsal: two miners refused every epoch from B)."""
    import io
    import zipfile

    import numpy as np

    from fugal_subnet import head_v2
    cap = float(head_v2.ROW_NORM_CAP_LINEAR) * 0.99
    with open(path, "rb") as f:
        data = f.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        arrays = {n[:-4]: np.load(io.BytesIO(z.read(n)), allow_pickle=False) for n in z.namelist()}
    W = arrays["W"].astype(np.float64)
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    arrays["W"] = (W * np.minimum(1.0, cap / np.maximum(norms, 1e-30))).astype(arrays["W"].dtype)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    with open(path, "wb") as f:
        f.write(buf.getvalue())
    assert head_v2.row_over_cap(arrays["W"], head_v2.ROW_NORM_CAP_LINEAR) is None
    return path

def _drive(procs, watch, A, B, bpe, results, args):
    from fugal_subnet.benchmarks.slicer import epoch_id_for_block
    from scripts import dress_rehearsal_v4 as w4

    deadline = time.time() + (B + END - A + 3) * args.v4_epoch_seconds + 1800
    last = None
    while time.time() < deadline:
        idx = watch.poll() // bpe
        logs = [w4.epoch_log(results, n) for n in NAMES]
        if idx != last:
            last = idx
            print(f"    {epoch_id_for_block(idx)} (B{idx - B:+d}): root logged "
                  f"{sorted(k - B for k in logs[0])[-3:]}, follower "
                  f"{sorted(k - B for k in logs[1])[-3:]}", flush=True)
        dead = procs.exited()
        if dead:
            raise RuntimeError(f"processes exited: {dead}")
        if all(B + END in lg for lg in logs):
            return
        time.sleep(2)
    raise RuntimeError(f"B+{END} not scored by both validators in time")


def _checks(report, S, results, store_dir, netuid, A, B, w4, seconds):
    from fugal_subnet import epoch_embeddings as ee

    v5_epochs = range(A, B + END + 1)
    for n in NAMES:
        sec = epoch_sections(w4.log_text(results, n))
        paused = sorted(k - B for k in v5_epochs if PAUSE_LINE in sec.get(k, ""))
        report.check(S, f"{n}: every v5 epoch before B burns under the pause, none from B",
                     paused == [k - B for k in range(A, B)], f"paused at B{paused}")
        logged = w4.epoch_log(results, n)
        burned = all(len((logged.get(k) or {}).get("weights") or {"burn": 1.0}) == 1
                     for k in range(A, B))
        report.check(S, f"{n}: the weights logged before B are one uid's (the burn)", burned,
                     str({k - B: (logged.get(k) or {}).get("weights") for k in range(A, B)}))
    rv = {k: w4.reveal(results, NAMES[0], k) for k in v5_epochs}
    fr = {k: w4.reveal(results, NAMES[1], k) for k in v5_epochs}
    early = {k + 2: spec_of(rv[k]) for k in range(A, B - 2)}
    report.check(S, "specs of exams before B carry no remix and no emb",
                 all(s is not None and "remix" not in s and "emb" not in s
                     for s in early.values()),
                 str({k - B: None if s is None else sorted(s) for k, s in early.items()}))
    warm = spec_of(rv[B - 2]) or {}
    art = os.path.join(store_dir, w4.BUCKET, ee.artifact_key(netuid, B))
    sha = hashlib.sha256(open(art, "rb").read()).hexdigest() if os.path.isfile(art) else None
    report.check(S, "the spec of B (published at B-2) is remixed and names the root's artifact",
                 bool(warm.get("remix")) and warm.get("emb") == sha and sha is not None,
                 f"{len(warm.get('remix') or ())} remixed, emb {str(warm.get('emb'))[:12]}, "
                 f"artifact {str(sha)[:12] if sha else 'missing at ' + art}")
    text = w4.log_text(results, NAMES[1])
    bad = [ln for ln in text.splitlines() if "void" in ln.lower()
           or "embeddings" in ln.lower() and ("not this node" in ln or "no root" in ln)]
    report.check(S, "the follower agrees every spec (no void exam, no embeddings refusal)",
                 not bad, bad[0][:200] if bad else "")
    same = [k - B for k in v5_epochs
            if rv[k] and fr[k] and rv[k].get("seat_v5", {}).get("state")
            != fr[k].get("seat_v5", {}).get("state")]
    report.check(S, "root and follower publish the same seat every v5 epoch", not same,
                 f"differ at B{same}" if same else "")
    tb = {n: w4._tracebacks(w4.log_text(results, n))
          for n in (*NAMES, *(f"v011_{c}" for c in MINERS))}
    bad_tb = {n: t[0][:200] for n, t in tb.items() if t}
    report.check(S, "no process raised", not bad_tb, str(bad_tb) if bad_tb else f"{seconds:.0f} s")
    print(f"    B = e{B}: v5 epochs A..B+{END} scored", file=sys.stderr)
