"""D28 public dataset builder and the v6 leaderboard sidecar, from local reveal fixtures (no network)."""
import base64
import json

import numpy as np

from scripts.v6 import build_dataset as D
from scripts.v6 import common
from scripts.v6 import leaderboard as LB


def _row(i, source="generated"):
    r = {"family": "chat", "source": source, "messages": [{"role": "user", "content": f"question {i}"}],
         "tools": [], "grader": {"kind": "exact", "answer": str(i), "normalize": "number"}}
    return common.finalize_row(r, 10 + i)


def _emb(i):
    v = np.random.default_rng(i).standard_normal(1024).astype("<f4")
    return base64.b64encode(v.tobytes()).decode()


Y = 10_000                       # a vote's label scale (v6 constants.Y_SCALE)


def _vote(qid, entry, ck, y, cost, origin="exam", failed=False):
    """A reveal vote; `y` is the grader's 0 or 1, carried as y x Y_SCALE (SCHEMA section 2)."""
    return {"qid": qid, "entry": entry, "coldkey": ck, "hotkey": ck + "-hk", "y": y * Y, "cost_nd": cost,
            "prompt_tokens": 100, "completion_tokens": 50, "failed": failed, "origin": origin}


def _reveal(epoch, rows, votes, seat=None, flagged=()):
    return {"format": "fugal-reveal-v6", "epoch": epoch, "batch_id": "b1", "void": False,
            "flagged": list(flagged), "questions": [{"row": r, "emb_f32_b64": _emb(k)} for k, r in enumerate(rows)],
            "votes": votes, **({"seat": seat} if seat else {})}


def test_dataset_median_votes_flags_and_hold(tmp_path):
    r0, r1, r2 = _row(0), _row(1), _row(2, "public:demo")
    q0, q1, q2 = r0["qid"], r1["qid"], r2["qid"]
    votes = [_vote(q0, "a@low", "c1", 1, 100), _vote(q0, "a@low", "c2", 1, 120), _vote(q0, "a@low", "c3", 0, 900),
             _vote(q0, "a@low", "bad", 0, 5),
             _vote(q1, "b@high", "c1", 0, 10, failed=True), _vote(q1, "b@high", "c2", 0, 30, failed=True),
             _vote(q2, "a@low", "c1", 1, 7, origin="coverage"),
             _vote(q2, "b@high", "c1", 0, 9, failed=True)]
    d = tmp_path / "rev"
    d.mkdir()
    (d / "e1.json").write_text(json.dumps(_reveal(1, [r0, r1, r2], votes, flagged=["bad"])))
    (d / "e2.json").write_text(json.dumps(_reveal(2, [_row(9)], [_vote(_row(9)["qid"], "a@low", "c1", 1, 1)])))
    out = tmp_path / "ds"
    assert D.main(["--reveals-dir", str(d), "--out", str(out), "--hold", "1", "--date", "2026-12-27"]) == 0
    man = json.loads((out / "dataset_manifest.json").read_text())
    assert man["epochs"] == [1]
    rows = {(r["qid"], r["entry"]): r for r in map(json.loads, (out / "rows.jsonl").read_text().splitlines())}
    assert rows[(q0, "a@low")]["y"] == 1 and rows[(q0, "a@low")]["cost_nd"] == 120
    assert (q1, "b@high") not in rows                          # no answered vote: no row
    assert (q2, "b@high") not in rows
    assert rows[(q2, "a@low")]["origin"] == "coverage" and rows[(q2, "a@low")]["source"] == "public:demo"
    assert set(rows[(q0, "a@low")]) == {"qid", "family", "source", "entry", "y", "cost_nd", "prompt_tokens",
                                        "completion_tokens", "origin", "batch_id", "epoch"}
    with np.load(out / "embeddings.npz", allow_pickle=False) as z:
        assert set(z["qid"]) == {q0, q2} and z["emb"].dtype == np.dtype("<f4")


def test_train_head_reads_the_dataset(tmp_path):
    import subprocess
    import sys
    rows, votes = [], []
    rng = np.random.default_rng(0)
    for i in range(40):
        r = _row(100 + i)
        rows.append(r)
        for e in ("a@low", "b@high"):
            for ck in ("c1", "c2", "c3"):
                votes.append(_vote(r["qid"], e, ck, int(rng.integers(0, 2)), 1000,
                                   origin="coverage" if i % 2 else "exam"))
    d = tmp_path / "rev"
    d.mkdir()
    (d / "e5.json").write_text(json.dumps(_reveal(5, rows, votes)))
    out = tmp_path / "ds"
    D.main(["--reveals-dir", str(d), "--out", str(out), "--hold", "0"])
    head = tmp_path / "h.npz"
    res = subprocess.run([sys.executable, "scripts/train_head.py", "--v6", "--matrix", str(out), "--epochs", "5",
                          "--hidden-units", "8", "--lam", "12", "--output", str(head)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    with np.load(head, allow_pickle=False) as z:
        assert list(z["models"]) == ["a@low", "b@high"]


def test_leaderboard_and_d29_gap(tmp_path):
    gen, tag = _row(1), _row(2, "public:demo")
    votes = []
    for r, hy, by in ((gen, 1, 0), (tag, 0, 0)):
        for ck in ("c1", "c2", "c3"):
            votes += [_vote(r["qid"], "h@x", ck, hy, 0), _vote(r["qid"], "b@x", ck, by, 0)]
    seat = {"holder": {"head_sha256": "ab" * 32, "hotkey": "hk", "coldkey": "ck", "url": "https://x/h.npz"},
            "b_star": "b@x", "L_num": 12, "L_den": 1,
            "items": [{"qid": gen["qid"], "holder_entry": "h@x", "b_star_entry": "b@x"},
                      {"qid": tag["qid"], "holder_entry": "h@x", "b_star_entry": "b@x"}]}
    d = tmp_path / "rev"
    d.mkdir()
    (d / "e3.json").write_text(json.dumps(_reveal(3, [gen, tag], votes, seat)))
    out = tmp_path / "lb.json"
    assert LB.main(["--reveals-dir", str(d), "--out", str(out)]) == 0
    doc = json.loads(out.read_text())
    cur = doc["current"]
    assert cur["holder_minus_bstar_pt"] == 50.0
    assert cur["pick_shares"] == {"h@x": 1.0}
    assert cur["links"]["reveal"].endswith("/e00000003/reveal.json")
    assert doc["d29"]["generated_pt"] == 100.0 and doc["d29"]["tagged_pt"] == 0.0 and doc["d29"]["gap_pt"] == 100.0


def test_dataset_carries_its_question_rows_and_the_store_layout(tmp_path):
    import hashlib
    r0, r1 = _row(0), _row(1)
    votes = [_vote(r0["qid"], "a@low", "c1", 1, 100), _vote(r1["qid"], "a@low", "c1", 0, 5,
                                                            failed=True)]
    d = tmp_path / "rev"
    d.mkdir()
    (d / "e1.json").write_text(json.dumps(_reveal(1, [r0, r1], votes)))
    out, store = tmp_path / "ds", tmp_path / "store"
    assert D.main(["--reveals-dir", str(d), "--out", str(out), "--hold", "0",
                   "--store-dir", str(store), "--netuid", "70"]) == 0
    man = json.loads((out / "dataset_manifest.json").read_text())
    qtext = (out / "questions.jsonl").read_bytes()
    assert man["questions_sha256"] == hashlib.sha256(qtext).hexdigest()
    got = [json.loads(ln) for ln in qtext.decode().splitlines()]
    assert got == [r0]                       # only qids with a row; canonical, sorted by qid
    dest = store / "70" / "v6" / "dataset"
    assert (dest / "dataset_manifest.json").read_bytes() == (out / "dataset_manifest.json").read_bytes()
    for field, name, ext in (("rows_sha256", "rows.jsonl", "jsonl"),
                             ("embeddings_sha256", "embeddings.npz", "npz"),
                             ("questions_sha256", "questions.jsonl", "jsonl")):
        assert (dest / f"{man[field]}.{ext}").read_bytes() == (out / name).read_bytes()
