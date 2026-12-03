"""scripts/add_model_row.py: add a new menu entry's row to an existing head in one step.

Every model call is mocked (no network, no key, no spend); the pool, the grader and the
embedder are synthetic. Checks: the dry run calls nothing and reads no key, the live run
writes a head the validators' loader reads (v2 rules) with every old row bit for bit and
the new row within its cap, for a linear and a format-2 head; the spend ceiling holds; the
calls are the TD's; the key is never printed.
"""
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest

from fugal_subnet import exam_v5, head_eval, head_v2
from fugal_subnet.benchmarks import arena_sets
from fugal_subnet.tee import td_v5

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("add_model_row", ROOT / "scripts/add_model_row.py")
amr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(amr)

ENTRIES = ["lab-a/one@low", "lab-b/two@high", "lab-c/three"]
NEW_MODEL, NEW_HOSTS = "lab-new/fresh", "host-x"
NEW_ENTRY = "lab-new/fresh@medium"
SECRET = "sk-or-v1-THIS-MUST-NEVER-APPEAR"


def _unit(seed):
    h = np.random.RandomState(seed).standard_normal(1024)
    return (h / np.linalg.norm(h)).astype(np.float32)


DIRECTION = _unit(99)


def pool(n_per=120):
    """A synthetic v5 pool over the exam mix's datasets; a few code questions."""
    out = []
    for d in sorted(arena_sets.weights_ppm())[:6]:
        for i in range(n_per):
            qid = f"{d}-{i:03d}"
            meta = {"ra_dataset": d}
            if i % 13 == 0:
                meta["checker"] = {"kind": "tests"}
            out.append({"question_id": qid, "prompt": f"Answer: {qid}?", "route_text": qid,
                        "gold": "A", "grader_id": "letter_mcq", "benchmark": d, "metadata": meta})
    return out


POOL = pool()


def _bit(text):
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def embed(texts):
    """Unit embeddings that lean along DIRECTION where the new model is right."""
    out = []
    for t in texts:
        h = _unit(_bit(t)).astype(np.float64) + (0.5 if _bit(t) % 2 else -0.5) * DIRECTION
        out.append(h / np.linalg.norm(h))
    return np.asarray(out, dtype=np.float32)


def truth(q):
    return bool(_bit(q["route_text"]) % 2)


class Calls:
    def __init__(self, billed=0.001):
        self.n, self.billed, self.bodies = 0, billed, []

    def __call__(self, request, q):
        self.n += 1
        self.bodies.append(amr.body_for(request, q))
        return ("RIGHT" if truth(q) else "WRONG"), self.billed


def grade(q, text):
    return td_v5.Y_SCALE if text == "RIGHT" else 0


def linear_head(tmp):
    rs = np.random.RandomState(1)
    W = rs.standard_normal((len(ENTRIES), 1024)) * 0.05
    b = rs.standard_normal(len(ENTRIES))
    z = head_v2.make_head_linear(W, b, ENTRIES, "test-only", 5.0)
    return _write(tmp / "lin.npz", z)


def mlp_head(tmp):
    rs = np.random.RandomState(2)
    W1 = rs.standard_normal((16, 1024))
    W1 *= 2.5 / np.linalg.norm(W1, axis=1, keepdims=True)
    W2 = rs.standard_normal((len(ENTRIES), 16)) * 0.3
    z = head_v2.make_head_v2(W1, np.zeros(16), W2, np.zeros(len(ENTRIES)), ENTRIES,
                             "test-only", 5.0)
    return _write(tmp / "mlp.npz", z)


def _write(path, z):
    buf = io.BytesIO()
    np.savez(buf, **z)
    path.write_bytes(buf.getvalue())
    return path


def run(argv, calls=None, keys=None):
    lines = []
    key_reads = keys if keys is not None else []

    def key_reader():
        key_reads.append(1)
        return SECRET
    code = amr.main(argv, call=calls, embed=embed, pool=POOL, grade=grade,
                    key_reader=key_reader, log=lines.append)
    return code, "\n".join(lines), key_reads


def base(head, *extra):
    return ["--head", str(head), "--model", NEW_MODEL, "--hosts", NEW_HOSTS,
            "--reasoning", "effort=medium", "--max-tokens", "4000", *extra]


def test_dry_run_calls_nothing_and_reads_no_key(tmp_path):
    calls = Calls()
    code, out, keys = run(base(linear_head(tmp_path), "--price-in", "1", "--price-out", "4"),
                          calls=calls)
    assert code == 0, out
    assert calls.n == 0 and keys == []
    assert "DRY RUN" in out and "expected ~$" in out and "worst case $" in out
    assert NEW_ENTRY in out
    assert not list(tmp_path.glob("*.plus.npz"))


def test_the_sample_is_the_exam_draw_without_code(tmp_path):
    key = amr.sample_key(NEW_ENTRY, 0)
    got = amr.draw_sample(POOL, 60, key, exclude_code=True)
    assert not any(amr.is_code(q) for q in got)
    by = {}
    for q in POOL:
        if not amr.is_code(q):
            by.setdefault(q["metadata"]["ra_dataset"], []).append(q["question_id"])
    assert [q["question_id"] for q in got] == exam_v5.draw_exam(key, by, arena_sets.weights_ppm(), 60)
    assert amr.draw_sample(POOL, 60, amr.sample_key(NEW_ENTRY, 1), exclude_code=True) != got


def test_the_call_is_the_tds(tmp_path):
    req = amr.build_request(NEW_MODEL, [NEW_HOSTS], {"effort": "medium"}, 4000)
    assert req == {"model": NEW_MODEL, "max_tokens": 4000, "reasoning": {"effort": "medium"},
                   "provider": {"order": [NEW_HOSTS], "allow_fallbacks": False}}
    q = POOL[1]
    body = json.loads(amr.body_for(req, q))
    from fugal_subnet import config
    assert body["messages"] == [{"role": "system", "content": config.HARNESS_SYSTEM_PROMPT_V3},
                                {"role": "user", "content": q["prompt"]}]
    assert {k: v for k, v in body.items() if k != "messages"} == req


@pytest.mark.parametrize("which", ["linear", "format2"])
def test_live_appends_one_row_the_validators_read(tmp_path, which):
    src = linear_head(tmp_path) if which == "linear" else mlp_head(tmp_path)
    out = tmp_path / "new.npz"
    calls = Calls()
    code, log, keys = run(base(src, "--live", "--price-in", "0.1", "--price-out", "0.4",
                               "--sample", "120", "--out", str(out)), calls=calls)
    assert code == 0, log
    assert calls.n == 120 and keys == [1]
    assert SECRET not in log
    old = head_eval.load_head_v4(src.read_bytes(), v2_rules=True)
    new = head_eval.load_head_v4(out.read_bytes(), v2_rules=True)
    assert new.models == ENTRIES + [NEW_ENTRY]
    if which == "linear":
        assert new.mlp is None
        assert np.array_equal(new.W[:-1], old.W) and np.array_equal(new.b[:-1], old.b)
        assert new.W.dtype == old.W.dtype
        row, cap = new.W[-1], head_v2.ROW_NORM_CAP_LINEAR
        X = embed([q["route_text"] for q in POOL])
    else:
        assert new.W is None
        for k in ("W1", "b1"):
            assert np.array_equal(getattr(new.mlp, k), getattr(old.mlp, k))
        assert np.array_equal(new.mlp.W2[:-1], old.mlp.W2)
        assert np.array_equal(new.mlp.b2[:-1], old.mlp.b2)
        row, cap = new.mlp.W2[-1], head_v2.ROW_NORM_CAP_HIDDEN
        X = np.array([head_v2.activations_exact(new.mlp, h)
                      for h in embed([q["route_text"] for q in POOL])])
    assert head_v2.row_over_cap(row[None, :], cap) is None
    assert np.linalg.norm(row) > 0
    # The row learned something: it ranks the questions the new model gets right higher.
    if which == "linear":
        z = X @ new.W[-1].astype(np.float64) + float(new.b[-1])
    else:
        z = X @ new.mlp.W2[-1].astype(np.float64) + float(new.mlp.b2[-1])
    right = np.array([truth(q) for q in POOL])
    assert z[right].mean() > z[~right].mean()
    prov = json.loads(str(new.success["provenance"]))
    assert prov["add_model_row"]["entry"] == NEW_ENTRY and prov["from"] == "test-only"
    # The labels file lets a second fit reuse the calls.
    labels = out.with_suffix(".labels.json")
    again = tmp_path / "again.npz"
    calls2 = Calls()
    code, log, keys = run(base(src, "--labels", str(labels), "--out", str(again)), calls=calls2)
    assert code == 0, log
    assert calls2.n == 0 and keys == []
    re = head_eval.load_head_v4(again.read_bytes(), v2_rules=True)
    assert re.models == new.models                       # the same labels fit the same row
    if which == "linear":
        assert np.array_equal(re.W, new.W) and np.array_equal(re.b, new.b)
    else:
        assert np.array_equal(re.mlp.W2, new.mlp.W2) and np.array_equal(re.mlp.b2, new.mlp.b2)


def test_the_spend_ceiling_holds(tmp_path):
    calls = Calls(billed=0.30)
    # Worst case a call: ~prompt + 4000 tokens at $100/M out = $0.40+. A call starts only
    # while what was billed so far plus its worst case fits under $2.
    code, log, _ = run(base(linear_head(tmp_path), "--live", "--price-in", "1",
                            "--price-out", "100", "--concurrency", "1", "--max-usd", "2"),
                       calls=calls)
    assert calls.n == 6 and calls.n * 0.30 <= 2.0
    assert "the ceiling stopped the rest" in log
    assert code == 2 and "at least" in log           # too few labels to fit: refused, nothing written
    assert not list(tmp_path.glob("*.plus.npz"))


def test_refusals(tmp_path):
    lin = linear_head(tmp_path)
    code, log, keys = run(base(lin, "--live"), calls=Calls())
    assert code == 2 and "--price-in" in log and keys == []
    code, log, _ = run(["--head", str(lin), "--model", "lab-a/one", "--hosts", "h",
                        "--reasoning", "effort=low"], calls=Calls())
    assert code == 2 and "already has a row" in log
    bad = tmp_path / "bad.npz"
    rs = np.random.RandomState(3)
    W = rs.standard_normal((len(ENTRIES), 1024))          # rows far over the linear cap
    z = dict(np.load(lin, allow_pickle=False))
    z["W"] = W.astype(np.float32)
    _write(bad, z)
    code, log, _ = run(base(bad), calls=Calls())
    assert code == 2 and "v2 rules" in log
