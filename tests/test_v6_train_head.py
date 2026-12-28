"""scripts/train_head.py --v6 and scripts/v6/train_lib.py: the schema section 4 head file,
warm start, coverage calibration and the same-question paired loss."""
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from fugal_subnet.v6 import constants as K
from scripts.v6 import train_lib as tl

KEYS = {"W1", "b1", "W2", "b2", "models", "lam", "input_spec", "backbone_revision", "provenance"}


def _run(*args):
    return subprocess.run([sys.executable, "scripts/train_head.py", *args], capture_output=True, text=True)


def test_v6_synthetic_head_and_init(tmp_path):
    h = tmp_path / "h.npz"
    r = _run("--v6", "--synthetic", "--n-questions", "40", "--epochs", "5", "--hidden-units", "16",
             "--lam", "12", "--output", str(h))
    assert r.returncode == 0, r.stderr
    z = tl.load_head_v6(h)
    assert set(z) == KEYS and z["W1"].shape == (16, 1024) and str(z["input_spec"]) == K.INPUT_SPEC
    h2 = tmp_path / "h2.npz"
    r = _run("--v6", "--synthetic", "--n-questions", "40", "--epochs", "1", "--hidden-units", "16",
             "--lam", "12", "--init", str(h), "--output", str(h2), "--no-calibrate", "--lr", "1e-9")
    assert r.returncode == 0, r.stderr
    z2 = tl.load_head_v6(h2)
    assert np.allclose(z2["W1"], z["W1"], atol=1e-5)          # warm start carried W1 over


def test_v6_rejects_wrong_init_shape(tmp_path):
    h = tmp_path / "h.npz"
    assert _run("--v6", "--synthetic", "--n-questions", "30", "--epochs", "2", "--hidden-units", "8",
                "--lam", "1", "--output", str(h)).returncode == 0
    r = _run("--v6", "--synthetic", "--n-questions", "30", "--epochs", "2", "--hidden-units", "16",
             "--lam", "1", "--init", str(h), "--output", str(tmp_path / "x.npz"))
    assert r.returncode != 0 and "--init head has W1" in r.stderr


def test_v5_and_legacy_paths_unchanged(tmp_path):
    r = _run("--synthetic", "--models", "a", "b", "--v5", "--epochs", "2", "--output", str(tmp_path / "v5.npz"))
    assert r.returncode == 0, r.stderr
    r = _run("--synthetic", "--output", str(tmp_path / "x.npz"))
    assert r.returncode != 0 and "--models is required" in r.stderr


def test_write_head_enforces_caps_rows_and_lam(tmp_path):
    rng = np.random.default_rng(0)
    arr = {"W1": rng.normal(size=(4, 1024)).astype(np.float32) * 0.01, "b1": np.zeros(4, np.float32),
           "W2": rng.normal(size=(2, 4)).astype(np.float32) * 0.1, "b2": np.zeros(2, np.float32)}
    from fugal_subnet.v6 import backbone
    kw = dict(spec="v6:W=2048:pool=mean:extra=0", backbone_revision=backbone.REVISION,
              provenance="{}")
    tl.write_head_v6(tmp_path / "ok.npz", arr, ["a@low", "b@low"], 12, **kw)
    with pytest.raises(ValueError):
        tl.write_head_v6(tmp_path / "x.npz", arr, ["a@low", "b@low"], 0, **kw)
    with pytest.raises(ValueError):
        tl.write_head_v6(tmp_path / "x.npz", dict(arr, W1=arr["W1"] * 1e4), ["a@low", "b@low"], 1, **kw)
    with pytest.raises(ValueError):
        tl.write_head_v6(tmp_path / "x.npz", arr, ["a@low", "a@low"], 1, **kw)


def test_paired_loss_prefers_the_right_entry():
    y = torch.tensor([[1.0, 0.0]])
    m = torch.tensor([[True, True]])
    good = tl.paired_loss(torch.tensor([[2.0, -2.0]]), y, m)
    bad = tl.paired_loss(torch.tensor([[-2.0, 2.0]]), y, m)
    assert good < bad
    assert tl.paired_loss(torch.tensor([[1.0, 1.0]]), torch.tensor([[1.0, 1.0]]), m) == 0


def test_exam_rows_do_not_set_base_rates():
    """An entry labelled only on exam questions (selected toward disagreement) where it is
    usually wrong: with the paired loss and no exam BCE its absolute odds are not dragged
    to zero the way plain BCE on those rows would."""
    rng = np.random.default_rng(1)
    n = 200
    X = rng.normal(size=(n, 1024)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Y = np.full((n, 2), np.nan, np.float32)
    cov = np.zeros((n, 2), bool)
    Y[:100, 0] = rng.random(100) < 0.8        # coverage: entry 0 right 80% of the time
    cov[:100, 0] = True
    Y[:100, 1] = rng.random(100) < 0.8        # coverage: entry 1 right 80% too
    cov[:100, 1] = True
    Y[100:, 0], Y[100:, 1] = 1, 0             # exam: disagreements where entry 1 lost
    d = tl.Data([str(i) for i in range(n)], ["e0", "e1"], X, Y, cov, np.zeros((n, 2)))
    tr, va = np.arange(0, n, 2), np.arange(1, n, 2)
    paired, _, _ = tl.fit_v6(d, tr, va, hidden=8, epochs=150, seed=0)
    biased, _, _ = tl.fit_v6(d, tr, va, hidden=8, epochs=150, seed=0, pair_weight=0.0, exam_bce_weight=1.0)
    p_pair = tl.sigmoid(tl.logits(paired, X[:100]))[:, 1].mean()
    p_bias = tl.sigmoid(tl.logits(biased, X[:100]))[:, 1].mean()
    assert p_pair > p_bias + 0.1


def test_calibration_moves_toward_coverage_rates():
    rng = np.random.default_rng(2)
    n = 300
    X = rng.normal(size=(n, 1024)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Y = (rng.random((n, 1)) < 0.9).astype(np.float32)
    d = tl.Data([str(i) for i in range(n)], ["e0"], X, Y, np.ones((n, 1), bool), np.zeros((n, 1)))
    arr = {"W1": np.zeros((4, 1024), np.float32), "b1": np.ones(4, np.float32),
           "W2": np.full((1, 4), 0.1, np.float32), "b2": np.array([-2.0], np.float32)}
    cal, rep = tl.calibrate_on_coverage(arr, d, np.arange(n))
    assert abs(tl.sigmoid(tl.logits(cal, X)).mean() - 0.9) < 0.03
    assert "e0" in rep


def test_the_starter_train_py_fits_the_script_limit_and_trains(tmp_path):
    """D31: the starter recipe is a small script over the image's training library."""
    from pathlib import Path

    from fugal_subnet.tee import trainer
    from fugal_subnet.v6 import head as V6H

    src = (Path(__file__).resolve().parents[1] / "scripts" / "v6" / "train.py").read_bytes()
    assert trainer.check_script(src) == src
    rng = np.random.default_rng(3)
    ds = tmp_path / "ds"
    ds.mkdir()
    rows, qids = [], []
    for i in range(30):
        q = f"{i:064x}"
        qids.append(q)
        for e in ("a/m@low", "b/m@high"):
            rows.append({"qid": q, "family": "chat", "source": "generated", "entry": e,
                         "y": int(rng.integers(0, 2)), "cost_nd": 1000, "prompt_tokens": 10,
                         "completion_tokens": 5, "origin": "coverage" if i % 2 else "exam",
                         "batch_id": "b", "epoch": 1})
    (ds / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    v = rng.normal(size=(30, 1024)).astype("<f4")
    with open(ds / "embeddings.npz", "wb") as f:
        np.savez(f, qid=np.asarray(qids), emb=v)
    (ds / "dataset_manifest.json").write_text(json.dumps(
        {"rows_file": "rows.jsonl", "embeddings_file": "embeddings.npz"}))
    out = tmp_path / "head.npz"
    res = subprocess.run([sys.executable, "-I",
                          str(Path(__file__).resolve().parents[1] / "scripts" / "v6" / "train.py"),
                          "--matrix", str(ds), "--output", str(out), "--seed", "0",
                          "--epochs", "3", "--hidden", "4"],
                         capture_output=True, text=True, cwd=tmp_path,
                         env={"PYTHONPATH": str(Path(__file__).resolve().parents[1])})
    assert res.returncode == 0, res.stderr[-2000:]
    V6H.load(out.read_bytes())
    # a fixed seed reproduces the head byte for byte
    out2 = tmp_path / "head2.npz"
    from fugal_subnet.v6 import trainlib
    trainlib.train(ds, out2, seed=0, epochs=3, hidden=4)
    assert out.read_bytes() == out2.read_bytes()
