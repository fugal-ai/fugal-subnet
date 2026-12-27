"""Review round 2 (#3, #13, #15): the day-one D28 dataset seeded from the pilot's labels, the
extra inputs carried in it, the dataset window, and train_head.py --v6 taking its input spec
from the pilot or the v6 constants. $0: the pilot runs in mock mode."""
import json
import subprocess
import sys

import numpy as np
import pytest

from fugal_subnet.v6 import backbone, trainlib
from fugal_subnet.v6 import constants as K
from scripts.v6 import build_dataset as BD
from scripts.v6 import pilot as P


@pytest.fixture(scope="module")
def pilot_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("pilot")
    out = d / "p.json"
    assert P.main(["--mock", "--questions", "30", "--epochs", "5", "--out", str(out),
                   "--emb-out", str(d / "emb.npz")]) == 0
    return d, json.loads(out.read_text())


def _emb_at_constants(d):
    """The pilot's embeddings, filed at the constants' window (the mock pilot may pick
    another): what the real pilot writes once the constants are set from it."""
    with np.load(d / "emb.npz", allow_pickle=False) as z:
        q, e = z["qid"], z["emb"]
    path = d / "emb-k.npz"
    np.savez(path, qid=q, emb=e, w_tokens=np.asarray(K.W_TOKENS), pooling=np.asarray(K.POOLING),
             backbone_revision=np.asarray(backbone.REVISION))
    return path


def test_day_one_dataset_from_the_pilot_trains_a_head(pilot_run, tmp_path):
    d, res = pilot_run
    out = tmp_path / "ds"
    from tests.test_v6_build_batch import _key
    key = _key(tmp_path)
    assert BD.main(["--pilot-raw", str(d / "p.json.labels.json"), "--pilot-emb",
                    str(_emb_at_constants(d)), "--out", str(out), "--sign-key", str(key),
                    "--store-dir", str(tmp_path / "store"), "--netuid", "70"]) == 0
    man = json.loads((out / "dataset_manifest.json").read_text())
    assert man["source"] == "pilot" and man["exam_rows"] == 0 and man["questions"] == 30
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert {r["origin"] for r in rows} == {"coverage"} and {r["epoch"] for r in rows} == {0}
    assert all(r["y"] in (0, 1) and r["cost_nd"] > 0 for r in rows)
    qs = [json.loads(x) for x in (out / "questions.jsonl").read_text().splitlines()]
    assert len(qs) == 30 and qs == sorted(qs, key=lambda q: q["qid"])
    # the TD's check of a fetched dataset accepts it under its signer
    from cryptography.hazmat.primitives import serialization

    from tests.test_v6_build_batch import B as BB
    pub = BB.load_signing_key(str(key)).public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    from fugal_subnet.tee import trainer as T
    files = {n: (out / n).read_bytes() for n in ("rows.jsonl", "embeddings.npz", "dataset_manifest.json")}
    assert len(T.dataset_sha256(files, signers=(pub,))) == 64
    rep = trainlib.train(out, tmp_path / "h.npz", epochs=3, hidden=8)
    assert rep["questions"] == 30


def test_day_one_dataset_refuses_embeddings_off_the_constants(pilot_run, tmp_path):
    d, _res = pilot_run
    with np.load(d / "emb.npz", allow_pickle=False) as z:
        q, e = z["qid"], z["emb"]
    other = 1024 if K.W_TOKENS != 1024 else 2048
    bad = tmp_path / "bad.npz"
    np.savez(bad, qid=q, emb=e, w_tokens=np.asarray(other), pooling=np.asarray(K.POOLING),
             backbone_revision=np.asarray(backbone.REVISION))
    with pytest.raises(SystemExit, match="constants"):
        BD.main(["--pilot-raw", str(d / "p.json.labels.json"), "--pilot-emb", str(bad),
                 "--out", str(tmp_path / "x")])


def test_extra_inputs_ride_in_the_dataset(pilot_run, tmp_path, monkeypatch):
    d, _res = pilot_run
    out = tmp_path / "ds"
    assert BD.main(["--pilot-raw", str(d / "p.json.labels.json"), "--pilot-emb",
                    str(_emb_at_constants(d)), "--out", str(out)]) == 0
    rows, emb, _ = trainlib.load_dataset(out, extra=3)
    assert {v.shape for v in emb.values()} == {(1027,)}
    monkeypatch.setattr(K, "EXTRA_INPUTS", 3)
    rows, emb, _ = trainlib.load_dataset(out)
    assert {v.shape for v in emb.values()} == {(1027,)}


def test_dataset_keeps_a_window_of_epochs():
    assert BD.WINDOW_EPOCHS > 0
    import inspect
    assert "--window-epochs" in inspect.getsource(BD.main)


def _run(*args):
    return subprocess.run([sys.executable, "scripts/train_head.py", *args], capture_output=True,
                          text=True)


def test_train_head_v6_takes_the_spec_from_the_constants_or_the_pilot(tmp_path):
    h = tmp_path / "h.npz"
    r = _run("--v6", "--synthetic", "--n-questions", "30", "--epochs", "2", "--hidden-units", "8",
             "--lam", "1", "--output", str(h))
    assert r.returncode == 0, r.stderr
    assert str(trainlib.load_head(h)["input_spec"]) == K.INPUT_SPEC
    pilot = tmp_path / "pilot.json"
    pilot.write_text(json.dumps({"head_inputs": {"input_spec": "v6:W=1024:pool=tail:extra=0"}}))
    r = _run("--v6", "--synthetic", "--n-questions", "30", "--epochs", "2", "--hidden-units", "8",
             "--lam", "1", "--pilot-out", str(pilot), "--output", str(h))
    assert r.returncode == 0, r.stderr
    assert str(trainlib.load_head(h)["input_spec"]) == "v6:W=1024:pool=tail:extra=0"
    assert "differs from the v6 constants" in r.stderr or K.INPUT_SPEC.endswith("tail:extra=0")
    r = _run("--v6", "--synthetic", "--n-questions", "30", "--epochs", "2", "--hidden-units", "8",
             "--lam", "1", "--pilot-out", str(pilot), "--window", "2048", "--output", str(h))
    assert r.returncode != 0 and "contradicts" in r.stderr
