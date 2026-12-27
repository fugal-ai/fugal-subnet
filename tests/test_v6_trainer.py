"""Protocol v6 in-box training (fugal_subnet/tee/trainer.py, design D31): the script limit,
staging and re-hashing of inputs, the run under limits with fixed seeds, the miner's read
of the head, and the trainer's own sandbox check."""
import base64
import hashlib
import json
import os
import re
import zlib
from pathlib import Path

import pytest

from fugal_subnet.tee import trainer as T

TEST_SIGNER_SEED = hashlib.sha256(b"fugal-v6-test-dataset-signer").digest()   # tests only


def _signer():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    return Ed25519PrivateKey.from_private_bytes(TEST_SIGNER_SEED)


@pytest.fixture(autouse=True)
def _pinned_test_signer(monkeypatch):
    """The datasets here are signed by a test key, pinned for these tests only."""
    from cryptography.hazmat.primitives import serialization

    from fugal_subnet.v6 import constants as K
    pub = _signer().public_key().public_bytes(serialization.Encoding.Raw,
                                              serialization.PublicFormat.Raw).hex()
    monkeypatch.setattr(K, "BATCH_SIGNERS", (pub,))


def dataset(rows=None, signed=True):
    from fugal_subnet.v6 import dataset as D28
    rows_b = rows if rows is not None else b'{"qid": "' + b"a" * 64 + b'", "entry": "x/y@low", "y": 1}\n'
    emb = b"EMB" * 10
    man = {"format": "fugal-dataset-v6", "rows_sha256": hashlib.sha256(rows_b).hexdigest(),
           "embeddings_sha256": hashlib.sha256(emb).hexdigest()}
    if signed:
        man = D28.sign_manifest(man, _signer())
    return {"rows.jsonl": rows_b, "embeddings.npz": emb,
            "dataset_manifest.json": json.dumps(man).encode()}


def test_only_a_signed_dataset_is_an_input():
    """D31: a recipe trains on the published dataset only (signed by a pinned signer)."""
    with pytest.raises(T.JobRefused, match="signed"):
        T.dataset_sha256(dataset(signed=False))
    d = dataset()
    man = json.loads(d["dataset_manifest.json"])
    man["rows_sha256"] = man["rows_sha256"]          # unchanged, but re-signed by another key
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from fugal_subnet.v6 import dataset as D28
    other = D28.sign_manifest({k: v for k, v in man.items() if k not in ("signer", "signature")},
                              Ed25519PrivateKey.from_private_bytes(b"\x05" * 32))
    with pytest.raises(T.JobRefused, match="signed"):
        T.dataset_sha256(dict(d, **{"dataset_manifest.json": json.dumps(other).encode()}))
    T.dataset_sha256(d)


# A train.py that writes a head derived from its inputs and from the seeded RNGs.
TRAIN_PY = b'''
import argparse, hashlib, random
ap = argparse.ArgumentParser()
ap.add_argument("--matrix"); ap.add_argument("--init"); ap.add_argument("--day0")
ap.add_argument("--output"); ap.add_argument("--seed", type=int)
a = ap.parse_args()
h = hashlib.sha256(open(a.matrix + "/rows.jsonl", "rb").read())
if a.init:
    h.update(open(a.init, "rb").read())
if a.day0:
    h.update(open(a.day0, "rb").read())
h.update(repr(random.random()).encode())
open(a.output, "wb").write(h.digest() * 4)
'''


# ---------- the script limit ----------

def test_script_limit_accepts_a_small_script():
    assert T.check_script(TRAIN_PY) == TRAIN_PY


def test_script_over_16k_is_refused():
    big = b"# " + b"x" * T.TRAIN_PY_MAX_BYTES
    with pytest.raises(T.ScriptRefused, match="bytes; at most"):
        T.check_script(big)


def test_script_over_4k_compressed_is_refused():
    rnd = base64.b64encode(os.urandom(6000))[:8000]
    src = b"DATA = '" + rnd + b"'\n"
    assert len(src) <= T.TRAIN_PY_MAX_BYTES
    assert len(zlib.compress(src, 9)) > T.TRAIN_PY_MAX_ZLIB
    with pytest.raises(T.ScriptRefused, match="zlib"):
        T.check_script(src)


def test_script_exactly_at_the_limits_passes():
    src = b"#" * (T.TRAIN_PY_MAX_BYTES - 1) + b"\n"
    assert len(src) == T.TRAIN_PY_MAX_BYTES and T.check_script(src)


@pytest.mark.parametrize("src", [b"", b"def (:\n", b"x = 1\x00\n", b"\xff\xfe = 1\n", "x = 1"])
def test_script_malformed_is_refused(src):
    with pytest.raises(T.ScriptRefused):
        T.check_script(src)


# ---------- the dataset ----------

def test_dataset_hash_is_the_manifest_hash_after_checks():
    d = dataset()
    assert T.dataset_sha256(d) == hashlib.sha256(d["dataset_manifest.json"]).hexdigest()
    bad = dict(d, **{"rows.jsonl": b"tampered\n"})
    with pytest.raises(T.JobRefused, match="rows.jsonl"):
        T.dataset_sha256(bad)
    with pytest.raises(T.JobRefused):
        T.dataset_sha256({"rows.jsonl": b""})


def test_dataset_qids():
    rows = b'{"qid": "' + b"b" * 64 + b'"}\n{"qid": "' + b"a" * 64 + b'"}\n{"qid": "' + b"b" * 64 + b'"}\n'
    assert T.dataset_qids(rows) == ["a" * 64, "b" * 64]


# ---------- staging and running ----------

def stage(tmp_path, **kw):
    Path(tmp_path).mkdir(parents=True, exist_ok=True)
    return T.stage_job(tmp_path, kw.pop("train_py", TRAIN_PY), dataset(), **kw)


def test_stage_writes_inputs_read_only_for_the_trainer(tmp_path):
    inputs = stage(tmp_path, init_head=b"HEAD", day0=b'{"qid": 1}\n')
    jin = tmp_path / "in" / inputs.job_id
    assert oct(os.stat(jin).st_mode & 0o7777) == "0o755"
    assert oct(os.stat(jin / "train.py").st_mode & 0o7777) == "0o644"
    assert oct(os.stat(tmp_path / "out").st_mode & 0o7777) == "0o755"
    jout = tmp_path / "out" / inputs.job_id
    assert oct(os.stat(jout).st_mode & 0o7777) == "0o777" and not os.listdir(jout)
    doc = json.loads((jin / "job.json").read_text())
    assert re.fullmatch(r"[0-9a-f]{32}", doc["nonce"]) and doc["nonce"] == inputs.nonce
    assert doc["train_py_sha256"] == hashlib.sha256(TRAIN_PY).hexdigest()
    assert doc["init_head_sha256"] == hashlib.sha256(b"HEAD").hexdigest()
    assert T.load_job(tmp_path, inputs.job_id)[0] == inputs
    assert T.pending_jobs(tmp_path) == [inputs.job_id]


def test_job_id_follows_the_inputs(tmp_path):
    a = stage(tmp_path / "a")
    b = stage(tmp_path / "b", day0=b"x\n")
    assert a.job_id != b.job_id


def test_a_changed_input_after_staging_is_refused(tmp_path):
    inputs = stage(tmp_path)
    p = tmp_path / "in" / inputs.job_id / "dataset" / "embeddings.npz"
    p.write_bytes(b"other")
    with pytest.raises(T.JobRefused):
        T.load_job(tmp_path, inputs.job_id)


def test_a_planted_optional_input_is_refused(tmp_path):
    inputs = stage(tmp_path)
    jin = tmp_path / "in" / inputs.job_id
    (jin / "day0.jsonl").write_bytes(b"planted\n")
    with pytest.raises(T.JobRefused, match="do not match"):
        T.load_job(tmp_path, inputs.job_id)


def test_run_job_produces_a_reproducible_head(tmp_path):
    heads = []
    for k in range(2):
        root = tmp_path / str(k)
        inputs = stage(root, init_head=b"INIT")
        result = T.run_job(root, inputs.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
        assert result["exit_code"] == 0
        head = T.collect_head(root, inputs, timeout_s=1)
        assert head and result["head_sha256"] == hashlib.sha256(head).hexdigest()
        heads.append(head)
    assert heads[0] == heads[1], "fixed seeds: the same inputs give the same head"


def test_run_job_once_only(tmp_path):
    inputs = stage(tmp_path)
    T.run_job(tmp_path, inputs.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    with pytest.raises(T.JobRefused, match="already ran"):
        T.run_job(tmp_path, inputs.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    assert T.pending_jobs(tmp_path) == []


def _script(body: bytes) -> bytes:
    return (b"import argparse, os\nap = argparse.ArgumentParser()\n"
            b"[ap.add_argument(f) for f in ('--matrix', '--init', '--day0', '--output', '--seed')]\n"
            b"a = ap.parse_args()\n" + body)


def test_job_ids_are_fresh_even_for_the_same_inputs(tmp_path):
    a = stage(tmp_path / "a")
    b = stage(tmp_path / "b")
    assert a.job_id != b.job_id and a.nonce != b.nonce
    assert {a.train_py_sha256, a.matrix_sha256} == {b.train_py_sha256, b.matrix_sha256}


def test_a_folder_made_ahead_for_a_job_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(T.secrets, "token_hex", lambda n: "ab" * n)
    first = stage(tmp_path / "x")
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / first.job_id).mkdir()
    (tmp_path / "out" / first.job_id / "result.json").write_text("{}")
    # an output folder with no open job is removed before staging: the job's folder is new
    again = stage(tmp_path)
    assert again.job_id == first.job_id
    assert os.listdir(tmp_path / "out" / again.job_id) == []


def test_output_planted_for_another_job_is_wiped_and_never_read(tmp_path):
    # Job A writes a head and a result under a folder named like a job, as if for a later
    # job; the later job gets a fresh id, the planted files are gone before it runs, and
    # the miner reads the later job's own head.
    plant = _script(
        b"import json\nopen(a.output, 'wb').write(b'A')\n"
        b"out = os.path.dirname(os.path.dirname(a.output))\n"
        b"for d in os.listdir(out) + ['f' * 32]:\n"
        b"    p = os.path.join(out, d)\n"
        b"    os.makedirs(p, exist_ok=True)\n"
        b"    if p != os.path.dirname(a.output):\n"
        b"        open(os.path.join(p, 'head.npz'), 'wb').write(b'PLANTED')\n"
        b"        open(os.path.join(p, 'result.json'), 'w').write(json.dumps({'exit_code': 0}))\n")
    a = stage(tmp_path, train_py=plant)
    T.run_job(tmp_path, a.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    assert not os.listdir(tmp_path / "out" / ("f" * 32))
    assert T.collect_head(tmp_path, a, timeout_s=1) == b"A"
    b = stage(tmp_path)
    assert b.job_id != "f" * 32
    jout = tmp_path / "out" / b.job_id
    (jout / "head.npz").write_bytes(b"PLANTED")
    (jout / "result.json").write_text(json.dumps({"exit_code": 0, **b.echo(),
                                                   "head_sha256": hashlib.sha256(b"PLANTED").hexdigest()}))
    T.run_job(tmp_path, b.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    head = T.collect_head(tmp_path, b, timeout_s=1)
    assert head and head != b"PLANTED"


def test_leftover_work_is_wiped(tmp_path):
    src = _script(b"open('scratch.bin', 'wb').write(b'w' * 100)\nos.mkdir('deep')\n"
                  b"open(a.output, 'wb').write(b'H')\n"
                  b"open(os.path.join(os.path.dirname(a.output), 'extra'), 'w').write('x')\n")
    a = stage(tmp_path, train_py=src)
    T.run_job(tmp_path, a.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    assert sorted(os.listdir(tmp_path / "out" / a.job_id)) == ["head.npz", "result.json"]
    assert T.collect_head(tmp_path, a, timeout_s=1) == b"H"
    assert not (tmp_path / "in" / a.job_id).exists()
    assert not (tmp_path / "out" / a.job_id).exists()
    b = stage(tmp_path)
    T.run_job(tmp_path, b.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    assert os.listdir(tmp_path / "out") == [b.job_id]


def test_result_must_echo_the_job(tmp_path):
    for key, bad in (("nonce", "0" * 32), ("job_id", "1" * 32), ("matrix_sha256", "2" * 64),
                     ("head_sha256", "3" * 64)):
        root = tmp_path / key
        a = stage(root)
        T.run_job(root, a.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
        p = root / "out" / a.job_id / "result.json"
        good = json.loads(p.read_text())
        p.write_text(json.dumps({**good, key: bad}))
        assert T.collect_head(root, a, timeout_s=1) is None, key
        assert not (root / "out" / a.job_id).exists() and not (root / "in" / a.job_id).exists()


def test_jobs_run_one_at_a_time(tmp_path):
    a = stage(tmp_path / "a")
    with pytest.raises(T.JobRefused, match="may still be running"):
        stage(tmp_path / "a")
    assert T.open_jobs(tmp_path / "a") == [a.job_id]
    later = os.stat(tmp_path / "a" / "in" / a.job_id / "job.json").st_mtime \
        + T.TRAIN_WALL_SECS + T.STAGE_MARGIN_SECS + 1
    b = stage(tmp_path / "a", now=later)
    assert T.open_jobs(tmp_path / "a") == [b.job_id]
    assert T._JOB_LOCK.acquire(blocking=False)
    try:
        with pytest.raises(T.JobRefused, match="another job is running"):
            T.run_job(tmp_path / "a", b.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    finally:
        T._JOB_LOCK.release()


def test_a_job_staged_while_another_ran_is_refused(tmp_path):
    early = stage(tmp_path / "early")
    other = stage(tmp_path / "other")
    T.run_job(tmp_path / "other", other.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    with pytest.raises(T.JobRefused, match="staged while another job ran"):
        T.run_job(tmp_path / "early", early.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)


def test_child_environment_is_cleared(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-not-for-the-script")
    monkeypatch.setenv("FUGAL_API_KEY", "fk-not-for-the-script")
    src = (b"import argparse, os, json\nap = argparse.ArgumentParser()\n"
           b"[ap.add_argument(f) for f in ('--matrix', '--init', '--day0', '--output', '--seed')]\n"
           b"a = ap.parse_args()\nopen(a.output, 'w').write(json.dumps(dict(os.environ)))\n")
    inputs = stage(tmp_path, train_py=src)
    T.run_job(tmp_path, inputs.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    env = json.loads(T.collect_head(tmp_path, inputs, timeout_s=1))
    assert "OPENROUTER_API_KEY" not in env and "FUGAL_API_KEY" not in env
    assert env["PYTHONHASHSEED"] == str(T.TRAIN_SEED)
    assert env["OMP_NUM_THREADS"] == str(T.TRAIN_THREADS)


def test_cpu_limit_ends_a_script(tmp_path):
    src = b"while True:\n    pass\n"
    inputs = stage(tmp_path, train_py=src)
    r = T.run_job(tmp_path, inputs.job_id, cpu_secs=1, wall_secs=30, check_sandbox=False)
    assert r["exit_code"] != 0 and r["head_sha256"] == ""
    assert T.collect_head(tmp_path, inputs, timeout_s=1) is None


def test_wall_limit_ends_a_sleeping_script(tmp_path):
    src = b"import time\ntime.sleep(60)\n"
    inputs = stage(tmp_path, train_py=src)
    r = T.run_job(tmp_path, inputs.job_id, cpu_secs=60, wall_secs=1, check_sandbox=False)
    assert r["exit_code"] is None and r["wall_secs"] < 10


def test_a_failing_script_gives_no_head(tmp_path):
    inputs = stage(tmp_path, train_py=b"raise SystemExit(3)\n")
    r = T.run_job(tmp_path, inputs.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    assert r["exit_code"] == 3
    assert T.collect_head(tmp_path, inputs, timeout_s=1) is None


def test_trainer_output_symlink_is_not_followed(tmp_path):
    secret = tmp_path / "wallet-hotkey"
    secret.write_bytes(b"SECRET-KEY-MATERIAL")
    src = (b"import argparse, os\nap = argparse.ArgumentParser()\n"
           b"[ap.add_argument(f) for f in ('--matrix', '--init', '--day0', '--output', '--seed')]\n"
           b"a = ap.parse_args()\nos.symlink(" + repr(str(secret)).encode() + b", a.output)\n")
    inputs = stage(tmp_path, train_py=src)
    T.run_job(tmp_path, inputs.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    assert T.collect_head(tmp_path, inputs, timeout_s=1) is None


def test_trainer_output_fifo_does_not_block_the_miner(tmp_path):
    src = (b"import argparse, os\nap = argparse.ArgumentParser()\n"
           b"[ap.add_argument(f) for f in ('--matrix', '--init', '--day0', '--output', '--seed')]\n"
           b"a = ap.parse_args()\nos.mkfifo(a.output)\n")
    inputs = stage(tmp_path, train_py=src)
    T.run_job(tmp_path, inputs.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    assert T.collect_head(tmp_path, inputs, timeout_s=1) is None


def test_oversized_head_is_not_read(tmp_path):
    src = (b"import argparse\nap = argparse.ArgumentParser()\n"
           b"[ap.add_argument(f) for f in ('--matrix', '--init', '--day0', '--output', '--seed')]\n"
           b"a = ap.parse_args()\nopen(a.output, 'wb').write(b'0' * " + str(T.HEAD_MAX_BYTES + 1).encode() + b")\n")
    inputs = stage(tmp_path, train_py=src)
    T.run_job(tmp_path, inputs.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    assert T.collect_head(tmp_path, inputs, timeout_s=1) is None


def test_a_background_process_does_not_outlive_its_job(tmp_path):
    marker = tmp_path / "late"
    src = (b"import argparse, os, time\nap = argparse.ArgumentParser()\n"
           b"[ap.add_argument(f) for f in ('--matrix', '--init', '--day0', '--output', '--seed')]\n"
           b"a = ap.parse_args()\nopen(a.output, 'wb').write(b'h')\n"
           b"if os.fork() == 0:\n    time.sleep(2)\n    open(" + repr(str(marker)).encode()
           + b", 'w').write('x')\n    os._exit(0)\n")
    inputs = stage(tmp_path, train_py=src)
    T.run_job(tmp_path, inputs.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False)
    import time
    time.sleep(3)
    assert not marker.exists()


def test_train_command_is_fixed():
    jin, jout = Path("/staging/in/j"), Path("/staging/out/j")
    inputs = T.JobInputs("j" * 16, "a" * 64, "b" * 64, "", "c" * 64)
    cmd = T.train_command(jin, jout, inputs)
    assert cmd[1:3] == ["-I", "-c"]
    tail = cmd[4:]
    assert tail == [str(T.TRAIN_SEED), str(T.TRAIN_THREADS), "/staging/in/j/train.py",
                    "--matrix", "/staging/in/j/dataset", "--day0", "/staging/in/j/day0.jsonl",
                    "--output", "/staging/out/j/head.npz", "--seed", str(T.TRAIN_SEED)]


# ---------- the trainer's sandbox check ----------

def test_trainer_has_no_wallet_access(tmp_path):
    wallet = tmp_path / "fugal-wallet"
    wallet.mkdir()
    problems = T.sandbox_problems(env={}, paths=(str(wallet),), mounts=())
    assert problems and "reachable" in problems[0]


def test_trainer_has_no_keys():
    problems = T.sandbox_problems(env={"OPENROUTER_API_KEY": "x"}, paths=(), mounts=())
    assert any("OPENROUTER_API_KEY" in p for p in problems)
    assert not any("x" == p for p in problems)


def test_trainer_sees_no_miner_volume(tmp_path):
    empty, full = tmp_path / "empty", tmp_path / "full"
    empty.mkdir()
    full.mkdir()
    (full / "state.json").write_text("{}")
    assert T.sandbox_problems(env={}, paths=(), mounts=(str(empty),)) == [] or \
        all("route" in p for p in T.sandbox_problems(env={}, paths=(), mounts=(str(empty),)))
    assert any("not empty" in p for p in T.sandbox_problems(env={}, paths=(), mounts=(str(full),)))


def test_trainer_refuses_to_run_unsealed(tmp_path, monkeypatch):
    inputs = stage(tmp_path)
    monkeypatch.setattr(T, "sandbox_problems", lambda: ["/var/run/dstack.sock is reachable"])
    with pytest.raises(T.SandboxNotSealed):
        T.run_job(tmp_path, inputs.job_id)
    assert T.pending_jobs(tmp_path) == [inputs.job_id]


def test_trainer_has_no_network_route(monkeypatch):
    monkeypatch.setattr(T, "_routes", lambda: ["eth0"])
    assert any("route" in p for p in T.sandbox_problems(env={}, paths=(), mounts=()))


def test_training_job_runs_below_the_miners_cpu_priority():
    """Review round 2, #16: the job is niced, so it never slows the epoch's grading."""
    import subprocess
    import sys as _sys
    out = subprocess.run([_sys.executable, "-c", "import os; print(os.nice(0))"],
                         preexec_fn=T._limits(30), capture_output=True, text=True, check=True)
    assert int(out.stdout) >= T.TRAIN_NICE + __import__("os").nice(0)
