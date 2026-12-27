"""Protocol v6 in-box training (fugal_subnet/tee/trainer.py, design D31): each job starts
from nothing an earlier job left. A job's head comes only from its own run: no file in the
staging folder, the scratch folders or System V IPC survives from one job to the next, each
job's output folder is new (made by the miner under a fresh random id) and removed once
read, and the trainer process itself cannot be read by a job."""
import ctypes
import ctypes.util
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fugal_subnet.tee import trainer as T

from .test_v6_trainer import _pinned_test_signer, _script, dataset  # noqa: F401


def stage(root, train_py, **kw):
    Path(root).mkdir(parents=True, exist_ok=True)
    return T.stage_job(root, train_py, dataset(), **kw)


def run(root, inputs, **kw):
    return T.run_job(root, inputs.job_id, cpu_secs=60, wall_secs=60, check_sandbox=False, **kw)


def test_scratch_folders_are_empty_for_the_next_job(tmp_path):
    shm, tmp = tmp_path / "shm", tmp_path / "tmp"
    shm.mkdir()
    tmp.mkdir()
    (shm / "not-ours-before").write_bytes(b"kept")          # there before any job
    first = _script(
        f"open({str(shm / 'carry.bin')!r}, 'wb').write(b'from-first')\n"
        f"os.makedirs({str(tmp / 'deep' / 'er')!r})\n"
        f"open({str(tmp / 'deep' / 'er' / 'x')!r}, 'w').write('x')\n"
        "open(a.output, 'wb').write(b'H1')\n".encode())
    staging = tmp_path / "staging"
    a = stage(staging, first)
    run(staging, a, scratch=[shm, tmp])
    assert T.collect_head(staging, a, timeout_s=1) == b"H1"
    assert sorted(os.listdir(shm)) == ["not-ours-before"] and os.listdir(tmp) == []
    second = _script(
        f"p = {str(shm / 'carry.bin')!r}\n"
        "open(a.output, 'wb').write(open(p, 'rb').read() if os.path.exists(p) else b'fresh')\n"
        .encode())
    b = stage(staging, second)
    run(staging, b, scratch=[shm, tmp])
    assert T.collect_head(staging, b, timeout_s=1) == b"fresh"


def test_the_next_job_sees_no_earlier_output(tmp_path):
    first = _script(b"open(a.output, 'wb').write(b'H1')\n"
                    b"d = os.path.dirname(a.output)\n"
                    b"open(os.path.join(d, 'copy.npz'), 'wb').write(b'H1')\n"
                    b"os.makedirs(os.path.join(d, 'sub'))\n"
                    b"open(os.path.join(d, 'sub', 'head.npz'), 'wb').write(b'H1')\n")
    a = stage(tmp_path, first)
    run(tmp_path, a)
    assert T.collect_head(tmp_path, a, timeout_s=1) == b"H1"
    assert not (tmp_path / "out" / a.job_id).exists()
    second = _script(b"out = os.path.dirname(os.path.dirname(a.output))\n"
                     b"found = []\n"
                     b"for top, dirs, files in os.walk(out):\n"
                     b"    found += [os.path.join(top, f) for f in files]\n"
                     b"open(a.output, 'wb').write(repr(sorted(found)).encode())\n")
    b = stage(tmp_path, second)
    assert os.listdir(tmp_path / "out") == [b.job_id]
    run(tmp_path, b)
    head = T.collect_head(tmp_path, b, timeout_s=1)
    assert head == b"[]", "the second job found files of the first"


def test_an_uncollected_output_is_removed_before_the_next_job(tmp_path, monkeypatch):
    first = _script(b"open(a.output, 'wb').write(b'H1')\n")
    a = stage(tmp_path, first)
    run(tmp_path, a)
    # the miner never read the result; once the job can no longer run it stages another
    monkeypatch.setattr(T, "TRAIN_WALL_SECS", 0)
    monkeypatch.setattr(T, "STAGE_MARGIN_SECS", 0)
    b = stage(tmp_path, _script(b"open(a.output, 'wb').write(b'H2')\n"))
    assert sorted(os.listdir(tmp_path / "out")) == [b.job_id]
    assert sorted(os.listdir(tmp_path / "in")) == [b.job_id]
    run(tmp_path, b)
    assert T.collect_head(tmp_path, b, timeout_s=1) == b"H2"


def test_a_head_that_is_not_a_regular_file_is_not_kept(tmp_path):
    src = _script(b"os.makedirs(a.output)\n"
                  b"open(os.path.join(a.output, 'inner'), 'wb').write(b'H')\n")
    a = stage(tmp_path, src)
    result = run(tmp_path, a)
    assert result["exit_code"] == 0 and result["head_sha256"] == ""
    assert not os.path.lexists(tmp_path / "out" / a.job_id / "head.npz")
    assert T.collect_head(tmp_path, a, timeout_s=1) is None


def _sysv_available() -> bool:
    try:
        Path("/proc/sysvipc/shm").read_text()
        ctypes.CDLL(ctypes.util.find_library("c") or None).shmget
        return True
    except (OSError, AttributeError):
        return False


@pytest.mark.skipif(not _sysv_available(), reason="no System V IPC here")
def test_system_v_segments_made_by_a_job_are_removed(tmp_path):
    src = _script(
        b"import ctypes, ctypes.util\n"
        b"libc = ctypes.CDLL(ctypes.util.find_library('c') or None)\n"
        b"shm = libc.shmget(0, 4096, 0o1000 | 0o600)\n"        # IPC_PRIVATE, IPC_CREAT
        b"msg = libc.msgget(0, 0o1000 | 0o600)\n"
        b"sem = libc.semget(0, 1, 0o1000 | 0o600)\n"
        b"open(a.output, 'w').write('%d %d %d' % (shm, msg, sem))\n")
    a = stage(tmp_path, src)
    run(tmp_path, a)
    head = T.collect_head(tmp_path, a, timeout_s=1)
    shm, msg, sem = (int(x) for x in head.split())
    assert shm >= 0 and msg >= 0 and sem >= 0
    left = T._sysv_own()
    assert ("shm", shm) not in left and ("msg", msg) not in left and ("sem", sem) not in left


def test_the_trainer_turns_off_its_dumpable_flag():
    code = ("import ctypes, ctypes.util\n"
            "from fugal_subnet.tee import trainer as T\n"
            "libc = ctypes.CDLL(ctypes.util.find_library('c') or None)\n"
            "before = libc.prctl(3, 0, 0, 0, 0)\n"                # PR_GET_DUMPABLE
            "ok = T.harden_process()\n"
            "print(before, ok, libc.prctl(3, 0, 0, 0, 0))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ}, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["1", "True", "0"]


def test_the_head_read_is_the_one_this_job_wrote(tmp_path):
    """The miner takes a head only with a result that echoes this job's id, nonce and input
    hashes and the head's own sha256, and only from this job's folder."""
    a = stage(tmp_path, _script(b"open(a.output, 'wb').write(b'MINE')\n"))
    result = run(tmp_path, a)
    assert result["nonce"] == a.nonce and result["job_id"] == a.job_id
    assert result["head_sha256"] == hashlib.sha256(b"MINE").hexdigest()
    doc = json.loads((tmp_path / "out" / a.job_id / "result.json").read_text())
    assert doc == result
    assert T.collect_head(tmp_path, a, timeout_s=1) == b"MINE"
