"""Protocol v6 (design D31): a seat head is trained inside the TD by the miner's own train.py.

TWO SIDES, ONE STAGING FOLDER. The measured compose runs a second service, `trainer`, from
the same image under its own user (uid 10002), with no network, a read-only root, no
dstack socket, no wallet, no API keys and no results volume. The only thing it shares
with the miner is a tmpfs mounted at STAGING_ROOT:

    /staging/               the tmpfs root: owner 10001 (miner), group 10002, mode 0750, so
                            only the two services' users can enter it
    /staging/in/<job>/      written by the miner (dirs 0755, files 0644), readable by the
                            trainer, never writable by it; the miner removes it once it
                            has read the job's result
        train.py            the miner's script (check_script: <= 16,384 bytes and <= 4,096
                            after zlib level 9)
        dataset/            the public D28 dataset: rows.jsonl, embeddings.npz,
                            dataset_manifest.json
        init.npz            optional: a published winner head (--init)
        day0.jsonl          optional: the day-0 labels the TD made (tee/day0.py)
        job.json            the job: a fresh random nonce from the miner process and the
                            sha256 of each input; written last. The job id is a hash of it,
                            so no earlier job can know a later job's id.
    /staging/out/           made by the miner, 0755: the trainer can create nothing here
    /staging/out/<job>/     made by the miner when it stages the job, 0777: the one place
                            the trainer writes a job's output and the one place the miner
                            reads it from
        head.npz            what train.py writes (--output)
        result.json         the trainer's report; the miner takes the head only when the
                            report echoes the job's id, nonce and input hashes, and the
                            head's sha256 (it hashes the head bytes itself)

JOBS ONE AT A TIME, NOTHING CARRIED OVER. The trainer runs one job at a time and refuses a
job staged before the previous job's processes were stopped. Before and after each job it
removes every file of its own under out/ (the work of every job; after a job it keeps only
that job's head.npz, when it is a regular file, and result.json for the miner), every entry
of its own in the container's scratch folders (SCRATCH_DIRS: /dev/shm, /dev/mqueue, /tmp,
/var/tmp) and every System V shared-memory segment, message queue and semaphore set of its
user, so nothing one job writes is there for another. The trainer turns off its own
dumpable flag at start, so a job's processes cannot read or trace it. The miner stages a
job only when no earlier job may still be running: every earlier job's result was read
(collect_head), or TRAIN_WALL_SECS + STAGE_MARGIN_SECS have passed since it was staged; it
removes each earlier job's output folder (in/<job>/ and out/<job>/) once read, and any
leftover output folder before it stages the next job, whose folder it makes fresh under a
random id.

The miner side is stage_job and collect_head; the trainer side is serve (a loop over
jobs) and run_job. train.py runs as a child of the trainer with a cleared environment,
fixed seeds and deterministic algorithms (TRAIN_SEED, TRAIN_THREADS, torch's
deterministic mode, PYTHONHASHSEED), CPU-time, memory, file-size and open-file limits and
a wall-clock backstop, so the published recipe reproduces the head. Once a job ends,
every process the trainer could signal is stopped, so nothing a script started outlives
its job.

train.py is called as

    python -I train.py --matrix <in>/dataset [--init <in>/init.npz] [--day0 <in>/day0.jsonl]
                       --output <out>/head.npz --seed TRAIN_SEED

and may import any library the image ships.
"""
from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import re
import secrets
import signal
import stat
import subprocess
import sys
import threading
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

from fugal_subnet.v6 import constants as K

logger = logging.getLogger(__name__)

# The script limit and the fixed seed are v6 constants (D31): a recipe's reproducibility
# and the rule that bounds what a script can carry are the same on every TD.
TRAIN_PY_MAX_BYTES = K.TRAIN_PY_MAX_BYTES
TRAIN_PY_MAX_ZLIB = K.TRAIN_PY_MAX_ZLIB
TRAIN_SEED = K.TRAIN_SEED
TRAIN_THREADS = 4
# Limits on one train.py run.
TRAIN_CPU_SECS = 3 * 3600
TRAIN_WALL_SECS = 4 * 3600
TRAIN_AS_BYTES = 24 << 30          # address space: a backstop; the compose's mem_limit binds
TRAIN_FSIZE_BYTES = 256 << 20      # any one file the script writes
TRAIN_NOFILE = 256
HEAD_MAX_BYTES = 4 << 20           # a v6 head (128 x 1,027 + 36 x 128 floats) is far smaller
RESULT_MAX_BYTES = 64 << 10
# The miner stages a new job while an earlier one has no result read only once this long
# has passed beyond the earlier job's wall-clock limit (the trainer's poll and its stop of
# leftover processes fit well inside it).
STAGE_MARGIN_SECS = 600

STAGING_ROOT = "/staging"
TRAINER_UID = 10002
DATASET_FILES = ("rows.jsonl", "embeddings.npz", "dataset_manifest.json")
JOB_RE = re.compile(r"[0-9a-f]{16,64}")
HEX64 = re.compile(r"[0-9a-f]{64}")
NONCE_RE = re.compile(r"[0-9a-f]{32}")
KEPT_OUTPUT = "head.npz"
# What must not be reachable from the trainer (the compose mounts none of it; the trainer
# refuses to run a job when any is present).
FORBIDDEN_PATHS = ("/var/run/dstack.sock", "/dev/shm/fugal-wallet")
# The image makes these directories (empty, the miner's); in the trainer they must be
# neither a mount nor hold anything it can see.
FORBIDDEN_MOUNTS = ("/app/results", "/home/fugal/.bittensor")
FORBIDDEN_ENV = ("OPENROUTER_API_KEY", "FUGAL_API_KEY", "FUGAL_PROVISIONED_WALLET_DIR")
# Folders a process of the trainer's user may write besides /staging (the compose mounts the
# root read-only; the runtime still gives every container a /dev/shm and a /dev/mqueue):
# emptied of the trainer's own entries before and after each job.
SCRATCH_DIRS = ("/dev/shm", "/dev/mqueue", "/tmp", "/var/tmp")


class ScriptRefused(ValueError):
    """A train.py outside the script limit."""


class JobRefused(ValueError):
    """A job whose inputs do not match its job.json, or a staging layout out of shape."""


class SandboxNotSealed(RuntimeError):
    """The trainer can reach something its service must not have."""


# ---------- the script limit ----------

def check_script(src: bytes) -> bytes:
    """src, when it is a train.py within the limit: UTF-8 Python source of at most
    TRAIN_PY_MAX_BYTES bytes, at most TRAIN_PY_MAX_ZLIB bytes after zlib level 9, that
    parses. ScriptRefused otherwise (the message names the rule, never the content)."""
    if not isinstance(src, bytes | bytearray):
        raise ScriptRefused("train.py is bytes")
    src = bytes(src)
    if not src:
        raise ScriptRefused("train.py is empty")
    if len(src) > TRAIN_PY_MAX_BYTES:
        raise ScriptRefused(f"train.py is {len(src)} bytes; at most {TRAIN_PY_MAX_BYTES}")
    packed = len(zlib.compress(src, 9))
    if packed > TRAIN_PY_MAX_ZLIB:
        raise ScriptRefused(f"train.py is {packed} bytes after zlib level 9; at most "
                            f"{TRAIN_PY_MAX_ZLIB}")
    if b"\x00" in src:
        raise ScriptRefused("train.py holds a NUL byte")
    try:
        text = src.decode("utf-8")
    except UnicodeDecodeError:
        raise ScriptRefused("train.py is not UTF-8") from None
    import ast
    try:
        ast.parse(text, filename="train.py")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise ScriptRefused("train.py does not parse as Python") from None
    return src


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------- the public dataset ----------

def dataset_sha256(files: dict, *, signers=None) -> str:
    """The D28 dataset's identity: sha256 of its dataset_manifest.json, once the manifest is
    checked as the published dataset (signed by a pinned batch signer, v6/dataset:
    `signers` defaults to constants.BATCH_SIGNERS; D31's inputs are public only) and its own
    file hashes are checked against rows.jsonl and embeddings.npz. JobRefused when any of
    that fails or a file is missing."""
    if set(files) != set(DATASET_FILES):
        raise JobRefused(f"the dataset is exactly {list(DATASET_FILES)}")
    try:
        man = json.loads(files["dataset_manifest.json"])
    except (ValueError, RecursionError):
        raise JobRefused("dataset_manifest.json is not JSON") from None
    if not isinstance(man, dict):
        raise JobRefused("dataset_manifest.json is an object")
    if man.get("rows_sha256") != sha256_hex(files["rows.jsonl"]):
        raise JobRefused("rows.jsonl does not match the manifest")
    if man.get("embeddings_sha256") != sha256_hex(files["embeddings.npz"]):
        raise JobRefused("embeddings.npz does not match the manifest")
    from fugal_subnet.v6 import dataset as D28
    try:
        D28.check_manifest_signature(man, signers)
    except ValueError as e:
        raise JobRefused(f"dataset_manifest.json: {e}") from None
    return sha256_hex(files["dataset_manifest.json"])


def dataset_qids(rows_jsonl: bytes) -> list[str]:
    """The distinct qids of the dataset's rows, sorted."""
    out = set()
    for line in rows_jsonl.decode("utf-8").splitlines():
        if line.strip():
            q = json.loads(line).get("qid")
            if isinstance(q, str) and HEX64.fullmatch(q):
                out.add(q)
    return sorted(out)


# ---------- jobs ----------

@dataclass(frozen=True)
class JobInputs:
    """The sha256 of every input of one job (what the recipe quote binds) and the job's
    nonce."""
    job_id: str
    train_py_sha256: str
    matrix_sha256: str
    init_head_sha256: str          # "" when the job has no --init head
    day0_sha256: str               # "" when the job has no day-0 labels
    nonce: str = ""                # 32 hex: fresh from the miner process at staging

    def doc(self) -> dict:
        return {"format": "fugal-train-job-v6", "job_id": self.job_id, "nonce": self.nonce,
                "train_py_sha256": self.train_py_sha256, "matrix_sha256": self.matrix_sha256,
                "init_head_sha256": self.init_head_sha256, "day0_sha256": self.day0_sha256,
                "seed": TRAIN_SEED}

    def echo(self) -> dict:
        """What a result must carry back: the id, the nonce and every input hash."""
        return {k: v for k, v in self.doc().items()
                if k in ("job_id", "nonce") or k.endswith("_sha256")}


def _write_new(path: Path, data: bytes, mode: int) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        os.fchmod(fd, mode)
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
    finally:
        os.close(fd)


def _mkdir(path: Path, mode: int) -> None:
    os.mkdir(path, mode)
    os.chmod(path, mode)


def _staged_at(jin: Path) -> float | None:
    try:
        return os.lstat(jin / "job.json").st_mtime
    except OSError:
        return None


def open_jobs(staging: str | Path) -> list[str]:
    """Miner side: the jobs staged and not yet closed (in/<job>/ still there)."""
    try:
        return sorted(n for n in os.listdir(Path(staging) / "in") if JOB_RE.fullmatch(n))
    except OSError:
        return []


def close_job(staging: str | Path, job_id: str) -> None:
    """Miner side: remove in/<job>/ (the miner's own files) and out/<job>/ (the folder it
    made, with what the trainer left in it) once its result was read, or once the job can
    no longer be running. What cannot be removed from here (a folder of the trainer's it
    cannot enter) the trainer removes before its next job."""
    import shutil
    if JOB_RE.fullmatch(job_id or ""):
        shutil.rmtree(Path(staging) / "in" / job_id, ignore_errors=True)
        shutil.rmtree(Path(staging) / "out" / job_id, ignore_errors=True)


def _clear_closed_outputs(root: Path) -> None:
    """Miner side, before staging: remove every output folder whose job is closed (no
    in/<job>/), so a new job starts with out/ holding nothing of an earlier one."""
    import shutil
    try:
        names = os.listdir(root / "out")
    except OSError:
        return
    for n in names:
        if not (root / "in" / n).exists():
            p = root / "out" / n
            if os.path.isdir(p) and not os.path.islink(p):
                shutil.rmtree(p, ignore_errors=True)
            else:
                try:
                    os.unlink(p)
                except OSError:
                    pass


def stage_job(staging: str | Path, train_py: bytes, dataset: dict, *,
              init_head: bytes | None = None, day0: bytes | None = None,
              now: float | None = None) -> JobInputs:
    """Miner side: write one job's inputs under in/<job>/ (directories 0755, files 0644:
    the trainer reads them and cannot change them; the tmpfs root admits only the miner and
    the trainer), make out/ (0755) and out/<job>/ (0777, the trainer's output for this job
    only), and write job.json last. The job id is a hash of job.json, which holds a fresh
    random nonce made here, so it cannot be known before this call. Returns the inputs.

    JobRefused while an earlier job may still be running: one with no result read
    (still open, open_jobs) and staged less than TRAIN_WALL_SECS + STAGE_MARGIN_SECS ago.
    An older open job is closed here."""
    check_script(train_py)
    matrix = dataset_sha256(dataset)
    if init_head is not None and not init_head:
        raise JobRefused("an --init head is nonempty")
    root = Path(staging)
    now = time.time() if now is None else now
    for old in open_jobs(root):
        at = _staged_at(root / "in" / old)
        if at is not None and now - at < TRAIN_WALL_SECS + STAGE_MARGIN_SECS:
            raise JobRefused(f"job {old} may still be running; read its result first")
        close_job(root, old)
    _clear_closed_outputs(root)
    nonce = secrets.token_hex(16)
    inputs = JobInputs(
        job_id="",
        train_py_sha256=sha256_hex(train_py), matrix_sha256=matrix,
        init_head_sha256=sha256_hex(init_head) if init_head is not None else "",
        day0_sha256=sha256_hex(day0) if day0 is not None else "", nonce=nonce)
    job_id = sha256_hex(json.dumps(inputs.doc(), sort_keys=True).encode())[:32]
    inputs = JobInputs(job_id, inputs.train_py_sha256, inputs.matrix_sha256,
                       inputs.init_head_sha256, inputs.day0_sha256, nonce)
    for d in ("in", "out"):
        try:
            _mkdir(root / d, 0o755)
        except FileExistsError:
            pass
    jin = root / "in" / job_id
    try:
        _mkdir(root / "out" / job_id, 0o777)
        _mkdir(jin, 0o755)
    except FileExistsError:
        raise JobRefused(f"job {job_id}: a folder for it already exists") from None
    _mkdir(jin / "dataset", 0o755)
    _write_new(jin / "train.py", train_py, 0o644)
    for name in DATASET_FILES:
        _write_new(jin / "dataset" / name, dataset[name], 0o644)
    if init_head is not None:
        _write_new(jin / "init.npz", init_head, 0o644)
    if day0 is not None:
        _write_new(jin / "day0.jsonl", day0, 0o644)
    tmp = jin / ".job.json"
    _write_new(tmp, json.dumps(inputs.doc(), sort_keys=True).encode(), 0o644)
    os.rename(tmp, jin / "job.json")
    return inputs


def read_regular(path: Path, max_bytes: int) -> bytes:
    """A regular file's bytes, never following a symlink and never blocking on a FIFO or a
    device; OSError / ValueError otherwise. Over max_bytes is a ValueError."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{path.name} is not a regular file")
        if st.st_size > max_bytes:
            raise ValueError(f"{path.name} is over {max_bytes} bytes")
        chunks, total = [], 0
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"{path.name} is over {max_bytes} bytes")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def load_job(staging: str | Path, job_id: str) -> tuple[JobInputs, Path]:
    """Trainer side: the job's inputs, every file re-hashed against job.json (and the
    script limit re-checked). JobRefused when anything disagrees."""
    if not JOB_RE.fullmatch(job_id or ""):
        raise JobRefused("not a job id")
    jin = Path(staging) / "in" / job_id
    try:
        doc = json.loads(read_regular(jin / "job.json", RESULT_MAX_BYTES))
        train_py = check_script(read_regular(jin / "train.py", TRAIN_PY_MAX_BYTES))
        dataset = {n: read_regular(jin / "dataset" / n, 1 << 34) for n in DATASET_FILES}
    except (OSError, ValueError) as e:
        raise JobRefused(f"job {job_id}: {e}") from None
    got = {
        "train_py_sha256": sha256_hex(train_py),
        "matrix_sha256": dataset_sha256(dataset),
    }
    for opt, name in (("init_head_sha256", "init.npz"), ("day0_sha256", "day0.jsonl")):
        p = jin / name
        if os.path.lexists(p):
            try:
                got[opt] = sha256_hex(read_regular(p, 1 << 32))
            except (OSError, ValueError) as e:
                raise JobRefused(f"job {job_id}: {e}") from None
        else:
            got[opt] = ""
    nonce = doc.get("nonce") if isinstance(doc, dict) else None
    if not isinstance(nonce, str) or not NONCE_RE.fullmatch(nonce):
        raise JobRefused(f"job {job_id}: job.json has no nonce")
    inputs = JobInputs(job_id, got["train_py_sha256"], got["matrix_sha256"],
                       got["init_head_sha256"], got["day0_sha256"], nonce)
    if doc != inputs.doc():
        raise JobRefused(f"job {job_id}: the inputs do not match job.json")
    return inputs, jin


# ---------- the sandbox ----------

def _visible(path: str) -> bool:
    """True when path is a mount point or a directory with an entry the caller can list."""
    try:
        if os.path.ismount(path):
            return True
        return bool(os.listdir(path))
    except OSError:
        return False


def sandbox_problems(env=None, paths=FORBIDDEN_PATHS, mounts=FORBIDDEN_MOUNTS) -> list[str]:
    """What the trainer can reach that its service must not have: a path from
    FORBIDDEN_PATHS, a mount or visible content at FORBIDDEN_MOUNTS, a key variable from
    FORBIDDEN_ENV, or a route off the machine (anything but loopback). Empty when sealed."""
    env = os.environ if env is None else env
    out = [f"{p} is reachable" for p in paths if os.path.lexists(p)]
    out += [f"{p} is mounted or not empty" for p in mounts if _visible(p)]
    out += [f"{name} is set" for name in FORBIDDEN_ENV if env.get(name)]
    out += [f"a route off the machine ({r})" for r in _routes()]
    return out


def _routes() -> list[str]:
    """Interfaces other than loopback that are up (from /proc/net/dev); with network_mode
    none there are none."""
    try:
        text = Path("/proc/net/dev").read_text()
    except OSError:
        return []
    names = [ln.split(":", 1)[0].strip() for ln in text.splitlines()[2:] if ":" in ln]
    up = []
    for n in names:
        if n == "lo":
            continue
        try:
            if Path(f"/sys/class/net/{n}/operstate").read_text().strip() != "down":
                up.append(n)
        except OSError:
            up.append(n)
    return up


_BOOTSTRAP = r'''
import os, random, runpy, sys
seed, threads = int(sys.argv[1]), int(sys.argv[2])
random.seed(seed)
try:
    import numpy
    numpy.random.seed(seed)
except ImportError:
    pass
try:
    import torch
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
except ImportError:
    pass
script = sys.argv[3]
sys.argv = sys.argv[3:]
runpy.run_path(script, run_name="__main__")
'''


def _child_env(work: Path) -> dict:
    t = str(TRAIN_THREADS)
    return {
        "PATH": "/usr/bin:/bin", "HOME": str(work), "TMPDIR": str(work), "LANG": "C.UTF-8",
        "PYTHONHASHSEED": str(TRAIN_SEED), "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": t, "MKL_NUM_THREADS": t, "OPENBLAS_NUM_THREADS": t,
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "CUDA_VISIBLE_DEVICES": "",
    }


# The training job runs at a lower CPU priority than the miner (whose code sandbox grades
# answers under wall-clock backstops), so a training job never slows the grading of an epoch.
TRAIN_NICE = 10


def _limits(cpu_secs: int):
    def apply():
        import resource
        os.setsid()
        os.nice(TRAIN_NICE)
        for res, val in ((resource.RLIMIT_CPU, cpu_secs), (resource.RLIMIT_AS, TRAIN_AS_BYTES),
                         (resource.RLIMIT_FSIZE, TRAIN_FSIZE_BYTES),
                         (resource.RLIMIT_NOFILE, TRAIN_NOFILE), (resource.RLIMIT_CORE, 0)):
            resource.setrlimit(res, (val, val))
    return apply


def train_command(jin: Path, jout: Path, inputs: JobInputs) -> list[str]:
    """The child's argv: the bootstrap, then train.py and its fixed arguments."""
    cmd = [sys.executable, "-I", "-c", _BOOTSTRAP, str(TRAIN_SEED), str(TRAIN_THREADS),
           str(jin / "train.py"),
           "--matrix", str(jin / "dataset")]
    if inputs.init_head_sha256:
        cmd += ["--init", str(jin / "init.npz")]
    if inputs.day0_sha256:
        cmd += ["--day0", str(jin / "day0.jsonl")]
    return cmd + ["--output", str(jout / "head.npz"), "--seed", str(TRAIN_SEED)]


def _stop_leftovers(child_pid: int) -> None:
    """Stop every process a script left behind. As the container's first process the
    trainer signals everything it can (all of the trainer's own processes but itself);
    elsewhere (tests) it stops the child's session."""
    if os.getpid() == 1:
        try:
            os.kill(-1, signal.SIGKILL)
        except OSError:
            pass
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == 0:
                break
        return
    try:
        os.killpg(child_pid, signal.SIGKILL)
    except OSError as e:
        if e.errno not in (errno.ESRCH, errno.EPERM):
            raise


def _remove_tree(path: str) -> None:
    """Remove `path` and everything under it, never following a symlink; a directory of
    one's own is made listable first. Iterative, so any depth is fine."""
    stack = [(path, False)]
    while stack:
        p, emptied = stack.pop()
        try:
            st = os.lstat(p)
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(st.st_mode):
            os.unlink(p)
            continue
        if emptied:
            os.rmdir(p)
            continue
        os.chmod(p, 0o700)
        stack.append((p, True))
        stack.extend((os.path.join(p, n), False) for n in os.listdir(p))


def wipe_outputs(staging: str | Path, keep_job: str | None = None) -> int:
    """Trainer side: remove every file and directory of the trainer's own user under out/
    (the job directories themselves are the miner's and stay). With `keep_job`, that
    job's head.npz stays. Returns how many entries went."""
    out = Path(staging) / "out"
    me = os.geteuid()
    gone = 0
    try:
        names = os.listdir(out)
    except OSError:
        return 0
    for name in names:
        top = out / name
        try:
            st = os.lstat(top)
        except FileNotFoundError:
            continue
        if not (JOB_RE.fullmatch(name) and stat.S_ISDIR(st.st_mode)):
            if st.st_uid == me:
                _remove_tree(str(top))
                gone += 1
            continue
        for entry in os.listdir(top):
            p = top / entry
            try:
                st_e = os.lstat(p)
            except FileNotFoundError:
                continue
            if st_e.st_uid != me:
                continue
            if name == keep_job and entry == KEPT_OUTPUT and stat.S_ISREG(st_e.st_mode):
                continue
            _remove_tree(str(p))
            gone += 1
    return gone


def in_container() -> bool:
    """True when this process is the container's first process (the trainer service): only
    then does it clear every entry of its user in SCRATCH_DIRS and System V IPC; elsewhere
    (tests, a developer's machine) only what appeared during the job."""
    return os.getpid() == 1


def _own_entries(dirs) -> set[str]:
    me = os.geteuid()
    out = set()
    for d in dirs:
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            p = os.path.join(d, n)
            try:
                if os.lstat(p).st_uid == me:
                    out.add(p)
            except OSError:
                continue
    return out


def wipe_scratch(dirs=None, keep: set[str] | None = None) -> int:
    """Remove the trainer's own entries in `dirs` (SCRATCH_DIRS), except those in `keep`.
    Returns how many went."""
    gone = 0
    for p in sorted(_own_entries(SCRATCH_DIRS if dirs is None else dirs) - (keep or set())):
        try:
            _remove_tree(p)
            gone += 1
        except OSError:
            continue
    return gone


_SYSV = (("shm", 1), ("msg", 1), ("sem", 1))    # /proc/sysvipc/<kind>: the id column


def _sysv_own() -> set[tuple[str, int]]:
    """(kind, id) of every System V shared-memory segment, message queue and semaphore set
    whose owner or creator is this user."""
    me = os.geteuid()
    out = set()
    for kind, id_col in _SYSV:
        try:
            lines = Path(f"/proc/sysvipc/{kind}").read_text().splitlines()
        except OSError:
            continue
        if not lines:
            continue
        head = lines[0].split()
        try:
            cols = [head.index("uid"), head.index("cuid")]
        except ValueError:
            continue
        for ln in lines[1:]:
            f = ln.split()
            try:
                if any(int(f[c]) == me for c in cols):
                    out.add((kind, int(f[id_col])))
            except (IndexError, ValueError):
                continue
    return out


def wipe_sysv_ipc(keep: set[tuple[str, int]] | None = None) -> int:
    """Remove this user's System V IPC objects (IPC_RMID), except those in `keep`. Returns
    how many went."""
    import ctypes
    import ctypes.util
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
    except OSError:
        return 0
    rmid = 0                                      # IPC_RMID
    gone = 0
    for kind, ident in sorted(_sysv_own() - (keep or set())):
        if kind == "shm":
            rc = libc.shmctl(ctypes.c_int(ident), ctypes.c_int(rmid), None)
        elif kind == "msg":
            rc = libc.msgctl(ctypes.c_int(ident), ctypes.c_int(rmid), None)
        else:
            rc = libc.semctl(ctypes.c_int(ident), ctypes.c_int(0), ctypes.c_int(rmid))
        gone += int(rc == 0)
    return gone


def harden_process() -> bool:
    """Turn off this process's dumpable flag (prctl PR_SET_DUMPABLE 0): a process of the
    same user without CAP_SYS_PTRACE (the trainer's service drops every capability) can then
    neither trace it nor read its memory. True when set."""
    import ctypes
    import ctypes.util
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
        return libc.prctl(4, 0, 0, 0, 0) == 0     # PR_SET_DUMPABLE = 4
    except (OSError, AttributeError):
        return False


class _Isolation:
    """What one job may leave behind, cleared before and after it: in the container every
    scratch entry and System V IPC object of the trainer's user; elsewhere only those that
    appeared since the job began (so a test run touches nothing it did not make)."""

    def __init__(self, scratch):
        self.full = in_container()
        self.dirs = tuple(SCRATCH_DIRS if scratch is None else scratch) \
            if (self.full or scratch is not None) else ()
        self.keep_files = set() if self.full else _own_entries(self.dirs)
        self.keep_ipc = set() if self.full else _sysv_own()

    def clear(self) -> None:
        wipe_scratch(self.dirs, self.keep_files)
        wipe_sysv_ipc(self.keep_ipc)


def _now_on(folder: Path) -> float:
    """The staging filesystem's clock now: the ctime of a file made in `folder` (then
    removed); time.time() when no file can be made there."""
    mark = folder / f".stopped-{secrets.token_hex(8)}"
    try:
        _write_new(mark, b"", 0o600)
        at = os.lstat(mark).st_ctime
        os.unlink(mark)
        return at
    except OSError:
        return time.time()


_JOB_LOCK = threading.Lock()
# When the previous job's processes were stopped, read as the ctime of a file made on the
# staging tmpfs at that moment, so it compares with job.json's ctime on the same clock
# (0 before the first job).
_last_job_end = 0.0
# The jobs this trainer has run (a job runs once).
_done: set[str] = set()


def run_job(staging: str | Path, job_id: str, *, cpu_secs: int = TRAIN_CPU_SECS,
            wall_secs: float = TRAIN_WALL_SECS, check_sandbox: bool = True,
            scratch=None) -> dict:
    """Trainer side: run one job's train.py under the limits and write out/<job>/result.json.
    Returns the result: {job_id, nonce, exit_code, cpu_secs, wall_secs, head_sha256 ("" when
    no regular head was written), every input hash}. Refuses (SandboxNotSealed) when the
    trainer is not sealed, and (JobRefused) while another job runs, for a job staged before
    the previous job's processes were stopped, for a job whose out/<job>/ the miner did not
    make, and for a job that already has a result. Every file of the trainer's under out/ is
    removed before the run, and all but this job's head and result after it; the scratch
    folders and System V IPC are cleared before and after it (`_Isolation`; `scratch`
    names the folders outside the container, tests only)."""
    if not _JOB_LOCK.acquire(blocking=False):
        raise JobRefused("another job is running")
    try:
        return _run_job(staging, job_id, cpu_secs, wall_secs, check_sandbox, scratch)
    finally:
        _JOB_LOCK.release()


def _run_job(staging, job_id, cpu_secs, wall_secs, check_sandbox, scratch=None) -> dict:
    global _last_job_end
    if check_sandbox:
        problems = sandbox_problems()
        if problems:
            raise SandboxNotSealed("; ".join(problems))
    iso = _Isolation(scratch)
    iso.clear()
    wipe_outputs(staging)
    if job_id in _done:
        raise JobRefused(f"job {job_id} already ran")
    inputs, jin = load_job(staging, job_id)
    try:
        staged = os.lstat(jin / "job.json").st_ctime
    except OSError as e:
        raise JobRefused(f"job {job_id}: {e}") from None
    if staged < _last_job_end:
        raise JobRefused(f"job {job_id} was staged while another job ran")
    jout = Path(staging) / "out" / job_id
    try:
        st = os.lstat(jout)
    except OSError:
        raise JobRefused(f"job {job_id} has no output folder made by the miner") from None
    if not stat.S_ISDIR(st.st_mode):
        raise JobRefused(f"job {job_id}: its output folder is not a directory")
    _done.add(job_id)
    work = jout / "work"
    _mkdir(work, 0o700)
    started = time.monotonic()
    import resource
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    proc = subprocess.Popen(train_command(jin, jout, inputs), cwd=work, env=_child_env(work),
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, preexec_fn=_limits(cpu_secs),
                            close_fds=True)
    try:
        code = proc.wait(timeout=wall_secs)
    except subprocess.TimeoutExpired:
        code = None
    finally:
        _stop_leftovers(proc.pid)
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        _last_job_end = _now_on(jout)
        iso.clear()
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (after.ru_utime + after.ru_stime) - (before.ru_utime + before.ru_stime)
    head_sha = ""
    if code == 0:
        try:
            head_sha = sha256_hex(read_regular(jout / "head.npz", HEAD_MAX_BYTES))
        except (OSError, ValueError):
            head_sha = ""
    wipe_outputs(staging, keep_job=job_id)
    if not head_sha:
        try:
            os.unlink(jout / "head.npz")
        except OSError:
            pass
    result = {"format": "fugal-train-result-v6", "exit_code": code, "cpu_secs": round(cpu, 3),
              "wall_secs": round(time.monotonic() - started, 3), "head_sha256": head_sha,
              **inputs.echo()}
    tmp = jout / ".result.json"
    try:
        os.unlink(tmp)
    except FileNotFoundError:
        pass
    _write_new(tmp, json.dumps(result, sort_keys=True).encode(), 0o644)
    os.replace(tmp, jout / "result.json")
    return result


def collect_head(staging: str | Path, inputs: JobInputs, *, timeout_s: float = TRAIN_WALL_SECS,
                 poll_s: float = 2.0) -> bytes | None:
    """Miner side: wait for the job's result in out/<job>/ (the folder stage_job made), then
    return the head bytes train.py wrote, or None when the run failed or wrote none. The
    result counts only when it echoes the job's id, nonce and input hashes; the head is read
    as a regular file (no symlink, no FIFO), bounded in size, and must have the sha256 the
    result names. Once a result is read the job is closed (close_job)."""
    jout = Path(staging) / "out" / inputs.job_id
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            result = json.loads(read_regular(jout / "result.json", RESULT_MAX_BYTES))
            break
        except FileNotFoundError:
            pass
        except (OSError, ValueError):
            return None
        if time.monotonic() >= deadline:
            return None
        time.sleep(poll_s)
    try:
        if (not isinstance(result, dict) or result.get("exit_code") != 0
                or any(result.get(k) != v for k, v in inputs.echo().items())):
            return None
        try:
            head = read_regular(jout / "head.npz", HEAD_MAX_BYTES)
        except (OSError, ValueError):
            return None
        return head if sha256_hex(head) == result.get("head_sha256") else None
    finally:
        close_job(staging, inputs.job_id)


def pending_jobs(staging: str | Path) -> list[str]:
    """Jobs with a job.json, an output folder and no result yet, oldest staging first."""
    root = Path(staging)
    try:
        names = os.listdir(root / "in")
    except OSError:
        return []
    out = []
    for n in names:
        if not JOB_RE.fullmatch(n) or n in _done or os.path.lexists(root / "out" / n / "result.json"):
            continue
        if not os.path.isdir(root / "out" / n):
            continue
        at = _staged_at(root / "in" / n)
        if at is not None:
            out.append((at, n))
    return [n for _, n in sorted(out)]


def serve(staging: str = STAGING_ROOT, poll_s: float = 2.0) -> None:  # pragma: no cover
    """The trainer service: refuse to start unless sealed, then run each new job in turn."""
    problems = sandbox_problems()
    if problems:
        raise SandboxNotSealed("; ".join(problems))
    if not harden_process():
        raise SandboxNotSealed("the trainer could not turn off its dumpable flag")
    logger.info("v6 trainer ready (uid %d), staging %s", os.getuid(), staging)
    while True:
        for job in pending_jobs(staging):
            try:
                r = run_job(staging, job)
                logger.info("job %s: exit %s, %.0f s CPU", job, r["exit_code"], r["cpu_secs"])
            except (JobRefused, OSError) as e:
                _done.add(job)          # not tried again: the miner stages a new job
                logger.warning("job %s refused: %s", job, e)
        time.sleep(poll_s)


def main(argv=None) -> int:  # pragma: no cover
    import argparse

    ap = argparse.ArgumentParser(description="Protocol v6 trainer service (D31).")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--staging", default=STAGING_ROOT)
    args = ap.parse_args(argv)
    from fugal_subnet.logging_setup import configure_logging
    configure_logging("INFO")
    if args.serve:
        serve(args.staging)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
