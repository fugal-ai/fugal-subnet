"""Protocol v6, the miner's in-box training end to end (design D31), inside the TD.

From the operator's push (v6_train_py_b64, optionally v6_init_head_sha256 and v6_day0) to a
head whose recipe release rides in every proof:

    1. INPUTS, PUBLIC ONLY. The D28 dataset from the public store (`fetch_dataset`): its
       manifest, signed by a pinned batch signer, then rows.jsonl and embeddings.npz by the
       hashes it names (and, for day-0 labels, questions.jsonl, the question rows of the
       dataset's qids). Optionally a published winner head by sha256 (`fetch_init_head`,
       heads/<netuid>/<sha256>.npz). Optionally day-0 labels (`day0_labels`): the request
       names entries and a count, the TD draws the questions by hash, calls them through
       its metered proxy and grades them by code (tee/day0.py).
    2. THE JOB. `train` stages the job (trainer.stage_job: a fresh output folder under a
       random id), the `trainer` service runs train.py, and the miner reads the head back
       (trainer.collect_head: only a result that echoes this job's id, nonce and input
       hashes). The head must load as a v6 head.
    3. THE RECIPE SOURCE, AT TRAINING TIME. `recipe_source` holds the exact bytes the job
       was staged with (train.py, the --init head, the day-0 labels) and the dataset's
       hash, checked against the job's own record, so the binding names the inputs the
       trainer saw. Each epoch the head is a contender, its proof carries the binding and
       quote of the recipe sealed to that epoch's round (validators check the round against
       the examined epoch's start: v6/recipe.verify_release); once a plan names the head's
       recorded binding, the proof carries that binding's ciphertext. Releases are kept on
       the TD's encrypted results volume (`state_dir`), so a restarted TD still sends the
       ciphertext of the binding validators recorded.
    4. KEPT ACROSS RESTARTS. The trained outcome is kept under `state_dir` keyed by the push
       (`push_key`), so a restart serves the same head without labelling or training again.
       Day-0 labels are kept the moment they are made, with the exact dataset they were drawn
       from (`save_day0`), before the job is staged: a failed job, a retry or a restart
       trains on them again and never pays for them twice.
    5. RETRIED UNTIL A HEAD EXISTS. `Background` runs `run` again after a failure (the D28
       dataset not yet published, the trainer not ready, a job that failed), first after
       RETRY_S and then backing off to RETRY_MAX_S (one epoch), until a head is trained.

THE STORE LAYOUT (public reads, content-addressed below the manifest):

    <netuid>/v6/dataset/dataset_manifest.json      the current signed D28 manifest
    <netuid>/v6/dataset/<sha256>.jsonl             rows.jsonl / questions.jsonl by hash
    <netuid>/v6/dataset/<sha256>.npz               embeddings.npz by hash
    heads/<netuid>/<sha256>.npz                    a published winner head

Everything that calls a model, the trainer or the TD is passed in, so this runs unchanged
in the tests. Nothing on the v1-v5 path imports this module.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass

from fugal_subnet.tee import trainer as T

logger = logging.getLogger(__name__)

FORMAT = "fugal-trained-v6"
MANIFEST_NAME = "dataset_manifest.json"
MAX_MANIFEST_BYTES = 1 << 20
MAX_ROWS_BYTES = 2 << 30
MAX_EMBEDDINGS_BYTES = 4 << 30
MAX_QUESTIONS_BYTES = 4 << 30
# Background retries (point 5 above): the first wait, doubled after each failure up to one
# epoch (72 minutes).
RETRY_S = 300.0
RETRY_MAX_S = 72 * 60.0


class TrainingFailed(RuntimeError):
    """No head came out of the job (the reason is logged, never a secret)."""


def dataset_key(netuid: int, name: str) -> str:
    return f"{int(netuid)}/v6/dataset/{name}"


def head_key(netuid: int, sha256: str) -> str:
    return f"heads/{int(netuid)}/{sha256}.npz"


def _hex64(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


# ---------- 1. the public inputs ----------

@dataclass(frozen=True)
class Dataset:
    files: dict                    # {rows.jsonl, embeddings.npz, dataset_manifest.json}: bytes
    matrix_sha256: str             # sha256 of the manifest (trainer.dataset_sha256)
    questions: bytes | None = None  # questions.jsonl, when the manifest names one


def fetch_dataset(store, netuid: int, *, signers=None) -> Dataset:
    """The current D28 dataset from the public store: the manifest (signed by a pinned
    batch signer), then each file by the hash it names. TrainingFailed when anything is
    missing or does not check."""
    raw = store.fetch(dataset_key(netuid, MANIFEST_NAME), MAX_MANIFEST_BYTES, lambda b: True)
    if raw is None:
        raise TrainingFailed("the D28 dataset manifest is not in the store")
    try:
        man = json.loads(raw)
    except (ValueError, RecursionError):
        raise TrainingFailed("the D28 dataset manifest is not JSON") from None
    if not isinstance(man, dict):
        raise TrainingFailed("the D28 dataset manifest is not an object")
    from fugal_subnet.v6 import dataset as D28
    try:
        D28.check_manifest_signature(man, signers)
    except ValueError as e:
        raise TrainingFailed(f"the D28 dataset: {e}") from None

    def file_by_hash(field: str, ext: str, limit: int) -> bytes:
        sha = man.get(field)
        if not _hex64(sha):
            raise TrainingFailed(f"the D28 manifest has no {field}")
        data = store.get_hashed(dataset_key(netuid, f"{sha}.{ext}"), sha, limit)
        if data is None:
            raise TrainingFailed(f"the D28 file {field} is not in the store")
        return data

    files = {"rows.jsonl": file_by_hash("rows_sha256", "jsonl", MAX_ROWS_BYTES),
             "embeddings.npz": file_by_hash("embeddings_sha256", "npz", MAX_EMBEDDINGS_BYTES),
             "dataset_manifest.json": bytes(raw)}
    questions = (file_by_hash("questions_sha256", "jsonl", MAX_QUESTIONS_BYTES)
                 if man.get("questions_sha256") else None)
    try:
        matrix = T.dataset_sha256(files, signers=signers)
    except T.JobRefused as e:
        raise TrainingFailed(f"the D28 dataset: {e}") from None
    return Dataset(files=files, matrix_sha256=matrix, questions=questions)


def fetch_init_head(store, netuid: int, sha256: str) -> bytes:
    """A published winner head by its sha256 (checked; validators check that it is a
    published winner)."""
    if not _hex64(sha256):
        raise TrainingFailed("an --init head is named by 64 lowercase hex characters")
    data = store.get_hashed(head_key(netuid, sha256), sha256, T.HEAD_MAX_BYTES)
    if data is None:
        raise TrainingFailed("the --init head is not published")
    return data


def questions_by_qid(questions: bytes) -> dict:
    """{qid: question row} of a questions.jsonl (one canonical row per line)."""
    out = {}
    for line in questions.decode("utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if isinstance(row, dict) and _hex64(row.get("qid")):
                out[row["qid"]] = row
    return out


def day0_labels(request_text: str, dataset: Dataset, *, call: Callable, prices: dict) -> bytes:
    """The day-0 labels of a request (tee/day0.py): drawn by hash from the dataset's qids,
    labelled by `call(items, prices)` (the TD's metered proxy: harness_v6.run_cells on
    (question row, entry) items) at `prices` ({entry: harness_v6.Price}), graded by code;
    day0_jsonl bytes."""
    from fugal_subnet.tee import day0 as D0

    req = D0.parse_request(request_text)
    if dataset.questions is None:
        raise TrainingFailed("the D28 dataset carries no questions.jsonl: no day-0 labels")
    qids = T.dataset_qids(dataset.files["rows.jsonl"])
    rows = D0.label(req, dataset.matrix_sha256, qids, questions_by_qid(dataset.questions),
                    None, prices, run_cells=lambda _proxy, items, _epoch, pr: call(items, pr))
    return D0.day0_jsonl(rows)


# ---------- 2. the job ----------

@dataclass(frozen=True)
class Trained:
    """A head the trainer made, with the exact inputs its job was staged with."""

    head: bytes
    train_py: bytes
    matrix_sha256: str
    init_head: bytes | None = None
    day0: bytes | None = None

    @property
    def head_sha256(self) -> str:
        return hashlib.sha256(self.head).hexdigest()

    def doc(self) -> dict:
        b64 = lambda b: None if b is None else base64.b64encode(b).decode()  # noqa: E731
        return {"format": FORMAT, "head_b64": b64(self.head), "train_py_b64": b64(self.train_py),
                "matrix_sha256": self.matrix_sha256, "init_head_b64": b64(self.init_head),
                "day0_b64": b64(self.day0)}

    @classmethod
    def from_doc(cls, d) -> Trained:
        if not isinstance(d, dict) or d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} document")
        unb = lambda v: None if v is None else base64.b64decode(v, validate=True)  # noqa: E731
        t = cls(head=unb(d["head_b64"]), train_py=unb(d["train_py_b64"]),
                matrix_sha256=str(d["matrix_sha256"]), init_head=unb(d["init_head_b64"]),
                day0=unb(d["day0_b64"]))
        if not t.head or not t.train_py or not _hex64(t.matrix_sha256):
            raise ValueError("a trained record holds a head, a train.py and a dataset hash")
        return t


def check_head(head: bytes) -> None:
    from fugal_subnet.v6 import head as H
    try:
        H.load(head)
    except Exception as e:  # noqa: BLE001 - any refusal of the loader is a failed job
        raise TrainingFailed(f"the trained head is not a v6 head ({type(e).__name__})") from None


def train(staging, train_py: bytes, dataset: Dataset, *, init_head: bytes | None = None,
          day0: bytes | None = None, timeout_s: float = T.TRAIN_WALL_SECS + T.STAGE_MARGIN_SECS,
          poll_s: float = 2.0) -> Trained:
    """Stage one job, wait for the trainer's result and return the head with its inputs.
    TrainingFailed when no v6 head comes back."""
    try:
        inputs = T.stage_job(staging, train_py, dataset.files, init_head=init_head, day0=day0)
    except (T.JobRefused, T.ScriptRefused) as e:
        raise TrainingFailed(f"the job was not staged: {e}") from None
    if inputs.matrix_sha256 != dataset.matrix_sha256:
        raise TrainingFailed("the staged dataset is not the fetched one")
    logger.info("v6: training job %s staged (train.py %s, dataset %s%s%s)", inputs.job_id,
                inputs.train_py_sha256[:16], inputs.matrix_sha256[:16],
                ", --init" if init_head is not None else "",
                ", day-0 labels" if day0 is not None else "")
    head = T.collect_head(staging, inputs, timeout_s=timeout_s, poll_s=poll_s)
    if head is None:
        raise TrainingFailed(f"job {inputs.job_id} returned no head")
    check_head(head)
    t = Trained(head=head, train_py=train_py, matrix_sha256=inputs.matrix_sha256,
                init_head=init_head, day0=day0)
    sha = lambda b: hashlib.sha256(b).hexdigest() if b is not None else ""  # noqa: E731
    if (sha(t.train_py), sha(t.init_head), sha(t.day0)) != (
            inputs.train_py_sha256, inputs.init_head_sha256, inputs.day0_sha256):
        raise TrainingFailed("the job's record does not match the inputs held")
    logger.info("v6: job %s trained head %s", inputs.job_id, t.head_sha256[:16])
    return t


# ---------- 3. the recipe source ----------

def recipe_source(trained: Trained, *, hotkey: str, attest: Callable[[bytes], bytes],
                  state_dir: str = "", encrypt=None):
    """The TD's RecipeSource for the trained head (tee/recipe_td.py), made at training time
    from the job's own inputs, its releases kept under `state_dir` when given."""
    from fugal_subnet.tee import recipe_td as R

    return R.RecipeSource(head=trained.head, train_py=trained.train_py,
                          matrix_sha256=trained.matrix_sha256, hotkey=hotkey, attest=attest,
                          init_head=trained.init_head, day0=trained.day0, encrypt=encrypt,
                          state_dir=os.path.join(state_dir, "recipes") if state_dir else "")


# ---------- 4. kept across restarts ----------

def push_key(train_py: bytes, init_head_sha256: str = "", day0_request: str = "") -> str:
    """What names one push's training: train.py's hash, the --init head's hash and the
    day-0 request text."""
    doc = {"train_py_sha256": hashlib.sha256(train_py).hexdigest(),
           "init_head_sha256": init_head_sha256 or "", "day0": day0_request or ""}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def save_trained(state_dir: str, key: str, trained: Trained) -> None:
    os.makedirs(state_dir, mode=0o700, exist_ok=True)
    path = os.path.join(state_dir, f"trained-{key}.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(trained.doc(), f, sort_keys=True)
    os.replace(tmp, path)


def load_trained(state_dir: str, key: str, train_py: bytes) -> Trained | None:
    """The kept outcome of this push, or None (absent, unreadable, another train.py, or a
    head that no longer loads)."""
    try:
        with open(os.path.join(state_dir, f"trained-{key}.json"), encoding="utf-8") as f:
            t = Trained.from_doc(json.load(f))
        check_head(t.head)
    except (OSError, ValueError, KeyError, TypeError, TrainingFailed):
        return None
    return t if t.train_py == train_py else None


DAY0_FILES = ("rows.jsonl", "embeddings.npz", "dataset_manifest.json", "questions.jsonl",
              "day0.jsonl")


def _day0_dir(state_dir: str, key: str) -> str:
    return os.path.join(state_dir, f"day0-{key}")


def save_day0(state_dir: str, key: str, dataset: Dataset, day0: bytes) -> None:
    """Keep this push's day-0 labels with the dataset they were drawn from (all its files),
    written before the job is staged; the folder appears whole or not at all."""
    final = _day0_dir(state_dir, key)
    tmp = final + ".tmp"
    os.makedirs(state_dir, mode=0o700, exist_ok=True)
    if os.path.isdir(tmp):
        T._remove_tree(tmp)
    os.makedirs(tmp, mode=0o700)
    data = dict(dataset.files, **{"questions.jsonl": dataset.questions or b"",
                                  "day0.jsonl": day0})
    for name in DAY0_FILES:
        with open(os.path.join(tmp, name), "wb") as f:
            f.write(data[name])
    if os.path.isdir(final):
        T._remove_tree(final)
    os.replace(tmp, final)


def load_day0(state_dir: str, key: str, *, signers=None) -> tuple[Dataset, bytes] | None:
    """(the dataset, the day-0 labels) kept for this push, or None. The dataset is checked
    again exactly as a fetched one (trainer.dataset_sha256: the pinned signer and its own
    file hashes)."""
    d = _day0_dir(state_dir, key)
    try:
        data = {}
        for name in DAY0_FILES:
            with open(os.path.join(d, name), "rb") as f:
                data[name] = f.read()
    except OSError:
        return None
    files = {k: data[k] for k in ("rows.jsonl", "embeddings.npz", "dataset_manifest.json")}
    try:
        matrix = T.dataset_sha256(files, signers=signers)
    except T.JobRefused:
        return None
    return (Dataset(files=files, matrix_sha256=matrix,
                    questions=data["questions.jsonl"] or None), data["day0.jsonl"])


@dataclass(frozen=True)
class Push:
    """The operator's v6 training choices (tee/v6_options fields, checked by the receiver)."""

    train_py: bytes
    init_head_sha256: str = ""
    day0: str = ""

    @classmethod
    def from_fields(cls, fields: dict) -> Push | None:
        from fugal_subnet.tee import v6_options
        b64 = fields.get("v6_train_py_b64")
        if not b64:
            return None
        return cls(train_py=v6_options.decode_train_py(b64),
                   init_head_sha256=str(fields.get("v6_init_head_sha256") or ""),
                   day0=str(fields.get("v6_day0") or ""))

    def key(self) -> str:
        return push_key(self.train_py, self.init_head_sha256, self.day0)


def run(push: Push, *, store, netuid: int, staging: str, state_dir: str,
        day0_call: Callable | None = None, day0_prices: Callable[[list], dict] | None = None,
        signers=None, timeout_s: float = T.TRAIN_WALL_SECS + T.STAGE_MARGIN_SECS,
        poll_s: float = 2.0) -> Trained:
    """One push's head: the kept outcome when there is one, else fetch the public inputs,
    label day-0 (when asked), train, and keep the outcome. `day0_call(items, prices)` (the
    TD's metered calls) and `day0_prices(entries) -> {entry: Price}` (list prices from the
    public listing) are needed only for day-0 labels."""
    key = push.key()
    kept = load_trained(state_dir, key, push.train_py)
    if kept is not None:
        logger.info("v6: the head of this push was trained before (%s)", kept.head_sha256[:16])
        return kept
    day0 = None
    held = load_day0(state_dir, key, signers=signers) if push.day0 else None
    if held is not None:
        # Labels already paid for: train on them, with the dataset they were drawn from.
        ds, day0 = held
        logger.info("v6: day-0 labels of this push were made before (dataset %s); not "
                    "labelling again", ds.matrix_sha256[:16])
    else:
        ds = fetch_dataset(store, netuid, signers=signers)
    init = fetch_init_head(store, netuid, push.init_head_sha256) if push.init_head_sha256 \
        else None
    if push.day0 and day0 is None:
        if day0_call is None or day0_prices is None:
            raise TrainingFailed("day-0 labels need the TD's metered proxy")
        from fugal_subnet.tee import day0 as D0
        req = D0.parse_request(push.day0)
        day0 = day0_labels(push.day0, ds, call=day0_call,
                           prices=day0_prices(list(req.entries)))
        save_day0(state_dir, key, ds, day0)
    trained = train(staging, push.train_py, ds, init_head=init, day0=day0,
                    timeout_s=timeout_s, poll_s=poll_s)
    save_trained(state_dir, key, trained)
    return trained


class Background:
    """`run` and `recipe_source` in a thread of the miner process: the head and its recipe
    source once ready (`result`). A failure is logged (its reason, never a key) and `run` is
    tried again, first after `retry_s` and then backing off to `retry_max_s`, until a head is
    trained or `stop` is called: the D28 dataset may be published after the TD starts, and
    nothing is paid twice (the kept outcome, the kept day-0 labels)."""

    def __init__(self):
        import threading
        self._lock = threading.Lock()
        self._result = None
        self._stop = threading.Event()
        self.error = ""
        self.attempts = 0
        self.thread = None

    @classmethod
    def start(cls, push: Push, *, store, netuid: int, staging: str, state_dir: str, hotkey: str,
              attest: Callable[[bytes], bytes], day0_call: Callable | None = None,
              day0_prices: Callable | None = None, encrypt=None, signers=None,
              timeout_s: float = T.TRAIN_WALL_SECS + T.STAGE_MARGIN_SECS,
              poll_s: float = 2.0, retry_s: float = RETRY_S,
              retry_max_s: float = RETRY_MAX_S) -> Background:
        import threading
        bg = cls()

        def attempt() -> bool:
            bg.attempts += 1
            try:
                trained = run(push, store=store, netuid=netuid, staging=staging,
                              state_dir=state_dir, day0_call=day0_call,
                              day0_prices=day0_prices, signers=signers, timeout_s=timeout_s,
                              poll_s=poll_s)
                source = recipe_source(trained, hotkey=hotkey, attest=attest,
                                       state_dir=state_dir, encrypt=encrypt)
            except TrainingFailed as e:
                bg.error = str(e)
            except ValueError as e:            # a day-0 request or script outside its rule
                bg.error = f"{type(e).__name__}: {e}"
            except Exception as e:  # noqa: BLE001 - logged by type only; the miner goes on
                bg.error = f"unexpected {type(e).__name__}"
            else:
                with bg._lock:
                    bg._result = (trained, source)
                bg.error = ""
                return True
            return False

        def work():
            wait = float(retry_s)
            while not bg._stop.is_set():
                if attempt():
                    return
                logger.error("v6: no head was trained yet (attempt %d): %s; trying again in "
                             "%.0f s", bg.attempts, bg.error, wait)
                if bg._stop.wait(wait):
                    return
                wait = min(wait * 2, float(retry_max_s))

        bg.thread = threading.Thread(target=work, name="v6-train", daemon=True)
        bg.thread.start()
        return bg

    def result(self):
        """(Trained, RecipeSource) once the head is ready, else None."""
        with self._lock:
            return self._result

    def stop(self) -> None:
        """No further attempt (one already running finishes)."""
        self._stop.set()

    def wait(self, timeout: float | None = None):
        if self.thread is not None:
            self.thread.join(timeout)
        return self.result()
