"""Protocol v6 in-box training end to end (fugal_subnet/tee/train_v6.py, design D31): the
signed public dataset from the store, the starter train.py run by the trainer, the head read
back, the recipe source made from the job's own inputs, the head adopted and committed with
a proposal, and the recipe release checked the way validators check it. No network: the
store is a dict, the quote and the drand seal are stand-ins."""
import base64
import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from fugal_subnet.tee import harness_v6 as h6
from fugal_subnet.tee import recipe_td as RT
from fugal_subnet.tee import train_v6 as TV
from fugal_subnet.tee import trainer as T
from fugal_subnet.v6 import head as H
from fugal_subnet.v6 import plan as P
from fugal_subnet.v6 import recipe as R
from fugal_subnet.v6 import wiring as Wi
from scripts.v6 import common

from .test_v6_trainer import _pinned_test_signer, _signer  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
STARTER = (REPO / "scripts" / "v6" / "train.py").read_bytes()
NETUID = 70
HOTKEY = "5Ftesthotkey"
ENTRIES = ("a/m@low", "b/m@high")


def _question(i):
    r = {"family": "chat", "source": "generated",
         "messages": [{"role": "user", "content": f"What is {i} plus {i}?"}], "tools": [],
         "grader": {"kind": "exact", "answer": str(2 * i), "normalize": "number"}}
    return common.finalize_row(r, 12 + i)


def signed_dataset(n=24):
    """A signed D28 dataset in the store's layout: {key: bytes}."""
    from fugal_subnet.v6 import dataset as D28
    rng = np.random.default_rng(5)
    questions = [_question(i) for i in range(n)]
    rows = [{"qid": q["qid"], "family": "chat", "source": "generated", "entry": e,
             "y": int(rng.integers(0, 2)), "cost_nd": 1000 + k, "prompt_tokens": 12,
             "completion_tokens": 4, "origin": "coverage" if k % 2 else "exam",
             "batch_id": "b1", "epoch": 1}
            for k, q in enumerate(questions) for e in ENTRIES]
    rows_b = "".join(common.canonical(r) + "\n" for r in rows).encode()
    import io
    buf = io.BytesIO()
    np.savez(buf, qid=np.asarray([q["qid"] for q in questions]),
             emb=rng.normal(size=(n, 1024)).astype("<f4"))
    emb_b = buf.getvalue()
    q_b = "".join(common.canonical(q) + "\n" for q in sorted(questions, key=lambda q: q["qid"])
                  ).encode()
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    man = D28.sign_manifest({"format": "fugal-dataset-v6", "date": "2026-12-27",
                             "rows_file": "rows.jsonl", "embeddings_file": "embeddings.npz",
                             "rows_sha256": sha(rows_b), "embeddings_sha256": sha(emb_b),
                             "questions_file": "questions.jsonl",
                             "questions_sha256": sha(q_b)}, _signer())
    man_b = json.dumps(man, sort_keys=True).encode()
    base = f"{NETUID}/v6/dataset/"
    return {base + "dataset_manifest.json": man_b, base + f"{sha(rows_b)}.jsonl": rows_b,
            base + f"{sha(emb_b)}.npz": emb_b, base + f"{sha(q_b)}.jsonl": q_b}, questions


def dict_store(objects):
    def fetch(key, limit, check):
        data = objects.get(key)
        return data if data is not None and len(data) <= limit and check(data) else None
    return Wi.Store(fetch=fetch)


class TrainerService:
    """The trainer service's loop (trainer.serve without the sandbox check), in a thread."""

    def __init__(self, staging):
        self.staging, self.stop, self.ran = staging, threading.Event(), []
        self.t = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        while not self.stop.is_set():
            for job in T.pending_jobs(self.staging):
                self.ran.append(T.run_job(self.staging, job, cpu_secs=600, wall_secs=600,
                                          check_sandbox=False))
            time.sleep(0.05)

    def __enter__(self):
        self.t.start()
        return self

    def __exit__(self, *a):
        self.stop.set()
        self.t.join(10)


def fake_encrypt(data, round_):
    return b"CT:" + str(round_).encode() + b":" + data[::-1], round_


def fake_decrypt(ct):
    return ct.split(b":", 2)[2][::-1]


def attest(rd):
    return b"Q" + bytes(rd)


def verify_quote(q):
    if not q.startswith(b"Q"):
        raise ValueError("not a quote")
    return q[1:]


@pytest.fixture
def staging(tmp_path):
    p = tmp_path / "staging"
    p.mkdir()
    return p


def test_push_to_paid_recipe_end_to_end(tmp_path, staging):
    objects, _ = signed_dataset()
    store = dict_store(objects)
    push = TV.Push.from_fields({"v6_train_py_b64": base64.b64encode(STARTER).decode()})
    state = tmp_path / "state"
    with TrainerService(staging) as svc:
        trained = TV.run(push, store=store, netuid=NETUID, staging=str(staging),
                         state_dir=str(state), timeout_s=300, poll_s=0.05)
    assert len(svc.ran) == 1 and svc.ran[0]["exit_code"] == 0
    head = H.load(trained.head)
    assert set(head.models) <= set(ENTRIES)
    man_b = objects[f"{NETUID}/v6/dataset/dataset_manifest.json"]
    assert trained.matrix_sha256 == hashlib.sha256(man_b).hexdigest()
    assert trained.train_py == STARTER and trained.init_head is None and trained.day0 is None
    assert svc.ran[0]["head_sha256"] == trained.head_sha256
    assert T.open_jobs(staging) == [] and list((staging / "out").iterdir()) == []

    # the recipe source, made at training time from the job's inputs
    src = TV.recipe_source(trained, hotkey=HOTKEY, attest=attest, state_dir=str(state),
                           encrypt=fake_encrypt)
    miner = Wi.MinerV6(subtensor=None, netuid=NETUID, hotkey=HOTKEY, root_hotkey="root",
                       store=store, blocks_per_epoch=360, v6_block=3600, head_data=b"old",
                       run_cells=None, attest=attest, propose="b/m@high")
    miner.adopt(trained.head, src)
    assert miner.head_data == trained.head and miner.recipe is src
    assert miner.commitment_fields() == [trained.head_sha256, "propose:b/m@high"]
    assert P.parse_propose_field(miner.commitment_fields()[1]) == ("b/m", "high")

    # the exam epoch's proof carries the binding and quote; validators check the quote only
    t_exam = 1_800_000_000
    rel = src.release_for(t_exam)
    assert rel.ciphertext == b""
    b = R.verify_release(rel, head_sha256=trained.head_sha256, hotkey=HOTKEY,
                         seat_epoch_start_unix=t_exam, verify_quote=verify_quote)
    assert b.train_py_sha256 == hashlib.sha256(STARTER).hexdigest()
    assert b.matrix_sha256 == trained.matrix_sha256
    assert b.init_head_sha256 == "" and b.day0_sha256 == ""
    # a plan names the recorded binding: the ciphertext rides in the next proof
    full = src.release_for(t_exam + 8640, recorded=b.ciphertext_sha256)
    assert full.binding == b and full.ciphertext
    R.check_ciphertext(full.ciphertext, b)
    train_py, day0 = R.open_recipe(full.ciphertext, b, fake_decrypt)
    assert train_py == STARTER and day0 is None

    # a restarted TD: the same head without another job, and the recorded release kept
    with TrainerService(staging) as svc2:
        again = TV.run(push, store=store, netuid=NETUID, staging=str(staging),
                       state_dir=str(state), timeout_s=5, poll_s=0.05)
    assert again == trained and svc2.ran == []
    src2 = TV.recipe_source(again, hotkey=HOTKEY, attest=attest, state_dir=str(state),
                            encrypt=fake_encrypt)
    kept = src2.release_for(0, recorded=b.ciphertext_sha256)
    assert kept is not None and kept.binding == b and kept.ciphertext == full.ciphertext


def test_init_head_and_day0_labels_are_bound(tmp_path, staging):
    objects, questions = signed_dataset()
    # a published winner head to start from
    with TrainerService(staging):
        first = TV.run(TV.Push(STARTER), store=dict_store(objects), netuid=NETUID,
                       staging=str(staging), state_dir=str(tmp_path / "s1"), timeout_s=300,
                       poll_s=0.05)
    init = first.head
    objects[f"heads/{NETUID}/{first.head_sha256}.npz"] = init
    calls = []

    def day0_call(items, prices):
        calls.append([(q["qid"], e) for q, e in items])
        return [h6.CellResult(qid=q["qid"], entry=e, failed=False, y=i % 2, answer_sha256="0" * 64,
                              prompt_tokens=12, completion_tokens=3,
                              cost_pd=prices[e].cost_pd(12, 3), upstream="gateway",
                              latency_ms=5) for i, (q, e) in enumerate(items)]

    push = TV.Push(STARTER, init_head_sha256=first.head_sha256,
                   day0='{"entries": ["c/new@high"], "count": 5}')
    with TrainerService(staging) as svc:
        trained = TV.run(push, store=dict_store(objects), netuid=NETUID, staging=str(staging),
                         state_dir=str(tmp_path / "s2"), timeout_s=300, poll_s=0.05,
                         day0_call=day0_call,
                         day0_prices=lambda es: {e: h6.Price(1_000_000, 2_000_000) for e in es})
    assert svc.ran[0]["init_head_sha256"] == first.head_sha256
    assert len(calls) == 1 and len(calls[0]) == 5 and {e for _q, e in calls[0]} == {"c/new@high"}
    qids = {q["qid"] for q in questions}
    assert {q for q, _e in calls[0]} <= qids
    day0_rows = [json.loads(ln) for ln in trained.day0.decode().splitlines()]
    assert len(day0_rows) == 5 and all(r["origin"] == "day0" for r in day0_rows)
    assert svc.ran[0]["day0_sha256"] == hashlib.sha256(trained.day0).hexdigest()
    src = TV.recipe_source(trained, hotkey=HOTKEY, attest=attest, encrypt=fake_encrypt)
    t0 = 1_800_000_000
    b = R.verify_release(src.release_for(t0), head_sha256=trained.head_sha256, hotkey=HOTKEY,
                         seat_epoch_start_unix=t0, verify_quote=verify_quote,
                         published_winners=[first.head_sha256])
    assert b.init_head_sha256 == first.head_sha256
    assert b.day0_sha256 == hashlib.sha256(trained.day0).hexdigest()
    with pytest.raises(R.RecipeRefused, match="published winner"):
        R.verify_release(src.release_for(t0), head_sha256=trained.head_sha256, hotkey=HOTKEY,
                         seat_epoch_start_unix=t0, verify_quote=verify_quote)
    full = src.release_for(t0 + 1, recorded=b.ciphertext_sha256)
    assert R.open_recipe(full.ciphertext, b, fake_decrypt) == (STARTER, trained.day0)


def test_inputs_that_do_not_check_give_no_head(tmp_path, staging):
    objects, _ = signed_dataset()
    store = dict_store(objects)
    # an --init head that is not published
    with pytest.raises(TV.TrainingFailed, match="not published"):
        TV.run(TV.Push(STARTER, init_head_sha256="ab" * 32), store=store, netuid=NETUID,
               staging=str(staging), state_dir=str(tmp_path / "s"), timeout_s=1)
    # a dataset manifest not signed by a pinned signer
    unsigned = dict(objects)
    key = f"{NETUID}/v6/dataset/dataset_manifest.json"
    man = json.loads(unsigned[key])
    man["signature"] = "00" * 64
    unsigned[key] = json.dumps(man).encode()
    with pytest.raises(TV.TrainingFailed, match="signature|signed"):
        TV.fetch_dataset(dict_store(unsigned), NETUID)
    # no dataset at all
    with pytest.raises(TV.TrainingFailed, match="not in the store"):
        TV.fetch_dataset(dict_store({}), NETUID)
    # day-0 without the metered path
    with pytest.raises(TV.TrainingFailed, match="metered"):
        TV.run(TV.Push(STARTER, day0='{"entries": ["c/new@high"], "count": 5}'), store=store,
               netuid=NETUID, staging=str(staging), state_dir=str(tmp_path / "s"), timeout_s=1)


def test_a_script_that_writes_no_v6_head_fails(tmp_path, staging):
    objects, _ = signed_dataset()
    bad = (b"import argparse\nap = argparse.ArgumentParser()\n"
           b"[ap.add_argument(f) for f in ('--matrix', '--init', '--day0', '--output', '--seed')]\n"
           b"a = ap.parse_args()\nopen(a.output, 'wb').write(b'not a head')\n")
    with TrainerService(staging):
        with pytest.raises(TV.TrainingFailed, match="not a v6 head"):
            TV.run(TV.Push(bad), store=dict_store(objects), netuid=NETUID, staging=str(staging),
                   state_dir=str(tmp_path / "s"), timeout_s=60, poll_s=0.05)
    assert not list((tmp_path / "s").glob("trained-*.json")) if (tmp_path / "s").exists() else True


def test_background_training_hands_over_head_and_source(tmp_path, staging):
    objects, _ = signed_dataset()
    with TrainerService(staging):
        bg = TV.Background.start(TV.Push(STARTER), store=dict_store(objects), netuid=NETUID,
                                 staging=str(staging), state_dir=str(tmp_path / "s"),
                                 hotkey=HOTKEY, attest=attest, encrypt=fake_encrypt,
                                 timeout_s=300, poll_s=0.05)
        got = bg.wait(300)
    assert got is not None and bg.error == ""
    trained, src = got
    assert isinstance(src, RT.RecipeSource) and src.head_sha256 == trained.head_sha256
    failed = TV.Background.start(TV.Push(STARTER), store=dict_store({}), netuid=NETUID,
                                 staging=str(staging), state_dir=str(tmp_path / "s2"),
                                 hotkey=HOTKEY, attest=attest, timeout_s=1, retry_s=30)
    deadline = time.monotonic() + 30
    while failed.attempts < 1 or not failed.error:
        assert time.monotonic() < deadline
        time.sleep(0.05)
    failed.stop()
    assert failed.wait(5) is None and "not in the store" in failed.error


def test_background_retries_until_the_dataset_is_published(tmp_path, staging):
    """Review round 2, #3: a TD started before the first signed dataset exists trains once
    it appears, with no restart."""
    objects, _ = signed_dataset()
    live = {}
    with TrainerService(staging):
        bg = TV.Background.start(TV.Push(STARTER), store=dict_store(live), netuid=NETUID,
                                 staging=str(staging), state_dir=str(tmp_path / "s"),
                                 hotkey=HOTKEY, attest=attest, encrypt=fake_encrypt,
                                 timeout_s=300, poll_s=0.05, retry_s=0.05, retry_max_s=0.2)
        deadline = time.monotonic() + 30
        while bg.attempts < 2:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert bg.result() is None and "not in the store" in bg.error
        live.update(objects)                      # the dataset is published
        got = bg.wait(300)
    assert got is not None and bg.error == "" and bg.attempts >= 3
    bg.stop()


def test_day0_labels_are_kept_before_training_and_never_bought_twice(tmp_path, staging):
    """Review round 2, #2: day-0 labels are written to the TD's state before the job is
    staged; a failed job, a retry or a restart trains on them without calling again, even
    when a newer dataset has been published meanwhile."""
    objects, _ = signed_dataset()
    calls = []

    def day0_call(items, prices):
        calls.append(len(items))
        return [h6.CellResult(qid=q["qid"], entry=e, failed=False, y=1, answer_sha256="0" * 64,
                              prompt_tokens=12, completion_tokens=3,
                              cost_pd=prices[e].cost_pd(12, 3), upstream="gateway",
                              latency_ms=5) for q, e in items]

    prices = lambda es: {e: h6.Price(1_000_000, 2_000_000) for e in es}  # noqa: E731
    push = TV.Push(STARTER, day0='{"entries": ["c/new@high"], "count": 4}')
    state = tmp_path / "state"
    # no trainer is running: the job returns no head, after the labels were paid for
    with pytest.raises(TV.TrainingFailed, match="no head"):
        TV.run(push, store=dict_store(objects), netuid=NETUID, staging=str(staging),
               state_dir=str(state), timeout_s=0.5, poll_s=0.05, day0_call=day0_call,
               day0_prices=prices)
    assert calls == [4]
    for job in T.open_jobs(staging):
        T.close_job(staging, job)
    # a newer dataset is published; the kept labels still train with the one they came from
    newer, _ = signed_dataset(n=30)
    with TrainerService(staging):
        trained = TV.run(push, store=dict_store(newer), netuid=NETUID, staging=str(staging),
                         state_dir=str(state), timeout_s=300, poll_s=0.05,
                         day0_call=day0_call, day0_prices=prices)
    assert calls == [4]
    old_man = objects[f"{NETUID}/v6/dataset/dataset_manifest.json"]
    assert trained.matrix_sha256 == hashlib.sha256(old_man).hexdigest()
    assert len(trained.day0.decode().splitlines()) == 4


def test_a_kept_release_for_another_head_is_not_used(tmp_path):
    src = RT.RecipeSource(head=b"HEAD", train_py=b"x=1\n", matrix_sha256="a" * 64,
                          hotkey=HOTKEY, attest=attest, encrypt=fake_encrypt,
                          state_dir=str(tmp_path))
    b = src.release_for(1_800_000_000).binding
    other = RT.RecipeSource(head=b"HEAD", train_py=b"x=2\n", matrix_sha256="a" * 64,
                            hotkey=HOTKEY, attest=attest, encrypt=fake_encrypt,
                            state_dir=str(tmp_path))
    assert other.release_for(0, recorded=b.ciphertext_sha256) is None
    same = RT.RecipeSource(head=b"HEAD", train_py=b"x=1\n", matrix_sha256="a" * 64,
                           hotkey=HOTKEY, attest=attest, encrypt=fake_encrypt,
                           state_dir=str(tmp_path))
    assert same.release_for(0, recorded=b.ciphertext_sha256).binding == b


def test_the_adopted_recipe_must_be_the_heads():
    miner = Wi.MinerV6(subtensor=None, netuid=NETUID, hotkey=HOTKEY, root_hotkey="root",
                       store=None, blocks_per_epoch=360, v6_block=3600, head_data=b"",
                       run_cells=None, attest=attest)
    src = RT.RecipeSource(head=b"HEAD", train_py=b"x=1\n", matrix_sha256="a" * 64,
                          hotkey=HOTKEY, attest=attest)
    with pytest.raises(ValueError):
        miner.adopt(b"OTHER", src)
    miner.adopt(b"HEAD", src)
    assert miner.commitment_fields() == [hashlib.sha256(b"HEAD").hexdigest()]
    with pytest.raises(ValueError):
        Wi.MinerV6(subtensor=None, netuid=NETUID, hotkey=HOTKEY, root_hotkey="root", store=None,
                   blocks_per_epoch=360, v6_block=3600, head_data=b"", run_cells=None,
                   attest=attest, propose="not an entry")
