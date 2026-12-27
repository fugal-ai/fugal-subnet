"""The root's recipe opener (D31, Publishing): a winner's timelocked recipe is decrypted once
its drand round has passed and published under recipes/<netuid>/<head>/, outside scoring.
No network: the drand decryption is a stand-in."""
from __future__ import annotations

import base64
import hashlib
import json
from types import SimpleNamespace

from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import recipe as R
from fugal_subnet.v6 import wiring as Wr

NOW = 1_800_000_000
PAST_ROUND = R.drand_round_at(NOW - 3600)
FUTURE_ROUND = R.drand_round_at(NOW + 3600)


def _recipe(head_byte: str, round_: int, day0: bytes | None = b'{"q":1}\n'):
    train_py = f"# recipe {head_byte}\nprint('train')\n".encode()
    plain = json.dumps({"format": R.PLAIN_FORMAT,
                        "train_py_b64": base64.b64encode(train_py).decode(),
                        "day0_b64": None if day0 is None else base64.b64encode(day0).decode()}
                       ).encode()
    ct = b"timelocked:" + plain                       # the stand-in "ciphertext"
    b = R.RecipeBinding(head_sha256=head_byte * 64, train_py_sha256=hashlib.sha256(train_py).hexdigest(),
                        matrix_sha256="b" * 64, init_head_sha256="",
                        day0_sha256=hashlib.sha256(day0).hexdigest() if day0 is not None else "",
                        ciphertext_sha256=hashlib.sha256(ct).hexdigest(), target_round=round_,
                        hotkey="5Fhotkey")
    return b, ct, train_py, day0


def _decrypt(ct: bytes):
    return ct[len(b"timelocked:"):] if ct.startswith(b"timelocked:") else None


def _pending(*recs):
    return {b.head_sha256: {"binding": b.doc(), "ciphertext_b64": base64.b64encode(ct).decode()}
            for b, ct, *_ in recs}


def test_a_recipe_past_its_round_is_opened_and_published():
    b, ct, train_py, day0 = _recipe("a", PAST_ROUND)
    store = {}
    left, opened, dropped = Wr.open_due_recipes(_pending((b, ct)), netuid=70, now_unix=NOW,
                                                upload=store.__setitem__, decrypt=_decrypt)
    assert opened == [b.head_sha256] and left == {} and dropped == {}
    root = f"recipes/70/{b.head_sha256}/"
    assert store[root + "train.py"] == train_py and store[root + "day0.jsonl"] == day0
    assert R.parse_binding(json.loads(store[root + "binding.json"])) == b


def test_a_recipe_before_its_round_stays_pending_and_is_not_decrypted():
    b, ct, *_ = _recipe("c", FUTURE_ROUND)
    calls = []
    left, opened, _d = Wr.open_due_recipes(
        _pending((b, ct)), netuid=70, now_unix=NOW, upload=lambda k, v: calls.append(k),
        decrypt=lambda c: calls.append("decrypt"))
    assert opened == [] and set(left) == {b.head_sha256} and calls == []
    # the beacon has not published yet: still pending
    b2, ct2, *_ = _recipe("d", PAST_ROUND)
    left, opened, _d = Wr.open_due_recipes(_pending((b2, ct2)), netuid=70, now_unix=NOW,
                                           upload=lambda k, v: None, decrypt=lambda c: None)
    assert opened == [] and set(left) == {b2.head_sha256}


def test_a_recipe_that_does_not_match_its_binding_is_dropped():
    b, ct, *_ = _recipe("e", PAST_ROUND, day0=None)
    bad = R.RecipeBinding(**{**b.__dict__, "train_py_sha256": "f" * 64})
    store = {}
    left, opened, dropped = Wr.open_due_recipes(_pending((bad, ct)), netuid=70, now_unix=NOW,
                                                upload=store.__setitem__, decrypt=_decrypt)
    assert opened == [] and left == {} and "train.py" in dropped[bad.head_sha256] and store == {}


def test_the_root_queues_posted_recipes_and_publishes_each_once(tmp_path):
    b_old, ct_old, *_ = _recipe("1", PAST_ROUND, day0=None)
    b_new, ct_new, *_ = _recipe("2", FUTURE_ROUND)
    store = {}
    v = SimpleNamespace(is_root=True, store=Wr.Store(fetch=lambda *a: None, put=store.__setitem__),
                        state_path=str(tmp_path / "state"), netuid=70)
    book = R.RecipeBook().add(1, b_old).add(1, b_new)
    res = SimpleNamespace(carry=SimpleNamespace(recipes=book), reveal={"recipe_ciphertexts": {
        b_old.head_sha256: base64.b64encode(ct_old).decode(),
        b_new.head_sha256: base64.b64encode(ct_new).decode(),
        "9" * 64: base64.b64encode(b"no binding recorded").decode()}})
    opened = Wr.ValidatorV6.open_recipes(v, res, now_unix=NOW, decrypt=_decrypt)
    assert opened == [b_old.head_sha256]
    assert f"recipes/70/{b_old.head_sha256}/train.py" in store
    assert f"recipes/70/{b_old.head_sha256}/day0.jsonl" not in store      # it had none
    # next epoch the same ciphertexts are posted again: nothing is put twice; the newer
    # recipe opens once its round has passed
    store.clear()
    later = NOW + 2 * 3600
    assert Wr.ValidatorV6.open_recipes(v, res, now_unix=later, decrypt=_decrypt) == [b_new.head_sha256]
    assert set(store) == {f"recipes/70/{b_new.head_sha256}/{n}"
                          for n in ("train.py", "day0.jsonl", "binding.json")}
    store.clear()
    assert Wr.ValidatorV6.open_recipes(v, res, now_unix=later, decrypt=_decrypt) == [] and not store
    # a follower publishes nothing
    assert Wr.ValidatorV6.open_recipes(SimpleNamespace(is_root=False, store=v.store), res) == []
    assert K.RECIPE_DELAY_S == 24 * 3600
