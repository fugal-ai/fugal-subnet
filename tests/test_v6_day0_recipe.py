"""Protocol v6 day-0 labels (tee/day0.py) and the recipe seal (tee/recipe_td.py), design
D31. No network: the drand encryption is offline, decryption is a stub."""
import hashlib
import json

import pytest

from fugal_subnet.tee import day0 as D
from fugal_subnet.tee import harness_v6 as h6
from fugal_subnet.tee import recipe_td as R

D28 = hashlib.sha256(b"dataset-manifest").hexdigest()
QIDS = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(500)]


# ---------- the request ----------

def test_request_in_rule():
    r = D.parse_request('{"entries": ["openai/gpt-x@high", "acme/small@low"], "count": 2000}')
    assert r.entries == ("openai/gpt-x@high", "acme/small@low") and r.count == 2000


@pytest.mark.parametrize("text", [
    "not json", "[]", '{"entries": ["a/b@high"]}',
    '{"entries": ["a/b@high"], "count": 0}', '{"entries": ["a/b@high"], "count": 2001}',
    '{"entries": ["a/b@high"], "count": true}', '{"entries": [], "count": 5}',
    '{"entries": ["a/b@high", "a/c@high", "a/d@high", "a/e@high", "a/f@high"], "count": 5}',
    '{"entries": ["a/b@high", "a/b@high"], "count": 5}', '{"entries": ["a/b"], "count": 5}',
    '{"entries": ["a/b@high"], "count": 5, "qids": ["00"]}',
    '{"entries": ["a/b@high"], "count": 5, "prompt": "write this"}',
])
def test_request_out_of_rule(text):
    with pytest.raises(D.Day0Refused):
        D.parse_request(text)


# ---------- the draw ----------

def test_draw_follows_the_published_formula():
    seed = hashlib.sha256(b"fugal-day0-v6" + bytes.fromhex(D28) + b"openai/gpt-x@high").digest()
    want = sorted(QIDS, key=lambda q: hashlib.sha256(seed + bytes.fromhex(q)).digest())[:25]
    assert D.draw(D28, "openai/gpt-x@high", QIDS, 25) == want


def test_day0_draw_cannot_be_steered_by_order_or_duplicates():
    a = D.draw(D28, "openai/gpt-x@high", QIDS, 40)
    b = D.draw(D28, "openai/gpt-x@high", list(reversed(QIDS)) + QIDS[:50], 40)
    assert a == b


def test_day0_draw_depends_on_dataset_and_entry_only():
    a = D.draw(D28, "openai/gpt-x@high", QIDS, 40)
    assert a != D.draw(D28, "openai/gpt-x@low", QIDS, 40)
    other = hashlib.sha256(b"another dataset").hexdigest()
    assert a != D.draw(other, "openai/gpt-x@high", QIDS, 40)
    assert len(set(a)) == 40


def test_draw_takes_all_when_the_dataset_is_small():
    assert sorted(D.draw(D28, "a/b@high", QIDS[:5], 2000)) == sorted(QIDS[:5])


def test_draw_refuses_malformed_hashes():
    with pytest.raises(ValueError):
        D.draw("ABC", "a/b@high", QIDS, 3)
    with pytest.raises(ValueError):
        D.draw(D28.upper(), "a/b@high", QIDS, 3)


def test_plan_covers_each_entry():
    req = D.Day0Request(("a/b@high", "c/d@low"), 3)
    cells = D.plan(req, D28, QIDS)
    assert len(cells) == 6 and [e for _, e in cells] == ["a/b@high"] * 3 + ["c/d@low"] * 3


# ---------- labelling ----------

def make_row(i):
    r = {"family": "chat", "source": "generated",
         "messages": [{"role": "user", "content": f"Say {i} in one word."}], "tools": [],
         "grader": {"kind": "constraints", "checks": [{"type": "max_words", "n": 1}]}}
    r["qid"] = h6.qid_of(r)
    r["in_tokens"] = 12
    return r


ROWS = [make_row(i) for i in range(30)]
BY_QID = {r["qid"]: r for r in ROWS}


def fake_run_cells(calls):
    def run(proxy, items, epoch_id, prices, entry_limits=None):
        calls.append(items)
        return [h6.CellResult(q["qid"], e, failed=(k == 0), y=1, answer_sha256="" if k == 0 else "h",
                              prompt_tokens=10, completion_tokens=5, cost_pd=12_345_678,
                              upstream="gateway", latency_ms=1)
                for k, (q, e) in enumerate(items)]
    return run


def test_label_calls_only_drawn_rows_and_writes_d28_rows():
    calls = []
    req = D.Day0Request(("a/b@high",), 4)
    rows = D.label(req, D28, list(BY_QID), BY_QID, proxy=None, prices={},
                   run_cells=fake_run_cells(calls))
    drawn = D.draw(D28, "a/b@high", list(BY_QID), 4)
    assert [q["qid"] for q, _ in calls[0]] == drawn
    assert len(rows) == 3, "a failed call gives no label"
    assert rows[0]["origin"] == "day0" and rows[0]["cost_nd"] == 12_346
    assert set(rows[0]) == {"qid", "family", "source", "entry", "y", "cost_nd", "prompt_tokens",
                            "completion_tokens", "origin", "batch_id", "epoch"}
    text = D.day0_jsonl(rows)
    assert text.count(b"\n") == 3 and json.loads(text.splitlines()[0])["qid"] == rows[0]["qid"]


def test_day0_rows_that_do_not_hash_to_their_qid_are_refused_before_any_call():
    calls = []
    changed = {q: dict(r, messages=[{"role": "user", "content": "something else"}])
               for q, r in BY_QID.items()}
    with pytest.raises(D.Day0Refused, match="hash"):
        D.label(D.Day0Request(("a/b@high",), 3), D28, list(BY_QID), changed, None, {},
                run_cells=fake_run_cells(calls))
    assert not calls


def test_day0_missing_row_is_refused():
    with pytest.raises(D.Day0Refused, match="no released row"):
        D.label(D.Day0Request(("a/b@high",), 3), D28, list(BY_QID), {}, None, {},
                run_cells=fake_run_cells([]))


def test_day0_row_filed_under_another_qid_is_refused():
    a, b = ROWS[0], ROWS[1]
    swapped = dict(BY_QID)
    swapped[a["qid"]], swapped[b["qid"]] = b, a
    with pytest.raises(D.Day0Refused):
        D.label(D.Day0Request(("a/b@high",), 30), D28, list(BY_QID), swapped, None, {},
                run_cells=fake_run_cells([]))


# ---------- the recipe ----------

H = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731


def fake_encrypt(data, round_):
    return b"CT:" + str(round_).encode() + b":" + data[::-1], round_


def test_drand_rounds():
    assert R.drand_round_at(R.DRAND_GENESIS_UNIX) == 1
    assert R.drand_round_at(R.DRAND_GENESIS_UNIX + 3) == 2
    t0 = 1_800_000_000
    assert R.target_round(t0) == R.drand_round_at(t0 + 86_400)
    assert R.target_round_ok(R.target_round(t0), t0)
    assert not R.target_round_ok(R.target_round(t0) - 1, t0)
    assert not R.target_round_ok(R.target_round(t0) + 1000, t0)
    with pytest.raises(R.RecipeRefused):
        R.drand_round_at(0)


def test_build_release_binds_everything():
    seen = {}

    def attest(rd):
        seen["rd"] = rd
        return b"QUOTE" + rd

    rel = R.build_release(head=b"HEAD", train_py=b"print(1)\n", matrix_sha256="m" * 0 + "a" * 64,
                          init_head=None, day0=b"rows\n", seat_epoch_start_unix=1_800_000_000,
                          hotkey="5Fhot", attest=attest, encrypt=fake_encrypt)
    b = rel.binding
    assert b.head_sha256 == H(b"HEAD") and b.train_py_sha256 == H(b"print(1)\n")
    assert b.init_head_sha256 == "" and b.day0_sha256 == H(b"rows\n")
    assert b.ciphertext_sha256 == H(rel.ciphertext) and b.target_round == R.target_round(1_800_000_000)
    assert seen["rd"] == R.report_data(b) and len(seen["rd"]) == 64
    assert R.verify_report_data(b, seen["rd"])
    assert R.check_release(rel) == b
    assert R.parse_binding(json.loads(json.dumps(b.doc()))) == b


def test_any_change_breaks_the_binding():
    b = R.make_binding(head=b"H", train_py=b"x=1\n", matrix_sha256="a" * 64, init_head=b"I",
                       day0=None, ciphertext=b"C", round_=99, hotkey="5F")
    rd = R.report_data(b)
    import dataclasses
    for field, value in (("head_sha256", H(b"H2")), ("train_py_sha256", H(b"y")),
                         ("matrix_sha256", "b" * 64), ("init_head_sha256", ""),
                         ("day0_sha256", H(b"d")), ("ciphertext_sha256", H(b"C2")),
                         ("target_round", 100), ("hotkey", "5G")):
        assert not R.verify_report_data(dataclasses.replace(b, **{field: value}), rd), field


def test_recipe_report_data_is_domain_tagged():
    b = R.make_binding(head=b"H", train_py=b"x=1\n", matrix_sha256="a" * 64, init_head=None,
                       day0=None, ciphertext=b"C", round_=1, hotkey="5F")
    assert R.report_data(b)[32:] == hashlib.sha256(b"fugal-recipe-v6").digest()


def test_open_recipe_checks_the_plaintext():
    rel = R.build_release(head=b"H", train_py=b"x=1\n", matrix_sha256="a" * 64, init_head=None,
                          day0=b"d\n", seat_epoch_start_unix=1_800_000_000, hotkey="5F",
                          attest=lambda rd: b"Q", encrypt=fake_encrypt)

    def decrypt(ct):
        return ct.split(b":", 2)[2][::-1]
    assert R.open_recipe(rel.ciphertext, rel.binding, decrypt=decrypt) == (b"x=1\n", b"d\n")
    with pytest.raises(R.RecipeRefused, match="ciphertext"):
        R.open_recipe(rel.ciphertext + b"x", rel.binding, decrypt=decrypt)
    forged = R.recipe_plaintext(b"x=2\n", b"d\n")
    with pytest.raises(R.RecipeRefused, match="train.py"):
        R.open_recipe(rel.ciphertext, rel.binding, decrypt=lambda c: forged)
    with pytest.raises(R.RecipeRefused, match="not passed"):
        R.open_recipe(rel.ciphertext, rel.binding, decrypt=lambda c: None)


def test_seal_with_bittensor_drand_offline():
    pytest.importorskip("bittensor_drand")
    round_ = R.target_round(1_900_000_000)
    ct = R.seal(b"x=1\n", None, round_)
    assert isinstance(ct, bytes) and len(ct) > 32


def test_build_release_refuses_an_oversized_script():
    from fugal_subnet.tee.trainer import ScriptRefused
    with pytest.raises(ScriptRefused):
        R.build_release(head=b"H", train_py=b"#" * 20_000, matrix_sha256="a" * 64, init_head=None,
                        day0=None, seat_epoch_start_unix=1_800_000_000, hotkey="5F",
                        attest=lambda rd: b"Q", encrypt=fake_encrypt)


def test_release_only_for_a_paid_head_once():
    assert R.release_due("h1", {"h1", "h2"}, set())
    assert not R.release_due("h1", {"h1"}, {"h1"})
    assert not R.release_due("h3", {"h1", "h2"}, set())


@pytest.mark.parametrize("bad", [dict(head_sha256="x"), dict(target_round=0), dict(hotkey=""),
                                 dict(day0_sha256="ABC")])
def test_binding_fields_are_checked(bad):
    good = dict(head_sha256="a" * 64, train_py_sha256="b" * 64, matrix_sha256="c" * 64,
                init_head_sha256="", day0_sha256="", ciphertext_sha256="d" * 64,
                target_round=5, hotkey="5F")
    with pytest.raises(R.RecipeRefused):
        R.RecipeBinding(**{**good, **bad})


def test_recipe_source_sends_the_ciphertext_only_for_the_recorded_binding():
    src = R.RecipeSource(head=b"HEAD", train_py=b"x=1\n", matrix_sha256="a" * 64, hotkey="5F",
                         attest=lambda rd: b"QUOTE" + rd, encrypt=fake_encrypt)
    t0 = 1_800_000_000
    first = src.release_for(t0)
    assert first.ciphertext == b"" and first.binding.target_round == R.target_round(t0)
    assert src.release_for(t0) == first                       # one seal per epoch
    later = src.release_for(t0 + 4320)
    assert later.binding != first.binding and later.ciphertext == b""
    full = src.release_for(t0 + 8640, recorded=first.binding.ciphertext_sha256)
    assert full.binding == first.binding and full.ciphertext
    assert R.check_release(full) == first.binding
    assert src.release_for(t0, recorded="0" * 64) is None
