"""Protocol v6's question batches: the signed manifest, the H[i] table, the epoch's draw by
block hash, the released rows and the CPU embedding check.

The fixture tests/fixtures/v6_batch_tiny is a 10-row batch made by the batch builder
(scripts/v6/build_batch.py: fake embeddings, estimated tokens, seed 0a0b0c) and signed with
a TEST key whose seed is sha256(b"fugal-v6-test-batch-signer"); that key signs nothing else.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from fugal_subnet.v6 import backbone
from fugal_subnet.v6 import batch as B
from fugal_subnet.v6 import constants as K

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "v6_batch_tiny"
TEST_SEED = hashlib.sha256(b"fugal-v6-test-batch-signer").digest()
BATCH_SEED = bytes.fromhex("0a0b0c")             # the fixture's (public) batch seed


def _key():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    return Ed25519PrivateKey.from_private_bytes(TEST_SEED)


def _signer() -> str:
    from cryptography.hazmat.primitives import serialization
    return _key().public_key().public_bytes(serialization.Encoding.Raw,
                                                serialization.PublicFormat.Raw).hex()


def kw(**over):
    out = dict(signers=(_signer(),), w_tokens=2048, backbone_revision=backbone.REVISION)
    out.update(over)
    return out


def fixture():
    raw = (FIX / "manifest.json").read_bytes()
    man = B.parse_manifest(raw, **kw())
    table = B.load_table(man, (FIX / "table.bin").read_bytes())
    rows = [json.loads(ln) for ln in (FIX / "rows.jsonl").read_text("utf-8").splitlines()]
    embs = np.frombuffer((FIX / "emb.f32").read_bytes(), dtype="<f4").reshape(len(rows), K.EMB_DIM)
    return raw, man, table, rows, embs


def salt(i):
    return B.row_salt(BATCH_SEED, i)


def released(rows, embs, idx):
    return [B.Released(index=i, row=rows[i], emb=embs[i].copy(), salt=salt(i)) for i in idx]


def resign(doc: dict) -> dict:
    doc = dict(doc, signer=_signer(), signature="")
    doc["signature"] = _key().sign(B.signed_bytes(doc)).hex()
    return doc


# --- the manifest -------------------------------------------------------------------------------


def test_the_builders_signed_batch_verifies():
    _raw, man, table, rows, embs = fixture()
    assert man.count == len(rows) == 10
    for i, r in enumerate(rows):
        B.check_row(r)
        assert B.row_hash(r, embs[i].tobytes(), salt(i)) == table.h(i)
    salts = (FIX / "salts.bin").read_bytes()
    assert salts == b"".join(salt(i) for i in range(10))


def test_no_pinned_signer_means_no_batch_verifies(monkeypatch):
    raw = (FIX / "manifest.json").read_bytes()
    monkeypatch.setattr(K, "BATCH_SIGNERS", ())
    with pytest.raises(B.BatchRefused, match="pinned"):
        B.parse_manifest(raw, **kw(signers=None))


def test_the_owner_batch_key_is_the_one_pinned_signer():
    assert K.BATCH_SIGNERS == ("40e14bf47bbeab24bf3234bae7be94c4126853a4f39077feb65a869cd107aee0",)


def test_the_fixture_key_is_not_pinned():
    """The fixture's manifest is signed by a test key: with the real pin it is refused."""
    raw = (FIX / "manifest.json").read_bytes()
    with pytest.raises(B.BatchRefused):
        B.parse_manifest(raw, **kw(signers=None))


def test_any_changed_manifest_field_breaks_the_signature():
    doc = json.loads((FIX / "manifest.json").read_text())
    for k, v in (("count", 11), ("batch_id", "other"), ("table_sha256", "0" * 64),
                 ("w_tokens", 4096), ("seed_commitment", "1" * 64), ("pooling", "tail")):
        with pytest.raises(B.BatchRefused):
            B.parse_manifest(dict(doc, **{k: v}), **kw())


def test_a_manifest_signed_by_another_key_is_refused():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    other = Ed25519PrivateKey.from_private_bytes(b"\x07" * 32)
    doc = json.loads((FIX / "manifest.json").read_text())
    doc["signer"] = other.public_key().public_bytes(serialization.Encoding.Raw,
                                                    serialization.PublicFormat.Raw).hex()
    doc["signature"] = other.sign(B.signed_bytes(doc)).hex()
    with pytest.raises(B.BatchRefused, match="pinned"):
        B.parse_manifest(doc, **kw())
    assert B.parse_manifest(doc, **kw(signers=(doc["signer"],))).count == 10


def test_the_manifest_must_match_the_releases_window_and_backbone():
    doc = resign(dict(json.loads((FIX / "manifest.json").read_text()), w_tokens=4096))
    with pytest.raises(B.BatchRefused, match="W=4096"):
        B.parse_manifest(doc, **kw())
    assert B.parse_manifest(doc, **kw(w_tokens=4096)).w_tokens == 4096
    doc = resign(dict(json.loads((FIX / "manifest.json").read_text()), backbone_revision="x" * 40))
    with pytest.raises(B.BatchRefused, match="backbone"):
        B.parse_manifest(doc, **kw())
    doc = resign(dict(json.loads((FIX / "manifest.json").read_text()), pooling="tail"))
    with pytest.raises(B.BatchRefused, match="pooling"):
        B.parse_manifest(doc, **kw())
    assert B.parse_manifest(doc, **kw(pooling="tail")).pooling == "tail"


def test_manifest_shape_is_exact():
    doc = json.loads((FIX / "manifest.json").read_text())
    with pytest.raises(B.BatchRefused):
        B.parse_manifest(resign(dict(doc, extra=1)), **kw())
    with pytest.raises(B.BatchRefused):
        B.parse_manifest(resign(dict(doc, families={"tool": 1})), **kw())
    with pytest.raises(B.BatchRefused):
        B.parse_manifest(b'{"count": 1.5}', **kw())


def test_the_table_must_hash_to_the_manifest():
    _raw, man, table, _rows, _embs = fixture()
    data = bytearray(table.data)
    data[5] ^= 1
    with pytest.raises(B.BatchRefused):
        B.load_table(man, bytes(data))
    with pytest.raises(B.BatchRefused):
        B.load_table(man, table.data[:-32])


# --- the draw -----------------------------------------------------------------------------------


def test_the_draw_is_reproducible_and_keyed_by_the_batch_key():
    a = B.draw(b"\x01" * 32, 1000, 0, 50)
    assert a == B.draw(b"\x01" * 32, 1000, 0, 50)
    assert a != B.draw(b"\x02" * 32, 1000, 0, 50)
    assert len(set(a)) == 50 and all(0 <= i < 1000 for i in a)
    assert B.draw(b"\x01" * 32, 1000, 0, 80)[:50] == a          # longer draws extend


def test_the_keyed_order_is_a_permutation_and_the_cursor_never_repeats_a_row():
    for count in (1, 2, 3, 17, 500, 1024, 1025):
        order = B.draw(b"k", count, 0, count)
        assert sorted(order) == list(range(count))
    used: list[int] = []
    cursor = 0
    while cursor < 500:
        got = B.draw(b"key", 500, cursor, 37)
        assert not set(used) & set(got)
        used += got
        cursor += len(got)
    assert sorted(used) == list(range(500))                        # the batch ran out exactly
    assert B.draw(b"key", 500, 500, 10) == []
    assert used == B.draw(b"key", 500, 0, 500)                      # one order, read in steps
    with pytest.raises(ValueError):
        B.draw(b"key", 500, 501, 1)


def test_the_draw_is_close_to_uniform():
    counts = np.zeros(20, dtype=int)
    for t in range(2000):
        for i in B.draw(t.to_bytes(4, "big"), 20, 0, 1):
            counts[i] += 1
    assert counts.min() > 60 and counts.max() < 145


def test_a_large_batch_draws_quickly():
    import time
    t0 = time.monotonic()
    got = B.draw(b"big", 4_000_000, 1_234_567, 2_000)
    assert len(set(got)) == 2_000 and time.monotonic() - t0 < 10


# --- the release --------------------------------------------------------------------------------


def test_a_release_of_the_draw_verifies_and_round_trips():
    _raw, man, table, rows, embs = fixture()
    drawn = B.draw(b"\xaa" * 32, man.count, 1, 4)
    rel = released(rows, embs, drawn)
    raw = B.release_bytes(man.batch_id, 7, rel)
    bid, epoch, back = B.parse_release(raw)
    assert (bid, epoch) == (man.batch_id, 7)
    assert [r.index for r in back] == drawn
    B.check_release(table, back, drawn)
    assert B.release_bytes(bid, epoch, back) == raw


def test_a_release_that_is_not_the_draw_is_refused():
    _raw, man, table, rows, embs = fixture()
    drawn = B.draw(b"\xaa" * 32, man.count, 0, 4)
    other = [i for i in range(man.count) if i not in drawn][:4]
    with pytest.raises(B.BatchRefused, match="draw"):
        B.check_release(table, released(rows, embs, other), drawn)
    with pytest.raises(B.BatchRefused, match="draw"):
        B.check_release(table, released(rows, embs, list(reversed(drawn))), drawn)


def test_a_changed_row_or_embedding_is_refused():
    _raw, man, table, rows, embs = fixture()
    drawn = [1, 2]
    rel = released(rows, embs, drawn)
    bad = dict(rows[1], in_tokens=rows[1]["in_tokens"] + 1)
    with pytest.raises(B.BatchRefused, match="table"):
        B.check_release(table, [B.Released(1, bad, embs[1].copy(), salt(1)), rel[1]], drawn)
    e = embs[2].copy()
    e[0] += 1e-6
    with pytest.raises(B.BatchRefused, match="table"):
        B.check_release(table, [rel[0], B.Released(2, rows[2], e, salt(2))], drawn)
    with pytest.raises(B.BatchRefused, match="table"):
        B.check_release(table, [rel[0], B.Released(2, rows[2], embs[2].copy(), salt(3))],
                        drawn)
    msgs = dict(rows[1], messages=rows[1]["messages"] + [{"role": "user", "content": "x"}])
    with pytest.raises(B.BatchRefused, match="qid"):
        B.check_release(table, [B.Released(1, msgs, embs[1].copy(), salt(1)), rel[1]], drawn)


def test_the_row_grammar_is_the_harness_grammar():
    _raw, _man, _table, rows, _embs = fixture()
    r = rows[0]
    for bad in (dict(r, messages=r["messages"] + [{"role": "assistant", "content": "x"}]),
                dict(r, messages=[{"role": "narrator", "content": "x"}]),
                dict(r, grader={"kind": "llm_judge"}),
                dict(r, tools=["not a schema"])):
        bad = dict(bad, qid=B.question_id(bad))
        with pytest.raises(B.BatchRefused):
            B.check_row(bad)


def test_release_bytes_are_canonical_only():
    _raw, man, _table, rows, embs = fixture()
    raw = B.release_bytes(man.batch_id, 1, released(rows, embs, [0]))
    with pytest.raises(B.BatchRefused):
        B.parse_release(raw.replace(b'"epoch":1', b'"epoch": 1'))


def test_release_sizes_follow_the_call_ceiling():
    cov, exam = B.release_sizes(10, 24)
    assert cov == K.COVERAGE_MAX_CALLS_PER_HOTKEY * 10 // 24
    assert exam == K.EXAM_MAX_CALLS_PER_HOTKEY * 10 // K.VOTES
    assert B.release_sizes(0, 24) == (0, 0)


# --- the embedding check ------------------------------------------------------------------------


def test_the_check_sample_is_keyed_by_the_validators_own_secret():
    _raw, _man, _table, rows, embs = fixture()
    rel = released(rows, embs, range(10))
    a = [r.index for r in B.check_sample(b"secret-a", 5, rel)]
    assert len(a) == K.EMBED_CHECK_ROWS
    assert a == [r.index for r in B.check_sample(b"secret-a", 5, rel)]
    others = {tuple(r.index for r in B.check_sample(bytes([i]) * 8, 5, rel)) for i in range(12)}
    assert len(others) > 1
    with pytest.raises(ValueError):
        B.check_sample(b"", 5, rel)


def test_the_embedding_check_accepts_noise_and_refuses_a_moved_row():
    _raw, _man, _table, rows, embs = fixture()
    rel = released(rows, embs, [0, 1, 2, 3])
    by_qid = {r["qid"]: embs[i] for i, r in enumerate(rows)}
    assert B.check_embeddings(rel, lambda row: by_qid[row["qid"]] + 1e-7) is None
    moved = {k: v.copy() for k, v in by_qid.items()}
    moved[rows[2]["qid"]][:8] += 0.01
    why = B.check_embeddings(rel, lambda row: moved[row["qid"]])
    assert why is not None and "difference" in why


# --- agreement with the batch builder -----------------------------------------------------------


BUILDER = Path(os.environ.get("FUGAL_V6_BUILDER_ROOT", ""))


@pytest.mark.skipif(not (BUILDER / "scripts" / "v6" / "build_batch.py").is_file(),
                    reason="set FUGAL_V6_BUILDER_ROOT to a checkout with scripts/v6/build_batch.py")
def test_a_fresh_batch_from_the_builder_verifies(tmp_path):
    sys.path.insert(0, str(BUILDER))
    try:
        from scripts.v6 import build_batch
    finally:
        sys.path.remove(str(BUILDER))
    key = tmp_path / "key.hex"
    key.write_text(TEST_SEED.hex())
    out = tmp_path / "b"
    assert build_batch.main(["--count", "6", "--seed-hex", "01", "--embedder", "fake",
                             "--estimate-tokens", "--sign-key", str(key), "--test-only-signing",
                             "--w-tokens", "2048",
                             "--backbone-revision", backbone.REVISION, "--out", str(out)]) == 0
    man = B.parse_manifest((out / "manifest.json").read_bytes(), **kw())
    table = B.load_table(man, (out / "table.bin").read_bytes())
    rows = [json.loads(ln) for ln in (out / "rows.jsonl").read_text("utf-8").splitlines()]
    embs = np.frombuffer((out / "emb.f32").read_bytes(), dtype="<f4").reshape(len(rows), K.EMB_DIM)
    drawn = B.draw(b"z", man.count, 0, man.count)
    salts = (out / "salts.bin").read_bytes()
    rel = [B.Released(i, rows[i], embs[i].copy(), salts[32 * i: 32 * i + 32]) for i in drawn]
    B.check_release(table, rel, drawn)
    assert salts[:32] == B.row_salt(bytes.fromhex("01"), 0)
