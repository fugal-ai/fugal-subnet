"""Protocol v6: the interfaces between the miner's side and the validator's side, checked end to
end in process (no chain, no network): a hotkey the plan assigns no cell still sends a quoted
proof, which counts as its presence; the axon serves the head on a request that names no epoch
and no nonce (how validators fetch the heads a plan lists), also before a proof is held; and a
reveal whose proof records carry `recipe_refused` is read back by the catch-up path."""
from __future__ import annotations

import base64
import hashlib
import json
import threading

import pytest

from fugal_subnet.protocol import FugalProofSynapse
from fugal_subnet.v6 import batch as B
from fugal_subnet.v6 import epoch as EP
from fugal_subnet.v6 import miner_epoch as ME
from fugal_subnet.v6 import node as N
from fugal_subnet.v6 import plan as P
from tests import v6_sim as sim
from tests.test_v6_epoch_sim import B_, H1, A, make_world
from tests.test_v6_node import IO, FakeTable


@pytest.fixture(autouse=True)
def _no_table_rows(monkeypatch):
    monkeypatch.setattr(B, "check_release", lambda table, rows, drawn: None)


def _world():
    w = make_world()
    w.heads[H1] = ("ck1", "hk1", 10, {"tool": B_, "chat": A})
    w.recipe_for.add(H1)
    return w


# --- presence: the miner's proof with no cells ------------------------------------------------


def test_a_hotkey_outside_the_ring_sends_a_quoted_proof_with_no_cells_that_counts():
    w = _world()
    io = IO(w)
    state = N.first_state(1, w.menu, None)
    N.cutoff(state, io, 1, w.ring(), batch_id="sim", batch_count=w.n_rows)
    raw, release = io.plan_at(1)
    plan = P.parse(raw)
    assert "hk_new" not in dict(plan.spec.ring)

    def run_cells(items, epoch, prices):
        raise AssertionError("no cell is called for a hotkey the plan assigns none")
    text = ME.run(epoch=1, hotkey="hk_new", plan_bytes=raw, plan_sha256=plan.plan_hash(),
                  release=release, table=FakeTable(w.n_rows), head_sha256="e" * 64,
                  run_cells=run_cells, attest=lambda rd: b"QUOTE" + rd)
    p = EP.unwrap_proof(text, sim.fake_quote_check, coldkey="ck_new")
    assert p.cells == () and p.hotkey == "hk_new" and p.coldkey == "ck_new"
    EP.check_proof(p, plan.spec, plan.menu, plan.plan_hash())     # counts as presence


# --- the head on a request with no epoch and no nonce -----------------------------------------


def _miner():
    from neurons import miner
    return miner


def _held(proof_json="", epoch_id=""):
    proof = None
    if proof_json:
        proof = type("Served", (), {"content_hash": lambda self: "c" * 64})()
    return {"proof": proof, "proof_json": proof_json, "epoch_id": epoch_id,
            "lock": threading.Lock()}


HEAD = b"PK\x03\x04 a head's bytes"
HEAD_B64 = base64.b64encode(HEAD).decode("ascii")
HEAD_SHA = hashlib.sha256(HEAD).hexdigest()


def test_the_head_is_served_with_the_proof_on_a_request_naming_no_epoch():
    m = _miner()
    out = m._serve_proof(FugalProofSynapse(), _held('{"p":1}', "e00000001"), HEAD_B64,
                         HEAD_SHA, head_without_proof=True)
    assert base64.b64decode(out.head_npz_b64) == HEAD and out.weights_hash == HEAD_SHA


def test_a_v6_box_serves_its_head_before_it_holds_a_proof():
    m = _miner()
    out = m._serve_proof(FugalProofSynapse(), _held(), HEAD_B64, HEAD_SHA,
                         head_without_proof=True)
    assert hashlib.sha256(base64.b64decode(out.head_npz_b64)).hexdigest() == HEAD_SHA
    assert out.proof_json == ""


def test_without_a_proof_an_epoch_request_and_a_pre_v6_box_get_nothing():
    m = _miner()
    asked = FugalProofSynapse(epoch_id="e00000001", nonce="ab" * 32)
    out = m._serve_proof(asked, _held(), HEAD_B64, HEAD_SHA, head_without_proof=True)
    assert out.head_npz_b64 == "" and out.proof_json == ""
    out = m._serve_proof(FugalProofSynapse(), _held(), HEAD_B64, HEAD_SHA)
    assert out.head_npz_b64 == ""


# --- readers of a reveal with `recipe_refused` ------------------------------------------------


def test_the_catch_up_reads_a_reveal_whose_proofs_carry_recipe_refused():
    w = _world()
    io = IO(w)
    state = N.first_state(1, w.menu, None)
    N.cutoff(state, io, 1, w.ring(), batch_id="sim", batch_count=w.n_rows)

    def refuse(_q):
        raise ValueError("no")
    io.verify_quote = refuse
    after, res = N.run_epoch(state, io, 1)
    reveal = json.loads(io.reveals[1])
    rec = {p["hotkey"]: p for p in reveal["proofs"]}
    assert rec["hk1"]["counted"] is True and rec["hk1"]["recipe_refused"]
    caught = N.caught_up(state, reveal, 2)
    assert caught.ring() == after.ring()
    assert caught.carry.seat == after.carry.seat
