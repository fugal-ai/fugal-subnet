"""Protocol v5.5 (v0.16.0): routing backbone v2, RouterArena's 2048-token answer limit, the
wider exam, the clean seat and the image cut, through the paths the neurons run.

Before the v5.5 block every rule here is today's byte for byte; the tests check that first.
No network: backbone v2's pins are "TBD" in this tree, which is fine for every check that
reads only its profile id and revision (heads), never its weights.
"""
from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pytest

from fugal_subnet import (
    backbones,
    config,
    exam_v5,
    head_eval,
    head_v2,
    seat_v5,
    task_profile,
    v5_epoch,
)
from fugal_subnet import validator_setup as vs
from fugal_subnet.vendor import success_contract as contract
from tests import menu_fixtures as mf
from tests.test_seat_v52 import LEGACY_DIGEST, _legacy_digest
from tests.test_v5_4_wiring import B51, B54, BPE, E51, GENESIS, _draft, _inputs
from tests.test_v5_4_wiring import R as R54
from tests.test_v5_4_wiring import world as world  # noqa: F401  (the pytest fixture)

R = R54 + 50                  # v5.5's first epoch
B55 = R * BPE
V1, V2 = backbones.BACKBONE_V1, backbones.BACKBONE_V2


@pytest.fixture
def world55(world, monkeypatch):  # noqa: F811  (the imported fixture, requested)
    monkeypatch.setattr(config, "V5_5_BLOCK_ENV", B55)
    return world


@pytest.fixture
def bb2_on(monkeypatch):
    """Routing backbone v2 switched on (this release ships it off:
    config.ROUTING_BACKBONE_V2_AT_V5_5 = False); the machinery a later release enables."""
    monkeypatch.setattr(config, "ROUTING_BACKBONE_V2_AT_V5_5", True)


def _head(models, backbone=V1):
    z = dict(W=np.full((len(models), 1024), 0.01, np.float32),
             b=np.zeros(len(models), np.float32), models=np.asarray(list(models)),
             contract=np.asarray(contract.CONTRACT), profile_id=np.asarray(backbone.profile_id),
             backbone_revision=np.asarray(backbone.revision), provenance=np.asarray("test"),
             lam=np.asarray(1.0))
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


# --- the contract: v1 unchanged, v2 beside it --------------------------------------------
def test_v1_is_untouched():
    assert V1.profile_id == contract.PROFILE_ID and V1.revision == contract.REVISION
    assert V1.files == contract.BACKBONE_FILES and V1.model_id == contract.MODEL_ID
    assert contract.PROFILE_ID == contract.digest(contract.PROFILE)


def test_v2_differs_only_in_identity_and_weights():
    keep = {k: v for k, v in backbones.PROFILE_V2.items()
            if k not in ("version", "model", "model_revision", "tokenizer_revision")}
    assert keep == {k: v for k, v in contract.PROFILE.items()
                    if k not in ("version", "model", "model_revision", "tokenizer_revision")}
    assert V2.profile_id != V1.profile_id
    assert {k for k in V2.files if V2.files[k] != V1.files[k]} == {"model.safetensors"}


@pytest.mark.parametrize("backbones, v1_ok, v2_ok", [
    (None, True, False), ((V1,), True, False), ((V2,), False, True), ((V1, V2), True, True)])
def test_a_head_loads_on_the_backbones_given(backbones, v1_ok, v2_ok):
    menu = mf.state(epoch=10)
    for bb, ok in ((V1, v1_ok), (V2, v2_ok)):
        why = head_eval.v4_head_verdict(_head(menu.ids(), bb), menu, v2_rules=True,
                                        backbones=backbones)
        assert (why is None) == ok, why
        if not ok:
            assert "unsupported profile_id" in why


def test_the_refusals_read_as_before():
    """A v1 reader's refusals are worded exactly as before v5.5 (they are published)."""
    menu = mf.state(epoch=10)
    z = dict(np.load(io.BytesIO(_head(menu.ids())), allow_pickle=False))
    z["backbone_revision"] = np.asarray("0" * 40)
    with pytest.raises(ValueError, match="^unsupported backbone_revision$"):
        head_eval.validate_head_v4(z)
    z["contract"] = np.asarray("other")
    with pytest.raises(ValueError, match="^unsupported contract$"):
        head_eval.validate_head_v4(z)


def test_the_head_writers_name_their_backbone():
    menu = mf.state(epoch=10)
    ids = list(menu.ids())
    z = head_v2.make_head_linear(np.zeros((len(ids), 1024)), np.zeros(len(ids)), ids, "t", 1.0,
                                 backbone=V2)
    assert str(z["profile_id"]) == V2.profile_id and str(z["backbone_revision"]) == V2.revision
    z1 = head_v2.make_head_linear(np.zeros((len(ids), 1024)), np.zeros(len(ids)), ids, "t", 1.0)
    assert str(z1["profile_id"]) == V1.profile_id


# --- which backbone, when -------------------------------------------------------------------
@pytest.mark.parametrize("epoch, proof, pick", [
    (R - 2, None, V1), (R - 1, (V1, V2), V1), (R, (V1, V2), V2), (R + 9, (V1, V2), V2)])
def test_proof_and_pick_backbones(bb2_on, epoch, proof, pick):
    assert head_v2.proof_backbones(epoch, B55) == proof
    assert head_v2.pick_backbone(epoch, B55) is pick
    assert head_v2.proof_backbones(epoch, None) is None
    assert head_v2.pick_backbone(epoch, None) is V1


def test_no_v5_5_block_without_v5_4(monkeypatch):
    monkeypatch.setattr(config, "V5_5_BLOCK_ENV", B55)
    assert config.v5_5_block(GENESIS) == B55
    monkeypatch.setattr(config, "V5_5_BLOCK_MALFORMED", "x9")
    with pytest.raises(ValueError, match="FUGAL_V5_5_BLOCK"):
        config.v5_5_block(GENESIS)


# --- the answer budget ---------------------------------------------------------------------
def test_the_profile_caps_answers_from_the_block():
    assert task_profile.profile_for(R, B51, B51, B54, B55) is task_profile.ARENA_V5_5
    assert task_profile.profile_for(R - 1, B51, B51, B54, B55) is task_profile.ARENA_V5_4
    assert task_profile.profile_for(R, B51, B51, B54) is task_profile.ARENA_V5_4
    p = task_profile.ARENA_V5_5
    assert p.answer_budget == 2048 == config.ANSWER_BUDGET_V5_5
    assert p.answer_limit(131072) == 2048 and p.answer_limit(1024) == 1024
    v54 = task_profile.ARENA_V5_4
    assert (p.pool_era, p.remix, p.grader, p.deadline_s, p.coverage_layout) == (
        v54.pool_era, v54.remix, v54.grader, v54.deadline_s, v54.coverage_layout)


@pytest.mark.parametrize("epoch, ok_v1, ok_v2, budget", [
    (R - 2, True, False, None), (R - 1, True, True, None), (R, True, True, 2048)])
def test_the_td_and_the_validator_agree_across_the_block(world55, bb2_on, epoch, ok_v1, ok_v2,
                                                        budget):
    from fugal_subnet.tee import verify
    from neurons import miner
    menu = mf.state(epoch=epoch)
    v4 = SimpleNamespace(challenge=None, inputs_for=lambda e, **kw: SimpleNamespace(challenge=None),
                         menu=lambda: menu)
    session = miner._v5_session(None, netuid=2, v4_session=v4, first_epoch=E51 - 100,
                                blocks_per_epoch=BPE, hotkey="hk", genesis=GENESIS,
                                read_spec=lambda e: None, pool=list(world55.stored))
    assert session.v55_block == B55
    session.exam = lambda e: None
    td = session.inputs_for(epoch)
    assert td.answer_budget == budget
    exp = verify.expected_v5(menu, epoch=epoch, nonce=b"\x01" * 32,
                             pool=_inputs(world55).eras.pool(epoch), hotkey="hk",
                             v511_block=B51, v53_block=B54, v55_block=B55)
    for bb, ok in ((V1, ok_v1), (V2, ok_v2)):
        raw = _head(menu.ids(), bb)
        td_why = head_eval.v4_head_verdict(raw, menu, v2_rules=td.head_v2_rules,
                                           hidden_max=td.head_v2_hidden_max,
                                           backbones=td.head_backbones)
        v_why = head_eval.v4_head_verdict(raw, menu, v2_rules=exp.v4.head_v2_rules,
                                          hidden_max=exp.v4.head_v2_hidden_max,
                                          backbones=exp.v4.head_backbones)
        assert (td_why is None) == (v_why is None) == ok, (td_why, v_why)


def test_the_harness_caps_each_request():
    """tee/harness._run_benchmark_v5 caps every request's max_tokens at the epoch's budget
    (the code path the TD runs; the cap is min(entry, budget))."""
    import inspect

    from fugal_subnet.tee import harness
    src = inspect.getsource(harness._run_benchmark_v5)
    assert 'min(int(r["max_tokens"]), int(budget))' in src
    assert 'backbones=getattr(v5, "head_backbones", None)' in src


# --- the wider exam --------------------------------------------------------------------------
def test_the_spec_takes_the_wider_budget_from_the_block(world55):
    inputs = _inputs(world55)
    kw = dict(v54=B54)
    after = _draft_v55(inputs, R)
    before = _draft_v55(inputs, R - 1)
    assert after.calls_per_hotkey == 640 and before.calls_per_hotkey is None
    assert _draft(inputs, R, **kw).calls_per_hotkey is None      # no v5.5 block: as before


def _draft_v55(inputs, spec_epoch):
    from neurons import validator
    d = validator._v5_draw_inputs(inputs, spec_epoch)
    return v5_epoch.spec_draft(
        epoch=spec_epoch - v5_epoch.SPEC_LAG, nonce=b"\x07" * 32,
        decision=SimpleNamespace(holder=None, fallback=None), heads={}, served=[], loaded={},
        hidden_of=lambda qids: None, by_dataset=d["by_dataset"], weights_ppm=d["weights_ppm"],
        baseline="", first_published=lambda q: None, v51_block=B51,
        cover_by_dataset=d["cover_by_dataset"], v511_block=B51, v52_block=B51, v54_block=B54,
        sub_weights=d["sub_weights"], source_of=d["source_of"], v55_block=B55)


def test_build_spec_budget():
    ring = [(f"hk{i}", f"ck{i}") for i in range(3)]
    pool = [f"q{i}" for i in range(500)]
    picks = {"h": ["m/b" if i % 2 else "m/a" for i in range(500)]}
    args = (30_000, b"n" * 32, picks, ["m/a", "m/b"], pool, ring, "m/a")
    default = exam_v5.build_spec(*args, v51=True)
    same = exam_v5.build_spec(*args, v51=True, calls_per_hotkey=exam_v5.EXAM_CALLS_PER_HOTKEY)
    wide = exam_v5.build_spec(*args, v51=True, calls_per_hotkey=640)
    assert default == same
    assert len(wide.questions) > len(default.questions)
    load = {}
    for hks in wide.assignment.values():
        for h in hks:
            load[h] = load.get(h, 0) + 1
    assert max(load.values()) <= 640


# --- the clean seat ----------------------------------------------------------------------------
def test_v55_before_its_block_is_todays_epoch_byte_for_byte():
    assert _legacy_digest(extra_score={"v55_block": 500 * BPE})[0] == LEGACY_DIGEST
    assert _legacy_digest(extra_score={"v55_block": None})[0] == LEGACY_DIGEST


def test_v55_from_its_block_clears_the_seat():
    digest, events = _legacy_digest(extra_score={"v55_block": 104 * BPE})
    assert digest != LEGACY_DIGEST


def _score(epoch, state, window, record, v55):
    return v5_epoch.score_epoch(
        epoch=epoch, state=state, heads={}, record=record, window=window, served=[],
        full_entries=["m/a", "m/b"], stratum_of=lambda q: "s", burn_uid=0,
        first_published=lambda q: None, v51_block=BPE, nonce=b"n",
        tie_of=lambda h, hk, b: "0" * 64, v55_block=v55)


def test_the_holder_is_cleared_at_r_and_the_window_starts_at_r_plus_lag():
    from tests.test_seat_v52 import _cover
    held = seat_v5.SeatStateV5(holder="aa" * 32, holder_since=R - 40, history=("bb" * 32,),
                               fallback="cc" * 32, reverted=("dd" * 32,), bar=None)
    recs = [v5_epoch.EpochRecord(e, None, {}, (), _cover(e, 30)) for e in range(R - 3, R + 3)]
    at_r = _score(R, held, recs[:-3], recs[-3], B55)
    st = at_r.decision.state
    assert st.holder is None and st.fallback is None and st.reverted == ()
    assert st.history == ("bb" * 32,)
    assert at_r.reveal["baseline_v5"]["table"] == {}               # R, R+1 not read
    later = _score(R + 2, st, recs[:-1], recs[-1], B55)
    assert later.reveal["baseline_v5"]["table"]["m/a"]["n"] == 30   # R + 2's record only
    before = _score(R - 1, held, recs[:1], recs[2], B55)
    assert before.reveal == _score(R - 1, held, recs[:1], recs[2], None).reveal


# --- the image cut ------------------------------------------------------------------------------
def test_an_image_without_the_v5_5_block_is_cut_at_r():
    entries = {"base:aa", "base:bb"}
    cut = vs.ApprovedByEpoch(entries, before_v5_5={"base:aa": "old.json"}, v55_block=B55)
    assert cut.for_epoch(R - 1) == entries
    assert cut.for_epoch(R) == {"base:bb"}
    assert "v5.5 image" in cut.retired_apps(R)["aa"]
    assert vs.before_v5_5_only([("base:aa", "x")], None) == {}


# --- the exam's embeddings are computed on the pick backbone -------------------------------
def test_the_embedder_asks_for_the_spec_epochs_backbone(bb2_on, monkeypatch):
    from fugal_subnet import epoch_embeddings as ee
    seen = []
    monkeypatch.setattr(ee, "compute", lambda texts, backbone_v=None: (
        seen.append(backbone_v) or np.zeros((len(texts), ee.DIM), np.float32)))
    emb = ee.EpochEmbedder(netuid=2, root=True, solo=True,
                           backbone_of=lambda e: head_v2.pick_backbone(e - 2, B55))
    emb.embed(R + 1, ["q"], ["t"])
    emb.embed(R + 2, ["q"], ["t"])
    assert seen == [V1, V2]


def test_backbone_v2_refuses_to_load_while_unpublished():
    from fugal_subnet import backbone
    if V2.published:
        pytest.skip("backbone v2 is published in this tree")
    with pytest.raises(ValueError, match="not published"):
        backbone.resolve_backbone_dir(backbone=V2)


# --- as shipped: backbone v2 off, every head read on v1 exactly as before -----------------
def test_backbone_v2_ships_off():
    assert config.ROUTING_BACKBONE_V2_AT_V5_5 is False
    for e in (R - 2, R - 1, R, R + 50):
        assert head_v2.proof_backbones(e, B55) is None
        assert head_v2.pick_backbone(e, B55) is V1


@pytest.mark.parametrize("epoch", [R - 1, R, R + 3])
def test_as_shipped_the_td_and_validator_read_v1_heads_only(world55, epoch):
    from fugal_subnet.tee import verify
    from neurons import miner
    menu = mf.state(epoch=epoch)
    v4 = SimpleNamespace(challenge=None, inputs_for=lambda e, **kw: SimpleNamespace(challenge=None),
                         menu=lambda: menu)
    session = miner._v5_session(None, netuid=2, v4_session=v4, first_epoch=E51 - 100,
                                blocks_per_epoch=BPE, hotkey="hk", genesis=GENESIS,
                                read_spec=lambda e: None, pool=list(world55.stored))
    session.exam = lambda e: None
    td = session.inputs_for(epoch)
    exp = verify.expected_v5(menu, epoch=epoch, nonce=b"\x01" * 32,
                             pool=_inputs(world55).eras.pool(epoch), hotkey="hk",
                             v511_block=B51, v53_block=B54, v55_block=B55)
    assert td.head_backbones is None and exp.v4.head_backbones is None
    assert td.answer_budget == (2048 if epoch >= R else None)
    v1, v2 = _head(menu.ids(), V1), _head(menu.ids(), V2)
    for accepted in (td.head_backbones, exp.v4.head_backbones):
        assert head_eval.v4_head_verdict(v1, menu, v2_rules=True, backbones=accepted) is None
        assert head_eval.v4_head_verdict(v2, menu, v2_rules=True, backbones=accepted)
    from neurons import miner as m
    assert m._head_backbones(B55) is None


def test_the_compiled_v5_5_block_is_a_released_one():
    """Once set: an epoch boundary after the v5.4 block, in the miner's compose, and the
    release check requires a frozen finney compose carrying it."""
    from pathlib import Path

    import scripts.check_safety_invariants as chk
    assert "FUGAL_V5_5_BLOCK" in config.CONSENSUS_ENV_INPUTS_V5
    assert ("FUGAL_V5_5_BLOCK", "FINNEY_V5_5_BLOCK") in chk.MINER_COMPOSE_BLOCKS
    b = config.FINNEY_V5_5_BLOCK
    if b is None:
        return
    assert b % 360 == 0 and b > config.FINNEY_V5_4_BLOCK
    root = Path(__file__).resolve().parents[1]
    assert f"FUGAL_V5_5_BLOCK={b}" in (root / "deploy/dstack/docker-compose.yaml").read_text()
    errors: list[str] = []
    chk.check_v5_5_release(errors, root / "no-such-tree", config)
    assert any("FUGAL_V5_5_BLOCK" in e for e in errors)
