"""Protocol v5.4 (v0.15.0): the v5.4 pool reaches every node that draws or answers an exam,
and the v5.3 block reaches the miner's TD.

v0.14.0 shipped v5.3 with helpers that took the block but no caller that passed it, so its
pool never loaded and no TD could prove a head wider than 64. These tests go through the
paths the neurons run (validator._v5_inputs_from_pool and its draw inputs, v5_epoch.
spec_draft, miner._v5_session, td_v5.V5Session, tee/verify.expected_v5), on a small
synthetic pool and manifest built here (the real v5.4 pins are not set yet). No network.
"""
from __future__ import annotations

import ast
import gzip
import hashlib
import io
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fugal_subnet import config, exam_v5, head_eval, head_v2, v5_epoch, v5_rules
from fugal_subnet.benchmarks import arena_sets as A
from fugal_subnet.benchmarks import loader
from fugal_subnet.vendor import success_contract as contract
from tests import menu_fixtures as mf

ROOT = Path(__file__).resolve().parents[1]
BPE = v5_rules.BLOCKS_PER_EPOCH
E51 = 26_000
E53 = 26_100                  # v5.3's first epoch
R = 26_200                    # v5.4's first epoch
B51, B52, B53, B54 = E51 * BPE, E51 * BPE, E53 * BPE, R * BPE
GENESIS = "0x" + "cd" * 32    # a local chain: every block is read from its variable
SUBSTITUTES = ("SuperGPQA", "cais/mmlu")


def _mcq(name, source, i, opts=4):
    return A._row(name, source, f"{source}-{i}", f"{source} question {i}?", "1",
                  options=[f"option {k} of {i}" for k in range(opts)])


def _base():
    rows = ([_mcq("MMLUPro_law", "TIGER-Lab/MMLU-Pro", i, 10) for i in range(40)]
            + [A._row("QANTA_History", "qanta", f"q{i}", f"Who {i}?", "X") for i in range(40)])
    return [A.to_item(r) for r in rows]


def _added():
    out = []
    for src, name in (("SuperGPQA", "MMLUPro_physics"), ("cais/mmlu", "MMLUPro_anatomy")):
        for i in range(60):
            item = A.to_item(_mcq(name, src, i, 10 if src == "SuperGPQA" else 4))
            item["metadata"]["source_dataset"] = src
            out.append(item)
    return out


WEIGHTS = {"MMLUPro": 700_000, "QANTA": 300_000}
SUBS = {"MMLUPro": {"MMLUPro": 200_000, "SuperGPQA": 400_000, "cais/mmlu": 400_000}}


def _manifest(stored, added, excluded=()):
    view = A.view_v5_4(stored, added, excluded)
    v52 = A.view_v5_2(stored)
    blob = gzip.compress(json.dumps(added).encode(), mtime=0)
    return {"content_hash": A.content_hash(view), "n_questions": len(view),
            "n_added": len(added), "added_sha256": hashlib.sha256(blob).hexdigest(),
            "v5_2_base": {"content_hash": A.content_hash(v52), "n_questions": len(v52)},
            "excluded_from_v5_4": list(excluded), "weights_ppm": WEIGHTS,
            "sub_weights": SUBS}, blob


@pytest.fixture
def world(monkeypatch, tmp_path):
    stored, added = _base(), _added()
    man, blob = _manifest(stored, added)
    v52 = A.view_v5_2(stored)
    monkeypatch.setattr(A, "manifest_v5_2", lambda: {"content_hash": A.content_hash(v52),
                                                     "n_questions": len(v52)})
    monkeypatch.setattr(A, "manifest_v5_4", lambda: man)
    path = tmp_path / "pool_v5_4_added.json.gz"
    path.write_bytes(blob)
    monkeypatch.setenv("FUGAL_POOL_FILE_V5_4", str(path))
    monkeypatch.setattr(v5_epoch, "FRESH_RESERVE_EPOCHS", 2)
    # A local chain with every v5 block set (config._chain_block reads the variables).
    for name, value in (("V5_ACTIVATION_BLOCK_ENV", B51 - 100 * BPE), ("V5_1_BLOCK_ENV", B51),
                        ("V5_1_1_BLOCK_ENV", B51), ("V5_2_BLOCK_ENV", B52),
                        ("V5_3_BLOCK_ENV", B53), ("V5_4_BLOCK_ENV", B54)):
        monkeypatch.setattr(config, name, value)
    from neurons import miner
    monkeypatch.setattr(miner, "_protocol_of_boundary", lambda genesis: (lambda block: 5))
    return SimpleNamespace(stored=stored, added=added, manifest=man, path=path, blob=blob,
                           base_ids={q["question_id"] for q in stored},
                           added_ids={q["question_id"] for q in added})


class _Emb:
    row: dict = {}

    def covers(self, ids):
        return []


def _inputs(w, v54=B54):
    from neurons import validator
    added = w.added if v54 is not None else None
    return validator._v5_inputs_from_pool(list(w.stored), _Emb(), v51_block=B51, v52_block=B52,
                                          v54_block=v54, added_v5_4=added)


def _draft(inputs, spec_epoch, v54=B54, first_published=lambda q: None):
    from neurons import validator
    d = validator._v5_draw_inputs(inputs, spec_epoch)
    decision = SimpleNamespace(holder=None, fallback=None)
    return v5_epoch.spec_draft(
        epoch=spec_epoch - v5_epoch.SPEC_LAG, nonce=b"\x07" * 32, decision=decision, heads={},
        served=[], loaded={}, hidden_of=lambda qids: None, by_dataset=d["by_dataset"],
        weights_ppm=d["weights_ppm"], baseline="", first_published=first_published,
        v51_block=B51, cover_by_dataset=d["cover_by_dataset"], v511_block=B51, v52_block=B52,
        v54_block=v54, sub_weights=d["sub_weights"], source_of=d["source_of"])


# --- the validator draws from the v5.4 view from the block, never before -----------------
def test_epoch_after_block_draws_v54(world):
    inputs = _inputs(world)
    after = _draft(inputs, R)
    before = _draft(inputs, R - 1)
    src = {q["question_id"]: A.source_of(q) for q in world.added}
    assert any(src.get(q) in SUBSTITUTES for q in after.pool)
    assert set(after.pool) <= world.base_ids | world.added_ids
    assert before.pool and set(before.pool) <= world.base_ids
    # The family mix: every MMLUPro-family candidate is one family, sources by sub-weight.
    fam = {q["question_id"]: A.dataset_key(q) for q in world.stored + world.added}
    assert {fam[q] for q in after.pool} <= set(WEIGHTS)


def test_the_td_answers_every_question_the_validator_draws(world):
    """The miner's own session (miner._v5_session: the loader, the blocks, the pool's added
    questions) serves, from the block, every question the validator's spec draws."""
    from neurons import miner
    session = miner._v5_session(None, netuid=2, v4_session=SimpleNamespace(challenge=None),
                                first_epoch=E51 - 100, blocks_per_epoch=BPE, hotkey="hk",
                                genesis=GENESIS, read_spec=lambda e: None,
                                pool=list(world.stored))
    assert session.v53_block == B53 and session.v54_block == B54
    td_after = {q["question_id"] for q in session.pool_for(R)}
    td_before = {q["question_id"] for q in session.pool_for(R - 1)}
    assert world.added_ids <= td_after and not (world.added_ids & td_before)
    spec_after = _draft(_inputs(world), R).pool
    assert set(spec_after) <= td_after
    # The TD renders the same items the validator grades (prompt, gold, route_text).
    v_items = _inputs(world).eras.view(R)[1]
    for q in session.pool_for(R):
        assert v_items[q["question_id"]] == q


def test_a_td_without_the_v5_4_block_cannot_answer_a_v5_4_exam(world):
    """An image from before v5.4 (no block in its compose) keeps the v5.2 pool after the
    block, so it cannot answer the substitutes: why validators cut its entry there."""
    from fugal_subnet.tee import td_v5
    old = td_v5.V5Session(v4_session=None, exam=None, first_epoch=0, pool=world.stored,
                          v51_block=B51, v52_block=B52)
    spec = _draft(_inputs(world), R).pool
    have = {q["question_id"] for q in old.pool_for(R)}
    assert set(spec) - have


# --- every constructor gets the blocks (the v0.14.0 failure, checked on the source) ------
def _calls(path: Path, name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            called = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if called == name:
                yield {k.arg for k in node.keywords}


@pytest.mark.parametrize("path, name, needs", [
    ("neurons/miner.py", "V5Session", {"v53_block", "v54_block", "added_v5_4"}),
    ("neurons/validator.py", "_v5_load_inputs", {"v54_block"}),
    ("neurons/validator.py", "_v5_score", {"v53_block", "v54_block"}),
    ("neurons/validator.py", "EraPools", {"v54_block", "added_v5_4"}),
    ("neurons/validator.py", "spec_draft", {"v54_block", "sub_weights", "source_of"}),
    ("neurons/validator.py", "_v5_expected", {"v53_block"}),
    ("fugal_subnet/tee/td_v5.py", "profile_for", set()),
])
def test_every_constructor_gets_the_block(path, name, needs):
    calls = list(_calls(ROOT / path, name))
    assert calls, f"no call to {name} in {path}"
    for kw in calls:
        assert needs <= kw, f"{path}: a call to {name} lacks {sorted(needs - kw)}"


def test_the_td_and_task_profile_read_the_v5_4_block():
    src = (ROOT / "fugal_subnet/tee/td_v5.py").read_text(encoding="utf-8")
    assert ("self.v52_block,\n                                           self.v54_block, "
            "self.v55_block)") in src
    assert "era_of(int(epoch), self.v51_block, self.v52_block, self.v54_block)" in src


# --- a 128-unit head: the TD and the validator agree on both sides of the v5.3 block -------
def _head128(models):
    rng = np.random.default_rng(3)

    def rows(n, width, norm=2.5):
        a = rng.standard_normal((n, width))
        return (a / np.linalg.norm(a, axis=1, keepdims=True) * norm).astype(np.float32)
    z = dict(W1=rows(128, 1024), b1=np.zeros(128, np.float32), W2=rows(len(models), 128),
             b2=np.zeros(len(models), np.float32), head_format=np.asarray(2),
             models=np.asarray(list(models)), contract=np.asarray(contract.CONTRACT),
             profile_id=np.asarray(contract.PROFILE_ID),
             backbone_revision=np.asarray(contract.REVISION), provenance=np.asarray("test"),
             lam=np.asarray(1.0))
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


@pytest.mark.parametrize("epoch, ok", [(E53 - 1, False), (E53, True), (R, True)])
def test_head128_td_and_validator_agree(world, epoch, ok):
    from fugal_subnet.tee import verify
    from neurons import miner
    menu = mf.state(epoch=epoch)
    raw = _head128(list(menu.ids()))
    v4 = SimpleNamespace(challenge=None, inputs_for=lambda e, **kw: SimpleNamespace(challenge=None),
                         menu=lambda: menu)
    session = miner._v5_session(None, netuid=2, v4_session=v4, first_epoch=E51 - 100,
                                blocks_per_epoch=BPE, hotkey="hk", genesis=GENESIS,
                                read_spec=lambda e: None, pool=list(world.stored))
    session.exam = lambda e: None
    td = session.inputs_for(epoch)
    # The TD's check (tee/harness.py: v4_head_verdict with the session's limit) ...
    td_why = head_eval.v4_head_verdict(raw, menu, v2_rules=td.head_v2_rules,
                                       hidden_max=td.head_v2_hidden_max)
    # ... and the validator's (tee/verify.expected_v5, with the block it passes).
    exp = verify.expected_v5(menu, epoch=epoch, nonce=b"\x01" * 32,
                             pool=_inputs(world).eras.pool(epoch), hotkey="hk",
                             v511_block=B51, v53_block=B53)
    v_why = head_eval.v4_head_verdict(raw, menu, v2_rules=exp.v4.head_v2_rules,
                                      hidden_max=exp.v4.head_v2_hidden_max)
    assert (td_why is None) == (v_why is None) == ok
    assert td.head_v2_hidden_max == exp.v4.head_v2_hidden_max == head_v2.max_hidden(epoch, B53)


def test_the_miner_head_checks_follow_the_v5_3_block():
    from neurons import miner
    assert miner._hidden_limit(B53) == 128 and miner._hidden_limit(None) == 64


# --- replay: before the v5.4 block nothing changes ----------------------------------------
@pytest.mark.parametrize("spec_epoch", [E51 + 5, E53 - 1, E53, R - 1])
def test_before_the_block_a_v54_node_draws_as_a_v53_node(world, spec_epoch):
    """A node with the v5.4 block (this release) and one without it (v0.14.0's view of the
    world) draw the same spec, on the same items, for every epoch before the block: v5.2
    before v5.3's block and v5.2 plus the head limit between the blocks."""
    new, old = _inputs(world), _inputs(world, v54=None)
    a, b = _draft(new, spec_epoch), _draft(old, spec_epoch, v54=None)
    assert a.pool == b.pool and a.weights_ppm == b.weights_ppm and a.key == b.key
    assert new.eras.pool(spec_epoch) == old.eras.pool(spec_epoch)
    assert new.eras.era(spec_epoch) == old.eras.era(spec_epoch) == A.ERA_V5_2


def test_the_old_eras_views_are_their_manifests_pools(world):
    """The v5.4 view never replaces an older era's view: v5, v5.1 and v5.2 stay the pools
    their manifests pin, with the v5.4 block set."""
    eras = A.EraPools(world.stored, B51, B52, v54_block=B54, added_v5_4=world.added)
    plain = A.EraPools(world.stored, B51, B52)
    for era in (A.ERA_V5, A.ERA_V5_1, A.ERA_V5_2):
        assert eras.pools[era] == plain.pools[era]
    assert {q["question_id"] for q in eras.pools[A.ERA_V5_4]} == world.base_ids | world.added_ids


# --- the loader: verified, or the node refuses ---------------------------------------------
def test_the_loader_verifies_the_v5_4_pool(world):
    added, excluded = loader.load_pool_v5_4_added(world.stored)
    assert len(added) == len(world.added) and excluded == ()


@pytest.mark.parametrize("mutate, why", [
    (lambda a: a[0]["metadata"].pop("source_dataset"), "names its own source"),
    (lambda a: a[0]["metadata"].update(source_dataset="MMLUPro"), "names its own source"),
    (lambda a: a[0].update(gold="9"), "is not the pinned one"),
    (lambda a: a.pop(), "adds"),
])
def test_a_v5_4_pool_that_differs_is_refused(world, mutate, why):
    added = json.loads(json.dumps(world.added))
    mutate(added)
    with pytest.raises(ValueError, match=why):
        loader.verify_v5_4(world.stored, added, world.manifest)


def test_no_pool_no_start(world, monkeypatch, tmp_path):
    """A node with a v5.4 block and no verifiable pool refuses to start, loudly; it never
    falls back to the v5.2 pool."""
    from neurons import validator
    monkeypatch.setenv("FUGAL_POOL_FILE_V5_4", str(tmp_path / "missing.json.gz"))
    monkeypatch.setattr(config, "POOL_V5_4_URL", "")
    with pytest.raises(loader.PoolV54Unavailable, match="no download URL"):
        loader.load_pool_v5_4_added(world.stored)
    monkeypatch.setattr(loader, "load_pool", lambda *a, **k: list(world.stored))
    cfg = SimpleNamespace(EMBEDDINGS_V5_SHA256="x" * 64, EMBEDDINGS_V5_URL=None)
    with pytest.raises(loader.PoolV54Unavailable):
        validator._v5_load_inputs(cfg, live=True, v51_block=B51, v52_block=B52, v54_block=B54)
    monkeypatch.setattr(A, "manifest_v5_4", lambda: None)
    with pytest.raises(loader.PoolV54Unavailable, match="ships no"):
        loader.load_pool_v5_4_added(world.stored)


def test_a_named_file_that_does_not_verify_is_refused(world, tmp_path, monkeypatch):
    bad = tmp_path / "bad.json.gz"
    bad.write_bytes(gzip.compress(json.dumps(world.added[:-1]).encode()))
    monkeypatch.setenv("FUGAL_POOL_FILE_V5_4", str(bad))
    with pytest.raises(loader.PoolV54Unavailable, match="does not verify"):
        loader.load_pool_v5_4_added(world.stored)
    assert bad.exists()                       # an operator's named file is never deleted


def test_a_download_is_checked_by_its_sha256(world, tmp_path, monkeypatch):
    target = tmp_path / "default.json.gz"
    monkeypatch.delenv("FUGAL_POOL_FILE_V5_4")
    monkeypatch.setattr(loader, "DEFAULT_POOL_FILE_V5_4", str(target))
    src = tmp_path / "served.json.gz"
    src.write_bytes(world.blob)
    monkeypatch.setattr(config, "POOL_V5_4_URL", src.as_uri())
    added, _ex = loader.load_pool_v5_4_added(world.stored)
    assert len(added) == len(world.added) and target.read_bytes() == world.blob
    target.unlink()
    src.write_bytes(gzip.compress(json.dumps(world.added).encode(), mtime=1))  # other bytes
    with pytest.raises(loader.PoolV54Unavailable, match="sha256"):
        loader.load_pool_v5_4_added(world.stored)
    assert not target.exists()


# --- the family draw ----------------------------------------------------------------------
def test_reserve_alarm_logs_and_watch_fails(world, caplog):
    import scripts.watch_subnet as watch
    from neurons import validator
    inputs = _inputs(world)
    with caplog.at_level(logging.WARNING):
        alarms = validator._v5_reserve_log(inputs, R, used=set(), first_published=lambda q: None,
                                           spec_sizes=[100] * 20)
    assert alarms and alarms[0][0] == "ERROR"
    assert any(r.levelno == logging.ERROR and "Exam reserve" in r.getMessage()
               for r in caplog.records)
    report = watch.Report()
    era = inputs.eras.view(R)[2]
    low = watch.check_reserve(report, era, WEIGHTS, set(), [100] * 20, 30)
    assert low and report.failed == len(low)
    report = watch.Report()
    assert watch.check_reserve(report, era, WEIGHTS, set(), [0.01] * 20, 30) == []
    assert report.failed == 0


def test_spec_questions_in_reveals(tmp_path):
    import scripts.watch_subnet as watch
    for e, qs in (("e00000002", ["a", "b"]), ("e00000001", ["c"])):
        (tmp_path / e).mkdir()
        (tmp_path / e / "reveal.json").write_text(json.dumps(
            {v5_epoch.SPEC_KEY: {"spec": {"questions": qs}}}))
    used, sizes = watch.spec_questions_in_reveals(str(tmp_path))
    assert used == {"a", "b", "c"} and sizes == [1, 2]


# --- the menu lint ---------------------------------------------------------------------------
def test_menu_lint():
    from fugal_subnet import menu_lint
    entries = [{"id": "one", "provider": {"order": ["h"], "allow_fallbacks": False}},
               {"id": "two", "provider": {"order": ["h", "k"], "allow_fallbacks": False}},
               {"id": "open", "provider": {"order": ["h"], "allow_fallbacks": True}},
               {"id": "dup", "provider": {"order": ["h", "h"], "allow_fallbacks": False}}]
    assert menu_lint.single_host_entries(entries) == ["dup", "one"]
    assert menu_lint.proposal_problem(["a"]) and menu_lint.proposal_problem(["a", "b"]) is None


def test_the_seed_lint_fails_a_new_single_host_seed(tmp_path):
    import scripts.check_safety_invariants as chk
    rd = tmp_path / "fugal_subnet" / "routing_data"
    rd.mkdir(parents=True)
    one = {"entries": [{"id": "x", "provider": {"order": ["h"], "allow_fallbacks": False}}]}
    (rd / "menu_v5_2_seed.json").write_text(json.dumps(one))       # history: not re-linted
    errors: list[str] = []
    chk.check_menu_seeds_not_single_host(errors, tmp_path)
    assert errors == []
    (rd / "menu_v5_4_seed.json").write_text(json.dumps(one))
    chk.check_menu_seeds_not_single_host(errors, tmp_path)
    assert len(errors) == 1 and "menu_v5_4_seed.json" in errors[0]
    errors = []
    chk.check_menu_seeds_not_single_host(errors)                  # this repository passes
    assert errors == []


# --- the image cut at v5.4's first epoch ------------------------------------------------------
def test_an_image_without_the_v5_4_block_is_approved_only_before_it():
    from fugal_subnet import validator_setup as vs
    old, new = "mr:" + "aa" * 32, "mr:" + "bb" * 32
    ab = vs.ApprovedByEpoch({old, new}, v52_block=None, before_v5_4={old: "old.json"},
                            v54_block=B54)
    assert ab.for_epoch(R - 1) == {old, new} and ab.for_epoch(R) == {new}
    assert "v5.4" in next(iter(ab.retired_apps(R).values()))
    off = vs.ApprovedByEpoch({old, new}, before_v5_4={old: "old.json"}, v54_block=None)
    assert off.for_epoch(10**9) == {old, new}


def test_the_compiled_v5_4_block_is_a_released_one():
    """None until a release sets it; once set: an epoch boundary after the v5.3 block, the
    v5.4 manifest shipped, the release check requiring a frozen finney compose with it."""
    import scripts.check_safety_invariants as chk
    assert "FUGAL_V5_4_BLOCK" in config.CONSENSUS_ENV_INPUTS_V5
    assert ("FUGAL_V5_3_BLOCK", "FINNEY_V5_3_BLOCK") in chk.MINER_COMPOSE_BLOCKS
    assert ("FUGAL_V5_4_BLOCK", "FINNEY_V5_4_BLOCK") in chk.MINER_COMPOSE_BLOCKS
    b = config.FINNEY_V5_4_BLOCK
    if b is None:
        return
    assert b % 360 == 0 and b > config.FINNEY_V5_3_BLOCK
    assert (ROOT / "fugal_subnet/benchmarks/pool_manifest_v5_4.json").is_file()
    errors: list[str] = []
    chk.check_v5_4_release(errors, ROOT / "no-such-tree", config)
    assert any("FUGAL_V5_4_BLOCK" in e for e in errors)
def test_the_miner_td_gets_the_v5_3_block(monkeypatch):
    """The v0.14.0 failure on its own (no v5.4 block): the miner's session must give its
    TD the 128-unit limit from v5.3's first epoch, as validators apply it."""
    from neurons import miner
    for name, value in (("V5_1_BLOCK_ENV", B51), ("V5_1_1_BLOCK_ENV", B51),
                        ("V5_2_BLOCK_ENV", B52), ("V5_3_BLOCK_ENV", B53)):
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(config, "V5_4_BLOCK_ENV", None, raising=False)
    monkeypatch.setattr(miner, "_protocol_of_boundary", lambda genesis: (lambda block: 5))
    v4 = SimpleNamespace(challenge=None, inputs_for=lambda e, **kw: SimpleNamespace(challenge=None))
    session = miner._v5_session(None, netuid=2, v4_session=v4, first_epoch=E51 - 100,
                                blocks_per_epoch=BPE, hotkey="hk", genesis=GENESIS,
                                read_spec=lambda e: None, pool=_base())
    session.exam = lambda e: None
    assert session.inputs_for(E53 - 1).head_v2_hidden_max == 64
    assert session.inputs_for(E53).head_v2_hidden_max == 128


@pytest.mark.parametrize("subs, why", [
    ({"MMLUPro": {"SuperGPQA": 500_000, "cais/mmlu": 500_000}}, "its sources are"),
    ({"MMLUPro": {"MMLUPro": 200_000, "SuperGPQA": 400_000, "cais/mmlu": 300_000,
                  "MMLU-CF": 100_000}}, "its sources are"),
    ({"MMLUPro": {"MMLUPro": 200_000.0, "SuperGPQA": 400_000, "cais/mmlu": 400_000}},
     "integer"),
])
def test_sub_weights_name_every_source_exactly(world, subs, why):
    m = dict(world.manifest, sub_weights=subs)
    with pytest.raises(ValueError, match=why):
        loader.verify_v5_4(world.stored, world.added, m)


def test_weights_must_be_integer_ppm(world):
    m = dict(world.manifest, weights_ppm={"MMLUPro": 700_000.0, "QANTA": 300_000})
    with pytest.raises(ValueError, match="integer"):
        loader.verify_v5_4(world.stored, world.added, m)


def test_the_release_check_fetches_and_verifies_the_pool(world, tmp_path, monkeypatch):
    import scripts.check_safety_invariants as chk
    cfg = SimpleNamespace(FINNEY_V5_4_BLOCK=B54)
    src = tmp_path / "served.json.gz"
    src.write_bytes(world.blob)
    monkeypatch.setattr(config, "POOL_V5_4_URL", src.as_uri())
    errors: list[str] = []
    chk.check_v5_4_pool_published(errors, cfg, stored=world.stored)
    assert errors == []
    src.write_bytes(gzip.compress(json.dumps(world.added).encode(), mtime=1))
    chk.check_v5_4_pool_published(errors, cfg, stored=world.stored)
    assert len(errors) == 1 and "sha256" in errors[0]
    errors = []
    monkeypatch.setattr(config, "POOL_V5_4_URL", (tmp_path / "missing.gz").as_uri())
    chk.check_v5_4_pool_published(errors, cfg, stored=world.stored)
    assert len(errors) == 1 and "could not be fetched" in errors[0]
    errors = []
    chk.check_v5_4_pool_published(errors, SimpleNamespace(FINNEY_V5_4_BLOCK=None))
    assert errors == []


def test_the_live_check_loads_the_v5_4_pool_before_ready():
    """`--live --check` prints READY only after every startup input loaded: the v5 inputs
    (with a v5.4 block: the v5.4 pool, fetched and verified, else a refusal) come first."""
    src = (ROOT / "neurons/validator.py").read_text(encoding="utf-8")
    load = src.index("v5_inputs = _v5_load_inputs(_cfg, live=live")
    refuse = src.index('raise click.ClickException(f"protocol v5 inputs could not be loaded')
    ready = src.index("print(ready_text, flush=True)")
    assert load < refuse < ready


# --- the v5.4 exam order: every prefix holds the mix; reuse keeps it ------------------------
MIX = {"A": 301_000, "B": 105_600, "C": 76_700, "D": 3_000, "E": 44_600, "F": 469_100}


def _supply(n=300):
    return {d: [f"{d}{i:05d}" for i in range(n)] for d in MIX}


def test_every_prefix_holds_the_mix():
    order = exam_v5.draw_exam_v54(b"n", _supply(), MIX, 300, {}, {}, era_epoch=7)
    assert len(order) == 300 and len(set(order)) == 300
    counts = dict.fromkeys(MIX, 0)
    for k, q in enumerate(order, 1):
        counts[q[0]] += 1
        assert all(c >= 0 for c in counts.values())
        assert all(abs(counts[f] - k * w / 1e6) < 2 for f, w in MIX.items())


@pytest.mark.parametrize("n", [60, 96, 140])
def test_the_long_run_share_is_the_weight_for_every_family(n):
    """Over 300 epochs of prefixes of n, every family (the 0.3% one too) is within 0.1
    percentage point of its weight."""
    supply, tot = _supply(), dict.fromkeys(MIX, 0)
    for e in range(300):
        for q in exam_v5.draw_exam_v54(b"n", supply, MIX, 300, {}, {}, era_epoch=e)[:n]:
            tot[q[0]] += 1
    for f, w in MIX.items():
        assert abs(tot[f] / (300 * n) - w / 1e6) < 0.001, (f, tot[f])


def test_the_order_ignores_key_order_and_hash_seed():
    import subprocess
    import sys
    a = exam_v5.draw_exam_v54(b"n", _supply(50), dict(reversed(list(MIX.items()))), 120, {}, {},
                              era_epoch=3)
    b = exam_v5.draw_exam_v54(b"n", _supply(50), MIX, 120, {}, {}, era_epoch=3)
    assert a == b
    code = ("from fugal_subnet import exam_v5; import json; "
            f"M={MIX!r}; S={{d: [f'{{d}}{{i:05d}}' for i in range(50)] for d in M}}; "
            "print(json.dumps(exam_v5.draw_exam_v54(b'n', S, M, 120, {}, {}, era_epoch=3)))")
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           env={**__import__("os").environ, "PYTHONHASHSEED": seed},
                           cwd=str(ROOT)).stdout for seed in ("0", "1", "77")}
    assert len(outs) == 1 and json.loads(outs.pop()) == b


def test_a_dry_source_reuses_and_keeps_its_family_share():
    """Fresh first; a source with no unpublished question left reuses its published ones
    (epoch-keyed), so the family keeps its share and the order its size."""
    full = _supply(400)
    fresh = {d: (ids if d != "B" else ids[:3]) for d, ids in full.items()}
    tot, reused = dict.fromkeys(MIX, 0), 0
    seen_reused = set()
    for e in range(60):
        order = exam_v5.draw_exam_v54(bytes([e]), fresh, MIX, 96, {}, {}, era_epoch=e,
                                      reusable=full)
        assert len(order) == 96 and len(set(order)) == 96
        for q in order:
            tot[q[0]] += 1
        b = [q for q in order if q[0] == "B"]
        r = [q for q in b if q not in fresh["B"]]
        reused += len(r)
        seen_reused |= set(r)
    assert abs(tot["B"] / (60 * 96) - MIX["B"] / 1e6) < 0.003
    assert reused > 0 and len(seen_reused) > 10           # the reused ones change by epoch


def test_fresh_questions_come_before_reused_ones_in_a_source():
    full = _supply(100)
    fresh = {d: ids[:5] for d, ids in full.items()}
    order = exam_v5.draw_exam_v54(b"n", fresh, MIX, 200, {}, {}, reusable=full)
    for d in MIX:
        mine = [q for q in order if q[0] == d]
        k = min(5, len(mine))
        assert set(mine[:k]) <= set(fresh[d])


def test_only_a_family_with_no_question_passes_its_share():
    supply = _supply(400)
    supply["D"] = []
    order = exam_v5.draw_exam_v54(b"n", supply, MIX, 300, {}, {}, reusable=supply)
    assert len(order) == 300 and not any(q[0] == "D" for q in order)
    a = sum(q[0] == "A" for q in order)
    assert abs(a - 300 * MIX["A"] / (1e6 - MIX["D"])) < 2


def test_sources_inside_a_family_follow_their_sub_weights():
    by = {"F": [f"o{i}" for i in range(200)] + [f"s{i}" for i in range(200)]}
    src = {q: ("orig" if q.startswith("o") else "sub") for q in by["F"]}
    order = exam_v5.draw_exam_v54(b"n", by, {"F": 1_000_000}, 100,
                                  {"F": {"orig": 300_000, "sub": 700_000}}, src)
    assert sum(q.startswith("o") for q in order) == 30


def test_a_reanchored_follower_draws_the_same_spec_across_the_first_reuse(world):
    """A source whose unpublished questions are gone is reused; two nodes built from
    scratch (a follower re-anchoring holds nothing else) draw the same order."""
    gone = {q["question_id"] for q in world.added if A.source_of(q) == "SuperGPQA"}
    pub = (lambda q: 26_000 if q in gone else None)
    a = _draft(_inputs(world), R, first_published=pub).pool
    b = _draft(_inputs(world), R, first_published=pub).pool
    assert a == b and len(set(a)) == len(a)
    assert set(a) & gone                              # SuperGPQA keeps its share by reuse


def test_a_family_without_sub_weights_draws_all_its_sources(world):
    m = dict(world.manifest, sub_weights={})
    loader.verify_v5_4(world.stored, world.added, m)          # accepted: one stream


def test_a_reused_question_gives_no_item_to_a_head_committed_after_its_publication():
    """The memorisation guard on the scoring path every v5 epoch uses (v5_epoch.item_sources
    -> eligible_after -> exam_v5.comparison_items / baseline_items): a question first
    published at epoch f counts only for comparisons whose later head was committed at or
    before f. A reused question (published earlier) therefore gives a head committed after
    that no credit and no penalty; an older head is scored on it. A family entirely on reuse
    is absent from the newer head's items (its strata have no item)."""
    from tests.test_v5_epoch import Book, make_record, stratum

    book = Book()
    book.add("old", "ck-old", 1, 10, "m/good")                   # committed in epoch 0
    book.add("new", "ck-new", 2, 60 * BPE + 1, "m/best")         # committed in epoch 60
    rec, spec = make_record(100, book, ["old", "new"])
    heads = {n: v5_epoch.HeadFacts(n, book.h[n][0], book.h[n][1], book.h[n][3], 100)
             for n in ("old", "new")}
    published_at = {q: 50 for q in spec.questions}              # reused: first published at 50
    items, base = v5_epoch.item_sources([rec], heads, stratum, published_at.get)
    assert sum(len(v) for v in base("old").values()) > 0
    assert sum(len(v) for v in base("new").values()) == 0
    assert sum(len(v) for v in items("old", "new").values()) == 0
    fresh_items, fresh_base = v5_epoch.item_sources([rec], heads, stratum, lambda q: None)
    assert sum(len(v) for v in fresh_base("new").values()) > 0
