"""Protocol v6 validator fixes of v0.17.4 (written 2026-12-28 for 0.17.3, released in 0.17.4):

1. A hub snapshot holding files the text model never loads (a whole-repository download)
   still loads: the backbone is read from a directory of its pinned files alone.
2. The CPU embedder loads again after a load that failed (it held a half-loaded state and
   raised KeyError on every later call).
3. The root builds the first v6 plan inside the last v5 epoch, before the steps that wait
   for the next boundary; and a root restarted after scoring an epoch still builds the
   next epoch's plan at its cutoff.
"""
import ast
import hashlib
import pathlib

import pytest

from fugal_subnet.v6 import backbone as BB
from fugal_subnet.v6 import batch as B
from fugal_subnet.v6 import plan as P
from fugal_subnet.v6 import wiring as Wi
from neurons import validator

# --- 1. the staged backbone directory ---------------------------------------------------------


def _snapshot(tmp_path, extra=()):
    """A hub-cache-shaped snapshot (<repo>/snapshots/<rev>/name -> ../../blobs/<x>) of small
    files, and the pins of its files."""
    repo = tmp_path / "models--lab--model"
    blobs, snap = repo / "blobs", repo / "snapshots" / "rev1"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    pins = {}
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        data = f"bytes of {name}".encode()
        sha = hashlib.sha256(data).hexdigest()
        (blobs / sha).write_bytes(data)
        (snap / name).symlink_to(pathlib.Path("../../blobs") / sha)
        pins[name] = sha
    for name in extra:
        (blobs / name).write_bytes(b"{}")
        (snap / name).symlink_to(pathlib.Path("../../blobs") / name)
    return snap, pins


def test_a_clean_snapshot_is_loaded_as_it_is(tmp_path):
    snap, pins = _snapshot(tmp_path)
    assert BB.loadable_dir(snap, pins) == str(snap)
    BB.check_files(snap, pins)


def test_a_snapshot_with_unpinned_files_loads_from_its_pinned_files_alone(tmp_path):
    snap, pins = _snapshot(tmp_path, extra=("preprocessor_config.json",
                                            "video_preprocessor_config.json"))
    with pytest.raises(ValueError, match="unexpected model loading file"):
        BB.check_files(snap, pins)
    out = pathlib.Path(BB.loadable_dir(snap, pins))
    assert out != snap and out.parent.name == BB.STAGED_DIR
    assert sorted(p.name for p in out.iterdir()) == sorted(pins)
    BB.check_files(out, pins)                                # every hash, nothing unpinned
    # nothing of the snapshot is deleted, and a second call reuses the staged directory
    assert (snap / "preprocessor_config.json").exists()
    assert BB.loadable_dir(snap, pins) == str(out)


def test_a_stale_staged_directory_is_made_again(tmp_path):
    snap, pins = _snapshot(tmp_path, extra=("preprocessor_config.json",))
    out = pathlib.Path(BB.loadable_dir(snap, pins))
    (out / "config.json").unlink()
    (out / "config.json").write_bytes(b"other")
    assert BB.loadable_dir(snap, pins) == str(out)
    BB.check_files(out, pins)


def test_a_snapshot_missing_a_pinned_file_is_refused(tmp_path):
    snap, pins = _snapshot(tmp_path, extra=("preprocessor_config.json",))
    (snap / "tokenizer.json").unlink()
    with pytest.raises(ValueError, match="tokenizer.json"):
        BB.loadable_dir(snap, pins)


def test_the_hub_is_asked_only_for_the_pinned_files(tmp_path, monkeypatch):
    snap, pins = _snapshot(tmp_path, extra=("preprocessor_config.json",))
    seen = {}

    def download(model_id, *, revision, allow_patterns=None, local_files_only=False):
        seen.update(model_id=model_id, revision=revision, allow=allow_patterns,
                    local=local_files_only)
        return str(snap)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr("fugal_subnet.config.BACKBONE_MODEL_V6", "")
    monkeypatch.setattr(BB, "BACKBONE_FILES", pins)
    got = BB.resolve_dir()
    assert seen == {"model_id": BB.MODEL_ID, "revision": BB.REVISION, "allow": sorted(pins),
                    "local": False}
    assert pathlib.Path(got).parent.name == BB.STAGED_DIR
    assert BB.cached_dir() == got and seen["local"] is True


def test_an_operator_folder_is_used_as_it_is(monkeypatch):
    monkeypatch.setattr("fugal_subnet.config.BACKBONE_MODEL_V6", "/opt/backbone")
    assert BB.resolve_dir() == "/opt/backbone" and BB.cached_dir() == "/opt/backbone"


def test_the_real_polluted_snapshot_loads(tmp_path):
    """The pinned backbone from a copy of the local hub snapshot with the two files a
    whole-repository download adds; skipped when the backbone is not cached here."""
    import os
    import shutil

    real = BB.cached_dir()
    if real is None:
        pytest.skip("the v6 backbone is not in the local hub cache")
    repo = tmp_path / "models--Qwen--Qwen3.5-0.8B"
    snap = repo / "snapshots" / BB.REVISION
    snap.mkdir(parents=True)
    for name in BB.BACKBONE_FILES:
        os.symlink(pathlib.Path(real, name).resolve(), snap / name)
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        (snap / name).write_text("{}")
    with pytest.raises(ValueError, match="unexpected model loading file"):
        BB.check_files(snap)
    out = BB.loadable_dir(snap)
    BB.check_files(out)
    assert BB.load_tokenizer(out) is not None
    shutil.rmtree(repo)


# --- 2. the embedder after a failed load -----------------------------------------------------


def test_the_embedder_loads_again_after_a_failed_load(monkeypatch):
    calls = {"tok": 0, "model": 0}

    def tok(directory=None):
        calls["tok"] += 1
        return "TOK"

    def model(directory=None):
        calls["model"] += 1
        if calls["model"] == 1:
            raise ValueError("unexpected model loading file: preprocessor_config.json")
        return "MODEL"

    monkeypatch.setattr(BB, "load_tokenizer", tok)
    monkeypatch.setattr(BB, "load_model", model)
    from fugal_subnet.v6 import router_input
    monkeypatch.setattr(router_input, "encode", lambda row, t: ([1, 2, 3], 3))
    monkeypatch.setattr(BB, "embed_ids", lambda m, ids: (m, tuple(ids)))
    compute = B.cpu_embedder()
    with pytest.raises(ValueError, match="unexpected model loading file"):
        compute({"qid": "a"})
    assert compute({"qid": "a"}) == ("MODEL", (1, 2, 3))      # not KeyError('model')
    assert compute({"qid": "b"}) == ("MODEL", (1, 2, 3))
    assert calls == {"tok": 2, "model": 2}                   # loaded once more, then held


def test_the_validator_check_recovers_once_the_backbone_loads(tmp_path, monkeypatch):
    v = _validator(tmp_path)
    loads = {"n": 0}

    def model(directory=None):
        loads["n"] += 1
        if loads["n"] == 1:
            raise ValueError("unexpected model loading file: preprocessor_config.json")
        return "MODEL"

    import numpy as np

    from fugal_subnet.v6 import router_input
    monkeypatch.setattr(BB, "load_tokenizer", lambda directory=None: "TOK")
    monkeypatch.setattr(BB, "load_model", model)
    monkeypatch.setattr(router_input, "encode", lambda row, t: ([1], 1))
    emb = np.zeros(1024, dtype=np.float32)
    emb[0] = 1.0
    monkeypatch.setattr(BB, "embed_ids", lambda m, ids: emb)
    rows = [B.Released(index=i, row={"qid": str(i)}, emb=emb, salt=b"s" * 16) for i in range(5)]
    assert v.check_rows(7, rows) == "the check could not run (ValueError)"
    assert v.check_rows(8, rows) is None                      # the next epoch's check runs


# --- 3. the root's plans: the first one, and after a restart ---------------------------------


def _validator(tmp_path, subtensor=None, root=False, fields=None):
    v = Wi.ValidatorV6(
        subtensor=subtensor, wallet=None, netuid=70, dendrite=None,
        store=Wi.Store(fetch=lambda key, limit, check: None), root_hotkey="root",
        is_root=root, state_path=str(tmp_path / "state.v6"), epoch_dir=str(tmp_path),
        blocks_per_epoch=360, v6_block=3600, seed_menu=lambda e: None,
        verify_quote=lambda q: b"", burn_uid=lambda b, mg: 0)
    if fields is not None:
        v._fields_at = lambda block: fields
    return v


class _Sub:
    def __init__(self, block):
        self.block = block

    def get_current_block(self):
        return self.block


SHA = "ab" * 32


def test_a_restarted_root_still_builds_the_next_plan(tmp_path):
    # epoch 12 scored, restarted before the cutoff of 13: the plan of 13 is due
    v = _validator(tmp_path, _Sub(12 * 360 + 100), root=True, fields={})
    assert v.plan_due_at_start(12 * 360 + 100) == 12
    # past the cutoff but before the commit slack: still due (built at once)
    late = P.cutoff_block(13, 360) + 3
    assert v.plan_due_at_start(late) == 12
    assert v.plan_due(12, late)
    # too close to the boundary to be committed: not due
    assert v.plan_due_at_start(13 * 360 - P.commit_blocks(360)) is None


def test_no_plan_is_due_at_startup_when_one_is_committed_or_off_the_root(tmp_path):
    committed = {"root": ("v6", P.plan_field(13, SHA))}
    v = _validator(tmp_path, _Sub(12 * 360 + 100), root=True, fields=committed)
    assert v.plan_due_at_start(12 * 360 + 100) is None
    assert _validator(tmp_path, _Sub(12 * 360), fields={}).plan_due_at_start(12 * 360) is None
    # before v6: the epoch after the next is not v6 -> nothing
    assert _validator(tmp_path, _Sub(5 * 360), root=True,
                      fields={}).plan_due_at_start(5 * 360) is None
    # the last v5 epoch (9): the first v6 plan (10) is due
    assert _validator(tmp_path, _Sub(9 * 360), root=True,
                      fields={}).plan_due_at_start(9 * 360) == 9


def test_a_plan_already_committed_here_is_not_built_again(tmp_path):
    class Sub:
        def get_current_block(self):
            raise AssertionError("no wait and no read: the plan is committed")

    v = _validator(tmp_path, Sub(), root=True)
    v.batch = type("Bt", (), {"batch_id": "b", "count": 10})()
    v._plan_field = P.plan_field(13, SHA)
    assert v.plan_committed(13)
    assert v.cutoff(13, None) is None
    assert v.next_plan(12) is None


def test_the_startup_value_is_held_by_the_loop(monkeypatch):
    class Runner:
        is_root = True

        def plan_due_at_start(self, block):
            return block // 360

        def cutoff_block_of(self, epoch):
            return P.cutoff_block(epoch, 360)

    assert validator._v6_plan_due_at_start(Runner(), _Sub(12 * 360 + 5)) == 12
    assert validator._v6_plan_due_at_start(None, _Sub(1)) is None

    class Broken(Runner):
        def plan_due_at_start(self, block):
            raise ConnectionError("chain")
    assert validator._v6_plan_due_at_start(Broken(), _Sub(1)) is None
    src = ast.unparse(_main())
    assert "v6_plan_due = _v6_plan_due_at_start(v6_runner, subtensor)" in src


def _main():
    tree = ast.parse(pathlib.Path(validator.__file__).read_text(encoding="utf-8"))
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")


def _calls_in_order(node):
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            name = getattr(n.func, "id", None) or getattr(n.func, "attr", None)
            out.append((n.lineno, n.col_offset, name))
    return [name for _l, _c, name in sorted(out)]


def test_the_first_plan_is_built_before_the_waits_for_the_next_boundary():
    """In the last v5 epoch the first plan is built after the weights and before the next
    exam spec (which waits for the boundary) and the reveal; and the epoch's start sets
    v6_plan_due, so the wait builds it should the epoch fail first."""
    main = _main()
    order = [x for x in _calls_in_order(main)
             if x in ("set_weights_with_retry", "_v6_first_plan", "_v5_spec_menu",
                      "write_reveal", "save_state")]
    # the v6 branch's set_weights_with_retry and save_state come first; then the v5 epoch's
    v5 = order[order.index("_v6_first_plan") - 1:]
    assert v5[:3] == ["set_weights_with_retry", "_v6_first_plan", "_v5_spec_menu"]
    assert order.count("_v6_first_plan") == 1
    src = ast.unparse(main)
    assert "v6_runner.cutoff(" not in src                    # only through _v6_first_plan
    (start,) = [n for n in ast.walk(main) if isinstance(n, ast.If)
                and ast.unparse(n.test) == "v6_first_plan" and any(
                    "v6_plan_due = epoch_index" in ast.unparse(b) for b in n.body)]
    assert start.lineno < min(n.lineno for n in ast.walk(main) if isinstance(n, ast.Call)
                              and getattr(n.func, "id", "") == "_v6_first_plan")


def test_the_first_plan_never_takes_the_v5_epoch_down():
    class Runner:
        def cutoff(self, epoch, ring):
            raise RuntimeError("store down")

    class MG:
        hotkeys, coldkeys = ["h0", "h1"], ["c0", "c1"]
    validator._v6_first_plan(Runner(), 10, MG(), {1: object()})   # logged, not raised

    got = {}

    class Ok:
        def cutoff(self, epoch, ring):
            got.update(epoch=epoch, ring=ring)
    validator._v6_first_plan(Ok(), 10, MG(), {1: object(), 0: object()})
    assert got == {"epoch": 10, "ring": [("h0", "c0"), ("h1", "c1")]}


def test_the_first_plan_is_due_even_when_the_last_v5_epoch_has_no_valid_proof():
    """The "no valid proofs" path of a v5 epoch ends the epoch early (continue); the first v6
    plan is still due, because v6_plan_due is set when the epoch starts, before that path, and
    the wait builds it at the cutoff (rehearsed on a local chain, 2026-12-28)."""
    main = _main()
    (start,) = [n for n in ast.walk(main) if isinstance(n, ast.If)
                and ast.unparse(n.test) == "v6_first_plan" and any(
                    "v6_plan_due = epoch_index" in ast.unparse(b) for b in n.body)]
    (no_proof,) = [n for n in ast.walk(main) if isinstance(n, ast.If)
                   and ast.unparse(n.test) == "not verified_proofs"]
    assert isinstance(no_proof.body[-1], ast.Continue)
    assert start.lineno < no_proof.lineno
    (wait,) = [n for n in ast.walk(main) if isinstance(n, ast.If)
               and ast.unparse(n.test).startswith("v6_plan_due is not None and v6_runner.plan_due")]
    assert "v6_runner.next_plan(v6_plan_due)" in ast.unparse(wait)
