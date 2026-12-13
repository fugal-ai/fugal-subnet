"""Approved entries by epoch (v0.13.0, protocol v5.2; fugal_subnet/validator_setup.py).

From v5.2's first epoch R, an entry the code approves is kept only if its
frozen compose sets FUGAL_V5_2_BLOCK to the v5.2 block; a compose that carries
the block is approved for every epoch (miners move before the switch). With no
v5.2 block every epoch gets the startup set itself. Entries the operator names
in FUGAL_TEE_MEASUREMENTS are not cut.
"""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from fugal_subnet import v5_rules
from fugal_subnet import validator_setup as vs
from fugal_subnet.attacks import run_tee_attacks as suite
from fugal_subnet.tee import verify as verify_mod

ROOT_DIR = Path(__file__).resolve().parents[1]

ROOT = Path(__file__).resolve().parents[1]
BPE = v5_rules.BLOCKS_PER_EPOCH
R = 40_000
BLOCK = R * BPE


def _compose(*env: str) -> bytes:
    lines = "".join(f"      - {e}\n" for e in env)
    return json.dumps({"docker_compose_file": "services:\n  miner:\n    image: x@sha256:aa\n"
                       f"    environment:\n{lines}", "name": "fugal"}).encode()


def _root(tmp_path, files: dict[str, bytes]) -> str:
    d = tmp_path / "deploy" / "dstack"
    d.mkdir(parents=True)
    for name, raw in files.items():
        (d / f"app-compose.frozen-{name}.json").write_bytes(raw)
    return str(tmp_path)


def _h(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


OLD = _compose("FUGAL_V5_1_1_BLOCK=9642240")
NEW = _compose("FUGAL_V5_1_1_BLOCK=9642240", f"FUGAL_V5_2_BLOCK={BLOCK}")
OTHER_BLOCK = _compose("FUGAL_V5_1_1_BLOCK=9642240", f"FUGAL_V5_2_BLOCK={BLOCK + BPE}")
COMMENTED = _compose("FUGAL_V5_1_1_BLOCK=9642240").replace(
    b"9642240\\n", f"9642240\\n      # - FUGAL_V5_2_BLOCK={BLOCK}\\n".encode())


@pytest.fixture
def root(tmp_path):
    return _root(tmp_path, {"A-finney": OLD, "B-finney": OTHER_BLOCK, "C-finney": COMMENTED,
                            "D-finney": NEW, "A-test": OLD})


def _code(root):
    return vs.frozen_compose_entries("finney", root)


# --- block unset: today's set, byte for byte ---------------------------------

def test_with_no_v52_block_every_epoch_gets_the_startup_set_itself(root):
    entries, added = vs.resolve_approved(["x:y"], "finney", root=root, from_code=True)
    assert vs.before_v5_2_only(added, None, root) == {}
    by_epoch = vs.ApprovedByEpoch(set(entries), vs.before_v5_2_only(added, None, root), None)
    for epoch in (0, R - 1, R, R + 10_000):
        assert by_epoch.for_epoch(epoch) is by_epoch.entries
        assert by_epoch.for_epoch(epoch) == set(entries)
        assert by_epoch.retired_apps(epoch) == {}
    assert by_epoch.count_from_v5_2() is None and by_epoch.first_epoch is None


def test_with_no_v52_block_the_repository_set_is_unchanged():
    code = vs.frozen_compose_entries("finney")
    by_epoch = vs.ApprovedByEpoch({e for e, _ in code}, vs.before_v5_2_only(code, None), None)
    assert by_epoch.for_epoch(10 ** 9) == {e for e, _ in code}


def test_the_compiled_v52_block_cuts_the_old_composes_from_its_first_epoch():
    """v0.13.0 compiles the block, so the cut below applies on finney from its first
    epoch: every frozen finney compose in this checkout that does not set the block is
    approved only before it (until the release's image is frozen, that is all of them,
    which check_safety_invariants --release refuses: check_v5_2_image_approved_from_code)."""
    from fugal_subnet import config

    block = config.FINNEY_V5_2_BLOCK
    assert block is not None and block % 360 == 0
    code = vs.frozen_compose_entries("finney", str(ROOT_DIR))
    cut = vs.before_v5_2_only(code, block, str(ROOT_DIR))
    carrying = [n for e, n in code if e not in cut]
    assert all(vs.V5_2_COMPOSE_VARIABLE in (ROOT_DIR / "deploy" / "dstack" / n).read_text()
               for n in carrying)


# --- block set: old composes before R only, the new one for every epoch ------

def test_old_composes_are_approved_before_r_only_and_the_new_one_always(root):
    code = _code(root)
    entries = {e for e, _ in code}
    cut = vs.before_v5_2_only(code, BLOCK, root)
    # one entry per pinned base (two since the 2026-12-13 firmware roll)
    new_entries = {e for e, n in code if n == "app-compose.frozen-D-finney.json"}
    assert len(new_entries) == len(vs.PINNED_BASE_MEASUREMENTS["finney"])
    assert set(cut.values()) == {"app-compose.frozen-A-finney.json",
                                 "app-compose.frozen-B-finney.json",   # another block
                                 "app-compose.frozen-C-finney.json"}   # only in a comment
    by_epoch = vs.ApprovedByEpoch(entries, cut, BLOCK)
    assert by_epoch.first_epoch == R
    for epoch in (0, R - 2, R - 1):
        assert by_epoch.for_epoch(epoch) == entries
        assert by_epoch.retired_apps(epoch) == {}
    for epoch in (R, R + 1, R + 1000):
        assert by_epoch.for_epoch(epoch) == new_entries
        assert set(by_epoch.retired_apps(epoch)) == {e.split(":")[1] for e in cut}
    assert by_epoch.count_from_v5_2() == len(new_entries)


def test_a_compose_the_checkout_does_not_have_is_cut(root):
    unknown = (f"{vs.PINNED_BASE_MEASUREMENTS['finney'][0]}:{'ab' * 32}", "gone.json")
    assert vs.before_v5_2_only([unknown], BLOCK, root) == {unknown[0]: "gone.json"}


def test_the_test_network_composes_are_read_too(root):
    code = vs.frozen_compose_entries("test", root)
    assert (len(vs.before_v5_2_only(code, BLOCK, root)) == len(code)
            == len(vs.PINNED_BASE_MEASUREMENTS["test"]))


# --- FUGAL_TEE_MEASUREMENTS: never cut, but named --------------------------------

def test_env_supplied_entries_are_not_cut(root):
    base = vs.PINNED_BASE_MEASUREMENTS["finney"][0]
    old_entry, foreign = f"{base}:{_h(OLD)}", f"{base}:{'cd' * 32}"
    entries, added = vs.resolve_approved([old_entry, foreign], "finney", root=root,
                                         from_code=True)
    assert old_entry not in [e for e, _ in added]
    by_epoch = vs.ApprovedByEpoch(entries, vs.before_v5_2_only(added, BLOCK, root), BLOCK)
    assert {old_entry, foreign} <= by_epoch.for_epoch(R)
    assert {old_entry, foreign} <= by_epoch.for_epoch(R - 1)
    # ... and the validator names the one that is a frozen compose without the block.
    kept = vs.env_entries_without_v5_2(entries, added, BLOCK, root)
    assert kept == {old_entry: "app-compose.frozen-A-finney.json"}
    assert vs.env_entries_without_v5_2(entries, added, None, root) == {}


def test_opting_out_of_code_entries_cuts_nothing(root, monkeypatch):
    monkeypatch.setenv("FUGAL_APPROVED_FROM_CODE", "0")
    entries, added = vs.resolve_approved(["x:y"], "finney", root=root)
    by_epoch = vs.ApprovedByEpoch(entries, vs.before_v5_2_only(added, BLOCK, root), BLOCK)
    assert by_epoch.for_epoch(R) == {"x:y"}


# --- a proof, through verify_proof ------------------------------------------------

@pytest.fixture
def verify_root(tmp_path, monkeypatch):
    """The attack suite's honest proof names suite.COMPOSE, the sha256 of these
    bytes: an "old" frozen compose. A new one carries the block."""
    monkeypatch.setattr(verify_mod, "verify_dcap", lambda q, **_kw: True)
    monkeypatch.setattr(vs, "PINNED_BASE_MEASUREMENTS", {"finney": (suite.BASE,), "test": ()})
    old = b"the approved app-compose.json"
    assert _h(old) == suite.COMPOSE
    return _root(tmp_path, {"old-finney": old, "new-finney": NEW})


def _honest_proof(compose: str):
    log = [suite._ev("compose-hash", compose), suite._ev("instance-id", "beef")]
    rtmr3 = bytes.fromhex(verify_mod.replay_event_log(log)[0])
    return suite._proof([suite._qr(q) for q in suite.SLICE], rtmr3=rtmr3), log


def _by_epoch(root):
    entries, added = vs.resolve_approved([], "finney", root=root, from_code=True)
    return vs.ApprovedByEpoch(entries, vs.before_v5_2_only(added, BLOCK, root), BLOCK)


def test_an_old_compose_proof_is_refused_from_r_with_a_clear_reason(verify_root):
    by_epoch = _by_epoch(verify_root)
    proof, log = _honest_proof(suite.COMPOSE)
    before = suite._verify(proof, approved_measurements=by_epoch.for_epoch(R - 1),
                           retired_apps=by_epoch.retired_apps(R - 1), event_log=log)
    assert before.valid, before.reason
    at = suite._verify(proof, approved_measurements=by_epoch.for_epoch(R),
                       retired_apps=by_epoch.retired_apps(R), event_log=log)
    assert not at.valid
    assert at.reason.startswith("Unapproved application for this epoch")
    assert "app-compose.frozen-old-finney.json" in at.reason
    assert f"e{R:08d}" in at.reason and f"FUGAL_V5_2_BLOCK={BLOCK}" in at.reason
    # The wording comes only from retired_apps; validity does not.
    bare = suite._verify(proof, approved_measurements=by_epoch.for_epoch(R), event_log=log)
    assert not bare.valid and bare.reason.startswith("Unapproved application: ")


def test_a_new_compose_proof_verifies_before_and_from_r(verify_root):
    by_epoch = _by_epoch(verify_root)
    proof, log = _honest_proof(_h(NEW))
    for epoch in (R - 1, R, R + 5):
        r = suite._verify(proof, approved_measurements=by_epoch.for_epoch(epoch),
                          retired_apps=by_epoch.retired_apps(epoch), event_log=log)
        assert r.valid, (epoch, r.reason)


def test_retired_apps_never_admits_a_proof(verify_root):
    """Naming a compose in retired_apps only words a refusal."""
    proof, log = _honest_proof(suite.OTHER_COMPOSE)
    r = suite._verify(proof, retired_apps={suite.OTHER_COMPOSE: "x"}, event_log=log)
    assert not r.valid


# --- the other consumers -------------------------------------------------------

def test_the_fingerprint_lists_every_entry_including_those_cut_from_r(root, monkeypatch):
    from fugal_subnet import config
    from fugal_subnet.fingerprint import environment_fingerprint

    code = _code(root)
    entries = [e for e, _ in code]
    monkeypatch.setattr(config, "TEE_APPROVED_MEASUREMENTS", list(entries))
    by_epoch = vs.ApprovedByEpoch(entries, vs.before_v5_2_only(code, BLOCK, root), BLOCK)
    assert by_epoch.for_epoch(R) < set(entries)
    assert environment_fingerprint()["approved_entries"] == sorted(entries)


def test_the_ready_line_counts_the_entries_from_r():
    kw = dict(entries=3, newest="n.json", v3="ok:1", archive=True, collateral=True, role="ROOT")
    assert vs.ready_line(**kw) == vs.ready_line(**kw, v52_entries=None)
    ok, line = vs.ready_line(**kw, v52_entries=(R, 1))
    assert ok and line.startswith(f"READY: approved entries 3 (newest n.json), 1 of them from "
                                  f"v5.2's first epoch e{R:08d}, ")
    ok, line = vs.ready_line(**kw, v52_entries=(R, 0))
    assert not ok and "FUGAL_V5_2_BLOCK" in line and "git pull" in line


def _main_source():
    src = (ROOT / "neurons" / "validator.py").read_text()
    return src, next(n for n in ast.walk(ast.parse(src))
                     if isinstance(n, ast.FunctionDef) and n.name == "main")


def test_the_validator_checks_each_epoch_against_that_epochs_set():
    src, main = _main_source()
    checks = [n for n in ast.walk(main) if isinstance(n, ast.Call)
              and getattr(n.func, "id", "") == "_EpochChecks"]
    assert len(checks) == 1
    kw = {k.arg: ast.unparse(k.value) for k in checks[0].keywords}
    assert kw["approved_measurements"] == "approved_by_epoch.for_epoch(epoch_index)"
    assert kw["retired_apps"] == "approved_by_epoch.retired_apps(epoch_index)"
    # The startup set is read by nothing else after it is made.
    uses = [n for n in ast.walk(main) if isinstance(n, ast.Name)
            and n.id == "approved_measurements" and isinstance(n.ctx, ast.Load)]
    assert len(uses) == 1
    assert "retired_apps=checks.retired_apps" not in src  # passed only when non-empty
    assert '{"retired_apps": checks.retired_apps} if checks.retired_apps' in src


def _csi():
    spec = importlib.util.spec_from_file_location(
        "csi_by_epoch", ROOT / "scripts" / "check_safety_invariants.py")
    csi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(csi)
    return csi


def test_the_safety_check_and_the_validator_share_one_compose_parser():
    csi = _csi()
    for live in sorted((ROOT / "deploy" / "dstack").glob("docker-compose*.yaml")):
        text = live.read_text()
        assert csi._compose_environment(text) == vs.compose_environment(text)
        assert vs.compose_environment(text)["FUGAL_NETUID"]


def test_the_release_gate_needs_a_frozen_compose_with_the_block(tmp_path):
    csi = _csi()

    class Cfg:
        FINNEY_V5_2_BLOCK = None

    errors: list[str] = []
    csi.check_v5_2_image_approved_from_code(errors, cfg=Cfg)
    assert errors == []
    Cfg.FINNEY_V5_2_BLOCK = BLOCK
    csi.check_v5_2_image_approved_from_code(errors, root=ROOT, cfg=Cfg)
    assert len(errors) == 1 and f"FUGAL_V5_2_BLOCK={BLOCK}" in errors[0]
    errors.clear()
    root = _root(tmp_path, {"old-finney": OLD, "new-finney": NEW})
    csi.check_v5_2_image_approved_from_code(errors, root=Path(root), cfg=Cfg)
    assert errors == []


def test_fetch_notes_an_entry_cut_from_r():
    spec = importlib.util.spec_from_file_location(
        "fetch_by_epoch", ROOT / "scripts" / "fetch_approved_entries.py")
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    name = "app-compose.frozen-2026-12-02-finney.json"
    entry = f"{vs.PINNED_BASE_MEASUREMENTS['finney'][0]}:" \
            f"{hashlib.sha256((ROOT / 'deploy' / 'dstack' / name).read_bytes()).hexdigest()}"

    class Unset:
        FINNEY_V5_2_BLOCK = None
        V5_2_BLOCK_ENV = None

    class Set:
        FINNEY_V5_2_BLOCK = BLOCK
        V5_2_BLOCK_ENV = None

    assert fetch.v5_2_note(entry, "finney", cfg=Unset) is None
    note = fetch.v5_2_note(entry, "finney", cfg=Set)
    assert note.startswith("# note: ") and name in note
    assert fetch.v5_2_note(entry, "test", cfg=Set) is None
    assert fetch.v5_2_note(f"{'ab' * 32}:{'cd' * 32}", "finney", cfg=Set) is None
