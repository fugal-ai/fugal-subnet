"""v0.13.0 release gate (check_safety_invariants --release): a release that compiles the
v5.2 block re-checks the seed against the builder and refuses an R whose next epoch is a
menu refresh. Nothing while the block is unset."""
import importlib.util
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _csi():
    spec = importlib.util.spec_from_file_location("csi_seed_gate",
                                                  ROOT / "scripts" / "check_safety_invariants.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_nothing_while_the_block_is_unset():
    errors = []
    _csi().check_v5_2_seed_frozen(errors, cfg=types.SimpleNamespace(FINNEY_V5_2_BLOCK=None),
                                  env={})
    assert errors == []


def test_a_refresh_epoch_after_R_and_no_menus_dir_are_both_named():
    errors = []
    _csi().check_v5_2_seed_frozen(errors, cfg=types.SimpleNamespace(
        FINNEY_V5_2_BLOCK=26899 * 360), env={})
    assert any("refresh epoch" in e for e in errors)
    assert any("FUGAL_SEED_MENUS_DIR" in e for e in errors)


def test_a_menus_dir_that_does_not_rebuild_the_seed_fails(tmp_path):
    errors = []
    _csi().check_v5_2_seed_frozen(errors, cfg=types.SimpleNamespace(
        FINNEY_V5_2_BLOCK=26898 * 360), env={"FUGAL_SEED_MENUS_DIR": str(tmp_path)})
    assert len(errors) == 1 and "does not reproduce" in errors[0]
