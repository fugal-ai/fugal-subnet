"""scripts/set_v5_1_1_block.py: the v5.1 block is written to config.py and the
docs' TBD marks, only at an epoch boundary after the v5 blocks and at or after v5.1."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "set_v5_1_1_block.py"


def _load(tmp_path, v5=9_587_880, fix=9_587_520, v51="9640080"):
    spec = importlib.util.spec_from_file_location("set_v5_1_1_block_t", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = tmp_path / "config.py"
    cfg.write_text(f"FINNEY_V5_ACTIVATION_BLOCK: int | None = {v5}\n"
                   f"FINNEY_V5_COMMIT_FIX_BLOCK: int | None = {fix}\n"
                   f"FINNEY_V5_1_BLOCK: int | None = {v51}\n"
                   "FINNEY_V5_1_1_BLOCK: int | None = None\n", encoding="utf-8")
    doc = tmp_path / "CHANGELOG.md"
    doc.write_text("switches at block TBD-v511-block (TBD-v511-epoch)\n", encoding="utf-8")
    mod.CONFIG, mod.DOCS, mod.ROOT = cfg, (doc,), tmp_path
    return mod, cfg, doc


def test_sets_config_and_docs(tmp_path):
    mod, cfg, doc = _load(tmp_path)
    mod.set_block(9_650_160)
    assert "FINNEY_V5_1_1_BLOCK: int | None = 9650160" in cfg.read_text()
    assert doc.read_text() == "switches at block 9,650,160 (e00026806)\n"
    mod.set_block(9_650_520)   # moving it again moves the docs too
    assert "FINNEY_V5_1_1_BLOCK: int | None = 9650520" in cfg.read_text()
    assert doc.read_text() == "switches at block 9,650,520 (e00026807)\n"


@pytest.mark.parametrize("block", [9_650_161, 9_587_880, 9_639_720, 0])
def test_refuses_a_non_boundary_or_early_block(tmp_path, block):
    mod, _cfg, _doc = _load(tmp_path)
    with pytest.raises(SystemExit):
        mod.set_block(block)


def test_may_equal_the_v51_block(tmp_path):
    """v0.12.0 ships v5.1 and v5.1.1 as one switch: the same block is allowed."""
    mod, cfg, _doc = _load(tmp_path)
    mod.set_block(9_640_080)
    assert "FINNEY_V5_1_1_BLOCK: int | None = 9640080" in cfg.read_text()


def test_refuses_without_a_v51_block(tmp_path):
    mod, _cfg, _doc = _load(tmp_path, v51="None")
    with pytest.raises(SystemExit):
        mod.set_block(9_650_160)
