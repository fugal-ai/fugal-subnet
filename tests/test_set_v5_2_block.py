"""scripts/set_v5_2_block.py: the v5.2 block is written to config.py, the finney
compose and the docs' TBD marks, only at an epoch boundary after every earlier v5 block."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "set_v5_2_block.py"
COMPOSE = ("    environment:\n"
           "      - FUGAL_V5_1_BLOCK=9642240\n"
           "      - FUGAL_V5_1_1_BLOCK=9642240\n"
           "      - FUGAL_EMBEDDING_CACHE=/app/results/embeddings\n")


def _load(tmp_path, v511="9642240"):
    spec = importlib.util.spec_from_file_location("set_v5_2_block_t", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = tmp_path / "config.py"
    cfg.write_text("FINNEY_V5_ACTIVATION_BLOCK: int | None = 9585720\n"
                   "FINNEY_V5_COMMIT_FIX_BLOCK: int | None = 9587520\n"
                   "FINNEY_V5_1_BLOCK: int | None = 9642240\n"
                   f"FINNEY_V5_1_1_BLOCK: int | None = {v511}\n"
                   "FINNEY_V5_2_BLOCK: int | None = None\n", encoding="utf-8")
    compose = tmp_path / "docker-compose.yaml"
    compose.write_text(COMPOSE, encoding="utf-8")
    doc = tmp_path / "CHANGELOG.md"
    doc.write_text("switches at block TBD-v52-block (TBD-v52-epoch)\n", encoding="utf-8")
    mod.CONFIG, mod.COMPOSE, mod.DOCS, mod.ROOT = cfg, compose, (doc,), tmp_path
    return mod, cfg, compose, doc


def test_unset_the_check_agrees(tmp_path):
    mod, _cfg, _compose, _doc = _load(tmp_path)
    assert mod.check() == 0


def test_sets_config_compose_and_docs_and_round_trips(tmp_path):
    mod, cfg, compose, doc = _load(tmp_path)
    mod.set_block(9_680_040)
    assert "FINNEY_V5_2_BLOCK: int | None = 9680040" in cfg.read_text()
    assert compose.read_text() == COMPOSE.replace(
        "      - FUGAL_V5_1_1_BLOCK=9642240\n",
        "      - FUGAL_V5_1_1_BLOCK=9642240\n      - FUGAL_V5_2_BLOCK=9680040\n")
    assert doc.read_text() == "switches at block 9,680,040 (e00026889)\n"
    assert mod.check() == 0
    mod.set_block(9_680_400)   # moving it again moves every copy, the compose line once
    assert "FINNEY_V5_2_BLOCK: int | None = 9680400" in cfg.read_text()
    assert compose.read_text().count("FUGAL_V5_2_BLOCK=") == 1
    assert "FUGAL_V5_2_BLOCK=9680400" in compose.read_text()
    assert doc.read_text() == "switches at block 9,680,400 (e00026890)\n"
    assert mod.check() == 0
    assert mod.main(["--check"]) == 0


def test_the_check_reports_a_compose_that_disagrees(tmp_path):
    mod, _cfg, compose, _doc = _load(tmp_path)
    mod.set_block(9_680_040)
    compose.write_text(compose.read_text().replace("9680040", "9680400"))
    assert mod.check() == 1


@pytest.mark.parametrize("block", [9_680_041, 9_642_240, 9_587_520, 9_000_000, 0])
def test_refuses_a_non_boundary_or_early_block(tmp_path, block):
    mod, cfg, _compose, _doc = _load(tmp_path)
    before = cfg.read_text()
    with pytest.raises(SystemExit):
        mod.set_block(block)
    assert cfg.read_text() == before


def test_refuses_without_a_v511_block(tmp_path):
    mod, _cfg, _compose, _doc = _load(tmp_path, v511="None")
    with pytest.raises(SystemExit):
        mod.set_block(9_680_040)


def test_the_shipped_checkout_agrees():
    """The real config.py and finney compose: unset in both, or the same block."""
    spec = importlib.util.spec_from_file_location("set_v5_2_block_real", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.check() == 0


def test_refuses_a_block_whose_next_epoch_is_a_menu_refresh(tmp_path):
    """v0.13.0 release constraint: R + 1 must not be a menu refresh epoch, or the first
    refresh after the re-seed reads an empty window and drops every seed pick table."""
    from fugal_subnet import menu_state

    mod, cfg, _compose, _doc = _load(tmp_path)
    assert mod.MENU_REFRESH_EPOCHS == menu_state.MENU_REFRESH_EPOCHS
    bad = (26899 * mod.FINNEY_BLOCKS_PER_EPOCH)            # R = 26899, R + 1 = 26900
    assert (bad // mod.FINNEY_BLOCKS_PER_EPOCH + 1) % menu_state.MENU_REFRESH_EPOCHS == 0
    before = cfg.read_text()
    with pytest.raises(SystemExit, match="refresh"):
        mod.set_block(bad)
    assert cfg.read_text() == before
    mod.set_block(bad - mod.FINNEY_BLOCKS_PER_EPOCH)        # one epoch earlier is fine
    assert "= 9683280" in cfg.read_text()
