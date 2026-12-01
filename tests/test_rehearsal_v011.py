"""v0.11.0's in-process rehearsal (scripts/rehearsal_v011.py) runs clean: the pause warm-up
and the flip, the remixed exam on agreed embeddings (root and follower build one spec), the
TD on remixed items with a proof that verifies, and honest cost. Synthetic heads and items,
stand-in embeddings; section 5 (the follower re-anchor) is tests/test_v5_follower_resync.py."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rehearsal_v011.py"


@pytest.mark.slow
def test_the_v011_rehearsal_passes(capsys):
    spec = importlib.util.spec_from_file_location("rehearsal_v011", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    code = mod.main(["--synthetic", "--skip-resync"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "FAIL" not in out
