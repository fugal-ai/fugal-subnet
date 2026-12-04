"""v0.13.0's in-process rehearsal (scripts/rehearsal_v013.py) runs clean: protocol v5.2 with
its block set through the environment of a local chain, through validator._v5_score on a
root, a follower and a node without the block (byte for byte before R); refused and
timed-out calls, warm-up, the bar, pay and burning seats, a late validator's rebuild, the
v5.2 wording the TD sends, a follower's catch-up after a missed epoch, and the menu across R
(the seed, no join at R, health, cost estimates, rule prices and the follower's audit)."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rehearsal_v013.py"


@pytest.mark.slow
def test_the_v013_rehearsal_passes(capsys):
    spec = importlib.util.spec_from_file_location("rehearsal_v013", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    code = mod.main([])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "FAIL" not in out
