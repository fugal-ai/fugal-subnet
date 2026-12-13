"""v0.16.0's in-process rehearsal (scripts/rehearsal_v016.py) runs clean: root, follower and a
v0.15.0-equivalent node through validator._v5_score across the v5.5 block, agreeing byte for
byte until the spec of v5.5's first epoch; the seat cleared at the block; picks only from heads
on backbone v2 from the block; the 640-call exam; the TD's 2,048-token budget and head
backbones the validator's."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rehearsal_v016.py"


@pytest.mark.slow
def test_the_v016_rehearsal_passes(capsys):
    spec = importlib.util.spec_from_file_location("rehearsal_v016", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    code = mod.main([])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "FAIL" not in out
