"""v0.15.0's in-process rehearsal (scripts/rehearsal_v015.py) runs clean: root, follower and a
v0.14.0 node through validator._v5_score across the v5.3 and v5.4 blocks, agreeing byte for
byte until the spec of v5.4's first epoch; the v5.4 view's substitutes drawn from its block
only; the TD's session holding every spec question; one head limit on both sides."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rehearsal_v015.py"


@pytest.mark.slow
def test_the_v015_rehearsal_passes(capsys):
    spec = importlib.util.spec_from_file_location("rehearsal_v015", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    code = mod.main([])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "FAIL" not in out
