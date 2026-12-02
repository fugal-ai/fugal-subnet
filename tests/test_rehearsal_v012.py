"""v0.12.0's in-process rehearsal (scripts/rehearsal_v012.py) runs clean: the one switch
(v5.1 and v5.1.1 at the same block) through validator._v5_score on a root, a follower and a
v5 shadow; the pause and v5's bytes before the block; remix, embeddings, dense coverage and
honest cost from it; the head rules and format 2's trial; a new model examined the epoch
after it joins; re-pin refusal and auto-propose; a follower's failed menu read and its
resync. Synthetic heads, items and embeddings; the shortened seat and trial constants the
script states."""
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rehearsal_v012.py"


@pytest.mark.slow
def test_the_v012_rehearsal_passes(capsys):
    spec = importlib.util.spec_from_file_location("rehearsal_v012", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    code = mod.main(["--synthetic", "--skip-td"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "FAIL" not in out
