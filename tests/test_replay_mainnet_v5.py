"""NETWORK, opt-in (FUGAL_TEST_NETWORK=1; ~10 min, downloads the public stored v5 pool and
about 300 public reveals): scripts/replay_mainnet_v5.py reproduces, with this code and the
v5.4 block unset, the published exam draw, remix orders, embeddings and weights of mainnet
epochs on both sides of the v5.3 block (e00026914 to e00026918). e00026916's draw passes
only through the script's documented KNOWN_DIVERGENCES entry, whose evidence it rechecks."""
import importlib.util
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "replay_mainnet_v5.py"


@pytest.mark.slow
@pytest.mark.skipif(os.getenv("FUGAL_TEST_NETWORK") != "1", reason="network: opt in")
@pytest.mark.parametrize("first, last", [(26914, 26918)])
def test_mainnet_epochs_replay(capsys, tmp_path, first, last):
    spec = importlib.util.spec_from_file_location("replay_mainnet_v5", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    code = mod.main([str(first), str(last), "--pool-file",
                     os.getenv("FUGAL_POOL_FILE_V5") or str(tmp_path / "pool_v5.json.gz")])
    out = capsys.readouterr().out
    assert code == 0, out
