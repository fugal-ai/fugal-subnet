"""Finney's epoch length is the default on finney (config.finney_epoch_interval).

Until this, FUGAL_EPOCH_INTERVAL defaulted to 3600 s (300 blocks) on every
network, and a finney validator that left it unset ran 300-block epochs against
netuid 70's 360-block tempo: every mechanism-1 ledger was refused as wrong_block
and the whole mechanism-1 share burned. config.py is imported in a fresh process
for each case, since EPOCH_INTERVAL is read once at import.
"""
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import click
import pytest

from fugal_subnet import config
from fugal_subnet.benchmarks.slicer import blocks_per_epoch
from neurons.validator import _check_epoch_length

ROOT = Path(__file__).resolve().parents[1]


def _epoch_interval(**env) -> int:
    clean = {k: v for k, v in os.environ.items()
             if k not in ("FUGAL_EPOCH_INTERVAL", "FUGAL_NETWORK")}
    clean.update(env)
    r = subprocess.run(
        [sys.executable, "-c", "from fugal_subnet import config; print(config.EPOCH_INTERVAL)"],
        env=clean, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return int(r.stdout.strip().splitlines()[-1])


def test_finney_by_name_defaults_to_finneys_epoch():
    assert _epoch_interval(FUGAL_NETWORK="finney") == 4320
    assert _epoch_interval(FUGAL_NETWORK=" Finney ") == 4320


def test_other_networks_keep_the_old_default():
    assert _epoch_interval() == 3600
    assert _epoch_interval(FUGAL_NETWORK="test") == 3600
    assert _epoch_interval(FUGAL_NETWORK="ws://127.0.0.1:9944") == 3600


def test_an_explicit_value_wins_on_every_network():
    assert _epoch_interval(FUGAL_NETWORK="finney", FUGAL_EPOCH_INTERVAL="3600") == 3600
    assert _epoch_interval(FUGAL_NETWORK="test", FUGAL_EPOCH_INTERVAL="4320") == 4320
    assert _epoch_interval(FUGAL_EPOCH_INTERVAL="120") == 120


def test_finneys_epoch_is_the_one_its_compiled_blocks_and_compose_use():
    bpe = blocks_per_epoch(config.finney_epoch_interval)
    assert bpe == 360
    blocks = {name: getattr(config, name) for name in dir(config)
              if re.fullmatch(r"FINNEY_\w*BLOCK", name) and isinstance(getattr(config, name), int)}
    assert len(blocks) >= 10
    for name, block in blocks.items():
        assert block % bpe == 0, f"{name}={block} is not a {bpe}-block epoch boundary"
    compose = (ROOT / "deploy" / "dstack" / "docker-compose.yaml").read_text(encoding="utf-8")
    assert f"FUGAL_EPOCH_INTERVAL={config.finney_epoch_interval}" in compose


def test_the_startup_line_names_the_epoch_length_and_its_source():
    assert _check_epoch_length(4320, False, True) == "Epoch length: 4320 s = 360 blocks (finney default)"
    assert _check_epoch_length(3600, False, False) == (
        "Epoch length: 3600 s = 300 blocks (default, FUGAL_EPOCH_INTERVAL unset)")
    assert _check_epoch_length(4320, True, True) == (
        "Epoch length: 4320 s = 360 blocks (FUGAL_EPOCH_INTERVAL)")


def test_finney_given_only_on_the_command_line_is_refused_with_the_fix():
    with pytest.raises(click.ClickException, match="FUGAL_EPOCH_INTERVAL=4320"):
        _check_epoch_length(3600, False, True)


def test_an_explicit_wrong_value_on_finney_is_kept_and_logged(caplog):
    with caplog.at_level(logging.ERROR, logger="fugal.validator"):
        line = _check_epoch_length(3600, True, True)
    assert line == "Epoch length: 3600 s = 300 blocks (FUGAL_EPOCH_INTERVAL)"
    assert "every mechanism-1 ledger" in caplog.text
