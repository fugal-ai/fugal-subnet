"""Protocol v5.1's switch (fugal_subnet/v5_rules.py, config.v5_1_block)."""
import pytest

from fugal_subnet import config, v5_rules


def test_off_until_a_block_is_given():
    assert v5_rules.first_epoch(None) is None
    assert not v5_rules.active(10**9, None)


def test_first_epoch_is_the_boundary_epoch():
    bpe = v5_rules.BLOCKS_PER_EPOCH
    b = 26750 * bpe
    assert v5_rules.first_epoch(b) == 26750
    assert not v5_rules.active(26749, b)
    assert v5_rules.active(26750, b)
    assert v5_rules.active(26751, b)


@pytest.mark.parametrize("bad", [1, -360, "9630000", 9630000.0])
def test_a_block_that_is_not_a_boundary_int_is_refused(bad):
    with pytest.raises(ValueError):
        v5_rules.first_epoch(bad)


def test_finney_compiles_the_v5_1_block_and_the_variable_may_not_move_it(monkeypatch):
    assert config.FINNEY_V5_1_BLOCK == 9_642_240          # v0.12.0's one switch
    assert config.v5_1_block(config.FINNEY_GENESIS_HASH) == 9_642_240
    monkeypatch.setattr(config, "V5_1_BLOCK_ENV", 360)
    with pytest.raises(ValueError):
        config.v5_1_block(config.FINNEY_GENESIS_HASH)
    assert config.v5_1_block("0x" + "ab" * 32) == 360


def test_a_malformed_variable_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(config, "V5_1_BLOCK_MALFORMED", "soon")
    with pytest.raises(ValueError, match="FUGAL_V5_1_BLOCK"):
        config.v5_1_block("0x" + "ab" * 32)


# v0.11.1: protocol v5.1.1's block (dense coverage, request updates, host tiers).
def test_finney_compiles_the_v5_1_1_block_and_the_variable_may_not_move_it(monkeypatch):
    assert config.FINNEY_V5_1_1_BLOCK == config.FINNEY_V5_1_BLOCK == 9_642_240
    assert config.v5_1_1_block(config.FINNEY_GENESIS_HASH) == 9_642_240
    monkeypatch.setattr(config, "V5_1_1_BLOCK_ENV", 720)
    with pytest.raises(ValueError):
        config.v5_1_1_block(config.FINNEY_GENESIS_HASH)
    assert config.v5_1_1_block("0x" + "ab" * 32) == 720


def test_a_malformed_v5_1_1_variable_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(config, "V5_1_1_BLOCK_MALFORMED", "soon")
    with pytest.raises(ValueError, match="FUGAL_V5_1_1_BLOCK"):
        config.v5_1_1_block("0x" + "ab" * 32)


def test_the_v5_1_1_gates_follow_their_own_block_not_v5_1s():
    from fugal_subnet import dense_coverage
    from fugal_subnet import menu_rules as mr

    bpe = v5_rules.BLOCKS_PER_EPOCH
    # v5.1 at epoch 100, v5.1.1 at epoch 200: between them every v0.11.1 rule is off.
    for epoch in (100, 150, 199):
        assert v5_rules.active(epoch, 100 * bpe)
        assert not dense_coverage.active(epoch, 200 * bpe)
        assert not mr.repin_active(epoch, 200 * bpe)
        assert not mr.tier_active(epoch, 200 * bpe)
    assert dense_coverage.active(200, 200 * bpe)
    assert mr.repin_active(200, 200 * bpe) and mr.tier_active(200, 200 * bpe)
    # unset: off for good
    assert not dense_coverage.active(10**6, None)
    from fugal_subnet import menu_state as ms
    assert mr.menu_params_v51(ms.READER_PARAMS, None) is ms.READER_PARAMS


def test_the_validator_refuses_a_v5_1_1_block_before_v5_1s():
    """v0.12.0 ships v5.1 and v5.1.1 as one switch: equal blocks are allowed, earlier is refused."""
    import inspect

    import neurons.validator as v
    src = inspect.getsource(v)
    assert "if v511_block < v51_block:" in src
    assert "v511_block = (v511_fn(genesis) if callable(v511_fn) and v51_block is not None" in src


# v0.13.0: protocol v5.2's block (the timeout rule, the bar and its pay, the re-seed,
# the rule prices, the reworded pool). v0.13.0 compiles it, strictly after v5.1.1's.
V52_FINNEY = 9_653_400                  # epoch e00026815 on finney (360 blocks an epoch)


def test_finney_compiles_the_v5_2_block_and_the_variable_may_not_move_it(monkeypatch):
    assert config.FINNEY_V5_2_BLOCK == V52_FINNEY
    assert config.v5_2_block(config.FINNEY_GENESIS_HASH) == V52_FINNEY
    # an epoch boundary on finney, after v5.1.1's, and R + 1 is no menu refresh epoch
    from fugal_subnet import menu_state
    assert V52_FINNEY % 360 == 0 and V52_FINNEY // 360 == 26815
    assert V52_FINNEY > config.FINNEY_V5_1_1_BLOCK
    assert (V52_FINNEY // 360 + 1) % menu_state.MENU_REFRESH_EPOCHS != 0
    monkeypatch.setattr(config, "V5_2_BLOCK_ENV", 720)
    with pytest.raises(ValueError, match="FUGAL_V5_2_BLOCK"):
        config.v5_2_block(config.FINNEY_GENESIS_HASH)
    assert config.v5_2_block("0x" + "ab" * 32) == 720


def test_a_malformed_v5_2_variable_is_refused_by_name(monkeypatch):
    monkeypatch.setattr(config, "V5_2_BLOCK_MALFORMED", "soon")
    with pytest.raises(ValueError, match="FUGAL_V5_2_BLOCK"):
        config.v5_2_block("0x" + "ab" * 32)


def test_the_v5_2_variable_sets_the_block_on_another_chain():
    """FUGAL_V5_2_BLOCK, read at import as every block variable is: another chain
    takes it, finney refuses it (its block is the release's), garbage is refused."""
    import subprocess
    import sys

    code = ("from fugal_subnet import config as c, v5_rules as r\n"
            "b = c.v5_2_block('0x' + 'ab' * 32)\n"
            "print(b, r.first_epoch(b, name='v5.2'))\n"
            "try:\n    c.v5_2_block(c.FINNEY_GENESIS_HASH)\nexcept ValueError:\n"
            "    print('finney refuses')\n")
    import os
    bpe = v5_rules.BLOCKS_PER_EPOCH
    env = {**os.environ, "FUGAL_V5_2_BLOCK": str(7 * bpe)}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, check=True).stdout.split("\n")
    assert out[0] == f"{7 * bpe} 7" and out[1] == "finney refuses"
    env["FUGAL_V5_2_BLOCK"] = "soon"
    bad = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert bad.returncode != 0 and "FUGAL_V5_2_BLOCK='soon'" in bad.stderr


def test_v5_2_reuses_the_switch_functions_and_names_itself_in_a_refusal():
    bpe = v5_rules.BLOCKS_PER_EPOCH
    assert v5_rules.first_epoch(300 * bpe, name="v5.2") == 300
    assert not v5_rules.active(299, 300 * bpe, name="v5.2")
    assert v5_rules.active(300, 300 * bpe, name="v5.2")
    assert not v5_rules.active(10**9, None, name="v5.2")
    with pytest.raises(ValueError, match="the v5.2 block"):
        v5_rules.first_epoch(300 * bpe + 1, name="v5.2")
    with pytest.raises(ValueError, match="the v5.1 block"):     # the default wording is v5.1's
        v5_rules.first_epoch(300 * bpe + 1)


def test_the_v5_2_block_is_registered():
    """The v5 section records the compiled block and call_outcome's two constants; the
    v4 section has none of them (test_consensus_v4_frozen holds its hash); an epoch
    before v5.1 still carries no v5 section at all."""
    from fugal_subnet import consensus_v4, consensus_v5, fingerprint

    c = consensus_v5.constants()
    assert c["fugal_subnet.config:FINNEY_V5_2_BLOCK"] == V52_FINNEY
    assert c["fugal_subnet.call_outcome:TIMEOUT_SLACK_MS_V5_2"] == 1000
    assert c["fugal_subnet.call_outcome:PROVISIONAL_CALL_DEADLINE_S_V5_2"] == 300
    assert "FUGAL_V5_2_BLOCK" in config.CONSENSUS_ENV_INPUTS_V5
    assert consensus_v5.problems() == [] and consensus_v4.problems() == []
    v4 = consensus_v4.section()["constants"]
    assert not any("V5_2" in k for k in v4)
    assert "v5" not in fingerprint.environment_fingerprint(protocol_version=5)


def test_the_validator_and_miner_resolve_v5_2_only_on_top_of_v5_1_1():
    import inspect

    import neurons.miner as m
    import neurons.validator as v
    src = inspect.getsource(v)
    assert "v52_block = (v52_fn(genesis) if callable(v52_fn) and v511_block is not None" in src
    assert "if v52_block < v511_block:" in src
    assert '"Protocol v5.2 (v0.13.0): from the first epoch whose boundary is at "' in src
    assert m._v5_2_block(config.FINNEY_GENESIS_HASH) == V52_FINNEY  # finney's, compiled


def test_the_miner_compose_carries_the_v5_2_block_once_it_is_set(tmp_path):
    import importlib.util
    import types
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "check_safety_invariants_v52", root / "scripts" / "check_safety_invariants.py")
    chk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chk)
    assert ("FUGAL_V5_2_BLOCK", "FINNEY_V5_2_BLOCK") in chk.MINER_COMPOSE_BLOCKS
    d = tmp_path / "deploy" / "dstack"
    d.mkdir(parents=True)
    (d / "docker-compose.yaml").write_text(
        "services:\n  miner:\n    environment:\n      - FUGAL_V5_1_1_BLOCK=9642240\n"
        "    entrypoint:\n      - python\n      - --network\n      - finney\n")
    errors: list[str] = []
    chk.check_finney_compose_carries_compiled_blocks(
        errors, root=tmp_path, cfg=types.SimpleNamespace(FINNEY_V5_2_BLOCK=None))
    assert errors == []                                      # unset: not required
    chk.check_finney_compose_carries_compiled_blocks(
        errors, root=tmp_path, cfg=types.SimpleNamespace(FINNEY_V5_2_BLOCK=9680040))
    assert len(errors) == 1 and "FUGAL_V5_2_BLOCK=(unset)" in errors[0]
