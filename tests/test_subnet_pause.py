"""The subnet pause (config.SUBNET_PAUSED, neurons/validator._run_paused)."""
from types import SimpleNamespace

import neurons.validator as v
from fugal_subnet import config, inference


class _Chain:
    def __init__(self, block):
        self.block = block

    def get_current_block(self):
        return self.block

    def metagraph(self, netuid):
        return SimpleNamespace(hotkeys=["owner", "x", "me"])


def _wallet():
    return SimpleNamespace(hotkey=SimpleNamespace(ss58_address="me"))


def test_this_release_pauses_the_subnet():
    assert config.SUBNET_PAUSED is True


def test_paused_validator_burns_both_mechanisms(monkeypatch):
    sent, steps = [], []
    monkeypatch.setattr(v, "resolve_burn_uid", lambda st, n, b, mg, live: 0)
    monkeypatch.setattr(v, "set_weights_with_retry",
                        lambda st, w, n, uid, uids, weights, deadline_block: (
                            sent.append((uid, uids, weights, deadline_block)) or (True, "ok")))

    def step(*a, **kw):
        steps.append(kw)
        return inference.Outcome("set")

    monkeypatch.setattr(inference, "epoch_step", step)
    v._run_paused(_Chain(360 * 10 + 7), _wallet(), 70, None, True, 360, once=True)
    assert sent == [(2, [0], [1.0], 360 * 11 - 5)]
    assert len(steps) == 1
    assert steps[0]["scorer"] is inference.burn_everything
    assert steps[0]["enabled"] is True
    assert steps[0]["resolve_burn_uid"]() == 0


def test_paused_validator_never_raises(monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("chain down")

    monkeypatch.setattr(v, "resolve_burn_uid", boom)
    v._run_paused(_Chain(100), _wallet(), 70, None, True, 360, once=True)


def test_paused_validator_does_not_pay_after_a_failed_burn(monkeypatch):
    calls = []
    monkeypatch.setattr(v, "resolve_burn_uid", lambda *a: 0)
    monkeypatch.setattr(v, "set_weights_with_retry",
                        lambda *a, **kw: calls.append(a[4]) or (False, "rate limit"))
    monkeypatch.setattr(inference, "epoch_step", lambda *a, **kw: inference.Outcome("failed"))
    v._run_paused(_Chain(100), _wallet(), 70, None, True, 360, once=True)
    assert calls == [[0]]
