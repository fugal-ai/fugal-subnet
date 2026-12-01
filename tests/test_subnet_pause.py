"""The subnet pause (config.SUBNET_PAUSED, neurons/validator._run_paused)."""
from types import SimpleNamespace

import neurons.validator as v
from fugal_subnet import config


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
    # The session fixture (conftest) turns the pause off for the other tests;
    # the released value is the one in the source.
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(config))
    values = [n.value.value for n in tree.body if isinstance(n, ast.Assign)
              and any(getattr(t, "id", "") == "SUBNET_PAUSED" for t in n.targets)]
    assert values == [True]


def test_paused_validator_burns_everything(monkeypatch):
    sent = []
    monkeypatch.setattr(v, "resolve_burn_uid", lambda st, n, b, mg, live: 0)
    monkeypatch.setattr(v, "set_weights_with_retry",
                        lambda st, w, n, uid, uids, weights, deadline_block: (
                            sent.append((uid, uids, weights, deadline_block)) or (True, "ok")))
    v._run_paused(_Chain(360 * 10 + 7), _wallet(), 70, None, True, 360, once=True)
    assert sent == [(2, [0], [1.0], 360 * 11 - 5)]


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
    v._run_paused(_Chain(100), _wallet(), 70, None, True, 360, once=True)
    assert calls == [[0]]


# v0.11.0: the pause holds until protocol v5.1's block.
def test_resume_pending_until_the_v51_block():
    paused = SimpleNamespace(SUBNET_PAUSED=True)
    assert v._resume_pending(paused, 3600, 3240) is True       # before the block: burn
    assert v._resume_pending(paused, 3600, 3600) is False      # the block's epoch pays
    assert v._resume_pending(paused, 3600, 3960) is False
    assert v._resume_pending(paused, None, 3960) is True       # no block: still paused


def test_resume_pending_never_when_not_paused():
    assert v._resume_pending(SimpleNamespace(SUBNET_PAUSED=False), 3600, 0) is False
    assert v._resume_pending(SimpleNamespace(), None, 0) is False


def test_a_set_v51_block_runs_the_full_loop_not_the_burn_only_loop():
    # The gate in main(): the burn-only loop runs only when no v5.1 block is set.
    import inspect
    src = inspect.getsource(v)
    assert 'getattr(_cfg, "SUBNET_PAUSED", False) and v51_block is None and not check' in src
    assert "if _resume_pending(_cfg, v51_block, boundary_block):" in src
