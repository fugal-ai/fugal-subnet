"""v0.13.0, operational: a follower that missed epoch E - 1 waits for the root's reveal
of it and rebuilds before scoring E (validator._v5_catch_up), refuses at once a score it
cannot make (_v5_refuse_stale), and a failed router epoch still steps mechanism 1 for the
epoch the chain is in (_inference_after_failure)."""
import pytest

from neurons import validator


class _Node:
    def __init__(self, through, root=False):
        self.through, self.root = through, root

    def stale(self, epoch, first_epoch):
        return int(epoch) - 1 >= first_epoch and (self.through is None
                                                    or self.through < int(epoch) - 1)


def _run(monkeypatch, node, *, arrives_at_poll, blocks):
    polls, slept = [], []

    def resync(n, *, epoch_index, **_kw):
        if len(polls) >= arrives_at_poll:
            n.through = epoch_index - 1
            return True
        return False
    monkeypatch.setattr(validator, "_v5_resync", resync)
    it = iter(blocks)
    got = validator._v5_catch_up(
        node, epoch_index=100, first_epoch=50, reference_dir="ref", v51_block=1,
        sync=lambda: polls.append(1), current_block=lambda: next(it), until_block=270,
        sleep=slept.append, poll_s=30.0)
    return got, len(polls), slept


def test_a_follower_in_step_or_the_root_does_not_wait(monkeypatch):
    assert _run(monkeypatch, _Node(99), arrives_at_poll=0, blocks=[0])[0] is None
    assert _run(monkeypatch, _Node(97, root=True), arrives_at_poll=0, blocks=[0])[0] is None


def test_a_follower_that_missed_an_epoch_waits_for_the_reveal_and_rebuilds(monkeypatch):
    node = _Node(98)
    got, polls, slept = _run(monkeypatch, node, arrives_at_poll=3,
                             blocks=[200, 210, 220, 230])
    assert got is True and polls == 3 and slept == [30.0, 30.0] and node.through == 99


def test_the_wait_ends_at_its_block_and_the_follower_proceeds(monkeypatch):
    node = _Node(98)
    got, polls, _slept = _run(monkeypatch, node, arrives_at_poll=99,
                              blocks=[250, 260, 270, 280])
    assert got is False and polls == 3 and node.through == 98


def test_the_budget_leaves_time_before_the_weights_deadline():
    until = validator._v5_catch_up_until(360 * 100, 360)
    assert until - 360 * 100 == 270                                # after collection (+180)
    assert validator._weights_deadline(100, 360) - until == 85      # ~17 min to score and set


def test_a_still_stale_follower_is_refused_before_scoring_only_with_the_remix():
    with pytest.raises(validator.V5EmbeddingsMissing, match="did not run epoch 99"):
        validator._v5_refuse_stale(_Node(98), epoch_index=100, first_epoch=50, remix=True)
    validator._v5_refuse_stale(_Node(98), epoch_index=100, first_epoch=50, remix=False)
    validator._v5_refuse_stale(_Node(99), epoch_index=100, first_epoch=50, remix=True)
    validator._v5_refuse_stale(_Node(98, root=True), epoch_index=100, first_epoch=50, remix=True)


class _Sub:
    def __init__(self, block):
        self.block = block

    def get_current_block(self):
        if self.block is None:
            raise RuntimeError("no chain")
        return self.block


def test_mechanism_1_after_a_failure_steps_the_epoch_the_chain_is_in():
    failed = (100, 36000)
    # failed before its deadline: that epoch
    assert validator._inference_after_failure(True, failed, _Sub(36000 + 300), 360) == failed
    # failed after it (the next boundary passed): the current epoch
    assert validator._inference_after_failure(True, failed, _Sub(36000 + 400), 360) == \
        (101, 36360)
    # a chain read that fails keeps the failed epoch; nothing failed, nothing changes
    assert validator._inference_after_failure(True, failed, _Sub(None), 360) == failed
    assert validator._inference_after_failure(False, failed, _Sub(36000 + 400), 360) == failed
    assert validator._inference_after_failure(True, None, _Sub(1), 360) is None
    # once per epoch on the failure path, keyed by the epoch it is for
    target = validator._inference_after_failure(True, failed, _Sub(36000 + 400), 360)
    assert validator._inference_due_after_failure(True, target, 100)
    assert not validator._inference_due_after_failure(True, target, 101)
