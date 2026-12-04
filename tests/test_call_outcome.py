"""v5.2: a failed call counts against the model only when it timed out."""
import pytest

from fugal_subnet import call_outcome as co
from fugal_subnet import config
from fugal_subnet.tee import harness


def test_the_deadlines_mirror_the_harness():
    assert co.PROVISIONAL_CALL_DEADLINE_S_V5_2 == harness.PROVISIONAL_CALL_DEADLINE_S
    assert co.deadline_ms(False) == 1000 * int(config.EXAM_CALL_DEADLINE_S_V5) == 600_000
    assert co.deadline_ms(True) == 300_000


@pytest.mark.parametrize("latency_ms, provisional, expected", [
    (70, False, False),          # refused at once
    (1_300, False, False),       # one round trip and a reconnect
    (45_000, False, False),      # three attempts with the longest waits
    (598_999, False, False),     # just under the slack
    (599_000, False, True),      # within the slack of 600 s
    (600_004, False, True),      # the usual timeout
    (299_000, True, True),       # a provisional attempt at its 300 s deadline
    (298_999, True, False),
    (300_500, False, False),     # 300 s is not a full entry's deadline
])
def test_only_a_call_that_ran_to_its_deadline_timed_out(latency_ms, provisional, expected):
    assert co.timed_out(failed=True, not_started=False, latency_ms=latency_ms,
                        provisional=provisional) is expected


def test_an_answered_call_a_call_not_made_and_a_call_without_a_wall_time_did_not_time_out():
    assert not co.timed_out(failed=False, not_started=False, latency_ms=700_000, provisional=False)
    assert not co.timed_out(failed=True, not_started=True, latency_ms=0, provisional=False)
    assert not co.timed_out(failed=True, not_started=None, latency_ms=None, provisional=False)


@pytest.mark.parametrize("bad", [-1, 1.5, "600000", True])
def test_a_wall_time_that_is_not_a_non_negative_int_is_refused(bad):
    with pytest.raises(ValueError):
        co.timed_out(failed=True, not_started=False, latency_ms=bad, provisional=False)


def test_every_v5_task_profile_holds_a_call_to_the_deadline_the_timeout_rule_reads():
    """Risk R6 (v0.13.0 wiring): the TD holds each call to its epoch's task profile's
    deadline_s (td_v5.V5Session.epoch_inputs -> call_deadline_s; the harness's
    `_call_all_v4`), while call_outcome reads config.EXAM_CALL_DEADLINE_S_V5 and its own
    provisional deadline. A profile with another deadline would make every timeout read
    as a refusal (or the reverse) without any other test noticing."""
    from fugal_subnet import task_profile, v5_rules

    for pid, profile in sorted(task_profile.PROFILES.items()):
        assert 1000 * int(profile.deadline_s) == co.deadline_ms(False), pid
        # the harness's per-attempt deadline of a provisional entry under v5:
        # min(PROVISIONAL_CALL_DEADLINE_S, the profile's), harness.py `_call_all_v4`
        held = min(harness.PROVISIONAL_CALL_DEADLINE_S, int(profile.deadline_s))
        assert 1000 * held == co.deadline_ms(True), pid
    # and the profile each era's epochs get is one of them
    bpe = v5_rules.BLOCKS_PER_EPOCH
    v51, v52 = 100 * bpe, 200 * bpe
    for e in (50, 150, 250):
        assert task_profile.profile_for(e, v51, v52).id in task_profile.PROFILES
    assert task_profile.profile_for(250, v51, v52).id == "arena-v5.2"
