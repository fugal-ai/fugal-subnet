"""Protocol v5.2: what a failed call says about the model.

A failed call is one with no reply to grade (QuestionResult.failed). From the
v5.2 block it is read in one of two ways:

    timed out   the call ran to its deadline. The model did not answer in the
                time every model is given, so it counts against the model.
    not timed   it was refused, errored or was never made. That measures the
    out         caller's account, the network or a provider's gate, not the
                model, so it is not a vote on the model.

The classification uses only what a proof already attests: `failed`,
`not_started` and `latency_ms` (the harness's wall time for the call,
QuestionResult.hash_payload). A call that runs to the deadline has a wall
time at or just above it; a refusal returns in about a second, and the
proxy's retries stop long before the deadline (tee/runtime.py). The two
deadlines mirror the harness (tee/harness.py): the exam's call deadline for a
full entry, and the provisional call deadline, per attempt, for an entry that
is provisional on the epoch's menu.

Pure; integers only. No clock and no environment read.
"""
from __future__ import annotations

from fugal_subnet import config

# A call counts as timed out from this many milliseconds before its deadline
# (timer jitter and rounding; the harness clock starts before the proxy's).
TIMEOUT_SLACK_MS_V5_2 = 1000

# The deadline of a provisional entry's call, per attempt, in seconds. It
# mirrors tee.harness.PROVISIONAL_CALL_DEADLINE_S (a test holds them equal);
# it is repeated here so the scoring path does not import the harness.
PROVISIONAL_CALL_DEADLINE_S_V5_2 = 300


def deadline_ms(provisional: bool) -> int:
    """The deadline, in milliseconds, of one call: the exam's for a full
    entry, the provisional one (per attempt) for a provisional entry."""
    seconds = (PROVISIONAL_CALL_DEADLINE_S_V5_2 if provisional
               else int(config.EXAM_CALL_DEADLINE_S_V5))
    return 1000 * int(seconds)


def timed_out(*, failed, not_started, latency_ms, provisional: bool) -> bool:
    """Whether a call failed by running to its deadline. A call that did not
    fail, was never started, or carries no wall time did not time out."""
    if not failed or not_started:
        return False
    if latency_ms is None:
        return False
    if type(latency_ms) is not int or latency_ms < 0:
        raise ValueError(f"latency_ms must be a non-negative int or None, got {latency_ms!r}")
    return latency_ms >= deadline_ms(bool(provisional)) - TIMEOUT_SLACK_MS_V5_2
