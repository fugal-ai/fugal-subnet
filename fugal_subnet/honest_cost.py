"""Protocol v5.1: what a failed call cost while it ran (INVARIANTS.md, "v5.1: a failed
call is priced at the tokens it could have produced while it ran").

Under v5 a call that failed, and above all one cut at the call deadline, counts as 0
tokens at $0, and every token mean, every pick cost and every vote's cost drops it. A
model that sometimes answers at great length is then priced as if it never did: the
published v5 reveals show xiaomi/mimo-v2.6-flash failing on 7.7% of its exploration
calls (45 of 588), against 0% for google/gemini-3.8-flash@low, while an unbounded run
of the same model reached its 131,072-token limit after 39 minutes on median
(~37 tokens/s). The provider bills what it generated before the cut.

From the v5.1 block a failed call is priced at the tokens it could have produced in
the time it ran: its attested wall time (QuestionResult.latency_ms) at
RAN_RATE_TOKENS_PER_S, no more than the entry's answer limit on the epoch's menu,
with its prompt at the entry's mean prompt tokens. A call refused at once (a
provider's 429 after a second) so costs about nothing, and a call cut at the
600 s deadline about 24,000 completion tokens. The rate is a floor of the measured
output rates of the entries that run long (mimo-v2.6-flash 37, mimo-v2.6-pro 49,
glm-5.3-flash@high 54 tokens/s on median over calls of more than 500 tokens), so the
estimate never prices a cut call above what it produced, and a faster model's cut is
under- rather than over-counted.

There is no answer cap: an entry's answer limit is its hosts' own (menu_rules.
answer_limit), and the call deadline the task's. Pure; integers only."""
from __future__ import annotations

# Completion tokens a running call is taken to produce per second of its
# attested wall time (a floor of the long-running entries' measured rates).
RAN_RATE_TOKENS_PER_S = 40

NANO = 10 ** 9
PICO = 10 ** 12


def ran_tokens(max_tokens: int, mean_in_milli: int, latency_ms: int) -> tuple[int, int]:
    """(prompt, completion) tokens a failed call of an entry is counted at: its mean
    prompt tokens (`mean_in_milli`, the menu's milli-tokens, rounded half up) and
    RAN_RATE_TOKENS_PER_S over its wall time, at most `max_tokens`."""
    for name, v in (("max_tokens", max_tokens), ("mean_in", mean_in_milli),
                    ("latency_ms", latency_ms)):
        if type(v) is not int or v < 0:
            raise ValueError(f"{name} must be a non-negative int, got {v!r}")
    return (mean_in_milli + 500) // 1000, min(max_tokens,
                                              RAN_RATE_TOKENS_PER_S * latency_ms // 1000)


def ran_cost_nd(price_in: int, price_out: int, prompt: int, completion: int) -> int:
    """The menu price (picodollars per token) of those tokens, in nanodollars, floored:
    v5.1's vote price (v5_epoch._cost_nd) for a call that has no meter."""
    return max(0, (int(prompt) * int(price_in) + int(completion) * int(price_out)) * NANO // PICO)
