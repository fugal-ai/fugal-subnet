"""Head format 2's trial and its place in the head book (v0.12.0; seat_v5.SeatRules,
v5_epoch.HeadFacts / Served). For HEAD_V2_TRIAL_EPOCHS epochs from protocol
v5.1.1's block a format-2 head is examined and its comparisons published, but it
cannot hold, take, fill or upgrade the seat; linear heads are unaffected. The
book records the format (a sixth reveal field, only for a format-2 head), so a
node rebuilding from reveals reads it. On the synthetic seat world."""
from __future__ import annotations

import dataclasses

from fugal_subnet import head_v2, seat_v5, v5_epoch, v5_rules
from fugal_subnet.attacks.seat_v5_world import Head, World

S = seat_v5.SeatStateV5
BPE = v5_rules.BLOCKS_PER_EPOCH
V51_BLOCK, V511_BLOCK = 50 * BPE, 90 * BPE


def _reasons(d, head):
    return d.evidence["heads"][head.hash]["reasons"]


def test_rules_carry_the_trial_only_inside_its_window(monkeypatch):
    monkeypatch.setattr(head_v2, "TRIAL_EPOCHS", 40)   # the mechanism; v0.12.0 ships 0
    assert seat_v5.rules_for(89, V51_BLOCK, V511_BLOCK) is seat_v5.RULES_V5_1
    r = seat_v5.rules_for(90, V51_BLOCK, V511_BLOCK)
    assert r.v51 and r.site and r.v2_trial_until == 90 + head_v2.TRIAL_EPOCHS
    # after the trial: v5.1's rules with the site evidence (from the same block)
    assert seat_v5.rules_for(90 + head_v2.TRIAL_EPOCHS, V51_BLOCK, V511_BLOCK) == \
        dataclasses.replace(seat_v5.RULES_V5_1, site=True)
    assert seat_v5.rules_for(200, V51_BLOCK, None) is seat_v5.RULES_V5_1


def test_a_format_2_head_on_trial_cannot_fill_or_take_and_is_still_examined():
    trial = dataclasses.replace(seat_v5.RULES_V5_1, v2_trial_until=130)
    w = World()
    m = w.add(Head("mlp", "ck-m", 10, 0.93, v2=True))
    d = w.decide(S(), rules=trial)
    assert d.holder is None and d.event == "empty"
    assert "vs_baseline" in w.decide(S(), rules=trial).evidence["heads"][m.hash]
    assert any("on trial until epoch 130" in r for r in _reasons(d, m))
    # a linear holder is not taken by it either, and is paid as before
    h = w.add(Head("lin", "ck-h", 5, 0.86))
    d = w.decide(S(h.hash, 90, ()), rules=trial)
    assert d.holder == h.hash and "vs_holder" in d.evidence["heads"][m.hash]
    # after the trial the same evidence takes the seat
    d = w.decide(S(h.hash, 90, ()), rules=seat_v5.RULES_V5_1)
    assert d.event == "take" and d.holder == m.hash


def test_the_shipped_trial_is_zero_so_no_epoch_is_on_trial():
    assert head_v2.TRIAL_EPOCHS == 0
    assert not any(head_v2.trial(e, V511_BLOCK) for e in range(85, 200))
    assert seat_v5.rules_for(90, V51_BLOCK, V511_BLOCK).v2_trial_until is None


def test_linear_heads_are_unaffected_by_the_trial():
    trial = dataclasses.replace(seat_v5.RULES_V5_1, v2_trial_until=130)
    w = World()
    h = w.add(Head("holder", "ck-h", 10, 0.80))
    c = w.add(Head("challenger", "ck-c", 50, 0.93))
    a = w.decide(S(h.hash, 90, ()), rules=trial)
    b = w.decide(S(h.hash, 90, ()), rules=seat_v5.RULES_V5_1)
    assert a.holder == b.holder == c.hash and a.evidence == b.evidence


def test_a_format_2_update_of_the_holder_waits_for_the_trial():
    trial = dataclasses.replace(seat_v5.RULES_V5_1, v2_trial_until=130)
    w = World()
    h = w.add(Head("v1", "ck-h", 10, 0.85))
    u = w.add(Head("v2", "ck-h", 40, 0.88, questions=0, v2=True))
    d = w.decide(S(h.hash, 90, ()), rules=trial)
    assert d.holder == h.hash and any("upgrade refused" in r for r in _reasons(d, u))
    d = w.decide(S(h.hash, 90, ()), rules=seat_v5.RULES_V5_1)
    assert d.event == "upgrade" and d.holder == u.hash


def test_the_book_records_the_format_and_a_linear_row_is_unchanged():
    tie = "a" * 64
    lin = v5_epoch.HeadFacts("h1", "ck", "hk", 10, 5, tie)
    mlp = v5_epoch.HeadFacts("h2", "ck", "hk", 11, 5, tie, v2=True)
    assert lin.to_reveal() == ["ck", "hk", 10, 5, tie]
    assert mlp.to_reveal() == ["ck", "hk", 11, 5, tie, 2]
    back = v5_epoch.heads_from_reveal({"h1": lin.to_reveal(), "h2": mlp.to_reveal()})
    assert back == {"h1": lin, "h2": mlp}
    for bad in (["ck", "hk", 11, 5, tie, 1], ["ck", "hk", 11, 5, tie, True]):
        try:
            v5_epoch.heads_from_reveal({"h": bad})
        except ValueError:
            continue
        raise AssertionError(f"{bad} accepted")


def test_observe_and_contenders_carry_the_format():
    served = [v5_epoch.Served("h2", 1, "hk", "ck", 11, v2=True),
              v5_epoch.Served("h1", 2, "hk1", "ck1", 10)]
    book = v5_epoch.observe({}, served, 95, tie_of=lambda h, k, b: "b" * 64)
    assert book["h2"].v2 and not book["h1"].v2
    again = v5_epoch.observe(book, [v5_epoch.Served("h2", 1, "hk", "ck", 11)], 96,
                             tie_of=lambda h, k, b: "b" * 64)
    assert again["h2"].v2                             # once format 2, always (bytes are fixed)
    cs = {c.head: c for c in v5_epoch.contenders(again, [], 96)}
    assert cs["h2"].v2 and not cs["h1"].v2
