"""v0.12.6: the step keeps an entry that some coldkey still answers
(menu_state.health_held, from menu_rules.HEALTH_HOLD_FIRST_EPOCH).

Before the gate the step is what it was, byte for byte. From it, an entry
that `health_retires` gives as failing stays on the menu while at least one
eligible coldkey answers it (at least RETIRE_MIN_CALLS calls of the window
answered, at most RETIRE_FAIL_RATE_BP failed); an entry every eligible
coldkey fails still retires, and "gone" is unchanged.

The rule is the root's step's only: no reader of a published menu (the
follower's `menu_for_epoch`, the miner's TD `epoch_menu`, the root's own
publisher) recomputes the step, so a menu that keeps such an entry and one
that retires it both follow the previous menu. A follower's audit recomputes
the step and reports a difference (advisory; it runs the root's menu).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging

import pytest

from fugal_subnet import menu_inputs as mi
from fugal_subnet import menu_publish as mp
from fugal_subnet import menu_rules as mr
from fugal_subnet import menu_state as ms
from fugal_subnet import reveal_sync, v5_rules
from fugal_subnet.benchmarks.slicer import epoch_id_for_block
from fugal_subnet.tee import td_v4
from tests import menu_fixtures as fx
from tests.signed_list_fixtures import Signer

TWO, HIGH = "lab-b/model-two", "lab-a/model-one@high"
FILLER = "lab-d/filler-0"
V51_BLOCK = v5_rules.BLOCKS_PER_EPOCH     # v5.1.1 from epoch 1
# The compiled minimum and cadence, on the fixtures' mix.
STEP = dataclasses.replace(fx.PARAMS, refresh_epochs=ms.MENU_REFRESH_EPOCHS,
                           min_entries=ms.MENU_MIN_ENTRIES)
K, NEW = 100, 102                      # the scored epoch, and the menu epoch its step writes
HOLD = mr.health_hold_params(STEP, NEW)
BEFORE = mr.health_hold_params(STEP, NEW + 1)
# The live shape: five eligible coldkeys, three of them failing every call,
# two answering every call, in a field of seven.
LIVE = ms.HealthStat(TWO, 1, eligible=5, failing=3, field=7, answering=2)


def prev_menu() -> ms.MenuState:
    """Eleven full entries: two health retirements a step fit above the
    compiled minimum of eight."""
    return fx.wide_state(fillers=8)


def step(params, *health, state=None) -> ms.StepResult:
    return ms.step_detail(state or prev_menu(), fx.inputs(epoch=K, health=tuple(health)), params)


def reader_verdicts(prev: ms.MenuState, nxt: ms.MenuState) -> list:
    """The menu every non-root reader takes for the epoch when the root
    commits `nxt`: the validator's reader (compiled and v5.1.1-gated
    parameters) and the miner's TD."""
    raw = ms.canonical_json(nxt)
    h = hashlib.sha256(raw).hexdigest()
    out = []
    for params in (None, ms.READER_PARAMS, mr.menu_params_v51(ms.READER_PARAMS, V51_BLOCK)):
        out.append(ms.menu_for_epoch(prev, h, raw, allowlist=fx.ALLOW, params=params))
        out.append(td_v4.epoch_menu(nxt.epoch, previous=prev, committed_hash=h, published=raw,
                                    allowlist=fx.ALLOW, params=params))
    return out


# --- the rule --------------------------------------------------------------------------


def test_the_live_shape_is_held_from_the_gate_and_retired_before_it():
    held = step(HOLD, LIVE)
    assert TWO in held.state.ids()
    assert ("retire_waits", TWO, ms.REASON_FAILING) in [
        (e.kind, e.subject, e.detail) for e in held.events]
    assert held.state == ms.carry(prev_menu())                 # nothing else changed
    for params in (STEP, BEFORE):
        out = step(params, LIVE)
        assert TWO not in out.state.ids()
        assert out.state.retired == (ms.Retired(TWO, NEW, ms.REASON_FAILING,
                                                NEW + ms.PROPOSAL_COOLDOWN_EPOCHS),)


def test_an_entry_every_eligible_coldkey_fails_still_retires():
    for h in (ms.HealthStat(TWO, 1, eligible=5, failing=5, field=7, answering=0),
              ms.HealthStat(TWO, 1, eligible=4, failing=3, field=7, answering=0)):
        out = step(HOLD, h).state
        assert TWO not in out.ids() and out.retired[0].reason == ms.REASON_FAILING


def test_a_coldkey_that_is_not_failing_but_not_answering_holds_nothing():
    # Eligible 5, failing 3: the other two are not failing (their failures
    # fall in fewer than three epochs) and answer too few calls.
    out = step(HOLD, ms.HealthStat(TWO, 1, eligible=5, failing=3, field=7, answering=0)).state
    assert TWO not in out.ids()


def test_gone_is_unchanged_and_wins_over_a_held_failing():
    gone = ms.HealthStat(TWO, 1, unlisted_epochs=ms.RETIRE_GONE_EPOCHS, answering=0)
    both = dataclasses.replace(LIVE, unlisted_epochs=ms.RETIRE_GONE_EPOCHS)
    for h in (gone, both):
        out = step(HOLD, h).state
        assert TWO not in out.ids() and out.retired[0].reason == ms.REASON_GONE
    short = dataclasses.replace(LIVE, unlisted_epochs=ms.RETIRE_GONE_EPOCHS - 1)
    assert TWO in step(HOLD, short).state.ids()


def test_before_the_gate_the_step_is_byte_for_byte_todays():
    cases = [(LIVE,), (dataclasses.replace(LIVE, answering=None),),
             (ms.HealthStat(TWO, 1, eligible=9, failing=5, answering=4),
              ms.HealthStat(FILLER, 1, unlisted_epochs=6, answering=0)),
             (ms.HealthStat(TWO, 1, eligible=4, failing=4, answering=0),)]
    for health in cases:
        today = step(STEP, *health)
        for params in (BEFORE, mr.health_hold_params(STEP, None)):
            got = step(params, *health)
            assert ms.canonical_json(got.state) == ms.canonical_json(today.state)
            assert got.events == today.events
    # A stat with no answering count holds nothing, gate or no gate.
    assert TWO not in step(HOLD, dataclasses.replace(LIVE, answering=None)).state.ids()


def test_the_production_params_open_the_hold_at_the_compiled_epoch():
    p = mr.health_hold_params(mr.menu_params_v51(STEP, V51_BLOCK))
    assert p.health_hold_from == mr.HEALTH_HOLD_FIRST_EPOCH
    assert p.request_updates_from == p.tiers_from == 1          # the v5.1.1 gates are kept
    assert not p.health_hold(mr.HEALTH_HOLD_FIRST_EPOCH - 1) and p.health_hold(
        mr.HEALTH_HOLD_FIRST_EPOCH)
    assert not STEP.health_hold(ms.MAX_INT - 1) and not ms.READER_PARAMS.health_hold(10**9)


def test_answering_counts_that_contradict_themselves_are_refused():
    for bad in (dict(answering=3), dict(answering=-1), dict(answering=True)):
        with pytest.raises(ValueError, match="health"):
            step(HOLD, dataclasses.replace(LIVE, **bad))


# --- the count, from the window ---------------------------------------------------------


def _summary(epoch, per_ck):
    """per_ck: {coldkey: (calls, failed)} to TWO; every coldkey also makes 20
    answered calls to HIGH, so no epoch is an outage."""
    calls = [mi.CallCount(TWO, 1, ck, n, f) for ck, (n, f) in per_ck.items() if n]
    calls += [mi.CallCount(HIGH, 1, ck, 20, 0) for ck in per_ck]
    return mi.EpochSummary(epoch=epoch, votes=(), pairs=(), use=(), calls=tuple(sorted(
        calls, key=lambda c: (c.entry_id, c.rev, c.coldkey))))


def live_window(through=111):
    """Twelve epochs shaped like the live case: three coldkeys fail every
    call to TWO (one a epoch), two answer every call (six each), one makes
    too few calls to be eligible."""
    out = []
    for i, epoch in enumerate(range(through - 11, through + 1)):
        per = {"ck-a": (1, 1), "ck-b": (1, 1), "ck-c": (1, 1),
               "ck-d": (i % 2, 0), "ck-e": ((i + 1) % 2, 0), "ck-f": (int(i < 4), 0)}
        out.append(_summary(epoch, per))
    return out


def health_of(window, state, through=111):
    return {h.entry_id: h for h in mi.health_stats(state, window, through=through)}[TWO]


def test_health_stats_count_the_coldkeys_that_answer():
    state = fx.wide_state(fillers=8, epoch=112)
    h = health_of(live_window(), state)
    assert (h.eligible, h.failing, h.answering, h.field) == (5, 3, 2, 6)
    assert ms.health_retires(h, STEP) == ms.REASON_FAILING
    # Through the whole input path: held from the gate, retired before it.
    inputs = mi.step_inputs(state, dataclasses.replace(state, epoch=111), live_window(), (),
                            epoch=111, nonce=fx.NONCE, lab_list=fx.ALLOW, params=STEP,
                            category_of={})
    assert TWO in ms.step(state, inputs, mr.health_hold_params(STEP, 113)).ids()
    assert TWO not in ms.step(state, inputs, STEP).ids()


@pytest.mark.parametrize("calls, failed, answering", [
    (5, 0, 1),        # five answered
    (4, 0, 0),        # too few calls to be eligible
    (6, 1, 1),        # five answered, 17% failed
    (7, 2, 1),        # five answered, 29% failed
    (8, 3, 0),        # five answered, but 38% failed
    (6, 2, 0),        # four answered
])
def test_a_coldkey_answers_with_enough_calls_answered_and_few_failed(calls, failed, answering):
    state = fx.wide_state(fillers=8, epoch=112)
    window = []
    for i, epoch in enumerate(range(100, 112)):
        per = {"ck-a": (1, 1), "ck-b": (1, 1), "ck-c": (1, 1), "ck-d": (1, 1),
               # ck-x's failures fall in at most two epochs: never failing.
               "ck-x": ((calls // 2, min(failed, 2) if failed else 0) if i == 0 else
                        (calls - calls // 2, max(failed - 2, 0)) if i == 1 else (0, 0))}
        window.append(_summary(epoch, per))
    h = health_of(window, state)
    assert h.answering == answering and h.answering <= h.eligible - h.failing


# --- root only: every reader takes both menus -------------------------------------------------


def test_every_reader_takes_the_held_menu_and_the_retired_one():
    """The same previous menu and inputs; the root steps once with the hold
    and once without it, with a second change in both so that neither is the
    carried menu. The follower's reader (compiled and v5.1.1-gated
    parameters) and the miner's TD take each of them as the epoch's menu."""
    prev = prev_menu()
    health = (LIVE, ms.HealthStat(FILLER, 1, unlisted_epochs=6, answering=0))
    held, retired = step(HOLD, *health).state, step(STEP, *health).state
    assert TWO in held.ids() and TWO not in retired.ids()
    assert FILLER not in held.ids() and FILLER not in retired.ids()
    assert held.serial == retired.serial == prev.serial + 1 and held != retired
    for nxt in (held, retired):
        assert all(got == nxt for got in reader_verdicts(prev, nxt))
    # And with nothing else changing, the held menu is the carried one.
    alone = step(HOLD, LIVE).state
    assert alone == ms.carry(prev) and all(got == alone for got in reader_verdicts(prev, alone))


def test_the_transition_check_never_asks_for_a_health_retirement():
    prev = prev_menu()
    held = step(HOLD, LIVE, ms.HealthStat(FILLER, 1, unlisted_epochs=6)).state
    for params in (ms.READER_PARAMS, mr.menu_params_v51(ms.READER_PARAMS, V51_BLOCK)):
        assert ms.check_transition(prev, held, params) is None
        assert ms.check_caps(held, params) is None


# --- root only: the shipped publish and read path, end to end -------------------------------

NETUID, BUCKET, BPE = 7, "fugal-test-reveals", 10


@pytest.fixture
def world(tmp_path, monkeypatch):
    from tests import test_menu_publish as tmp

    fx.allow_small_menus(monkeypatch)
    s = Signer(tmp_path, "release")
    monkeypatch.setattr(mr, "list_signers", lambda: s.signers_line().encode())
    return tmp, s


def _epoch_inputs(k):
    if k != K:
        return fx.inputs(epoch=k)
    return fx.inputs(epoch=k, health=(LIVE, ms.HealthStat(HIGH.replace("high", "low"), 1,
                                                          unlisted_epochs=6)))


@pytest.mark.parametrize("root_holds", [True, False])
def test_followers_of_either_version_and_the_td_run_the_roots_menu(world, tmp_path, caplog,
                                                                    root_holds):
    """The root publishes through the shipped MenuPublisher (its own reader
    check) and commits; a follower on the old step and one on the new step
    read the commitment at the boundary and run the root's menu; each
    publishes an audit, which differs from the root's only for the follower
    whose step differs (logged, advisory). The TD takes the same menu."""
    tmp, signer = world
    hold = mr.health_hold_params(fx.PARAMS, 0)
    w = tmp.World(tmp_path, signer, step_params=hold if root_holds else fx.PARAMS)
    w.step_params = fx.PARAMS
    old = w.node("follower-old")
    w.step_params = hold
    new = w.node("follower-new")
    fields = {}
    for k in range(K, K + 3):
        w.chain.block = k * BPE
        with caplog.at_level(logging.ERROR):
            fields[k] = {n: w.follower_epoch(node, k, _epoch_inputs(k))
                         for n, node in (("old", old), ("new", new))}
        w.root_epoch(k, _epoch_inputs(k))
    root_menu = w.root.book.held(NEW)
    assert (TWO in root_menu.ids()) is root_holds
    assert "lab-a/model-one@low" not in root_menu.ids()
    for n in ("old", "new"):
        read, out = fields[NEW][n]
        assert read.status == "committed" and read.state == root_menu
        audit = out[mp.REVEAL_AUDIT]
        same = (n == "new") == root_holds
        assert (audit["differences"] == []) is same, (n, audit)
        if not same:
            assert any(d.startswith(f"entries/{TWO}") for d in audit["differences"])
    h = w.chain.read(NEW)
    td = td_v4.epoch_menu(NEW, previous=old.book.held(NEW - 1), committed_hash=h,
                          published=reveal_sync.fetch_menu_bytes(h, bucket=BUCKET, netuid=NETUID,
                                                                 opener=w.store.opener),
                          allowlist=old.lists.get(mr.KIND_MENU_ALLOWLIST,
                                                  old.book.held(NEW - 1).labs))
    assert td == root_menu
    # The step's events are a role field: never in the view validators compare.
    reveal = json.loads((w.epoch_dir / epoch_id_for_block(K) / "reveal.json").read_text())
    if root_holds:
        assert ["retire_waits", TWO, ms.REASON_FAILING] in reveal[mp.REVEAL_EVENTS]
    from fugal_subnet import v2_sync
    assert mp.REVEAL_EVENTS in v2_sync.PER_VALIDATOR_FIELDS


# --- v5.2: an entry leaves only when no coldkey answers it (menu_state.health_retires_v52) ----

V52 = mr.v52_step_params(HOLD, NEW)             # the step writing NEW is under v5.2
V52_LATER = mr.v52_step_params(HOLD, NEW + 1)


def test_v52_keeps_an_entry_one_coldkey_answers_whatever_the_others_fail():
    # Five eligible, all five failing by the old rule's rate test, one of
    # them with five calls answered: kept, with no event.
    h = ms.HealthStat(TWO, 1, eligible=5, failing=5, field=7, answering=0, answered=1)
    out = step(V52, h)
    assert TWO in out.state.ids() and out.state == ms.carry(prev_menu())
    assert not [e for e in out.events if e.subject == TWO]
    # The v0.12.6 rule and today's retire it.
    for params in (STEP, HOLD, V52_LATER):
        assert TWO not in step(params, h).state.ids()


def test_v52_retires_an_entry_nobody_answers_once_two_coldkeys_are_eligible():
    for eligible in (2, 3, 9):
        h = ms.HealthStat(TWO, 1, eligible=eligible, failing=0, field=9, answering=0, answered=0)
        out = step(V52, h).state
        assert TWO not in out.ids()
        assert out.retired == (ms.Retired(TWO, NEW, ms.REASON_FAILING,
                                          NEW + ms.PROPOSAL_COOLDOWN_EPOCHS),)
    # One eligible coldkey retires nothing, and a stat with no count never fails.
    for h in (ms.HealthStat(TWO, 1, eligible=1, failing=1, field=1, answering=0, answered=0),
              ms.HealthStat(TWO, 1, eligible=5, failing=5, field=5, answering=0)):
        assert TWO in step(V52, h).state.ids()


def test_v52_gone_is_unchanged():
    gone = ms.HealthStat(TWO, 1, eligible=5, answered=3, unlisted_epochs=ms.RETIRE_GONE_EPOCHS)
    out = step(V52, gone).state
    assert TWO not in out.ids() and out.retired[0].reason == ms.REASON_GONE
    short = dataclasses.replace(gone, unlisted_epochs=ms.RETIRE_GONE_EPOCHS - 1)
    assert TWO in step(V52, short).state.ids()


def test_v52_retirements_keep_the_bound_and_the_floor():
    # Three entries nobody answers on a menu of eleven: two a step (the bound).
    nobody = [ms.HealthStat(eid, 1, eligible=4, failing=4, answering=0, answered=0)
              for eid in (TWO, FILLER, "lab-d/filler-1")]
    out = step(V52, *nobody)
    assert len(out.state.retired) == 2
    assert [e.kind for e in out.events].count("retire_waits") == 1


def test_v52_unset_is_byte_for_byte_todays():
    assert mr.v52_step_params(HOLD, None) is HOLD and mr.reseed_params(HOLD, None) is HOLD
    cases = [(LIVE,), (dataclasses.replace(LIVE, answered=0),),
             (ms.HealthStat(TWO, 1, eligible=4, failing=4, answering=0, answered=0),
              ms.HealthStat(FILLER, 1, eligible=2, unlisted_epochs=6, answering=0, answered=2)),
             (ms.HealthStat(TWO, 1, eligible=5, failing=5, answering=0, answered=1),)]
    for health in cases:
        for base in (STEP, HOLD, BEFORE):
            today = step(base, *health)
            for params in (mr.v52_step_params(base, None), mr.v52_step_params(base, NEW + 1),
                           mr.reseed_params(base, NEW)):
                got = step(params, *health)
                assert ms.canonical_json(got.state) == ms.canonical_json(today.state)
                assert got.events == today.events


def test_v52_answered_counts_that_contradict_themselves_are_refused():
    for bad in (dict(answered=6), dict(answered=-1), dict(answered=True)):
        with pytest.raises(ValueError, match="health"):
            step(V52, dataclasses.replace(LIVE, **bad))


@pytest.mark.parametrize("calls, failed, answered", [
    (5, 0, 1), (4, 0, 0), (8, 3, 1), (20, 15, 1), (9, 5, 0), (6, 2, 0)])
def test_health_stats_count_the_coldkeys_with_five_calls_answered(calls, failed, answered):
    state = fx.wide_state(fillers=8, epoch=112)
    window = []
    for i, epoch in enumerate(range(100, 112)):
        per = {"ck-a": (1, 1), "ck-b": (1, 1), "ck-c": (1, 1), "ck-d": (1, 1),
               "ck-x": (calls, failed) if i == 0 else (0, 0)}
        window.append(_summary(epoch, per))
    h = health_of(window, state)
    assert h.answered == answered and h.answered <= h.eligible
    # The v0.12.6 count keeps its rate test.
    assert h.answering == int(answered and failed * ms.BP <= ms.RETIRE_FAIL_RATE_BP * calls)


def test_v52_live_window_keeps_the_entry_two_coldkeys_answer():
    state = fx.wide_state(fillers=8, epoch=112)
    h = health_of(live_window(), state)
    assert (h.eligible, h.failing, h.answered) == (5, 3, 2)
    assert ms.health_retires_v52(h, V52) is None
    nobody = health_of([_summary(e, {"ck-a": (1, 1), "ck-b": (1, 1), "ck-c": (1, 1)})
                        for e in range(100, 112)], state)
    assert (nobody.eligible, nobody.answered) == (3, 0)
    assert ms.health_retires_v52(nobody, V52) == ms.REASON_FAILING
