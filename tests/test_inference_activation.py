"""Mechanism 1's activation by block (fugal_subnet/inference/activation.py;
docs/INVARIANTS.md, "M5"): which scorer an epoch runs is a pure function of
the epoch and of the release's data (and, once it is on, the signed protocol
schedule), never of a local setting on finney.

The schedule cases run the real fold (protocol_schedule) over documents
signed with throwaway keys, on the fake chain of tests/test_protocol_schedule.
No network, no real key.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
from types import SimpleNamespace

import pytest

from fugal_subnet import config
from fugal_subnet import protocol_schedule as ps
from fugal_subnet.benchmarks import slicer
from fugal_subnet.inference import activation, artifact, ledger_scorer, mech1
from fugal_subnet.inference import attacks as suite
from tests.signed_list_fixtures import Signer
from tests.test_inference_scorer import Net, expected_honest, net, step, world  # noqa: F401
from tests.test_protocol_schedule import CHAIN, FakeChain, Store, publish, tracker

ROOT = pathlib.Path(__file__).resolve().parents[1]
FINNEY = config.FINNEY_GENESIS_HASH
OTHER = "0x" + "11" * 32
BPE = 360
E = 200                                   # a validator epoch
TOTAL = 65535


def cfg(**over):
    return suite.settings(**over)


def key(seed=1, first=0, last=None):
    return suite.compiled_key(seed, first, last)


def select(data, epoch=E, view=None, bpe=BPE):
    return activation.select(epoch_index=epoch, boundary_block=epoch * bpe, blocks_per_epoch=bpe,
                             data=data, view=view)


def released(on=E * BPE, off=None, **over):
    base = dict(FINNEY_INFERENCE_LEDGER_ON_BLOCK=on, FINNEY_INFERENCE_LEDGER_OFF_BLOCK=off,
                FINNEY_INFERENCE_LEDGER_URL="https://ledger.invalid",
                INFERENCE_LEDGER_KEYS={"k1": key(1)})
    base.update(over)
    return cfg(**base)


# ── the shipped state: release 0.10.0 schedules payment ─────────────────────

def test_the_shipped_state_schedules_payment_at_one_boundary():
    """Release 0.10.0 compiles one activation block for finney, with an https
    store and a key whose window covers the first ledger it pays. Before the
    block every epoch burns (before_activation), from it the ledger scorer
    runs; with no genesis (read as finney) the same; on another chain the
    compiled block is not read."""
    on = config.FINNEY_INFERENCE_LEDGER_ON_BLOCK
    assert type(on) is int and on > 0 and on % BPE == 0
    assert config.FINNEY_INFERENCE_LEDGER_OFF_BLOCK is None
    assert str(config.FINNEY_INFERENCE_LEDGER_URL).startswith("https://")
    keys = activation.compiled_keys(config.INFERENCE_LEDGER_KEYS)
    assert len(keys) == 1 and keys[0].accepts(on // BPE - 1) and keys[0].last_epoch is None
    for genesis in (FINNEY, None):
        data = activation.shipped(genesis)
        assert (data.on_block, data.off_block) == (on, None) and not data.refused
        before = activation.select(epoch_index=on // BPE - 1, boundary_block=on - BPE,
                                   blocks_per_epoch=BPE, data=data)
        assert (before.scorer, before.reason) == (activation.BURN, activation.BEFORE_ACTIVATION)
        at = activation.select(epoch_index=on // BPE, boundary_block=on, blocks_per_epoch=BPE,
                               data=data)
        assert (at.scorer, at.reason) == (activation.LEDGER, activation.ACTIVE)
        assert at.base_url == config.FINNEY_INFERENCE_LEDGER_URL
        assert at.accepts(keys[0].key_id, on // BPE - 1)
    other = activation.shipped(OTHER)
    assert other.on_block is None
    got = activation.select(epoch_index=on // BPE, boundary_block=on, blocks_per_epoch=BPE,
                            data=other)
    assert got.scorer == activation.BURN


# ── a pure function of the block and the shipped data ──────────────────────

def test_burn_before_the_block_the_ledger_from_it_and_burn_from_the_off_block():
    data = activation.shipped(FINNEY, released(on=E * BPE, off=(E + 3) * BPE))
    got = {e: select(data, e) for e in range(E - 2, E + 5)}
    assert [got[e].reason for e in sorted(got)] == [
        activation.BEFORE_ACTIVATION, activation.BEFORE_ACTIVATION, activation.ACTIVE,
        activation.ACTIVE, activation.ACTIVE, activation.DEACTIVATED, activation.DEACTIVATED]
    on = got[E]
    assert on.ledger and on.base_url == "https://ledger.invalid"
    assert on.key_bytes() == {"k1": suite.public_bytes(suite.signing_key(1))}


def test_the_answer_reads_nothing_a_node_accumulates():
    """A validator that starts after the activation block answers as one
    that ran through it: the selection holds no state, so the same inputs in
    any order and on a fresh object give the same answers."""
    data = activation.shipped(FINNEY, released(on=E * BPE))
    through = [select(data, e) for e in range(E - 5, E + 20)]
    fresh = [select(activation.shipped(FINNEY, released(on=E * BPE)), e)
             for e in reversed(range(E - 5, E + 20))][::-1]
    assert through == fresh


def test_the_answer_with_a_schedule_is_the_same_for_a_node_that_starts_late(tmp_path):
    """The schedule's fold is recomputed from its start by a node that
    starts after the activation, so its view, and mechanism 1's answer, are
    those of a node that folded epoch by epoch."""
    owner = Signer(tmp_path, "owner")
    signers = owner.signers_line().encode()
    chain, store = FakeChain(), Store()
    p1, _, _ = publish(store, owner, 1, {activation.SCHEDULE_ON: 30 * BPE})
    p2, _, _ = publish(store, owner, 2, {activation.SCHEDULE_ON: 30 * BPE,
                                         activation.SCHEDULE_OFF: 60 * BPE})
    chain.name(12, p1)
    chain.name(40, p2)
    running = tracker(chain, store, signers)
    data = activation.shipped(OTHER, cfg(INFERENCE_LEDGER_URL="https://l.invalid",
                                         INFERENCE_LEDGER_KEYS={"k1": key(1)}))
    seen = {}
    for e in range(10, 80):
        seen[e] = select(data, e, view=running.advance(e))
    for start in (35, 61, 79):
        late = tracker(chain, store, signers)
        assert select(data, start, view=late.advance(start)) == seen[start]
    assert [seen[e].reason for e in (29, 30, 59, 60)] == [
        activation.BEFORE_ACTIVATION, activation.ACTIVE, activation.ACTIVE,
        activation.DEACTIVATED]


def test_an_activation_block_must_be_an_epoch_boundary():
    for name in ("FINNEY_INFERENCE_LEDGER_ON_BLOCK", "FINNEY_INFERENCE_LEDGER_OFF_BLOCK"):
        over = {"FINNEY_INFERENCE_LEDGER_ON_BLOCK": (E - 1) * BPE, name: E * BPE - 1}
        got = select(activation.shipped(FINNEY, released(**over)), E + 1)
        assert got.reason == activation.NOT_BOUNDARY, name
    # the boundary is the repository's own epoch function
    assert select(activation.shipped(FINNEY, released(on=E * 300)), E, bpe=300).ledger


def test_an_off_block_at_or_before_the_on_block_is_never_active():
    """Which is how a compiled activation is cancelled by a schedule."""
    for off in (E * BPE, (E - 1) * BPE):
        data = activation.shipped(FINNEY, released(on=E * BPE, off=off))
        assert not any(select(data, e).ledger for e in range(E - 3, E + 10))


def test_a_boundary_that_is_not_the_epochs_burns():
    data = activation.shipped(FINNEY, released(on=0))
    got = activation.select(epoch_index=E, boundary_block=E * BPE + 1, blocks_per_epoch=BPE,
                            data=data)
    assert got.reason == activation.EPOCH_MISMATCH


# ── no local setting enables it on finney ──────────────────────────────────

LOCAL = dict(INFERENCE_SCORER="ledger", INFERENCE_LEDGER_ON_BLOCK_ENV="0",
             INFERENCE_LEDGER_OFF_BLOCK_ENV="", INFERENCE_LEDGER_URL="https://mine.invalid",
             INFERENCE_LEDGER_KEYS_ENV="mine=" + "ab" * 32)


@pytest.mark.parametrize("genesis", [FINNEY, FINNEY.upper().replace("0X", "0x"), None])
def test_on_finney_no_local_setting_turns_it_on_moves_it_or_repoints_it(genesis):
    """Every variable at once, on finney and on a chain whose genesis could
    not be read: before a release block nothing, and with one, the release's
    block, store and key only."""
    data = activation.shipped(genesis, cfg(**LOCAL))
    assert data.finney and (data.on_block, data.base_url, data.keys) == (None, "", ())
    assert set(data.ignored) == {"FUGAL_INFERENCE_SCORER=ledger", "FUGAL_INFERENCE_LEDGER_URL",
                                 "FUGAL_INFERENCE_LEDGER_KEYS", "FUGAL_INFERENCE_LEDGER_ON_BLOCK"}
    assert not any(select(data, e).ledger for e in (0, 1, E, 10**6))
    data = activation.shipped(genesis, released(on=(E + 2) * BPE, **LOCAL))
    assert [select(data, e).reason for e in (E, E + 1, E + 2)] == [
        activation.BEFORE_ACTIVATION, activation.BEFORE_ACTIVATION, activation.ACTIVE]
    on = select(data, E + 2)
    assert on.base_url == "https://ledger.invalid" and set(on.key_bytes()) == {"k1"}


def test_the_operator_override_only_turns_it_off():
    for genesis in (FINNEY, OTHER):
        data = activation.shipped(genesis, released(on=0, INFERENCE_SCORER="burn",
                                                    INFERENCE_LEDGER_ON_BLOCK_ENV="0"))
        assert data.forced_off
        assert {select(data, e).reason for e in (0, E, 10**6)} == {activation.OVERRIDE}
    # any other value is unset: it follows the release, never turns it on
    for value in ("", "on", "ledger2", "LEDGER "):
        data = activation.shipped(FINNEY, cfg(INFERENCE_SCORER=value))
        assert not data.forced_off and not select(data).ledger


def test_the_emergency_switch_is_one_setting_and_every_text_names_it(tmp_path):
    """After activation the one way an operator forces the burn vector is
    FUGAL_INFERENCE_SCORER=burn, honoured on every network. The start-up
    warning, the validator guide (the scorer section, the variable table, the
    owner's section) and INVARIANTS (M2's switch, M5) all say so, and none
    describes the scorer as a per-validator choice on finney."""
    for genesis in (FINNEY, OTHER, None):
        data = activation.shipped(genesis, released(on=0, INFERENCE_SCORER="burn"))
        assert select(data, E).reason == activation.OVERRIDE and not select(data, E).ledger

    from neurons.validator import _mechanism_1_switch_warning as warning

    (tmp_path / "inference.jsonl").write_text(json.dumps(
        {"status": "set", "uids": [0, 12], "weights": [60000, 5535], "burn_uid": 0,
         "block": 1}) + "\n", encoding="utf-8")
    text = warning(False, str(tmp_path))
    assert "FUGAL_INFERENCE_SCORER=burn" in text and "every network" in text

    guide = (ROOT / "docs" / "VALIDATOR_GUIDE.md").read_text(encoding="utf-8")
    scorer_section = guide.split("### Mechanism 1's scorer", 1)[1].split("\n### ", 1)[0]
    owner_section = guide.split("### Scheduling mechanism 1 (owner)", 1)[1].split("\n### ", 1)[0]
    (row,) = [line for line in guide.splitlines() if line.startswith("| `FUGAL_INFERENCE_SCORER`")]
    (mech1_row,) = [line for line in guide.splitlines()
                    if line.startswith("| `FUGAL_INFERENCE_MECH1`")]
    for text in (scorer_section, owner_section, row):
        assert "FUGAL_INFERENCE_SCORER=burn" in text or "`burn`" in text, text[:80]
        assert "every network" in text, text[:80]
    assert "| unset |" in row and "ignored on finney" in row
    assert "not the emergency switch" in mech1_row and "FUGAL_INFERENCE_SCORER=burn" in mech1_row
    invariants = (ROOT / "docs" / "INVARIANTS.md").read_text(encoding="utf-8")
    m2 = invariants.split("**The emergency switch.**", 1)[1].split("\nChecks:", 1)[0]
    assert "FUGAL_INFERENCE_SCORER=burn" in m2 and "every network" in m2
    m5 = invariants.split("### M5", 1)[1].split("\n### ", 1)[0]
    assert "The one local setting finney honours is\n   `FUGAL_INFERENCE_SCORER=burn`" in m5
    # the text the scorer had when it was a per-validator choice is gone
    for doc in (guide, invariants, (ROOT / "AGENTS.md").read_text(encoding="utf-8"),
                (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")):
        for stale in ("Leave it at `burn`", "`FUGAL_INFERENCE_SCORER` | `burn`",
                      "(`FUGAL_INFERENCE_SCORER=ledger`;", "default scorer is still "
                      "everything-to-burn (`FUGAL_INFERENCE_SCORER=burn`)"):
            assert stale not in doc, stale


def test_off_finney_everything_is_local():
    data = activation.shipped(OTHER, cfg(**LOCAL))
    assert (data.finney, data.on_block, data.base_url) == (False, 0, "https://mine.invalid")
    assert [k.key_id for k in data.keys] == ["mine"] and select(data).ledger
    data = activation.shipped(OTHER, cfg(INFERENCE_LEDGER_ON_BLOCK_ENV=str((E + 1) * BPE),
                                         INFERENCE_LEDGER_OFF_BLOCK_ENV=str((E + 4) * BPE)))
    assert [select(data, e).reason for e in (E, E + 1, E + 4)] == [
        activation.BEFORE_ACTIVATION, activation.ACTIVE, activation.DEACTIVATED]
    # "ledger" alone is on from block 0; finney's compiled blocks are finney's
    assert activation.shipped(OTHER, cfg(INFERENCE_SCORER="ledger")).on_block == 0
    assert activation.shipped(OTHER, released(on=E * BPE)).on_block is None


@pytest.mark.parametrize("over", [
    {"INFERENCE_LEDGER_ON_BLOCK_ENV": "-1"}, {"INFERENCE_LEDGER_ON_BLOCK_ENV": "12x"},
    {"INFERENCE_LEDGER_OFF_BLOCK_ENV": "1e6"}, {"INFERENCE_LEDGER_KEYS_ENV": "k=zz"},
    {"INFERENCE_LEDGER_KEYS_ENV": "k=" + "00" * 32 + ":5:4"},
    {"INFERENCE_LEDGER_KEYS_ENV": "k=" + "00" * 32 + ",k=" + "11" * 32},
])
def test_off_finney_a_value_that_is_not_one_burns(over):
    data = activation.shipped(OTHER, cfg(INFERENCE_SCORER="ledger", **over))
    assert data.refused and select(data).reason == activation.REFUSED


def test_a_compiled_value_that_is_not_one_burns():
    for over in ({"FINNEY_INFERENCE_LEDGER_ON_BLOCK": "36000"},
                 {"FINNEY_INFERENCE_LEDGER_ON_BLOCK": True},
                 {"INFERENCE_LEDGER_KEYS": {"k1": "ab" * 32}},
                 {"INFERENCE_LEDGER_KEYS": {"k1": {**key(1), "extra": 1}}},
                 {"INFERENCE_LEDGER_KEYS": {"k1": key(1, 5, 4)}},
                 {"INFERENCE_LEDGER_KEYS": {"bad id": key(1)}}):
        assert select(activation.shipped(FINNEY, released(**over))).reason == activation.REFUSED


# ── key windows and rotation ────────────────────────────────────────────────

def test_rotation_at_an_epoch():
    """k1 signs ledgers through epoch L, k2 from L + 1: each is refused
    outside its window, whatever else is right."""
    L = 500
    data = activation.shipped(FINNEY, released(on=0, INFERENCE_LEDGER_KEYS={
        "k1": key(1, 0, L), "k2": key(2, L + 1)}))
    sel = select(data, E)
    assert sel.accepts("k1", L) and not sel.accepts("k1", L + 1)
    assert sel.accepts("k2", L + 1) and not sel.accepts("k2", L)
    assert not sel.accepts("k3", L)
    assert set(sel.key_bytes()) == {"k1", "k2"}


def test_environment_keys_take_an_optional_window():
    k = "ab" * 32
    got = activation.environment_keys(f"a={k}, b={k}:7, c={k}:7:9")
    assert [(x.key_id, x.first_epoch, x.last_epoch) for x in got] == [
        ("a", 0, None), ("b", 7, None), ("c", 7, 9)]


def test_a_ledger_signed_outside_its_keys_window_is_refused(world):  # noqa: F811
    files = suite.publish(world, suite.honest_rows(world))
    for window in ((0, world.ledger_index - 1), (world.ledger_index + 1, None)):
        cfg_ = suite._released(world, INFERENCE_LEDGER_KEYS={
            suite.TEST_KEY_ID: suite.compiled_key(1, *window)})
        got = suite.select_and_decide(world, files, cfg_, chain=suite._finney(world))
        assert got.burned == "key_outside_window" and not suite.paid(got, world)
    inside = suite._released(world, INFERENCE_LEDGER_KEYS={
        suite.TEST_KEY_ID: suite.compiled_key(1, world.ledger_index, world.ledger_index)})
    assert suite.paid(suite.select_and_decide(world, files, inside, chain=suite._finney(world)),
                      world)


# ── the signed schedule ─────────────────────────────────────────────────────

@pytest.fixture
def owner_keys(tmp_path):
    owner, stranger = Signer(tmp_path, "owner"), Signer(tmp_path, "stranger")
    return owner, stranger, owner.signers_line().encode()


def _data():
    """Another chain with a store and a key and no local block: the schedule
    decides (finney's case once a release switches the schedule on)."""
    return activation.shipped(OTHER, cfg(INFERENCE_LEDGER_URL="https://l.invalid",
                                         INFERENCE_LEDGER_KEYS={"k1": key(1)}))


def test_a_schedule_sets_moves_and_cancels_an_activation(owner_keys):
    owner, _, signers = owner_keys
    store = Store()
    p1, _, _ = publish(store, owner, 1, {activation.SCHEDULE_ON: 30 * BPE})
    p2, _, _ = publish(store, owner, 2, {activation.SCHEDULE_ON: 50 * BPE})      # moved
    p3, _, _ = publish(store, owner, 3, {})                                      # cancelled
    moved, cancelled = FakeChain(), FakeChain()
    for chain in (moved, cancelled):
        chain.name(12, p1)
        chain.name(20, p2)
    cancelled.name(40, p3)
    on = {}
    for name, chain in (("moved", moved), ("cancelled", cancelled)):
        t = tracker(chain, store, signers)
        on[name] = {e: select(_data(), e, view=t.advance(e)).ledger for e in range(10, 81)}
    assert [on["moved"][e] for e in (29, 30, 49, 50, 80)] == [False, False, False, True, True]
    assert not any(on["cancelled"].values())


def test_a_forged_schedule_entry_changes_nothing(owner_keys):
    """A document signed by a key the release does not list, naming an
    early activation: the fold refuses it and the epoch burns."""
    owner, stranger, signers = owner_keys
    chain, store = FakeChain(), Store()
    forged, _, _ = publish(store, stranger, 1, {activation.SCHEDULE_ON: 20 * BPE})
    chain.name(12, forged)
    t = tracker(chain, store, signers)
    view = t.advance(40)
    assert view.in_force is ps.EMPTY and t.state.events[0][2].startswith("refused:")
    assert not any(select(_data(), e, view=t.advance(e)).ledger for e in range(20, 41))


def test_a_replayed_schedule_entry_changes_nothing(owner_keys):
    """Serial 1 turned the scorer on, serial 2 turned it off; whoever holds
    the root's hotkey names serial 1 again: refused, it stays off."""
    owner, _, signers = owner_keys
    chain, store = FakeChain(), Store()
    on, _, _ = publish(store, owner, 1, {activation.SCHEDULE_ON: 30 * BPE})
    off, _, _ = publish(store, owner, 2, {activation.SCHEDULE_ON: 30 * BPE,
                                          activation.SCHEDULE_OFF: 50 * BPE})
    chain.name(12, on)
    chain.name(40, off)
    chain.name(60, on)
    t = tracker(chain, store, signers)
    assert select(_data(), 45, view=t.advance(45)).ledger
    view = t.advance(80)
    assert view.in_force.pointer == off and t.state.events[-1][2] == "refused:rollback"
    assert select(_data(), 80, view=view).reason == activation.DEACTIVATED


def test_a_schedule_cannot_set_a_block_inside_its_lead_or_off_a_boundary(owner_keys):
    owner, _, signers = owner_keys
    for block, code in ((13 * BPE, "refused:too_soon"), (30 * BPE + 1, "refused:not_boundary")):
        chain, store = FakeChain(), Store()
        p, _, _ = publish(store, owner, 1, {activation.SCHEDULE_ON: block})
        chain.name(12, p)
        t = tracker(chain, store, signers)
        view = t.advance(40)
        assert t.state.events[0][2] == code
        assert not any(select(_data(), e, view=view).ledger for e in range(12, 41))


def test_a_schedule_that_contradicts_the_release_burns_and_one_that_agrees_does_not():
    data = activation.shipped(FINNEY, released(on=E * BPE))
    agree = suite.View({activation.SCHEDULE_ON: E * BPE}, E + 2)
    clash = suite.View({activation.SCHEDULE_ON: (E - 5) * BPE}, E + 2)
    assert select(data, E, view=agree).ledger
    assert select(data, E, view=clash).reason == activation.SCHEDULE_CONFLICT
    # the schedule may set the off block a release leaves None: a stop for everyone
    stop = suite.View({activation.SCHEDULE_OFF: (E + 1) * BPE}, E + 3)
    assert select(data, E, view=stop).ledger
    assert select(data, E + 1, view=stop).reason == activation.DEACTIVATED


def test_an_epoch_the_schedule_does_not_decide_burns():
    data = activation.shipped(FINNEY, released(on=0))
    stale = suite.View({}, E - 1)
    assert select(data, E, view=stale).reason == activation.SCHEDULE_UNRESOLVED
    assert select(data, E - 1, view=stale).ledger


def test_the_schedule_names_are_schedule_names_and_not_mechanism_0_switches():
    import re

    for name in (activation.SCHEDULE_ON, activation.SCHEDULE_OFF):
        assert re.fullmatch(ps.NAME_PATTERN, name)
        assert name not in config.SCHEDULE_SWITCHES
    assert ps.canonical_bytes(1, CHAIN, {activation.SCHEDULE_ON: 360})


# ── the step and the hook ───────────────────────────────────────────────────

def _finney_net(net, world, monkeypatch, **over):  # noqa: F811
    """The scorer fixture's validator, moved to finney with its local
    settings left in place (they are ignored there), and the release's
    data patched into config."""
    net.genesis = FINNEY
    monkeypatch.setattr(config, "INFERENCE_SCORER", "ledger")
    values = dict(FINNEY_INFERENCE_LEDGER_ON_BLOCK=world.boundary,
                  FINNEY_INFERENCE_LEDGER_URL="https://ledger.invalid",
                  INFERENCE_LEDGER_KEYS={suite.TEST_KEY_ID: suite.compiled_key(1)})
    values.update(over)
    for name, value in values.items():
        monkeypatch.setattr(config, name, value)


def test_on_finney_the_release_turns_the_step_on_at_its_block(world, net, monkeypatch):  # noqa: F811
    _finney_net(net, world, monkeypatch)
    outcome = step(net, world)
    want = expected_honest(world)
    assert outcome.status == mech1.SET and net.submits == [
        (sorted({0, *want}), [TOTAL - sum(want.values())] + [want[u] for u in sorted(want)],
         True)]
    net.last_update.clear()
    net.submits.clear()
    _finney_net(net, world, monkeypatch, FINNEY_INFERENCE_LEDGER_ON_BLOCK=world.boundary + world.bpe)
    outcome = step(net, world)
    assert outcome.status == mech1.SET and net.submits == []
    assert net.float_submits[-1] == ([world.burn_uid], [1.0], True)
    assert "burn-only (before_activation)" in outcome.detail


def test_asked_again_before_the_block_burns_once_and_from_it_re_asks(world, net,  # noqa: F811
                                                                      monkeypatch):
    """The wait's "ask again" with block activation. Before the activation
    block the step burns once and is done (the answer is not "not yet", so
    the wait never asks again). From the block on, a ledger that is not
    published yet is "not yet" and asked again until it is, or until the
    cutoff turns it into one all-burn. The ask runs the epoch's block's
    scorer every time, and a fetch that hangs answers "not yet" inside the
    budget only where the ledger is the scorer."""
    import threading

    def ask_until_done(first=None):
        outcomes = []
        for block in range(first or world.current_block, world.deadline + 10, 5):
            net.block = block
            outcome = step(net, world)
            outcomes.append(outcome)
            if not outcome.retry:
                break
        return outcomes

    net.files = artifact.NotPublished("x")
    _finney_net(net, world, monkeypatch, FINNEY_INFERENCE_LEDGER_ON_BLOCK=world.boundary + world.bpe)
    (once,) = ask_until_done()
    assert once.status == mech1.SET and not once.retry
    assert "burn-only (before_activation)" in once.detail
    assert net.float_submits == [([world.burn_uid], [1.0], True)] and net.submits == []
    net.block = world.current_block + 5
    assert step(net, world).status == mech1.ALREADY_SET and len(net.float_submits) == 1

    net.last_update.clear()
    net.float_submits.clear()
    _finney_net(net, world, monkeypatch)                      # on from this epoch's boundary
    *waiting, last = ask_until_done()
    assert waiting and all(o.status == mech1.PENDING and o.retry for o in waiting)
    assert last.status == mech1.SET and world.cutoff <= last.block
    assert net.submits == [([world.burn_uid], [TOTAL], True)] and net.float_submits == []

    net.last_update.clear()
    net.submits.clear()
    net.block = world.current_block
    files = suite.publish(world, suite.honest_rows(world), chain=net)
    net.files = artifact.NotPublished("x")
    first = step(net, world)
    assert first.status == mech1.PENDING and first.retry
    net.files = files
    assert step(net, world).status == mech1.SET and net.submits and \
        net.submits[0][0] != [world.burn_uid]

    gate = threading.Event()

    def hangs(base_url, epoch):
        gate.wait(30)
        return files

    monkeypatch.setattr(artifact, "fetch", hangs)
    net.last_update.clear()
    net.submits.clear()
    try:
        outcome = step(net, world, budget_s=0.3)
        assert outcome.status == mech1.PENDING and outcome.retry and "budget" in outcome.detail
    finally:
        gate.set()
        if mech1._left_running is not None:
            mech1._left_running.join(10)
    assert net.submits == []
    _finney_net(net, world, monkeypatch, FINNEY_INFERENCE_LEDGER_ON_BLOCK=world.boundary + world.bpe)
    outcome = step(net, world, budget_s=0.3)                 # the ledger is not even fetched
    assert outcome.status == mech1.SET and "before_activation" in outcome.detail


def test_the_wait_asks_again_only_after_a_not_yet(monkeypatch):
    """`_inference_step` hands the wait an epoch to ask again only when the
    step's answer was "not yet": a burn-only epoch before the activation
    block is SET and never asked again."""
    from fugal_subnet import inference
    from neurons import validator

    monkeypatch.setattr(validator, "resolve_burn_uid", lambda *a: 0)
    for status, again in ((mech1.SET, False), (mech1.ALREADY_SET, False),
                          (mech1.PAST_DEADLINE, False), (mech1.PENDING, True),
                          (mech1.DEFERRED, True), (mech1.FAILED, True)):
        monkeypatch.setattr(inference, "epoch_step",
                            lambda *a, _s=status, **kw: mech1.Outcome(_s, "burn-only "
                                                                      "(before_activation)"))
        _took, retry = validator._inference_step("chain", "wallet", 70, 100 * BPE, "mg", True,
                                                 100, BPE, schedule=SimpleNamespace(view=None))
        assert (retry is not None) is again, status
        if again:
            assert retry[:3] == (100, 100 * BPE, "mg")


def test_the_step_reads_the_schedule_view_it_is_handed(world, net, monkeypatch):  # noqa: F811
    _finney_net(net, world, monkeypatch, FINNEY_INFERENCE_LEDGER_ON_BLOCK=None)
    view = suite.View({activation.SCHEDULE_ON: world.boundary}, world.epoch_index + 2)
    assert step(net, world, schedule_view=view).status == mech1.SET and net.submits
    net.last_update.clear()
    stale = suite.View({activation.SCHEDULE_ON: world.boundary}, world.epoch_index - 1)
    outcome = step(net, world, schedule_view=stale)
    assert "burn-only (schedule_unresolved)" in outcome.detail and len(net.submits) == 1


def test_a_selection_that_fails_burns(world, net, monkeypatch):  # noqa: F811
    monkeypatch.setattr(activation, "select", lambda **kw: 1 / 0)
    outcome = step(net, world)
    assert outcome.status == mech1.SET and net.submits == []
    assert "burn-only (selection_error)" in outcome.detail


def test_the_hook_hands_mechanism_1_the_schedules_view(monkeypatch):
    from fugal_subnet import inference
    from neurons import validator

    seen = {}
    monkeypatch.setattr(inference, "epoch_step", lambda *a, **kw: seen.update(kw))
    monkeypatch.setattr(validator, "resolve_burn_uid", lambda *a: 0)
    view = object()
    validator._inference_step("chain", "wallet", 70, 100 * BPE, "mg", True, 100, BPE,
                              schedule=SimpleNamespace(view=view))
    assert seen["schedule_view"] is view
    validator._inference_step("chain", "wallet", 70, 100 * BPE, "mg", True, 100, BPE)
    assert seen["schedule_view"] is None


def test_the_ledger_scorer_called_directly_reads_the_release_store(world, monkeypatch):  # noqa: F811
    """`decide` without a store reads the store the release ships for the
    chain: on finney a local URL is not one."""
    files = suite.publish(world, suite.honest_rows(world))
    chain = suite._finney(world)
    monkeypatch.setattr(config, "FINNEY_INFERENCE_LEDGER_URL", None)   # a release with no store
    monkeypatch.setattr(config, "FINNEY_INFERENCE_LEDGER_URL_PRIMARY", None)
    monkeypatch.setattr(config, "INFERENCE_LEDGER_URL", "https://mine.invalid")
    got = ledger_scorer.decide(chain, world.epoch(), current_block=world.current_block,
                               deadline_block=world.deadline, keys=world.keys(),
                               fetch=lambda url, epoch: files)
    assert got.burned == "not_configured"
    monkeypatch.setattr(config, "FINNEY_INFERENCE_LEDGER_URL", "https://ledger.invalid")
    seen = []
    got = ledger_scorer.decide(chain, world.epoch(), current_block=world.current_block,
                               deadline_block=world.deadline, keys=world.keys(),
                               fetch=lambda url, epoch: seen.append(url) or files)
    assert seen == ["https://ledger.invalid"] and suite.paid(got, world)


# ── mechanism 0 is unaffected ───────────────────────────────────────────────

def _safety():
    spec = importlib.util.spec_from_file_location(
        "check_safety_invariants", ROOT / "scripts" / "check_safety_invariants.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_activation_is_in_no_digest_and_mechanism_0_does_not_read_it():
    from fugal_subnet import consensus_v4, consensus_v5

    assert consensus_v4.problems() == []
    assert "fugal_subnet.inference.activation" in consensus_v4.NOT_V4
    for section in (consensus_v4.section(), consensus_v5.section()):
        text = json.dumps(section, sort_keys=True)
        assert "INFERENCE" not in text and "inference_ledger" not in text
    errors: list[str] = []
    _safety().check_mechanism_1_isolated(errors)
    assert errors == []
    for name in ("FUGAL_INFERENCE_LEDGER_ON_BLOCK", "FUGAL_INFERENCE_LEDGER_OFF_BLOCK"):
        assert name in config.CONSENSUS_ENV_INPUTS_MECH1


def test_the_activation_module_reads_no_chain_and_no_network():
    import ast

    tree = ast.parse(pathlib.Path(activation.__file__).read_text(encoding="utf-8"))
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
               {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert imported <= {"__future__", "re", "collections.abc", "dataclasses", "fugal_subnet"}


# ── the release check ───────────────────────────────────────────────────────

# The epoch length the release check reads (config.EPOCH_INTERVAL; the test
# environment's may differ from finney's 360 blocks).
CB = slicer.blocks_per_epoch(config.EPOCH_INTERVAL)


def _check(tmp_path=None, signers=None, **over):
    errors: list[str] = []
    real = {n: getattr(config, n) for n in dir(config) if n.isupper()}
    real.update(over)
    _safety().check_mechanism_1_activation(errors, cfg=SimpleNamespace(**real), signers=signers,
                                           shipped_dir=tmp_path)
    return errors


def test_the_release_check_passes_the_shipped_state_and_a_complete_release():
    assert _check() == []
    assert _check(FINNEY_INFERENCE_LEDGER_ON_BLOCK=E * CB,
                  FINNEY_INFERENCE_LEDGER_URL="https://ledger.invalid",
                  INFERENCE_LEDGER_KEYS={"k1": key(1, E - 1)}) == []


@pytest.mark.parametrize("over, needle", [
    ({"FINNEY_INFERENCE_LEDGER_ON_BLOCK": E * CB + 1}, "not an epoch boundary"),
    ({"FINNEY_INFERENCE_LEDGER_OFF_BLOCK": 7}, "not an epoch boundary"),
    ({"FINNEY_INFERENCE_LEDGER_ON_BLOCK": E * CB, "FINNEY_INFERENCE_LEDGER_OFF_BLOCK": E * CB,
      "FINNEY_INFERENCE_LEDGER_URL": "https://l.invalid",
      "INFERENCE_LEDGER_KEYS": {"k1": key(1)}}, "not after the activation block"),
    ({"FINNEY_INFERENCE_LEDGER_ON_BLOCK": E * CB, "FINNEY_INFERENCE_LEDGER_URL": None,
      "INFERENCE_LEDGER_KEYS": {"k1": key(1)}}, "not an https URL"),
    ({"FINNEY_INFERENCE_LEDGER_ON_BLOCK": E * CB, "FINNEY_INFERENCE_LEDGER_URL": "https://l.x",
      "INFERENCE_LEDGER_KEYS": {"k1": key(1, E)}}, "no INFERENCE_LEDGER_KEYS window covers"),
    ({"INFERENCE_LEDGER_KEYS": {"k1": "ab" * 32}}, "INFERENCE_LEDGER_KEYS"),
])
def test_the_release_check_catches(over, needle):
    errors = _check(**over)
    assert any(needle in e for e in errors), errors


def test_the_release_check_catches_a_shipped_schedule_that_contradicts_it(tmp_path):
    owner = Signer(tmp_path, "owner")
    payload = ps.canonical_bytes(1, FINNEY.lower(), {activation.SCHEDULE_ON: (E - 1) * CB})
    sig = owner.sign(payload)
    folder = tmp_path / "shipped"
    folder.mkdir()
    digest = ps.bundle_digest(payload, sig)
    (folder / f"{digest}.json").write_bytes(payload)
    (folder / f"{digest}.json.sig").write_bytes(sig)
    over = dict(FINNEY_INFERENCE_LEDGER_ON_BLOCK=E * CB,
                FINNEY_INFERENCE_LEDGER_URL="https://ledger.invalid",
                INFERENCE_LEDGER_KEYS={"k1": key(1)})
    errors = _check(folder, owner.signers_line().encode(), **over)
    assert any("every validator on this release would burn" in e for e in errors), errors
    assert _check(folder, owner.signers_line().encode(),
                  **{**over, "FINNEY_INFERENCE_LEDGER_ON_BLOCK": (E - 1) * CB}) == []


# ── the attack suite's activation cases hold because of their rule ─────────

def test_without_the_selection_a_local_setting_pays(monkeypatch):
    real = activation.select

    def always_on(**kw):
        got = real(**kw)
        return activation.Selection(activation.LEDGER, activation.ACTIVE, "forced",
                                    base_url="https://ledger.invalid",
                                    keys=kw["data"].keys) if not got.ledger else got

    monkeypatch.setattr(activation, "select", always_on)
    assert suite.run_case("local_setting_moves_activation_earlier")["verdict"] == "BROKEN"
    assert suite.run_case("schedule_contradicts_release")["verdict"] == "BROKEN"


def test_without_the_key_window_a_rotated_key_pays(monkeypatch):
    real = ledger_scorer.decide
    monkeypatch.setattr(ledger_scorer, "decide",
                        lambda *a, **kw: real(*a, **{**kw, "key_accepts": None}))
    assert "paid" in suite.run_case("key_used_outside_its_window")["detail"]
    assert "paid" in suite.run_case("key_used_before_its_window")["detail"]


def test_without_the_finney_rule_a_local_key_pays(monkeypatch):
    monkeypatch.setattr(activation, "is_finney", lambda genesis, finney: False)
    result = suite.run_case("local_setting_adds_a_key")
    assert result["verdict"] == "BROKEN", result


def test_pinned_keys_are_every_shipped_key(monkeypatch):
    monkeypatch.setattr(config, "INFERENCE_LEDGER_KEYS", {"k1": key(1, 0, 3), "k2": key(2, 4)})
    assert set(artifact.pinned_keys(FINNEY)) == {"k1", "k2"}
    monkeypatch.setattr(config, "INFERENCE_LEDGER_KEYS", {"k1": "ab" * 32})
    with pytest.raises(ValueError):
        artifact.pinned_keys(FINNEY)
