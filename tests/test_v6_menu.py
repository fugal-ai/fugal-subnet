"""Protocol v6's menu: the entry rule, the canonical state, and the epoch step (prices,
health, joins with displacement by holder picks, the shield, proposer cooldowns)."""
from __future__ import annotations

from dataclasses import replace

import pytest

from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import menu as M

CTX = K.ENTRY_MIN_CONTEXT


def listed(model, price_in=1_000_000, price_out=4_000_000, *, live=True, ctx=CTX, tools=True,
           reasoning=True) -> M.Listing:
    return M.Listing(model=model, live=live, price_in=price_in, price_out=price_out,
                     context_length=ctx, tools=tools, reasoning=reasoning)


def models(n, prefix="lab/m"):
    return [f"{prefix}{i:02d}" for i in range(n)]


def make_state(n, epoch=100, *, joined=0, proposer="", out_mean=500_000):
    lst = {m: listed(m) for m in models(n)}
    s = M.seed_state(joined, [{"id": M.entry_id(m, "high"), "out_mean": out_mean}
                              for m in models(min(n, K.MENU_CAP - K.JOINS_PER_EPOCH))], lst)
    entries = list(s.entries)
    for m in models(n)[len(entries):]:
        entries.append(M.Entry(id=M.entry_id(m, "high"), price_in=1_000_000,
                               price_out=4_000_000, out_mean=out_mean, joined_epoch=joined,
                               proposer=proposer))
    state = M.MenuState(epoch=epoch, entries=tuple(sorted(entries, key=lambda e: e.id)))
    M.validate(state)
    return state, lst


# --- the entry rule ------------------------------------------------------------------------


@pytest.mark.parametrize("change,why", [
    (dict(live=False), "no live endpoint"),
    (dict(price_in=0), "no price"),
    (dict(price_out=0), "no price"),
    (dict(tools=False), "tools not supported"),
    (dict(reasoning=False), "reasoning not supported"),
    (dict(ctx=CTX - 1), "context"),
])
def test_entry_rule_refuses_each_missing_property(change, why):
    lst = {"lab/x": listed("lab/x", **change)}
    assert why in M.entry_rule("lab/x", "high", lst)


def test_entry_rule_accepts_a_listed_tool_model_with_long_context():
    lst = {"lab/x": listed("lab/x")}
    assert M.entry_rule("lab/x", "high", lst) is None
    assert M.entry_rule("lab/y", "high", lst) == "not in the listing"


@pytest.mark.parametrize("effort", ["none", "disabled", "", "HIGH", "off", "true"])
def test_only_thinking_efforts_are_entries(effort):
    lst = {"lab/x": listed("lab/x")}
    assert M.entry_rule("lab/x", effort, lst) is not None
    with pytest.raises(ValueError):
        M.split_id(f"lab/x@{effort}")
    with pytest.raises(ValueError):
        M.reasoning_param(effort)


def test_enabled_is_thinking_on_and_an_entry():
    # {"enabled": true} turns thinking on for a model with a switch and no levels: an entry
    lst = {"lab/x": listed("lab/x")}
    assert M.entry_rule("lab/x", "enabled", lst) is None
    assert M.split_id("lab/x@enabled") == ("lab/x", "enabled")
    assert M.reasoning_param("enabled") == {"enabled": True}
    assert M.reasoning_param("high") == {"effort": "high"}


def test_entry_id_round_trips_and_rejects_bare_models():
    assert M.split_id("lab/x@max") == ("lab/x", "max")
    with pytest.raises(ValueError):
        M.split_id("lab/x")


# --- the state -----------------------------------------------------------------------------


def test_canonical_json_round_trips_and_names_one_state():
    s, _ = make_state(5)
    raw = M.canonical_json(s)
    assert M.from_json(raw) == s
    assert M.menu_hash(M.from_json(raw)) == M.menu_hash(s)
    with pytest.raises(ValueError):
        M.from_json(raw.replace(b'"epoch":100', b'"epoch": 100'))
    with pytest.raises(ValueError):
        M.from_json(raw.replace(b'"out_mean":500000', b'"out_mean":500000.0'))


def test_listing_dict_round_trips():
    lst = {m: listed(m) for m in models(3)}
    assert M.listing_from_dict(M.listing_to_dict(lst)) == lst


def test_state_refuses_unsorted_or_oversized_menus():
    s, _ = make_state(3)
    with pytest.raises(ValueError):
        M.validate(replace(s, entries=tuple(reversed(s.entries))))
    big, _ = make_state(K.MENU_CAP)
    extra = replace(big.entries[0], id="zz/extra@high")
    with pytest.raises(ValueError):
        M.validate(replace(big, entries=big.entries + (extra,)))


def test_seed_refuses_an_entry_that_fails_the_rule_and_caps_its_size():
    lst = {"lab/a": listed("lab/a", ctx=CTX // 2)}
    with pytest.raises(ValueError, match="context"):
        M.seed_state(0, [{"id": "lab/a@high", "out_mean": 1}], lst)
    lst = {m: listed(m) for m in models(K.MENU_CAP)}
    with pytest.raises(ValueError):
        M.seed_state(0, [{"id": M.entry_id(m, "low"), "out_mean": 1} for m in models(K.MENU_CAP)],
                     lst)


# --- the step: prices and health ---------------------------------------------------------------


def test_prices_follow_the_listing_every_epoch():
    s, lst = make_state(4)
    m0 = s.entries[0].model
    lst = dict(lst, **{m0: listed(m0, 2_500_000, 9_000_000)})
    out = M.step(s, M.StepInputs(listing=lst))
    e = out.get(s.entries[0].id)
    assert (e.price_in, e.price_out, e.unlisted) == (2_500_000, 9_000_000, 0)
    assert out.epoch == s.epoch + 1


def test_an_unlisted_entry_keeps_its_price_and_is_gone_after_the_window():
    s, lst = make_state(4)
    m0, eid = s.entries[0].model, s.entries[0].id
    lst = dict(lst, **{m0: listed(m0, 9, 9, live=False)})
    for k in range(K.HEALTH_GONE_EPOCHS - 1):
        s = M.step(s, M.StepInputs(listing=lst))
        assert s.get(eid).price_in == 1_000_000 and s.get(eid).unlisted == k + 1
    r = M.step_detail(s, M.StepInputs(listing=lst))
    assert r.state.get(eid) is None
    assert M.Event("retired", eid, M.REASON_GONE) in r.events


def test_an_entry_no_coldkey_can_answer_fails_health():
    s, lst = make_state(4)
    eid = s.entries[1].id
    h = {eid: M.Health(eligible=K.HEALTH_MIN_COLDKEYS, answered=0)}
    out = M.step(s, M.StepInputs(listing=lst, health=h))
    assert out.get(eid) is None
    # one coldkey answering keeps it; too few callers decides nothing
    for keep in (M.Health(eligible=5, answered=1), M.Health(eligible=1, answered=0)):
        assert M.step(s, M.StepInputs(listing=lst, health={eid: keep})).get(eid) is not None


def test_health_from_votes_counts_coldkeys_not_calls():
    class V:
        def __init__(self, e, ck, failed):
            self.entry, self.coldkey, self.failed = e, ck, failed
    votes = ([V("a@high", "ck1", True)] * K.HEALTH_MIN_CALLS
             + [V("a@high", "ck2", True)] * K.HEALTH_MIN_CALLS
             + [V("b@high", "ck1", False)] * K.HEALTH_MIN_CALLS
             + [V("b@high", "ck2", True)] * (K.HEALTH_MIN_CALLS - 1))
    h = M.health_from_votes(votes, ["a@high", "b@high", "c@high"])
    assert h["a@high"] == M.Health(eligible=2, answered=0)
    assert h["b@high"] == M.Health(eligible=1, answered=1)
    assert h["c@high"] == M.Health()


# --- proposer cooldown -----------------------------------------------------------------------


def _join(s, lst, model, coldkey, key=b"k"):
    lst = dict(lst, **{model: listed(model)})
    r = M.step_detail(s, M.StepInputs(listing=lst, order_key=key,
                                      proposals=[M.Proposal(model, "high", coldkey, "hk")]))
    return r, lst


def test_an_entry_failing_health_soon_after_joining_cools_its_proposer():
    s, lst = make_state(4)
    r, lst = _join(s, lst, "new/x", "ckP")
    s = r.state
    eid = "new/x@high"
    assert s.get(eid).proposer == "ckP"
    dead = {eid: M.Health(eligible=3, answered=0)}
    s = M.step(s, M.StepInputs(listing=lst, health=dead))
    assert s.get(eid) is None
    assert dict(s.cooldowns)["ckP"] == s.epoch + K.PROPOSAL_COOLDOWN_EPOCHS
    # the cooling coldkey's next proposal is refused; another coldkey's is not
    r2, _ = _join(s, lst, "new/y", "ckP")
    assert r2.state.get("new/y@high") is None
    assert M.Event("refused", "new/y@high", M.REFUSE_COOLDOWN) in r2.events
    r3, _ = _join(s, lst, "new/y", "ckQ")
    assert r3.state.get("new/y@high") is not None


def test_cooldown_runs_out_and_leaves_the_state():
    s, lst = make_state(4)
    s = replace(s, cooldowns=(("ckP", s.epoch + 2),))
    s1 = M.step(s, M.StepInputs(listing=lst))
    assert dict(s1.cooldowns) == {"ckP": s.epoch + 2}
    s2 = M.step(s1, M.StepInputs(listing=lst))
    assert s2.cooldowns == ()
    # until is the first epoch the coldkey's entry may join
    r, _ = _join(s, lst, "new/x", "ckP")
    assert r.state.get("new/x@high") is None
    r, _ = _join(s1, lst, "new/x", "ckP")
    assert r.state.get("new/x@high") is not None


def test_a_late_health_failure_cools_nobody():
    s, lst = make_state(4)
    r, lst = _join(s, lst, "new/x", "ckP")
    s = r.state
    for _ in range(K.PROPOSAL_HEALTH_EPOCHS):
        s = M.step(s, M.StepInputs(listing=lst))
    s = M.step(s, M.StepInputs(listing=lst, health={"new/x@high": M.Health(3, 0)}))
    assert s.get("new/x@high") is None and s.cooldowns == ()


# --- joins and displacement ------------------------------------------------------------------


def test_a_join_takes_a_free_place_priced_from_the_listing():
    s, lst = make_state(10)
    r, _ = _join(s, lst, "new/x", "ckP")
    e = r.state.get("new/x@high")
    assert (e.price_in, e.price_out, e.joined_epoch) == (1_000_000, 4_000_000, s.epoch + 1)
    assert e.out_mean == M.join_out_mean(s.entries)
    assert len(r.state.entries) == 11


def test_a_full_menu_displaces_the_entry_with_the_fewest_holder_picks():
    s, lst = make_state(K.MENU_CAP)
    picks = {e.id: 10 + i for i, e in enumerate(s.entries)}
    victim = s.entries[7].id
    picks[victim] = 3
    lst = dict(lst, **{"new/x": listed("new/x")})
    r = M.step_detail(s, M.StepInputs(listing=lst, order_key=b"k", holder_picks=picks,
                                      proposals=[M.Proposal("new/x", "high", "ckP")]))
    assert r.state.get(victim) is None and r.state.get("new/x@high") is not None
    assert len(r.state.entries) == K.MENU_CAP
    assert M.Event("retired", victim, M.REASON_DISPLACED) in r.events


def test_displacement_ties_go_to_the_earliest_joined_then_id():
    s, lst = make_state(K.MENU_CAP)
    es = list(s.entries)
    es[5] = replace(es[5], joined_epoch=0)
    es = [replace(e, joined_epoch=1) if i != 5 else e for i, e in enumerate(es)]
    s = replace(s, entries=tuple(es))
    lst = dict(lst, **{"new/x": listed("new/x")})
    # the window has holder picks (on another entry): ties among the unpicked ones
    busy = {es[0].id: 3}
    out = M.step(s, M.StepInputs(listing=lst, proposals=[M.Proposal("new/x", "high", "c")],
                                 holder_picks=busy))
    assert out.get(es[5].id) is None


def test_a_quiet_window_displaces_nothing():
    """No holder exam pick in the window (no holder examined, as at activation): a join that
    needs a place waits instead of removing entries by id order."""
    s, lst = make_state(K.MENU_CAP)
    lst = dict(lst, **{"new/x": listed("new/x")})
    res = M.step_detail(s, M.StepInputs(listing=lst,
                                        proposals=[M.Proposal("new/x", "high", "c")]))
    assert res.state.ids() == s.ids()
    assert [(e.kind, e.detail) for e in res.events] == [("refused", M.REFUSE_NO_PLACE)]
    # a menu with room still admits it
    small, lst2 = make_state(K.MENU_CAP - 1)
    lst2 = dict(lst2, **{"new/x": listed("new/x")})
    out = M.step(small, M.StepInputs(listing=lst2, proposals=[M.Proposal("new/x", "high", "c")]))
    assert "new/x@high" in out.ids()


def test_no_displacement_without_a_join():
    s, lst = make_state(K.MENU_CAP)
    out = M.step(s, M.StepInputs(listing=lst, holder_picks={e.id: 0 for e in s.entries}))
    assert out.ids() == s.ids()


def test_shielded_entries_are_never_displaced():
    s, lst = make_state(K.MENU_CAP)
    es = list(s.entries)
    # every entry but one is new (shielded) except the most picked one
    shielded = [replace(e, proposer="ck", joined_epoch=s.epoch - 1) for e in es[:-1]]
    s = replace(s, entries=tuple(sorted(shielded[:K.SHIELD_MAX] + es[K.SHIELD_MAX:],
                                        key=lambda e: e.id)))
    picks = {e.id: (0 if e.proposer else 100) for e in s.entries}
    picks[s.entries[-1].id] = 50
    lst = dict(lst, **{"new/x": listed("new/x")})
    r = M.step_detail(s, M.StepInputs(listing=lst, holder_picks=picks,
                                      proposals=[M.Proposal("new/x", "high", "c")]))
    # the shield cap is reached: the join waits rather than displace a shielded entry
    assert r.state.get("new/x@high") is None
    assert M.Event("refused", "new/x@high", M.REFUSE_NO_PLACE) in r.events


def test_unshielded_least_picked_entry_leaves_even_when_shielded_ones_have_fewer_picks():
    s, lst = make_state(K.MENU_CAP)
    es = list(s.entries)
    es[0] = replace(es[0], proposer="ck", joined_epoch=s.epoch - 1)     # shielded, 0 picks
    s = replace(s, entries=tuple(es))
    picks = {e.id: 5 for e in es}
    picks[es[0].id] = 0
    picks[es[9].id] = 1
    lst = dict(lst, **{"new/x": listed("new/x")})
    out = M.step(s, M.StepInputs(listing=lst, holder_picks=picks,
                                 proposals=[M.Proposal("new/x", "high", "c")]))
    assert out.get(es[0].id) is not None and out.get(es[9].id) is None


def test_at_most_two_joins_per_epoch_in_keyed_order():
    s, lst = make_state(5)
    props = [M.Proposal(f"new/m{i}", "high", f"ck{i}") for i in range(5)]
    lst = dict(lst, **{p.model: listed(p.model) for p in props})
    r = M.step_detail(s, M.StepInputs(listing=lst, order_key=b"block-a", proposals=props))
    joined = [e.id for e in r.events if e.kind == "joined"]
    assert len(joined) == K.JOINS_PER_EPOCH
    order = [p.id for p in M.admission_order(b"block-a", props)]
    assert joined == order[:2]
    # the order is the block's, not the proposals' order of arrival
    r2 = M.step_detail(s, M.StepInputs(listing=lst, order_key=b"block-a",
                                       proposals=list(reversed(props))))
    assert r2.state == r.state


def test_a_refused_proposal_does_not_use_a_join():
    s, lst = make_state(5)
    props = [M.Proposal("bad/m", "high", "ck0"), M.Proposal("new/a", "high", "ck1"),
             M.Proposal("new/b", "low", "ck2")]
    lst = dict(lst, **{"bad/m": listed("bad/m", ctx=1000), "new/a": listed("new/a"),
                       "new/b": listed("new/b")})
    out = M.step(s, M.StepInputs(listing=lst, proposals=props))
    assert {"new/a@high", "new/b@low"} <= set(out.ids()) and "bad/m@high" not in out.ids()


def test_an_entry_on_the_menu_or_proposed_twice_joins_once():
    s, lst = make_state(5)
    on = s.entries[0]
    props = [M.Proposal(on.model, "high", "ck0"), M.Proposal("new/a", "high", "ck1"),
             M.Proposal("new/a", "high", "ck2")]
    lst = dict(lst, **{"new/a": listed("new/a")})
    r = M.step_detail(s, M.StepInputs(listing=lst, proposals=props))
    assert [e.id for e in r.events if e.kind == "joined"] == ["new/a@high"]
    assert M.Event("refused", on.id, M.REFUSE_ON_MENU) in r.events


def test_efforts_of_one_model_are_separate_entries():
    s, lst = make_state(5)
    m = s.entries[0].model
    out = M.step(s, M.StepInputs(listing=lst, proposals=[M.Proposal(m, "max", "ck")]))
    assert f"{m}@high" in out.ids() and f"{m}@max" in out.ids()


def test_measured_answer_lengths_move_out_mean():
    s, lst = make_state(5)
    eid = s.entries[2].id
    out = M.step(s, M.StepInputs(listing=lst, out_means={eid: 1_234_567}))
    assert out.get(eid).out_mean == 1_234_567

    class V:
        def __init__(self, t, failed=False):
            self.entry, self.failed, self.completion_tokens = eid, failed, t
    votes = [V(100)] * (K.OUT_MEAN_MIN_CALLS - 1) + [V(201), V(10**9, True)]
    got = M.out_means_from_votes(votes)
    assert got == {eid: (1000 * (100 * (K.OUT_MEAN_MIN_CALLS - 1) + 201) * 2
                         + K.OUT_MEAN_MIN_CALLS) // (2 * K.OUT_MEAN_MIN_CALLS)}
    assert M.out_means_from_votes(votes[:5]) == {}


def test_the_step_is_deterministic_and_canonical():
    s, lst = make_state(K.MENU_CAP)
    props = [M.Proposal(f"new/m{i}", "high", f"ck{i}") for i in range(4)]
    lst = dict(lst, **{p.model: listed(p.model) for p in props})
    inp = M.StepInputs(listing=lst, order_key=b"\x01" * 32, proposals=props,
                       holder_picks={e.id: i for i, e in enumerate(s.entries)})
    a, b = M.step(s, inp), M.step(M.from_json(M.canonical_json(s)), inp)
    assert M.canonical_json(a) == M.canonical_json(b)
