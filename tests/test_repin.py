"""v5.1: request updates (LIVE_MENU_V4.md 4.4). A proposal re-pinning an entry on the menu
to other hosts moves it one revision up; an id a health retirement left may come back
before its cooldown ends. Gated by ONE helper (menu_rules.repin_first_epoch); closed, every
verdict and every menu is v5's."""
from __future__ import annotations

import json

import pytest

from fugal_subnet import chain_proposals as cp
from fugal_subnet import menu_rules as mr
from fugal_subnet import menu_state as ms
from fugal_subnet import v5_rules
from tests import menu_fixtures as fx
from tests.test_v4_chain_proposals import _admit, _bytes, _proposal

ID = "lab-a/model-one@high"                 # on the fixture menu, hosts host-a/fp8 + host-b/fp8
OPEN = ms.with_v51(fx.PARAMS, request_updates_from=0)


def _repin(hk="hk-1", hosts=("host-c/fp8",)):
    return _proposal(hk, model="lab-a/model-one", effort="high", hosts=hosts)


def test_the_gate_is_one_helper_on_the_v511_block():
    bpe = v5_rules.BLOCKS_PER_EPOCH
    assert mr.repin_first_epoch(None) is None and not mr.repin_active(10**6, None)
    assert mr.repin_first_epoch(200 * bpe) == 200
    assert mr.repin_active(200, 200 * bpe) and not mr.repin_active(199, 200 * bpe)
    assert mr.repin_params(fx.PARAMS, None) is fx.PARAMS
    assert mr.repin_params(fx.PARAMS, 200 * bpe).request_updates_from == 200
    assert not ms.READER_PARAMS.request_updates(10**9)              # closed by default


def test_closed_a_repin_is_already_on_the_menu_as_in_v5():
    base = fx.wide_state(epoch=101)
    assert _admit(base, [_repin()]).considered[0].verdict == "refused:already_on_menu"


def test_open_a_repin_joins_and_moves_the_entry_one_revision_up():
    base = fx.wide_state(epoch=101)
    old = {e.id: e for e in base.entries}[ID]
    d = _admit(base, [_repin()], params=OPEN)
    assert d.considered[0].verdict == cp.JOINED
    after = ms.apply_joins(base, cp.new_entries(d), OPEN)
    new = {e.id: e for e in after.entries}[ID]
    assert new.rev == old.rev + 1 and new.provider_order == ("host-c/fp8",)
    assert (new.token_pairs, new.explore_pairs, new.pick) == (0, 0, None)
    assert (new.mean_in, new.mean_out, new.joined_epoch, new.scored_from) == (
        old.mean_in, old.mean_out, old.joined_epoch, old.scored_from)
    assert len(after.entries) == len(base.entries) and after.serial == base.serial + 1
    assert ID not in {p.id for p in after.provisional}
    with pytest.raises(ValueError):
        ms.apply_joins(base, cp.new_entries(d))                    # closed: refused


def test_a_same_host_proposal_is_no_update_and_one_update_per_id_per_epoch():
    base = fx.wide_state(epoch=101)
    same = _repin(hosts=("host-a/fp8", "host-b/fp8"))
    assert _admit(base, [same], params=OPEN).considered[0].verdict == "refused:already_on_menu"
    two = [_repin("hk-1"), _repin("hk-2", hosts=("host-d/fp8",))]
    verdicts = sorted(c.verdict for c in _admit(base, two, params=OPEN).considered)
    assert verdicts == sorted([cp.JOINED, "refused:already_on_menu"])


def test_every_node_rechecks_an_update_delta_with_the_same_params():
    base = fx.wide_state(epoch=101)
    raw = _bytes(json.loads(cp.delta_bytes(_admit(base, [_repin()], params=OPEN))))
    assert [n.request.id for n in cp.check_delta(base, raw, fx.ALLOW, params=OPEN)] == [ID]
    with pytest.raises(cp.DeltaRefused):
        cp.check_delta(base, raw, fx.ALLOW, params=fx.PARAMS)


def test_a_health_retirement_does_not_bar_the_id_when_open():
    rid = "lab-c/model-new@high"
    for reason, open_joins in ((ms.REASON_FAILING, True), (ms.REASON_GONE, True),
                               (ms.REASON_GATE_CATEGORY, False)):
        base = fx.wide_state(epoch=101, retired=(ms.Retired(rid, 90, reason, 138),))
        p = _proposal("hk-1")
        assert _admit(base, [p]).considered[0].verdict == "refused:entry_cooldown"
        got = _admit(base, [p], params=OPEN).considered[0].verdict
        assert got == (cp.JOINED if open_joins else "refused:entry_cooldown")
