"""v0.12.0 fast joins (docs/INVARIANTS.md, "v0.12.0: a new entry is examined the epoch
after it joins"): the drawn coverage a newly full entry keeps until it has
PROPOSAL_USEFUL_MIN_PAIRS pairs (dense_coverage.keeps_drawn, td_v5.coverage_plan), held
exact on both sides (the real TD path and the validator's real check). No network, no
spend: fake model calls, a mock attestation."""
from __future__ import annotations

import dataclasses

import pytest

from fugal_subnet import dense_coverage
from fugal_subnet import menu_state as ms
from fugal_subnet.tee import td_v5
from tests import menu_fixtures as mf
from tests import test_v5_proof_e2e as e2e
from tests.test_harness_v4 import FIXTURE_IDS, HOTKEY

YOUNG = FIXTURE_IDS[2]               # lab-b/model-two: the e2e draw sends q10 to it


@pytest.fixture(autouse=True)
def _small_menus(monkeypatch):
    mf.allow_small_menus(monkeypatch)


# --- which entries keep their drawn coverage ---------------------------------------------


def test_keeps_drawn_is_provisional_or_newly_full_under_the_useful_pairs():
    n = ms.PROPOSAL_USEFUL_MIN_PAIRS
    seed = mf.entry(joined_epoch=50, scored_from=50, explore_pairs=0)
    young = mf.entry(joined_epoch=90, scored_from=92, explore_pairs=n - 1)
    grown = dataclasses.replace(young, explore_pairs=n)
    repinned = dataclasses.replace(young, rev=2)
    prov = mf.entry(joined_epoch=90, scored_from=ms.PROVISIONAL, explore_pairs=0)
    assert dense_coverage.keeps_drawn(prov)
    assert dense_coverage.keeps_drawn(young)
    assert not dense_coverage.keeps_drawn(grown)          # reached the useful pairs
    assert not dense_coverage.keeps_drawn(seed)           # never joined by a proposal
    assert not dense_coverage.keeps_drawn(repinned)       # a re-pin is not a new entry


def _young_state(explore_pairs=10):
    base = mf.state()
    entries = tuple(dataclasses.replace(e, joined_epoch=90, scored_from=92,
                                        explore_pairs=explore_pairs) if e.id == YOUNG else e
                    for e in base.entries)
    return dataclasses.replace(base, entries=entries)


def _with_previous(monkeypatch, previous):
    real = e2e._inputs
    monkeypatch.setattr(e2e, "_inputs", lambda pool, **over: real(pool, previous=previous, **over))


def _dense_spec(coverage):
    return dataclasses.replace(e2e._spec(), coverage=tuple(sorted(coverage)))


def test_a_newly_full_entry_keeps_its_drawn_cells_and_the_validator_expects_them(monkeypatch):
    _with_previous(monkeypatch, _young_state())
    dense = (("q11", FIXTURE_IDS[0], HOTKEY), ("q11", FIXTURE_IDS[1], HOTKEY))
    spec = _dense_spec(dense)
    proof, head, pool, state = e2e._td_proof(monkeypatch, spec)
    got = sorted((r.question_id, r.routed_model) for r in proof.exploration_results)
    # q11's drawn cell is on a seed entry (dropped); q10's on the young one (kept)
    assert got == sorted([("q11", FIXTURE_IDS[0]), ("q11", FIXTURE_IDS[1]), ("q10", YOUNG)])
    checked, exp = e2e._validator_check(monkeypatch, proof, head, pool, state, spec)
    assert exp.v4.coverage == {"q10": YOUNG}
    assert checked.status == "valid", checked


def test_a_grown_entry_is_back_to_dense_cells_only(monkeypatch):
    _with_previous(monkeypatch, _young_state(explore_pairs=ms.PROPOSAL_USEFUL_MIN_PAIRS))
    spec = _dense_spec((("q11", FIXTURE_IDS[0], HOTKEY),))
    proof, head, pool, state = e2e._td_proof(monkeypatch, spec)
    got = sorted((r.question_id, r.routed_model) for r in proof.exploration_results)
    assert got == [("q11", FIXTURE_IDS[0])]
    checked, _exp = e2e._validator_check(monkeypatch, proof, head, pool, state, spec)
    assert checked.status == "valid", checked


def test_a_drawn_cell_that_is_also_a_dense_cell_is_answered_once(monkeypatch):
    _with_previous(monkeypatch, _young_state())
    spec = _dense_spec((("q10", YOUNG, HOTKEY), ("q11", FIXTURE_IDS[0], HOTKEY)))
    proof, head, pool, state = e2e._td_proof(monkeypatch, spec)
    got = [(r.question_id, r.routed_model) for r in proof.exploration_results]
    assert sorted(got) == sorted([("q10", YOUNG), ("q11", FIXTURE_IDS[0])])
    checked, exp = e2e._validator_check(monkeypatch, proof, head, pool, state, spec)
    assert exp.v4.coverage == {}
    assert checked.status == "valid", checked


def test_without_a_dense_spec_the_drawn_coverage_is_unchanged(monkeypatch):
    """Before the v5.1.1 block a spec has no dense set: the whole draw, as before."""
    _with_previous(monkeypatch, _young_state())
    spec = e2e._spec()
    proof, head, pool, state = e2e._td_proof(monkeypatch, spec)
    assert sorted((r.question_id, r.routed_model) for r in proof.exploration_results) == \
        sorted(e2e.COVERAGE.items())
    dense, scattered = td_v5.coverage_plan(b"n", pool, set(), state, HOTKEY, spec=spec)
    assert dense == []


# --- the spec of E + SPEC_LAG is built on the post-join menu (v5_epoch.spec_menu_epoch) ---------

from fractions import Fraction  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from fugal_subnet import exam_v5, seat_v5, v5_epoch, v5_rules  # noqa: E402

BPE = v5_rules.BLOCKS_PER_EPOCH
H = "a" * 64


def test_the_spec_menu_is_one_gate_on_the_v511_block():
    lag = v5_epoch.SPEC_LAG
    assert lag == 2
    assert v5_epoch.spec_menu_epoch(302, None) == 300                # off: the deciding epoch's
    assert v5_epoch.spec_menu_epoch(302, 303 * BPE) == 300           # before the block
    assert v5_epoch.spec_menu_epoch(302, 302 * BPE) == 301           # from it (the spec's epoch)
    assert v5_epoch.spec_menu_epoch(400, 302 * BPE) == 399


def _menu(*entries):
    return SimpleNamespace(entries=[SimpleNamespace(id=i, provisional=p) for i, p in entries])


MENU_K = _menu(("m/full", False), ("m/other", False))                       # menu(E - 1)
MENU_POST_JOIN = _menu(("m/full", False), ("m/new", True), ("m/other", False))  # menu(E), joined


def _draft(monkeypatch, v511_block=None):
    """A spec draft whose one contender (the holder) carries a row for m/new
    and picks it wherever it is on the menu: a holder that prepared for the
    new model before it joined."""
    from fugal_subnet import menu_state

    monkeypatch.setattr(exam_v5, "exam_picks", lambda head, st, hidden: tuple(
        "m/new" if "m/new" in {e.id for e in st.entries} else "m/full" for _q in hidden))
    monkeypatch.setattr(menu_state, "pick_costs",
                        lambda st: {e.id: Fraction(1, 1000) for e in st.entries})
    monkeypatch.setattr(menu_state, "is_full", lambda en: not en.provisional)
    e = 300
    heads = {H: v5_epoch.HeadFacts(head=H, hotkey="hk-a", coldkey="ck-a",
                                   first_commit_block=10, last_seen=e, tie="4" * 64)}
    served = [v5_epoch.Served(H, 1, "hk-a", "ck-a", 10)] + [
        v5_epoch.Served("b" * 64, i, f"hk-v{i}", f"ck-v{i}", 10) for i in range(2, 6)]
    decision = seat_v5.SeatDecisionV5(e, "hold", H, None, (), ())
    kw = dict(epoch=e, nonce=b"n", decision=decision, heads=heads, served=served,
              loaded={H: object()}, hidden_of=lambda qs: list(qs),
              by_dataset={"d": [f"q{i}" for i in range(600)]}, weights_ppm={"d": 1_000_000},
              baseline="m/full", first_published=lambda q: None, v51_block=e * BPE,
              v511_block=v511_block)
    return kw


def test_next_spec_is_the_draft_on_the_menu_byte_for_byte(monkeypatch):
    kw = _draft(monkeypatch)
    whole, c1 = v5_epoch.next_spec(state_menu=MENU_K, **kw)
    split, c2 = v5_epoch.spec_on_menu(v5_epoch.spec_draft(**kw), MENU_K)
    assert whole.to_json() == split.to_json() and c1 == c2


def test_on_the_post_join_menu_the_new_entry_has_exam_cells_one_epoch_sooner(monkeypatch):
    """E joins m/new. Before the block the spec of E + 1 is built in E - 1 on
    menu(E - 1): no cell on m/new (first examined at E + 2). From the block it
    is built on menu(E), the join applied: the holder's picks of m/new are
    exam cells at E + 1."""
    kw = _draft(monkeypatch)
    draft = v5_epoch.spec_draft(**kw)
    before, _c = v5_epoch.spec_on_menu(draft, MENU_K)
    after, costs = v5_epoch.spec_on_menu(draft, MENU_POST_JOIN)
    assert before.epoch == after.epoch == 302
    assert not any(e == "m/new" for _q, e in before.cells)
    assert any(e == "m/new" for _q, e in after.cells)
    assert set(after.picks[H]) == {"m/new"} and "m/new" in costs
    # the draft's questions do not depend on the menu
    assert before.questions == after.questions


# --- the validator: the spec waits for the next epoch's menu ---------------------------------

def _score(monkeypatch, *, v511_block, tmp_path):
    from fugal_subnet import v5_node
    from neurons import validator

    seen = {}

    def on_menu(draft, menu):
        seen.setdefault("menus", []).append(menu)
        spec = exam_v5.ExamSpec(epoch=302, questions=("q1",), picks={}, baseline="m/full",
                                baseline_questions=(), cells=(), ring=(), assignment={})
        return spec, {"m/full": 1}

    monkeypatch.setattr(v5_epoch, "spec_draft", lambda **kw: "DRAFT")
    monkeypatch.setattr(v5_epoch, "spec_on_menu", on_menu)
    decision = SimpleNamespace(holder=None, fallback=None, history=(), payable=(), event="empty",
                               state=seat_v5.SeatStateV5())
    monkeypatch.setattr(v5_epoch, "score_epoch", lambda **kw: SimpleNamespace(
        decision=decision, heads={}, baseline="m/full", spec_baseline="m/full",
        reveal={"x": 1}, uids=[0], weights=[1.0]))
    node = v5_node.V5Node(str(tmp_path / "v5"), root=True)
    inputs = validator._V5Inputs(pool=[], gold={}, embeddings=None, exam_by_dataset={},
                                 weights_ppm={})
    scored, _u, _w, commit = validator._v5_score(
        node, epoch_index=300, nonce=b"\0" * 32, exam=(None, {}, "no spec"), state=MENU_K,
        verified_proofs={}, verified_heads={}, head_hashes={}, coldkey_of={},
        commit_blocks={}, v5_inputs=inputs, burn_uid=0, pooled=(), published=None,
        v511_block=v511_block)
    return scored, commit, node, seen


def test_before_the_block_the_spec_is_built_at_once_on_this_epochs_menu(monkeypatch, tmp_path):
    scored, commit, node, seen = _score(monkeypatch, v511_block=None, tmp_path=tmp_path)
    assert scored.finish_spec is None
    assert seen["menus"] == [MENU_K] and v5_epoch.SPEC_KEY in scored.reveal
    commit()
    assert 302 in node.specs


def test_from_the_block_the_spec_is_finished_on_the_next_menu(monkeypatch, tmp_path):
    scored, commit, node, seen = _score(monkeypatch, v511_block=302 * BPE, tmp_path=tmp_path)
    assert scored.finish_spec is not None and "menus" not in seen
    assert v5_epoch.SPEC_KEY not in scored.reveal
    nxt = SimpleNamespace(epoch=301, entries=MENU_POST_JOIN.entries)
    scored.finish_spec(nxt)
    assert seen["menus"] == [nxt] and v5_epoch.SPEC_KEY in scored.reveal
    commit()
    assert 302 in node.specs


def test_without_the_next_menu_there_is_no_spec(monkeypatch, tmp_path):
    scored, commit, node, seen = _score(monkeypatch, v511_block=302 * BPE, tmp_path=tmp_path)
    scored.finish_spec(None)
    scored.finish_spec(SimpleNamespace(epoch=300, entries=()))       # not menu(E + 1)
    assert "menus" not in seen and v5_epoch.SPEC_KEY not in scored.reveal
    commit()
    assert 302 not in node.specs


class _Chain:
    def __init__(self, block):
        self.block = block

    def get_current_block(self):
        self.block += 1
        return self.block


class _Node:
    def __init__(self, fail=0, state="S"):
        self.fail, self.state, self.calls = fail, state, []

    def at_boundary(self, epoch):
        self.calls.append(epoch)
        if self.fail:
            self.fail -= 1
            raise ConnectionError("chain read")
        return SimpleNamespace(state=self.state)


def test_the_next_menu_is_read_at_its_boundary_like_every_node(monkeypatch):
    from neurons import validator

    waited = []
    monkeypatch.setattr(validator, "wait_for_block", lambda st, b: waited.append(b))
    node = _Node(fail=1)
    assert validator._v5_spec_menu(node, _Chain(0), epoch=301, blocks_per_epoch=360,
                                   retry_s=0) == "S"
    assert waited == [301 * 360] and node.calls == [301, 301]
    # ten tries by default: five failures are survived, ten are not
    assert validator._v5_spec_menu(_Node(fail=5), _Chain(0), epoch=301, blocks_per_epoch=360,
                                   retry_s=0) == "S"
    assert validator._v5_spec_menu(_Node(fail=10), _Chain(0), epoch=301, blocks_per_epoch=360,
                                   retry_s=0) is None
    assert validator._v5_spec_menu(_Node(state=None), _Chain(0), epoch=301,
                                   blocks_per_epoch=360, retry_s=0) is None
    assert validator._v5_spec_menu(None, _Chain(0), epoch=301, blocks_per_epoch=360) is None


def test_the_loop_finishes_the_spec_after_the_joins_and_before_the_reveal():
    import inspect

    from neurons import validator

    src = inspect.getsource(validator)
    joins = src.index("_v4_join_step(subtensor=subtensor")
    finish = src.index("spec_pending(_v5_spec_menu(")
    root_reveal = src.index("reveal_ok = write_reveal(v4_deferred())")
    other_reveal = src.index("elif spec_pending is not None:\n                reveal_ok = write_reveal")
    assert joins < finish < root_reveal < other_reveal
    assert "if v4_deferred is None and spec_pending is None" in src
