"""Protocol v6 end to end on a fake world: plans at the cutoff, TDs answering their assigned
cells, the epoch scored, the seat moving. A new model joins the menu and a head that uses it
takes the seat in the epoch the design says (section 8: proposed during E, on the menu of
E+1, examined in E+1, holding from the decision of E+1)."""
from __future__ import annotations

from fractions import Fraction

from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import dataset as D
from fugal_subnet.v6 import epoch as EP
from fugal_subnet.v6 import plan as P
from tests import v6_sim as sim

CHEAP, MID, NEW = "lab/cheap", "lab/mid", "lab/new"
A, B_, N = f"{CHEAP}@high", f"{MID}@high", f"{NEW}@high"


# The world was tuned at L = 12 answers per dollar. Prices scale by 12 / L, so every
# L x cost in the utility (and so every pick, B*, fill and take below) is the same at the
# release's L (the pilot's) as it was at 12: the same properties, tested at the real L.
def price(p: int) -> int:
    return max(1, round(Fraction(p) * 12 / K.L_RATE))


def make_world(**kw):
    listing = {CHEAP: sim.listed(CHEAP, price(40_000), price(160_000)),
               MID: sim.listed(MID, price(1_000_000), price(4_000_000))}
    truth = {CHEAP: {"tool": 0.30, "chat": 0.82}, MID: {"tool": 0.60, "chat": 0.82},
             NEW: {"tool": 0.97, "chat": 0.84}}
    menu = sim.seed_menu(listing, [{"id": A, "out_mean": 200_000},
                                   {"id": B_, "out_mean": 200_000}], epoch=0)
    ops = [(f"hk{i}", f"ck{i}") for i in range(6)]
    w = sim.World(truth=truth, listing=listing, menu=menu, operators=ops, **kw)
    pilot = sim.pilot_labels(w, [A, B_])
    w.carry = EP.initial_carry(1, pilot)
    return w


H1, H2, H3 = sim.head_hash("H1"), sim.head_hash("H2"), sim.head_hash("H3")


def test_bstar_exists_on_day_one_from_the_pilot_labels():
    w = make_world()
    built, *_ = w.plan_for(1)
    assert built.spec.bstar == B_            # the dearer, better-on-tools entry wins on u


def test_a_new_model_is_in_the_winning_head_in_the_expected_epoch():
    w = make_world()
    # H1 (ck1): tools to the mid model, chat to the cheap one. Committed before epoch 1.
    w.heads[H1] = ("ck1", "hk1", 10, {"tool": B_, "chat": A})
    w.recipe_for |= {H1, H2}
    r1 = w.step(1)
    assert r1.decision.event == "fill" and r1.carry.seat.holder.head == H1
    # its TD's recipe quote came with this epoch's proof: the first seat epoch is paid
    assert r1.decision.paid == (True, False, False)
    uid_hk1 = 2                                            # sorted operators: hk0 -> 1
    assert r1.weights == {0: Fraction(15, 100), uid_hk1: Fraction(85, 100)}
    assert r1.carry.recipes.get(H1) is not None
    assert r1.reveal["recipe_ciphertexts"] == {}           # not yet named in a slot by a plan
    r2 = w.step(2)
    assert r2.decision.event == "hold" and r2.decision.paid[0]
    assert r2.weights[uid_hk1] == Fraction(85, 100) and r2.weights[0] == Fraction(15, 100)
    # plan 2's roles are the revealed state before epoch 1 (an empty seat): no ciphertext
    assert r2.reveal["recipe_ciphertexts"] == {}
    assert r2.carry.recipes.get(H1) == r1.carry.recipes.get(H1)     # the first one stays
    r3 = w.step(3)
    # plan 3 names H1 the holder (epoch 1's revealed state): its TD sends the recorded ct
    assert set(r3.reveal["recipe_ciphertexts"]) == {H1}

    # During epoch 3 the new model is listed; ck2 proposes it and commits H2 before the
    # cutoff of epoch 4's plan.
    w.listing[NEW] = sim.listed(NEW, price(500_000), price(2_000_000))
    cut4 = P.cutoff_block(4, sim.BPE)
    w.proposals["hk2"] = (N, cut4 - 50)
    w.heads[H2] = ("ck2", "hk2", cut4 - 40, {"tool": N, "chat": A})
    assert r3.carry.seat.holder.head == H1
    assert N not in w.plans[3].menu.ids()
    r4 = w.step(4)
    assert N in w.plans[4].menu.ids()                      # joined at the cutoff of E=3
    assert H2 in w.plans[4].spec.picks                     # examined in E+1 = 4
    assert r4.decision.event == "take" and r4.carry.seat.holder.head == H2
    assert [s.head for s in r4.carry.seat.history] == [H1]
    # the new holder's recipe quote came with its proof: paid in its first epoch; H1 10%
    assert r4.decision.paid == (True, True, False)
    # plan 4's roles are epoch 2's revealed state: H1 the holder, its recorded ciphertext sent
    assert set(r4.reveal["recipe_ciphertexts"]) == {H1}
    r5 = w.step(5)
    assert r5.decision.paid[0] and r5.carry.seat.holder.head == H2
    assert r5.weights[3] == Fraction(85, 100)              # hk2 is uid 3
    assert sum(r5.weights.values()) == 1
    # winner-only publishing: H1 paid first in epoch 1, H2 in 4; hold of one epoch
    assert set(r5.due_heads) == {H1, H2}
    assert set(w.results[1].due_heads) == set()


def test_late_heads_are_not_in_the_plan():
    w = make_world()
    cut = P.cutoff_block(2, sim.BPE)
    w.heads[H1] = ("ck1", "hk1", 10, {"tool": B_, "chat": A})
    w.heads[H3] = ("ck3", "hk3", cut + 1, {"tool": B_, "chat": A})   # after the cutoff
    w.step(1)
    built, *_ = w.plan_for(2)
    assert H3 not in built.spec.picks and H1 in built.spec.picks
    assert H3 not in {h[0] for h in built.doc["heads"]}


def test_followers_recompute_the_plan_and_the_reveal_feeds_the_dataset():
    w = make_world()
    w.heads[H1] = ("ck1", "hk1", 10, {"tool": B_, "chat": A})
    w.step(1)
    built, inp, read, heads = w.plan_for(2)
    plan = P.parse(built.plan_bytes(), plan_sha256=built.plan_hash())
    rows = w.rows_of(built.doc["drawn"])
    avail = w.n_rows - w.cursor
    assert P.verify(plan, read, inp, heads, rows, w.picks, available=avail) == []
    # a follower that holds no earlier plan on the batch takes the plan's key and cursor
    fresh = P.PlanInputs(**{**inp.__dict__, "batch_key": "", "cursor": 0})
    assert P.verify(plan, read, fresh, heads, rows, w.picks, available=avail) == []
    # one whose place in the batch differs disagrees, by name
    off = P.PlanInputs(**{**inp.__dict__, "cursor": inp.cursor + 1})
    assert any("cursor" in d or "prefix" in d
               for d in P.verify(plan, read, off, heads, rows, w.picks, available=avail))
    # a follower whose seat state differs disagrees, by name
    other = P.PlanInputs(**{**inp.__dict__, "seat": EP.S.SeatState(
        epoch=0, holder=EP.S.Slot(H1, "ck1"), holder_since=0)})
    diffs = P.verify(plan, read, other, P.contenders(
        read, other.seat, owner_of=lambda h: (w.heads[h][0], w.heads[h][1]),
        first_block_of=lambda h: w.heads[h][2], is_copy=lambda *a: False,
        have=lambda h: True), rows, w.picks, available=avail)
    assert diffs
    res = w.results[1]
    rows_d, emb = D.build([res.reveal])
    assert rows_d and set(emb) == {r["qid"] for r in rows_d}
    assert {r["origin"] for r in rows_d} == {"exam", "coverage"}
    assert all(r["y"] in (0, 1) for r in rows_d)
    assert EP.carry_from_reveal(res.reveal) == res.carry


def test_an_offline_holder_keeps_the_seat_and_its_share_burns():
    w = make_world()
    w.heads[H1] = ("ck1", "hk1", 10, {"tool": B_, "chat": A})
    w.heads[H2] = ("ck2", "hk2", 20, {"tool": B_, "chat": A, "*": A})
    w.recipe_for |= {H1, H2}
    r1 = w.step(1)
    assert r1.carry.seat.holder.head == H1              # first in commit order fills
    w.drop.add("ck1")                                   # ck1 serves no proof in epoch 2
    r2 = w.step(2)
    assert r2.carry.seat.holder.head == H1              # it keeps the seat ...
    assert r2.decision.paid[0] is False                 # ... and its share burns
    assert all(uid != 2 for uid in r2.weights)          # hk1 (uid 2) gets nothing
    assert sum(r2.weights.values()) == 1
    w.drop.discard("ck1")
    r3 = w.step(3)
    assert r3.carry.seat.holder.head == H1 and r3.decision.paid[0] is True
