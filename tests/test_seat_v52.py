"""Protocol v5.2's seat (seat_v5, v5_epoch.score_epoch, payout): the bar, its
warm-up, items against today's bar only, same-picks files, the clean window,
empty seats burning, the attack cases, and v5.2 off (or before its block)
byte for byte today's epoch."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from fractions import Fraction
from types import SimpleNamespace

import pytest

from fugal_subnet import exam_v5, payout, seat_v5, v5_epoch, v5_rules
from fugal_subnet.attacks import seat_v5_world as W
from fugal_subnet.exam_v5 import ExamSpec, Vote

BPE = v5_rules.BLOCKS_PER_EPOCH
S = seat_v5.SeatStateV5


# --- byte identity: a real-shaped v5.1 / v5.1.1 run ------------------------------------------
#
# Twelve epochs of score_epoch at v5.1 and v5.1.1 with refusals, timeouts, a
# refusing coldkey, a late entry, an update and a holder going offline. The
# digest below was computed with the base of this release (before any v5.2
# change) on the same inputs.

LEGACY_DIGEST = "b4067feddfeca2649243adae65fa95ba4654114b9b44b169cd388fe286f98713"
START = ["m/base", "m/good", "m/best"]


def _legacy_digest(extra_votes=None, extra_rules=None, extra_score=None, epochs=12):
    bpe = v5_rules.BLOCKS_PER_EPOCH
    entries = ["m/base", "m/best", "m/good", "m/new"]
    acc = {"m/base": (90, 30, 40), "m/good": (35, 90, 40), "m/best": (60, 60, 85),
           "m/new": (70, 70, 70)}
    cost = {"m/base": 900, "m/good": 2000, "m/best": 4100, "m/new": 1500}
    voters = [(f"hk-v{i}", f"ck-v{i}") for i in range(7)]

    def h(*p):
        return hashlib.sha256("|".join(map(str, p)).encode()).digest()

    def right(q, e):
        return int.from_bytes(h("r", q, e)[:2], "big") % 100 < acc[e][int(q.rsplit("-", 1)[1]) % 3]

    def pick_mixed(q):
        return ("m/base", "m/good", "m/best")[int(q.rsplit("-", 1)[1]) % 3]

    heads = {
        "a": ("ck-a", 101, 96 * bpe + 3, lambda q: "m/good" if q[-1] in "01234" else "m/best"),
        "b": ("ck-b", 102, 97 * bpe + 7, pick_mixed),
        "a2": ("ck-a", 103, 103 * bpe + 1, pick_mixed),
        "c": ("ck-c", 104, 104 * bpe + 2, lambda q: "m/best" if q[-1] in "0123456" else "m/new"),
    }
    hh = {n: hashlib.sha256(f"legacy:{n}".encode()).hexdigest() for n in heads}

    def outcome(epoch, ck, entry, q):
        x = int.from_bytes(h("o", epoch, ck, entry, q)[:2], "big") % 100
        if ck == "ck-v3" and entry == "m/new":
            return "refuse"
        if x < 4:
            return "timeout"
        if x < 7:
            return "refuse"
        return "answer"

    def result(epoch, ck, q, e, exam):
        how = outcome(epoch, ck, e, q)
        failed = how != "answer"
        return SimpleNamespace(
            question_id=q, routed_model=e, exam=exam, failed=failed,
            y=0 if failed else (10000 if right(q, e) else 0),
            latency_ms={"answer": 30_000, "timeout": 600_400, "refuse": 1_100}[how],
            not_started=None, provider_cost=None, cost_usd=0.0,
            prompt_tokens=0 if failed else cost[e], completion_tokens=0 if failed else 40)

    def tie_of(head, hotkey, block):
        return hashlib.sha256(f"tie|{head}|{hotkey}|{block}".encode()).hexdigest()

    v51 = 98 * bpe
    prices = {e: (1000, 20_000) for e in entries}
    ran = {e: (4000, 1000 * cost[e]) for e in entries}
    state, book, records, specs, out = seat_v5.SeatStateV5(), {}, [], {}, []
    baseline = "m/good"
    old = (seat_v5.N_MIN_V5_1, seat_v5.N0, v5_epoch.BASELINE_MIN_PAIRS)
    seat_v5.N_MIN_V5_1, seat_v5.N0, v5_epoch.BASELINE_MIN_PAIRS = 120, 120, 30
    try:
        for epoch in range(100, 100 + epochs):
            spec, costs = specs.pop(epoch, (None, {}))
            calls = {hk: [] for hk, _ in voters}
            ck_of = dict(voters)
            if spec is not None:
                for (q, e), hks in sorted(spec.assignment.items()):
                    for hk in hks:
                        calls[hk].append(result(epoch, ck_of[hk], q, e, True))
            for k in range(28):
                q = f"c{epoch}-{k}"
                for j, e in enumerate(entries):
                    hk, ck = voters[(k + j) % len(voters)]
                    calls[hk].append(result(epoch, ck, q, e, False))
            votes, cover = [], []
            for hk, ck in voters:
                ex, co = v5_epoch.votes_from_proof(
                    epoch, SimpleNamespace(hotkey=hk, results=calls[hk]), ck, prices=prices,
                    ran=ran, **(extra_votes or {}))
                votes += ex
                cover += co
            rec = v5_epoch.EpochRecord(
                epoch, spec, dict(costs), tuple(votes), tuple(cover),
                frozenset(v5_epoch.implausible(
                    votes, var_factor=v5_epoch.IMPLAUSIBLE_VAR_FACTOR_V5_1)))
            served = [v5_epoch.Served(hh[n], uid, f"hk-{n}", ck, block)
                      for n, (ck, uid, block, _p) in sorted(heads.items())
                      if block // bpe <= epoch and not (n == "a" and epoch >= 108)]
            rules = v5_epoch.WindowRules(epoch, v51, v511_block=v51, **(extra_rules or {}))
            res = v5_epoch.score_epoch(
                epoch=epoch, state=state, heads=book, record=rec, window=records,
                served=served, full_entries=[e for e in entries if e != "m/new" or epoch >= 104],
                stratum_of=lambda q: str(int(q.rsplit("-", 1)[1]) % 3), burn_uid=0,
                first_published=lambda q: int(q[1:].split("-", 1)[0]),
                v51_block=v51, nonce=f"n{epoch}".encode(), tie_of=tie_of, window_rules=rules,
                v511_block=v51, **(extra_score or {}))
            chosen = seat_v5.select(v5_epoch.contenders(res.heads, served, epoch),
                                    res.decision.holder, fallback=res.decision.fallback,
                                    rules=seat_v5.rules_for(epoch, v51))
            by_hash = {hh[n]: n for n in heads}
            target = epoch + 2
            pool = [f"q{target}-{j}" for j in range(70)]
            picks = {c.head: [heads[by_hash[c.head]][3](q) for q in pool] for c in chosen}
            nxt = exam_v5.build_spec(target, f"s{target}".encode(), picks, entries, pool,
                                     voters, res.spec_baseline or baseline,
                                     owners={c.head: c.coldkey for c in chosen}, v51=True)
            specs[target] = (nxt, dict(cost))
            state, book = res.decision.state, res.heads
            records.append(rec)
            out.append({"reveal": v5_epoch._jsonable(res.reveal), "uids": list(res.uids),
                        "weights": [repr(float(w)) for w in res.weights],
                        "baseline": res.baseline,
                        "events": res.decision.event})
    finally:
        seat_v5.N_MIN_V5_1, seat_v5.N0, v5_epoch.BASELINE_MIN_PAIRS = old
    blob = json.dumps(out, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest(), [o["events"] for o in out]


def _v52(block):
    return ({"v52_block": block, "provisional": ["m/new"]}, {"v52_block": block},
            {"v52_block": block, "v52_start": START})


def test_v52_off_is_todays_epoch_byte_for_byte():
    digest, events = _legacy_digest()
    assert digest == LEGACY_DIGEST and "fill" in events and "hold" in events
    assert _legacy_digest(*_v52(None))[0] == LEGACY_DIGEST


def test_v52_before_its_block_is_todays_epoch_byte_for_byte():
    assert _legacy_digest(*_v52(500 * BPE))[0] == LEGACY_DIGEST


def test_v52_from_its_block_warms_up_then_decides_against_the_bar():
    digest, events = _legacy_digest(*_v52(104 * BPE))
    assert digest != LEGACY_DIGEST
    assert events[:4] == ["empty", "empty", "empty", "fill"] and events[4] == "warmup"


# --- 8. empty and unpaid seats burn ----------------------------------------------------------

SH = (0.85, 0.10, 0.05)


def _pay(champion, history, serving, eligible, **kw):
    uids, ws = payout.seat_weights(champion, history, serving, set(eligible), shares=SH,
                                   paid_fraction=0.5, burn_uid=0, **kw)
    assert abs(sum(ws) - 1.0) < 1e-12
    return dict(zip(uids, ws))


def test_seat_weights_default_is_todays():
    serving = {"c": 5, "p1": 6, "p2": 7}
    assert _pay("c", ["p1"], serving, {"c"}) == _pay("c", ["p1"], serving, {"c"},
                                                      empty_to_champion=True)
    assert _pay("c", [], {"c": 5}, {"c"}) == pytest.approx({5: 0.5, 0: 0.5})


def test_an_empty_or_unpaid_seat_burns_its_share_from_v52():
    got = _pay("c", [], {"c": 5}, {"c"}, empty_to_champion=False)
    assert got == pytest.approx({5: 0.425, 0: 0.575})                 # seats 1 and 2 empty
    got = _pay("c", ["p1", "p2"], {"c": 5, "p1": 6, "p2": 7}, {"c", "p2"},
               empty_to_champion=False)
    assert got == pytest.approx({5: 0.425, 7: 0.025, 0: 0.55})          # p1 unpaid
    got = _pay("c", ["p1", "p2"], {"c": 5, "p1": 6, "p2": 7}, {"c", "p1", "p2"},
               empty_to_champion=False)
    assert got == pytest.approx({5: 0.425, 6: 0.05, 7: 0.025, 0: 0.5})  # shares unchanged


def test_seat_v5_weights_passes_the_flag():
    d = seat_v5.SeatDecisionV5(10, "hold", "c", 1, (), ("c",))
    uids, ws = seat_v5.weights(d, {"c": 5}, burn_uid=0)
    assert dict(zip(uids, ws)) == pytest.approx({5: 0.5, 0: 0.5})        # today: c takes all
    uids, ws = seat_v5.weights(d, {"c": 5}, burn_uid=0, empty_to_champion=False)
    assert dict(zip(uids, ws)) == pytest.approx({5: 0.425, 0: 0.575})


# --- 4/5. the seat state, the rules, the warm-up ---------------------------------------------


def test_the_bar_is_published_only_when_set():
    assert "bar" not in S("h", 1, ("p",), "f").to_reveal()
    st = S("h", 1, ("p",), "f", (), "m/strong")
    assert st.to_reveal()["bar"] == "m/strong"
    assert S.from_reveal(st.to_reveal()) == st
    assert S.from_reveal(S("h", 1).to_reveal()).bar is None
    for bad in (5, ""):
        with pytest.raises(ValueError):
            S.from_reveal({"holder": None, "holder_since": None, "history": [], "bar": bad})


def test_v52_rules_from_its_block_only():
    assert seat_v5.rules_for(10, None, None, None) is seat_v5.RULES_V5
    assert seat_v5.rules_for(10, 5 * BPE, None, None) is seat_v5.RULES_V5_1
    assert not seat_v5.rules_for(9, 5 * BPE, None, 10 * BPE).v52
    r = seat_v5.rules_for(10, 5 * BPE, None, 10 * BPE)
    assert r.v52 and r.v51


V52_RULES = dataclasses.replace(seat_v5.RULES_V5_1, v52=True)


def test_warmup_keeps_the_seat_and_pays_nobody():
    w = W.World()
    h = w.add(W.Head("holder", "ck-h", 10, 0.95))
    c = w.add(W.Head("challenger", "ck-c", 20, 0.99))
    state = S(h.hash, 90, ("old",), "fb", ("rv",))
    d = seat_v5.decide(state, 100, [x.contender() for x in (h, c)], w.items, w.baseline_items,
                       rules=V52_RULES, bar=None)
    assert d.event == "warmup" and d.payable == () and d.state == state
    assert d.evidence["burned"] and d.evidence["bar"] is None
    assert seat_v5.weights(d, {h.hash: 5}, burn_uid=0, empty_to_champion=False) == ([0], [1.0])
    # the same world with a bar decides as v5.1 does, and keeps the bar
    d2 = seat_v5.decide(S(h.hash, 90, ()), 100, [x.contender() for x in (h, c)], w.items,
                        w.baseline_items, rules=V52_RULES, bar="m/x")
    d1 = seat_v5.decide(S(h.hash, 90, ()), 100, [x.contender() for x in (h, c)], w.items,
                        w.baseline_items, rules=seat_v5.RULES_V5_1)
    assert (d2.event, d2.holder, d2.payable) == (d1.event, d1.holder, d1.payable)
    assert d2.state.bar == "m/x" and d1.state.bar is None and d2.evidence["rules"] == "v5.2"


def _t(n, acc, cost=1000):
    a = Fraction(acc)
    return {"n": n, "accuracy": a, "cost_nd": cost, "arena": v5_epoch._arena_exact(a, cost)}


def _step(bar, table, epoch=200, first=200, start=("m/a", "m/b"), full=None):
    return v5_epoch.bar_step(bar, table, epoch=epoch, first=first, start_entries=start,
                             full=full if full is not None else list(table))


def test_the_bar_waits_for_every_starting_entry_still_on_the_menu():
    table = {"m/a": _t(150, "0.8"), "m/b": _t(60, "0.7")}
    assert _step(None, table)[0] is None                              # m/b short of 100
    assert _step(None, table)[1]["waiting"] == ["m/b"]
    assert _step(None, table, full=["m/a"])[0] == "m/a"               # m/b left the menu
    table["m/b"] = _t(100, "0.7")
    assert _step(None, table)[0] == "m/a"


def test_the_bar_is_set_after_the_longest_warmup_and_never_waits_for_a_join():
    table = {"m/a": _t(150, "0.8"), "m/b": _t(10, "0.9"), "m/new": _t(5, "0.99")}
    last = 200 + v5_epoch.BAR_READY_MAX_EPOCHS_V5_2
    assert _step(None, table, epoch=last - 1)[0] is None
    assert _step(None, table, epoch=last)[0] == "m/a"
    # an entry that joined after R is not waited for
    t2 = {"m/a": _t(150, "0.8"), "m/b": _t(150, "0.7"), "m/new": _t(5, "0.99")}
    assert _step(None, t2)[0] == "m/a"
    # with nothing eligible the bar stays unset (and is set as soon as one is)
    assert _step(None, {"m/a": _t(5, "0.8")}, epoch=last + 3)[0] is None


def test_the_bar_moves_only_to_a_clearly_better_entry():
    # d^2 > 4 (a_t(1-a_t)/n_t + a_b(1-a_b)/n_b), exact Fractions
    bar_t = _t(400, "0.80")
    close = {"m/a": bar_t, "m/b": _t(400, "0.83")}
    far = {"m/a": bar_t, "m/b": _t(400, "0.90")}
    bar, doc = _step("m/a", close)
    assert bar == "m/a" and doc["event"] == "keep"
    assert Fraction(doc["lead_sq"]) <= Fraction(doc["need"])
    bar, doc = _step("m/a", far)
    assert bar == "m/b" and doc["event"] == "switch"
    t, b = far["m/b"], far["m/a"]
    d = t["arena"] - b["arena"]
    var = t["accuracy"] * (1 - t["accuracy"]) / 400 + b["accuracy"] * (1 - b["accuracy"]) / 400
    assert d * d > 4 * var and Fraction(doc["need"]) == 4 * var


def test_a_bar_that_is_no_longer_eligible_is_replaced_at_once():
    table = {"m/a": _t(150, "0.7"), "m/b": _t(150, "0.71")}
    assert _step("m/gone", table)[0] == "m/b"                         # off the menu
    assert _step("m/b", table, full=["m/a"])[0] == "m/a"
    assert _step("m/a", {"m/a": _t(50, "0.9"), "m/b": _t(150, "0.6")})[0] == "m/b"
    bar, doc = _step("m/a", {"m/a": _t(50, "0.9")})                   # nothing eligible
    assert bar == "m/a" and doc["event"] == "kept: nothing eligible"


def test_ties_at_the_top_go_to_the_lower_id():
    table = {"m/b": _t(150, "0.8"), "m/a": _t(150, "0.8")}
    assert _step(None, table)[0] == "m/a"


# --- 6. items against today's bar only -------------------------------------------------------


def _spec(epoch, baseline, picks, n=4):
    qs = tuple(f"q{epoch}-{i}" for i in range(n))
    return ExamSpec(epoch=epoch, questions=qs, picks={h: (p,) * n for h, p in picks.items()},
                    baseline=baseline, baseline_questions=qs if baseline else (),
                    cells=(), ring=(), assignment={})


def test_baseline_items_keep_only_specs_of_the_bar():
    specs = [_spec(1, "m/a", {"x": "m/a"}), _spec(2, "m/b", {"x": "m/b"}),
             _spec(3, "m/a", {"x": "m/a"}), _spec(4, "", {"x": "m/a"})]
    kw = dict(votes=[], x="x", exclude_coldkeys=frozenset(),
              mean_cost_nd={"x": 0, "m/a": 0, "m/b": 0}, stratum_of=lambda q: "s")
    assert len(exam_v5.baseline_items(specs, **kw)["s"]) == 12          # today: every baseline
    assert len(exam_v5.baseline_items(specs, **kw, only_baseline="m/a")["s"]) == 8
    assert len(exam_v5.baseline_items(specs, **kw, only_baseline="m/b")["s"]) == 4
    assert exam_v5.baseline_items(specs, **kw, only_baseline="") == {}


# --- 7. same-picks files ---------------------------------------------------------------------


def _facts(name, ck, block):
    return v5_epoch.HeadFacts(name, ck, f"hk-{name}", block, 100)


BOOK = {"old": _facts("old", "ck-a", 10), "new": _facts("new", "ck-a", 50 * BPE),
        "other": _facts("other", "ck-b", 20)}


def test_twins_need_one_owner_identical_picks_and_enough_shared_questions():
    n = v5_epoch.IDENTICAL_MIN_QUESTIONS_V5_2
    same = [_spec(e, "m/a", {"old": "m/a", "new": "m/a", "other": "m/a"}, n // 2)
            for e in (60, 61)]
    assert v5_epoch.twins(same, BOOK) == {"old": ("old", "new"), "new": ("old", "new")}
    assert v5_epoch.twins(same[:1], BOOK) == {}                          # n/2 < n questions
    differ = same + [_spec(62, "m/a", {"old": "m/a", "new": "m/b"}, 3)]
    assert v5_epoch.twins(differ, BOOK) == {}                            # one mismatch ends it
    one_q_off = [dataclasses.replace(same[0], picks={
        **same[0].picks, "new": ("m/b",) + same[0].picks["new"][1:]}), same[1]]
    assert v5_epoch.twins(one_q_off, BOOK) == {}


def test_a_twin_takes_the_old_files_picks_where_it_is_absent():
    n = v5_epoch.IDENTICAL_MIN_QUESTIONS_V5_2
    early = [_spec(e, "m/a", {"old": "m/b"}, 50) for e in (40, 41)]
    shared = [_spec(e, "m/a", {"old": "m/b", "new": "m/b"}, n // 2) for e in (60, 61)]
    groups = v5_epoch.twins(early + shared, BOOK)
    out, author = v5_epoch.alias_specs(early + shared, groups)
    assert out[0].picks["new"] == early[0].picks["old"] and author[(40, "new")] == "old"
    assert out[2] is shared[0] and (60, "new") not in author


def _cover(epoch, n=30):
    return tuple(Vote(epoch, f"c{epoch}-{k}", e, f"hk{k % 5}", f"ck{k % 5}", 10000 if k % 3 else 0,
                      100, False) for k in range(n) for e in ("m/a", "m/b"))


def test_a_same_picks_file_keeps_the_old_files_count_under_v52(monkeypatch):
    """The new file is judged on the old file's items (on the questions the
    old file's commit makes eligible), so a re-commit does not restart it."""
    n = v5_epoch.IDENTICAL_MIN_QUESTIONS_V5_2
    ring = [(f"hk{i}", f"ck{i}") for i in range(5)]

    def spec(e, heads, qn):
        pool = [f"q{e}-{i}" for i in range(qn)]
        return exam_v5.build_spec(e, f"s{e}".encode(), {h: ["m/b"] * qn for h in heads},
                                  ["m/a", "m/b"], pool, ring, "m/a", v51=True,
                                  owners={h: "ck-a" for h in heads})

    recs = []
    for e, heads, qn in ((40, ["old"], 60), (41, ["old"], 60),
                         (52, ["old", "new"], n // 2 + 5), (53, ["old", "new"], n // 2 + 5)):
        sp = spec(e, heads, qn)
        ck = dict(ring)
        votes = tuple(Vote(e, q, en, h, ck[h], 10000 if en == "m/b" else 0, 100, False)
                      for (q, en), hks in sp.assignment.items() for h in hks)
        recs.append(v5_epoch.EpochRecord(e, sp, {"m/a": 100, "m/b": 100}, votes, _cover(e)))
    rules = v5_epoch.WindowRules(60, BPE, v52_block=BPE)

    def count(v52):
        _items, base = v5_epoch.item_sources(recs, BOOK, lambda q: "s",
                                             W.published_epoch, rules=rules, v52=v52,
                                             bar="m/a" if v52 else None)
        return sum(len(v) for v in base("new").values()), sum(
            len(v) for v in base("old").values())
    new_off, old_off = count(False)
    new_on, old_on = count(True)
    assert new_off == 2 * (n // 2 + 5) and new_on == old_on == old_off == new_off + 120


def test_clean_window_ignores_records_before_r():
    R = 200
    old = v5_epoch.EpochRecord(R - 1, None, {}, (), _cover(R - 1, 90))
    new = v5_epoch.EpochRecord(R, None, {}, (), _cover(R, 30))
    kw = dict(state=S(), heads={}, served=[], full_entries=["m/a", "m/b"],
              stratum_of=lambda q: "s", burn_uid=0, first_published=lambda q: None,
              v51_block=BPE, nonce=b"n", tie_of=lambda h, hk, b: "0" * 64)
    rules = v5_epoch.WindowRules(R, BPE, v52_block=R * BPE)
    res = v5_epoch.score_epoch(epoch=R, record=new, window=[old], window_rules=rules,
                               v52_block=R * BPE, v52_start=["m/a", "m/b"], **kw)
    assert res.reveal["baseline_v5"]["table"]["m/a"]["n"] == 30           # R's record only
    assert res.decision.event == "warmup" and res.spec_baseline == "" and res.baseline == ""
    before = v5_epoch.score_epoch(epoch=R, record=new, window=[old],
                                  window_rules=v5_epoch.WindowRules(R, BPE), **kw)
    assert before.reveal["baseline_v5"]["table"]["m/a"]["n"] == 120
    assert before.spec_baseline == before.baseline == "m/a"
    with pytest.raises(ValueError, match="window_rules"):
        v5_epoch.score_epoch(epoch=R, record=new, window=[old],
                             window_rules=v5_epoch.WindowRules(R, BPE), v52_block=R * BPE, **kw)


# --- 9. the attack cases and the determinism stage -------------------------------------------


@pytest.mark.parametrize("name, fn", [(n, f) for n, f, _g, _i in W.SEAT_V52_ATTACKS],
                         ids=[n for n, *_ in W.SEAT_V52_ATTACKS])
def test_v52_attack_is_blocked(name, fn):
    held, detail = fn()
    assert held, detail


def test_the_v52_world_does_not_depend_on_input_order():
    a = json.dumps(W.determinism_v52(3), sort_keys=True)
    b = json.dumps(W.determinism_v52(3, perturb=True), sort_keys=True)
    assert a == b and hashlib.sha256(a.encode()).hexdigest()


def test_bar_and_payout_never_read_a_float():
    src = open(v5_epoch.__file__).read()
    body = src[src.index("def bar_step"):src.index("# --- heads")]
    assert "float" not in body.replace("no float", "")
    assert SimpleNamespace  # imported for the legacy world
