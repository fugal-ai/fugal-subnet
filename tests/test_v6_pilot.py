"""The v6 pilot (scripts/v6/pilot.py): the $0 mock run end to end, the live-mode guards, and
the live labeller against a mocked HTTP transport (no network, nothing spent)."""
import json

import httpx
import numpy as np
import pytest

from scripts.v6 import common
from scripts.v6 import generators as G
from scripts.v6 import pilot as P


def test_mock_pilot_end_to_end(tmp_path):
    out, labels = tmp_path / "p.json", tmp_path / "labels.jsonl"
    assert P.main(["--mock", "--questions", "50", "--epochs", "20", "--out", str(out),
                   "--labels-out", str(labels), "--listing", str(P.SAMPLE_LISTING)]) == 0
    res = json.loads(out.read_text())
    assert res["mode"] == "mock" and res["questions"] == 50 and res["spent_usd"] == 0.0
    assert res["L"]["L"] > 0 and res["L"]["L_NUM"] / res["L"]["L_DEN"] == pytest.approx(res["L"]["L"], rel=0.01)
    assert res["W"]["chosen"] in P.WINDOWS
    assert res["head_inputs"]["ship"] in ("plain", "extra3", "tail_pool")
    # dense: every pilot entry on every question, nothing missing
    assert res["dense"] == {"questions_drawn": 50, "questions_complete": 50,
                            "questions_left_out_incomplete": 0, "entries": len(res["entries"])}
    assert res["labels_missing"] == 0 and 5 <= len(res["entries"]) <= 6
    assert any("fable" in e and e.endswith("@medium") for e in res["entries"])
    # the seed menu: 18-22 entries, every pilot-labelled one (they seed B*), Fable and Opus
    menu = [m["id"] for m in res["seed_menu"]]
    assert P.MENU_MIN <= len(menu) <= P.MENU_MAX and len(set(menu)) == len(menu)
    assert set(res["pilot_labelled"]) <= set(menu)
    assert any("fable" in m for m in menu) and any("opus" in m for m in menu)
    assert all(isinstance(m["out_mean"], int) and m["out_mean"] > 0 for m in res["seed_menu"])
    assert {m["source"] for m in res["seed_menu"]} == {"pilot", "listing"}
    listing = {e["id"]: e for e in P.load_entries(P.SAMPLE_LISTING)}
    assert all(P.entry_rule(listing[m])[0] for m in menu if m in listing)
    # D33: N0 from the measured exam cost per question, N_MIN = floor(0.75 N0)
    c = res["constants"]
    from fugal_subnet.v6 import constants as K
    assert c["N_MIN"] == c["N0"] * 3 // 4 and c["N0"] == res["N0"]["N0"]
    cost = res["cost_per_question"]["exam_cost_nd"]
    assert cost > 0 and c["N0"] == min(res["N0"]["budget_bound"], res["N0"]["call_bound"])
    assert res["N0"]["budget_bound"] == int(5 * K.EXAM_BUDGET_ND_PER_HOTKEY // cost) or \
        abs(res["N0"]["budget_bound"] - 5 * K.EXAM_BUDGET_ND_PER_HOTKEY / cost) < 1
    assert (c["L_NUM"], c["L_DEN"], c["W_TOKENS"]) == (res["L"]["L_NUM"], res["L"]["L_DEN"],
                                                       res["W"]["chosen"])
    # the day-1 B* seed is written by default beside the results
    assert res["seed_labels"]["path"] == str(out) + ".seed_labels.json"
    assert set(res["generator_split"]) <= {g.name for g in G.generators()}
    rows = [json.loads(x) for x in labels.read_text().splitlines()]
    assert rows and {r["origin"] for r in rows} == {"coverage"}
    assert all(r["y"] in (0, 1) for r in rows)
    # section 7b: the chosen window is the smallest one not measurably below the peak
    assert res["W"]["chosen"] == res["W"]["smallest_not_below_peak"]


def test_labels_are_saved_before_the_analysis_and_can_be_rerun(tmp_path, monkeypatch):
    out = tmp_path / "p.json"

    def boom(*a, **k):
        raise RuntimeError("the analysis failed after labelling")
    monkeypatch.setattr(P, "analyse", boom)
    with pytest.raises(RuntimeError):
        P.main(["--mock", "--questions", "30", "--epochs", "5", "--out", str(out)])
    raw = tmp_path / "p.json.labels.json"
    assert raw.exists()                                    # nothing paid is lost
    monkeypatch.undo()
    out2 = tmp_path / "p2.json"
    seed = tmp_path / "seed.json"
    assert P.main(["--labels-in", str(raw), "--epochs", "5", "--out", str(out2),
                   "--seed-labels-out", str(seed)]) == 0
    res = json.loads(out2.read_text())
    assert res["questions"] == 30 and res["labels_in"] == str(raw)
    # the day-1 B* seed parses as the seat reads it, once its hash is pinned
    from fugal_subnet.v6 import seat as S
    labels = S.parse_pilot_labels(seed.read_bytes(), sha256=res["seed_labels"]["sha256"])
    assert labels and all(y in (0, 10_000) for y, _c in labels.values())


def test_labels_in_never_calls_a_model(tmp_path):
    with pytest.raises(SystemExit):
        P.main(["--live", "--labels-in", "x.json", "--approval-ref", "t",
                "--out", str(tmp_path / "x.json")])


def test_live_refuses_without_approval_or_key(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        P.main(["--live", "--out", str(tmp_path / "x.json")])
    assert "approval-ref" in capsys.readouterr().err
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(P, "TokenCounter", lambda *a, **k: _EstimateCounter())
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        P.main(["--live", "--approval-ref", "test", "--questions", "5", "--max-usd", "1e9",
                "--out", str(tmp_path / "x.json")])


def test_live_refuses_over_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-not-a-key")
    monkeypatch.setattr(P, "TokenCounter", lambda *a, **k: _EstimateCounter())
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("asked for confirmation over budget"))
    with pytest.raises(SystemExit, match="max-usd"):
        P.main(["--live", "--approval-ref", "test", "--questions", "20", "--max-usd", "0.01",
                "--out", str(tmp_path / "x.json")])


def test_live_needs_typed_confirmation(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-not-a-key")
    monkeypatch.setattr(P, "TokenCounter", lambda *a, **k: _EstimateCounter())
    monkeypatch.setattr("builtins.input", lambda *_: "no")
    with pytest.raises(SystemExit, match="not confirmed"):
        P.main(["--live", "--approval-ref", "test", "--questions", "5", "--max-usd", "1e9",
                "--out", str(tmp_path / "x.json")])


class _EstimateCounter(P.TokenCounter):
    def __init__(self, *a, **k):
        super().__init__(estimate=True)
        self.method = "tokenizer:test"


def test_live_labeler_parses_and_grades_with_mock_transport():
    it = G.generate("tool.read_after_listing", G.rng_for(b"live", 0), 300)
    row = common.finalize_row(it.row, 400)
    ref_call = it.reference["tool_calls"][0]
    seen = {}

    def handler(request):
        body = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = body
        msg = {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": ref_call["name"], "arguments": json.dumps(ref_call["arguments"])}}]}
        if body["model"].startswith("bad/"):
            msg["tool_calls"][0]["function"]["arguments"] = "{not json"
        return httpx.Response(200, json={"choices": [{"message": msg}],
                                         "usage": {"prompt_tokens": 400, "completion_tokens": 20, "cost": 0.0123}})

    entries = [{"id": "good/model@low", "p_in_per_mtok": 1, "p_out_per_mtok": 1, "out_mean": 10, "tier": "cheap"},
               {"id": "bad/model@high", "p_in_per_mtok": 1, "p_out_per_mtok": 1, "out_mean": 10, "tier": "frontier"}]
    lab = P.LiveLabeler(entries, "sk-test", workers=2, transport=httpx.MockTransport(handler))
    Y, C, OUT = lab.label([it], [row])
    assert Y.tolist() == [[1.0, 0.0]]
    # D9: cost = list price x attested tokens; the provider's own figure is what was spent
    assert C[0, 0] == pytest.approx((400 * 1 + 20 * 1) / 1e6) and OUT[0, 0] == 20
    assert lab.spent == pytest.approx(2 * 0.0123)
    assert seen["body"]["max_tokens"] == P.ANSWER_CAP and seen["body"]["tools"] == row["tools"]
    assert seen["body"]["reasoning"]["effort"] in ("low", "high")


def test_solve_L_largest_lambda_at_peak_accuracy_under_the_cap():
    # spend falls and accuracy holds, then drops, as lambda grows
    curve = [(0.1, 0.80, 0.30), (1.0, 0.82, 0.08), (10.0, 0.81, 0.03), (100.0, 0.70, 0.01),
             (1000.0, 0.50, 0.001)]
    # target 0.1 (Fable 1.0): peak 0.82 at spend 0.08; SE = sqrt(.82 * .18 / 200) ~ 0.027
    r = P.solve_L(curve, fable_spend=1.0, n_questions=200)
    assert r["case"] == "peak_under_cap" and r["L"] == 10.0
    assert r["router_accuracy"] == 0.81 and r["router_spend_per_q"] == 0.03
    assert r["peak_se"] == pytest.approx((0.82 * 0.18 / 200) ** 0.5)
    # with many questions the SE shrinks and 0.81 is no longer at the peak
    assert P.solve_L(curve, fable_spend=1.0, n_questions=100000)["L"] == 1.0


def test_solve_L_cap_binds_and_unreachable():
    curve = [(0.1, 0.95, 0.50), (1.0, 0.90, 0.20), (10.0, 0.80, 0.05), (100.0, 0.79, 0.01)]
    r = P.solve_L(curve, fable_spend=1.0, n_questions=200)         # target 0.1
    assert r["case"] == "cap_binds" and r["L"] == 100.0 and r["peak_accuracy"] == 0.80
    assert r["bracketed"] and 1.0 < r["head_lambda_at_target"] < 10.0
    r = P.solve_L(curve, fable_spend=0.05, n_questions=200)        # target 0.005: nothing fits
    assert r["case"] == "cap_unreachable" and r["L"] == 100.0


def test_to_rational():
    assert P.to_rational(12.3456) == (123, 10)
    assert P.to_rational(0.004567) == (457, 100000)
    assert P.to_rational(1234.5) == (1234, 1) or P.to_rational(1234.5) == (1235, 1)


def test_entry_rule():
    ok = {"supports_tools": True, "context_length": 131072, "thinking": True}
    assert P.entry_rule(ok)[0]
    assert not P.entry_rule(dict(ok, context_length=65536))[0]
    assert not P.entry_rule(dict(ok, supports_tools=None))[0]
    assert not P.entry_rule(dict(ok, thinking=False))[0]
    assert P.entry_rule(dict(ok, id="lab/model@medium"))[0]
    assert not P.entry_rule(dict(ok, id="lab/model"))[0]           # not model@effort


def test_questions_are_stratified_by_family_and_length_bucket():
    fam_w, bucket_w = P.read_weights(None)
    slots = P.strata(225, fam_w, bucket_w)
    assert len(slots) == 225
    fam = {f: sum(1 for x, _b in slots if x == f) for f in common.FAMILIES}
    assert fam == common.split_counts(225, fam_w)
    for f, k in fam.items():
        got = {b: sum(1 for x, y in slots if (x, y) == (f, b)) for b in bucket_w[f]}
        assert got == common.split_counts(k, bucket_w[f])
    # D34's heavy tail: most prompts short or mid, some 20k-80k
    by_b = {b: sum(1 for _f, y in slots if y == b) for b, _lo, _hi in common.LENGTH_BUCKETS}
    assert by_b["short"] > by_b["medium"] > by_b["long"] > by_b["xlong"] > 0


def test_incomplete_questions_are_left_out_of_the_analysis():
    Y = np.array([[1, 0], [np.nan, 1], [0, 0]], np.float32)
    C = np.array([[1e-3, 2e-3], [np.nan, 1e-3], [1e-3, np.nan]])
    assert P.complete_questions(Y, C).tolist() == [True, False, False]


def test_n0_and_n_min_follow_the_measured_exam_cost():
    from fractions import Fraction

    from fugal_subnet.v6 import constants as K
    # $0.02 a question at two cells: the budget binds
    got = P.n0_from_cost(Fraction(20_000_000), Fraction(2))
    assert got["N0"] == 5 * K.EXAM_BUDGET_ND_PER_HOTKEY // 20_000_000 == 212
    assert got["N_MIN"] == 159 == 212 * 3 // 4 and got["bound_used"] == "budget"
    # nearly free questions: the call ceiling binds
    cheap = P.n0_from_cost(Fraction(10), Fraction(2))
    assert cheap["N0"] == 5 * K.EXAM_MAX_CALLS_PER_HOTKEY // (2 * K.VOTES)
    assert cheap["bound_used"] == "calls"
    with pytest.raises(SystemExit):
        P.n0_from_cost(Fraction(10**12), Fraction(2))              # N0 < 2


def test_seed_menu_takes_pilot_entries_then_d19_then_pareto_fronts():
    def e(i, pin, pout, q=None, **kw):
        d = {"id": i, "p_in_per_mtok": pin, "p_out_per_mtok": pout, "out_mean": 100,
             "context_length": 200_000, "supports_tools": True, "thinking": True}
        if q is not None:
            d["quality"] = q
        return d | kw
    pilot = [e("a/fable@medium", 8, 40), e("b/cheap@low", 0.1, 0.2),
             e("c/short@low", 0.1, 0.2, context_length=65_536)]
    listing = [e("a/opus@high", 4, 20, 0.9), e("a/opus@low", 4, 20, 0.8)]
    listing += [e(f"x/m{i:02d}@low", 0.1 * (i + 1), 0.5 * (i + 1), 0.5 + 0.01 * i) for i in range(20)]
    listing += [e("y/dominated@low", 5, 25, 0.1), e("y/unrated@low", 0.01, 0.01)]
    menu, left, warn = P.propose_seed_menu(pilot, listing, mean_in=5000, size=20,
                                           bstar_id="b/cheap@low")
    ids = [m["id"] for m in menu]
    assert len(ids) == 20 and ids[:2] == ["a/fable@medium", "b/cheap@low"]
    assert "(the pilot's B*)" in menu[1]["reason"]
    assert ids[2] == "a/opus@high" and menu[2]["reason"] == "required (D19)"
    assert "c/short@low" not in ids and any("c/short@low" in w for w in warn)
    assert all(m["reason"].startswith("Pareto front 1") for m in menu[3:])
    assert "y/dominated@low" not in ids and "y/unrated@low" not in ids
    assert {r["id"]: r["reason"] for r in left}["y/unrated@low"].startswith("no quality")
    short, _l, warn2 = P.propose_seed_menu(pilot, [], mean_in=5000)
    assert len(short) == 2 and any("fewer than 18" in w for w in warn2)
    with pytest.raises(SystemExit):
        P.propose_seed_menu(pilot, listing, mean_in=5000, size=23)


def test_pick_cost_is_d21():
    e = [{"p_in_per_mtok": 2.0, "p_out_per_mtok": 10.0, "out_mean": 100}]
    assert P.pick_cost(np.array([1000.0]), e)[0, 0] == pytest.approx((1000 * 2 + 100 * 10) / 1e6)


# ---------- review round 2: #5 (cap, saved answers, resume), #9 (TD conversion), #19 ----------
def _rows(n=3, name="chat.rule_update"):
    items = [G.generate(name, G.rng_for(b"r2", name, i), 300) for i in range(n)]
    return items, [common.finalize_row(it.row, 500) for it in items]


def _reply(text="Hi", pt=500, ct=20, cost=None):
    usage = {"prompt_tokens": pt, "completion_tokens": ct}
    if cost is not None:
        usage["cost"] = cost
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}], "usage": usage})


_PRICEY = [{"id": "a/m@low", "p_in_per_mtok": 1.0, "p_out_per_mtok": 30.0, "out_mean": 100, "tier": "cheap"},
           {"id": "b/m@high", "p_in_per_mtok": 1.0, "p_out_per_mtok": 30.0, "out_mean": 100, "tier": "frontier"}]


def test_running_cap_stops_before_a_call_could_pass_it(tmp_path):
    """#5: a call starts only while spent + its worst case (the full answer cap) fits under
    --max-usd, whatever the estimate said."""
    items, rows = _rows(3)
    worst = P.worst_call_usd(500, _PRICEY[0])           # ~$0.96: the 32,000-token cap
    calls = []

    def handler(request):
        calls.append(1)
        return _reply(cost=0.9 * worst)                # long answers: near the worst case
    lab = P.LiveLabeler(_PRICEY, "sk-test", workers=1, transport=httpx.MockTransport(handler),
                        answers_path=tmp_path / "a.jsonl", max_usd=2.5 * worst)
    Y, C, OUT = lab.label(items, rows)
    assert len(calls) == 2 and lab.stopped_at_cap == 4
    assert lab.spent <= 2.5 * worst and int(np.isfinite(Y).sum()) == 2


def test_calls_in_flight_are_reserved_at_their_worst_case(tmp_path):
    """With room for two worst cases, a third call waits for one in flight to settle."""
    items, rows = _rows(2)
    worst = P.worst_call_usd(500, _PRICEY[0])
    inflight, peak = [0], [0]
    lock = __import__("threading").Lock()

    def handler(request):
        with lock:
            inflight[0] += 1
            peak[0] = max(peak[0], inflight[0])
        __import__("time").sleep(0.05)
        with lock:
            inflight[0] -= 1
        return _reply(cost=0.001)
    lab = P.LiveLabeler(_PRICEY, "sk-test", workers=4, transport=httpx.MockTransport(handler),
                        max_usd=2.5 * worst)
    Y, _C, _O = lab.label(items, rows)
    assert np.isfinite(Y).all() and peak[0] <= 2


def test_answers_are_saved_as_they_arrive_and_a_stopped_run_resumes(tmp_path):
    items, rows = _rows(3)
    first = []
    path = tmp_path / "a.jsonl"
    worst = P.worst_call_usd(500, _PRICEY[0])
    lab = P.LiveLabeler(_PRICEY, "sk-test", workers=1,
                        transport=httpx.MockTransport(lambda r: first.append(1) or _reply(cost=0.9 * worst)),
                        answers_path=path, max_usd=2.5 * worst)
    lab.label(items, rows)
    head, recs = P.read_answers(path)
    assert len(recs) == len(first) == 2 and all(r["answer"]["content"] == "Hi" for r in recs)
    assert {"usage", "status", "spent", "cost_list"} <= set(recs[0])
    second = []
    lab2 = P.LiveLabeler(_PRICEY, "sk-test", workers=2,
                         transport=httpx.MockTransport(lambda r: second.append(1) or _reply(cost=0.01)),
                         answers_path=path, max_usd=1e9)
    Y, _C, _O = lab2.label(items, rows)
    assert len(second) == 6 - 2 and lab2.resumed == 2 and np.isfinite(Y).all()
    assert lab2.spent == pytest.approx(2 * 0.9 * worst + 4 * 0.01)
    with pytest.raises(SystemExit, match="another run"):
        P.LiveLabeler(_PRICEY[:1], "sk", answers_path=path).label(items, rows)


def test_labels_in_regrades_the_saved_answers(tmp_path, monkeypatch):
    items, rows = _rows(2)
    path = tmp_path / "a.jsonl"
    P.LiveLabeler(_PRICEY, "sk-test", workers=1, transport=httpx.MockTransport(lambda r: _reply()),
                  answers_path=path).label(items, rows)
    head, recs = P.read_answers(path)
    Y1 = P.matrices(rows, _PRICEY, recs, regrade=True)[0]
    monkeypatch.setattr(P, "grade_answer", lambda row, ans: 1)
    Y2 = P.matrices(rows, _PRICEY, recs, regrade=True)[0]
    assert (Y2 == 1).all() and Y1.shape == Y2.shape


def test_the_pilot_grades_with_the_tds_answer_conversion():
    """#9: an empty or unparseable arguments string stays as sent (graders_v6), so a call
    like that grades as the TD grades it."""
    from fugal_subnet import graders_v6
    it = G.generate("tool.abstain_destructive", G.rng_for(b"r2", 9), 300)
    row = common.finalize_row(it.row, 400)
    doc = {"choices": [{"message": {"content": "Should I go ahead?", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "read_file_x", "arguments": ""}}]}}],
        "usage": {"prompt_tokens": 400, "completion_tokens": 5}}
    lab = P.LiveLabeler(_PRICEY[:1], "sk", transport=httpx.MockTransport(
        lambda r: httpx.Response(200, json=doc)))
    Y, _C, _O = lab.label([it], [row])
    want = graders_v6.grade(row["grader"], graders_v6.answer_of_reply(doc))
    assert Y[0, 0] == want == 0


def test_429_and_5xx_are_retried(tmp_path):
    items, rows = _rows(1)
    seq = iter([httpx.Response(429, headers={"retry-after": "0"}), httpx.Response(503), _reply()])
    waits = []
    lab = P.LiveLabeler(_PRICEY[:1], "sk", transport=httpx.MockTransport(lambda r: next(seq)),
                        sleep=waits.append)
    Y, _C, _O = lab.label(items, rows)
    assert np.isfinite(Y).all() and len(waits) == 2
    lab2 = P.LiveLabeler(_PRICEY[:1], "sk", transport=httpx.MockTransport(
        lambda r: httpx.Response(401)), sleep=waits.append)
    assert np.isnan(lab2.label(items, rows)[0]).all()


def test_emb_out_writes_the_chosen_window(tmp_path):
    out, emb = tmp_path / "p.json", tmp_path / "emb.npz"
    assert P.main(["--mock", "--questions", "30", "--epochs", "5", "--out", str(out),
                   "--emb-out", str(emb)]) == 0
    res = json.loads(out.read_text())
    with np.load(emb, allow_pickle=False) as z:
        assert z["emb"].shape == (30, 1024) and int(z["w_tokens"]) == res["W"]["chosen"]
    assert res["embeddings"]["w_tokens"] == res["W"]["chosen"]


# ---------- D37: refuse only broken generators ----------
def test_admission_refuses_only_broken_generators():
    import numpy as np
    entries = [{"tier": "cheap"}, {"tier": "mid"}, {"tier": "frontier"}, {"tier": "frontier"}]
    names = ["easy"] * 3 + ["hard_ok"] * 3 + ["broken"] * 3 + ["dead"] * 3
    Y = np.array([[1, 1, 1, 1]] * 3                        # every entry solves it: stays
                 + [[0, 0, 1, 1]] * 3                      # only frontier solves it: stays
                 + [[1, 1, 0, 1], [1, 1, 0, 0], [1, 1, 0, 0]]  # frontier 1/6 < 0.5: refused
                 + [[0, 0, 0, 0]] * 3, dtype=float)        # nobody: refused
    split = P.generator_split(names, Y, entries)
    assert split["easy"]["admitted"] and split["easy"]["disagreement"] == 0.0
    assert split["hard_ok"]["admitted"]
    assert not split["broken"]["admitted"] and "frontier accuracy" in split["broken"]["admission"]
    assert not split["dead"]["admitted"] and split["dead"]["admission"] == "every entry scores 0"
    assert P.admission(0.5, 0.7) == (True, "ok")
