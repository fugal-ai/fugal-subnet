"""Protocol v5.2's wording and pool: Fugal's own instruction templates (fugal_prompts_v5_2.json),
the stored pool every era is a view of, the eras' views, the frozen route_text and the remix
under the new wording. No network; the whole-pool check runs when a stored pool file is named
(FUGAL_TEST_POOL_V5_STORED, scripts/check_wording_v5_2.py)."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import string
from pathlib import Path

import pytest

from fugal_subnet import graders_arena as G
from fugal_subnet import task_profile, v5_rules
from fugal_subnet.benchmarks import arena_sets as A
from fugal_subnet.benchmarks import loader

ROOT = Path(__file__).resolve().parents[1]
BPE = v5_rules.BLOCKS_PER_EPOCH
B51 = 26750 * BPE
B52 = 26900 * BPE


def _check_script():
    spec = importlib.util.spec_from_file_location("check_wording_v5_2",
                                                  ROOT / "scripts" / "check_wording_v5_2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fields(tmpl: str) -> list[str]:
    out = []
    for _lit, f, _s, _c in string.Formatter().parse(tmpl):
        if f and f not in out:
            out.append(f)
    return out


OLD = A.prompts()
NEW = A.prompts_v5_2()


# --- the wording file ---------------------------------------------------------------------
def test_every_dataset_key_has_a_v5_2_template_with_the_same_placeholders():
    assert set(NEW) == set(OLD)
    for key, entry in OLD.items():
        if entry.get("prompt") is None:
            assert NEW[key]["prompt"] is None and NEW[key]["answer"] == "code"
            continue
        assert set(_fields(NEW[key]["prompt"])) == set(_fields(entry["prompt"])), key
        if "prompt_no_context" in NEW[key]:
            assert set(_fields(NEW[key]["prompt_no_context"])) == (
                set(_fields(entry["prompt"])) - {"Context"}), key


def test_a_template_with_a_context_has_a_no_context_form_except_wic():
    for key, entry in NEW.items():
        if entry["prompt"] and "{Context}" in entry["prompt"] and key != "SuperGLUE-Wic":
            assert "prompt_no_context" in entry, key


_CODES_BY_METRIC = {G.MCQ: {"letter"}, G.MATH: {"number"}, G.EXACT: {"text"},
                    G.METEOR: {"text", "translation"}, G.SG_CLOZE: {"option_text"},
                    G.SG_EXACT: {"entailment", "binary", "yesno"}, G.CODE: {"code"},
                    G.CHESS: {"letter", "move"}}


def test_each_template_asks_for_a_format_its_datasets_metric_parses():
    for key, entry in NEW.items():
        metric = G.METRIC_BY_DATASET[A.ra_dataset_of(key)]
        assert entry["answer"] in _CODES_BY_METRIC[metric], (key, metric, entry["answer"])
    assert NEW["ChessInstruct"]["answer"] == "move"
    assert NEW["ChessInstruct_mcq"]["answer"] == "letter"


def test_both_wordings_request_the_same_format_in_their_own_words():
    phrases = _check_script().FORMAT_PHRASES
    for key in NEW:
        code = NEW[key]["answer"]
        if code == "code":
            continue
        old_ph, new_ph = phrases[code]
        old = OLD[key]["prompt"].lower()
        for tmpl in (NEW[key]["prompt"], NEW[key].get("prompt_no_context") or ""):
            if not tmpl:
                continue
            rendered = tmpl.replace("{{", "{").replace("}}", "}").lower()
            assert "\\boxed{}" in rendered, key
            assert all(p in rendered for p in new_ph), (key, code)
        assert all(p.replace("{", "{{") in old or p in old for p in old_ph), (key, code)


def _literals(tmpl: str) -> list[str]:
    out = []
    for lit, _f, _s, _c in string.Formatter().parse(tmpl):
        for piece in lit.replace("\\n", "\n").split("\n"):
            piece = piece.strip()
            if len(piece) >= 12:
                out.append(piece)
    return out


def test_no_sentence_of_routerarenas_templates_is_reused():
    for key, entry in OLD.items():
        if entry.get("prompt") is None:
            continue
        mine = " ".join(t for t in (NEW[key]["prompt"], NEW[key].get("prompt_no_context"))
                        if t)
        for lit in _literals(entry["prompt"]):
            assert lit not in mine, (key, lit)


# --- rendering ----------------------------------------------------------------------------
def _old_route_text(row):
    """route_text as it was before v5.2: the template's placeholder order read from
    arena_prompts.json."""
    tmpl = OLD[A._template_key(row["ra_name"], bool(row["Options"]))]["prompt"]
    values = {"Context": row["Context"], "Question": row["Question"],
              "Options": "".join(f"{A._LETTERS[i] if i < 26 else '-'}. {o}\n"
                                 for i, o in enumerate(row["Options"])).rstrip("\n"),
              "Answer": ""}
    parts, seen = [], set()
    for _lit, field, _spec, _conv in string.Formatter().parse(tmpl):
        if field in values and field not in seen:
            seen.add(field)
            if values[field].strip():
                parts.append(values[field].strip("\n"))
    return A._cut("\n\n".join(parts))


def test_route_fields_are_frozen_to_routerarenas_template_order():
    want = {k: tuple(f for f in _fields(v["prompt"]))
            for k, v in OLD.items() if v.get("prompt") is not None}
    assert A._ROUTE_FIELDS == want


def _rows():
    out = []
    for key in sorted(OLD):
        if OLD[key].get("prompt") is None:
            continue
        name = {"GeoGraphyData": "GeoGraphyData_100k", "MMLUPro": "MMLUPro_law",
                "QANTA": "QANTA_History", "OpenTDB": "OpenTDB_History"}.get(key, key)
        opts = (["opt {a}", "x" * 30, "third"] if "{Options}" in OLD[key]["prompt"]
                or key in ("SuperGLUE-RC", "SuperGLUE-Wic") else [])
        for ctx in ("", "some context {here}\nline two"):
            out.append(A._row(name, "s", f"{key}-{len(ctx)}", "What is {x}?\nSecond line", "1",
                              context=ctx, options=opts))
    out.append(A._row("MMLUPro_law", "s", "many", "Q?", "3",
                      options=[f"o{i}" for i in range(30)]))
    out.append(A._row("NarrativeQA", "s", "long", "Q", "A", context="x" * 20000))
    return out


@pytest.mark.parametrize("row", _rows(), ids=lambda r: f"{r['ra_name']}-{r['source_id']}")
def test_route_text_is_unchanged_and_wording_free(row):
    assert A.route_text(row) == _old_route_text(row)
    key = A._template_key(row["ra_name"], bool(row["Options"]))
    for tmpl in (NEW[key]["prompt"], NEW[key].get("prompt_no_context")):
        for lit in _literals(tmpl or ""):
            assert lit not in A.route_text(row), (key, lit)


@pytest.mark.parametrize("row", _rows(), ids=lambda r: f"{r['ra_name']}-{r['source_id']}")
def test_v5_2_prompts_carry_the_same_content_in_the_new_wording(row):
    old, new = A.format_prompt(row), A.format_prompt(row, A.ERA_V5_2)
    assert old == A.format_prompt(row, A.ERA_V5_1) == A.format_prompt(row, A.ERA_V5)
    assert new != old
    key = A._template_key(row["ra_name"], bool(row["Options"]))
    if len(new) < 10000:
        assert A._escape_braces(row["Question"]) in new      # the values as RouterArena's
        if "{Options}" in NEW[key]["prompt"]:
            opts = A._escape_braces(A._options_str(row["Options"]).rstrip("\n"))
            assert opts in new and opts + "\n\n" in new
    if row["Context"] == "" and key != "SuperGLUE-Wic":
        assert "None" not in new
    for lit in _literals(OLD[key]["prompt"]):
        assert lit not in new, (key, lit)


def test_the_v5_2_wording_keeps_routerarenas_rendering_quirks_that_decide_content():
    rc = A._row("SuperGLUE-RC", "s", 2, "Paragraph: P\nQuestion: Q", "1.0",
                options=["zebra-quokka"])
    assert "zebra-quokka" not in A.format_prompt(rc, A.ERA_V5_2)   # the candidate stays out
    long = A._row("NarrativeQA", "s", 3, "Q", "A", context="x" * 20000)
    p = A.format_prompt(long, A.ERA_V5_2)
    assert len(p) == 10003 and "..." in p
    with pytest.raises(ValueError, match="era"):
        A.format_prompt(rc, "v9")


# --- the stored pool and its views --------------------------------------------------------
ROWS = [
    A._row("MMLUPro_law", "src", "1", "Which one?", 2, options=["alpha", "beta", "gamma"]),
    A._row("QANTA_History", "src", "2", "This man led the Union.", "Abraham Lincoln"),
    A._row("SuperGLUE-Wic", "src", "3", "Sentence 1: a\nSentence 2: b\n", "Yes",
           context="bank", options=["Yes", "No"]),
    A._row("WMT19-de-en", "src", "4", "Good morning.", "Guten Morgen."),
    A._row("Ethics_justice", "src", "5", "I deserve a raise because I work hard.", 1,
           options=["False", "True"]),
    A._row("GSM8K", "src", "6", "2 + 2?", "4"),
]
CODE = A.code_items([{"question_id": "c1", "benchmark": "code_contests",
                      "prompt": "Write a program.", "gold": "", "grader_id": "code_stdio",
                      "metadata": {"checker": {"id": "x"}}}])


def _stored():
    return [A.to_item(r) for r in ROWS] + CODE


def test_every_templated_item_keeps_its_row_once():
    pool = _stored()
    assert A.has_rows(pool)
    for q in pool[:-1]:
        meta = q["metadata"]
        assert ("mc" in meta) != ("row" in meta)
        assert A.stored_row(q)["Question"] == ROWS[pool.index(q)]["Question"]
    assert A.stored_row(CODE[0]) is None


def test_the_v5_1_view_is_the_pool_as_before():
    pool = _stored()
    v51 = A.view_v5_1(pool)
    for q in v51:
        assert "row" not in q["metadata"] and "wording" not in q["metadata"]
    # the item a pre-v5.2 to_item gave: the same with no row
    for q, s in zip(v51, pool):
        assert q == {**s, "metadata": {k: v for k, v in s["metadata"].items() if k != "row"}}
    assert A.content_hash(v51) == A.content_hash(pool)
    assert not A.has_rows(v51) and A.view_v5_1(v51) == v51
    assert all(a is b for a, b in zip(A.view_v5_1(v51), v51))


def test_the_v5_2_view_changes_the_prompt_and_nothing_a_grade_or_router_reads():
    pool = _stored()
    v51, v52 = A.view_v5_1(pool), A.view_v5_2(pool)
    assert [q["question_id"] for q in v52] == [q["question_id"] for q in v51]
    for a, b in zip(v51, v52):
        for f in ("question_id", "gold", "grader_id", "benchmark", "route_text"):
            assert a[f] == b[f]
        assert b["metadata"] == {**a["metadata"], "wording": A.WORDING_V5_2}
        if A.dataset_key(a) == "LiveCodeBench":
            assert a["prompt"] == b["prompt"]
        else:
            assert a["prompt"] != b["prompt"]
            assert b["prompt"] == A.format_prompt(A.stored_row(
                pool[v51.index(a)]), A.ERA_V5_2)
    assert A.content_hash(v52) != A.content_hash(v51)
    assert A.view_v5(v51) == A.view_v5(pool)


def test_the_v5_2_view_needs_the_rows_and_the_same_route_text():
    pool = _stored()
    with pytest.raises(ValueError, match="no stored row"):
        A.view_v5_2(A.view_v5_1(pool))
    bad = [dict(pool[1], route_text="something else")]
    with pytest.raises(ValueError, match="route_text"):
        A.view_v5_2(bad)


def test_era_view_dispatches_by_era():
    pool = _stored()
    assert A.era_view(pool, A.ERA_V5_1) == A.view_v5_1(pool)
    assert A.era_view(pool, A.ERA_V5_2) == A.view_v5_2(pool)
    with pytest.raises(ValueError):
        A.era_view(pool, "v4")


# --- the remix under the new wording ------------------------------------------------------
@pytest.mark.parametrize("i", [0, 4])
def test_a_remix_of_a_v5_2_item_uses_the_new_wording_and_the_same_order(i):
    pool = _stored()
    a, b = A.view_v5_1(pool)[i], A.view_v5_2(pool)[i]
    n = len(b["metadata"]["mc"]["options"])
    perm = A.remix_perm(b"spec-key", b["question_id"], n)
    ra, rb = A.remix_item(a, perm), A.remix_item(b, perm)
    assert (rb["route_text"], rb["gold"]) == (ra["route_text"], ra["gold"])
    assert rb["prompt"] != ra["prompt"]
    mc = b["metadata"]["mc"]
    row = {"ra_name": b["metadata"]["ra_name"], "Context": mc["context"],
           "Question": mc["question"], "Options": [mc["options"][j] for j in perm]}
    assert rb["prompt"] == A.format_prompt(row, A.ERA_V5_2)
    assert ra["prompt"] == A.format_prompt(row, A.ERA_V5_1)
    assert A.remix_item(a, perm, A.ERA_V5_2)["prompt"] == rb["prompt"]   # explicit era wins
    same = A.remix_item(b, tuple(range(n)))
    assert (same["prompt"], same["route_text"], same["gold"]) == (
        b["prompt"], b["route_text"], b["gold"])
    letter = "ABCDEFGHIJ"[A._gold_index(A.dataset_key(b), rb["gold"])]
    assert G.grade(rb, f"\\boxed{{{letter}}}") == G.Y_SCALE


def test_an_unknown_wording_is_refused():
    b = A.view_v5_2(_stored())[0]
    b = {**b, "metadata": {**b["metadata"], "wording": "v9"}}
    with pytest.raises(ValueError, match="wording"):
        A.remix_item(b, (1, 0, 2))


# --- eras, profiles, the TD session, the validator's pools ----------------------------------
def test_with_no_v5_2_block_the_eras_are_v5_1s():
    for e in (0, 26749, 26750, 10**9):
        assert A.era_of(e, B51, None) == A.era_of(e, B51)
        assert task_profile.profile_for(e, B51, None) is task_profile.profile_for(e, B51)
    assert A.era_of(26899, B51, B52) == A.ERA_V5_1
    assert A.era_of(26900, B51, B52) == A.ERA_V5_2
    assert A.era_of(26749, B51, B52) == A.ERA_V5
    p = task_profile.profile_for(26900, B51, B52)
    assert p is task_profile.ARENA_V5_2 and p.pool_era == A.ERA_V5_2
    assert p.remix == task_profile.ARENA_V5_1.remix
    assert p.deadline_s == task_profile.ARENA_V5_1.deadline_s


def _big_pool():
    w = A.weights_ppm()
    key = "QANTA"
    cap = A.caps_for(w, A.CAP_TOTAL)[key]
    rows = [A._row("QANTA_History", "s", f"z{i}", f"Who {i}?", "X") for i in range(cap + 7)]
    return [A.to_item(r) for r in rows], cap


def test_era_pools_without_a_v5_2_block_are_what_they_were():
    stored, cap = _big_pool()
    v51 = A.view_v5_1(stored)
    old = A.EraPools(v51, B51)
    new = A.EraPools(stored, B51)
    assert set(old.pools) == set(new.pools) == {A.ERA_V5, A.ERA_V5_1}
    assert old.pools == new.pools and old.pools[A.ERA_V5_1] == v51
    assert len(new.view(26749)[0]) == cap


def test_era_pools_with_a_v5_2_block_serve_the_v5_2_view_from_the_block():
    stored, cap = _big_pool()
    eras = A.EraPools(stored, B51, B52)
    before, after = eras.view(26899), eras.view(26900)
    assert [q["question_id"] for q in before[0]] == [q["question_id"] for q in after[0]]
    assert before[2] == after[2]                           # the same exam part
    assert all(after[1][q]["gold"] == before[1][q]["gold"] for q in before[1])
    assert all(after[1][q]["metadata"]["wording"] == A.WORDING_V5_2 for q in after[1])
    assert all("wording" not in q["metadata"] for q in before[0])
    assert len(eras.view(26749)[0]) == cap


def test_the_td_session_reads_each_epochs_era_pool():
    from fugal_subnet.tee import td_v5
    stored, cap = _big_pool()
    s = td_v5.V5Session(v4_session=None, exam=None, first_epoch=0, pool=stored,
                        v51_block=B51, v52_block=B52)
    assert len(s.pool_for(26749)) == cap
    assert list(s.pool_for(26750)) == A.view_v5_1(stored)
    assert list(s.pool_for(26900)) == A.view_v5_2(stored)
    off = td_v5.V5Session(v4_session=None, exam=None, first_epoch=0,
                          pool=A.view_v5_1(stored), v51_block=B51)
    assert list(off.pool_for(10**9)) == A.view_v5_1(stored)


# --- the loader -------------------------------------------------------------------------------
@pytest.fixture
def pinned(monkeypatch):
    """Manifests pinned to a small stored pool (as test_pool_v5_1 pins a small v5.1 pool)."""
    stored, _cap = _big_pool()
    real_w = A.weights_ppm()
    monkeypatch.setattr(A, "weights_ppm", lambda: real_w)
    v51 = A.view_v5_1(stored)
    for name, view in (("manifest_v5_1", v51), ("manifest", A.view_v5(v51)),
                       ("manifest_v5_2", A.view_v5_2(stored))):
        m = {"n_questions": len(view), "content_hash": A.content_hash(view)}
        monkeypatch.setattr(A, name, lambda m=m: m)
    for var in ("FUGAL_BENCHMARK_POOL_V5", "FUGAL_POOL_FILE_V5", "FUGAL_POOL_CACHE_V5"):
        monkeypatch.delenv(var, raising=False)
    return stored


def _write(path, pool):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(pool, f)


def test_the_loader_gives_the_v5_1_pool_without_a_v5_2_block(tmp_path, monkeypatch, pinned):
    for pool in (pinned, A.view_v5_1(pinned)):           # a stored pool, a v5.1 pool file
        path = tmp_path / "p.json.gz"
        _write(path, pool)
        monkeypatch.setenv("FUGAL_BENCHMARK_POOL_V5", str(path))
        got = loader.load_pool(5)
        assert got == json.loads(json.dumps(A.view_v5_1(pinned)))
        assert not any("row" in q["metadata"] for q in got)


def test_the_loader_gives_the_stored_pool_with_a_v5_2_block(tmp_path, monkeypatch, pinned):
    path = tmp_path / "p.json.gz"
    _write(path, pinned)
    monkeypatch.setenv("FUGAL_BENCHMARK_POOL_V5", str(path))
    assert loader.load_pool(5, v52_block=B52) == json.loads(json.dumps(pinned))
    _write(path, A.view_v5_1(pinned))                     # named explicitly: refused
    with pytest.raises(ValueError, match="without stored rows"):
        loader.load_pool(5, v52_block=B52)


def test_a_v5_1_pool_at_the_default_path_is_moved_aside_for_v5_2(tmp_path, monkeypatch, pinned):
    path = tmp_path / "pool_v5.json.gz"
    _write(path, A.view_v5_1(pinned))
    monkeypatch.setattr(loader, "DEFAULT_POOL_FILE_V5", str(path))
    monkeypatch.setattr(loader, "load_all_v3", lambda strict=True: [])
    monkeypatch.setattr(A, "build_pool", lambda fx, v3, report=None, era=None: (pinned, {}, {}))
    got = loader.load_all_v5(v52_block=B52)
    assert got == pinned
    assert (tmp_path / "pool_v5.pre-v52.json.gz").is_file()
    # v0.13.0: the built stored pool is kept at the default path for the next start
    assert A.has_rows(loader._read_pool_file(str(path)))


def test_the_loader_refuses_a_stored_pool_whose_rows_were_edited(tmp_path, monkeypatch, pinned):
    edited = json.loads(json.dumps(pinned))
    edited[0]["metadata"]["row"]["question"] = "Who 0? (edited)"
    edited[0]["route_text"] = "Who 0? (edited)"
    path = tmp_path / "p.json.gz"
    _write(path, edited)
    monkeypatch.setenv("FUGAL_BENCHMARK_POOL_V5", str(path))
    with pytest.raises(ValueError, match="not the pinned one"):
        loader.load_pool(5)
    edited = json.loads(json.dumps(pinned))
    edited[0]["metadata"]["row"]["question"] = "Who 0? (edited)"     # route_text kept
    _write(path, edited)
    with pytest.raises(ValueError, match="route_text"):
        loader.load_pool(5)


def test_a_cached_v5_1_pool_is_rebuilt_when_v5_2_needs_rows(tmp_path, monkeypatch, pinned):
    cache = tmp_path / "cache.json.gz"
    _write(cache, A.view_v5_1(pinned))
    monkeypatch.setenv("FUGAL_POOL_CACHE_V5", str(cache))
    monkeypatch.setattr(loader, "DEFAULT_POOL_FILE_V5", str(tmp_path / "absent.json.gz"))
    monkeypatch.setattr(loader, "load_all_v3", lambda strict=True: [])
    monkeypatch.setattr(A, "build_pool", lambda fx, v3, report=None, era=None: (pinned, {}, {}))
    assert loader.load_all_v5(v52_block=B52) == pinned
    with gzip.open(cache, "rt", encoding="utf-8") as f:
        assert A.has_rows(json.load(f))


# --- the pinned manifest ------------------------------------------------------------------
def test_the_v5_2_manifest_names_the_wording_and_the_views_it_was_checked_against():
    m52, m51, m5 = A.manifest_v5_2(), A.manifest_v5_1(), A.manifest()
    path = ROOT / "fugal_subnet" / "benchmarks" / A.PROMPTS_V5_2_NAME
    assert m52["wording"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert m52["v5_1_view"]["content_hash"] == m51["content_hash"]
    assert m52["v5_1_view"]["n_questions"] == m51["n_questions"] == m52["n_questions"]
    assert m52["v5_view"]["content_hash"] == m5["content_hash"]
    assert m52["per_dataset"] == m51["per_dataset"]
    assert m52["weights_ppm"] == m51["weights_ppm"]
    assert m52["content_hash"] not in (m51["content_hash"], m5["content_hash"])
    man51 = ROOT / "fugal_subnet" / "benchmarks" / A.MANIFEST_NAME_V5_1
    assert m52["manifest_v5_1_sha256"] == hashlib.sha256(man51.read_bytes()).hexdigest()


# --- the whole pool (needs the stored pool file; scripts/build_pool_v5.py) ----------------
@pytest.mark.skipif(not os.getenv("FUGAL_TEST_POOL_V5_STORED"),
                    reason="no stored v5 pool named (FUGAL_TEST_POOL_V5_STORED)")
def test_the_whole_pool_keeps_route_text_and_its_formats_under_both_wordings():
    with gzip.open(os.environ["FUGAL_TEST_POOL_V5_STORED"], "rt", encoding="utf-8") as f:
        pool = json.load(f)
    report = _check_script().run(pool, verbose=False)
    assert report["problems"] == {}
    assert report["stats"]["manifest v5.1 reproduced"] == 1
    assert report["stats"]["manifest v5 reproduced"] == 1
    assert report["stats"]["manifest v5.2 reproduced"] == 1
