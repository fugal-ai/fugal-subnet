"""scripts/build_pool_v5_4.py: the pure parts (no network) and the committed manifest."""
from __future__ import annotations

import gzip
import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import build_pool_v5_4 as B  # noqa: E402

from fugal_subnet import graders_arena  # noqa: E402
from fugal_subnet.benchmarks import arena_sets as A  # noqa: E402


def _ra(gi, q, ctx=""):
    return {"Global Index": gi, "Dataset name": gi.rsplit("_", 1)[0], "Context": ctx, "Question": q}


def test_family_weights_fold_and_sum():
    rows = ([_ra(f"MMLUPro_law_{i}", "q") for i in range(6)] + [_ra("ArcMMLU_x_1", "q")]
            + [_ra("MMLU_a_1", "q"), _ra("GeoGraphyData_1", "q"), _ra("GeoBench_1", "q")])
    w, counts = B.family_weights(rows)
    assert sum(w.values()) == 1_000_000
    assert set(w) == {"MMLUPro", "MMLU", "GeoBench"}
    assert w["MMLU"] == 200_000 and w["GeoBench"] == 200_000
    assert counts["ArcMMLU"] == 1 and counts["GeoGraphyData"] == 1


def test_exclusion_rules_cross_dataset_and_merged_words():
    long_q = ("When an adult mouse or bird is castrated, its sexual behavior virtually "
              "disappears. Compare the effects of castration of highly developed primates.")
    ex = B.ExclusionV54([_ra("MMLUPro_psychology_1893", long_q),
                         _ra("OpenTDB_x_1", "Which planet is known as the red planet?")])
    assert ex.hit("", "Which planet is known as the red planet?") == "text"
    # a 12-word run of an MMLU-Pro question inside a row of another family
    assert ex.hit("", "Note: an adult mouse or bird is castrated, its sexual behavior virtually "
                      "disappears. Then what?") == "shingle"
    merged = (long_q.replace("castrated, its sexual behavior", "castrated,itssexual behavior")
              .replace("effects of castration of", "effects of castrationof"))
    assert ex.hit("", merged) == "letters"
    assert ex.hit("", "An unrelated question about rivers and lakes in the north?") is None


def test_norm_text():
    assert B.norm_text("  Ｈello,\tWORLD!! ") == "hello world"


def _mc_row(fam, src, q="What is two plus two, written as a numeral here?", n=10, gold=3):
    return A._row(f"{fam}_{src}_x", f"org/{src}", "id-1", q, gold,
                  options=[f"opt {i}" for i in range(n)])


def test_substitute_item_is_labelled_and_gradeable():
    stored = B.make_item("MMLUPro", "SuperGPQA", _mc_row("MMLUPro", "SuperGPQA"))
    assert A.has_rows([stored]) and A.source_of(stored) == "SuperGPQA"
    assert "Answer the multiple-choice question" in stored["prompt"]     # v5.2 wording stored
    it = A.view_v5_2([stored])[0]
    m = it["metadata"]
    assert it["question_id"].startswith("arena_MMLUPro_SuperGPQA_")
    assert m["family"] == m["ra_dataset"] == "MMLUPro" and m["source_dataset"] == "SuperGPQA"
    assert m["wording"] == A.WORDING_V5_2 and "row" not in m and len(m["mc"]["options"]) == 10
    assert it["gold"] == "3"
    assert graders_arena.grade(it, "so \\boxed{D}") == graders_arena.Y_SCALE
    assert graders_arena.grade(it, "\\boxed{J}") == 0
    r = A.remix_item(it, A.remix_perm(b"k", it["question_id"], 10))
    assert graders_arena.grade(r, "\\boxed{" + "ABCDEFGHIJ"[int(r["gold"])] + "}") == graders_arena.Y_SCALE
    # stable id: same source, id and text
    assert B.make_item("MMLUPro", "SuperGPQA", _mc_row("MMLUPro", "SuperGPQA"))["question_id"] == it["question_id"]
    other = B.make_item("MMLUPro", "SuperGPQA", _mc_row("MMLUPro", "SuperGPQA", q="Another one?"))
    assert other["question_id"] != it["question_id"]


def test_original_headroom_keeps_arena_id():
    row = A._row("MedMCQA", "openlifescienceai/medmcqa", "abc", "Q?", 1, options=["a", "b", "c", "d"])
    it = B.make_item("MedMCQA", None, row)
    assert it["question_id"] == A.question_id(row)
    assert it["metadata"]["source_dataset"] == "openlifescienceai/medmcqa"    # never the family key


def test_regraded_subset_not_added():
    row = A._row("Ethics_justice", "hendrycks/ethics", "j/1", "Q?", 1, options=["False", "True"])
    with pytest.raises(ValueError):
        B.make_item("Ethics", None, row)


def test_sub_weights_name_every_source_and_sum():
    def q(qid, fam, src=None):
        meta = {"ra_dataset": fam}
        if src:
            meta["source_dataset"] = src
        return {"question_id": qid, "metadata": meta}
    view = ([q(f"arena_MMLUPro_{i}", "MMLUPro") for i in range(40)]
            + [q(f"arena_MMLUPro_S_{i}", "MMLUPro", "SuperGPQA") for i in range(60)]
            + [q(f"arena_MMLUPro_C_{i}", "MMLUPro", "MMLU-CF") for i in range(30)]
            + [q(f"arena_OpenTDB_{i}", "OpenTDB", "kth8/OpenTriviaQA") for i in range(10)])
    sw = B.family_sub_weights(view)
    assert set(sw) == {"MMLUPro"}
    assert set(sw["MMLUPro"]) == {"MMLUPro", "SuperGPQA", "MMLU-CF"}
    assert sum(sw["MMLUPro"].values()) == 1_000_000 and sw["MMLUPro"]["MMLUPro"] == 500_000


def test_asdiv_family_math_item():
    row = A._row("AsDiv_SVAMP", "ChilleD/SVAMP", "chal-1", "Tom has 3 apples and buys 4. How many?", B._num("7.0"))
    it = A.view_v5_2([B.make_item("AsDiv", "SVAMP", row)])[0]
    assert it["gold"] == "7" and it["metadata"]["ra_dataset"] == "AsDiv"
    assert graders_arena.grade(it, "\\boxed{7}") == graders_arena.Y_SCALE


def test_write_gz_is_deterministic(tmp_path):
    obj = [{"question_id": "a", "x": "é"}]
    a = B.write_gz(str(tmp_path / "a.json.gz"), obj)
    b = B.write_gz(str(tmp_path / "b.json.gz"), obj)
    assert a == b
    with gzip.open(tmp_path / "a.json.gz", "rt", encoding="utf-8") as f:
        assert json.load(f) == obj


MANIFEST = os.path.join(ROOT, "fugal_subnet", "benchmarks", B.MANIFEST_V5_4)


@pytest.mark.skipif(not os.path.exists(MANIFEST), reason="no v5.4 manifest built")
def test_manifest_consistent():
    """The fields loader.verify_v5_4 reads, checked without the pool files."""
    from fugal_subnet import graders_arena as G
    with open(MANIFEST, encoding="utf-8") as f:
        m = json.load(f)
    assert m["protocol"] == "5.4"
    w = m["weights_ppm"]
    assert sum(w.values()) == 1_000_000 and all(v > 0 for v in w.values())
    assert all(k in G.METRIC_BY_DATASET for k in w)
    for fam, subs in m["sub_weights"].items():
        assert fam in w and sum(subs.values()) == 1_000_000 and min(subs.values()) >= 0
        assert set(subs) == {s.split("/", 1)[1] for s in m["per_source"] if s.startswith(fam + "/")}
    assert sum(m["per_family"].values()) == m["n_questions"] == sum(m["per_source"].values())
    m52 = A.manifest_v5_2()
    assert m["v5_2_base"] == {**m["v5_2_base"], "content_hash": m52["content_hash"],
                              "n_questions": m52["n_questions"]}
    assert m["n_questions"] == m52["n_questions"] + m["n_added"] - len(m["excluded_from_v5_4"])
    assert len(m["added_sha256"]) == 64
    assert "arena_MMLUPro_8f02a7d251cb039c" in m["excluded_from_v5_4"]
    for fam in ("ArcMMLU", "GeoGraphyData"):
        assert fam not in w
