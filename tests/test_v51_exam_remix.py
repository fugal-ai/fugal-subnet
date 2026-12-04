"""v5.1's exam remix and its agreed embeddings: arena_sets.remix_item, the spec's remix and
emb fields, task_profile, epoch_embeddings, and next_spec's remix path."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from fugal_subnet import epoch_embeddings as ee
from fugal_subnet import exam_v5, graders_arena, seat_v5, task_profile, v5_epoch, v5_rules
from fugal_subnet.benchmarks import arena_sets as A

BPE = v5_rules.BLOCKS_PER_EPOCH


def _row(name, answer, options, context="", question="Which one?"):
    return A._row(name, "src/x", f"id-{name}-{answer}", question, answer, context=context,
                  options=options)


ROWS = [
    _row("MMLUPro_law", 2, ["alpha", "beta", "gamma", "delta"]),
    _row("MathQA", "c", ["1", "2", "3", "4", "5"]),
    _row("SuperGLUE-CausalReasoning", "1.0", ["rain", "sun"], context="The grass is wet."),
    _row("Ethics_justice", 1, ["False", "True"]),
    _row("PubMedQA", 0, ["yes", "no", "maybe"], context="['some abstract']"),
]


def _boxed(letter):
    return f"The answer is \\boxed{{{letter}}}"


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["ra_name"])
def test_identity_remix_gives_back_the_item(row):
    item = A.to_item(row)
    assert A.remixable(item)
    n = len(row["Options"])
    same = A.remix_item(item, tuple(range(n)))
    assert (same["prompt"], same["route_text"], same["gold"]) == (
        item["prompt"], item["route_text"], item["gold"])


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["ra_name"])
def test_a_remix_moves_the_right_answer_with_its_option(row):
    item = A.to_item(row)
    key = A.ra_dataset_of(row["ra_name"])
    opts = row["Options"]
    right = opts[A._gold_index(key, item["gold"])]
    perm = A.remix_perm(b"spec-key", item["question_id"], len(opts))
    assert perm != tuple(range(len(opts))) and sorted(perm) == list(range(len(opts)))
    out = A.remix_item(item, perm)
    new = A._gold_index(key, out["gold"])
    assert [opts[i] for i in perm][new] == right
    assert out["prompt"] != item["prompt"] and out["route_text"] != item["route_text"]
    letter = "ABCDEFGHIJ"[new]
    assert graders_arena.grade(out, _boxed(letter)) == graders_arena.Y_SCALE
    assert graders_arena.grade(out, _boxed("ABCDEFGHIJ"[(new + 1) % len(opts)])) == 0


def test_the_remix_order_is_keyed_and_deterministic():
    a = A.remix_perm(b"k1", "q", 5)
    assert a == A.remix_perm(b"k1", "q", 5)
    assert {A.remix_perm(k, "q", 5) for k in (b"k1", b"k2", b"k3", b"k4")} != {a}
    with pytest.raises(ValueError):
        A.remix_perm(b"k", "q", 1)


def test_rows_that_are_not_remixable_carry_no_structure():
    chess = A._row("ChessInstruct_mcq", "s", "1", "q", 0, options=["White", "Black"])
    qanta = A._row("QANTA_History", "s", "2", "Who?", "Lincoln")
    wic = A._row("SuperGLUE-Wic", "s", "3", "Sentence 1: a\nSentence 2: b\n", "Yes",
                 context="w", options=["Yes", "No"])
    for r in (chess, qanta, wic):
        item = A.to_item(r)
        assert "mc" not in item["metadata"] and not A.remixable(item)
        with pytest.raises(ValueError):
            A.remix_item(item, (1, 0))


def test_the_v5_view_drops_the_structure_and_its_hash_is_unchanged():
    item = A.to_item(ROWS[0])
    bare = A._without_mc(item)
    assert "mc" in item["metadata"] and "mc" not in bare["metadata"]
    assert A.content_hash([item]) != A.content_hash([bare])
    assert A._without_mc(bare) is bare


def test_a_v5_spec_has_no_remix_fields_and_a_v51_spec_round_trips():
    base = dict(epoch=7, questions=("q1", "q2"), picks={"h": ("m/a", "m/b")}, baseline="m/a",
                baseline_questions=("q1", "q2"), cells=(("q1", "m/a"),), ring=(("hk", "ck"),),
                assignment={("q1", "m/a"): ("hk",)})
    v5 = exam_v5.ExamSpec(**base)
    assert '"emb"' not in v5.to_json() and '"remix"' not in v5.to_json()
    assert exam_v5.ExamSpec.from_json(v5.to_json()) == v5
    v51 = exam_v5.ExamSpec(**base, remix={"q2": (2, 0, 1)}, emb="a" * 64)
    back = exam_v5.ExamSpec.from_json(v51.to_json())
    assert back.remix == {"q2": (2, 0, 1)} and back.emb == "a" * 64
    assert back.spec_hash() == v51.spec_hash() != v5.spec_hash()
    for bad in ({"q9": (1, 0)}, {"q2": (0, 0)}, {"q2": (0,)}):
        doc = exam_v5.ExamSpec(**base, remix=bad, emb="a" * 64).to_json()
        with pytest.raises(ValueError):
            exam_v5.ExamSpec.from_json(doc)


def test_the_profile_switches_at_the_v51_block_and_keeps_todays_limits():
    e = 500
    assert task_profile.profile_for(e - 1, e * BPE) is task_profile.ARENA_V5
    assert task_profile.profile_for(e, e * BPE) is task_profile.ARENA_V5_1
    assert task_profile.profile_for(e, None) is task_profile.ARENA_V5
    p = task_profile.ARENA_V5_1
    assert p.answer_budget is None and p.answer_limit(131072) == 131072
    assert p.deadline_s == task_profile.ARENA_V5.deadline_s
    capped = task_profile.TaskProfile("t", A.ERA_V5_1, frozenset(), "arena", 4096, 600, "s")
    assert capped.answer_limit(131072) == 4096 and capped.answer_limit(100) == 100
    item = A.to_item(ROWS[0])
    assert p.remixes(item) and not task_profile.ARENA_V5.remixes(item)


# --- epoch_embeddings ------------------------------------------------------------------------

def _rows(n, seed=0):
    r = np.random.RandomState(seed).randn(n, ee.DIM).astype(np.float32)
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def test_the_artifact_is_canonical_and_round_trips():
    rows = _rows(3)
    data = ee.encode(["a", "b", "c"], rows)
    q, back = ee.decode(data)
    assert q == ["a", "b", "c"] and np.array_equal(back, rows)
    assert ee.encode(q, back) == data
    with pytest.raises(ValueError):
        ee.decode(data + b"x")
    with pytest.raises(ValueError):
        ee.encode(["a"], rows)


def test_close_accepts_cpu_noise_and_refuses_a_moved_row():
    rows = _rows(4)
    assert ee.close(rows, rows + np.float32(2e-9)) is None
    moved = rows.copy()
    moved[1, 5] += 1e-3
    assert "max" in ee.close(rows, moved)


class _Store:
    def __init__(self):
        self.objs = {}

    def put(self, key, data):
        self.objs.setdefault(key, bytes(data))     # create-only, as GcsStore

    def get(self, key):
        return self.objs.get(key)


def _embedder(store, root, compute, **kw):
    t = [0.0]
    return ee.EpochEmbedder(netuid=70, root=root, fetch=store.get,
                            publish=store.put if root else None, compute_fn=compute,
                            clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s), **kw)


def test_root_publishes_and_follower_uses_the_roots_bytes():
    store = _Store()
    base = _rows(2)
    root = _embedder(store, True, lambda texts: base)
    rows, sha = root.embed(11, ["q1", "q2"], ["t1", "t2"])
    assert sha == ee.digest(store.get(ee.artifact_key(70, 11)))
    noisy = base + np.float32(1e-8)
    follow = _embedder(store, False, lambda texts: noisy)
    rows2, sha2 = follow.embed(11, ["q1", "q2"], ["t1", "t2"])
    assert sha2 == sha and np.array_equal(rows2, rows)          # the root's bytes, exactly


def test_a_follower_refuses_missing_late_or_different_rows():
    store = _Store()
    follow = _embedder(store, False, lambda texts: _rows(2), wait_s=60, poll_s=20)
    with pytest.raises(ee.EpochEmbeddingsUnavailable, match="within"):
        follow.embed(12, ["q1", "q2"], ["t", "t"])
    store.put(ee.artifact_key(70, 12), ee.encode(["q1", "q2"], _rows(2, seed=9)))
    with pytest.raises(ee.EpochEmbeddingsUnavailable, match="not this node"):
        follow.embed(12, ["q1", "q2"], ["t", "t"])
    with pytest.raises(ee.EpochEmbeddingsUnavailable, match="other questions"):
        follow.embed(12, ["q2", "q1"], ["t", "t"])


def test_a_solo_validator_uses_its_own_rows():
    solo = ee.EpochEmbedder(netuid=1, root=True, solo=True, compute_fn=lambda t: _rows(2))
    rows, sha = solo.embed(5, ["a", "b"], ["x", "y"])
    assert np.array_equal(rows, _rows(2)) and sha == ee.digest(ee.encode(["a", "b"], _rows(2)))


# --- next_spec's remix path ------------------------------------------------------------------

def test_next_spec_remixes_and_picks_on_the_agreed_rows(monkeypatch):
    e = 300
    menu = SimpleNamespace(entries=[SimpleNamespace(id="m/a", provisional=False),
                                    SimpleNamespace(id="m/b", provisional=False)])
    seen = {}

    def picks(head, st, hidden):
        seen["hidden"] = hidden
        return tuple("m/a" if i % 2 else "m/b" for i in range(len(hidden)))
    monkeypatch.setattr(exam_v5, "exam_picks", picks)
    from fugal_subnet import menu_state
    monkeypatch.setattr(menu_state, "pick_costs", lambda st: {"m/a": 0, "m/b": 0})
    monkeypatch.setattr(menu_state, "is_full", lambda en: True)
    h = hashlib.sha256(b"a").hexdigest()
    heads = {h: v5_epoch.HeadFacts(h, "ck-a", "hk-a", 10, e, "4" * 64)}
    served = [v5_epoch.Served(h, 1, "hk-a", "ck-a", 10)] + [
        v5_epoch.Served(h, i, f"hk-v{i}", f"ck-v{i}", 10) for i in range(2, 6)]
    decision = seat_v5.SeatDecisionV5(e, "empty", None, None, (), ())
    items = {}
    for i in range(40):
        r = A._row("MMLUPro_law", "s", f"n{i}", f"Question {i}?", i % 4,
                   options=[f"o{i}a", f"o{i}b", f"o{i}c", f"o{i}d"])
        it = A.to_item(r)
        items[it["question_id"]] = it
    for i in range(10):
        it = A.to_item(A._row("QANTA_History", "s", f"z{i}", f"Who {i}?", "X"))
        items[it["question_id"]] = it
    by = {"MMLUPro": sorted(q for q in items if "MMLUPro" in q),
          "QANTA": sorted(q for q in items if "QANTA" in q)}
    calls = {}

    def embed_of(epoch, qids, texts):
        calls["args"] = (epoch, list(qids), list(texts))
        return np.zeros((len(qids), ee.DIM), np.float32), "e" * 64

    def build(v51_block, **kw):
        return v5_epoch.next_spec(
            epoch=e, nonce=b"n", decision=decision, heads=heads, served=served,
            loaded={h: object()}, state_menu=menu, hidden_of=lambda qs: ["pinned"] * len(qs),
            by_dataset=by, weights_ppm={"MMLUPro": 800_000, "QANTA": 200_000},
            baseline="m/a", first_published=lambda q: None, v51_block=v51_block, **kw)[0]
    spec = build(e * BPE, items_of=items.__getitem__, embed_of=embed_of)
    assert spec.emb == "e" * 64 and spec.remix
    ep, qids, texts = calls["args"]
    assert ep == e + v5_epoch.SPEC_LAG and len(qids) == len(texts)
    for q, t in zip(qids, texts):
        if q in spec.remix:
            assert t == A.remix_item(items[q], spec.remix[q])["route_text"] != items[q]["route_text"]
        if "QANTA" in q:
            assert t == items[q]["route_text"] and q not in spec.remix
    assert set(spec.remix) <= set(spec.questions)
    assert isinstance(seen["hidden"], np.ndarray)
    # the same inputs give the same spec; no embed_of (or before the block) is v5's spec
    assert build(e * BPE, items_of=items.__getitem__, embed_of=embed_of).to_json() == spec.to_json()
    plain = build(e * BPE)
    assert plain.emb == "" and not plain.remix and seen["hidden"] == ["pinned"] * len(seen["hidden"])
    before = build((e + 5) * BPE, items_of=items.__getitem__, embed_of=embed_of)
    assert before.emb == "" and '"remix"' not in before.to_json()


# --- the validator's wiring ------------------------------------------------------------------

def test_the_validator_picks_the_embedder_by_role(monkeypatch):
    from fugal_subnet import menu_publish
    from neurons import validator
    monkeypatch.setattr(menu_publish.GcsStore, "put", lambda self, k, d: None)
    cfg = SimpleNamespace(REFERENCE_BUCKET="")
    solo = validator._v5_epoch_embedder(netuid=70, role=None, cfg=cfg, on_finney=False,
                                        reveal_bucket="")
    assert solo.solo
    root = validator._v5_epoch_embedder(netuid=70, role=SimpleNamespace(root=True), cfg=cfg,
                                        on_finney=True, reveal_bucket="my-bucket")
    assert root.root and not root.solo and root.publish is not None
    follower = validator._v5_epoch_embedder(netuid=70, role=SimpleNamespace(root=False), cfg=cfg,
                                            on_finney=True, reveal_bucket="")
    assert not follower.root and follower.publish is None and follower.fetch is not None


def test_unagreed_embeddings_mean_the_epoch_is_not_scored_here():
    from neurons import validator
    assert issubclass(validator.V5EmbeddingsMissing, validator.V5HeadsMissing)


def test_the_validator_loads_only_the_v5_embeddings_file_with_a_v51_block(monkeypatch):
    from fugal_subnet import validator_setup
    from fugal_subnet.benchmarks import loader
    from neurons import validator
    pool = [A.to_item(r) for r in ROWS]
    seen = {}
    monkeypatch.setattr(loader, "load_pool", lambda version, strict=True, v52_block=None: pool)
    monkeypatch.setattr(validator_setup, "ensure_embeddings",
                        lambda path, pin, url: seen.setdefault("pin", pin) and "ok")

    class _E:
        row = {}

        def covers(self, ids):
            return []
    monkeypatch.setattr(validator.Embeddings, "load", classmethod(lambda cls, path, pin: _E()))
    cfg = SimpleNamespace(EMBEDDINGS_V5_SHA256="f" * 64, EMBEDDINGS_V5_URL=None,
                          EMBEDDINGS_V5_1_SHA256="TBD")
    validator._v5_load_inputs(cfg, live=False, v51_block=1000 * BPE)
    assert seen["pin"] == "f" * 64
