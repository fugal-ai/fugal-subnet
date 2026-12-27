"""Protocol v6 foundation: the activation block, the constants, the canonical router input
(and its golden vectors, shared with fugal-core), the backbone pin and pooling, the head
(format, loader, exact odds, the per-question pick) and the integer utility."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from fugal_subnet import config, head_v2
from fugal_subnet.head_odds import ODDS_SCALE
from fugal_subnet.v6 import backbone, items, router_input
from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import head as v6head

ROOT = Path(__file__).resolve().parents[1]
VECTORS = ROOT / "tests" / "fixtures" / "v6_router_input_vectors.json"
FINNEY = config.FINNEY_GENESIS_HASH
OTHER = "0x" + "ab" * 32


# --- the activation block ---------------------------------------------------------------------


def test_v6_block_is_compiled_on_finney():
    # 0.17.0 compiles finney's v6 block (scripts/set_v6_activation_block.py): an epoch boundary
    # at the 360-block tempo, after the v5.5 block.
    assert config.FINNEY_V6_ACTIVATION_BLOCK == 9818640
    assert config.FINNEY_V6_ACTIVATION_BLOCK % 360 == 0
    assert config.v6_activation_block(FINNEY) == 9818640
    assert config.FINNEY_V6_ACTIVATION_BLOCK > config.v5_5_block(FINNEY)


def test_v6_block_on_another_chain(monkeypatch):
    monkeypatch.setattr(config, "V5_5_BLOCK_ENV", 1000)
    monkeypatch.setattr(config, "V6_ACTIVATION_BLOCK_ENV", 1360)
    assert config.v6_activation_block(OTHER) == 1360
    monkeypatch.setattr(config, "V6_ACTIVATION_BLOCK_ENV", None)
    assert config.v6_activation_block(OTHER) is None


def test_v6_block_must_follow_v5_5(monkeypatch):
    monkeypatch.setattr(config, "V6_ACTIVATION_BLOCK_ENV", 1000)
    monkeypatch.setattr(config, "V5_5_BLOCK_ENV", None)
    with pytest.raises(ValueError, match="after the v5.5"):
        config.v6_activation_block(OTHER)
    monkeypatch.setattr(config, "V5_5_BLOCK_ENV", 1000)
    with pytest.raises(ValueError, match="after the v5.5"):
        config.v6_activation_block(OTHER)


def test_v6_block_env_on_finney_is_refused(monkeypatch):
    monkeypatch.setattr(config, "V6_ACTIVATION_BLOCK_ENV", 99_999_999)
    with pytest.raises(ValueError, match="FUGAL_V6_ACTIVATION_BLOCK"):
        config.v6_activation_block(FINNEY)
    with pytest.raises(ValueError, match="FUGAL_V6_ACTIVATION_BLOCK"):
        config.v6_activation_block(None)


def test_v6_block_malformed(monkeypatch):
    monkeypatch.setattr(config, "V6_ACTIVATION_BLOCK_MALFORMED", "12x")
    with pytest.raises(ValueError, match="FUGAL_V6_ACTIVATION_BLOCK"):
        config.v6_activation_block(OTHER)
    # with a compiled finney block a malformed value is refused on finney too
    with pytest.raises(ValueError, match="FUGAL_V6_ACTIVATION_BLOCK"):
        config.v6_activation_block(FINNEY)
    # and ignored on finney only while no release compiles one
    monkeypatch.setattr(config, "FINNEY_V6_ACTIVATION_BLOCK", None)
    assert config.v6_activation_block(FINNEY) is None


def test_v6_env_names_are_classified_outside_the_v5_digest():
    assert "FUGAL_V6_ACTIVATION_BLOCK" in config.CONSENSUS_ENV_INPUTS_V6
    assert "FUGAL_BACKBONE_V6" in config.OPERATIONAL_ENV_VARS_V6
    for name in config.CONSENSUS_ENV_INPUTS_V6 + config.OPERATIONAL_ENV_VARS_V6:
        assert name not in config.CONSENSUS_ENV_INPUTS_V5
        assert name not in config.OPERATIONAL_ENV_VARS_V5
        assert name not in config.CONSENSUS_ENV_INPUTS
        assert name not in config.OPERATIONAL_ENV_VARS


def test_nothing_before_v6_imports_the_v6_package():
    """v5 replays byte for byte: no module outside fugal_subnet/v6 imports it, except the
    neurons' v6 dispatch, which imports it only inside its own `_v6_*` setup function (called
    only when a v6 block applies)."""
    import ast

    def v6_import(node) -> bool:
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            return mod == "fugal_subnet.v6" or mod.startswith("fugal_subnet.v6.") or (
                mod == "fugal_subnet" and any(a.name == "v6" for a in node.names))
        if isinstance(node, ast.Import):
            return any(a.name.startswith("fugal_subnet.v6") for a in node.names)
        return False

    # The TD's v6 modules are v6 code that lives beside the TD's other modules: nothing on
    # the v1-v5 path imports them at module level (checked below), so they may import v6.
    td_v6 = {"graders_v6.py", "tee/harness_v6.py", "tee/trainer.py", "tee/day0.py",
             "tee/recipe_td.py", "tee/v6_options.py", "tee/train_v6.py"}
    for path in list((ROOT / "fugal_subnet").rglob("*.py")) + list((ROOT / "neurons").glob("*.py")):
        rel = path.relative_to(ROOT)
        if rel.parts[:2] == ("fugal_subnet", "v6") or "/".join(rel.parts[1:]) in td_v6:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {"fugal_subnet." + m[:-3].replace("/", ".") for m in td_v6}
        top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
        for n in top:
            mods = ([a.name for a in n.names] if isinstance(n, ast.Import) else
                    [n.module or ""] + [f"{n.module}.{a.name}" for a in n.names])
            assert not set(mods) & names, (path, n.lineno, "imports a TD v6 module at top level")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        allowed = set()
        if rel.parts[0] == "neurons":
            for fn in tree.body:
                if isinstance(fn, ast.FunctionDef) and fn.name.startswith("_v6_"):
                    allowed |= {id(n) for n in ast.walk(fn)}
        bad = [n.lineno for n in ast.walk(tree) if v6_import(n) and id(n) not in allowed]
        assert not bad, (path, bad)


# --- the constants ----------------------------------------------------------------------------


def test_pilot_block_is_machine_editable():
    src = (ROOT / "fugal_subnet" / "v6" / "constants.py").read_text(encoding="utf-8")
    m = re.search(r"# --- pilot-set: BEGIN[^\n]*\n(.*?)# --- pilot-set: END ---", src, re.S)
    assert m, "the pilot-set markers must stay"
    lines = [ln for ln in m.group(1).splitlines() if ln.strip()]
    names = [ln.split("=")[0].strip() for ln in lines]
    assert names == list(K.PILOT_SET)
    assert all(re.fullmatch(r"[A-Z0-9_]+ = (\d+|\"[a-z0-9]*\")", ln) for ln in lines)


def test_constants_placeholders_and_derived():
    # the pilot's values (scripts/v6/apply_pilot.py, 2026-12-27 pilot re-graded under D36-D38)
    assert (K.L_NUM, K.L_DEN, K.W_TOKENS, K.EXTRA_INPUTS, K.POOLING) == (355, 100, 1024, 0, "mean")
    assert (K.N0, K.N_MIN) == (517, 387)                                 # D33
    root = Path(__file__).resolve().parents[1]
    assert K.PILOT_LABELS_SHA256 == hashlib.sha256(
        (root / "data" / "v6" / "pilot_labels.json").read_bytes()).hexdigest()
    assert K.N_MIN == K.N0 * 3 // 4
    assert K.INPUT_SPEC == "v6:W=1024:pool=mean:extra=0"
    assert K.D_IN == 1024
    assert K.VOTES == 1                                                  # D32
    assert K.PROMPT_MAX_TOKENS == 80_000                                 # D34
    assert K.PROMPT_MAX_TOKENS * K.PROMPT_TOKENIZER_HEADROOM + K.ANSWER_CAP <= K.ENTRY_MIN_CONTEXT
    assert K.COST_DIV == 10 and K.UNITS_PER_ANSWER == 10**8 and K.UNITS_PER_POINT == 10**6
    assert K.TAKE_MARGIN_UNITS == 100_000 and K.PAY_FLOOR_UNITS == 200_000
    assert K.EXAM_SHARE_PPM + K.COVERAGE_SHARE_PPM == K.PPM
    assert (K.MENU_CAP, K.HEAD_ROWS_MAX, K.HEAD_HIDDEN_MAX) == (24, 36, 128)


# --- the router input -------------------------------------------------------------------------


def test_render_rules():
    q = {"messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [{"type": "text", "text": "a"},
                                     {"type": "image_url", "image_url": {"url": "x"}},
                                     {"type": "text", "text": "b"}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "ls", "arguments": "{\"d\": 1}"}},
            {"name": "cat", "arguments": {"z": 1, "a": "é"}}]},
        {"role": "tool", "content": "ok"}],
        "tools": [{"type": "function", "function": {"name": "ls"}}, {"name": "cat"}]}
    assert router_input.render_question(q) == (
        "[TOOLS: ls, cat]\nsystem: be brief\nuser: a\nb\nassistant: \n"
        "[CALL ls] {\"d\": 1}\n[CALL cat] {\"a\":\"é\",\"z\":1}\ntool: ok")
    assert router_input.render([{"role": "user", "content": "hi"}]) == "[TOOLS: ]\nuser: hi"
    assert router_input.render([{"role": "user", "content": "hi"}], []) == "[TOOLS: ]\nuser: hi"


@pytest.mark.parametrize("bad", [
    {"messages": []},
    {"messages": [{"role": 3, "content": "x"}]},
    {"messages": [{"role": "user", "content": 5}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": 1}]}]},
    {"messages": [{"role": "user", "content": "x"}], "tools": [{"function": {}}]},
    {"messages": [{"role": "user", "content": "x"}], "tools": "shell"},
    {"messages": [{"role": "assistant", "content": "x", "tool_calls": [{"function": {}}]}]},
])
def test_render_refuses(bad):
    with pytest.raises(ValueError):
        router_input.render_question(bad)


def test_window():
    ids = list(range(5000))
    assert router_input.window(ids) == router_input.window(ids, K.W_TOKENS)
    assert router_input.window(ids[:2048], 2048) == ids[:2048]
    w = router_input.window(ids, 2048)
    assert len(w) == 2048 and w[:512] == ids[:512] and w[512:] == ids[-1536:]
    w = router_input.window(ids, 1024)
    assert w == ids[:512] + ids[-512:]
    assert router_input.window(ids, 8192) == ids
    with pytest.raises(ValueError):
        router_input.window(ids, 512)


def test_floor_log2_scaled_is_exact():
    import math
    for n in [1, 2, 3, 7, 8, 9, 1000, 2047, 2048, 2049, 99_072, 131_072, 10**6]:
        k = router_input.floor_log2_scaled(n)
        # 2^(k/256) <= n < 2^((k+1)/256), checked exactly on integers
        assert 2 ** k <= n ** 256 < 2 ** (k + 1)
        assert abs(k / 256 - math.log2(n)) < 1 / 256 + 1e-12
    with pytest.raises(ValueError):
        router_input.floor_log2_scaled(0)


def test_extra_inputs_are_exact_and_capped():
    q = {"messages": [{"role": "user", "content": "x"}] * 70,
         "tools": [{"name": f"t{i}"} for i in range(80)]}
    lg, tu, to = router_input.extra_inputs_exact(q, 10**9)
    assert (lg, tu, to) == (1, 1, 1)
    lg, tu, to = router_input.extra_inputs_exact({"messages": [{"role": "user", "content": "x"}],
                                                  "tools": []}, 1)
    assert (lg, tu, to) == (0, Fraction(1, 64), 0)
    f = router_input.extra_inputs(q, 2048)
    assert f.dtype == np.float32 and f[0] == np.float32(float(Fraction(11 * 256, 256 * 17)))


def _vectors():
    return json.loads(VECTORS.read_text(encoding="utf-8"))


def _sha(ids) -> str:
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def test_golden_vectors_text_and_metadata():
    doc = _vectors()
    assert doc["format"] == "fugal-router-input-vectors-v6"
    assert doc["serializer"] == router_input.SERIALIZER
    assert doc["tokenizer"] == {"model": backbone.MODEL_ID, "revision": backbone.REVISION,
                                "tokenizer_json_sha256": backbone.BACKBONE_FILES["tokenizer.json"]}
    assert doc["w_head"] == K.W_HEAD_TOKENS
    names = [c["name"] for c in doc["cases"]]
    assert len(names) == len(set(names)) >= 6
    assert any(c["ids_len"] > 8192 for c in doc["cases"])     # every window truncates once
    # in_tokens counts the whole prompt, tool schemas included: more than the window's text
    # whenever the question offers tools, the same when it offers none
    assert any(c["question"]["tools"] for c in doc["cases"])
    for c in doc["cases"]:
        assert router_input.render_question(c["question"]) == c["text"], c["name"]
        assert router_input.prompt_text(c["question"]) == c["prompt_text"], c["name"]
        if c["question"]["tools"]:
            assert c["in_tokens"] > c["ids_len"], c["name"]
        else:
            assert c["in_tokens"] == c["ids_len"] and c["prompt_text"] == c["text"], c["name"]
        extras = [Fraction(x) for x in c["extra_inputs"]]
        assert extras == list(router_input.extra_inputs_exact(c["question"], c["in_tokens"]))
        # The windows are consistent with each other (pure: no tokenizer needed).
        w1, w2 = c["windows"]["1024"], c["windows"]["2048"]
        n = c["ids_len"]
        assert len(w2) == min(n, 2048) and len(w1) == min(n, 1024)
        if n <= 1024:
            assert w1 == w2
        else:
            assert w1[:512] == w2[:512] and w1[512:] == w2[-512:]


def _tokenizer():
    directory = backbone.cached_dir()
    if directory is None:
        pytest.skip("the pinned Qwen3.5-0.8B tokenizer is not in the local cache")
    return backbone.load_tokenizer(directory)


def test_golden_vectors_ids():
    tok = _tokenizer()
    for c in _vectors()["cases"]:
        ids = router_input.token_ids(c["text"], tok)
        assert len(ids) == c["ids_len"], c["name"]
        assert len(router_input.token_ids(c["prompt_text"], tok)) == c["in_tokens"], c["name"]
        assert _sha(ids) == c["ids_sha256"], c["name"]
        for w, want in c["windows"].items():
            assert router_input.window(ids, int(w)) == want, (c["name"], w)
        for w, want in c["windows_hashed"].items():
            got = router_input.window(ids, int(w))
            assert (len(got), _sha(got)) == (want["len"], want["sha256"]), (c["name"], w)
        win, n = router_input.encode(c["question"], tok)
        assert n == c["in_tokens"] and win == c["windows"][str(K.W_TOKENS)]
        assert router_input.in_tokens(c["question"], tok) == n


def test_golden_vectors_file_is_what_the_generator_writes():
    tok = _tokenizer()
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "make_v6_vectors", ROOT / "scripts" / "v6" / "make_router_input_vectors.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.dumps(mod.build(tok)) == VECTORS.read_text(encoding="utf-8")


def test_control_token_strings_are_text():
    tok = _tokenizer()
    ids = router_input.token_ids("<|im_start|>", tok)
    assert len(ids) > 1
    raw = router_input.load_tokenizer(Path(backbone.cached_dir()))
    raw.encode_special_tokens = False
    with pytest.raises(ValueError, match="special-token"):
        router_input.token_ids("x", raw)


# --- the backbone -----------------------------------------------------------------------------


def test_backbone_pin():
    assert backbone.MODEL_ID == "Qwen/Qwen3.5-0.8B"
    assert backbone.REVISION == "2fc06364715b967f1860aea9cf38778875588b17"
    assert all(re.fullmatch(r"[0-9a-f]{64}", h) for h in backbone.BACKBONE_FILES.values())
    assert {"config.json", "tokenizer.json", "model.safetensors-00001-of-00001.safetensors"} \
        <= set(backbone.BACKBONE_FILES)


def test_backbone_file_check(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="identity mismatch"):
        backbone.check_files(tmp_path, {"config.json": "0" * 64})
    import hashlib as h
    good = {"config.json": h.sha256(b"{}").hexdigest()}
    backbone.check_files(tmp_path, good)
    (tmp_path / "extra.safetensors").write_bytes(b"x")
    with pytest.raises(ValueError, match="unexpected model loading file"):
        backbone.check_files(tmp_path, good)
    with pytest.raises(ValueError, match="tokenizer"):
        backbone.check_tokenizer_file(tmp_path)


def test_cached_snapshot_matches_the_pins():
    directory = backbone.cached_dir()
    if directory is None:
        pytest.skip("the pinned backbone is not in the local cache")
    backbone.check_files(directory)


def test_pooling():
    rng = np.random.default_rng(1)
    h = rng.standard_normal((7, K.EMB_DIM)).astype(np.float32)
    m = backbone.pool(h, "mean")
    assert m.dtype == np.float32 and abs(float(np.linalg.norm(m)) - 1) < 1e-6
    ref = h.mean(0) / np.linalg.norm(h.mean(0))
    assert np.allclose(m, ref, atol=1e-6)
    t = backbone.pool(h, "tail")
    w = np.arange(1, 8, dtype=np.float32)
    tref = (h * w[:, None]).sum(0) / w.sum()
    assert np.allclose(t, tref / np.linalg.norm(tref), atol=1e-6)
    assert np.allclose(backbone.pool(h[:1], "tail"), backbone.pool(h[:1], "mean"))
    assert np.array_equal(backbone.pool(h), m)            # the compiled default is mean
    with pytest.raises(ValueError):
        backbone.pool(h, "max")


def test_features_width():
    e = np.zeros(K.EMB_DIM, dtype=np.float32)
    assert backbone.features({"messages": [{"role": "user", "content": "x"}]}, e, 10).shape \
        == (K.D_IN,)


@pytest.mark.skipif(os.environ.get("FUGAL_V6_BACKBONE_TEST") != "1",
                    reason="one real forward pass; set FUGAL_V6_BACKBONE_TEST=1 (needs the cache)")
def test_one_real_forward_pass():
    directory = backbone.cached_dir()
    if directory is None:
        pytest.skip("the pinned backbone is not in the local cache")
    tok = backbone.load_tokenizer(directory)
    case = _vectors()["cases"][0]
    ids, _n = router_input.encode(case["question"], tok)
    v = backbone.embed_ids(backbone.load_model(directory), ids)
    assert v.shape == (1024,) and v.dtype == np.float32
    assert abs(float(np.linalg.norm(v)) - 1) < 1e-5


# --- the head ---------------------------------------------------------------------------------


def _rand_head(rng, H=16, models=("a@low", "b@high", "c@medium"), d_in=K.D_IN, lam=0.5,
               scale=0.05):
    W1 = rng.standard_normal((H, d_in)) * scale / np.sqrt(d_in) * 10
    W2 = rng.standard_normal((len(models), H)) * 0.3
    for A in (W1, W2):
        norms = np.linalg.norm(A, axis=1, keepdims=True)
        A *= np.minimum(1.0, 2.5 / norms)
    return v6head.make_head(W1, rng.standard_normal(H) * 0.1, W2,
                            rng.standard_normal(len(models)) * 0.5, models, lam,
                            "test head", d_in=d_in,
                            input_spec=None if d_in == K.D_IN else
                            f"v6:W=2048:pool=mean:extra={d_in - 1024}")


def _rand_x(rng, n, d_in=K.D_IN):
    X = rng.standard_normal((n, d_in))
    X[:, :1024] /= np.linalg.norm(X[:, :1024], axis=1, keepdims=True)
    if d_in > 1024:
        X[:, 1024:] = rng.integers(0, 65, size=(n, d_in - 1024)) / 64
    return X.astype(np.float32)


def test_head_roundtrip():
    rng = np.random.default_rng(2)
    z = _rand_head(rng)
    head = v6head.load(v6head.to_bytes(z))
    assert head.models == ("a@low", "b@high", "c@medium")
    assert head.lam == Fraction(0.5) and head.hidden == 16
    assert head.input_spec == K.INPUT_SPEC and head.backbone_revision == backbone.REVISION


def _bad(z, **changes):
    z = dict(z)
    for k, v in changes.items():
        if v is None:
            z.pop(k)
        else:
            z[k] = v
    return z


@pytest.mark.parametrize("change,match", [
    (lambda z, r: _bad(z, extra=np.asarray(1.0)), "fields"),
    (lambda z, r: _bad(z, provenance=None), "fields"),
    (lambda z, r: _bad(z, input_spec=np.asarray("v6:W=4096:pool=mean:extra=0")), "input_spec"),
    (lambda z, r: _bad(z, backbone_revision=np.asarray("0" * 40)), "backbone_revision"),
    (lambda z, r: _bad(z, provenance=np.asarray("  ")), "provenance"),
    (lambda z, r: _bad(z, lam=np.asarray(0.0)), "lam"),
    (lambda z, r: _bad(z, lam=np.asarray(float(K.HEAD_LAM_MAX) * 1.5)), "lam"),
    (lambda z, r: _bad(z, lam=np.asarray(np.nan)), "lam"),
    (lambda z, r: _bad(z, lam=np.asarray(3)), "lam"),
    (lambda z, r: _bad(z, models=np.asarray(["a", "a", "b"])), "unique"),
    (lambda z, r: _bad(z, models=np.asarray(["a", "", "b"])), "unique"),
    (lambda z, r: _bad(z, W1=z["W1"].astype(">f4")), "little-endian"),
    (lambda z, r: _bad(z, b1=z["b1"][:-1]), "shape"),
    (lambda z, r: _bad(z, W1=np.where(np.arange(z["W1"].size).reshape(z["W1"].shape) == 0,
                                       np.float32(np.inf), z["W1"])), "finite"),
    (lambda z, r: _bad(z, W2=z["W2"] * 100), "norm"),
])
def test_head_refusals(change, match):
    rng = np.random.default_rng(3)
    z = _rand_head(rng)
    with pytest.raises(ValueError, match=match):
        v6head.validate(change(z, rng))


def test_head_size_limits():
    rng = np.random.default_rng(4)
    v6head.validate(_rand_head(rng, H=K.HEAD_HIDDEN_MAX))
    with pytest.raises(ValueError, match="W1"):
        _rand_head(rng, H=K.HEAD_HIDDEN_MAX + 1)
    many = [f"m{i}@low" for i in range(K.HEAD_ROWS_MAX)]
    v6head.validate(_rand_head(rng, H=4, models=many))
    with pytest.raises(ValueError, match="rows"):
        _rand_head(rng, H=4, models=many + ["one@more"])
    with pytest.raises(ValueError, match="W1"):         # 1,027 inputs while the flag is off
        v6head.validate(_rand_head(rng, d_in=1027), input_spec="v6:W=2048:pool=mean:extra=3")


def test_head_archive_bounds():
    with pytest.raises(ValueError):
        v6head.load(b"not a zip")
    with pytest.raises(ValueError, match="too large"):
        v6head.load(b"\0" * (config.HEAD_MAX_BYTES + 1))
    with pytest.raises(ValueError):
        v6head.load("text")


def test_forward_is_head_v2s_on_1024_inputs():
    rng = np.random.default_rng(5)
    head = v6head.validate(_rand_head(rng, H=32))
    X = _rand_x(rng, 40)
    rows = [2, 0]
    assert np.array_equal(v6head.forward(head.mlp, X, rows), head_v2.forward(head.mlp, X, rows))
    assert np.array_equal(v6head.forward(head.mlp, X, rows),
                          v6head.forward_exact(head.mlp, X, rows))


def test_forward_with_extra_inputs_is_exact():
    rng = np.random.default_rng(6)
    spec = "v6:W=2048:pool=mean:extra=3"
    head = v6head.validate(_rand_head(rng, H=24, d_in=1027), input_spec=spec, d_in=1027)
    X = _rand_x(rng, 30, 1027)
    assert np.array_equal(v6head.forward(head.mlp, X, [0, 1, 2]),
                          v6head.forward_exact(head.mlp, X, [0, 1, 2]))
    with pytest.raises(ValueError, match="align"):
        v6head.forward(head.mlp, X[:, :1024], [0])


def _menu(rng, n):
    return [v6head.EntryPrice(f"e{j}@low", int(rng.integers(0, 30_000_000)),
                              int(rng.integers(0, 120_000_000)), int(rng.integers(0, 4_000_000)))
            for j in range(n)]


def test_pick_matches_the_fraction_reference():
    rng = np.random.default_rng(7)
    random.seed(7)
    for trial in range(25):
        n = int(rng.integers(1, 9))
        entries = _menu(rng, n)
        odds = rng.integers(0, ODDS_SCALE + 1, size=(60, n)).astype(np.int16)
        # Force exact ties in some rows (same price and odds as an earlier entry).
        if n >= 2 and trial % 3 == 0:
            entries[1] = v6head.EntryPrice("tie@low", entries[0].price_in, entries[0].price_out,
                                           entries[0].out_mean)
            odds[::2, 1] = odds[::2, 0]
        have = sorted(random.sample(range(n), int(rng.integers(1, n + 1))))
        tokens = [int(t) for t in rng.integers(0, 99_073, size=60)]
        lam = Fraction(float(rng.uniform(0.001, 50)))
        got = v6head.pick_rows(odds, have, entries, tokens, lam)
        for q in range(60):
            assert got[q] == v6head.pick_exact(odds[q], have, entries, tokens[q], lam)


def test_pick_ties_go_to_the_earlier_entry():
    e = [v6head.EntryPrice("x@low", 10, 10, 1000), v6head.EntryPrice("y@low", 10, 10, 1000)]
    odds = np.array([[5000, 5000]], dtype=np.int16)
    assert v6head.pick_rows(odds, [0, 1], e, [100], Fraction(1)).tolist() == [0]
    assert v6head.pick_rows(odds, [1, 0], e, [100], Fraction(1)).tolist() == [1]
    assert v6head.pick_rows(odds, [], e, [100], Fraction(1)).tolist() == [-1]


def test_cost_is_per_question():
    # $3/M in, $15/M out (a dear entry) and $0.10/M in, $0.40/M out (a cheap one).
    dear = v6head.EntryPrice("dear@high", 3_000_000, 15_000_000, 800_000)
    cheap = v6head.EntryPrice("cheap@low", 100_000, 400_000, 800_000)
    assert v6head.cost(1000, dear) == Fraction(1000 * 3_000_000 * 1000 + 800_000 * 15_000_000,
                                               10**15)
    assert v6head.cost(30_000, dear) == Fraction(102, 1000)     # $0.09 in + $0.012 out
    odds = np.array([[9000, 8000], [9000, 8000]], dtype=np.int16)
    got = v6head.pick_rows(odds, [0, 1], [dear, cheap], [200, 30_000], Fraction(2))
    assert got.tolist() == [0, 1]        # a short chat buys the dear entry; a long agent turn not


def test_rows_off_the_menu_are_never_read(monkeypatch):
    rng = np.random.default_rng(8)
    z = _rand_head(rng, models=("a@low", "b@high", "future@max"))
    head = v6head.validate(z)
    menu = [v6head.EntryPrice("b@high", 1000, 4000, 500_000),
            v6head.EntryPrice("a@low", 100, 400, 500_000),
            v6head.EntryPrice("nohead@low", 1, 1, 1)]
    X = _rand_x(rng, 12)
    seen = []
    real = v6head.forward

    def spy(mlp, X_, rows):
        seen.append(list(rows))
        return real(mlp, X_, rows)

    monkeypatch.setattr(v6head, "forward", spy)
    res = v6head.picks(head, menu, X, [500] * 12)
    assert seen == [[1, 0]]               # b's row, then a's; never "future@max"'s
    assert res.entries == ("b@high", "a@low", "nohead@low")
    assert (res.odds[:, 2] == -1).all()
    assert set(res.picks) <= {"b@high", "a@low"}
    # Changing the off-menu row changes nothing.
    z2 = dict(z)
    W2 = z["W2"].copy()
    W2[2] = -W2[2]
    z2["W2"] = W2
    res2 = v6head.picks(v6head.validate(z2), menu, X, [500] * 12)
    assert res2.picks == res.picks and np.array_equal(res2.odds, res.odds)
    none = v6head.picks(head, [v6head.EntryPrice("x@low", 1, 1, 1)], X, [1] * 12)
    assert none.picks == (None,) * 12


def test_picks_are_deterministic_across_question_order():
    rng = np.random.default_rng(9)
    head = v6head.validate(_rand_head(rng, H=20))
    menu = [v6head.EntryPrice(m, 1000 * (i + 1), 3000 * (i + 1), 400_000)
            for i, m in enumerate(head.models)]
    X = _rand_x(rng, 50)
    tokens = [int(t) for t in rng.integers(1, 50_000, size=50)]
    a = v6head.picks(head, menu, X, tokens)
    perm = rng.permutation(50)
    b = v6head.picks(head, menu, X[perm], [tokens[i] for i in perm])
    assert [a.picks[i] for i in perm] == list(b.picks)
    assert np.array_equal(a.odds[perm], b.odds)


# --- the integer utility ----------------------------------------------------------------------


def test_cell_u_units():
    assert items.cell_u(K.Y_SCALE, 0) == 10**8                 # one right answer
    assert items.cell_u(0, 10**9) == -(K.L_NUM * 10**8 // K.L_DEN)   # $1 at L: L answers
    assert items.cell_u(0, 10**9, 12, 1) == -12 * 10**8        # $1 at L = 12: twelve answers
    assert items.cell_u(K.Y_SCALE, 10**9, 1, 1) == 0           # L = 1: $1 is one answer
    assert items.cell_u(0, 7, 3, 2) == -((3 * 7) // 20) == -1  # floor, per cell
    assert items.label_units(1) == K.Y_SCALE and items.label_units(0) == 0


@pytest.mark.parametrize("bad", [(1, 0), (5000, 0), (K.Y_SCALE, -1), (True, 0), (0, 1.5)])
def test_cell_u_refuses(bad):
    with pytest.raises(ValueError):
        items.cell_u(*bad)


def test_cell_u_is_exact_against_fractions():
    rng = random.Random(10)
    for _ in range(2000):
        y = rng.choice((0, K.Y_SCALE))
        c = rng.randrange(0, 10**12)
        ln, ld = rng.randrange(1, 10**6), rng.randrange(1, 10**4)
        exact = Fraction(K.U_PER_Y * y) - Fraction(ln * c, K.COST_DIV * ld)
        u = items.cell_u(y, c, ln, ld)
        assert exact <= u < exact + 1          # the cost term is floored, per cell
        # The sum of u is 10^8 x (answers - L x dollars) up to one unit per cell.
        assert abs(Fraction(u) - (Fraction(y, K.Y_SCALE) - Fraction(ln, ld) * Fraction(c, 10**9))
                   * K.UNITS_PER_ANSWER) < 1


def test_items_antisymmetric_with_negative_odd_differences():
    rng = random.Random(11)
    odd_negative = 0
    for _ in range(2000):
        cx, cy = rng.randrange(0, 10**10), rng.randrange(0, 10**10)
        yx, yy = rng.choice((0, K.Y_SCALE)), rng.choice((0, K.Y_SCALE))
        ln, ld = rng.randrange(1, 997), rng.randrange(1, 13)
        x = items.item_of_cells(yx, cx, yy, cy, ln, ld)
        assert x == -items.item_of_cells(yy, cy, yx, cx, ln, ld)
        assert x == items.item(items.cell_u(yx, cx, ln, ld), items.cell_u(yy, cy, ln, ld))
        if x < 0 and x % 2:
            odd_negative += 1
    assert odd_negative > 100
    # A worked case: equal labels, costs 1 and 2 nanodollars at L = 37 / 1.
    assert items.item_of_cells(0, 21, 0, 10, 37, 1) == -(37 * 21 // 10) + (37 * 10 // 10) == -40
    assert items.item_of_cells(0, 21, 0, 13, 37, 1) == -77 + 48 == -29
    assert items.item_of_cells(0, 13, 0, 21, 37, 1) == 29
    assert items.item(5, 5) == 0


# --- the fixtures fugal-core reuses byte for byte ---------------------------------------------
# fugal-core's tests pin the same two hashes: a regenerated file must be copied to both repos.
VECTORS_SHA256 = "f08e42e90499c5bc22b994688a8e6ed33ebd023bf9b738023f202c94ff52338a"
PICKS = ROOT / "tests" / "fixtures" / "v6_pick_vectors.json"
PICKS_SHA256 = "63eb666d1fc6566ebfad70bd0bcb948b845df084bf8d1d35bac5ceb956ef2e5e"


def _load_script(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "v6" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shared_fixture_hashes():
    assert hashlib.sha256(VECTORS.read_bytes()).hexdigest() == VECTORS_SHA256
    assert hashlib.sha256(PICKS.read_bytes()).hexdigest() == PICKS_SHA256


def test_pick_vectors_file_is_what_the_generator_writes():
    mod = _load_script("make_pick_vectors")
    assert mod.dumps(mod.build()) == PICKS.read_text(encoding="utf-8")


def test_pick_vectors_hold():
    import base64
    doc = json.loads(PICKS.read_text(encoding="utf-8"))
    menu = [v6head.EntryPrice(**e) for e in doc["menu"]]
    seen = set()
    for c in doc["cases"]:
        d_in = c["shape"][1]
        head = v6head.load(base64.b64decode(c["head_npz_b64"]), input_spec=c["input_spec"],
                           d_in=d_in)
        X = np.frombuffer(base64.b64decode(c["inputs_f32le_b64"]), dtype="<f4").reshape(c["shape"])
        res = v6head.picks(head, menu, X, c["in_tokens"])
        assert res.odds.tolist() == c["odds"] and list(res.picks) == c["picks"]
        seen |= set(c["picks"])
    assert len(seen) >= 3          # the pick moves with in_tokens
