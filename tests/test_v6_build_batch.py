"""v6 batch builder (scripts/v6/build_batch.py): schema manifest, H table, signing, determinism.
Fake embedder and estimated tokens only; the signing key is a throwaway made in the test."""
import json

import pytest

from scripts.v6 import build_batch as B
from scripts.v6 import common, public


def _key(tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    k = Ed25519PrivateKey.generate()
    p = tmp_path / "throwaway-test-key.pem"
    p.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()))
    return p


def _build(tmp_path, name, extra=()):
    out = tmp_path / name
    argv = ["--count", "40", "--seed-hex", "0badc0de", "--estimate-tokens", "--embedder", "fake",
            "--out", str(out), "--created", "2026-12-27", "--batch-id", "t1", *extra]
    assert B.main(argv) == 0
    return out


def test_build_signed_batch_verifies(tmp_path):
    key = _key(tmp_path)
    out = _build(tmp_path, "a", ["--sign-key", str(key), "--test-only-signing"])
    man = json.loads((out / "manifest.json").read_text())
    assert tuple(sorted(man)) == tuple(sorted(B.MANIFEST_KEYS))
    assert man["format"] == "fugal-batch-v6" and man["count"] == 40
    assert sum(man["families"].values()) == 1_000_000
    assert B.verify_manifest_signature(man)
    assert B.verify_batch(out) == []
    tampered = dict(man, count=41)
    assert not B.verify_manifest_signature(tampered)
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    assert len({r["qid"] for r in rows}) == 40
    assert (out / "emb.f32").stat().st_size == 40 * 1024 * 4
    assert (out / "table.bin").stat().st_size == 40 * 32


def test_build_is_deterministic_and_seed_stays_private(tmp_path):
    a, b = _build(tmp_path, "a"), _build(tmp_path, "b")
    ma, mb = (json.loads((d / "manifest.json").read_text()) for d in (a, b))
    assert ma["table_sha256"] == mb["table_sha256"]
    assert (a / "rows.jsonl").read_bytes() == (b / "rows.jsonl").read_bytes()
    for f in a.iterdir():
        assert b"0badc0de" not in f.read_bytes()
    info = json.loads((a / "batch_info.json").read_text())
    assert info["tokens"]["in_tokens"] == "estimate"
    assert info["signed"] is False


def test_weights_file_sets_the_mix(tmp_path):
    w = tmp_path / "w.json"
    w.write_text(json.dumps({"families": {"tool": 3, "chat": 1}, "length_buckets": {"short": 1}}))
    out = _build(tmp_path, "w", ["--weights", str(w), "--public-fraction", "0"])
    info = json.loads((out / "batch_info.json").read_text())
    assert info["counts"]["family"] == {"chat": 10, "tool": 30}
    assert set(info["counts"]["bucket_target"]) == {"short"}
    with pytest.raises(ValueError):
        w.write_text(json.dumps({"families": {"poetry": 1}}))
        B.read_weights(str(w))


def test_length_weights_flat_or_per_family_with_heavy_tailed_defaults(tmp_path):
    # D34: per-family defaults, chat mostly short, agent work mostly 2k-6k with a 20k-80k tail
    fam, buckets = B.read_weights(None)
    assert set(buckets) == set(common.FAMILIES)
    assert max(buckets["chat"], key=buckets["chat"].get) == "short"
    assert max(buckets["tool"], key=buckets["tool"].get) == "medium"
    assert buckets["patch"]["xlong"] > buckets["chat"]["xlong"] > 0
    assert [b[0] for b in common.LENGTH_BUCKETS] == ["short", "medium", "long", "xlong"]
    assert dict((n, (lo, hi)) for n, lo, hi in common.LENGTH_BUCKETS) == {
        "short": (0, 2_000), "medium": (2_000, 6_000), "long": (6_000, 20_000),
        "xlong": (20_000, 80_000)}
    w = tmp_path / "w.json"
    w.write_text(json.dumps({"length_buckets": {"chat": {"short": 1}, "patch": {"xlong": 2, "long": 1}}}))
    _f, b2 = B.read_weights(str(w))
    assert b2["chat"] == {"short": 1} and b2["patch"] == {"xlong": 2, "long": 1}
    assert b2["tool"] == common.DEFAULT_BUCKET_PPM_BY_FAMILY["tool"]
    w.write_text(json.dumps({"length_buckets": {"medium": 3}}))
    assert all(v == {"medium": 3} for v in B.read_weights(str(w))[1].values())
    for bad in ({"length_buckets": {"huge": 1}}, {"length_buckets": {"poetry": {"short": 1}}},
                {"length_buckets": {"short": 0}}, {"length_buckets": {"short": -1}}):
        w.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            B.read_weights(str(w))


def test_targets_stay_in_their_bucket_and_under_the_cap():
    import random
    rng = random.Random(4)
    for name, lo, hi in common.LENGTH_BUCKETS:
        for _ in range(200):
            t = B.target_tokens(rng, name)
            assert max(lo, 250) <= t <= min(hi, common.PROMPT_TOKEN_CAP)


def test_public_slice_is_tagged_in_metadata_only(tmp_path):
    src = tmp_path / "qa.jsonl"
    src.write_text("\n".join(json.dumps({"question": f"What is {i} + {i}?", "answer": str(2 * i),
                                         "normalize": "number"}) for i in range(1, 30)))
    w = tmp_path / "w.json"
    w.write_text(json.dumps({"families": {"reason": 1}}))
    out = _build(tmp_path, "p", ["--weights", str(w), "--public", f"jsonl:{src}:demo-qa:CC0-1.0",
                                 "--public-fraction", "0.5"])
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    tagged = [r for r in rows if r["source"] == "public:demo-qa"]
    assert len(tagged) == 20
    assert all("demo-qa" not in common.canonical(r["messages"]) for r in rows)


def test_public_licence_allowlist():
    with pytest.raises(ValueError, match="licence"):
        public.PublicSource("x", "GPL-3.0", "reason", [])


def test_plan_keeps_family_mix_and_reports_shortfall():
    slots, short = B.plan(100, b"s", {"tool": 1, "reason": 1}, 0.2, [public.builtin_source()])
    assert sum(1 for s in slots if s == ("public", "reason")) == 10
    assert short == {"tool": 10}
    assert sum(1 for s in slots if s[1] == "tool") == 50


def test_build_runs_strict_fp32_and_records_the_runtime(tmp_path):
    import torch
    before = (torch.backends.cudnn.allow_tf32, torch.are_deterministic_algorithms_enabled())
    seen = {}
    real = B._build

    def spy(args, runtime):
        seen["matmul"] = torch.backends.cuda.matmul.allow_tf32
        seen["cudnn"] = torch.backends.cudnn.allow_tf32
        seen["det"] = torch.are_deterministic_algorithms_enabled()
        return real(args, runtime)

    B._build = spy
    try:
        out = _build(tmp_path, "rt")
    finally:
        B._build = real
    assert seen == {"matmul": False, "cudnn": False, "det": True}
    rt = json.loads((out / "batch_info.json").read_text())["runtime"]
    assert rt["device"] == "cpu" and rt["dtype"] == "float32"
    assert rt["torch"] == torch.__version__ and rt["transformers"]
    assert rt["matmul_allow_tf32"] is False and rt["cudnn_allow_tf32"] is False
    assert rt["deterministic_algorithms"] is True and rt["float32_matmul_precision"] == "highest"
    # the process's own settings come back
    assert (torch.backends.cudnn.allow_tf32, torch.are_deterministic_algorithms_enabled()) == before


def test_a_batch_validators_would_refuse_is_never_signed(tmp_path):
    """Review round 2, #11: --sign-key refuses the fake embedder, estimated tokens, the
    placeholder public slice and a revision other than the pinned one (nothing is written)."""
    key = _key(tmp_path)
    with pytest.raises(SystemExit, match="refusing to sign"):
        B.main(["--count", "4", "--seed-hex", "01", "--estimate-tokens", "--embedder", "fake",
                "--out", str(tmp_path / "x"), "--sign-key", str(key)])
    assert not (tmp_path / "x" / "manifest.json").exists()


def test_signing_problems_names_each_rule(tmp_path):
    from fugal_subnet.v6 import backbone
    from fugal_subnet.v6 import constants as K

    class A:
        embedder, public_fraction, backbone_revision = "qwen", 0.0, None

    class Counted:
        method = "tokenizer:/x"

    assert B.signing_problems(A(), [], Counted(), K.W_TOKENS, K.POOLING) == []
    bad = A()
    bad.embedder, bad.public_fraction, bad.backbone_revision = "fake", 0.15, "0" * 40

    class Est:
        method = "estimate"
    probs = B.signing_problems(bad, [public.load("builtin")], Est(), 4096, K.POOLING)
    assert len(probs) == 5 and backbone.REVISION in " ".join(probs)


def test_test_only_signing_refuses_a_pinned_key(tmp_path, monkeypatch):
    from cryptography.hazmat.primitives import serialization

    from fugal_subnet.v6 import constants as K
    key = _key(tmp_path)
    pub = B.load_signing_key(str(key)).public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    monkeypatch.setattr(K, "BATCH_SIGNERS", (pub,))
    with pytest.raises(SystemExit, match="pinned"):
        B.main(["--count", "4", "--seed-hex", "01", "--estimate-tokens", "--embedder", "fake",
                "--out", str(tmp_path / "y"), "--sign-key", str(key), "--test-only-signing"])


# ---------- D37: generator admission is configuration, easy generators stay ----------
def test_batch1_held_out_generators_are_never_drawn(tmp_path):
    w = tmp_path / "w.json"
    w.write_text(json.dumps({"families": {"tool": 1}}))
    out = _build(tmp_path, "held", ["--weights", str(w)])
    info = json.loads((out / "batch_info.json").read_text())
    drawn = set(info["counts"]["generator"])
    assert drawn and not drawn & set(common.BATCH1_HELD_OUT)
    assert set(info["generators_excluded"]) == set(common.BATCH1_HELD_OUT)
    # still registered (config, not deletion), and back with --include-held-out
    assert set(common.BATCH1_HELD_OUT) <= set(info["generators_available"])
    back = _build(tmp_path, "back", ["--weights", str(w), "--include-held-out"])
    assert json.loads((back / "batch_info.json").read_text())["generators_excluded"] == {}


def test_admission_file_and_exclude_flag(tmp_path):
    from scripts.v6 import generators as G
    names = sorted(g.name for g in G.generators("chat"))
    split = {n: {"admitted": n != names[0], "admission": "every entry scores 0"} for n in names}
    adm = tmp_path / "pilot.json"
    adm.write_text(json.dumps({"generator_split": split}))
    w = tmp_path / "w.json"
    w.write_text(json.dumps({"families": {"chat": 1}}))
    out = _build(tmp_path, "adm", ["--weights", str(w), "--admission", str(adm),
                                   "--exclude-generator", names[1]])
    info = json.loads((out / "batch_info.json").read_text())
    assert names[0] in info["generators_excluded"] and names[1] in info["generators_excluded"]
    assert not set(info["counts"]["generator"]) & {names[0], names[1]}


def test_exclusions_refuse_unknown_names_and_empty_families(tmp_path):
    from scripts.v6 import generators as G
    with pytest.raises(ValueError, match="unknown generators"):
        _build(tmp_path, "typo", ["--exclude-generator", "tool.no_such_generator"])
    w = tmp_path / "w.json"
    w.write_text(json.dumps({"families": {"reason": 1}}))
    every = [x for g in G.generators("reason") for x in ("--exclude-generator", g.name)]
    with pytest.raises(ValueError, match="every generator of it is left out"):
        _build(tmp_path, "empty", ["--weights", str(w), *every])
