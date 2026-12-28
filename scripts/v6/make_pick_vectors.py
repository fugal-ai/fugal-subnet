"""Write (or check) the v6 pick vectors: tests/fixtures/v6_pick_vectors.json.

    uv run python scripts/v6/make_pick_vectors.py           # write the fixture
    uv run python scripts/v6/make_pick_vectors.py --check   # recompute, compare

Small seeded heads (one on 1,024 inputs, one on 1,027), a menu with an off-head entry, a row
for an id off the menu and two equal-priced entries, and questions of very different lengths.
For each: the head file (base64), the inputs (float32 little-endian, base64), in_tokens, and
the exact odds and picks fugal_subnet.v6.head computes. fugal-core keeps a byte-identical copy
and asserts its own pick gives the same odds and picks. $0, no network, no backbone.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fugal_subnet.v6 import head as v6head  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "v6_pick_vectors.json"
FORMAT = "fugal-pick-vectors-v6"


def _head(rng, H, models, d_in, lam):
    W1 = rng.standard_normal((H, d_in)) * 0.08
    W2 = rng.standard_normal((len(models), H)) * 0.6
    for A in (W1, W2):
        A *= np.minimum(1.0, 2.9 / np.linalg.norm(A, axis=1, keepdims=True))
    spec = f"v6:W=2048:pool=mean:extra={d_in - 1024}"
    # Biases that make the dear entries likelier, so the pick moves with in_tokens.
    b2 = np.array([2.0, 3.0, 0.5, -0.2, -0.1, 0.0]) + rng.standard_normal(len(models)) * 0.1
    return v6head.make_head(W1, rng.standard_normal(H) * 0.2, W2, b2, models, lam,
                            "pick vectors", input_spec=spec, d_in=d_in), spec


def _inputs(rng, q, d_in):
    X = rng.standard_normal((q, d_in))
    X[:, :1024] /= np.linalg.norm(X[:, :1024], axis=1, keepdims=True)
    if d_in > 1024:
        X[:, 1024:] = rng.integers(0, 65, size=(q, d_in - 1024)) / 64
    return X.astype("<f4")


MENU = [
    v6head.EntryPrice("anthropic/claude-sonnet@high", 3_000_000, 15_000_000, 900_000),
    v6head.EntryPrice("openai/gpt-mini@low", 250_000, 2_000_000, 600_000),
    v6head.EntryPrice("deepseek/chat@medium", 270_000, 1_100_000, 1_200_000),
    v6head.EntryPrice("qwen/coder@low", 270_000, 1_100_000, 1_200_000),    # same price as above
    v6head.EntryPrice("google/gemini-pro@high", 1_250_000, 10_000_000, 1_500_000),
    v6head.EntryPrice("nohead/model@low", 1, 1, 1),                          # no row in the head
]
TOKENS = [12, 480, 3_100, 17_000, 52_000, 99_072]


def build() -> dict:
    rng = np.random.default_rng(20261227)
    models = ["google/gemini-pro@high", "anthropic/claude-sonnet@high", "openai/gpt-mini@low",
              "deepseek/chat@medium", "qwen/coder@low", "future/model@max"]     # last: off menu
    cases = []
    for name, H, d_in, lam in (("plain_1024", 4, 1024, 2.5), ("extra_1027", 3, 1027, 0.75)):
        z, spec = _head(rng, H, models, d_in, lam)
        X = _inputs(rng, len(TOKENS), d_in)
        head = v6head.validate(z, input_spec=spec, d_in=d_in)
        res = v6head.picks(head, MENU, X, TOKENS)
        cases.append({
            "name": name, "input_spec": spec,
            "head_npz_b64": base64.b64encode(v6head.to_bytes(z)).decode("ascii"),
            "inputs_f32le_b64": base64.b64encode(X.tobytes()).decode("ascii"),
            "shape": list(X.shape), "in_tokens": TOKENS,
            "odds": res.odds.astype(int).tolist(), "picks": list(res.picks)})
    return {"format": FORMAT,
            "menu": [{"id": e.id, "price_in": e.price_in, "price_out": e.price_out,
                      "out_mean": e.out_mean} for e in MENU],
            "cases": cases}


def dumps(doc: dict) -> str:
    return json.dumps(doc, sort_keys=True, separators=(",", ":")) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="recompute and compare, write nothing")
    args = ap.parse_args(argv)
    doc = dumps(build())
    if args.check:
        same = FIXTURE.read_text(encoding="utf-8") == doc
        print("pick vectors match" if same else "pick vectors DIFFER")
        return 0 if same else 1
    FIXTURE.write_text(doc, encoding="utf-8")
    print(f"wrote {FIXTURE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
