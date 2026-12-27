#!/usr/bin/env python3
"""Build one signed v6 question batch (D16, D17, D29; schema sections 1 and 3). Offline, $0.

    # the real thing (GPU embedding, pinned tokenizer, signed by the key holder)
    python scripts/v6/build_batch.py --count 800000 --weights gateway_shares.json \\
        --seed-file ~/secure/batch-seed.bin --public hf:openai/gsm8k --embedder qwen --device cuda \\
        --sign-key ~/secure/pool-signing-key.pem --out /data/batches/b0001

    # a dry run anyone can do (fake embeddings, estimated tokens, unsigned)
    python scripts/v6/build_batch.py --count 200 --seed-hex 00ff --embedder fake --estimate-tokens \\
        --out /tmp/batch-dry

Writes into --out:
  rows.jsonl      private until drawn: one canonical question row per line, index order
  emb.f32         private until drawn: n x 1024 little-endian float32
  salts.bin       private until drawn: n x 32 bytes, salt_i = HMAC-SHA256(seed, domain || i)
  table.bin       n x 32 bytes, H[i] = sha256(salt_i || qid || canonical_row || emb_f32_le)
  manifest.json   the schema section 3 manifest (signed when --sign-key is given)
  batch_info.json private build record: counts by family / generator / length bucket / source,
                  licences, tokenizer and serializer used, embedder, self-test counts

The private seed never leaves the seed file; the manifest commits to sha256(seed). Mix weights
come from the gateway's request shares (categories and length buckets, never prompt text): a
JSON file {"families": {family: share}, "length_buckets": {bucket: share} or {family: {bucket:
share}}}; missing parts fall back to D23's starting mix and D34's heavy-tailed chat + agent
lengths (common.DEFAULT_BUCKET_PPM_BY_FAMILY; prompts at most 80,000 tokens). This script
never creates a signing key.

Generator admission (D37): every registered generator is drawn, easy ones included, except
those left out by configuration: common.BATCH1_HELD_OUT (prompts awaiting a fix; put back with
--include-held-out), any --exclude-generator, and with --admission <pilot-results.json> the
generators the pilot refused as broken (frontier entries fail them). The family mix still comes
from the traffic shares; a family whose generators are all left out is an error.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from fugal_subnet.v6 import backbone as BB  # noqa: E402
from fugal_subnet.v6 import batch as B  # noqa: E402
from fugal_subnet.v6 import constants as K  # noqa: E402
from scripts.v6 import common, embed, public  # noqa: E402
from scripts.v6 import generators as G  # noqa: E402
from scripts.v6.tokens import TokenCounter  # noqa: E402

MANIFEST_KEYS = tuple(sorted(B.MANIFEST_KEYS))


# ---------- signing ----------
def load_signing_key(path: str):
    """An Ed25519 private key from a PEM (PKCS#8) file, a raw 32-byte seed file, or a
    file holding the seed as 64 hex digits."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    data = Path(path).read_bytes()
    if data.lstrip().startswith(b"-----BEGIN"):
        key = serialization.load_pem_private_key(data, password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise ValueError("signing key is not Ed25519")
        return key
    s = data.strip()
    if len(s) == 64:
        return Ed25519PrivateKey.from_private_bytes(bytes.fromhex(s.decode()))
    if len(data) == 32:
        return Ed25519PrivateKey.from_private_bytes(data)
    raise ValueError("unrecognised signing key file")


def signed_bytes(manifest: dict) -> bytes:
    """The bytes the signature covers: the canonical manifest without `signature`
    (fugal_subnet.v6.batch.signed_bytes)."""
    return B.signed_bytes(manifest)


def sign_manifest(manifest: dict, key) -> dict:
    from cryptography.hazmat.primitives import serialization
    pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    out = dict(manifest, signer=pub.hex(), signature="")
    out["signature"] = key.sign(signed_bytes(out)).hex()
    return out


def verify_manifest_signature(manifest: dict) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(manifest["signer"])).verify(
            bytes.fromhex(manifest["signature"]), signed_bytes(manifest))
        return True
    except (InvalidSignature, ValueError, KeyError):
        return False


# ---------- planning ----------
def read_weights(path: str | None) -> tuple[dict, dict]:
    """(family weights, {family: {length bucket: weight}}) from the gateway shares file:

        {"families": {family: share},
         "length_buckets": {bucket: share} | {family: {bucket: share}}}

    A flat `length_buckets` applies to every family; a per-family one replaces the defaults
    of the families it names (D34: common.DEFAULT_BUCKET_PPM_BY_FAMILY, a heavy-tailed chat +
    agent mix). Missing parts fall back to the defaults."""
    fam = dict(common.DEFAULT_FAMILY_PPM)
    buckets = {f: dict(w) for f, w in common.DEFAULT_BUCKET_PPM_BY_FAMILY.items()}
    names = {b[0] for b in common.LENGTH_BUCKETS}

    def check(w: dict) -> dict:
        bad = set(w) - names
        if bad:
            raise ValueError(f"unknown length buckets in weights: {sorted(bad)}")
        if any(not isinstance(v, (int, float)) or v < 0 for v in w.values()):
            raise ValueError("a length bucket's share is a non-negative number")
        out = {k: v for k, v in w.items() if v > 0}
        if not out:
            raise ValueError("length bucket shares sum to zero")
        return out

    if path:
        doc = json.loads(Path(path).read_text())
        if "families" in doc:
            bad = set(doc["families"]) - set(common.FAMILIES)
            if bad:
                raise ValueError(f"unknown families in weights: {sorted(bad)}")
            fam = {k: v for k, v in doc["families"].items() if v > 0}
        if "length_buckets" in doc:
            lb = doc["length_buckets"]
            if not isinstance(lb, dict) or not lb:
                raise ValueError("length_buckets is {bucket: share} or {family: {bucket: share}}")
            if all(isinstance(v, dict) for v in lb.values()):
                bad = set(lb) - set(common.FAMILIES)
                if bad:
                    raise ValueError(f"unknown families in length_buckets: {sorted(bad)}")
                for f, w in lb.items():
                    buckets[f] = check(w)
            else:
                flat = check(lb)
                buckets = {f: dict(flat) for f in common.FAMILIES}
    return fam, buckets


def _weighted(rng, weights: dict):
    keys = sorted(weights)
    tot = sum(weights[k] for k in keys)
    x = rng.random() * tot
    for k in keys:
        x -= weights[k]
        if x < 0:
            return k
    return keys[-1]


def plan(count: int, seed: bytes, fam_w: dict, public_fraction: float, sources: list) -> tuple[list, dict]:
    """The batch's slots in index order: ("gen", family) or ("public", family).

    The family mix holds for the whole batch; within each family, `public_fraction`
    of its rows come from public sources of that family when there is one (D29's
    tagged slice). Families with no licensed public source are all generated; the
    shortfall is returned so the build record shows it. Deterministic from the seed;
    the order is shuffled so an index says nothing about its family or source."""
    counts = common.split_counts(count, fam_w)
    have = {s.family for s in sources}
    slots, shortfall = [], {}
    for f in sorted(counts):
        want = round(counts[f] * public_fraction)
        pub = want if f in have else 0
        if want > pub:
            shortfall[f] = want - pub
        slots += [("public", f)] * pub + [("gen", f)] * (counts[f] - pub)
    G.rng_for(seed, "order").shuffle(slots)
    return slots, shortfall


# The padding estimate can land over its target; targets stay this far under the cap (a row
# still over the cap is redrawn shorter, make_row's attempts).
TARGET_HEADROOM = 0.9


def target_tokens(rng, bucket: str) -> int:
    """A prompt length in `bucket`, drawn log-uniformly (D34: with the per-family bucket
    weights this gives a heavy tail, many short prompts and a few very long ones)."""
    lo, hi = next((lo, hi) for n, lo, hi in common.LENGTH_BUCKETS if n == bucket)
    lo = max(lo, 250)
    hi = min(hi, int(common.PROMPT_TOKEN_CAP * TARGET_HEADROOM))
    return int(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def excluded_generators(args) -> dict[str, str]:
    """{generator name: why it is left out of this batch} (D37). Unknown names are an error,
    so a typo never silently keeps a generator in."""
    known = {g.name for g in G.generators()}
    out: dict[str, str] = {}
    if not getattr(args, "include_held_out", False):
        for n in common.BATCH1_HELD_OUT:
            out[n] = "held out of batch 1 (common.BATCH1_HELD_OUT: prompt awaiting a fix)"
    for n in getattr(args, "exclude_generator", None) or []:
        out[n] = "--exclude-generator"
    adm = getattr(args, "admission", None)
    if adm:
        split = json.loads(Path(adm).read_text()).get("generator_split")
        if not isinstance(split, dict):
            raise ValueError(f"{adm}: no generator_split (a pilot results file is expected)")
        for n, v in split.items():
            if not v.get("admitted", False):
                out[n] = "refused by the pilot: " + str(v.get("admission", "not admitted"))
    bad = set(out) - known
    if bad:
        raise ValueError(f"unknown generators: {sorted(bad)}")
    return dict(sorted(out.items()))


def check_families_covered(fam_w: dict, excluded) -> None:
    for f in sorted(fam_w):
        if fam_w[f] > 0 and not [g for g in G.generators(f) if g.name not in excluded]:
            raise ValueError(f"family {f!r} has weight but every generator of it is left out")


def make_row(i: int, slot, seed: bytes, bucket_w: dict, sources: list, counter: TokenCounter,
             self_test: bool, attempt: int = 0, excluded=frozenset()):
    """(final row, meta) for index i. Generators in `excluded` are never drawn."""
    rng = G.rng_for(seed, "row", i, attempt)
    if slot[0] == "public":
        item_rng = G.rng_for(seed, "public-pick", i)
        fam_sources = [s for s in sources if s.family == slot[1]]
        src = fam_sources[item_rng.randrange(len(fam_sources))]
        it = public.rewrite(src, src.items[item_rng.randrange(len(src.items))], rng)
        bucket = None
    else:
        fam = slot[1]
        gens = [g for g in G.generators(fam) if g.name not in excluded]
        name = _weighted(rng, {g.name: g.weight for g in gens})
        bucket = _weighted(rng, bucket_w[fam])
        tt = target_tokens(rng, bucket)
        if attempt:
            tt = max(250, tt // (2 ** attempt))
        it = G.generate(name, rng, tt)
    if self_test:
        G.self_test(it)
    n = counter.count(it.row)
    row = common.finalize_row(it.row, n)
    return row, {"generator": it.meta.get("generator"), "bucket_target": bucket,
                 "bucket": common.bucket_of(n), "source": row["source"], "family": row["family"],
                 "self_tested": self_test, "in_tokens": n}


# ---------- signing ----------
class NotSignable(SystemExit):
    """A batch that validators would refuse: it is never signed with a real key."""


def signing_problems(args, sources, counter, w_tokens: int, pooling: str) -> list[str]:
    """Why a batch built with these settings would fail every validator's checks (D17: the
    4-row CPU embedding check; the manifest's window, pooling and backbone), [] when none."""
    out = []
    if args.embedder != "qwen":
        out.append(f"the embedder is {args.embedder!r}, not the pinned backbone (qwen)")
    if counter.method == "estimate":
        out.append("in_tokens are estimated, not counted with the pinned tokenizer")
    if args.public_fraction and any(s.placeholder for s in sources):
        out.append("the public slice is the built-in placeholder sample")
    if (args.backbone_revision or BB.REVISION) != BB.REVISION:
        out.append(f"the backbone revision is not the pinned {BB.REVISION}")
    if w_tokens != K.W_TOKENS or pooling != K.POOLING:
        out.append(f"W={w_tokens} pool={pooling} is not the v6 constants' "
                   f"W={K.W_TOKENS} pool={K.POOLING}")
    return out


def check_signable(args, sources, counter, w_tokens: int, pooling: str) -> None:
    """NotSignable before anything is built when --sign-key would sign a batch validators
    refuse. --test-only-signing lets a test key sign such a batch (fixtures), never a key
    that is a pinned batch signer."""
    problems = signing_problems(args, sources, counter, w_tokens, pooling)
    if not problems:
        return
    if args.test_only_signing:
        from cryptography.hazmat.primitives import serialization
        pub = load_signing_key(args.sign_key).public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
        if pub in K.BATCH_SIGNERS:
            raise NotSignable("--test-only-signing with a pinned batch signer's key: refused")
        return
    raise NotSignable("refusing to sign: " + "; ".join(problems)
                      + " (validators would refuse every epoch of this batch)")


# ---------- build ----------
def build(args) -> dict:
    """Build the batch under strict float32 and deterministic algorithms on any device (a GPU
    defaults to TF32 matmuls); the device and the torch / transformers versions are recorded
    in batch_info.json ("runtime"). torch's settings are restored afterwards."""
    with embed.strict_fp32_scope(args.device) as runtime:
        return _build(args, runtime)


def _build(args, runtime: dict) -> dict:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.seed_file:
        seed = Path(args.seed_file).read_bytes()
    else:
        seed = bytes.fromhex(args.seed_hex)
    if len(seed) < 1:
        raise ValueError("empty seed")
    fam_w, bucket_w = read_weights(args.weights)
    excluded = excluded_generators(args)
    check_families_covered(fam_w, excluded)
    sources = [public.load(s) for s in (args.public or ["builtin"])]
    if any(s.placeholder for s in sources) and args.public_fraction:
        print("WARNING: the public slice uses the built-in placeholder sample; D29 needs "
              "different-author, licensed sources (--public hf:<id> or jsonl:...)", file=sys.stderr)
    counter = TokenCounter(args.tokenizer, estimate=args.estimate_tokens)
    w_tokens = int(args.w_tokens or K.W_TOKENS)
    pooling = args.pooling or K.POOLING
    if args.sign_key:
        check_signable(args, sources, counter, w_tokens, pooling)
    emb = embed.make(args.embedder, w_tokens, device=args.device, pooling=pooling,
                     salt=hashlib.sha256(seed).digest(), model_dir=args.model_dir)
    slots, shortfall = plan(args.count, seed, fam_w, args.public_fraction, sources)
    if shortfall:
        print(f"NOTE: no licensed public source for {sorted(shortfall)}; the tagged slice is short by "
              f"{sum(shortfall.values())} rows (all generated instead)", file=sys.stderr)

    stats = {"generator": Counter(), "bucket": Counter(), "bucket_target": Counter(),
             "source": Counter(), "family": Counter(), "self_tested": 0, "retries": 0}
    seen_qids: set[str] = set()
    table = hashlib.sha256()
    rows_f = open(out / "rows.jsonl", "w", encoding="utf-8")
    emb_f = open(out / "emb.f32", "wb")
    salt_f = open(out / "salts.bin", "wb")
    tab_f = open(out / "table.bin", "wb")
    buf: list = []
    written = [0]

    def flush():
        if not buf:
            return
        vecs = emb.embed(buf)
        if vecs.shape != (len(buf), embed.DIM) or not np.isfinite(vecs).all():
            raise RuntimeError("embedder returned a bad array")
        for r, v in zip(buf, vecs):
            b = embed.emb_bytes(v)
            salt = common.row_salt(seed, written[0])
            h = common.row_hash(r, b, salt)
            rows_f.write(common.canonical(r) + "\n")
            emb_f.write(b)
            salt_f.write(salt)
            tab_f.write(h)
            table.update(h)
            written[0] += 1
        buf.clear()

    try:
        for i, slot in enumerate(slots):
            st = args.self_test_every > 0 and i % args.self_test_every == 0
            for attempt in range(6):
                row, meta = make_row(i, slot, seed, bucket_w, sources, counter, st, attempt,
                                     excluded=excluded)
                if row["in_tokens"] <= common.PROMPT_TOKEN_CAP and row["qid"] not in seen_qids:
                    break
                stats["retries"] += 1
            else:
                raise RuntimeError(f"row {i}: could not build a row under the prompt cap")
            common.validate_row(row)
            seen_qids.add(row["qid"])
            for k in ("generator", "bucket", "source", "family"):
                stats[k][meta[k]] += 1
            if meta["bucket_target"]:
                stats["bucket_target"][meta["bucket_target"]] += 1
            stats["self_tested"] += int(st)
            buf.append(row)
            if len(buf) >= args.embed_batch:
                flush()
            if args.progress and (i + 1) % args.progress == 0:
                print(f"{i + 1}/{len(slots)} rows", file=sys.stderr)
        flush()
    finally:
        rows_f.close(); emb_f.close(); salt_f.close(); tab_f.close()

    manifest = {
        "format": "fugal-batch-v6", "batch_id": args.batch_id,
        "created": args.created or dt.datetime.now(dt.timezone.utc).date().isoformat(),
        "count": len(slots), "families": common.to_ppm(dict(stats["family"])),
        "w_tokens": w_tokens, "pooling": pooling,
        "backbone_revision": args.backbone_revision or BB.REVISION,
        "table_sha256": table.hexdigest(), "seed_commitment": hashlib.sha256(seed).hexdigest(),
        "signature": "", "signer": "",
    }
    if args.sign_key:
        manifest = sign_manifest(manifest, load_signing_key(args.sign_key))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    info = {
        "batch_id": args.batch_id, "count": len(slots), "signed": bool(args.sign_key),
        "weights_file": args.weights, "family_weights_used": fam_w, "bucket_weights_used": bucket_w,
        "public_fraction": args.public_fraction, "public_shortfall": shortfall,
        "public_sources": [{"id": s.id, "spdx": s.spdx, "items": len(s.items), "placeholder": s.placeholder}
                           for s in sources],
        "tokens": counter.describe(), "embedder": emb.name, "runtime": runtime,
        "counts": {k: dict(sorted(v.items())) for k, v in stats.items() if isinstance(v, Counter)},
        "self_tested": stats["self_tested"], "retries": stats["retries"],
        "generators_available": [g.name for g in G.generators()],
        "generators_excluded": excluded, "admission_file": getattr(args, "admission", None),
    }
    (out / "batch_info.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    return manifest


def verify_batch(out: str) -> list[str]:
    """Problems with a built batch directory ([] when it checks out)."""
    p = Path(out)
    man = json.loads((p / "manifest.json").read_text())
    errs = []
    if tuple(sorted(man)) != tuple(sorted(MANIFEST_KEYS)):
        errs.append("manifest keys differ from the schema")
    rows = [json.loads(ln) for ln in (p / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    embs = np.frombuffer((p / "emb.f32").read_bytes(), dtype="<f4").reshape(len(rows), embed.DIM)
    tab = (p / "table.bin").read_bytes()
    salts = (p / "salts.bin").read_bytes()
    if len(rows) != man["count"] or len(tab) != 32 * len(rows) or len(salts) != 32 * len(rows):
        errs.append("count mismatch")
    for i, r in enumerate(rows):
        try:
            common.validate_row(r)
        except ValueError as e:
            errs.append(f"row {i}: {e}")
        if common.row_hash(r, embs[i].tobytes(), salts[32 * i: 32 * i + 32]) != tab[32 * i: 32 * i + 32]:
            errs.append(f"row {i}: H mismatch")
    if hashlib.sha256(tab).hexdigest() != man["table_sha256"]:
        errs.append("table_sha256 mismatch")
    if man["signature"] and not verify_manifest_signature(man):
        errs.append("bad signature")
    return errs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--out", required=True)
    seed = p.add_mutually_exclusive_group(required=True)
    seed.add_argument("--seed-file", help="file holding the private batch seed (bytes)")
    seed.add_argument("--seed-hex", help="private seed as hex (tests and dry runs)")
    p.add_argument("--batch-id", default="dry-run")
    p.add_argument("--weights", help="gateway request shares JSON (families, length_buckets)")
    p.add_argument("--exclude-generator", action="append", metavar="NAME",
                   help="leave this generator out of the batch (repeatable)")
    p.add_argument("--include-held-out", action="store_true",
                   help="draw the generators in common.BATCH1_HELD_OUT too")
    p.add_argument("--admission", metavar="PILOT_RESULTS",
                   help="leave out the generators this pilot results file refused (D37)")
    p.add_argument("--public", action="append", help="builtin | jsonl:<path>:<id>:<SPDX> | hf:<dataset>")
    p.add_argument("--public-fraction", type=float, default=0.15)
    p.add_argument("--embedder", choices=("fake", "qwen"), default="fake")
    p.add_argument("--device", default="cpu")
    p.add_argument("--embed-batch", type=int, default=64)
    p.add_argument("--tokenizer", help="path to the pinned tokenizer.json")
    p.add_argument("--estimate-tokens", action="store_true", help="estimate in_tokens (dry runs only)")
    p.add_argument("--w-tokens", type=int, help="router window W (default: the v6 constant)")
    p.add_argument("--pooling", choices=K.POOLING_CHOICES, help="pooling (default: the v6 constant)")
    p.add_argument("--model-dir", help="the pinned backbone's directory (default: the local hub snapshot)")
    p.add_argument("--backbone-revision")
    p.add_argument("--sign-key", help="Ed25519 private key file (held by the key holder)")
    p.add_argument("--test-only-signing", action="store_true",
                   help="tests and fixtures: let a key that is not a pinned signer sign a batch "
                        "built with the fake embedder or estimated tokens")
    p.add_argument("--self-test-every", type=int, default=1, help="self-test every Nth row (0: none)")
    p.add_argument("--created")
    p.add_argument("--progress", type=int, default=0)
    p.add_argument("--verify-max", type=int, default=50_000,
                   help="re-read and verify the written batch when count <= this (it loads every row)")
    args = p.parse_args(argv)
    if not 0 <= args.public_fraction < 1:
        p.error("--public-fraction must be in [0, 1)")
    man = build(args)
    errs = verify_batch(args.out) if args.count <= args.verify_max else ["(verify skipped: count over --verify-max)"]
    print(json.dumps({"manifest": man, "verify_errors": errs[:10]}, indent=2))
    return 1 if errs and not errs[0].startswith("(verify skipped") else 0


if __name__ == "__main__":
    sys.exit(main())
