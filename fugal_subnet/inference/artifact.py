"""The inference ledger of one epoch: fetch it, and decide whether to believe it.

The gateway publishes five files per epoch under
`<base url>/inference/v1/<epoch id>/`:

    aggregated.jsonl     one row per (miner hotkey, product, provider)
    epoch_summary.json   the pool inputs at one pinned block, and the totals
    manifest.json        sha256 and size of the two files above, the key id
    manifest.sig         base64 ed25519 signature over manifest.json's bytes
    _FINALIZED           written last: the sha256 of manifest.json

`fetch` reads them, each under a size cap counted on the bytes as they came
over the wire (no content encoding is accepted), and inside one time budget.
It is the only function here that touches the network. `verify` is a pure function
of the five byte strings and the pinned public keys: it returns a `Ledger`
or raises `Refused` with the rule that failed. Nothing of a refused artifact
is used.

What `verify` holds, in this order:

1. every file is within its size cap;
2. `_FINALIZED` names manifest.json's sha256;
3. the signature verifies over manifest.json's exact bytes under a pinned
   key, before a byte of the manifest is parsed, and the manifest names that
   key;
4. the manifest is for this subnet, mechanism 1 and this epoch, and lists
   the two files once each, with the sha256 and size the bytes have;
5. the manifest, the summary and every row pass this module's own checks
   and then the published schema. The schema alone is not enough: a JSON
   Schema `integer` admits `1.0`. Here every money and count field is an
   `int` that is not a `bool`, is not negative and fits in 63 bits; no
   object has a field the contract does not name, or the same field twice;
   a hotkey is a well-formed address of this chain;
6. every row is the one canonical serialisation of itself, rows are in
   strictly ascending (hotkey, product, provider) order (so none repeats),
   and the summary's row count and `total_earnings_ndollars` are the rows'.

The bytes are signed, so a second spelling of the same numbers is not the
same artifact: reordered rows, reordered keys and added whitespace are
refused, not read through.

Whether the summary's pool inputs are the chain's is `pool`'s question, and
what the rows are worth in weights is `ledger_scorer`'s.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

AGGREGATED = "aggregated.jsonl"
SUMMARY = "epoch_summary.json"
MANIFEST = "manifest.json"
SIGNATURE = "manifest.sig"
FINALIZED = "_FINALIZED"

ARTIFACT_PATH = "inference/v1"
SCHEMA_ROW = "fugal.inference.aggregated/1"
SCHEMA_SUMMARY = "fugal.inference.summary/1"
SCHEMA_MANIFEST = "fugal.inference.manifest/1"
SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"

# Size caps. A subnet has at most a few hundred miners, and a row is under
# 400 bytes: 8 MiB is some twenty thousand rows, far more than a real epoch,
# and small enough to hold and parse without a thought.
MAX_AGGREGATED_BYTES = 8 * 1024 * 1024
MAX_SUMMARY_BYTES = 64 * 1024
MAX_MANIFEST_BYTES = 16 * 1024
MAX_SIGNATURE_BYTES = 256
MAX_FINALIZED_BYTES = 128
MAX_ROWS = 50_000
MAX_ROW_BYTES = 2048
# Every money and count field: a non-negative integer a signed 64-bit column
# holds. Python's integers do not overflow; this bounds what one row can claim.
MAX_AMOUNT = 2**63 - 1
MAX_CARRIED_EPOCHS = 3

# One request, and the whole fetch of an epoch's five files. The step that
# fetches can run inside the validator's 60-second wait before a retried
# epoch, so the whole fetch is a fraction of that.
FETCH_TIMEOUT_S = 8.0
FETCH_BUDGET_S = 20.0

# The chain's address format: SS58 with prefix 42, a 32-byte account and a
# two-byte checksum.
SS58_PREFIX = 42
SS58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"

ROW_AMOUNTS = ("earnings_ndollars", "successful_requests", "failed_requests", "input_tokens",
               "output_tokens")
ROW_FIELDS = frozenset(("schema", "epoch_id", "epoch_index", "miner_hotkey", "product",
                        "provider") + ROW_AMOUNTS)
SUMMARY_AMOUNTS = ("pinned_block", "emission_alpha_rao", "miner_share_ppb", "mech_split_u16",
                   "pool_alpha_rao", "alpha_price_tao_ppb", "tao_usd_micro", "pool_ndollars",
                   "total_earnings_ndollars", "rows")
SUMMARY_FIELDS = frozenset(("schema", "netuid", "mechid", "epoch_id", "epoch_index",
                            "pinned_block_hash", "carried_from", "sources", "finalizer_version")
                           + SUMMARY_AMOUNTS)
MANIFEST_FIELDS = frozenset(("schema", "netuid", "mechid", "epoch_id", "epoch_index", "files",
                             "published_at_block", "key_id"))
MANIFEST_FILE_FIELDS = frozenset(("name", "sha256", "bytes"))

_HEX64 = re.compile(r"[0-9a-f]{64}")
_BLOCK_HASH = re.compile(r"0x[0-9a-f]{64}")
_EPOCH_ID_PATH = re.compile(r"[A-Za-z0-9_-]{1,64}")
_TRAILING_DIGITS = re.compile(r"[^0-9]*([0-9]{1,18})")
# The JSON Schema keywords the three shipped schemas use. A schema with any
# other keyword is not validated by guesswork: loading it fails.
_SCHEMA_KEYWORDS = frozenset((
    "$schema", "$id", "title", "type", "additionalProperties", "required", "properties", "const",
    "enum", "pattern", "minimum", "maximum", "items", "minItems", "maxItems"))
_SCHEMA_TYPES = frozenset(("object", "array", "string", "integer"))


class Refused(ValueError):
    """The artifact is not one this validator scores. `reason` is a short
    stable name for the rule that failed; the message says what was seen."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


class NotPublished(Exception):
    """The epoch has no `_FINALIZED` yet: nothing to read."""


class Unavailable(Exception):
    """The store could not be read just now (a timeout, a refused connection,
    a server error, a file missing behind `_FINALIZED`). Try again later."""


class _Missing(Exception):
    """One file answered 404."""


@dataclass(frozen=True)
class Files:
    """The five published files of one epoch, as bytes."""

    aggregated: bytes
    summary: bytes
    manifest: bytes
    signature: bytes
    finalized: bytes


@dataclass(frozen=True)
class Row:
    miner_hotkey: str
    product: str
    provider: str
    earnings_ndollars: int
    successful_requests: int
    failed_requests: int
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Summary:
    netuid: int
    epoch_id: str
    epoch_index: int
    pinned_block: int
    pinned_block_hash: str
    emission_alpha_rao: int
    miner_share_ppb: int
    mech_split_u16: int
    pool_alpha_rao: int
    alpha_price_tao_ppb: int
    tao_usd_micro: int
    pool_ndollars: int
    total_earnings_ndollars: int
    rows: int
    carried_from: tuple[str, ...]
    sources: tuple[tuple[str, str], ...]   # the free string map, sorted by key
    finalizer_version: str


@dataclass(frozen=True)
class Ledger:
    """A verified artifact: what `verify` returns and the scorer reads."""

    netuid: int
    epoch_id: str
    epoch_index: int
    key_id: str
    published_at_block: int
    manifest_sha256: str
    summary: Summary
    rows: tuple[Row, ...]

    def earnings(self) -> dict[str, int]:
        """Nanodollars per miner hotkey, over its products and providers."""
        out: dict[str, int] = {}
        for row in self.rows:
            out[row.miner_hotkey] = out.get(row.miner_hotkey, 0) + row.earnings_ndollars
        return out


# ── the pinned keys ─────────────────────────────────────────────────────────

def parse_keys(text: str) -> dict[str, bytes]:
    """`key_id=<64 hex>[,key_id=<64 hex>...]` as {key id: 32-byte public key}.
    Raises ValueError on anything else: a key that is not exactly a key
    pins nothing."""
    out: dict[str, bytes] = {}
    for part in (p.strip() for p in str(text or "").split(",")):
        if not part:
            continue
        key_id, sep, value = part.partition("=")
        key_id = key_id.strip()
        if not sep or not key_id:
            raise ValueError("a ledger key is written key_id=<64 hex characters>")
        out[key_id] = _key_bytes(key_id, value.strip())
    return out


def _key_bytes(key_id: str, value) -> bytes:
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
    else:
        text = str(value).strip().lower()
        if not _HEX64.fullmatch(text):
            raise ValueError(f"ledger key {key_id!r} is not 64 hex characters")
        raw = bytes.fromhex(text)
    if len(raw) != 32:
        raise ValueError(f"ledger key {key_id!r} is not a 32-byte ed25519 public key")
    return raw


def pinned_keys(genesis_hash: str | None) -> dict[str, bytes]:
    """The ledger signing keys this validator trusts on the chain with this
    genesis hash.

    On finney, and on a chain whose genesis could not be read, only the keys
    compiled into the release (`config.INFERENCE_LEDGER_KEYS`): no environment
    variable can add a signer there. On any other chain the keys in
    `FUGAL_INFERENCE_LEDGER_KEYS` count as well, so a local chain's rehearsal
    can sign its own ledger. No key, no ledger: the scorer burns.

    Every key, whatever the epochs it may sign for: the validator's step
    verifies against these and then holds the signer to its window
    (`activation.Selection.accepts`, checked in `ledger_scorer.decide`).
    Raises ValueError when a key is not exactly a key.
    """
    from fugal_subnet.inference import activation

    data = activation.shipped(genesis_hash)
    bad = [r for r in data.refused if "LEDGER_KEYS" in r]
    if bad:
        raise ValueError("; ".join(bad))
    return {k.key_id: k.public_key for k in data.keys}


# ── fetch ───────────────────────────────────────────────────────────────────

def artifact_url(base_url: str, epoch_id: str) -> str:
    """Where an epoch's files are. HTTPS only, except to this machine (a
    rehearsal's local store); no credentials, query or fragment in the URL."""
    parts = urlsplit(str(base_url or "").strip())
    host = (parts.hostname or "").lower()
    local = host in ("127.0.0.1", "localhost", "::1")
    if parts.scheme != "https" and not (parts.scheme == "http" and local):
        raise ValueError("the ledger URL must be https")
    if not host or parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("the ledger URL is a plain https base URL")
    if not _EPOCH_ID_PATH.fullmatch(str(epoch_id)):
        raise ValueError(f"epoch id {epoch_id!r} is not a path segment")
    return f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}/{ARTIFACT_PATH}/{epoch_id}"


def _http_get(url: str, limit: int, timeout: float, *, transport=None) -> bytes:
    """One GET, without redirects, reading at most `limit` bytes inside
    `timeout` seconds in all.

    The bytes counted are the bytes on the wire. The request asks for the
    body as it is (`Accept-Encoding: identity`), and a response that declares
    a content encoding anyway is refused before a byte of it is read: a client
    that decodes on the fly hands over each chunk inflated, and a few
    kilobytes of a compressed body can inflate past any cap before a count
    after the chunk sees it. A body that says it is larger than the cap is
    refused unread."""
    import httpx

    started = time.monotonic()
    try:
        with httpx.Client(timeout=min(timeout, FETCH_TIMEOUT_S), follow_redirects=False,
                          transport=transport,
                          headers={"User-Agent": "fugal-validator",
                                   "Accept-Encoding": "identity"}) as client:
            with client.stream("GET", url) as response:
                if response.status_code == 404:
                    raise _Missing(url)
                if response.status_code != 200:
                    raise Unavailable(f"HTTP {response.status_code}")
                encoding = response.headers.get("content-encoding")
                if encoding is not None:
                    raise Refused("encoded", f"the store answered with content encoding "
                                             f"{encoding[:32]!r}; the body must come as it is")
                declared = (response.headers.get("content-length") or "").strip()
                if declared.isdigit() and int(declared) > limit:
                    raise Refused("oversize", f"more than {limit} bytes")
                chunks, size = [], 0
                for chunk in response.iter_raw():
                    size += len(chunk)
                    if size > limit:
                        raise Refused("oversize", f"more than {limit} bytes")
                    if time.monotonic() - started > timeout:
                        raise Unavailable("the response took too long")
                    chunks.append(chunk)
                return b"".join(chunks)
    except httpx.HTTPError as e:
        raise Unavailable(type(e).__name__) from None


def fetch(base_url: str, epoch_id: str, *, get: Callable[[str, int, float], bytes] | None = None,
          budget_s: float = FETCH_BUDGET_S) -> Files:
    """The five files of `epoch_id`. Raises NotPublished when `_FINALIZED` is
    not there, Unavailable when the store cannot be read just now, and
    Refused when a file is larger than its cap.

    `get(url, limit, timeout)` returns a body of at most `limit` bytes, or
    raises; the default is one HTTPS GET.
    """
    root = artifact_url(base_url, epoch_id)
    get = get or _http_get
    started = time.monotonic()

    def read(name: str, limit: int) -> bytes:
        left = budget_s - (time.monotonic() - started)
        if left <= 0:
            raise Unavailable("the fetch ran out of time")
        try:
            data = get(f"{root}/{name}", limit, timeout=left)
        except (Refused, Unavailable, _Missing):
            raise
        except Exception as e:  # noqa: BLE001 - any transport failure is "not just now"
            raise Unavailable(f"{name}: {type(e).__name__}") from None
        if not isinstance(data, (bytes, bytearray)):
            raise Unavailable(f"{name}: the store answered no bytes")
        if len(data) > limit:
            raise Refused("oversize", f"{name} is larger than {limit} bytes")
        return bytes(data)

    try:
        finalized = read(FINALIZED, MAX_FINALIZED_BYTES)
    except _Missing:
        raise NotPublished(epoch_id) from None
    try:
        return Files(
            manifest=read(MANIFEST, MAX_MANIFEST_BYTES),
            signature=read(SIGNATURE, MAX_SIGNATURE_BYTES),
            summary=read(SUMMARY, MAX_SUMMARY_BYTES),
            aggregated=read(AGGREGATED, MAX_AGGREGATED_BYTES),
            finalized=finalized,
        )
    except _Missing as e:
        raise Unavailable(f"{epoch_id} is finalized but a file is missing ({e})") from None


# ── strict reading ──────────────────────────────────────────────────────────

def canonical_json(value) -> bytes:
    """The one serialisation the gateway signs rows in: keys sorted, no
    whitespace, UTF-8 as it is."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _loads(data: bytes, what: str):
    """Strict JSON: UTF-8 without a byte order mark, no duplicate key, no NaN
    or Infinity."""
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise Refused("malformed", f"{what} repeats the field {key!r}")
            out[key] = value
        return out

    def constant(name):
        raise Refused("malformed", f"{what} holds {name}, which is not JSON")

    try:
        text = data.decode("utf-8")
        if text.startswith("﻿"):
            raise Refused("malformed", f"{what} starts with a byte order mark")
        return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except Refused:
        raise
    except (ValueError, RecursionError) as e:
        raise Refused("malformed", f"{what} is not JSON ({type(e).__name__})") from None


@cache
def schema(name: str) -> dict:
    """A shipped schema (`schemas/<name>.schema.json`), refused if it uses a
    keyword `_conforms` does not implement."""
    loaded = json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))
    _known_schema(loaded, name)
    return loaded


def _known_schema(node, where: str) -> None:
    if not isinstance(node, dict):
        raise RuntimeError(f"schema {where}: not an object")
    unknown = set(node) - _SCHEMA_KEYWORDS
    if unknown:
        raise RuntimeError(f"schema {where}: keyword(s) {sorted(unknown)} are not implemented")
    if "type" in node and node["type"] not in _SCHEMA_TYPES:
        raise RuntimeError(f"schema {where}: type {node['type']!r} is not implemented")
    for key, child in node.get("properties", {}).items():
        _known_schema(child, f"{where}.{key}")
    for key in ("items", "additionalProperties"):
        if isinstance(node.get(key), dict):
            _known_schema(node[key], f"{where}.{key}")


def _is_number(value) -> bool:
    return type(value) in (int, float)


def _same_json(a, b) -> bool:
    if type(a) is bool or type(b) is bool:
        return a is b
    if _is_number(a) and _is_number(b):
        return a == b
    return type(a) is type(b) and a == b


def _conforms(value, node: dict, where: str) -> None:
    """JSON Schema, for the keywords the shipped schemas use and with the
    standard's meaning (so an `integer` here still admits `1.0`: the callers'
    own checks are what refuse it)."""
    def fail(why: str):
        raise Refused("schema", f"{where} {why}")

    kind = node.get("type")
    if kind == "object" and type(value) is not dict:
        fail("is not an object")
    if kind == "array" and type(value) is not list:
        fail("is not an array")
    if kind == "string" and type(value) is not str:
        fail("is not a string")
    if kind == "integer" and not (type(value) is int
                                  or (type(value) is float and value.is_integer())):
        fail("is not an integer")
    if "const" in node and not _same_json(value, node["const"]):
        fail(f"is not {node['const']!r}")
    if "enum" in node and not any(_same_json(value, option) for option in node["enum"]):
        fail("is not one of the allowed values")
    if "pattern" in node and type(value) is str and re.search(node["pattern"], value) is None:
        fail("does not match its pattern")
    if _is_number(value):
        if "minimum" in node and value < node["minimum"]:
            fail(f"is below {node['minimum']}")
        if "maximum" in node and value > node["maximum"]:
            fail(f"is above {node['maximum']}")
    if type(value) is dict:
        for key in node.get("required", ()):
            if key not in value:
                fail(f"lacks {key!r}")
        properties = node.get("properties", {})
        extra = node.get("additionalProperties", True)
        for key, child in value.items():
            if key in properties:
                _conforms(child, properties[key], f"{where}.{key}")
            elif extra is False:
                fail(f"has a field the contract does not name ({key!r})")
            elif isinstance(extra, dict):
                _conforms(child, extra, f"{where}.{key}")
    if type(value) is list:
        if "minItems" in node and len(value) < node["minItems"]:
            fail("has too few items")
        if "maxItems" in node and len(value) > node["maxItems"]:
            fail("has too many items")
        if isinstance(node.get("items"), dict):
            for i, child in enumerate(value):
                _conforms(child, node["items"], f"{where}[{i}]")


def _amount(obj: dict, key: str, where: str, maximum: int = MAX_AMOUNT) -> int:
    value = obj[key]
    if type(value) is not int:
        raise Refused("not_an_integer", f"{where}.{key} is {type(value).__name__} "
                                        f"{value!r}, not an integer")
    if value < 0:
        raise Refused("negative", f"{where}.{key} is {value}")
    if value > maximum:
        raise Refused("out_of_range", f"{where}.{key} is above {maximum}")
    return value


def _text(obj: dict, key: str, where: str) -> str:
    value = obj[key]
    if type(value) is not str:
        raise Refused("schema", f"{where}.{key} is not a string")
    return value


def _fields(obj, expected: frozenset, where: str) -> None:
    if type(obj) is not dict:
        raise Refused("schema", f"{where} is not an object")
    if set(obj) != expected:
        extra, missing = sorted(set(obj) - expected), sorted(expected - set(obj))
        raise Refused("unknown_field" if extra else "schema",
                      f"{where} has unknown field(s) {extra} and lacks {missing}")


def account_of(address: str) -> bytes | None:
    """The 32-byte account of a canonical SS58 address with this chain's
    prefix, or None. One account has exactly one such address, so two rows
    name the same miner only if their hotkey strings are equal."""
    if type(address) is not str or not 40 <= len(address) <= 60:
        return None
    number = 0
    for char in address:
        digit = SS58_ALPHABET.find(char)
        if digit < 0:
            return None
        number = number * 58 + digit
    try:
        raw = number.to_bytes(35, "big")
    except OverflowError:
        return None
    if raw[0] != SS58_PREFIX:
        return None
    if hashlib.blake2b(b"SS58PRE" + raw[:33], digest_size=64).digest()[:2] != raw[33:]:
        return None
    return raw[1:33] if ss58_address(raw[1:33]) == address else None


def ss58_address(account: bytes) -> str:
    """The chain's address of a 32-byte account."""
    if len(account) != 32:
        raise ValueError("an account is 32 bytes")
    body = bytes([SS58_PREFIX]) + bytes(account)
    raw = body + hashlib.blake2b(b"SS58PRE" + body, digest_size=64).digest()[:2]
    number, out = int.from_bytes(raw, "big"), ""
    while number:
        number, digit = divmod(number, 58)
        out = SS58_ALPHABET[digit] + out
    return out


# ── verify ──────────────────────────────────────────────────────────────────

def _b64(data: bytes) -> bytes | None:
    """Canonical standard base64, with at most one trailing newline."""
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        return None
    if text.endswith("\n"):
        text = text[:-1]
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return None
    return raw if base64.b64encode(raw).decode("ascii") == text else None


def _signer(manifest: bytes, signature: bytes, keys: Mapping[str, bytes]) -> str:
    """The id of the pinned key whose ed25519 signature over `manifest` this
    is. Raises Refused when there is none."""
    # Imported here so that everything else in this module needs only the
    # standard library. A node without the library fails loudly (ImportError,
    # which the scorer turns into a burn), not by refusing quietly.
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    raw = _b64(signature)
    if raw is None or len(raw) != 64:
        raise Refused("bad_signature", "manifest.sig is not one base64 ed25519 signature")
    if not keys:
        raise Refused("no_pinned_key", "this release pins no ledger signing key")
    for key_id in sorted(keys):
        try:
            Ed25519PublicKey.from_public_bytes(bytes(keys[key_id])).verify(raw, manifest)
        except (InvalidSignature, ValueError):
            continue
        return key_id
    raise Refused("bad_signature", "manifest.sig does not verify over manifest.json under a "
                                   "pinned key")


def _identity(obj: dict, where: str, *, schema_id: str, netuid: int, mechid: int, epoch_id: str,
              epoch_index: int) -> None:
    """The fields that say whose artifact this is, and for which epoch."""
    if obj["schema"] != schema_id or type(obj["schema"]) is not str:
        raise Refused("schema", f"{where}.schema is not {schema_id!r}")
    if "netuid" in obj and (_amount(obj, "netuid", where) != netuid):
        raise Refused("wrong_netuid", f"{where} is for netuid {obj['netuid']}, not {netuid}")
    if "mechid" in obj and (_amount(obj, "mechid", where) != mechid):
        raise Refused("wrong_mechid", f"{where} is for mechanism {obj['mechid']}, not {mechid}")
    if _text(obj, "epoch_id", where) != epoch_id \
            or _amount(obj, "epoch_index", where) != epoch_index:
        raise Refused("wrong_epoch", f"{where} is for epoch {obj['epoch_id']!r} (index "
                                     f"{obj['epoch_index']!r}), not {epoch_id!r} ({epoch_index})")


def _manifest(data: bytes, signer: str, ident: dict) -> tuple[int, dict[str, tuple[str, int]]]:
    obj = _loads(data, MANIFEST)
    _fields(obj, MANIFEST_FIELDS, MANIFEST)
    _identity(obj, MANIFEST, schema_id=SCHEMA_MANIFEST, **ident)
    if _text(obj, "key_id", MANIFEST) != signer:
        raise Refused("wrong_key", f"the manifest names key {obj['key_id']!r} and is signed by "
                                   f"{signer!r}")
    published = _amount(obj, "published_at_block", MANIFEST)
    listed: dict[str, tuple[str, int]] = {}
    if type(obj["files"]) is not list:
        raise Refused("schema", "manifest.files is not an array")
    for i, entry in enumerate(obj["files"]):
        where = f"{MANIFEST}.files[{i}]"
        _fields(entry, MANIFEST_FILE_FIELDS, where)
        name, digest = _text(entry, "name", where), _text(entry, "sha256", where)
        if name not in (AGGREGATED, SUMMARY) or name in listed:
            raise Refused("schema", f"{where} names {name!r}: each of the two files once")
        if not _HEX64.fullmatch(digest):
            raise Refused("schema", f"{where}.sha256 is not 64 lowercase hex characters")
        listed[name] = (digest, _amount(entry, "bytes", where))
    if set(listed) != {AGGREGATED, SUMMARY}:
        raise Refused("schema", "the manifest does not list both files")
    _conforms(obj, schema("manifest"), MANIFEST)
    return published, listed


def _summary(data: bytes, ident: dict, epoch_id_of: Callable[[int], str]) -> Summary:
    obj = _loads(data, SUMMARY)
    _fields(obj, SUMMARY_FIELDS, SUMMARY)
    _identity(obj, SUMMARY, schema_id=SCHEMA_SUMMARY, **ident)
    amounts = {key: _amount(obj, key, SUMMARY) for key in SUMMARY_AMOUNTS}
    if amounts["miner_share_ppb"] > 10**9:
        raise Refused("out_of_range", "miner_share_ppb is above one")
    if amounts["mech_split_u16"] > 65535:
        raise Refused("out_of_range", "mech_split_u16 is above 65535")
    block_hash = _text(obj, "pinned_block_hash", SUMMARY)
    if not _BLOCK_HASH.fullmatch(block_hash):
        raise Refused("schema", "pinned_block_hash is not a block hash")
    carried = obj["carried_from"]
    if type(carried) is not list or len(carried) > MAX_CARRIED_EPOCHS \
            or len(set(map(str, carried))) != len(carried):
        raise Refused("schema", f"carried_from is not at most {MAX_CARRIED_EPOCHS} distinct "
                                "epoch ids")
    for item in carried:
        # An epoch id is whatever the one source says it is: an id is read
        # back only to ask that source for the same string.
        match = _TRAILING_DIGITS.fullmatch(item) if type(item) is str else None
        if match is None or int(match.group(1)) >= ident["epoch_index"] \
                or epoch_id_of(int(match.group(1))) != item:
            raise Refused("schema", f"carried_from holds {item!r}, which is not an earlier epoch")
    sources = obj["sources"]
    if type(sources) is not dict or any(type(v) is not str for v in sources.values()):
        raise Refused("schema", "sources is not an object of strings")
    version = _text(obj, "finalizer_version", SUMMARY)
    _conforms(obj, schema("epoch_summary"), SUMMARY)
    return Summary(netuid=obj["netuid"], epoch_id=obj["epoch_id"], epoch_index=obj["epoch_index"],
                   pinned_block_hash=block_hash, carried_from=tuple(carried),
                   sources=tuple(sorted(sources.items())),
                   finalizer_version=version, **amounts)


def _rows(data: bytes, ident: dict) -> tuple[Row, ...]:
    if not data:
        return ()
    lines = (data[:-1] if data.endswith(b"\n") else data).split(b"\n")
    if len(lines) > MAX_ROWS:
        raise Refused("oversize", f"{len(lines)} rows, at most {MAX_ROWS}")
    row_schema = schema("aggregated_row")
    out: list[Row] = []
    previous = None
    for number, line in enumerate(lines, start=1):
        where = f"{AGGREGATED} line {number}"
        if not line:
            raise Refused("malformed", f"{where} is empty")
        if len(line) > MAX_ROW_BYTES:
            raise Refused("oversize", f"{where} is longer than {MAX_ROW_BYTES} bytes")
        obj = _loads(line, where)
        if type(obj) is not dict:
            raise Refused("schema", f"{where} is not an object")
        try:
            canonical = canonical_json(obj)
        except (ValueError, RecursionError):
            canonical = None
        if canonical != line:
            raise Refused("not_canonical", f"{where} is not the canonical serialisation of "
                                           "itself (key order, whitespace or escaping)")
        _fields(obj, ROW_FIELDS, where)
        _identity(obj, where, schema_id=SCHEMA_ROW, **ident)
        hotkey = _text(obj, "miner_hotkey", where)
        if account_of(hotkey) is None:
            raise Refused("bad_hotkey", f"{where}: the hotkey is not a canonical address of "
                                        "this chain")
        row = Row(miner_hotkey=hotkey, product=_text(obj, "product", where),
                  provider=_text(obj, "provider", where),
                  **{key: _amount(obj, key, where) for key in ROW_AMOUNTS})
        _conforms(obj, row_schema, where)
        key = (row.miner_hotkey, row.product, row.provider)
        if previous is not None and key == previous:
            raise Refused("duplicate_row", f"{where} repeats (hotkey, product, provider)")
        if previous is not None and key < previous:
            raise Refused("unsorted", f"{where} is out of (hotkey, product, provider) order")
        previous = key
        out.append(row)
    return tuple(out)


def verify(files: Files, *, keys: Mapping[str, bytes], netuid: int, epoch_index: int,
           epoch_id_of: Callable[[int], str], mechid: int = 1) -> Ledger:
    """The ledger these five files are, for `netuid`'s mechanism `mechid` and
    the epoch `epoch_index`, or Refused. Pure: the same bytes and keys give
    the same answer on every validator. `epoch_id_of` is
    `slicer.epoch_id_for_block`, the one source of an epoch id."""
    for name, data, limit in ((AGGREGATED, files.aggregated, MAX_AGGREGATED_BYTES),
                              (SUMMARY, files.summary, MAX_SUMMARY_BYTES),
                              (MANIFEST, files.manifest, MAX_MANIFEST_BYTES),
                              (SIGNATURE, files.signature, MAX_SIGNATURE_BYTES),
                              (FINALIZED, files.finalized, MAX_FINALIZED_BYTES)):
        if type(data) is not bytes:
            raise Refused("malformed", f"{name} is not bytes")
        if len(data) > limit:
            raise Refused("oversize", f"{name} is {len(data)} bytes, at most {limit}")
    if type(netuid) is not int or type(epoch_index) is not int or type(mechid) is not int \
            or epoch_index < 0:
        raise ValueError("netuid, mechid and epoch index are non-negative integers")
    epoch_id = epoch_id_of(epoch_index)
    ident = {"netuid": netuid, "mechid": mechid, "epoch_id": epoch_id, "epoch_index": epoch_index}

    manifest_sha256 = hashlib.sha256(files.manifest).hexdigest()
    finalized = files.finalized[:-1] if files.finalized.endswith(b"\n") else files.finalized
    if finalized != manifest_sha256.encode("ascii"):
        raise Refused("not_finalized", "_FINALIZED is not the sha256 of manifest.json")
    signer = _signer(files.manifest, files.signature, keys)

    published, listed = _manifest(files.manifest, signer, ident)
    for name, data in ((AGGREGATED, files.aggregated), (SUMMARY, files.summary)):
        digest, size = listed[name]
        if len(data) != size:
            raise Refused("wrong_size", f"{name} is {len(data)} bytes, the manifest says {size}")
        if hashlib.sha256(data).hexdigest() != digest:
            raise Refused("wrong_hash", f"{name} does not have the manifest's sha256")

    summary = _summary(files.summary, ident, epoch_id_of)
    rows = _rows(files.aggregated, ident)
    if summary.rows != len(rows):
        raise Refused("wrong_total", f"the summary counts {summary.rows} rows, the file has "
                                     f"{len(rows)}")
    total = sum(row.earnings_ndollars for row in rows)
    if summary.total_earnings_ndollars != total:
        raise Refused("wrong_total", f"total_earnings_ndollars is "
                                     f"{summary.total_earnings_ndollars}, the rows sum to {total}")
    return Ledger(netuid=netuid, epoch_id=epoch_id, epoch_index=epoch_index, key_id=signer,
                  published_at_block=published, manifest_sha256=manifest_sha256, summary=summary,
                  rows=rows)
