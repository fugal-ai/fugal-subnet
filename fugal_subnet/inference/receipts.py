"""The receipt bundle of one epoch: which ledger dollars a relay signed for.

From the receipts activation block (`activation`, `FINNEY_INFERENCE_RECEIPTS_ON_BLOCK`) a
validator pays a miner only for the dollars of its ledger rows that per-request receipts,
signed inside the miner's attested relay (relay 2.0), back. The v1 ledger (`artifact`) is
unchanged; the bundle is four more files in the same epoch directory:

    receipts.jsonl            one leaf per receipt-backed request
    relays.jsonl              per (hotkey, TD key): the relay's attestation document
    receipts_manifest.json    sha256 and size of the two files, per-miner Merkle roots,
                              and the sha256 of the v1 manifest it belongs to
    receipts_manifest.sig     base64 ed25519 over receipts_manifest.json, by the key that
                              signed the v1 manifest

`fetch` reads them (the only function here that touches the network). `verify` is a pure
function of the four byte strings, the verified v1 `Ledger` and the pinned keys: it returns a
`Bundle` or raises `artifact.Refused`, and a refused bundle backs nothing. `backed` then holds
each leaf to its receipt and to the relay keys whose attestation verified (`attested`),
and answers the receipt-backed dollars per hotkey:

    per v1 row      backed = min(row earnings, sum of the row's valid leaves)
    per hotkey      the sum over its rows

When every leaf is valid this is exactly the v1 earnings, so the vector is the one a
validator on an earlier release computes; only receipt-less or bad-receipt dollars differ
(they burn).

The Merkle root of a miner's leaves is RFC 6962's Merkle Tree Hash over the leaf lines in
file order (`merkle_root`), so a miner can check its own requests against the signed root.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from fugal_subnet.inference import artifact
from fugal_subnet.inference.artifact import Refused

RECEIPTS = "receipts.jsonl"
RELAYS = "relays.jsonl"
RECEIPTS_MANIFEST = "receipts_manifest.json"
RECEIPTS_SIGNATURE = "receipts_manifest.sig"

SCHEMA_RECEIPT = "fugal.inference.receipt/2"
SCHEMA_LEAF = "fugal.inference.leaf/1"
SCHEMA_RELAY = "fugal.inference.relay/1"
SCHEMA_RECEIPTS_MANIFEST = "fugal.inference.receipts_manifest/1"
SCHEMA_ATTESTATION = "fugal.inference.attestation/1"
# What the relay's TD key signs: this prefix, then the receipt's canonical JSON.
RECEIPT_DOMAIN = b"fugal-inference-receipt/2\n"
# The relay major version whose receipts back dollars.
RELAY_MAJOR = 2

MAX_RECEIPTS_BYTES = 32 * 1024 * 1024
MAX_LEAVES = 100_000
MAX_LEAF_BYTES = 4096
MAX_RELAYS_BYTES = 16 * 1024 * 1024
MAX_RELAYS = 1024
MAX_RELAY_LINE_BYTES = 256 * 1024
MAX_RECEIPTS_MANIFEST_BYTES = 256 * 1024
MAX_RECEIPTS_SIGNATURE_BYTES = 256
MAX_TOKENS = 10**12

LEAF_FIELDS = frozenset(("schema", "miner_hotkey", "product", "provider", "request_id",
                         "earnings_ndollars", "receipt", "signature"))
RELAY_FIELDS = frozenset(("schema", "miner_hotkey", "td_pubkey", "attestation_info",
                          "tpm_intermediates"))
MANIFEST_FIELDS = frozenset(("schema", "netuid", "mechid", "epoch_id", "epoch_index", "key_id",
                             "ledger_manifest_sha256", "files", "miners"))
MINER_FIELDS = frozenset(("miner_hotkey", "leaves", "earnings_ndollars", "merkle_root"))
RECEIPT_TOKENS = ("input_tokens", "output_tokens", "cache_read_input_tokens",
                  "cache_creation_input_tokens")
RECEIPT_FIELDS = frozenset(("schema", "relay_version", "hotkey", "td_pubkey", "epoch_index",
                            "request_id", "provider", "upstream_host", "model_requested",
                            "model_echo", "streamed", "status", "body_sha256", "body_bytes",
                            "ts") + RECEIPT_TOKENS)

_HEX64 = re.compile(r"[0-9a-f]{64}")
_REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_VERSION = re.compile(r"([0-9]{1,4})\.([0-9]{1,4})\.([0-9]{1,4})")


@dataclass(frozen=True)
class Files:
    """The bundle's four files, as bytes."""

    receipts: bytes
    relays: bytes
    manifest: bytes
    signature: bytes


@dataclass(frozen=True)
class Leaf:
    miner_hotkey: str
    product: str
    provider: str
    request_id: str
    earnings_ndollars: int
    receipt: bytes        # the payload bytes the relay signed
    signature: bytes      # 64 bytes


@dataclass(frozen=True)
class RelayDoc:
    miner_hotkey: str
    td_pubkey: str        # hex
    attestation_info: dict
    tpm_intermediates: tuple[bytes, ...]


@dataclass(frozen=True)
class Bundle:
    """A verified bundle: its leaves in file order and its relay documents."""

    leaves: tuple[Leaf, ...]
    relays: Mapping[tuple[str, str], RelayDoc]

    def keys_used(self) -> set[tuple[str, str]]:
        """(hotkey, TD key hex) of every leaf whose receipt names one."""
        out = set()
        for leaf in self.leaves:
            try:
                doc = json.loads(leaf.receipt)
            except (ValueError, RecursionError):
                continue
            if isinstance(doc, dict) and isinstance(doc.get("td_pubkey"), str):
                out.add((leaf.miner_hotkey, doc["td_pubkey"]))
        return out


EMPTY = Bundle(leaves=(), relays={})


# ── Merkle ──────────────────────────────────────────────────────────────────

def _mth(items: list[bytes]) -> bytes:
    n = len(items)
    if n == 1:
        return hashlib.sha256(b"\x00" + items[0]).digest()
    k = 1
    while k * 2 < n:
        k *= 2
    return hashlib.sha256(b"\x01" + _mth(items[:k]) + _mth(items[k:])).digest()


def merkle_root(leaf_lines: Iterable[bytes]) -> str:
    """RFC 6962 Merkle Tree Hash (hex) over leaf lines, each without its
    newline, in order. At least one leaf."""
    items = [bytes(x) for x in leaf_lines]
    if not items:
        raise ValueError("a Merkle root needs at least one leaf")
    return _mth(items).hex()


def audit_path(leaf_lines: list[bytes], index: int) -> list[str]:
    """RFC 6962 audit path (hex, leaf to root) of leaf `index`: what a miner
    checks its inclusion with. Not used by the scorer."""
    items = [bytes(x) for x in leaf_lines]
    if not 0 <= index < len(items):
        raise ValueError("index outside the leaves")

    def path(m: int, d: list[bytes]) -> list[bytes]:
        if len(d) == 1:
            return []
        k = 1
        while k * 2 < len(d):
            k *= 2
        if m < k:
            return path(m, d[:k]) + [_mth(d[k:])]
        return path(m - k, d[k:]) + [_mth(d[:k])]

    return [h.hex() for h in path(index, items)]


def root_from_path(leaf_line: bytes, index: int, size: int, path: list[str]) -> str:
    """The root an audit path leads to (RFC 9162 §2.1.3.2)."""
    if not 0 <= index < size:
        raise ValueError("index outside the tree")
    fn, sn = index, size - 1
    r = hashlib.sha256(b"\x00" + bytes(leaf_line)).digest()
    for p in (bytes.fromhex(h) for h in path):
        if sn == 0:
            raise ValueError("the path is too long")
        if fn % 2 == 1 or fn == sn:
            r = hashlib.sha256(b"\x01" + p + r).digest()
            if fn % 2 == 0:
                while fn % 2 == 0 and fn != 0:
                    fn >>= 1
                    sn >>= 1
        else:
            r = hashlib.sha256(b"\x01" + r + p).digest()
        fn >>= 1
        sn >>= 1
    if sn != 0:
        raise ValueError("the path is too short")
    return r.hex()


# ── fetch ───────────────────────────────────────────────────────────────────

def fetch(base_url: str, epoch_id: str, *, get: Callable | None = None,
          budget_s: float = artifact.FETCH_BUDGET_S) -> Files | None:
    """The bundle of `epoch_id`, or None when it is not published (its
    manifest answers 404). Call it after the v1 ledger's `_FINALIZED` was
    read: the bundle is written before it, so a missing bundle then is a
    ledger published without one. Raises artifact.Unavailable (try again)
    and artifact.Refused (oversize, encoded)."""
    import time

    root = artifact.artifact_url(base_url, epoch_id)
    get = get or artifact._http_get
    started = time.monotonic()

    def read(name: str, limit: int) -> bytes:
        left = budget_s - (time.monotonic() - started)
        if left <= 0:
            raise artifact.Unavailable("the bundle fetch ran out of time")
        try:
            data = get(f"{root}/{name}", limit, timeout=left)
        except (Refused, artifact.Unavailable, artifact._Missing):
            raise
        except Exception as e:  # noqa: BLE001 - any transport failure is "not just now"
            raise artifact.Unavailable(f"{name}: {type(e).__name__}") from None
        if not isinstance(data, (bytes, bytearray)):
            raise artifact.Unavailable(f"{name}: the store answered no bytes")
        if len(data) > limit:
            raise Refused("oversize", f"{name} is larger than {limit} bytes")
        return bytes(data)

    try:
        manifest = read(RECEIPTS_MANIFEST, MAX_RECEIPTS_MANIFEST_BYTES)
    except artifact._Missing:
        return None
    try:
        return Files(manifest=manifest,
                     signature=read(RECEIPTS_SIGNATURE, MAX_RECEIPTS_SIGNATURE_BYTES),
                     relays=read(RELAYS, MAX_RELAYS_BYTES),
                     receipts=read(RECEIPTS, MAX_RECEIPTS_BYTES))
    except artifact._Missing as e:
        raise artifact.Unavailable(f"the receipt bundle of {epoch_id} lacks a file ({e})") \
            from None


# ── verify (the bundle as a whole) ──────────────────────────────────────────

def _lines(data: bytes, what: str, max_lines: int, max_line: int) -> list[bytes]:
    if not data:
        return []
    if not data.endswith(b"\n"):
        raise Refused("malformed", f"{what} does not end with a newline")
    lines = data[:-1].split(b"\n")
    if len(lines) > max_lines:
        raise Refused("oversize", f"{what}: {len(lines)} lines, at most {max_lines}")
    for number, line in enumerate(lines, start=1):
        if not line:
            raise Refused("malformed", f"{what} line {number} is empty")
        if len(line) > max_line:
            raise Refused("oversize", f"{what} line {number} is longer than {max_line} bytes")
    return lines


def _canonical_obj(line: bytes, where: str) -> dict:
    obj = artifact._loads(line, where)
    if type(obj) is not dict:
        raise Refused("schema", f"{where} is not an object")
    try:
        canonical = artifact.canonical_json(obj)
    except (ValueError, RecursionError):
        canonical = None
    if canonical != line:
        raise Refused("not_canonical", f"{where} is not the canonical serialisation of itself")
    return obj


def _b64_field(obj: dict, key: str, where: str) -> bytes:
    value = obj[key]
    if type(value) is not str:
        raise Refused("schema", f"{where}.{key} is not a string")
    try:
        raw = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise Refused("schema", f"{where}.{key} is not base64") from None
    if base64.b64encode(raw).decode("ascii") != value:
        raise Refused("schema", f"{where}.{key} is not canonical base64")
    return raw


def _hotkey(obj: dict, key: str, where: str) -> str:
    hotkey = artifact._text(obj, key, where)
    if artifact.account_of(hotkey) is None:
        raise Refused("bad_hotkey", f"{where}: the hotkey is not a canonical address")
    return hotkey


def _leaves(data: bytes) -> tuple[list[Leaf], list[bytes]]:
    lines = _lines(data, RECEIPTS, MAX_LEAVES, MAX_LEAF_BYTES)
    out, previous, seen = [], None, set()
    for number, line in enumerate(lines, start=1):
        where = f"{RECEIPTS} line {number}"
        obj = _canonical_obj(line, where)
        artifact._fields(obj, LEAF_FIELDS, where)
        if obj["schema"] != SCHEMA_LEAF:
            raise Refused("schema", f"{where}.schema is not {SCHEMA_LEAF!r}")
        request_id = artifact._text(obj, "request_id", where)
        if not _REQUEST_ID.fullmatch(request_id):
            raise Refused("schema", f"{where}.request_id is not a request id")
        signature = _b64_field(obj, "signature", where)
        if len(signature) != 64:
            raise Refused("schema", f"{where}.signature is not 64 bytes")
        leaf = Leaf(miner_hotkey=_hotkey(obj, "miner_hotkey", where),
                    product=artifact._text(obj, "product", where),
                    provider=artifact._text(obj, "provider", where),
                    request_id=request_id,
                    earnings_ndollars=artifact._amount(obj, "earnings_ndollars", where),
                    receipt=_b64_field(obj, "receipt", where), signature=signature)
        key = (leaf.miner_hotkey, leaf.request_id)
        if previous is not None and key <= previous:
            raise Refused("unsorted", f"{where} is out of (miner_hotkey, request_id) order")
        if request_id in seen:
            raise Refused("duplicate_row", f"{where} repeats request id {request_id!r}")
        seen.add(request_id)
        previous = key
        out.append(leaf)
    return out, lines


def _relays(data: bytes) -> dict[tuple[str, str], RelayDoc]:
    lines = _lines(data, RELAYS, MAX_RELAYS, MAX_RELAY_LINE_BYTES)
    out: dict[tuple[str, str], RelayDoc] = {}
    previous = None
    for number, line in enumerate(lines, start=1):
        where = f"{RELAYS} line {number}"
        obj = _canonical_obj(line, where)
        artifact._fields(obj, RELAY_FIELDS, where)
        if obj["schema"] != SCHEMA_RELAY:
            raise Refused("schema", f"{where}.schema is not {SCHEMA_RELAY!r}")
        hotkey = _hotkey(obj, "miner_hotkey", where)
        td = artifact._text(obj, "td_pubkey", where)
        if not _HEX64.fullmatch(td):
            raise Refused("schema", f"{where}.td_pubkey is not 64 lowercase hex characters")
        info = obj["attestation_info"]
        if type(info) is not dict:
            raise Refused("schema", f"{where}.attestation_info is not an object")
        chain = obj["tpm_intermediates"]
        if type(chain) is not list or len(chain) > 8 or any(
                type(c) is not str or not re.fullmatch(r"(?:[0-9a-f]{2}){1,8192}", c)
                for c in chain):
            raise Refused("schema", f"{where}.tpm_intermediates is not a list of hex DER")
        key = (hotkey, td)
        if previous is not None and key <= previous:
            raise Refused("unsorted", f"{where} is out of (miner_hotkey, td_pubkey) order")
        previous = key
        out[key] = RelayDoc(hotkey, td, info, tuple(bytes.fromhex(c) for c in chain))
    return out


def verify(files: Files, *, ledger, keys: Mapping[str, bytes]) -> Bundle:
    """The bundle these four files are, for the verified v1 `ledger`, or
    Refused. Pure. The signer must be the key that signed the ledger."""
    for name, data, limit in ((RECEIPTS, files.receipts, MAX_RECEIPTS_BYTES),
                              (RELAYS, files.relays, MAX_RELAYS_BYTES),
                              (RECEIPTS_MANIFEST, files.manifest, MAX_RECEIPTS_MANIFEST_BYTES),
                              (RECEIPTS_SIGNATURE, files.signature,
                               MAX_RECEIPTS_SIGNATURE_BYTES)):
        if type(data) is not bytes:
            raise Refused("malformed", f"{name} is not bytes")
        if len(data) > limit:
            raise Refused("oversize", f"{name} is {len(data)} bytes, at most {limit}")
    signer_key = keys.get(ledger.key_id)
    if signer_key is None:
        raise Refused("no_pinned_key", f"the ledger's key {ledger.key_id!r} is not pinned")
    signer = artifact._signer(files.manifest, files.signature, {ledger.key_id: signer_key})
    obj = _canonical_obj(files.manifest, RECEIPTS_MANIFEST)
    artifact._fields(obj, MANIFEST_FIELDS, RECEIPTS_MANIFEST)
    artifact._identity(obj, RECEIPTS_MANIFEST, schema_id=SCHEMA_RECEIPTS_MANIFEST,
                       netuid=ledger.netuid, mechid=1, epoch_id=ledger.epoch_id,
                       epoch_index=ledger.epoch_index)
    if artifact._text(obj, "key_id", RECEIPTS_MANIFEST) != signer:
        raise Refused("wrong_key", "the receipt manifest names another key than its signer")
    if artifact._text(obj, "ledger_manifest_sha256", RECEIPTS_MANIFEST) != ledger.manifest_sha256:
        raise Refused("wrong_ledger", "the receipt manifest is for another ledger manifest")

    files_listed = obj["files"]
    if type(files_listed) is not list or len(files_listed) != 2:
        raise Refused("schema", "receipts_manifest.files is not the two files")
    listed = {}
    for i, entry in enumerate(files_listed):
        where = f"{RECEIPTS_MANIFEST}.files[{i}]"
        artifact._fields(entry, artifact.MANIFEST_FILE_FIELDS, where)
        name = artifact._text(entry, "name", where)
        digest = artifact._text(entry, "sha256", where)
        if not _HEX64.fullmatch(digest):
            raise Refused("schema", f"{where}.sha256 is not 64 lowercase hex characters")
        listed[name] = (digest, artifact._amount(entry, "bytes", where))
    if [e.get("name") for e in files_listed] != [RECEIPTS, RELAYS]:
        raise Refused("schema", "receipts_manifest.files does not list receipts.jsonl and "
                                "relays.jsonl, in that order")
    for name, data in ((RECEIPTS, files.receipts), (RELAYS, files.relays)):
        digest, size = listed[name]
        if len(data) != size:
            raise Refused("wrong_size", f"{name} is {len(data)} bytes, the manifest says {size}")
        if hashlib.sha256(data).hexdigest() != digest:
            raise Refused("wrong_hash", f"{name} does not have the manifest's sha256")

    leaves, lines = _leaves(files.receipts)
    relays = _relays(files.relays)

    by_miner: dict[str, list[int]] = {}
    for i, leaf in enumerate(leaves):
        by_miner.setdefault(leaf.miner_hotkey, []).append(i)
    miners = obj["miners"]
    if type(miners) is not list:
        raise Refused("schema", "receipts_manifest.miners is not an array")
    previous = None
    named = []
    for i, entry in enumerate(miners):
        where = f"{RECEIPTS_MANIFEST}.miners[{i}]"
        artifact._fields(entry, MINER_FIELDS, where)
        hotkey = _hotkey(entry, "miner_hotkey", where)
        if previous is not None and hotkey <= previous:
            raise Refused("unsorted", f"{where} is out of hotkey order")
        previous = hotkey
        named.append(hotkey)
        idx = by_miner.get(hotkey, [])
        if artifact._amount(entry, "leaves", where) != len(idx) or not idx:
            raise Refused("wrong_total", f"{where} counts {entry['leaves']} leaves, the file "
                                         f"has {len(idx)}")
        if artifact._amount(entry, "earnings_ndollars", where) != sum(
                leaves[j].earnings_ndollars for j in idx):
            raise Refused("wrong_total", f"{where}.earnings_ndollars is not its leaves' sum")
        root = artifact._text(entry, "merkle_root", where)
        if root != merkle_root(lines[j] for j in idx):
            raise Refused("wrong_root", f"{where}.merkle_root is not its leaves' root")
    if set(named) != set(by_miner):
        raise Refused("wrong_total", "receipts_manifest.miners does not name every miner "
                                     "with leaves")
    return Bundle(leaves=tuple(leaves), relays=relays)


# ── each leaf ───────────────────────────────────────────────────────────────

def read_receipt(payload: bytes) -> dict:
    """A receipt payload as its fields, or ValueError naming the rule."""
    try:
        doc = artifact._loads(payload, "receipt")
    except Refused as e:
        raise ValueError(e.detail) from None
    if type(doc) is not dict or artifact.canonical_json(doc) != payload:
        raise ValueError("the receipt is not one canonical JSON object")
    if set(doc) != RECEIPT_FIELDS:
        raise ValueError("the receipt does not have exactly the receipt/2 fields")
    if doc["schema"] != SCHEMA_RECEIPT:
        raise ValueError(f"the receipt's schema is not {SCHEMA_RECEIPT!r}")
    for key in ("relay_version", "hotkey", "td_pubkey", "request_id", "provider",
                "upstream_host", "model_requested", "model_echo", "body_sha256"):
        if type(doc[key]) is not str:
            raise ValueError(f"receipt.{key} is not a string")
    for key in ("epoch_index", "status", "body_bytes", "ts") + RECEIPT_TOKENS:
        value = doc[key]
        if type(value) is not int or value < 0 or value > artifact.MAX_AMOUNT:
            raise ValueError(f"receipt.{key} is not a non-negative integer")
    if type(doc["streamed"]) is not bool:
        raise ValueError("receipt.streamed is not a boolean")
    version = _VERSION.fullmatch(doc["relay_version"])
    if version is None or int(version.group(1)) != RELAY_MAJOR:
        raise ValueError(f"the receipt is from relay {doc['relay_version'][:16]!r}, not "
                         f"major {RELAY_MAJOR}")
    if not _HEX64.fullmatch(doc["td_pubkey"]) or not _HEX64.fullmatch(doc["body_sha256"]):
        raise ValueError("receipt.td_pubkey or body_sha256 is not 64 lowercase hex")
    if doc["status"] != 200:
        raise ValueError("a receipt is for a 200 reply")
    if any(doc[k] > MAX_TOKENS for k in RECEIPT_TOKENS):
        raise ValueError("a token count is out of range")
    if doc["cache_read_input_tokens"] + doc["cache_creation_input_tokens"] > doc["input_tokens"]:
        raise ValueError("the cache counts exceed the input")
    return doc


def check_signature(payload: bytes, signature: bytes, td_pubkey_hex: str) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(td_pubkey_hex)).verify(
            signature, RECEIPT_DOMAIN + payload)
    except (InvalidSignature, ValueError):
        return False
    return True


def leaf_fault(leaf: Leaf, epoch_index: int, attested: Callable[[str, str], bool]) -> str | None:
    """Why `leaf` backs nothing, or None when it backs its dollars.
    `attested(hotkey, td_pubkey_hex)` says whether that relay key's
    attestation verified."""
    try:
        doc = read_receipt(leaf.receipt)
    except ValueError as e:
        return f"receipt: {e}"
    if doc["hotkey"] != leaf.miner_hotkey:
        return "the receipt is for another hotkey"
    if not attested(leaf.miner_hotkey, doc["td_pubkey"]):
        return "the relay key is not attested for this hotkey"
    if not check_signature(leaf.receipt, leaf.signature, doc["td_pubkey"]):
        return "the receipt's signature does not verify"
    if doc["epoch_index"] != int(epoch_index):
        return "the receipt is for another epoch"
    if doc["request_id"] != leaf.request_id:
        return "the receipt is for another request"
    if doc["provider"] != leaf.provider:
        return "the receipt is for another provider"
    return None


def backed(ledger, bundle: Bundle, attested: Callable[[str, str], bool]
           ) -> tuple[dict[str, int], dict]:
    """({hotkey: receipt-backed nanodollars}, report) for a verified ledger
    and its verified bundle. Pure given `attested`."""
    sums: dict[tuple[str, str, str], int] = {}
    faults: dict[str, int] = {}
    for leaf in bundle.leaves:
        why = leaf_fault(leaf, ledger.epoch_index, attested)
        if why is not None:
            reason = why.split(":")[0]
            faults[reason] = faults.get(reason, 0) + 1
            continue
        key = (leaf.miner_hotkey, leaf.product, leaf.provider)
        sums[key] = sums.get(key, 0) + leaf.earnings_ndollars
    out: dict[str, int] = {}
    unbacked = 0
    for row in ledger.rows:
        key = (row.miner_hotkey, row.product, row.provider)
        amount = min(row.earnings_ndollars, sums.get(key, 0))
        unbacked += row.earnings_ndollars - amount
        out[row.miner_hotkey] = out.get(row.miner_hotkey, 0) + amount
    report = {"leaves": len(bundle.leaves), "leaves_refused": sum(faults.values()),
              "leaf_faults": dict(sorted(faults.items())), "unbacked_ndollars": unbacked}
    return out, report
