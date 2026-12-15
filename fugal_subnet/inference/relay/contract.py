"""The gateway <-> relay protocol, as the relay's side holds it.

The gateway is a separate program and this repository cannot import it, so the
few lines both sides need are written again here. They are held equal by a
shared test vector (tests/test_inference_relay_contract.py): a change on one
side that the other does not make fails that test, not a live request.

Nothing here reads configuration. Standard library only.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
from pathlib import Path

DOMAIN = b"fugal-inference/1"

# Request headers the gateway sends. The relay removes every one of them, and
# every credential header the caller sent, before it calls the upstream.
H_NODE_KEY = "x-fugal-node-key"              # proves the caller is the gateway
H_PROVIDER = "x-fugal-provider"              # which measured upstream to call
H_SLOT = "x-fugal-slot"                      # which of the miner's keys for it
H_REQUEST_ID = "x-fugal-request-id"          # the gateway's id, echoed in the receipt
H_UPSTREAM_MODEL = "x-fugal-upstream-model"  # the model the upstream must be asked for
H_EPOCH = "x-fugal-epoch"                    # the gateway's billing epoch, echoed in the receipt

# Response header: base64 ed25519 signature by the TD key over the receipt
# domain and the canonical JSON of the receipt (receipt.py).
H_RECEIPT = "x-fugal-receipt"
# The exact bytes that signature covers, base64. Not in the gateway's header
# list: without them a verifier cannot rebuild the receipt, since `ts` is the
# relay's own clock.
H_RECEIPT_PAYLOAD = "x-fugal-receipt-payload"

# The SSE event that carries a stream's receipt, written by the relay after
# the upstream's last byte. Reserved like the cut event: an upstream's own
# event of this name never reaches the gateway.
RECEIPT_EVENT_NAME = b"fugal_relay_receipt"

ATTESTATION_PATH = "/attestation/info"       # GET ?nonce=<hex>; no node key
HEALTH_PATH = "/healthz"

SCHEMA_ATTESTATION = "fugal.inference.attestation/1"
SCHEMA_UPSTREAMS = "fugal.inference.upstreams/1"
SCHEMA_WORKER = "fugal.inference.worker/1"
SCHEMA_OFFER = "fugal.inference.offer/1"
SCHEMA_OFFER_WITHDRAWAL = "fugal.inference.offer_withdrawal/1"
SCHEMA_RECEIPT = "fugal.inference.receipt/2"

# The two shapes of an attestation document's `attestation` member.
KIND_TDX = "tdx"
KIND_MOCK = "mock"

NONCE_MIN_BYTES = 16
NONCE_MAX_BYTES = 64
MAX_KEYS_PER_PROVIDER = 8
SLOT_ID_CHARS = 12

_SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"


def report_data(hotkey_pubkey: bytes, td_pubkey: bytes, tls_spki_sha256: bytes,
                nonce: bytes) -> bytes:
    """What the quote's report_data must equal: it binds the miner's hotkey,
    the TD's signing key, the TLS key the gateway pins, and the verifier's
    fresh nonce. 64 bytes, the width of the field."""
    for name, value in (("hotkey_pubkey", hotkey_pubkey), ("td_pubkey", td_pubkey),
                        ("tls_spki_sha256", tls_spki_sha256)):
        if len(value) != 32:
            raise ValueError(f"{name} must be 32 bytes, got {len(value)}")
    if not NONCE_MIN_BYTES <= len(nonce) <= NONCE_MAX_BYTES:
        raise ValueError(f"nonce must be {NONCE_MIN_BYTES}..{NONCE_MAX_BYTES} bytes")
    return hashlib.sha512(DOMAIN + hotkey_pubkey + td_pubkey + tls_spki_sha256 + nonce).digest()


def slot_id(node_secret: bytes, api_key: str) -> str:
    """An opaque 12-character id for one of a miner's keys: base32 of
    HMAC-SHA256(node secret, key). The gateway names a key by it and never
    sees the key."""
    mac = hmac.new(node_secret, api_key.strip().encode(), hashlib.sha256).digest()
    return base64.b32encode(mac).decode().lower()[:SLOT_ID_CHARS]


def canonical_json(obj) -> bytes:
    """The one serialisation used wherever bytes are hashed or signed."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def parse_nonce(text) -> bytes:
    """The nonce of an attestation request: lower-case hex, 16 to 64 bytes.
    Raises ValueError on anything else."""
    if not isinstance(text, str) or not re.fullmatch(r"(?:[0-9a-f]{2}){16,64}", text):
        raise ValueError("nonce must be 32 to 128 lower-case hex characters, an even number")
    return bytes.fromhex(text)


# --- SS58 ---------------------------------------------------------------------
#
# The relay binds a hotkey's 32-byte public key into its quote and is given
# the address. Decoding one needs base58 and a blake2b checksum, nothing a
# wallet library is required for, and the relay image carries no chain code.

_B58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B58_INDEX = {c: i for i, c in enumerate(_B58)}
_SS58_PREFIX = b"SS58PRE"
SUBSTRATE_PREFIX = 42          # the address format Bittensor uses


def ss58_decode(address: str) -> bytes:
    """The 32-byte public key behind a Bittensor address. The prefix and the
    checksum are checked; ValueError on anything else."""
    if not isinstance(address, str) or not 40 <= len(address) <= 60:
        raise ValueError("not an SS58 address")
    n = 0
    for ch in address:
        if ch not in _B58_INDEX:
            raise ValueError("not an SS58 address")
        n = n * 58 + _B58_INDEX[ch]
    raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
    raw = b"\x00" * (len(address) - len(address.lstrip("1"))) + raw
    if len(raw) != 35:           # 1 prefix byte, 32 key bytes, 2 checksum bytes
        raise ValueError("not a 32-byte SS58 address")
    if raw[0] != SUBSTRATE_PREFIX:
        raise ValueError("wrong SS58 prefix")
    body, check = raw[:33], raw[33:]
    if hashlib.blake2b(_SS58_PREFIX + body, digest_size=64).digest()[:2] != check:
        raise ValueError("bad SS58 checksum")
    return body[1:]


def ss58_encode(pubkey: bytes) -> str:
    if len(pubkey) != 32:
        raise ValueError("public key must be 32 bytes")
    body = bytes([SUBSTRATE_PREFIX]) + pubkey
    raw = body + hashlib.blake2b(_SS58_PREFIX + body, digest_size=64).digest()[:2]
    n = int.from_bytes(raw, "big")
    out = ""
    while n:
        n, r = divmod(n, 58)
        out = _B58[r] + out
    return "1" * (len(raw) - len(raw.lstrip(b"\x00"))) + out


# --- the shared schemas ---------------------------------------------------------
#
# Copies of the gateway's schema files ship in `schemas/` (their sha256 is
# pinned by a test). `validate` reads the part of JSON Schema those files
# use and refuses a keyword it does not know, so a schema that grows a rule
# this reader would skip fails loudly instead of passing everything.

_KEYWORDS = frozenset({
    "$schema", "$id", "title", "type", "const", "enum", "pattern", "required",
    "additionalProperties", "properties", "items", "minItems", "maxItems",
    "minimum", "maximum", "oneOf",
})
_TYPES = {"object": dict, "array": list, "string": str}


class SchemaError(ValueError):
    """A document does not match its schema. The message names the place and
    the rule, never the value."""


def load_schema(name: str) -> dict:
    """One of the shipped schemas: attestation_info, upstreams,
    worker_registration, offer, offer_withdrawal."""
    if not re.fullmatch(r"[a-z_]+", name):
        raise ValueError("not a schema name")
    return json.loads((_SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))


def validate(doc, schema: dict, where: str = "$") -> None:
    """Raise SchemaError unless `doc` matches `schema`."""
    unknown = set(schema) - _KEYWORDS
    if unknown:
        raise SchemaError(f"{where}: the schema uses {sorted(unknown)}, which this reader "
                          "does not implement")
    if "oneOf" in schema:
        matched = 0
        for option in schema["oneOf"]:
            try:
                validate(doc, option, where)
            except SchemaError:
                continue
            matched += 1
        if matched != 1:
            raise SchemaError(f"{where}: must match exactly one of {len(schema['oneOf'])} "
                              f"shapes, matches {matched}")
    kind = schema.get("type")
    if kind == "integer":
        if isinstance(doc, bool) or not isinstance(doc, int):
            raise SchemaError(f"{where}: must be an integer")
    elif kind is not None:
        if kind not in _TYPES:
            raise SchemaError(f"{where}: the schema uses type {kind!r}, which this reader "
                              "does not implement")
        if not isinstance(doc, _TYPES[kind]):
            raise SchemaError(f"{where}: must be {kind}")
    if "const" in schema and doc != schema["const"]:
        raise SchemaError(f"{where}: must be {schema['const']!r}")
    if "enum" in schema and doc not in schema["enum"]:
        raise SchemaError(f"{where}: must be one of {schema['enum']}")
    if "pattern" in schema and isinstance(doc, str) and not re.search(schema["pattern"], doc):
        raise SchemaError(f"{where}: does not match {schema['pattern']}")
    if isinstance(doc, int) and not isinstance(doc, bool):
        if "minimum" in schema and doc < schema["minimum"]:
            raise SchemaError(f"{where}: below {schema['minimum']}")
        if "maximum" in schema and doc > schema["maximum"]:
            raise SchemaError(f"{where}: above {schema['maximum']}")
    if isinstance(doc, dict):
        props = schema.get("properties", {})
        for name in schema.get("required", ()):
            if name not in doc:
                raise SchemaError(f"{where}: {name!r} is missing")
        if schema.get("additionalProperties") is False:
            extra = sorted(set(doc) - set(props))
            if extra:
                raise SchemaError(f"{where}: unknown field(s) {extra}")
        for name, sub in props.items():
            if name in doc:
                validate(doc[name], sub, f"{where}.{name}")
    if isinstance(doc, list):
        if len(doc) < schema.get("minItems", 0):
            raise SchemaError(f"{where}: fewer than {schema['minItems']} item(s)")
        if "maxItems" in schema and len(doc) > schema["maxItems"]:
            raise SchemaError(f"{where}: more than {schema['maxItems']} item(s)")
        if "items" in schema:
            for i, item in enumerate(doc):
                validate(item, schema["items"], f"{where}[{i}]")
