"""The miner's keys, pushed into the relay after boot over a sealed channel.

The channel is the one `fugal_subnet/tee/provision.py` describes, with the
same primitives: the relay proves what it is with a quote over the operator's
nonce and the hash of an X25519 key it made at start, and the operator
encrypts the push to that key (X25519, HKDF-SHA256 salted with the nonce,
ChaCha20-Poly1305 with the nonce as associated data). The key-derivation label
is this channel's own, so an envelope sealed for one channel never opens on
the other.

WHAT MAY CROSS is the whole security boundary, and it is three fields:

    hotkey_ss58     public, it is on chain. The relay binds it into every
                    attestation, which is what ties a relay to one miner. No
                    hotkey PRIVATE key ever enters the VM: the relay signs
                    nothing on chain.
    node_secret     a secret the operator makes: the value the gateway must
                    present to be served, and the key the slot ids are
                    derived with.
    provider_keys   the miner's own model-provider API keys, by provider id.
                    A provider id must be one the image's upstream list
                    names. A key is only ever sent as that upstream's
                    credential header.

WHAT CAN NEVER CROSS: a host, a URL, a path, or anything else that says where
a request goes. That is fixed by `upstreams.json` inside the measured image.
No field here is read as an address, a field this list does not name is a
refusal and not an ignored extra, and tests/test_inference_relay_keys.py
reads `ALLOWED_FIELDS` out of the source so that adding one is a failing test
and a review.

Everything is held in memory for the life of the process. A restart needs a
new push, and brings a new TLS key and a new attestation with it.
"""
from __future__ import annotations

import json
import logging
import re
import threading

from fugal_subnet.inference.relay.contract import MAX_KEYS_PER_PROVIDER, slot_id, ss58_decode
from fugal_subnet.tee.provision import (
    _AEAD_NONCE_BYTES,
    NONCE_BYTES,
    ProvisionError,
    _derive,
    _require_crypto,
)

logger = logging.getLogger(__name__)

# The complete set of values that may be pushed into a relay. The test named
# above reads this literal from the AST.
ALLOWED_FIELDS = frozenset({
    "hotkey_ss58",
    "node_secret",
    "provider_keys",
})

_HKDF_INFO_KEY = b"fugal-inference-provision-v1/key"
# 16 to 64 bytes of lower-case hex.
_NODE_SECRET = re.compile(r"(?:[0-9a-f]{2}){16,64}")
# A key is printable ASCII with no space: what a credential header can carry
# as it is. Nothing here is parsed, so the alphabet is wide.
_API_KEY = re.compile(r"[\x21-\x7e]{8,512}")


def _no_repeated_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise ProvisionError("a field is sent twice")
        seen[key] = value
    return seen


def validate_payload(payload, providers) -> dict:
    """Accept exactly the allowed fields, each well formed; refuse the rest.

    `providers` is the set of provider ids the upstream list names. A refusal
    names the field and the rule, never a value: the likeliest bad value is a
    secret in the wrong place.
    """
    if not isinstance(payload, dict):
        raise ProvisionError(f"payload must be an object, got {type(payload).__name__}")
    unknown = set(payload) - ALLOWED_FIELDS
    if unknown:
        raise ProvisionError(
            f"refusing unknown field(s): {sorted(str(k)[:40] for k in unknown)}. "
            f"Allowed: {sorted(ALLOWED_FIELDS)}")
    missing = ALLOWED_FIELDS - set(payload)
    if missing:
        raise ProvisionError(f"missing field(s): {sorted(missing)}")

    try:
        ss58_decode(payload["hotkey_ss58"])
    except ValueError:
        raise ProvisionError("hotkey_ss58 is not a Bittensor address") from None
    secret = payload["node_secret"]
    if not isinstance(secret, str) or not _NODE_SECRET.fullmatch(secret):
        raise ProvisionError("node_secret must be 16 to 64 bytes of lower-case hex")

    keys = payload["provider_keys"]
    if not isinstance(keys, dict) or not keys:
        raise ProvisionError("provider_keys must be a non-empty object of provider id to keys")
    known = set(providers)
    for provider, values in keys.items():
        if provider not in known:
            # The id is not echoed: an operator who put a key or an address
            # where an id belongs must not find it in a log.
            raise ProvisionError(
                "provider_keys names a provider this image's upstream list does not have; "
                f"it has {sorted(known)}")
        if not isinstance(values, list) or not 1 <= len(values) <= MAX_KEYS_PER_PROVIDER:
            raise ProvisionError(
                f"provider_keys[{provider}] must be a list of 1 to {MAX_KEYS_PER_PROVIDER} keys")
        for value in values:
            if not isinstance(value, str) or not _API_KEY.fullmatch(value):
                raise ProvisionError(
                    f"provider_keys[{provider}] holds a value that is not a key: 8 to 512 "
                    "printable characters, no spaces")
        if len(set(values)) != len(values):
            raise ProvisionError(f"provider_keys[{provider}] lists a key twice")
        if len({slot_id(bytes.fromhex(secret), v) for v in values}) != len(values):
            raise ProvisionError(f"provider_keys[{provider}]: two keys share a slot id")
    return {"hotkey_ss58": payload["hotkey_ss58"], "node_secret": secret,
            "provider_keys": {p: list(v) for p, v in keys.items()}}


def slots_for(payload: dict) -> dict[str, list[str]]:
    """{provider: its slot ids, in the order the keys were given}: what the
    operator registers and what the relay reports. Holds no key."""
    secret = bytes.fromhex(payload["node_secret"])
    return {provider: [slot_id(secret, key) for key in values]
            for provider, values in sorted(payload["provider_keys"].items())}


def seal(payload: dict, td_pubkey: bytes, nonce_hex: str, providers) -> dict:
    """Encrypt `payload` to the relay's attested X25519 key. The envelope
    holds the operator's ephemeral public key, the AEAD nonce, the ciphertext
    and the provisioning nonce it belongs to: nothing secret."""
    import os

    _h, x25519, ChaCha20Poly1305, _k = _require_crypto()
    validate_payload(payload, providers)
    nonce = bytes.fromhex(nonce_hex)
    if len(nonce) != NONCE_BYTES:
        raise ProvisionError(f"nonce must be {NONCE_BYTES} bytes")
    eph = x25519.X25519PrivateKey.generate()
    shared = eph.exchange(x25519.X25519PublicKey.from_public_bytes(td_pubkey))
    key = _derive(shared, nonce, _HKDF_INFO_KEY)
    iv = os.urandom(_AEAD_NONCE_BYTES)
    ct = ChaCha20Poly1305(key).encrypt(iv, json.dumps(payload).encode(), nonce)
    epk = eph.public_key().public_bytes_raw()
    return {"nonce": nonce_hex, "epk": epk.hex(), "iv": iv.hex(), "ct": ct.hex()}


def unseal(td_private, envelope, providers) -> dict:
    """The relay's side of `seal`. Raises ProvisionError on anything malformed
    or unauthentic; the message never carries a value."""
    _h, x25519, ChaCha20Poly1305, _k = _require_crypto()
    if not isinstance(envelope, dict) or set(envelope) != {"nonce", "epk", "iv", "ct"}:
        raise ProvisionError(
            "push must be a sealed envelope {nonce, epk, iv, ct}; plaintext is refused")
    try:
        nonce = bytes.fromhex(envelope["nonce"])
        epk = bytes.fromhex(envelope["epk"])
        iv = bytes.fromhex(envelope["iv"])
        ct = bytes.fromhex(envelope["ct"])
    except (ValueError, TypeError) as e:
        raise ProvisionError(f"envelope field is not hex: {type(e).__name__}") from None
    if len(nonce) != NONCE_BYTES or len(epk) != 32 or len(iv) != _AEAD_NONCE_BYTES:
        raise ProvisionError("envelope field has the wrong length")
    shared = td_private.exchange(x25519.X25519PublicKey.from_public_bytes(epk))
    key = _derive(shared, nonce, _HKDF_INFO_KEY)
    try:
        plaintext = ChaCha20Poly1305(key).decrypt(iv, ct, nonce)
    except Exception:  # noqa: BLE001 - one error class, no detail leaks
        raise ProvisionError("envelope does not decrypt: wrong key, or tampered") from None
    try:
        payload = json.loads(plaintext, object_pairs_hook=_no_repeated_keys)
    except ProvisionError:
        raise
    except ValueError:
        raise ProvisionError("decrypted payload is not JSON") from None
    return validate_payload(payload, providers)


class KeyStore:
    """What the operator pushed, in memory for the life of the process.

    Never written anywhere. One push per process: a second one would let
    anyone who reached the provisioning port afterwards replace the miner's
    keys and hotkey, so re-provisioning is a restart, which also makes a new
    TLS key and therefore needs a new attestation.
    """

    def __init__(self, providers) -> None:
        self._providers = frozenset(providers)
        self._lock = threading.Lock()
        self._hotkey = ""
        self._hotkey_pubkey = b""
        self._node_key = b""
        self._slots: dict[str, dict[str, str]] = {}

    @property
    def ready(self) -> bool:
        return bool(self._node_key)

    @property
    def hotkey(self) -> str:
        return self._hotkey

    @property
    def hotkey_pubkey(self) -> bytes:
        return self._hotkey_pubkey

    def accept(self, payload: dict) -> None:
        values = validate_payload(payload, self._providers)
        slots = {provider: dict(zip(ids, values["provider_keys"][provider], strict=True))
                 for provider, ids in slots_for(values).items()}
        with self._lock:
            if self._node_key:
                raise ProvisionError("already provisioned; restart the relay to provision again")
            self._hotkey = values["hotkey_ss58"]
            self._hotkey_pubkey = ss58_decode(values["hotkey_ss58"])
            self._slots = slots
            self._node_key = values["node_secret"].encode()
        # Names and counts only. The values are what this module exists to protect.
        logger.info("provisioned: %s", ", ".join(
            f"{provider} x{len(ids)}" for provider, ids in sorted(slots.items())))

    def node_key_matches(self, presented) -> bool:
        """Constant-time comparison of a caller's node key with the pushed one."""
        import hmac

        if not self._node_key or not isinstance(presented, str):
            return False
        return hmac.compare_digest(presented.encode("utf-8", "surrogatepass"), self._node_key)

    def key_for(self, provider: str, slot) -> str | None:
        """The key behind a slot id of a provider, or None."""
        return self._slots.get(provider, {}).get(slot) if isinstance(slot, str) else None

    def provider_slots(self) -> list[dict]:
        """[{provider, slots}] for the attestation document: ids, never keys."""
        return [{"provider": provider, "slots": list(by_slot)}
                for provider, by_slot in sorted(self._slots.items())]
