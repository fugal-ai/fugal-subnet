"""The miner's keys, pushed into the relay after boot over a sealed channel.

The channel is the one `fugal_subnet/tee/provision.py` describes, with the
same primitives: the relay proves what it is with a quote over the operator's
nonce and the hash of an X25519 key it made at start, and the operator
encrypts the push to that key (X25519, HKDF-SHA256 salted with the nonce,
ChaCha20-Poly1305 with the nonce as associated data). The key-derivation label
is this channel's own, so an envelope sealed for one channel never opens on
the other.

WHAT MAY CROSS is the whole security boundary, and it is four fields:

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
                    credential header. For an upstream whose auth style is
                    `google-service-account` each value is the text of a
                    service-account key file instead (google_auth.py): it
                    is parsed here, and only the key it holds is kept.
    provider_targets  optional; for each templated upstream the miner
                    pushed keys for (upstreams.py), and only for those: the
                    values that pick its one host inside the baked template
                    and the models it serves, {"region": <a region the file
                    lists>, "models": [<publisher model id>, ...]}; the relay
                    checks each model's provider-side logging switch
                    (logging_check.py) and serves no other model. The project of a
                    Vertex host's path is the service-account key's own, and
                    every key of one provider must be of the same project.

WHAT CAN NEVER CROSS: a host, a URL, a path, or anything else that says where
a request goes. That is fixed by `upstreams.json` inside the measured image: a
region is one of the file's own list, so it cannot name a host the file does
not make.
Each is checked here, and again by `upstreams.bind`, whatever the operator's
tool checked. No field here is read as an address, a field this list does not
name is a refusal and not an ignored extra, and
tests/test_inference_relay_keys.py reads `ALLOWED_FIELDS` out of the source so
that adding one is a failing test and a review.

What the relay reports about itself (`provider_report`, in its attestation
document) carries each templated provider's bound host and values, so the
gateway sees exactly which host a relay will dial before it sends anything.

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
    "provider_targets",
})
# The one field a push may leave out (no templated upstream named).
OPTIONAL_FIELDS = frozenset({"provider_targets"})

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

    `providers` is the loaded upstream list (provider id -> Upstream); its
    entries decide how each provider's keys and targets are read. A refusal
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
    missing = ALLOWED_FIELDS - OPTIONAL_FIELDS - set(payload)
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
        upstream = _listed(providers, provider)
        for value in values:
            if upstream is not None and upstream.auth == "google-service-account":
                _service_account(provider, upstream, value)
            elif not isinstance(value, str) or not _API_KEY.fullmatch(value):
                raise ProvisionError(
                    f"provider_keys[{provider}] holds a value that is not a key: 8 to 512 "
                    "printable characters, no spaces")
        if len(set(values)) != len(values):
            raise ProvisionError(f"provider_keys[{provider}] lists a key twice")
        if len({slot_id(bytes.fromhex(secret), v) for v in values}) != len(values):
            raise ProvisionError(f"provider_keys[{provider}]: two keys share a slot id")
    out = {"hotkey_ss58": payload["hotkey_ss58"], "node_secret": secret,
           "provider_keys": {p: list(v) for p, v in keys.items()}}
    targets = _targets(payload.get("provider_targets", {}), keys, providers)
    if "provider_targets" in payload:
        out["provider_targets"] = targets
    return out


def _listed(providers, provider: str):
    """The Upstream behind a provider id, when `providers` is the loaded list
    (a mapping); None when the caller passed bare names."""
    return providers.get(provider) if hasattr(providers, "get") else None


def _service_account(provider: str, upstream, value):
    from fugal_subnet.inference.relay.google_auth import CredentialError, parse_service_account

    try:
        return parse_service_account(value, token_host=upstream.token_host)
    except CredentialError as e:
        raise ProvisionError(f"provider_keys[{provider}]: {e}") from None


def _targets(targets, keys: dict, providers) -> dict:
    """The pushed provider_targets, each checked against its template; and a
    templated provider with keys but no target is refused."""
    from fugal_subnet.inference.relay import upstreams

    if not isinstance(targets, dict):
        raise ProvisionError("provider_targets must be an object of provider id to values")
    out = {}
    for provider, values in targets.items():
        upstream = _listed(providers, provider)
        if upstream is None or upstream.template is None:
            raise ProvisionError("provider_targets names a provider that is not a templated "
                                 "upstream of this image")
        if provider not in keys:
            raise ProvisionError(f"provider_targets[{provider}] is given, but no keys are")
        if not isinstance(values, dict) or set(values) != {"region", "models"}:
            raise ProvisionError(f"provider_targets[{provider}] must hold exactly "
                                 "['models', 'region']")
        projects = {_service_account(provider, upstream, k).project_id for k in keys[provider]}
        if len(projects) != 1:
            raise ProvisionError(f"provider_keys[{provider}]: every service-account key of "
                                 "one provider must be of the same project")
        project = projects.pop()
        try:
            upstreams.bind(upstream, values, project)
        except upstreams.UpstreamListError as e:
            # The rule, never the value: a mistyped secret could be here.
            raise ProvisionError(f"provider_targets[{provider}]: {e}") from None
        out[provider] = {"region": values["region"], "models": list(values["models"])}
    for provider in keys:
        upstream = _listed(providers, provider)
        if upstream is not None and upstream.template is not None and provider not in out:
            raise ProvisionError(f"provider_targets[{provider}] is required: that upstream's "
                                 "host is made from the miner's own values")
    return out


def slots_for(payload: dict) -> dict[str, list[str]]:
    """{provider: its slot ids, in the order the keys were given}: what the
    operator registers and what the relay reports. Holds no key."""
    secret = bytes.fromhex(payload["node_secret"])
    return {provider: [slot_id(secret, key) for key in values]
            for provider, values in sorted(payload["provider_keys"].items())}


def bound_upstreams(payload: dict, providers) -> dict:
    """{provider: its Upstream, bound to the pushed values when templated}
    for every provider the payload has keys for. `payload` has been through
    `validate_payload`."""
    from fugal_subnet.inference.relay import upstreams

    targets = payload.get("provider_targets", {})
    out = {}
    for provider, values in payload["provider_keys"].items():
        upstream = providers[provider]
        if upstream.template is None:
            out[provider] = upstream
            continue
        project = _service_account(provider, upstream, values[0]).project_id
        out[provider] = upstreams.bind(upstream, targets[provider], project)
    return out


def provider_report(payload: dict, providers) -> list[dict]:
    """[{provider, slots[, target]}]: what the relay reports in its
    attestation document and the operator registers. A templated provider
    carries its bound host and the values it was made from. Holds no key."""
    bound = bound_upstreams(payload, providers)
    out = []
    for provider, ids in slots_for(payload).items():
        row = {"provider": provider, "slots": ids}
        if bound[provider].target:
            row["target"] = dict(bound[provider].target)
        out.append(row)
    return out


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
        # The loaded upstream list (provider id -> Upstream), read-only here.
        self._providers = dict(providers)
        self._lock = threading.Lock()
        self._hotkey = ""
        self._hotkey_pubkey = b""
        self._node_key = b""
        self._slots: dict[str, dict[str, object]] = {}
        self._bound: dict = {}
        self._report: list[dict] = []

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
        bound = bound_upstreams(values, self._providers)
        report = provider_report(values, self._providers)
        slots = {}
        for provider, ids in slots_for(values).items():
            held = values["provider_keys"][provider]
            if bound[provider].auth == "google-service-account":
                # The parsed key object, never the file's text.
                held = [_service_account(provider, bound[provider], k) for k in held]
            slots[provider] = dict(zip(ids, held, strict=True))
        with self._lock:
            if self._node_key:
                raise ProvisionError("already provisioned; restart the relay to provision again")
            self._hotkey = values["hotkey_ss58"]
            self._hotkey_pubkey = ss58_decode(values["hotkey_ss58"])
            self._slots = slots
            self._bound = bound
            self._report = report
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

    def key_for(self, provider: str, slot):
        """The key behind a slot id of a provider (a string, or a parsed
        service account), or None."""
        return self._slots.get(provider, {}).get(slot) if isinstance(slot, str) else None

    def first_slot(self, provider: str):
        """(slot id, key) of the provider's first pushed key, or None: the
        credential the provider-side logging check reads with."""
        by_slot = self._slots.get(provider)
        return next(iter(by_slot.items())) if by_slot else None

    def upstream_for(self, provider: str):
        """The provider's Upstream as pushed: bound to the miner's values
        when templated. None for a provider this relay holds no key for."""
        return self._bound.get(provider)

    def provider_slots(self) -> list[dict]:
        """[{provider, slots[, target]}] for the attestation document: ids
        and bound hosts, never keys."""
        import copy

        return copy.deepcopy(self._report)
