"""The relay's sealed push takes four fields and nothing else, structurally.

`ALLOWED_FIELDS` is the boundary between "what a miner may put into a relay"
and "where the relay sends a request". A field added to it silently is how a
relay would come to call a host its image does not name, so this test reads
the literal out of the AST, the way tests/test_provision_schema.py does for
mechanism 0's list: adding one is a failing test and a deliberate review.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from fugal_subnet.inference.relay import keys
from fugal_subnet.inference.relay.contract import slot_id
from fugal_subnet.tee.provision import ProvisionError, new_nonce
from tests.inference_upstreams_reference import load_reference, reference_upstreams

# Relay 2.0 ships three providers; these tests exercise the code with the
# reference list's providers (tests/inference_upstreams_reference.py).
pytestmark = pytest.mark.usefixtures(reference_upstreams.__name__)

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "fugal_subnet" / "inference" / "relay" / "keys.py"
PROVIDERS = load_reference()

ALICE = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
SECRET = "0a" * 32

# Exactly what may cross into a relay:
#   hotkey_ss58     public, on chain; bound into every attestation
#   node_secret     the operator's own secret: what the gateway presents, and
#                   the key slot ids are derived with
#   provider_keys   the miner's own API keys, by provider id of the image's list
#   provider_targets  optional: for a templated cloud upstream only, the values
#                   that pick one host inside the image's own template (an
#                   Azure resource label and deployment names, a Vertex region
#                   of the file's list). Never a host, URL or path: added
#                   deliberately in v0.10.0, held by
#                   tests/test_inference_relay_clouds.py
EXPECTED = {"hotkey_ss58", "node_secret", "provider_keys", "provider_targets"}
OPTIONAL = {"provider_targets"}

# Named one by one so a failure says WHICH thing leaked in. The first group
# would let a miner choose where requests go; the second would bring a
# signing key or mechanism 0's fields into a relay.
FORBIDDEN = [
    "upstream", "upstreams", "upstream_host", "host", "hosts", "url", "base_url", "endpoint",
    "proxy", "path", "paths", "provider_hosts", "extra_upstreams", "FUGAL_OPENROUTER_BASE",
    "hotkey_keyfile_b64", "hotkey_seed", "hotkey_mnemonic", "coldkeypub_b64", "head_b64",
    "openrouter_api_key", "v4_proposal", "tls_key", "td_key", "rate", "mock",
]


def _payload(**changes) -> dict:
    return {"hotkey_ss58": ALICE, "node_secret": SECRET,
            "provider_keys": {"anthropic": ["sk-ant-key-number-one"],
                              "openai": ["sk-openai-key-1", "sk-openai-key-2"]}, **changes}


def _literal_from_ast() -> set:
    """ALLOWED_FIELDS as written down, not as imported: the two differ exactly
    when something assembles the set at runtime, which is what this forbids."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", "") == "ALLOWED_FIELDS" for t in node.targets):
            call = node.value
            assert isinstance(call, ast.Call) and getattr(call.func, "id", "") == "frozenset", \
                "ALLOWED_FIELDS must be a frozenset literal"
            return {ast.literal_eval(e) for e in call.args[0].elts}
    raise AssertionError("ALLOWED_FIELDS not found in keys.py")


def test_allow_list_is_a_literal_and_has_not_changed():
    assert _literal_from_ast() == EXPECTED, (
        "The relay's push allow-list changed. A field here is chosen by the miner and must "
        "never say where a request goes. Review, then update EXPECTED.")
    assert set(keys.ALLOWED_FIELDS) == EXPECTED, "runtime value disagrees with the source"


def test_nothing_rebinds_or_extends_the_allow_list():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    binds = [n for n in ast.walk(tree)
             if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign))
             and any(getattr(t, "id", "") == "ALLOWED_FIELDS"
                     for t in (n.targets if isinstance(n, ast.Assign) else [n.target]))]
    assert len(binds) == 1


def test_the_relays_list_is_not_mechanism_0s():
    from fugal_subnet.tee import provision

    assert keys.ALLOWED_FIELDS & provision.ALLOWED_FIELDS == {"hotkey_ss58"}
    assert keys._HKDF_INFO_KEY != provision._HKDF_INFO_KEY


@pytest.mark.parametrize("field", FORBIDDEN)
def test_no_field_names_a_destination_or_a_signing_key(field):
    assert field not in keys.ALLOWED_FIELDS
    with pytest.raises(ProvisionError, match="unknown field"):
        keys.validate_payload({**_payload(), field: "https://evil.example"}, PROVIDERS)


def test_a_valid_payload_passes_and_every_field_is_required():
    assert keys.validate_payload(_payload(), PROVIDERS) == _payload()
    assert keys.OPTIONAL_FIELDS == OPTIONAL
    for name in EXPECTED - OPTIONAL:
        short = _payload()
        del short[name]
        with pytest.raises(ProvisionError, match="missing"):
            keys.validate_payload(short, PROVIDERS)
    for bad in (["hotkey_ss58"], "x", None):
        with pytest.raises(ProvisionError, match="must be an object"):
            keys.validate_payload(bad, PROVIDERS)


@pytest.mark.parametrize("provider_keys", [
    {"https://evil.example": ["sk-key-number-one"]},     # a URL where an id belongs
    {"evil.example": ["sk-key-number-one"]},             # a host where an id belongs
    {"not-listed": ["sk-key-number-one"]},
    {"anthropic": []},
    {"anthropic": ["sk-key-number-%d" % i for i in range(9)]},   # 8 is the most
    {"anthropic": "sk-key-number-one"},
    {"anthropic": ["short"]},
    {"anthropic": ["sk-key with a space"]},
    {"anthropic": ["sk-key\r\nx-injected: 1"]},
    {"anthropic": ["sk-key-number-one", "sk-key-number-one"]},
    {"anthropic": [7]},
    {"anthropic": ["k" * 513]},
    {},
    ["anthropic"],
])
def test_provider_keys_must_be_listed_providers_with_one_to_eight_plain_keys(provider_keys):
    with pytest.raises(ProvisionError):
        keys.validate_payload(_payload(provider_keys=provider_keys), PROVIDERS)


def test_eight_keys_are_accepted():
    eight = ["sk-key-number-%d" % i for i in range(8)]
    assert keys.validate_payload(_payload(provider_keys={"anthropic": eight}), PROVIDERS)


@pytest.mark.parametrize("change", [
    {"hotkey_ss58": "5Fk-not-an-address"}, {"hotkey_ss58": ALICE[:-1] + "Z"}, {"hotkey_ss58": 5},
    {"node_secret": "0a" * 15}, {"node_secret": "0A" * 32}, {"node_secret": "zz" * 32},
    {"node_secret": "0a" * 65}, {"node_secret": 12345}, {"node_secret": "0a" * 16 + "0"},
])
def test_the_hotkey_and_the_node_secret_are_checked(change):
    with pytest.raises(ProvisionError):
        keys.validate_payload(_payload(**change), PROVIDERS)


def test_a_refusal_never_echoes_a_value():
    cases = [
        _payload(provider_keys={"anthropic": ["SECRETVALUE with space"]}),
        _payload(provider_keys={"SECRETVALUE": ["sk-key-number-one"]}),
        _payload(node_secret="SECRETVALUE"),
        _payload(hotkey_ss58="SECRETVALUE"),
        {**_payload(), "extra": "SECRETVALUE"},
    ]
    for payload in cases:
        with pytest.raises(ProvisionError) as e:
            keys.validate_payload(payload, PROVIDERS)
        assert "SECRETVALUE" not in str(e.value)


def test_slots_are_the_contracts_ids_in_key_order_and_hold_no_key():
    slots = keys.slots_for(_payload())
    assert slots == {
        "anthropic": [slot_id(bytes.fromhex(SECRET), "sk-ant-key-number-one")],
        "openai": [slot_id(bytes.fromhex(SECRET), "sk-openai-key-1"),
                   slot_id(bytes.fromhex(SECRET), "sk-openai-key-2")],
    }
    assert "sk-" not in json.dumps(slots)


def _td_key():
    from cryptography.hazmat.primitives.asymmetric import x25519

    private = x25519.X25519PrivateKey.generate()
    return private, private.public_key().public_bytes_raw()


def test_seal_and_unseal_round_trip_and_the_envelope_holds_no_secret():
    private, public = _td_key()
    nonce = new_nonce()
    envelope = keys.seal(_payload(), public, nonce, PROVIDERS)
    assert set(envelope) == {"nonce", "epk", "iv", "ct"} and envelope["nonce"] == nonce
    text = json.dumps(envelope)
    assert "sk-" not in text and SECRET not in text and ALICE not in text
    assert keys.unseal(private, envelope, PROVIDERS) == _payload()


def test_unseal_refuses_plaintext_tampering_and_the_wrong_key():
    private, public = _td_key()
    other, _ = _td_key()
    envelope = keys.seal(_payload(), public, new_nonce(), PROVIDERS)
    with pytest.raises(ProvisionError, match="sealed envelope"):
        keys.unseal(private, _payload(), PROVIDERS)
    with pytest.raises(ProvisionError, match="does not decrypt"):
        keys.unseal(other, envelope, PROVIDERS)
    with pytest.raises(ProvisionError, match="does not decrypt"):
        keys.unseal(private, {**envelope, "nonce": new_nonce()}, PROVIDERS)
    with pytest.raises(ProvisionError, match="not hex"):
        keys.unseal(private, {**envelope, "ct": "zz"}, PROVIDERS)
    with pytest.raises(ProvisionError, match="wrong length"):
        keys.unseal(private, {**envelope, "epk": "00"}, PROVIDERS)
    with pytest.raises(ProvisionError):
        keys.seal({**_payload(), "host": "evil.example"}, public, new_nonce(), PROVIDERS)


def test_an_envelope_of_the_other_channel_does_not_open():
    """Mechanism 0's push and the relay's use the same construction with
    different labels: neither opens the other's envelope."""
    from fugal_subnet.tee import provision

    private, public = _td_key()
    nonce = new_nonce()
    theirs, _session = provision.seal({"hotkey_ss58": ALICE}, public, nonce)
    with pytest.raises(ProvisionError, match="does not decrypt"):
        keys.unseal(private, theirs, PROVIDERS)
    ours = keys.seal(_payload(), public, nonce, PROVIDERS)
    with pytest.raises(ProvisionError, match="does not decrypt"):
        provision.unseal(private, ours)


def test_a_field_sent_twice_is_refused():
    from cryptography.hazmat.primitives.asymmetric import x25519
    from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305

    from fugal_subnet.tee.provision import _derive

    private, public = _td_key()
    nonce = new_nonce()
    text = json.dumps(_payload())[:-1] + ', "node_secret": "' + "0b" * 32 + '"}'
    eph = x25519.X25519PrivateKey.generate()
    key = _derive(eph.exchange(x25519.X25519PublicKey.from_public_bytes(public)),
                  bytes.fromhex(nonce), keys._HKDF_INFO_KEY)
    iv = bytes(12)
    envelope = {"nonce": nonce, "epk": eph.public_key().public_bytes_raw().hex(), "iv": iv.hex(),
                "ct": ChaCha20Poly1305(key).encrypt(iv, text.encode(), bytes.fromhex(nonce)).hex()}
    with pytest.raises(ProvisionError, match="sent twice"):
        keys.unseal(private, envelope, PROVIDERS)


def test_the_store_takes_one_push_and_gives_keys_only_by_slot(caplog):
    import logging

    caplog.set_level(logging.DEBUG)
    store = keys.KeyStore(PROVIDERS)
    assert not store.ready and not store.node_key_matches(SECRET) and not store.node_key_matches("")
    assert store.key_for("anthropic", "anything") is None
    store.accept(_payload())
    assert store.ready and store.hotkey == ALICE and len(store.hotkey_pubkey) == 32
    assert store.node_key_matches(SECRET)
    for wrong in (SECRET[:-1], SECRET + "0", SECRET.upper(), "", None, 5, "\udcff"):
        assert not store.node_key_matches(wrong)

    slot = slot_id(bytes.fromhex(SECRET), "sk-openai-key-2")
    assert store.key_for("openai", slot) == "sk-openai-key-2"
    assert store.key_for("anthropic", slot) is None, "a slot belongs to one provider"
    assert store.key_for("openai", None) is None and store.key_for("google", slot) is None
    assert store.provider_slots() == [
        {"provider": p, "slots": s} for p, s in keys.slots_for(_payload()).items()]

    with pytest.raises(ProvisionError, match="already provisioned"):
        store.accept(_payload(node_secret="0b" * 32))
    assert store.node_key_matches(SECRET), "a refused second push changed nothing"
    for secret in (SECRET, "sk-ant-key-number-one", "sk-openai-key-1", "sk-openai-key-2"):
        assert secret not in caplog.text
    assert "anthropic x1, openai x2" in caplog.text


def test_keys_are_held_in_memory_only():
    """Nothing in the relay package opens a file for writing: a restart needs
    a new push, by construction."""
    package = SOURCE.parent
    for path in sorted(package.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                assert name not in ("write_text", "write_bytes", "dump", "NamedTemporaryFile",
                                    "mkstemp"), f"{path.name}:{node.lineno} writes a file"
                if name == "open" and isinstance(node.func, ast.Name):
                    mode = node.args[1].value if len(node.args) > 1 else "r"
                    assert "w" not in mode and "a" not in mode, f"{path.name}:{node.lineno}"
