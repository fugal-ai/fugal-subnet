"""The relay's copy of the gateway <-> relay protocol equals the gateway's.

The gateway is another program in another repository. Both sides reproduce
one shared test vector, copied here value for value: a change to
`report_data` or `slot_id` on either side that the other does not make fails
this file (or its twin there), not a live request.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import pytest

from fugal_subnet.inference.relay import contract

# The shared vector, exactly as both repositories hold it.
VECTOR = {
    "hotkey_pubkey": "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
    "td_pubkey": "202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f",
    "tls_spki_sha256": "404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f",
    "nonce": "606162636465666768696a6b6c6d6e6f",
    "report_data": "a1ad23aee857e086a05f79d75fb201dca38978febf1f6d6e7ce9f74435ef3598"
                   "07b1bec5d2c75ed20fe15e6585ab1be81452c7735b771794ea58efe5c8c2dfec",
    "slot": {
        "node_secret": "000102030405060708090a0b0c0d0e0f",
        "api_key": "sk-test-not-a-real-key",
        "slot_id": "3mcqkykzc62r",
    },
}

# The relay 2.0 receipt vector (fugal.inference.receipt/2), shared with the
# gateway and the validator's receipt check: an ed25519 TD key from a fixed
# seed, the canonical payload, and the signature over the receipt domain and
# the payload. Ed25519 is deterministic, so every side reproduces it.
RECEIPT_VECTOR = {
    "td_seed": "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
    "td_pubkey": "03a107bff3ce10be1d70dd18e74bc09967e4d6309ba50d5f1ddc8664125531b8",
    "stream_body": b'data: {"model":"m-echo","usage":{"prompt_tokens":120,'
                   b'"completion_tokens":9}}\n\n',
    "payload": (
        '{"body_bytes":78,"body_sha256":"7b47305cf3dbd9ed0d56d4126ab6be214c0f34cc1a9ed99e0db2e'
        'bd4a471fa0e","cache_creation_input_tokens":0,"cache_read_input_tokens":100,'
        '"epoch_index":27050,"hotkey":"5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY",'
        '"input_tokens":120,"model_echo":"m-echo","model_requested":"m-test",'
        '"output_tokens":9,"provider":"venice","relay_version":"2.0.0",'
        '"request_id":"01JTESTREQUESTID0000000000","schema":"fugal.inference.receipt/2",'
        '"status":200,"streamed":true,"td_pubkey":"03a107bff3ce10be1d70dd18e74bc09967e4d630'
        '9ba50d5f1ddc8664125531b8","ts":1765756800,"upstream_host":"api.venice.ai"}'),
    "signature_b64": "Nrxsfyft0koDvpJtFC+VFkuzJ+lJowp4x3aG6zPrbw4D5YfzE9H4nVXoSGSJ2cmMRuPBOFejx"
                     "CIZp8Nsok30AQ==",
}

# The schema files are copies of the gateway's. Changing one is a change
# to the contract: it is made there first, copied here, and re-pinned.
SCHEMA_SHA256 = {
    # re-pinned for a provider's optional `target` and `logging` (v0.10.0);
    # the gateway's copy must be changed to the same bytes
    "attestation_info": "2e70a42b07a459d71187ecdb307b0cdc8f542a4482c7d1110de9e00818b1237b",
    "offer": "5b81c6ca3a2d3de2d4cde1b0ff17a73a4253333ca6abddc3ff3a4a0cedc6ff52",
    "offer_withdrawal": "734908119a64cf8a4d5b6b2303c39a9f3d390e25d9be3bc50f34e498d8b1393c",
    # re-pinned for the seven supply classes and `force_body`,
    # then for `host_template` (Vertex regions only), `token_host`,
    # `token_scope`, `refuse_model_prefixes`, `force_body_siblings`,
    # `logging_check`, `reasoning`, the own-key and model-id rules,
    # `upstream_headers` and one
    # auth style (v0.10.0);
    # the gateway's copy must be changed to the same bytes
    "upstreams": "42e9fff05fd93ebf44872d3f7e45b822e4c10b36c0986cac83086bf8439d8dee",
    # re-pinned for a provider's optional `target` (v0.10.0)
    "worker_registration": "f9e623ae4e4416eedb1e0274d87858d8c9dbb5a60e56ba04b4c87f10b49ab190",
}

ALICE = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
ALICE_PUBKEY = "d43593c715fdd31c61141abd04a99fd6822c8558854ccde39a5684e7a56da27d"


def _parts():
    return [bytes.fromhex(VECTOR[k]) for k in ("hotkey_pubkey", "td_pubkey", "tls_spki_sha256",
                                               "nonce")]


def test_report_data_reproduces_the_shared_vector():
    assert contract.report_data(*_parts()).hex() == VECTOR["report_data"]
    # and it is the plain definition: SHA-512 over the domain and the four values
    assert hashlib.sha512(b"fugal-inference/1" + b"".join(_parts())).hexdigest() == \
        VECTOR["report_data"]
    assert len(contract.report_data(*_parts())) == 64


def test_slot_id_reproduces_the_shared_vector():
    slot = VECTOR["slot"]
    assert contract.slot_id(bytes.fromhex(slot["node_secret"]), slot["api_key"]) == slot["slot_id"]
    # surrounding whitespace is not part of a key
    assert contract.slot_id(bytes.fromhex(slot["node_secret"]), f"  {slot['api_key']}\n") == \
        slot["slot_id"]
    assert contract.slot_id(b"another secret..", slot["api_key"]) != slot["slot_id"]


def test_report_data_refuses_wrong_widths():
    hotkey, td, tls, nonce = _parts()
    for bad in ((hotkey[:-1], td, tls, nonce), (hotkey, td + b"\0", tls, nonce),
                (hotkey, td, b"", nonce), (hotkey, td, tls, nonce[:15]),
                (hotkey, td, tls, bytes(65))):
        with pytest.raises(ValueError):
            contract.report_data(*bad)
    assert contract.report_data(hotkey, td, tls, bytes(64))


def test_header_names_and_paths_are_the_contracts():
    assert (contract.DOMAIN, contract.ATTESTATION_PATH, contract.HEALTH_PATH) == (
        b"fugal-inference/1", "/attestation/info", "/healthz")
    assert [contract.H_NODE_KEY, contract.H_PROVIDER, contract.H_SLOT, contract.H_REQUEST_ID,
            contract.H_UPSTREAM_MODEL, contract.H_RECEIPT, contract.H_RECEIPT_PAYLOAD,
            contract.H_EPOCH] == [
        "x-fugal-node-key", "x-fugal-provider", "x-fugal-slot", "x-fugal-request-id",
        "x-fugal-upstream-model", "x-fugal-receipt", "x-fugal-receipt-payload",
        "x-fugal-epoch"]
    assert contract.RECEIPT_EVENT_NAME == b"fugal_relay_receipt"
    assert contract.SCHEMA_RECEIPT == "fugal.inference.receipt/2"


def test_the_v2_receipt_reproduces_the_shared_vector():
    import base64

    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )

    from fugal_subnet.inference.relay import receipt

    v = RECEIPT_VECTOR
    key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(v["td_seed"]))
    assert key.public_key().public_bytes_raw().hex() == v["td_pubkey"]
    payload = receipt.build(
        hotkey=ALICE, td_pubkey=v["td_pubkey"], epoch_index=27050,
        request_id="01JTESTREQUESTID0000000000", provider="venice",
        upstream_host="api.venice.ai", model_requested="m-test", model_echo="m-echo",
        streamed=True, input_tokens=120, output_tokens=9, cache_read_input_tokens=100,
        cache_creation_input_tokens=0, body_sha256=hashlib.sha256(v["stream_body"]).hexdigest(),
        body_bytes=len(v["stream_body"]), relay_version="2.0.0", ts=1765756800)
    assert payload == v["payload"].encode()
    signature = key.sign(b"fugal-inference-receipt/2\n" + payload)
    assert base64.b64encode(signature).decode() == v["signature_b64"]
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(v["td_pubkey"])).verify(
        signature, receipt.message(payload))
    # the stream event that carries it, after a stream that ended an event
    event = receipt.stream_event(payload, signature, b"\n\n")
    assert event == (b"event: fugal_relay_receipt\ndata: "
                     + contract.canonical_json({"payload": base64.b64encode(payload).decode(),
                                                "signature": v["signature_b64"]}) + b"\n\n")
    assert receipt.stream_event(payload, signature, b"]}") == b"\n" + event


def test_canonical_json_is_sorted_compact_and_not_ascii_escaped():
    assert contract.canonical_json({"b": 1, "a": [1, {"d": None, "c": "é"}]}) == \
        '{"a":[1,{"c":"é","d":null}],"b":1}'.encode()


def test_ss58_round_trips_and_checks_the_checksum():
    assert contract.ss58_decode(ALICE).hex() == ALICE_PUBKEY
    assert contract.ss58_encode(bytes.fromhex(ALICE_PUBKEY)) == ALICE
    for i in range(0, 64, 8):
        key = hashlib.sha256(bytes([i])).digest()
        assert contract.ss58_decode(contract.ss58_encode(key)) == key
    flipped = ALICE[:-1] + ("Z" if ALICE[-1] != "Z" else "Y")
    for bad in (flipped, ALICE[:-2], "", "0" * 48, ALICE + "1", None, 5,
                # a valid address of another network (prefix 0)
                "15oF4uVJwmo4TdGW7VfQxNLavjCXviqxT9S1MgbjMNHr6Sp5"):
        with pytest.raises(ValueError):
            contract.ss58_decode(bad)


def test_the_shipped_schemas_are_the_pinned_copies():
    directory = pathlib.Path(contract.__file__).parent / "schemas"
    found = {p.name.removesuffix(".schema.json"): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(directory.glob("*.json"))}
    assert found == SCHEMA_SHA256


def test_the_schema_reader_knows_every_keyword_the_schemas_use():
    def walk(node):
        if isinstance(node, dict):
            assert set(node) <= contract._KEYWORDS, sorted(set(node) - contract._KEYWORDS)
            for key, value in node.items():
                if key == "properties":
                    for sub in value.values():
                        walk(sub)
                elif key == "items":
                    walk(value)
                elif key == "oneOf":
                    for sub in value:
                        walk(sub)

    for name in SCHEMA_SHA256:
        walk(contract.load_schema(name))
    with pytest.raises(contract.SchemaError, match="does not implement"):
        contract.validate({}, {"type": "object", "patternProperties": {}})
    with pytest.raises(contract.SchemaError, match="does not implement"):
        contract.validate(1.5, {"type": "number"})


def _worker():
    return {
        "schema": "fugal.inference.worker/1", "hotkey": ALICE,
        "endpoint": "https://relay.example:8443", "td_pubkey": "ab" * 32,
        "tls_spki_sha256": "cd" * 32, "node_secret": "0a" * 32,
        "providers": [{"provider": "anthropic", "slots": ["3mcqkykzc62r"]}],
        "accepted_terms_version": "1", "timestamp": 1795000000, "signature": "00" * 64,
    }


@pytest.mark.parametrize("change", [
    {"schema": "fugal.inference.worker/2"}, {"hotkey": "not-an-address"},
    {"endpoint": "http://relay.example"}, {"td_pubkey": "AB" * 32}, {"td_pubkey": "ab" * 31},
    {"providers": []}, {"providers": [{"provider": "anthropic", "slots": []}]},
    {"providers": [{"provider": "anthropic", "slots": ["3mcqkykzc62r"] * 9}]},
    {"providers": [{"provider": "anthropic", "slots": ["TOOSHORT"]}]},
    {"providers": [{"provider": "anthropic", "slots": ["3mcqkykzc62r"], "host": "x"}]},
    {"timestamp": -1}, {"timestamp": 1.5}, {"timestamp": True}, {"timestamp": "1"},
    {"node_key": "secret"}, {"signature": 5},
    {"node_secret": "0A" * 32}, {"node_secret": "0a" * 15}, {"node_secret": "0a" * 65},
    {"node_secret": 7},
])
def test_the_schema_reader_refuses_what_the_schema_refuses(change):
    schema = contract.load_schema("worker_registration")
    contract.validate(_worker(), schema)
    with pytest.raises(contract.SchemaError):
        contract.validate({**_worker(), **change}, schema)


def test_the_schema_reader_requires_every_required_field():
    schema = contract.load_schema("worker_registration")
    for name in schema["required"]:
        doc = _worker()
        del doc[name]
        with pytest.raises(contract.SchemaError, match="missing"):
            contract.validate(doc, schema)
    offer = {"schema": "fugal.inference.offer/1", "hotkey": ALICE, "provider": "anthropic",
             "model": "m", "discount_bp": 9990, "timestamp": 0, "signature": "aa"}
    contract.validate(offer, contract.load_schema("offer"))
    with pytest.raises(contract.SchemaError):
        contract.validate({**offer, "discount_bp": 9991}, contract.load_schema("offer"))


def _info(attestation) -> dict:
    return {"schema": "fugal.inference.attestation/1", "hotkey": ALICE, "td_pubkey": "ab" * 32,
            "tls_spki_sha256": "cd" * 32, "nonce": "0f" * 16, "report_data": "ee" * 64,
            "attestation": attestation, "relay_version": "1", "providers": []}


def test_the_attestation_member_is_one_of_two_shapes():
    schema = contract.load_schema("attestation_info")
    for good in ({"kind": "mock"}, {"kind": "tdx", "quote": "00ff"},
                 {"kind": "tdx", "quote": "00ff", "tpm_intermediates": ["3082", "3083"]},
                 {"kind": "tdx", "quote": "00ff", "event_log": [{"any": "thing"}],
                  "envelope": {"x": 1}}):
        contract.validate(_info(good), schema)
    for bad in ({}, {"kind": "dstack", "quote": "00"}, {"kind": "tdx"}, {"kind": "tdx", "quote": ""},
                {"kind": "tdx", "quote": "00FF"}, {"kind": "tdx", "quote": "zz"},
                {"kind": "mock", "quote": "00ff"}, {"kind": "tdx", "quote": "00", "mode": "x"},
                {"kind": "tdx", "quote": "00", "tpm_intermediates": "3082"},
                {"kind": "tdx", "quote": "00", "tpm_intermediates": [5]},
                {"kind": "tdx", "quote": "00", "envelope": []}, "mock", None):
        with pytest.raises(contract.SchemaError):
            contract.validate(_info(bad), schema)


def test_one_of_means_exactly_one():
    schema = {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "integer", "maximum": 5}]}
    contract.validate(-1, schema)
    contract.validate(9, schema)
    with pytest.raises(contract.SchemaError, match="exactly one"):
        contract.validate(3, schema)            # both
    with pytest.raises(contract.SchemaError, match="exactly one"):
        contract.validate("x", schema)          # neither


def test_an_offer_withdrawal_is_an_offer_without_a_price():
    schema = contract.load_schema("offer_withdrawal")
    doc = {"schema": "fugal.inference.offer_withdrawal/1", "hotkey": ALICE,
           "provider": "anthropic", "model": "m", "timestamp": 1, "signature": "aa"}
    contract.validate(doc, schema)
    assert contract.SCHEMA_OFFER_WITHDRAWAL == doc["schema"]
    for bad in ({**doc, "discount_bp": 1}, {**doc, "schema": "fugal.inference.offer/1"},
                {k: v for k, v in doc.items() if k != "model"}):
        with pytest.raises(contract.SchemaError):
            contract.validate(bad, schema)


def test_a_schema_error_names_the_place_not_the_value():
    with pytest.raises(contract.SchemaError) as e:
        contract.validate({**_worker(), "td_pubkey": "SECRETVALUE"},
                          contract.load_schema("worker_registration"))
    assert "td_pubkey" in str(e.value) and "SECRETVALUE" not in str(e.value)


def test_the_shipped_upstream_list_matches_its_schema():
    from fugal_subnet.inference.relay import upstreams

    doc = json.loads(upstreams.UPSTREAMS_FILE.read_text(encoding="utf-8"))
    contract.validate(doc, contract.load_schema("upstreams"))
    assert doc["schema"] == contract.SCHEMA_UPSTREAMS


def test_nonces_are_lower_case_hex_of_16_to_64_bytes():
    assert contract.parse_nonce("ab" * 16) == b"\xab" * 16
    assert contract.parse_nonce("ab" * 64) == b"\xab" * 64
    for bad in ("ab" * 15, "ab" * 65, "AB" * 16, "ab" * 16 + "a", "ab" * 16 + "\n", None, 7,
                "0x" + "ab" * 16):
        with pytest.raises(ValueError):
            contract.parse_nonce(bad)
