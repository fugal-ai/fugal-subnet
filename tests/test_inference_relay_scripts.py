"""The operator's two scripts: scripts/inference_provision.py against a relay in
mock-attestation mode, scripts/inference_miner.py against a fake registry.

Both servers bind 127.0.0.1 on a port the system picks. The signing key is the
well-known development key (//Alice); no wallet file, no chain, no real key.
"""
from __future__ import annotations

import json
import os
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fugal_subnet.inference.relay import contract
from tests import test_inference_relay_support as support
from tests.test_inference_relay_support import ALICE, NODE_SECRET, PROVIDER_KEYS, load_script

prov = load_script("inference_provision")
miner = load_script("inference_miner")

ALL_KEYS = [key for keys in PROVIDER_KEYS.values() for key in keys]


@pytest.fixture
def make_world():
    yield from support.worlds()


@pytest.fixture
def world(make_world):
    """A provisioned relay with its stand-in upstream."""
    w = make_world()
    w.provision()
    return w


def _no_secret_in(text: str, *more: str) -> None:
    for secret in (NODE_SECRET, *ALL_KEYS, *more):
        assert secret not in text, "a secret was printed"


def _private_file(path, text: str) -> str:
    path.write_text(text)
    path.chmod(0o600)
    return str(path)


def _key_args(tmp_path) -> list[str]:
    args = []
    for provider, keys in PROVIDER_KEYS.items():
        path = _private_file(tmp_path / (provider + ".keys"), "\n".join(keys) + "\n")
        args += ["--key-file", f"{provider}={path}"]
    return args


# --- scripts/inference_provision.py ----------------------------------------------


def test_provision_verifies_pushes_verifies_again_and_writes_a_public_record(
        make_world, tmp_path, capsys):
    w = make_world()
    out = tmp_path / "worker.json"
    secret_file = _private_file(tmp_path / "node.secret", NODE_SECRET + "\n")
    rc = prov.main(["--mock", "--provision-address", w.provision_url, "--relay", w.relay_url,
                    "--hotkey-ss58", ALICE, "--node-secret-file", secret_file,
                    *_key_args(tmp_path), "--out", str(out), "--timeout", "10"])
    printed = capsys.readouterr()
    assert rc == 0, printed.err
    _no_secret_in(printed.out + printed.err)
    assert "MOCK" in printed.out

    record = json.loads(out.read_text())
    _no_secret_in(out.read_text())
    assert record["hotkey"] == ALICE and record["relay"] == w.relay_url
    assert record["td_pubkey"] == w.relay.identity.td_pubkey.hex()
    assert record["tls_spki_sha256"] == w.relay.identity.tls_spki_sha256.hex()
    assert record["attested"] == {"kind": "mock"}
    assert record["providers"] == [
        {"provider": p, "slots": [w.slot(p, i) for i in range(len(PROVIDER_KEYS[p]))]}
        for p in sorted(PROVIDER_KEYS)]
    for provider in PROVIDER_KEYS:
        assert f"{provider:<16} {len(PROVIDER_KEYS[provider])} key(s)" in printed.out

    # and the relay now serves the gateway with exactly those keys
    assert w.call()[0] == 200
    assert w.upstream.headers_of()["x-api-key"] == PROVIDER_KEYS["anthropic"][0]


def test_the_node_secret_is_made_once_private_and_never_printed(tmp_path, capsys):
    path = tmp_path / "sub" / "node.secret"
    args = ["--mock", "--dry-run", "--provision-address", "http://127.0.0.1:9",
            "--relay", "https://127.0.0.1:9", "--hotkey-ss58", ALICE,
            "--node-secret-file", str(path), *_key_args(tmp_path)]
    assert prov.main(args) == 0
    made = path.read_text().strip()
    assert len(made) == 64 and int(made, 16) >= 0
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    first = capsys.readouterr()
    _no_secret_in(first.out + first.err, made)
    assert "dry run: nothing sent" in first.out
    assert prov.main(args) == 0 and path.read_text().strip() == made, "made once, then reused"
    _no_secret_in(capsys.readouterr().out, made)


def test_files_readable_by_others_are_refused(tmp_path, capsys):
    secret = tmp_path / "node.secret"
    secret.write_text(NODE_SECRET)
    secret.chmod(0o644)
    base = ["--mock", "--dry-run", "--provision-address", "http://127.0.0.1:9",
            "--relay", "https://127.0.0.1:9", "--hotkey-ss58", ALICE]
    assert prov.main([*base, "--node-secret-file", str(secret), *_key_args(tmp_path)]) == 1
    assert "chmod 600" in capsys.readouterr().err

    secret.chmod(0o600)
    loose = tmp_path / "loose.keys"
    loose.write_text(ALL_KEYS[0])
    loose.chmod(0o640)
    assert prov.main([*base, "--node-secret-file", str(secret),
                      "--key-file", f"anthropic={loose}"]) == 1
    err = capsys.readouterr().err
    assert "chmod 600" in err
    _no_secret_in(err)


def test_bad_inputs_are_refused_before_anything_is_contacted(tmp_path, capsys):
    secret = _private_file(tmp_path / "node.secret", NODE_SECRET)
    base = ["--provision-address", "http://127.0.0.1:9", "--relay", "https://127.0.0.1:9",
            "--node-secret-file", secret]
    nine = _private_file(tmp_path / "nine.keys", "\n".join(f"sk-key-number-{i}" for i in range(9)))
    one = _private_file(tmp_path / "one.keys", ALL_KEYS[0])
    cases = [
        # a real push needs the approved entry and the instance
        ([*base, "--hotkey-ss58", ALICE, "--key-file", f"anthropic={one}"], "--approved"),
        ([*base, "--hotkey-ss58", ALICE, "--key-file", f"anthropic={one}",
          "--approved", "ab" * 32], "--approved"),
        ([*base, "--hotkey-ss58", ALICE, "--key-file", f"anthropic={one}",
          "--approved", f"{'ab' * 32}:{'cd' * 32}"], "--instance-id"),
        ([*base, "--mock", "--hotkey-ss58", ALICE, "--key-file", f"anthropic={nine}"],
         "1 to 8 keys"),
        ([*base, "--mock", "--hotkey-ss58", ALICE, "--key-file", f"not-listed={one}"],
         "upstream list does not have"),
        ([*base, "--mock", "--hotkey-ss58", "5Fnot-an-address", "--key-file",
          f"anthropic={one}"], "not a Bittensor address"),
        ([*base, "--mock", "--hotkey-ss58", ALICE], "--key-file"),
    ]
    for args, expected in cases:
        assert prov.main(args) == 1
        err = capsys.readouterr().err
        assert "REFUSED" in err and expected in err, (expected, err)
        _no_secret_in(err)


def test_a_mock_relay_never_passes_a_real_check(make_world):
    """Without --mock the operator's checks are the hardware ones, and a
    synthetic quote fails them before any key is sent."""
    w = make_world()
    with pytest.raises(prov.Refusal, match="not the approved one"):
        prov.provision(w.provision_url, w.relay_url, w.payload(), approved_base="ab" * 32,
                       app_identity="cd" * 32, instance_id="ef" * 20, timeout=10)
    assert not w.relay.store.ready, "keys were pushed to a relay that failed its check"


def test_check_quote_holds_the_order_of_the_checks():
    from fugal_subnet.tee.attestation import measurement_id, parse_quote
    from fugal_subnet.tee.runtime import TEERuntime

    data = bytes(range(64))
    quote = TEERuntime(mock=True).generate_attestation(data)
    assert prov.check_quote(quote, data, mock=True) == {"kind": "mock"}
    with pytest.raises(prov.Refusal, match="not over our nonce"):
        prov.check_quote(quote, bytes(64), mock=True)
    # the real path: the nonce first, then the image, then the log
    with pytest.raises(prov.Refusal, match="not over our nonce"):
        prov.check_quote(quote, bytes(64), approved_base="ab" * 32, app_identity="cd" * 32)
    with pytest.raises(prov.Refusal, match="not the approved one"):
        prov.check_quote(quote, data, approved_base="ab" * 32, app_identity="cd" * 32)
    zero_base = measurement_id(parse_quote(quote))
    with pytest.raises(prov.Refusal, match="no event log"):
        prov.check_quote(quote, data, approved_base=zero_base, app_identity="cd" * 32)
    with pytest.raises(prov.Refusal, match="does not verify"):
        prov.check_quote(b"\x09\x00 not an attestation", data, approved_base=zero_base)


def test_provision_refuses_a_relay_someone_else_provisioned(make_world):
    w = make_world()
    w.provision(w.payload(hotkey_ss58=contract.ss58_encode(bytes(range(32)))))
    with pytest.raises(prov.Refusal, match="HTTP 409"):
        prov.provision(w.provision_url, w.relay_url, w.payload(), mock=True, timeout=10)


@pytest.mark.parametrize("change,expected", [
    (lambda doc, spki: ({**doc, "hotkey": contract.ss58_encode(bytes(32))}, spki),
     "another hotkey"),
    (lambda doc, spki: (doc, "00" * 32), "not the one it served"),
    (lambda doc, spki: ({**doc, "nonce": "ab" * 32}, spki), "not for our nonce"),
    (lambda doc, spki: ({**doc, "td_pubkey": "ab" * 32}, spki), "not what its own fields make"),
    (lambda doc, spki: ({**doc, "providers": doc["providers"][:1]}, spki), "other slots"),
    (lambda doc, spki: ({**doc, "extra": 1}, spki), "malformed"),
    (lambda doc, spki: ({**doc, "attestation": {"mode": "mock"}}, spki), "malformed"),
    (lambda doc, spki: ({**doc, "attestation": {"kind": "tdx", "quote": "00"}}, spki),
     "does not attest as a mock relay"),
])
def test_what_the_relay_attests_after_the_push_is_checked_field_by_field(
        make_world, monkeypatch, change, expected):
    w = make_world()
    real = prov.fetch_attestation_info
    monkeypatch.setattr(prov, "fetch_attestation_info",
                        lambda *a, **k: change(*real(*a, **k)))
    with pytest.raises(prov.Refusal, match=expected):
        prov.provision(w.provision_url, w.relay_url, w.payload(), mock=True, timeout=10)


def test_without_mock_a_relay_that_attests_as_mock_is_refused(make_world, monkeypatch):
    """Even if every hardware check of the provisioning answer passed, a
    relay whose own attestation says "mock" is not a relay to register."""
    w = make_world()
    monkeypatch.setattr(prov, "check_quote", lambda *a, **k: {"kind": "tdx"})
    with pytest.raises(prov.Refusal, match="attests as a mock relay"):
        prov.provision(w.provision_url, w.relay_url, w.payload(), approved_base="ab" * 32,
                       app_identity="cd" * 32, instance_id="ef" * 20, timeout=10)


def test_a_real_relays_quote_member_and_any_intermediates_reach_the_check(make_world,
                                                                          monkeypatch):
    """The whole attestation in `quote` is what is verified, against OUR
    report_data, with the intermediates the relay carried when the operator
    named none."""
    w = make_world()
    seen = []

    def check(blob, expected, **kw):
        seen.append((blob, expected, kw))
        return {"kind": "tdx", "base_measurement": "ab" * 32}

    real = prov.fetch_attestation_info
    docs = []

    def as_tdx(*a, **k):
        doc, spki = real(*a, **k)
        docs.append(doc)
        return {**doc, "attestation": {"kind": "tdx", "quote": "c0ffee",
                                       "tpm_intermediates": ["3082aa"]}}, spki

    monkeypatch.setattr(prov, "check_quote", check)
    monkeypatch.setattr(prov, "fetch_attestation_info", as_tdx)
    record = prov.provision(w.provision_url, w.relay_url, w.payload(), approved_base="ab" * 32,
                            app_identity="cd" * 32, instance_id="ef" * 20, timeout=10)
    assert record["attested"]["kind"] == "tdx"
    blob, expected, kw = seen[-1]
    assert blob == bytes.fromhex("c0ffee") and kw["tpm_intermediates"] == [bytes.fromhex("3082aa")]
    # the report_data it is held to is computed here, from our hotkey and our nonce
    assert expected == contract.report_data(
        contract.ss58_decode(ALICE), bytes.fromhex(record["td_pubkey"]),
        bytes.fromhex(record["tls_spki_sha256"]), bytes.fromhex(docs[-1]["nonce"]))
    assert (kw["approved_base"], kw["app_identity"], kw["instance_id"]) == (
        "ab" * 32, "cd" * 32, "ef" * 20)


def test_inspect_prints_what_the_relay_is_and_pushes_nothing(make_world, capsys):
    w = make_world()
    assert prov.main(["--inspect", "--provision-address", w.provision_url]) == 0
    out = capsys.readouterr().out
    assert "attestation kind   mock" in out and "base_measurement" in out
    assert "quote covers our nonce and the offered key: True" in out
    assert not w.relay.store.ready


# --- scripts/inference_miner.py ----------------------------------------------------


class FakeRegistry:
    """Just enough of the gateway's registry to see what a miner sends."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.terms = {"version": "2026-11-26", "url": "https://example.invalid/terms"}
        self.status = 200
        self.echo = False
        self.miner = {"hotkey": ALICE, "workers": 1, "node_key": "REGISTRYSECRET",
                      "td_pubkey": "ab" * 32, "earned": {"input_tokens": 5}}
        registry = self

        class Handler(BaseHTTPRequestHandler):
            def _answer(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                registry.requests.append({
                    "method": self.command, "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": json.loads(body) if body else None})
                if self.path == "/registry/v1/terms":
                    code, reply = 200, registry.terms
                elif self.path.startswith("/registry/v1/miners/"):
                    code, reply = 200, registry.miner
                elif self.path in ("/registry/v1/workers", "/registry/v1/offers") \
                        or self.path.startswith("/registry/v1/offers/"):
                    code = registry.status
                    reply = {"status": "accepted"} if code == 200 else {"error": "refused"}
                    if registry.echo:
                        reply["detail"] = "refused: " + body.decode()
                        reply["received"] = json.loads(body)
                else:
                    code, reply = 404, {"error": "not found"}
                raw = json.dumps(reply).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            do_GET = do_POST = do_DELETE = _answer

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, args=(0.02,),
                         daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def posts(self, path: str) -> list[dict]:
        return [r for r in self.requests if r["method"] == "POST" and r["path"] == path]


@pytest.fixture
def registry():
    reg = FakeRegistry()
    yield reg
    reg.close()


@pytest.fixture
def alice(monkeypatch):
    from bittensor_wallet import Keypair

    keypair = Keypair.create_from_uri("//Alice")
    assert keypair.ss58_address == ALICE
    monkeypatch.setattr(miner, "load_keypair", lambda *a, **k: keypair)
    return keypair


def _signature_is_the_hotkeys(doc: dict) -> bool:
    from bittensor_wallet import Keypair

    body = {k: v for k, v in doc.items() if k != "signature"}
    message = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    assert message == contract.canonical_json(body)
    return Keypair(ss58_address=doc["hotkey"]).verify(message, bytes.fromhex(doc["signature"]))


def _worker_file(tmp_path, record: dict) -> str:
    path = tmp_path / "relay-worker.json"
    path.write_text(json.dumps(record))
    return str(path)


def _register_args(registry, tmp_path, record, *more) -> list[str]:
    return ["register", "--registry", registry.url, "--insecure-registry",
            "--worker-file", _worker_file(tmp_path, record),
            "--node-secret-file", _private_file(tmp_path / "node.secret", NODE_SECRET + "\n"),
            *more]


def test_register_sends_a_signed_worker_registration(world, registry, alice, tmp_path, capsys):
    rc = miner.main(_register_args(registry, tmp_path, world.record,
                                   "--accept-terms", "2026-11-26"))
    printed = capsys.readouterr()
    assert rc == 0, printed.err
    assert [r["path"] for r in registry.requests] == ["/registry/v1/terms", "/registry/v1/workers"]
    sent = registry.posts("/registry/v1/workers")[0]
    doc = sent["body"]
    contract.validate(doc, contract.load_schema("worker_registration"))
    assert doc["schema"] == "fugal.inference.worker/1" and doc["hotkey"] == ALICE
    assert doc["endpoint"] == world.relay_url
    assert doc["td_pubkey"] == world.relay.identity.td_pubkey.hex()
    assert doc["tls_spki_sha256"] == world.relay.identity.tls_spki_sha256.hex()
    assert doc["providers"] == world.record["providers"]
    assert doc["accepted_terms_version"] == "2026-11-26"
    assert _signature_is_the_hotkeys(doc)
    assert len(bytes.fromhex(doc["signature"])) == 64
    # a changed field no longer verifies
    assert not _signature_is_the_hotkeys({**doc, "endpoint": "https://evil.example"})
    # the node secret is inside the signed body, where the registry reads it
    assert doc["node_secret"] == NODE_SECRET
    assert not _signature_is_the_hotkeys({**doc, "node_secret": "0b" * 32})
    # and nowhere else: not in a header, not on the screen
    assert NODE_SECRET not in json.dumps(sent["headers"])
    _no_secret_in(printed.out + printed.err)
    for key in ALL_KEYS:
        assert key not in json.dumps(sent)


def test_register_refuses_terms_the_operator_did_not_name(world, registry, alice, tmp_path,
                                                         capsys):
    rc = miner.main(_register_args(registry, tmp_path, world.record,
                                   "--accept-terms", "2025-01-01"))
    assert rc == 1 and "--accept-terms" in capsys.readouterr().err
    assert registry.posts("/registry/v1/workers") == []


def test_register_refuses_a_record_of_another_hotkey(world, registry, alice, tmp_path, capsys):
    record = {**world.record, "hotkey": contract.ss58_encode(bytes(range(32)))}
    rc = miner.main(_register_args(registry, tmp_path, record, "--accept-terms", "2026-11-26"))
    assert rc == 1 and "not the hotkey this document names" in capsys.readouterr().err
    assert registry.posts("/registry/v1/workers") == []


def test_register_refuses_an_endpoint_that_is_not_https(world, registry, alice, tmp_path, capsys):
    rc = miner.main(_register_args(registry, tmp_path, world.record, "--accept-terms",
                                   "2026-11-26", "--endpoint", "http://198.51.100.7:8443"))
    assert rc == 1 and "malformed" in capsys.readouterr().err
    assert registry.posts("/registry/v1/workers") == []


def test_the_node_secret_is_not_sent_in_the_clear_and_never_shown(
        world, registry, alice, tmp_path, capsys):
    args = _register_args(registry, tmp_path, world.record, "--accept-terms", "2026-11-26")
    # plain http is refused for a secret unless the operator says it is a rehearsal
    assert miner.main([a for a in args if a != "--insecure-registry"]) == 1
    assert "plain http" in capsys.readouterr().err
    assert registry.posts("/registry/v1/workers") == []

    # a registry that echoes the body back in its answer still shows nothing
    registry.status = 400
    registry.echo = True
    assert miner.main(args) == 1
    sent = registry.posts("/registry/v1/workers")[0]
    assert sent["body"]["node_secret"] == NODE_SECRET
    printed = capsys.readouterr()
    assert "HTTP 400" in printed.out
    _no_secret_in(printed.out + printed.err)

    # a secret file others can read, or none, is refused before anything is sent
    loose = tmp_path / "loose.secret"
    loose.write_text(NODE_SECRET)
    loose.chmod(0o644)
    before = len(registry.posts("/registry/v1/workers"))
    swapped = [str(loose) if a.endswith("node.secret") else a for a in args]
    assert miner.main(swapped) == 1 and "chmod 600" in capsys.readouterr().err
    assert len(registry.posts("/registry/v1/workers")) == before
    with pytest.raises(SystemExit):
        miner.main(["register", "--registry", registry.url, "--worker-file", "x",
                    "--accept-terms", "1"])
    capsys.readouterr()


def test_offer_sends_a_signed_offer(registry, alice, capsys):
    rc = miner.main(["offer", "--registry", registry.url, "--provider", "anthropic",
                     "--model", "claude-test-1", "--discount-bp", "1500"])
    assert rc == 0, capsys.readouterr().err
    doc = registry.posts("/registry/v1/offers")[0]["body"]
    contract.validate(doc, contract.load_schema("offer"))
    assert {k: doc[k] for k in ("schema", "hotkey", "provider", "model", "discount_bp")} == {
        "schema": "fugal.inference.offer/1", "hotkey": ALICE, "provider": "anthropic",
        "model": "claude-test-1", "discount_bp": 1500}
    assert _signature_is_the_hotkeys(doc)
    assert not _signature_is_the_hotkeys({**doc, "discount_bp": 0})


def test_withdraw_sends_a_signed_withdrawal_with_delete(registry, alice, capsys):
    rc = miner.main(["withdraw", "--registry", registry.url, "--provider", "anthropic",
                     "--model", "anthropic/claude-test-1"])
    assert rc == 0, capsys.readouterr().err
    sent = registry.requests[-1]
    # a model id keeps its slash: the registry's route takes the rest of the path
    assert (sent["method"], sent["path"]) == (
        "DELETE", "/registry/v1/offers/anthropic/anthropic/claude-test-1")
    doc = sent["body"]
    contract.validate(doc, contract.load_schema("offer_withdrawal"))
    assert {k: doc[k] for k in ("schema", "hotkey", "provider", "model")} == {
        "schema": "fugal.inference.offer_withdrawal/1", "hotkey": ALICE,
        "provider": "anthropic", "model": "anthropic/claude-test-1"}
    assert _signature_is_the_hotkeys(doc)
    assert not _signature_is_the_hotkeys({**doc, "model": "another"})
    assert miner.withdrawal_path("a b", "x/y z") == "/registry/v1/offers/a%20b/x/y%20z"


@pytest.mark.parametrize("discount", ["-1", "9991", "10000"])
def test_an_offer_outside_the_schema_is_not_sent(registry, alice, capsys, discount):
    rc = miner.main(["offer", "--registry", registry.url, "--provider", "anthropic",
                     "--model", "claude-test-1", "--discount-bp", discount])
    assert rc == 1 and "REFUSED" in capsys.readouterr().err
    assert registry.requests == []


def test_a_refusal_by_the_registry_is_a_failed_run(registry, alice, capsys):
    registry.status = 403
    rc = miner.main(["offer", "--registry", registry.url, "--provider", "anthropic",
                     "--model", "claude-test-1", "--discount-bp", "100"])
    assert rc == 1 and "HTTP 403" in capsys.readouterr().out


def test_status_and_terms_read_the_registry_and_blank_anything_secret(registry, alice, capsys):
    assert miner.main(["status", "--registry", registry.url, "--hotkey-ss58", ALICE]) == 0
    out = capsys.readouterr().out
    assert registry.requests[-1]["path"] == f"/registry/v1/miners/{ALICE}"
    assert "REGISTRYSECRET" not in out and "(not shown)" in out
    # public fields that merely contain the word stay readable
    assert ALICE in out and "ab" * 32 in out and '"input_tokens": 5' in out
    assert miner.main(["status", "--registry", registry.url]) == 0     # the wallet's hotkey
    assert registry.requests[-1]["path"] == f"/registry/v1/miners/{ALICE}"
    capsys.readouterr()

    assert miner.main(["terms", "--registry", registry.url]) == 0
    assert "2026-11-26" in capsys.readouterr().out
    assert miner.terms_version({"terms_version": "7"}) == "7"
    with pytest.raises(miner.Refusal):
        miner.terms_version({"text": "no version here"})


def test_an_unreachable_registry_is_a_refusal_not_a_traceback(alice, capsys):
    rc = miner.main(["terms", "--registry", "http://127.0.0.1:9", "--timeout", "2"])
    assert rc == 1 and "could not reach the registry" in capsys.readouterr().err
    assert miner.main(["terms", "--registry", "ftp://example.invalid"]) == 1


def test_the_documents_are_signed_over_canonical_json_without_the_signature(alice):
    doc = miner.offer(hotkey=ALICE, provider="p", model="m", discount_bp=1, keypair=alice,
                      timestamp=1795000000)
    body = {k: v for k, v in doc.items() if k != "signature"}
    assert contract.canonical_json(body) == (
        b'{"discount_bp":1,"hotkey":"' + ALICE.encode() + b'","model":"m","provider":"p",'
        b'"schema":"fugal.inference.offer/1","timestamp":1795000000}')
    assert alice.verify(contract.canonical_json(body), bytes.fromhex(doc["signature"]))
    # signing again replaces an old signature instead of signing over it
    again = miner.signed({**doc, "signature": "stale"}, alice)
    assert alice.verify(contract.canonical_json(body), bytes.fromhex(again["signature"]))
