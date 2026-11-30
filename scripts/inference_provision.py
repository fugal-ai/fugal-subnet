#!/usr/bin/env python3
"""Give a running inference relay its keys: the operator side.

    python scripts/inference_provision.py --inspect --provision-address http://<ip>:8444

    python scripts/inference_provision.py --terms-only --registry https://<gateway> \
        --hotkey-ss58 <the miner's hotkey address> [--accept-terms <version>]

    python scripts/inference_provision.py \
        --registry https://<gateway> [--accept-terms <version>] \
        --provision-address http://<ip>:8444 --relay https://<ip>:8443 \
        --approved <base_measurement>:<compose_hash> --instance-id <hex> \
        --hotkey-ss58 <the miner's hotkey address> \
        --node-secret-file ~/.fugal/relay-node.secret \
        --key-file anthropic=~/.fugal/anthropic.keys \
        --key-file openai=~/.fugal/openai.keys \
        --out relay-worker.json

    Vertex AI's host names a region, given here and fixed in the relay until
    it restarts (docs/INFERENCE_UPSTREAMS.md):

        --key-file vertex=~/.fugal/vertex-sa.json --region vertex=us-central1 \
        --models vertex=gemini-2.5-pro,gemini-2.5-flash

    The relay serves only the models given, and only while each one's
    provider-side logging reads off (docs/INFERENCE_UPSTREAMS.md).

    For Vertex AI the key file is the service account's JSON key file, one
    key per file (mode 0600 like every key file).

What happens, in this order, and nothing is sent before the step above it
passes:

  0. THE TERMS. The registry's current miner terms (`GET /registry/v1/terms`:
     a version and the sha256 of the exact text) are shown, and you accept
     that version, or have already accepted it for this hotkey at this
     registry. Acceptance is explicit: typed at the prompt, or given as
     --accept-terms <version> for a run without a terminal, and it must name
     the current version. It is recorded locally (--terms-record, default
     ~/.fugal/inference-terms.json), and no key is pushed without it.
     `scripts/inference_miner.py register` sends the recorded version. When
     the terms change, `--terms-only` accepts the new version without a push.
  1. The relay is asked for a quote over a fresh nonce and the hash of the
     key it offers to be encrypted to. The quote must be over exactly that,
     the base measurement must be the approved one, the event log must replay
     to the signed register, and the log must name the approved compose hash
     and the instance WE created.
  2. The keys are sealed to that key and pushed.
  3. The relay's attestation is read from its relay port over TLS with a new
     nonce and checked the same way. It must now bind OUR hotkey, the TLS key
     of the connection it was read over, and exactly the slots our keys make.
  4. The public result is written to --out: the hotkey, the TD key, the TLS
     key hash and the slot ids. `scripts/inference_miner.py register` reads
     that file. It holds no secret.

The TPM half of a relay's attestation chains to Google's root through
intermediate certificates the relay does not send. They are taken from the
vendored set, or fetched from the address named in the attestation key's own
certificate (Google's CA addresses only), or read from --tpm-intermediate.

SECRETS NEVER APPEAR ON THE COMMAND LINE OR IN THE OUTPUT. Provider keys are
read from files (mode 0600, or the run refuses), one key per line, up to 8 per
provider. The node secret is read from its file, and made there (0600) when
the file does not exist. This script prints provider names, counts and slot
ids, never a key or the node secret. No hotkey PRIVATE key is read: the relay
only needs the address.

`--mock` is for a relay started with --mock-attestation (tests, rehearsals):
it attests as kind "mock", only the nonce binding is checked, and the result
says so. Never use it with real keys. Without --mock a relay that attests as
"mock" is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import secrets
import ssl
import stat
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


TERMS_PATH = "/registry/v1/terms"
# The local record of what this machine's operator accepted (read by
# scripts/inference_miner.py register). Not a document the registry reads.
TERMS_RECORD_SCHEMA = "fugal.inference.terms_acceptance/1"
DEFAULT_TERMS_RECORD = "~/.fugal/inference-terms.json"
_TERMS_VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
# What accepting means, in short (docs/INFERENCE_MINER_TERMS.md is the text).
TERMS_SUMMARY = (
    "You confirm your provider accounts permit supplying capacity this way; their",
    "  compliance is yours, and the operator is not liable for a provider's action.",
    "You supply only capacity you are authorised to supply, from the permitted",
    "  upstreams built into the relay image, and keep to the discounts you declare.",
    "You offer each model under the provider that serves it, so it carries that",
    "  provider's true class; mislabelled supply can be suspended.",
    "You are paid in the subnet's alpha, not dollars: weight is dollars served over",
    "  the larger of the epoch's pool and all miners' earnings. You pay your provider",
    "  bill yourself and carry the price and scaling risk.",
    "You keep provider-side logging, storage and review of request and response",
    "  content off for the accounts you supply, and turn on no-retention settings",
    "  where they exist; a breach can remove the hotkey.",
    "A worker that fails its checks can be suspended, and earns nothing meanwhile.",
)


class Refusal(RuntimeError):
    """A check failed. Nothing further is sent. Never carries a secret."""


def read_private(path: str, what: str) -> bytes:
    path = os.path.expanduser(path)
    try:
        st = os.stat(path)
    except FileNotFoundError:
        raise Refusal(f"{what} not found at {path}") from None
    if stat.S_IMODE(st.st_mode) & 0o077:
        raise Refusal(f"{what} at {path} is readable by group/other "
                      f"(mode {oct(stat.S_IMODE(st.st_mode))}); chmod 600 it first")
    with open(path, "rb") as f:
        return f.read()


def node_secret_from(path: str) -> str:
    """The node secret in `path`, made there (32 random bytes as hex, mode
    0600) when the file does not exist."""
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_hex(32) + "\n")
        print(f"node secret        made at {path} (0600); keep it, the gateway is given it")
    return read_private(path, "node secret file").decode("ascii", "replace").strip()


def keys_from(specs, listed=None) -> dict[str, list[str]]:
    """{provider: keys} from --key-file PROVIDER=PATH values. For a provider
    whose upstream mints tokens from a service account, the file is one
    service-account JSON key, taken whole."""
    out: dict[str, list[str]] = {}
    for spec in specs or []:
        provider, eq, path = spec.partition("=")
        if not eq or not provider or not path:
            raise Refusal("--key-file takes PROVIDER=PATH")
        if provider in out:
            raise Refusal(f"--key-file names {provider} twice; put its keys in one file")
        text = read_private(path, f"{provider} key file").decode("utf-8", "replace")
        upstream = (listed or {}).get(provider)
        if upstream is not None and upstream.auth == "google-service-account":
            out[provider] = [text.strip()] if text.strip() else []
            if not out[provider]:
                raise Refusal(f"{provider} key file is empty")
            continue
        keys = [line.strip() for line in text.splitlines() if line.strip()]
        if not keys:
            raise Refusal(f"{provider} key file is empty")
        out[provider] = keys
    return out


def check_key_issuers(provider_keys: dict[str, list[str]]) -> None:
    """Refuse a key whose prefix names another issuer than its provider."""
    for provider, keys in provider_keys.items():
        for n, key in enumerate(keys, 1):
            owner = foreign_key_owner(provider, key)
            if owner:
                raise Refusal(f"{provider} key file, line {n}: that key has the shape of "
                              f"{owner}'s keys, not {provider}'s; nothing was sent")


# Key prefixes that name their issuer. A key pushed under the wrong provider is
# refused by that provider only after the relay is provisioned, which costs a
# relay restart to fix (one push per boot), so a known mismatch is refused here,
# before anything is sent. Only the prefix is ever compared or named.
#
# Only prefixes the issuer documents as its own are listed, and only ones no
# other listed provider's keys can start with. Many providers issue keys that
# start with a bare "sk-" or document no format at all; those are not refused,
# because a wrong refusal would stop a good push. Each issuer is a provider id
# in upstreams.json (tests/test_inference_relay_scripts.py holds that).
KEY_ISSUER_PREFIXES = (
    # (prefix, the provider id that issues it, how to name it)
    ("sk-or-", "openrouter", "openrouter"),           # documented as sk-or-v1-<64 hex>
    ("sk-ant-", "anthropic", "anthropic"),
    ("sk-engy-", "engy", "engy"),
    ("cpk_", "chutes", "chutes"),
    ("ci_live_", "cheaperinference", "cheaperinference"),
)


def targets_from(regions, models=()) -> dict[str, dict]:
    """provider_targets from --region and --models values (PROVIDER=VALUE
    each). Shapes only: the relay checks the values against its own list, and
    so does keys.validate_payload before anything is sent."""
    out: dict[str, dict] = {}

    def pairs(specs, flag):
        seen = {}
        for spec in specs or []:
            provider, eq, value = spec.partition("=")
            if not eq or not provider or not value:
                raise Refusal(f"{flag} takes PROVIDER=VALUE")
            if provider in seen:
                raise Refusal(f"{flag} names {provider} twice")
            seen[provider] = value
        return seen

    for provider, value in pairs(regions, "--region").items():
        out.setdefault(provider, {})["region"] = value
    for provider, value in pairs(models, "--models").items():
        out.setdefault(provider, {})["models"] = [m.strip() for m in value.split(",")
                                                  if m.strip()]
    return out


def foreign_key_owner(provider: str, key: str) -> str | None:
    """The issuer a key's prefix names when it is not `provider`, else None."""
    for prefix, issuer, name in KEY_ISSUER_PREFIXES:
        if key.startswith(prefix) and provider != issuer:
            return name
    return None


# --- the terms ---------------------------------------------------------------


def registry_base(url: str) -> str:
    parts = urlsplit(url or "")
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise Refusal("--registry must be the gateway's http(s) base URL")
    return url.rstrip("/")


def fetch_terms(registry: str, timeout: int) -> dict:
    """The registry's current terms: {"version", "text_sha256", "url"?}."""
    req = urllib.request.Request(registry_base(registry) + TERMS_PATH,
                                 headers={"Accept": "application/json"}, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read(1024 * 1024))
    except urllib.error.HTTPError as e:
        raise Refusal(f"could not read the registry's terms (HTTP {e.code})") from None
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise Refusal(f"could not read the registry's terms: {type(e).__name__}") from None
    version = body.get("version") if isinstance(body, dict) else None
    if not isinstance(version, str) or not _TERMS_VERSION.fullmatch(version):
        raise Refusal("the registry's terms document names no valid version")
    text_sha256 = body.get("text_sha256")
    if not isinstance(text_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", text_sha256):
        text_sha256 = ""
    url = body.get("url") if isinstance(body.get("url"), str) else ""
    return {"version": version, "text_sha256": text_sha256, "url": url}


def _read_records(path: str) -> list[dict]:
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        raise Refusal(f"the terms record at {path} is unreadable; move it aside") from None
    if not isinstance(doc, dict) or doc.get("schema") != TERMS_RECORD_SCHEMA \
            or not isinstance(doc.get("acceptances"), list):
        raise Refusal(f"the terms record at {path} is not one this script wrote")
    return [a for a in doc["acceptances"] if isinstance(a, dict)]


def recorded_terms(path: str, registry: str, hotkey: str) -> dict | None:
    """The acceptance recorded for this hotkey at this registry, or None."""
    base = registry_base(registry)
    for row in _read_records(path):
        if row.get("registry") == base and row.get("hotkey") == hotkey:
            return row
    return None


def record_terms(path: str, registry: str, hotkey: str, terms: dict) -> dict:
    """Record that `hotkey` accepted `terms` at `registry` (one row per
    hotkey and registry; a new acceptance replaces the old one)."""
    base = registry_base(registry)
    row = {"registry": base, "hotkey": hotkey, "version": terms["version"],
           "text_sha256": terms.get("text_sha256", ""), "accepted_at": int(time.time())}
    rows = [r for r in _read_records(path)
            if not (r.get("registry") == base and r.get("hotkey") == hotkey)] + [row]
    path = os.path.expanduser(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"schema": TERMS_RECORD_SCHEMA, "acceptances": rows}, f, indent=2,
                  sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)
    return row


def accept_terms(registry: str, hotkey: str, *, accept: str = "",
                 record_path: str = DEFAULT_TERMS_RECORD, timeout: int = 30,
                 ask=None, interactive: bool | None = None) -> dict:
    """Show the registry's current terms and return this hotkey's recorded
    acceptance of exactly that version, recording it first if it is new.

    Acceptance is explicit: `accept` (--accept-terms) must name the current
    version, or, at a terminal, the operator types it. A version accepted
    before for this hotkey at this registry, with the same text hash, needs
    no second acceptance. Anything else refuses.
    """
    terms = fetch_terms(registry, timeout)
    print(f"miner terms        version {terms['version']}")
    if terms["text_sha256"]:
        print(f"  text sha256      {terms['text_sha256']}")
    if terms["url"]:
        print(f"  text             {terms['url']}")
    print("  (docs/INFERENCE_MINER_TERMS.md; read the whole text before you accept)")
    for line in TERMS_SUMMARY:
        print(f"  {line}")
    held = recorded_terms(record_path, registry, hotkey)
    if held and held.get("version") == terms["version"] \
            and held.get("text_sha256", "") == terms["text_sha256"] and not accept:
        print(f"terms accepted     version {terms['version']} for {hotkey} "
              f"(recorded in {record_path})")
        return held
    if accept:
        if accept != terms["version"]:
            raise Refusal(f"the registry's terms are version {terms['version']!r} and "
                          f"--accept-terms says {accept!r}: read them and pass the version "
                          "you accept. Nothing was pushed")
    else:
        if interactive is None:
            interactive = sys.stdin.isatty()
        if not interactive:
            raise Refusal("the terms must be accepted before any key is pushed: pass "
                          f"--accept-terms {terms['version']} once you have read them. "
                          "Nothing was pushed")
        answer = (ask or input)(f"Type the version ({terms['version']}) to accept these terms "
                                f"for {hotkey}, anything else to stop: ")
        if answer.strip() != terms["version"]:
            raise Refusal("the terms were not accepted. Nothing was pushed")
    row = record_terms(record_path, registry, hotkey, terms)
    print(f"terms accepted     version {row['version']} for {hotkey} "
          f"(recorded in {record_path})")
    return row


def _post_json(url: str, body: dict, timeout: int) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            answer = json.loads(e.read())
        except ValueError:
            answer = {}
        detail = answer.get("detail") or answer.get("error") or ""
        raise Refusal(f"the relay answered HTTP {e.code} {detail}".rstrip()) from None
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise Refusal(f"could not reach {url}: {type(e).__name__}") from None


def fetch_attestation_info(relay_url: str, nonce_hex: str, timeout: int) -> tuple[dict, str]:
    """(the relay's attestation document, sha256 of the public key of the TLS
    certificate it was served with, as hex).

    The certificate is self-signed and deliberately not verified here: what is
    trusted is the key hash inside the quote, and the caller compares the two.
    """
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    url = urlsplit(relay_url)
    if url.scheme != "https" or not url.hostname:
        raise Refusal("--relay must be https://<host>:<port>")
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    conn = http.client.HTTPSConnection(url.hostname, url.port or 443, context=context,
                                       timeout=timeout)
    try:
        conn.request("GET", f"/attestation/info?nonce={nonce_hex}")
        der = conn.sock.getpeercert(binary_form=True)
        resp = conn.getresponse()
        raw = resp.read(8 * 1024 * 1024)
        if resp.status != 200:
            raise Refusal(f"the relay's attestation path answered HTTP {resp.status}")
        doc = json.loads(raw)
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise Refusal(f"could not read the relay's attestation: {type(e).__name__}") from None
    finally:
        conn.close()
    spki = x509.load_der_x509_certificate(der).public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    return doc, hashlib.sha256(spki).hexdigest()


def check_quote(blob: bytes, expected_report_data: bytes, *, approved_base: str = "",
                app_identity: str = "", instance_id: str = "", mock: bool = False,
                tpm_intermediates=None) -> dict:
    """Hold an attestation to what the operator expects; return what it says.

    The order is the security property (fugal_subnet/tee/provision.py, `push`):
    the quote is over OUR report_data; the base measurement is approved; the
    event log replays to the signed register; only then are the log's compose
    hash and instance id read and compared. With `mock` only the first is
    checked, because a synthetic quote has nothing else to check.
    """
    from fugal_subnet.tee.attestation import (
        measurement_id,
        parse_quote,
        replay_event_log,
        td_is_debug,
    )
    from fugal_subnet.tee.provision import unwrap_td_attestation

    if mock:
        quote = parse_quote(blob)
        if quote.report_data != expected_report_data.hex():
            raise Refusal("the (mock) quote is not over our nonce")
        return {"kind": "mock"}

    try:
        quote_bytes, event_log = unwrap_td_attestation(blob, tpm_intermediates)
        quote = parse_quote(quote_bytes)
    except ValueError as e:
        raise Refusal(f"the attestation does not verify: {e}") from None
    if quote.report_data != expected_report_data.hex():
        raise Refusal("the quote is not over our nonce and the keys the relay offered: it was "
                      "made for someone else, replayed, or the keys are not the ones the "
                      "hardware signed for")
    if td_is_debug(quote):
        raise Refusal("the TD runs with the DEBUG attribute: its host can read its memory")
    measured = measurement_id(quote)
    if measured != approved_base:
        raise Refusal(f"the relay reports measurement {measured[:16]}..., which is not the "
                      "approved one")
    if not event_log:
        raise Refusal("no event log in the attestation, so the app identity cannot be checked")
    replayed, events = replay_event_log(event_log)
    if replayed != quote.rtmr3:
        raise Refusal("the event log does not replay to the attested RTMR3")
    compose = events.get("compose-hash", b"").hex()
    if compose != app_identity:
        raise Refusal(f"the relay runs app {compose[:16] or '(none)'}..., expected "
                      f"{app_identity[:16]}...")
    instance = events.get("instance-id", b"").hex()
    if instance_id and instance != instance_id:
        raise Refusal(f"the relay is instance {instance[:16] or '(none)'}..., expected "
                      f"{instance_id[:16]}...: a correctly imaged TD we did not create")
    return {"kind": "tdx", "base_measurement": measured, "compose_hash": compose,
            "instance_id": instance}


def provision(provision_address: str, relay_url: str, payload: dict, *, approved_base: str = "",
              app_identity: str = "", instance_id: str = "", mock: bool = False,
              tpm_intermediates=None, timeout: int = 30) -> dict:
    """Verify the relay, push `payload` sealed, verify what it then attests.
    Returns the public worker record. Raises Refusal on any failed check."""
    from fugal_subnet.inference.relay import contract, keys
    from fugal_subnet.inference.relay import upstreams as upstream_list
    from fugal_subnet.tee.provision import ProvisionError, new_nonce, report_data_for

    providers = upstream_list.load()
    try:
        payload = keys.validate_payload(payload, providers)     # before contacting anything
    except ProvisionError as e:
        raise Refusal(f"not pushed: {e}") from None
    expect = dict(approved_base=approved_base, app_identity=app_identity,
                  instance_id=instance_id, mock=mock, tpm_intermediates=tpm_intermediates)
    base = provision_address.rstrip("/")

    # 1. who are we about to encrypt to
    nonce = new_nonce()
    answer = _post_json(f"{base}/provision/attest", {"nonce": nonce}, timeout)
    try:
        blob = bytes.fromhex(answer["attestation"])
        td_key = bytes.fromhex(answer["pubkey"])
    except (KeyError, ValueError, TypeError):
        raise Refusal("the relay's answer has no attestation and key") from None
    if len(td_key) != 32:
        raise Refusal("the relay offered no X25519 key to encrypt to")
    check_quote(blob, report_data_for(nonce, td_key), **expect)

    # 2. the sealed push
    _post_json(f"{base}/provision", keys.seal(payload, td_key, nonce, providers), timeout)

    # 3. what the relay now says it is, over the port the gateway will use
    nonce2 = secrets.token_hex(32)
    doc, served_spki = fetch_attestation_info(relay_url, nonce2, timeout)
    try:
        contract.validate(doc, contract.load_schema("attestation_info"))
    except ValueError as e:
        raise Refusal(f"the relay's attestation document is malformed: {e}") from None
    if doc["hotkey"] != payload["hotkey_ss58"]:
        raise Refusal("the relay attests to another hotkey than the one we pushed: someone "
                      "else provisioned it first. Restart it and provision again")
    if doc["nonce"] != nonce2:
        raise Refusal("the relay's attestation is not for our nonce")
    if doc["tls_spki_sha256"] != served_spki:
        raise Refusal("the TLS key the relay attests to is not the one it served this "
                      "connection with")
    expected = contract.report_data(
        contract.ss58_decode(doc["hotkey"]), bytes.fromhex(doc["td_pubkey"]),
        bytes.fromhex(doc["tls_spki_sha256"]), bytes.fromhex(nonce2))
    if doc["report_data"] != expected.hex():
        raise Refusal("the relay's report_data is not what its own fields make")
    attestation = doc["attestation"]
    if mock:
        # A mock relay sends no quote: the fields checked above are all it has.
        if attestation.get("kind") != "mock":
            raise Refusal("--mock was given, but the relay does not attest as a mock relay")
        facts = {"kind": "mock"}
    else:
        if attestation.get("kind") != "tdx":
            raise Refusal("the relay attests as a mock relay: it proves nothing about its "
                          "hardware or image, and no keys belong in it")
        try:
            # The whole attestation the guest agent returned: quote, event log
            # and TPM half, as unwrap_attestation takes it.
            quote = bytes.fromhex(attestation["quote"])
            carried = [bytes.fromhex(c) for c in attestation.get("tpm_intermediates", [])]
        except (KeyError, ValueError, TypeError):
            raise Refusal("the relay's attestation document carries no quote") from None
        facts = check_quote(quote, expected, **{
            **expect, "tpm_intermediates": tpm_intermediates or carried or None})
    slots = keys.provider_report(payload, providers)
    # Each row's provider-side logging state is the relay's live reading
    # (logging_check.py), shown to the operator, not part of the record.
    logging_states = {row["provider"]: row.get("logging", {}) for row in doc["providers"]}
    if [{k: v for k, v in row.items() if k != "logging"} for row in doc["providers"]] != slots:
        raise Refusal("the relay reports other slots, or other cloud hosts, than our keys and "
                      "values make")
    for provider, state in sorted(logging_states.items()):
        print(f"  {provider:<16} provider-side logging: {state.get('state', 'not reported')}"
              + "".join(f"; {m['model']} {m['state']}" for m in state.get("models", [])))
    return {
        "hotkey": doc["hotkey"],
        "relay": relay_url.rstrip("/"),
        "td_pubkey": doc["td_pubkey"],
        "tls_spki_sha256": doc["tls_spki_sha256"],
        "providers": slots,
        "relay_version": doc["relay_version"],
        "attested": facts,
    }


def inspect(provision_address: str, timeout: int, tpm_intermediates=None) -> int:
    """Print what the relay attests to. Pushes nothing."""
    from fugal_subnet.tee.attestation import measurement_id, parse_quote, replay_event_log
    from fugal_subnet.tee.provision import new_nonce, report_data_for, unwrap_td_attestation

    nonce = new_nonce()
    answer = _post_json(f"{provision_address.rstrip('/')}/provision/attest", {"nonce": nonce},
                        timeout)
    blob = bytes.fromhex(answer["attestation"])
    td_key = bytes.fromhex(answer.get("pubkey", ""))
    print(f"attestation kind   {answer.get('kind', '(not stated)')}")
    try:
        quote_bytes, event_log = unwrap_td_attestation(blob, tpm_intermediates)
        quote = parse_quote(quote_bytes)
    except ValueError as e:
        print(f"attestation        does not verify: {e}")
        return 1
    print(f"attestation        {len(blob)} bytes, quote {len(quote_bytes)} bytes")
    bound = len(td_key) == 32 and quote.report_data == report_data_for(nonce, td_key).hex()
    print(f"sealed channel     quote covers our nonce and the offered key: {bound}")
    print(f"base_measurement   {measurement_id(quote)}")
    if not event_log:
        print("event log          (none): a bare quote, no compose hash to pin")
        return 0
    replayed, events = replay_event_log(event_log)
    print(f"log replays RTMR3  {replayed == quote.rtmr3}")
    print(f"compose_hash       {events.get('compose-hash', b'').hex() or '(none)'}")
    print(f"instance_id        {events.get('instance-id', b'').hex() or '(none)'}")
    return 0


def _read_intermediates(paths) -> list[bytes]:
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    out = []
    for path in paths or []:
        with open(os.path.expanduser(path), "rb") as f:
            raw = f.read()
        try:
            cert = (x509.load_pem_x509_certificate(raw) if raw.lstrip().startswith(b"-----")
                    else x509.load_der_x509_certificate(raw))
        except ValueError:
            raise Refusal(f"--tpm-intermediate {path} is not a certificate") from None
        out.append(cert.public_bytes(serialization.Encoding.DER))
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provision-address", default="", help="http://<ip>:8444")
    ap.add_argument("--relay", default="", help="https://<ip>:8443, the relay port")
    ap.add_argument("--inspect", action="store_true",
                    help="Print what the relay attests to and push nothing")
    ap.add_argument("--registry", default="",
                    help="The gateway's base URL: its current miner terms are shown and "
                         "must be accepted before any key is pushed")
    ap.add_argument("--accept-terms", default="", metavar="VERSION",
                    help="The terms version you have read and accept (for a run without a "
                         "terminal; at a terminal you are asked)")
    ap.add_argument("--terms-record", default=DEFAULT_TERMS_RECORD,
                    help="Where acceptances are recorded (scripts/inference_miner.py register "
                         "reads it)")
    ap.add_argument("--terms-only", action="store_true",
                    help="Show and accept the registry's current terms; contact no relay and "
                         "push nothing")
    ap.add_argument("--approved", default="",
                    help="<base_measurement>:<compose_hash> the relay must prove")
    ap.add_argument("--instance-id", default="", help="The instance-id WE created")
    ap.add_argument("--allow-any-instance", action="store_true",
                    help="Skip the instance-id check (a correctly imaged TD someone else "
                         "booted could then be handed the keys)")
    ap.add_argument("--mock", action="store_true",
                    help="The relay runs --mock-attestation: check only the nonce binding. "
                         "Rehearsals only, never with real keys")
    ap.add_argument("--hotkey-ss58", default="", help="The miner hotkey's address (public)")
    ap.add_argument("--node-secret-file", default="",
                    help="0600 file holding the node secret as hex; made if absent")
    ap.add_argument("--key-file", action="append", default=[], metavar="PROVIDER=PATH",
                    help="0600 file of one provider's API keys, one per line (repeatable)")
    ap.add_argument("--region", action="append", default=[], metavar="PROVIDER=REGION",
                    help="The Vertex AI region (vertex, vertex_anthropic), one of the image's "
                         "list")
    ap.add_argument("--models", action="append", default=[], metavar="PROVIDER=A,B",
                    help="The Vertex publisher models the relay may serve (vertex, "
                         "vertex_anthropic), comma-separated")
    ap.add_argument("--out", default="relay-worker.json",
                    help="Where the public worker record is written")
    ap.add_argument("--dry-run", action="store_true",
                    help="Check everything locally and print what would be pushed; contact nothing")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--tpm-intermediate", action="append", default=[], metavar="FILE",
                    help="Google's intermediate certificate for the TD's attestation key "
                         "(DER or PEM; repeatable); normally not needed")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return _run(args)
    except Refusal as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1


def _run(args) -> int:
    if args.terms_only:
        missing = [n for n, v in (("--registry", args.registry),
                                  ("--hotkey-ss58", args.hotkey_ss58)) if not v]
        if missing:
            raise Refusal(f"required with --terms-only: {', '.join(missing)}")
        from fugal_subnet.inference.relay import contract

        try:
            contract.ss58_decode(args.hotkey_ss58)
        except ValueError:
            raise Refusal("--hotkey-ss58 is not a Bittensor address") from None
        accept_terms(args.registry, args.hotkey_ss58, accept=args.accept_terms,
                     record_path=args.terms_record, timeout=args.timeout)
        return 0
    if not args.provision_address:
        raise Refusal("--provision-address is required")
    intermediates = _read_intermediates(args.tpm_intermediate)
    if args.inspect:
        return inspect(args.provision_address, args.timeout, intermediates)

    missing = [name for name, value in (("--relay", args.relay),
                                        ("--hotkey-ss58", args.hotkey_ss58),
                                        ("--node-secret-file", args.node_secret_file),
                                        ("--key-file", args.key_file)) if not value]
    if missing:
        raise Refusal(f"required for a push: {', '.join(missing)}")
    base = app = ""
    if args.mock:
        print("MOCK: this run checks nothing about the relay's hardware or image.")
    else:
        base, sep, app = args.approved.partition(":")
        if not sep or len(base) != 64 or len(app) != 64:
            raise Refusal("--approved must be <base_measurement>:<compose_hash>, 64 hex "
                          "characters each; a bare base would push to ANY app on the image")
        if not args.instance_id and not args.allow_any_instance:
            raise Refusal("--instance-id is required (read it with --inspect), or pass "
                          "--allow-any-instance and mean it")

    from fugal_subnet.inference.relay import keys
    from fugal_subnet.inference.relay import upstreams as upstream_list
    from fugal_subnet.tee.provision import ProvisionError

    listed = upstream_list.load()
    payload = {
        "hotkey_ss58": args.hotkey_ss58,
        "node_secret": node_secret_from(args.node_secret_file),
        "provider_keys": keys_from(args.key_file, listed),
    }
    targets = targets_from(args.region, args.models)
    if targets:
        payload["provider_targets"] = targets
    try:
        payload = keys.validate_payload(payload, listed)
    except ProvisionError as e:
        raise Refusal(f"not pushed: {e}") from None
    check_key_issuers(payload["provider_keys"])
    print(f"hotkey             {payload['hotkey_ss58']}")
    # Each provider with its supply class: the label buyers see on its routes.
    for row in keys.provider_report(payload, listed):
        provider, slots = row["provider"], row["slots"]
        print(f"  {provider:<16} {listed[provider].cls:<13} {len(slots)} key(s), "
              f"slots {' '.join(slots)}")
        if "target" in row:
            # Public: the host the relay will dial and the values it was made of.
            print(f"  {'':<16} host {row['target']['host']}" + "".join(
                f", {k} {','.join(v) if isinstance(v, list) else v}"
                for k, v in sorted(row["target"].items()) if k != "host"))
    if not args.mock:
        print(f"approved entry     {base[:16]}...:{app[:16]}...")
        print(f"instance_id        {args.instance_id or '(ANY: --allow-any-instance)'}")
    if args.dry_run:
        print("dry run: nothing sent")
        return 0
    if not args.registry:
        raise Refusal("--registry is required for a push: the registry's terms are accepted "
                      "before any key goes into a relay")
    # 0. the terms, before the relay is contacted at all
    accept_terms(args.registry, payload["hotkey_ss58"], accept=args.accept_terms,
                 record_path=args.terms_record, timeout=args.timeout)

    record = provision(args.provision_address, args.relay, payload, approved_base=base,
                       app_identity=app, instance_id=args.instance_id, mock=args.mock,
                       tpm_intermediates=intermediates, timeout=args.timeout)
    with open(os.path.expanduser(args.out), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"provisioned        td_pubkey {record['td_pubkey'][:16]}... "
          f"tls_spki_sha256 {record['tls_spki_sha256'][:16]}...")
    print(f"worker record      {args.out} (public; next: scripts/inference_miner.py register)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
