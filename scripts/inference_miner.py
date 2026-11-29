#!/usr/bin/env python3
"""Register an inference relay with the gateway's registry and offer models.

    python scripts/inference_miner.py terms    --registry https://<gateway>
    python scripts/inference_miner.py register --registry https://<gateway> \
        --worker-file relay-worker.json --node-secret-file ~/.fugal/relay-node.secret \
        --wallet <coldkey name> --hotkey <hotkey name>
    python scripts/inference_miner.py offer    --registry https://<gateway> \
        --provider anthropic --model <model id> --discount-bp 1500 \
        --wallet <coldkey name> --hotkey <hotkey name>
    python scripts/inference_miner.py withdraw --registry https://<gateway> \
        --provider anthropic --model <model id> \
        --wallet <coldkey name> --hotkey <hotkey name>
    python scripts/inference_miner.py status   --registry https://<gateway> \
        --wallet <coldkey name> --hotkey <hotkey name>
    python scripts/inference_miner.py status   --registry https://<gateway> \
        --hotkey-ss58 <address>                  # the public view of any hotkey

`register` sends a `worker_registration` document built from the public
record `scripts/inference_provision.py` wrote (the hotkey, the relay's
endpoint, its TD key, its TLS key hash and the slot ids of its keys) and the
node secret. `offer` sends an `offer` document: one model of one provider, at
a discount off the catalog price in basis points (1500 is 15%). `withdraw`
takes an offer back: a signed `offer_withdrawal` document sent with DELETE to
/registry/v1/offers/<provider>/<model>.

THE NODE SECRET is what the gateway presents to the relay to be served, so
the registry has to be given it: it travels inside the signed registration,
read from the same file the provisioning push read it from. It is never
printed, and because it is a secret a registration is refused over plain
http (--insecure-registry allows it, for a local rehearsal).

Each document is signed with the hotkey's sr25519 key over the canonical JSON
of the document without its `signature` field (sorted keys, no spaces), and
the signature is sent as hex. The hotkey is read from the local wallet
directory and never leaves this machine; nothing this script prints holds a
key or the node secret.

TERMS. The terms are accepted before any key is pushed into a relay, by
`scripts/inference_provision.py` (which shows them, asks, and records the
version you accepted in --terms-record). `register` sends that recorded
version, and refuses when there is none for the hotkey at this registry or
when the registry now publishes another version: accept the new one with
`scripts/inference_provision.py --terms-only` first. It is never done for you.

STATUS. The registry gives the detailed view of a hotkey (endpoints,
per-offer eligibility and reasons, attestation and probe failures) only to a
request signed by that hotkey: `status` signs one with the wallet's hotkey
(three headers: X-Fugal-Timestamp, X-Fugal-Nonce, X-Fugal-Signature over the
canonical JSON of a `miner_status_request`). With --hotkey-ss58 for another
address, or --public, the request is unsigned and the registry answers its
short public view: registered or not, active or not, and counts.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import stat
import sys
import time
import urllib.error
import urllib.request
from urllib.parse import quote, urlsplit

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

WORKERS_PATH = "/registry/v1/workers"
OFFERS_PATH = "/registry/v1/offers"
MINERS_PATH = "/registry/v1/miners/"
TERMS_PATH = "/registry/v1/terms"
# The signed status request (the gateway's registry, "Status").
STATUS_REQUEST_SCHEMA = "fugal.inference.miner_status_request/1"
# The local record scripts/inference_provision.py writes when the terms are
# accepted (one row per registry and hotkey).
TERMS_RECORD_SCHEMA = "fugal.inference.terms_acceptance/1"
DEFAULT_TERMS_RECORD = "~/.fugal/inference-terms.json"

# Field names a registry answer is not printed under. Public names that only
# contain the word (hotkey, td_pubkey, input_tokens) are left alone.
_SECRET_NAME = re.compile(
    r"secret|password|private|credential|authorization|bearer"
    r"|(?<!hot)(?<!pub)key(?!s?_?id)|token(?!s)", re.I)


class Refusal(RuntimeError):
    """Nothing was sent, or the registry said no. Never carries a secret."""


def signed(document: dict, keypair) -> dict:
    """`document` with its `signature`: the hotkey's sr25519 signature, hex,
    over the canonical JSON of every other field."""
    from fugal_subnet.inference.relay.contract import canonical_json

    body = {k: v for k, v in document.items() if k != "signature"}
    if getattr(keypair, "ss58_address", None) != body.get("hotkey"):
        raise Refusal("the wallet's hotkey is not the hotkey this document names")
    return {**body, "signature": bytes(keypair.sign(canonical_json(body))).hex()}


def worker_registration(record: dict, *, endpoint: str, terms_version: str, node_secret: str,
                        keypair, timestamp: int | None = None) -> dict:
    """The signed `worker_registration` document for a provisioned relay. It
    holds the node secret: send it, never show it."""
    from fugal_subnet.inference.relay import contract

    doc = signed({
        "schema": contract.SCHEMA_WORKER,
        "hotkey": record["hotkey"],
        "endpoint": endpoint.rstrip("/"),
        "td_pubkey": record["td_pubkey"],
        "tls_spki_sha256": record["tls_spki_sha256"],
        "node_secret": node_secret,
        "providers": record["providers"],
        "accepted_terms_version": terms_version,
        "timestamp": int(time.time()) if timestamp is None else int(timestamp),
    }, keypair)
    _validate(doc, "worker_registration")
    return doc


def offer(*, hotkey: str, provider: str, model: str, discount_bp: int, keypair,
          timestamp: int | None = None) -> dict:
    """The signed `offer` document: one model of one provider at a discount."""
    from fugal_subnet.inference.relay import contract

    doc = signed({
        "schema": contract.SCHEMA_OFFER,
        "hotkey": hotkey,
        "provider": provider,
        "model": model,
        "discount_bp": discount_bp,
        "timestamp": int(time.time()) if timestamp is None else int(timestamp),
    }, keypair)
    _validate(doc, "offer")
    return doc


def offer_withdrawal(*, hotkey: str, provider: str, model: str, keypair,
                     timestamp: int | None = None) -> dict:
    """The signed `offer_withdrawal` document: one offer taken back."""
    from fugal_subnet.inference.relay import contract

    doc = signed({
        "schema": contract.SCHEMA_OFFER_WITHDRAWAL,
        "hotkey": hotkey,
        "provider": provider,
        "model": model,
        "timestamp": int(time.time()) if timestamp is None else int(timestamp),
    }, keypair)
    _validate(doc, "offer_withdrawal")
    return doc


def status_headers(hotkey: str, keypair, *, timestamp: int | None = None,
                   nonce: str | None = None) -> dict:
    """The three headers of a signed status request: the hotkey's sr25519
    signature, hex, over the canonical JSON of
    {"schema", "hotkey", "nonce", "timestamp"}, with a fresh random nonce."""
    from fugal_subnet.inference.relay.contract import canonical_json

    if getattr(keypair, "ss58_address", None) != hotkey:
        raise Refusal("the wallet's hotkey is not the hotkey whose status is asked for")
    ts = int(time.time()) if timestamp is None else int(timestamp)
    nonce = secrets.token_hex(32) if nonce is None else nonce
    body = {"schema": STATUS_REQUEST_SCHEMA, "hotkey": hotkey, "nonce": nonce, "timestamp": ts}
    return {"X-Fugal-Timestamp": str(ts), "X-Fugal-Nonce": nonce,
            "X-Fugal-Signature": bytes(keypair.sign(canonical_json(body))).hex()}


def status_summary(body) -> list[str]:
    """A few readable lines for either view the registry answers: the public
    one (unsigned) or the detailed one (signed by the hotkey)."""
    if not isinstance(body, dict):
        return []
    lines = []
    workers, offers = body.get("workers"), body.get("offers")
    if body.get("view") == "public":
        w = workers if isinstance(workers, dict) else {}
        o = offers if isinstance(offers, dict) else {}
        lines.append("view               public (sign with the hotkey for the detailed view)")
        lines.append(f"registered         {body.get('registered')}   active {body.get('active')}")
        lines.append(f"workers            {w.get('active')} active of {w.get('total')}")
        lines.append(f"offers             {o.get('eligible')} eligible of {o.get('total')}")
        return lines
    if body.get("view") == "detailed":
        terms = body.get("terms") if isinstance(body.get("terms"), dict) else {}
        lines.append("view               detailed (signed by the hotkey)")
        lines.append(f"terms              accepted {terms.get('accepted_version')}, current "
                     f"{terms.get('current_version')}"
                     + ("" if terms.get("current", True) else
                        "  <- not current: accept them again and register again"))
        if body.get("suspended_by_operator"):
            lines.append("suspended          by the operator")
        for w in workers if isinstance(workers, list) else []:
            if isinstance(w, dict):
                reason = f" ({w.get('reason')})" if w.get("reason") else ""
                lines.append(f"worker             {w.get('worker_id')} {w.get('state')}{reason}")
                for part in ("attestation", "health"):
                    v = w.get(part)
                    if isinstance(v, dict):
                        why = f" ({v.get('reason')})" if v.get("reason") else ""
                        lines.append(f"  {part:<17}{v.get('state')}{why}")
                # A provider's own check is where a refused key shows: the worker
                # can pass its health checks while every call to the provider fails.
                providers = w.get("providers")
                for p in providers if isinstance(providers, list) else []:
                    if isinstance(p, dict):
                        state = p.get("state") or "checking (no verdict yet)"
                        lines.append(f"  provider         {p.get('provider')} {state}"
                                     + PROVIDER_STATE_HINTS.get(state, ""))
        for o in offers if isinstance(offers, list) else []:
            if isinstance(o, dict):
                reason = f" ({o.get('reason')})" if o.get("reason") else ""
                lines.append(f"offer              {o.get('provider')} {o.get('model')} "
                             f"eligible {o.get('eligible')}{reason}"
                             + offer_hint(o, workers))
    return lines


# The registry calls an offer `provider_check_failing` whenever its provider has
# not yet passed three capability checks in a row, which includes a new worker
# whose checks are all passing so far. Say which of the two it is.
STILL_PROVING = ("  <- not a failure: the provider checks are still in progress; with the "
                 "gateway's default settings a new worker's offers become eligible about "
                 "20 minutes after it registers (three checks, ten minutes apart)")


def offer_hint(offer: dict, workers) -> str:
    if offer.get("reason") != "provider_check_failing":
        return ""
    states = [p.get("state") for w in (workers if isinstance(workers, list) else [])
              if isinstance(w, dict) and w.get("state") == "active"
              for p in (w.get("providers") if isinstance(w.get("providers"), list) else [])
              if isinstance(p, dict) and p.get("provider") == offer.get("provider")]
    if states and all(s in ("probation", None, "") for s in states):
        return STILL_PROVING
    return "  <- see this provider's check above"


# Plain words for the provider check states a miner can act on. The registry's
# worker hint describes the worker as a whole; these say what the provider
# check found. States not listed are printed as they are.
PROVIDER_STATE_HINTS = {
    "provider_key_rejected": "  <- the provider refused your key (HTTP 401): push a "
                             "working key to a new relay, then register again",
    "node_key_rejected": "  <- the relay refused the gateway's node key: register "
                         "again with the node secret you provisioned with",
    "slot_mismatch": "  <- the relay does not hold this slot: provision and register again",
    "provider_missing": "  <- the relay holds no key for this provider",
    "saturated": "  <- the provider is rate limiting this key (HTTP 429)",
    "model_mismatch": "  <- the provider answered with another model than the one offered",
    "probation": "  (passing so far; it serves after three checks in a row)",
}


def terms_record(path: str, registry: str, hotkey: str) -> dict | None:
    """The acceptance scripts/inference_provision.py recorded for this hotkey
    at this registry, or None."""
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError):
        raise Refusal(f"the terms record at {path} is unreadable") from None
    if not isinstance(doc, dict) or doc.get("schema") != TERMS_RECORD_SCHEMA:
        raise Refusal(f"the terms record at {path} is not one inference_provision.py wrote")
    for row in doc.get("acceptances") or []:
        if isinstance(row, dict) and row.get("registry") == registry \
                and row.get("hotkey") == hotkey and isinstance(row.get("version"), str):
            return row
    return None


def withdrawal_path(provider: str, model: str) -> str:
    """Where a withdrawal is sent. A model id may hold "/", and keeps it."""
    return f"{OFFERS_PATH}/{quote(provider, safe='')}/{quote(model, safe='/')}"


def _validate(doc: dict, schema: str) -> None:
    from fugal_subnet.inference.relay import contract

    try:
        contract.validate(doc, contract.load_schema(schema))
    except ValueError as e:
        raise Refusal(f"not sent: the {schema} document is malformed: {e}") from None


def _registry(base: str) -> str:
    url = urlsplit(base)
    if url.scheme not in ("http", "https") or not url.netloc:
        raise Refusal("--registry must be an http(s) URL")
    return base.rstrip("/")


def call(method: str, url: str, document: dict | None = None, *, headers: dict | None = None,
         timeout: int = 30) -> tuple[int, object]:
    """(HTTP status, parsed JSON body or None). A refusal by the registry is a
    status, not an exception; only an unreachable registry raises."""
    data = None if document is None else json.dumps(document).encode()
    send = {"Accept": "application/json", **(headers or {})}
    if data is not None:
        send["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=send, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, raw = r.status, r.read(4 * 1024 * 1024)
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read(4 * 1024 * 1024)
    except (urllib.error.URLError, OSError) as e:
        raise Refusal(f"could not reach the registry: {type(e).__name__}") from None
    try:
        return status, json.loads(raw) if raw else None
    except ValueError:
        return status, None


def redacted(value):
    """`value` with every field whose name suggests a secret blanked, so a
    registry's answer can be printed whatever it holds."""
    if isinstance(value, dict):
        return {k: "(not shown)" if _SECRET_NAME.search(str(k)) else redacted(v)
                for k, v in value.items()}
    if isinstance(value, list):
        return [redacted(v) for v in value]
    return value


def terms_version(body) -> str:
    """The version string of the registry's terms document."""
    if isinstance(body, dict):
        for name in ("version", "terms_version"):
            if isinstance(body.get(name), str) and body[name]:
                return body[name]
    raise Refusal("the registry's terms document names no version")


def load_keypair(wallet: str, hotkey: str, wallet_path: str = ""):
    """The hotkey's signing keypair from the local wallet directory."""
    from bittensor_wallet import Wallet

    try:
        return Wallet(name=wallet, hotkey=hotkey,
                      path=wallet_path or "~/.bittensor/wallets").hotkey
    except Exception as e:  # noqa: BLE001 - the class only: the text may quote the keyfile
        raise Refusal(f"could not load hotkey {wallet}/{hotkey}: {type(e).__name__}") from None


def _node_secret(path: str) -> str:
    path = os.path.expanduser(path)
    try:
        mode = stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        raise Refusal(f"node secret file not found at {path}") from None
    if mode & 0o077:
        raise Refusal(f"node secret file at {path} is readable by group/other; chmod 600 it")
    with open(path, encoding="ascii") as f:
        return f.read().strip()


def _report(what: str, status: int, body, never_show: tuple[str, ...] = ()) -> int:
    print(f"{what}: HTTP {status}")
    if body is not None:
        text = json.dumps(redacted(body), indent=2, sort_keys=True)
        for secret in never_show:           # whatever field a registry echoes it in
            if secret:
                text = text.replace(secret, "(not shown)")
        print(text)
    return 0 if 200 <= status < 300 else 1


def cmd_terms(args) -> int:
    status, body = call("GET", _registry(args.registry) + TERMS_PATH, timeout=args.timeout)
    return _report("terms", status, body)


def cmd_register(args) -> int:
    base = _registry(args.registry)
    with open(os.path.expanduser(args.worker_file), encoding="utf-8") as f:
        record = json.load(f)
    endpoint = args.endpoint or record.get("relay", "")
    accept_first = ("accept them with scripts/inference_provision.py --terms-only --registry "
                    f"{base} --hotkey-ss58 {record.get('hotkey', '<address>')}")
    accepted = terms_record(args.terms_record, base, record.get("hotkey", ""))
    if accepted is None:
        raise Refusal(f"no terms acceptance is recorded for this hotkey at {base} "
                      f"({args.terms_record}): the terms are accepted before keys are pushed; "
                      + accept_first)
    status, body = call("GET", base + TERMS_PATH, timeout=args.timeout)
    if status != 200:
        raise Refusal(f"could not read the registry's terms (HTTP {status})")
    current = terms_version(body)
    if accepted["version"] != current:
        raise Refusal(f"the registry's terms are now version {current!r} and you accepted "
                      f"{accepted['version']!r}: read the new version and " + accept_first)
    if not base.startswith("https://") and not args.insecure_registry:
        raise Refusal("a registration carries the node secret and is refused over plain http "
                      "(--insecure-registry allows it, for a local rehearsal)")
    keypair = load_keypair(args.wallet, args.hotkey, args.wallet_path)
    doc = worker_registration(record, endpoint=endpoint, terms_version=current,
                              node_secret=_node_secret(args.node_secret_file), keypair=keypair)
    print(f"registering        {doc['hotkey']} at {doc['endpoint']}")
    for row in doc["providers"]:
        print(f"  {row['provider']:<16} slots {' '.join(row['slots'])}")
    status, body = call("POST", base + WORKERS_PATH, doc, timeout=args.timeout)
    return _report("register", status, body, never_show=(doc["node_secret"],))


def cmd_offer(args) -> int:
    base = _registry(args.registry)
    keypair = load_keypair(args.wallet, args.hotkey, args.wallet_path)
    doc = offer(hotkey=keypair.ss58_address, provider=args.provider, model=args.model,
                discount_bp=args.discount_bp, keypair=keypair)
    print(f"offering           {doc['provider']} {doc['model']} at {doc['discount_bp']} bp off, "
          f"as {doc['hotkey']}")
    status, body = call("POST", base + OFFERS_PATH, doc, timeout=args.timeout)
    return _report("offer", status, body)


def cmd_withdraw(args) -> int:
    base = _registry(args.registry)
    keypair = load_keypair(args.wallet, args.hotkey, args.wallet_path)
    doc = offer_withdrawal(hotkey=keypair.ss58_address, provider=args.provider,
                           model=args.model, keypair=keypair)
    print(f"withdrawing        {doc['provider']} {doc['model']}, as {doc['hotkey']}")
    status, body = call("DELETE", base + withdrawal_path(args.provider, args.model), doc,
                        timeout=args.timeout)
    return _report("withdraw", status, body)


def cmd_status(args) -> int:
    headers = None
    if args.hotkey_ss58:
        hotkey = args.hotkey_ss58                      # anyone's: the public view
    else:
        keypair = load_keypair(args.wallet, args.hotkey, args.wallet_path)
        hotkey = keypair.ss58_address
        if not args.public:
            headers = status_headers(hotkey, keypair)
    status, body = call("GET", _registry(args.registry) + MINERS_PATH + quote(hotkey, safe=""),
                        headers=headers, timeout=args.timeout)
    for line in status_summary(body) if 200 <= status < 300 else []:
        print(line)
    if status == 401 and headers:
        print("the registry refused the signature: is the wallet's hotkey this one, and is "
              "this machine's clock right (the timestamp must be within minutes)?")
    return _report("status", status, body)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p, wallet: bool) -> None:
        p.add_argument("--registry", required=True, help="the gateway's base URL")
        p.add_argument("--timeout", type=int, default=30)
        if wallet:
            p.add_argument("--wallet", default="default", help="wallet (coldkey) name")
            p.add_argument("--hotkey", default="default", help="hotkey name")
            p.add_argument("--wallet-path", default="", help="Bittensor wallet root")

    p = sub.add_parser("terms", help="print the registry's current terms")
    common(p, wallet=False)
    p.set_defaults(run=cmd_terms)

    p = sub.add_parser("register", help="register a provisioned relay")
    common(p, wallet=True)
    p.add_argument("--worker-file", required=True,
                   help="the public record scripts/inference_provision.py wrote")
    p.add_argument("--endpoint", default="",
                   help="https://<host>:<port> the gateway reaches the relay at "
                        "(default: the address it was provisioned at)")
    p.add_argument("--terms-record", default=DEFAULT_TERMS_RECORD,
                   help="where scripts/inference_provision.py recorded the terms you accepted")
    p.add_argument("--node-secret-file", required=True,
                   help="the 0600 file the provisioning push read the node secret from")
    p.add_argument("--insecure-registry", action="store_true",
                   help="allow sending the node secret over plain http (local rehearsals only)")
    p.set_defaults(run=cmd_register)

    p = sub.add_parser("offer", help="offer one model of one provider")
    common(p, wallet=True)
    p.add_argument("--provider", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--discount-bp", required=True, type=int,
                   help="discount off the catalog price in basis points, 0 to 9990")
    p.set_defaults(run=cmd_offer)

    p = sub.add_parser("withdraw", help="take back one offer")
    common(p, wallet=True)
    p.add_argument("--provider", required=True)
    p.add_argument("--model", required=True)
    p.set_defaults(run=cmd_withdraw)

    p = sub.add_parser("status", help="what the registry holds for a hotkey")
    common(p, wallet=True)
    p.add_argument("--hotkey-ss58", default="",
                   help="another address to look up: unsigned, the public view only")
    p.add_argument("--public", action="store_true",
                   help="send the wallet hotkey's request unsigned (the public view)")
    p.set_defaults(run=cmd_status)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except Refusal as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
