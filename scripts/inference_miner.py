#!/usr/bin/env python3
"""Register an inference relay with the gateway's registry and offer models.

    python scripts/inference_miner.py terms    --registry https://<gateway>
    python scripts/inference_miner.py register --registry https://<gateway> \
        --worker-file relay-worker.json --node-secret-file ~/.fugal/relay-node.secret \
        --accept-terms <version> --wallet <coldkey name> --hotkey <hotkey name>
    python scripts/inference_miner.py offer    --registry https://<gateway> \
        --provider anthropic --model <model id> --discount-bp 1500 \
        --wallet <coldkey name> --hotkey <hotkey name>
    python scripts/inference_miner.py withdraw --registry https://<gateway> \
        --provider anthropic --model <model id> \
        --wallet <coldkey name> --hotkey <hotkey name>
    python scripts/inference_miner.py status   --registry https://<gateway> \
        --hotkey-ss58 <address>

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

TERMS. Registering accepts the registry's terms, so it is never done for you:
read them (`terms`), then pass the version you accept as --accept-terms. The
run refuses when that is not the version the registry currently publishes.
"""
from __future__ import annotations

import argparse
import json
import os
import re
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
    status, body = call("GET", base + TERMS_PATH, timeout=args.timeout)
    if status != 200:
        raise Refusal(f"could not read the registry's terms (HTTP {status})")
    current = terms_version(body)
    if args.accept_terms != current:
        raise Refusal(f"the registry's terms are version {current!r} and --accept-terms says "
                      f"{args.accept_terms!r}: read them (the `terms` command) and pass the "
                      "version you accept")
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
    hotkey = args.hotkey_ss58
    if not hotkey:
        hotkey = load_keypair(args.wallet, args.hotkey, args.wallet_path).ss58_address
    status, body = call("GET", _registry(args.registry) + MINERS_PATH + quote(hotkey, safe=""),
                        timeout=args.timeout)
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
    p.add_argument("--accept-terms", required=True, metavar="VERSION",
                   help="the terms version you have read and accept")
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
    p.add_argument("--hotkey-ss58", default="", help="address to look up (else the wallet's)")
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
