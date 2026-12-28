#!/usr/bin/env python3
"""Provision a running TD miner over the attested channel — the operator side.

    python scripts/provision_td.py --inspect --address http://<td-ip>:8092

    python scripts/provision_td.py --address http://<td-ip>:8092 \
        --approved <base_measurement>:<compose_hash> --instance-id <hex> \
        --head data/my_head.npz \
        --wallet <miner wallet> --hotkey <its hotkey> \
        --api-key-file ~/.fugal/openrouter.key

`--inspect` asks the TD for a fresh quote over a nonce and prints what it IS —
base measurement, compose hash, instance id, every event in its RTMR3 log — and
pushes nothing. It is how the operator learns the instance id to pin, and it is
safe to run against anything: a quote is Intel-signed public evidence, not a
secret.

The push refuses before sending unless the TD's quote is over OUR nonce, its
base measurement is the approved one, its event log replays to the signed
RTMR3, and the log names the approved compose hash and the instance WE created
(`fugal_subnet.tee.provision.push`, in that order). Only then do the head, the
hotkey keyfile, coldkeypub and the API key cross.

PROTOCOL V4 OPTIONS. A miner's own v4 options travel the same way, each only
when given (a push without them is exactly the push before protocol v4):

    --v4-proposal '{"model": ..., "reasoning": [...], "provider_order": [...],
                    "quantization": ...}'      (or @file holding that JSON)
    --v4-challenge 1000                        [PAID: 0, 500 or 1000 questions an epoch]
    --v4-challenge-usd 5000                    the TD's dollar budget for one challenge

Each is checked here before anything is sent, and again by the TD, which
refuses the whole push when one does not pass (fugal_subnet/tee/v4_options.py).
A proposal is not checked against a signed lab and host list here or in the
TD: the miner serves the document and commits its hash on chain, and the
root admits it only under a list in force that allows it; nothing in the TD
is called or spent for it. This script prints, as a note,
whether the list this checkout ships allows it.
A TD running an image from before protocol v4 refuses a push that carries
any of them, as an unknown field; leave them out for such an image.

PROTOCOL V6 FIELDS. Each only when given; an image before v6 refuses them:

    --fugal-api-key-file ~/.fugal/gateway.key  the miner's Fugal gateway key (0600 file):
                                               exam calls go to the gateway first and to
                                               OpenRouter on any non-2xx or timeout
    --v6-train-py train.py                     the script the TD trains the seat head with
                                               (<= 16,384 bytes, <= 4,096 after zlib -9)
    --v6-init-head-sha256 <hex>                train from this published winner head
    --v6-day0 '{"entries": [...], "count": n}' day-0 labels: entries and a count only
                                               (or @file); the TD draws the questions
    --v6-propose <model>@<effort>              a model entry the TD proposes (its second
                                               commitment field, beside its head)

With --v6-train-py, --head may be left out: under v6 the TD trains the head itself.

SECRETS NEVER APPEAR ON THE COMMAND LINE. The API key is read from a file (mode
0600, or the run refuses), the wallet from the bittensor wallet directory, and
nothing this script prints contains either — field names and byte counts only.
An encrypted hotkey is refused: the TD cannot answer a password prompt, and a
miner that hangs at "Enter your password" inside a TD looks exactly like a
healthy miner that has not been provisioned yet.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import stat
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _read_private(path: str, what: str) -> bytes:
    path = os.path.expanduser(path)
    try:
        st = os.stat(path)
    except FileNotFoundError:
        raise SystemExit(f"{what} not found at {path}") from None
    if stat.S_IMODE(st.st_mode) & 0o077:
        raise SystemExit(
            f"{what} at {path} is readable by group/other "
            f"(mode {oct(stat.S_IMODE(st.st_mode))}); chmod 600 it first"
        )
    with open(path, "rb") as f:
        return f.read()


def _hotkey_files(wallet_root: str, wallet: str, hotkey: str) -> tuple[bytes, bytes, str]:
    root = os.path.expanduser(wallet_root or "~/.bittensor/wallets")
    hot_path = os.path.join(root, wallet, "hotkeys", hotkey)
    pub_path = os.path.join(root, wallet, "coldkeypub.txt")
    hot = _read_private(hot_path, "hotkey keyfile")
    if hot.startswith(b"$"):
        raise SystemExit(
            f"hotkey {wallet}/{hotkey} is encrypted; the TD cannot prompt for a "
            "password. Use an unencrypted hotkey (hotkeys are routinely stored "
            "plaintext; the coldkey is what must stay encrypted and off every host)."
        )
    try:
        ss58 = json.loads(hot)["ss58Address"]
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"hotkey keyfile is not a bittensor keyfile JSON: {type(e).__name__}") from e
    if not os.path.exists(pub_path):
        raise SystemExit(f"{pub_path} missing — the SDK needs coldkeypub.txt to serve an axon")
    with open(pub_path, "rb") as f:
        pub = f.read()
    return hot, pub, ss58


def head_protocols(head_bytes: bytes) -> list[int]:
    """The protocol versions whose benchmark this head can enter, by the harness's
    own check (routing_protocol.benchmark_costs_for). Empty means every validator
    refuses it.

    Loading the .npz is not enough: a legacy W/b/models head loads and is then
    refused by every validator ("legacy preference heads cannot enter the
    success benchmark"), after the operator has paid for a TD that earns
    nothing.
    """
    from fugal_subnet.head_eval import load_head_from_npz
    from fugal_subnet.routing_protocol import benchmark_costs_for

    ok = []
    try:
        head = load_head_from_npz(head_bytes)
    except ValueError:
        head = None        # not a head any v1-v3 validator loads (e.g. no success contract)
    for version in (1, 2, 3) if head is not None else ():
        try:
            # v3: menu B accepts a head built for either v3 menu.
            benchmark_costs_for(head, version, menu="b" if version == 3 else None)
        except Exception:  # noqa: BLE001 - any refusal means "not this protocol"
            continue
        ok.append(version)
    # Protocol v4: the check the miner itself makes at start in its TD
    # (head_eval.v4_head_verdict against the pinned seed menu): a v4 head
    # with a row for an entry on it.
    try:
        from fugal_subnet import menu_state
        from fugal_subnet.head_eval import v4_head_verdict

        if v4_head_verdict(head_bytes, menu_state.load_seed()) is None:
            ok.append(4)
    except Exception:  # noqa: BLE001 - any refusal means "not this protocol"
        pass
    # Protocol v5 (v5.1.1+ format-2 hidden-layer heads up to v5.3's 128-unit
    # limit, or linear heads keyed only to the v5.2 reseed): checked when the
    # head did not already pass the v4 seed check.
    if 4 not in ok:
        try:
            from fugal_subnet import head_v2, menu_state
            from fugal_subnet.head_eval import v4_head_verdict

            if v4_head_verdict(head_bytes, menu_state.reseed_state(1),
                               v2_rules=True, hidden_max=head_v2.HIDDEN_MAX_V5_3) is None:
                ok.append(5)
        except Exception:  # noqa: BLE001 - any refusal means "not this protocol"
            pass
    return ok


def v4_option_fields(proposal: str | None, challenge: str | None,
                     challenge_usd: str | None = None) -> dict:
    """The provisioning fields of the operator's v4 options given on the
    command line (tee/v4_options.FIELDS), each only when given: a push
    without them carries exactly the fields it carried before protocol v4.
    A proposal given as `@path` is read from that file."""
    out = {}
    if proposal:
        if proposal.startswith("@"):
            with open(os.path.expanduser(proposal[1:]), encoding="ascii") as f:
                proposal = f.read().strip()
        out["v4_proposal"] = proposal
    if challenge:
        out["v4_challenge"] = challenge
    if challenge_usd:
        out["v4_challenge_usd"] = challenge_usd
    return out


def v6_fields(train_py: str | None, init_head_sha256: str | None, day0: str | None,
              propose: str | None = None) -> dict:
    """The provisioning fields of the operator's v6 choices given on the command line
    (tee/v6_options.FIELDS, the gateway key aside), each only when given. A day-0 request
    given as `@path` is read from that file."""
    out = {}
    if propose:
        out["v6_propose"] = propose.strip()
    if train_py:
        with open(os.path.expanduser(train_py), "rb") as f:
            out["v6_train_py_b64"] = base64.b64encode(f.read()).decode()
    if init_head_sha256:
        out["v6_init_head_sha256"] = init_head_sha256.strip()
    if day0:
        if day0.startswith("@"):
            with open(os.path.expanduser(day0[1:]), encoding="utf-8") as f:
                day0 = f.read().strip()
        out["v6_day0"] = day0
    return out


def _proposal_list_note(text: str) -> str:
    """A note on whether the signed lab and host list this checkout ships
    allows the proposal (tee/v4_options.listed_refusal). Never a refusal: the
    TD decides at each filing, under the list in force then."""
    from fugal_subnet import menu_rules as mr
    from fugal_subnet.tee import v4_options

    spec = v4_options.parse_proposal(text)
    try:
        labs = mr.shipped_list(mr.KIND_MENU_ALLOWLIST)
    except (FileNotFoundError, mr.ListRefused, RuntimeError, ValueError):
        return ("note: this checkout ships no signed lab and host list; the root admits the "
                "proposal only under a list in force that allows it")
    why = v4_options.listed_refusal(spec, labs)
    if why is None:
        return f"note: the shipped list serial {labs.serial} allows it"
    return (f"note: the shipped list serial {labs.serial} does not allow it ({why}); the root "
            "admits it only under a list in force that allows it")


def _read_intermediates(paths) -> list[bytes]:
    """--tpm-intermediate files as DER. Nothing here is trusted: a certificate
    that does not chain to the pinned Google root changes no verdict."""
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
            raise SystemExit(f"--tpm-intermediate {path} is not a certificate (DER or PEM)") from None
        out.append(cert.public_bytes(serialization.Encoding.DER))
    return out


def inspect(address: str, timeout: int, tpm_intermediates=None) -> int:
    import urllib.request

    from fugal_subnet.scale import ScaleError, decode_dstack_attestation
    from fugal_subnet.tee.attestation import (
        measurement_id,
        parse_quote,
        replay_event_log,
    )
    from fugal_subnet.tee.provision import new_nonce, operator_tpm_chain
    from fugal_subnet.tee.tpm import certificate_subject
    from fugal_subnet.tee.verify import unwrap_attestation

    nonce = new_nonce()
    req = urllib.request.Request(
        f"{address.rstrip('/')}/provision/attest",
        data=json.dumps({"nonce": nonce}).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        answer = json.loads(r.read())
    blob = bytes.fromhex(answer["attestation"])
    pubkey = bytes.fromhex(answer.get("pubkey", ""))
    # The Google intermediates for this TD's key, as its proofs will carry
    # them: vendored, or from the certificate's own issuer address (Google's
    # CA addresses only), or the operator's files.
    chain = list(tpm_intermediates or []) or operator_tpm_chain(blob)
    quote_bytes, event_log = unwrap_attestation(blob, extra_certs=chain)
    quote = parse_quote(quote_bytes)
    print(f"attestation        {len(blob)} bytes, quote {len(quote_bytes)} bytes")
    try:
        subject = certificate_subject(decode_dstack_attestation(blob)["tpm"]["ak_cert"])
        print(f"tpm half           {subject}: chains to the pinned Google root "
              f"through {len(chain)} intermediate certificate(s)")
    except (ScaleError, KeyError, TypeError, ValueError):
        print("tpm half           (none) — a bare quote")
    if len(pubkey) == 32:
        from fugal_subnet.tee.provision import report_data_for
        bound = quote.report_data == report_data_for(nonce, pubkey).hex()
        print(f"sealed channel     TD offers X25519 key {pubkey.hex()[:16]}…; "
              f"quote covers nonce||sha256(key): {bound}")
    else:
        # A receiver from before the seal: it would accept plaintext. Say so,
        # because `push` will refuse it and the operator should know why.
        print("sealed channel     NO — receiver returned no key; push() will refuse it")
        padded = bytes.fromhex(nonce).ljust(64, b"\0").hex()
        print(f"nonce honoured     {quote.report_data == padded}")
    print(f"base_measurement   {measurement_id(quote)}")
    print(f"mrtd/rtmr0-3       {quote.mrtd[:16]}… {quote.rtmr0[:16]}… "
          f"{quote.rtmr1[:16]}… {quote.rtmr2[:16]}… {quote.rtmr3[:16]}…")
    if not event_log:
        print("event log          (none) — a bare quote; no compose hash to pin")
        return 0
    replayed, events = replay_event_log(event_log)
    print(f"log replays RTMR3  {replayed == quote.rtmr3}")
    for name, payload in events.items():
        shown = payload.hex() if len(payload) <= 64 else payload[:48].hex() + "…"
        print(f"  event {name:<20} {shown}")
    print(f"compose_hash       {events.get('compose-hash', b'').hex() or '(none)'}")
    print(f"instance_id        {events.get('instance-id', b'').hex() or '(none)'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--address", required=True, help="http://<td-ip>:8092")
    ap.add_argument("--inspect", action="store_true",
                    help="Print what the TD attests to and push nothing")
    ap.add_argument("--approved", default="",
                    help="<base_measurement>:<compose_hash> the TD must prove")
    ap.add_argument("--instance-id", default="",
                    help="The instance-id WE created (from --inspect or dstack-cloud)")
    ap.add_argument("--allow-any-instance", action="store_true",
                    help="Skip the instance-id check (a correctly imaged TD someone "
                         "else booted could then be handed the key — say so deliberately)")
    ap.add_argument("--head", help="Path to the .npz head to push")
    ap.add_argument("--wallet", help="Wallet (coldkey) name whose hotkey to push")
    ap.add_argument("--hotkey", default="default")
    ap.add_argument("--wallet-path", default="", help="Bittensor wallet root")
    ap.add_argument("--api-key-file", help="0600 file holding the OpenRouter key")
    ap.add_argument("--no-api-key", action="store_true",
                    help="Push without an API key (stub-upstream rehearsals only)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Validate everything locally and print field names; contact nothing")
    ap.add_argument("--session-file", default="",
                    help="Where to save the session key after a push (0600), and where "
                         "--logs reads it from. Default ~/.fugal/<wallet>-<hotkey>.session")
    ap.add_argument("--logs", action="store_true",
                    help="Pull the TD's recent log lines as the operator who provisioned "
                         "it (needs the session file); pushes nothing")
    ap.add_argument("--since", type=int, default=0, help="--logs: only lines after this sequence number")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--v4-proposal", default=None, metavar="JSON|@FILE",
                    help="Protocol v4: the menu entry this miner proposes on chain, as the "
                         "miner's --v4-proposal takes it (or @file holding it). Sent only when "
                         "given")
    ap.add_argument("--v4-challenge", default=None, choices=("0", "500", "1000"),
                    help="Protocol v4: the challenge the TD answers each epoch, 0 (none), 500 "
                         "or 1000 questions [PAID]. Sent only when given (the TD's default "
                         "is 0)")
    ap.add_argument("--v4-challenge-usd", default=None, metavar="DOLLARS",
                    help="Protocol v4: the TD's dollar ceiling on one challenge's realised "
                         "spend, whole dollars 1 to 50000 (the TD's default is 100): no "
                         "challenge whose estimate exceeds it, no challenge call once realised "
                         "spend plus calls in flight reach it. Sent only when given")
    ap.add_argument("--fugal-api-key-file", default=None, metavar="FILE",
                    help="Protocol v6: 0600 file holding the miner's Fugal gateway key (exam "
                         "calls go gateway-first, OpenRouter on failure). Sent only when given")
    ap.add_argument("--v6-train-py", default=None, metavar="FILE",
                    help="Protocol v6: the train.py the TD trains the seat head with "
                         "(<= 16,384 bytes and <= 4,096 after zlib level 9)")
    ap.add_argument("--v6-init-head-sha256", default=None, metavar="HEX",
                    help="Protocol v6: sha256 of the published winner head to train from")
    ap.add_argument("--v6-day0", default=None, metavar="JSON|@FILE",
                    help='Protocol v6: day-0 labels, {"entries": [up to 4], "count": <= 2000}')
    ap.add_argument("--v6-propose", default=None, metavar="MODEL@EFFORT",
                    help="Protocol v6: a model entry the TD proposes in its second commitment "
                         "field (propose:<model>@<effort>) beside its head")
    ap.add_argument("--tpm-intermediate", action="append", default=[], metavar="FILE",
                    help="Google's intermediate certificate for the TD's attestation key "
                         "(DER or PEM; repeatable). Not needed normally: it is taken from "
                         "the vendored set or fetched from Google's CA address named in the "
                         "TD's certificate. Use it to verify a TD with no fetch at all")
    args = ap.parse_args()

    from fugal_subnet.logging_setup import configure_logging
    configure_logging("INFO")

    intermediates = _read_intermediates(args.tpm_intermediate)

    if args.inspect:
        return inspect(args.address, args.timeout, intermediates)

    def session_path() -> str:
        if args.session_file:
            return os.path.expanduser(args.session_file)
        if not args.wallet:
            raise SystemExit("--session-file or --wallet/--hotkey is needed to locate the session key")
        return os.path.expanduser(f"~/.fugal/{args.wallet}-{args.hotkey}.session")

    if args.logs:
        from fugal_subnet.tee.provision import pull_logs

        key = _read_private(session_path(), "session key file")
        if len(key) != 32:
            raise SystemExit("session key file must hold exactly 32 bytes")
        seq, lines = pull_logs(args.address, key, since=args.since, timeout=args.timeout)
        for line in lines:
            print(line)
        print(f"-- {len(lines)} line(s); next --since {seq}", file=sys.stderr)
        return 0

    v6_push = bool(args.v6_train_py)
    missing = [n for n, v in (("--approved", args.approved),
                              ("--head", args.head or v6_push),
                              ("--wallet", args.wallet)) if not v]
    if missing:
        raise SystemExit(f"required for a push: {', '.join(missing)}")
    if not args.instance_id and not args.allow_any_instance:
        raise SystemExit("--instance-id is required (get it from --inspect), or pass "
                         "--allow-any-instance and mean it")
    base, sep, app = args.approved.partition(":")
    if not sep or not app or len(app) != 64:
        raise SystemExit("--approved must be <base_measurement>:<compose_hash> with a "
                         "64-hex compose hash; a bare base would push to ANY app on the image")

    from fugal_subnet.tee.provision import ProvisionError, push, validate_payload

    head, protocols = b"", []
    if args.head:
        with open(args.head, "rb") as f:
            head = f.read()
        protocols = head_protocols(head)  # refuse to push a head every validator would reject
        if not protocols:
            raise SystemExit(f"{args.head} cannot enter the benchmark under protocol v1-v5 "
                             "(a legacy head, or one built against another manifest or "
                             "menu); every validator would refuse it. Rebuild it with "
                             "scripts/train_head.py.")

    hot, pub, ss58 = _hotkey_files(args.wallet_path, args.wallet, args.hotkey)

    payload = {
        "hotkey_ss58": ss58,
        "hotkey_keyfile_b64": base64.b64encode(hot).decode(),
        "coldkeypub_b64": base64.b64encode(pub).decode(),
    }
    if head:
        payload["head_b64"] = base64.b64encode(head).decode()
    if not args.no_api_key:
        if not args.api_key_file:
            raise SystemExit("--api-key-file is required (or --no-api-key)")
        key = _read_private(args.api_key_file, "API key file").decode().strip()
        if not key:
            raise SystemExit("API key file is empty")
        payload["openrouter_api_key"] = key
    payload.update(v4_option_fields(args.v4_proposal, args.v4_challenge,
                                    args.v4_challenge_usd))
    if args.fugal_api_key_file:
        gkey = _read_private(args.fugal_api_key_file, "Fugal gateway key file").decode().strip()
        if not gkey:
            raise SystemExit("Fugal gateway key file is empty")
        payload["fugal_api_key"] = gkey
    payload.update(v6_fields(args.v6_train_py, args.v6_init_head_sha256, args.v6_day0,
                             args.v6_propose))
    try:
        validate_payload(payload)
    except ProvisionError as e:
        raise SystemExit(f"not pushed: {e}") from None

    if head:
        print(f"head               {len(head)} bytes sha256={hashlib.sha256(head).hexdigest()} "
              f"(valid for protocol {', '.join(f'v{v}' for v in protocols)})")
    if "v6_train_py_b64" in payload:
        src = base64.b64decode(payload["v6_train_py_b64"])
        print(f"v6 train.py        {len(src)} bytes sha256={hashlib.sha256(src).hexdigest()}")
    for field in ("v6_init_head_sha256", "v6_day0", "v6_propose"):
        # The operator's own v6 choices, not secrets. The gateway key is never printed.
        if field in payload:
            print(f"  {field:<18} {payload[field]}")
    print(f"hotkey             {args.wallet}/{args.hotkey} = {ss58}")
    print(f"approved entry     {base[:16]}…:{app[:16]}…")
    print(f"instance_id        {args.instance_id or '(ANY — --allow-any-instance)'}")
    print(f"fields             {sorted(payload)}")
    for field in sorted(f for f in payload if f.startswith("v4_")):
        # The v4 options are the operator's own settings, not secrets.
        print(f"  {field:<18} {payload[field]}")
    if "v4_proposal" in payload:
        print(f"  {'':<18} {_proposal_list_note(payload['v4_proposal'])}")
    if args.dry_run:
        print("dry run: nothing sent")
        return 0

    session_key = push(
        args.address, payload,
        approved_measurements={base},
        expected_app_identity=app,
        expected_instance_id=args.instance_id,
        timeout=args.timeout,
        tpm_intermediates=intermediates,
    )
    print(f"PUSHED (sealed) to {args.address}: {sorted(payload)}")
    # The session key is what lets this operator, and nobody else, read the
    # TD's logs later. It never crossed the wire and cannot be recovered, so it
    # is saved the way the API key is stored: a 0600 file, never printed.
    sp = session_path()
    os.makedirs(os.path.dirname(sp), mode=0o700, exist_ok=True)
    fd = os.open(sp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, session_key)
    finally:
        os.close(fd)
    print(f"session key saved  {sp} (use --logs to read the TD's log lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
