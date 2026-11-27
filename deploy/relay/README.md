# Deploying an inference relay under dstack on GCP

A relay is what a mechanism-1 miner runs: a small server inside a TDX
confidential VM that holds the miner's own model-provider API keys, takes
requests only from the gateway, and forwards each to one host of a fixed list
that ships inside the image. Code: `fugal_subnet/inference/relay/`.

> **STATUS: NOT RELEASED. RUN ONCE ON REAL TDX, AS A TEST BUILD.** No release
> relay image has been built or published. The digest in `docker-compose.yaml`
> is a placeholder (all zeros). A test build of the relay was deployed on a
> GCP TDX VM on 2026-11-27 and the gateway's real attestation verifier
> accepted it and refused every tampered case; the list under "Not yet
> confirmed on hardware" says what that test did and did not settle. The
> release image will have its own digest and compose hash, so the release
> still has to repeat the base-measurement check on its own TD. Everything
> else below about dstack and GCP is carried over from the router miner's
> deployment (`deploy/dstack/README.md`) or read from documentation. Apart from
> that one test, the relay is tested in mock-attestation mode only.

This directory is `deploy/relay/`, never `deploy/dstack/`: every frozen compose
under `deploy/dstack/` is a router miner's identity, and a relay is not one.

## Files

| File | What it is |
|---|---|
| `Dockerfile` | The image. Build context is the repository root. |
| `requirements.txt` | The image's two libraries and their dependencies, hash-pinned. Written from `uv.lock` by `lock_requirements.py`; never edited by hand. |
| `docker-compose.yaml` | The dstack application. Frozen into `app-compose.frozen-<tag>-<network>.json` at a release. |

## What is measured

The compose hash covers the image digest, and the image holds the code and
`fugal_subnet/inference/relay/upstreams.json`: the only hosts the relay calls.
There is no flag, environment variable, pushed field or request header that
names a host. A relay with another list is another image, with another digest
and another compose hash, and no approved entry.

What a miner brings is pushed after boot over a sealed channel and is never in
the compose: the hotkey's address, a node secret, and the provider keys (up to
8 per provider). No hotkey private key enters the VM. Keys are held in memory
only, so a restart needs a new push, and makes a new TLS key and therefore a
new attestation.

## Application settings (part of the approved identity)

The same as the router miner's, for the same reasons (`deploy/dstack/README.md`):

| Field | Value |
|---|---|
| `key_provider` | `tpm` |
| `public_logs` | `false` (the relay logs no body, key, header value or path, but logs stay private anyway) |
| `public_sysinfo` | `false` |
| `gateway_enabled` | `false` (the gateway reaches the relay port directly and pins its TLS key) |
| `public_tcbinfo` | `false` |
| `no_instance_id` | `false` (the `instance-id` event lets the operator refuse a TD somebody else booted) |
| `allowed_envs` | `[]` |
| `.env` | absent |

## Ports

| Port | Who | What |
|---|---|---|
| 8443 | the gateway | TLS with a self-signed certificate made at boot. `GET /attestation/info?nonce=<hex>` and `GET /healthz` are open and rate limited per calling address; everything else needs the node key. `/healthz` answers 503 until the keys are pushed. |
| 8444 | the operator only | Plain HTTP provisioning: `POST /provision/attest`, `POST /provision` (sealed), `GET /provision/status`. Closed after the one push. Firewall it to the operator's address. |

## Deploy, provision, register

```bash
dstack-cloud new fugal-relay && cd fugal-relay     # keep the name: it is in the compose hash
# copy in the release's docker-compose.yaml and prelaunch.sh (both are hashed), set the
# fields above and gcp_config.project / bucket / tags in app.json, and:
rm .env                                            # `new` writes one; the relay has none
dstack-cloud prepare                               # writes shared/app-compose.json
sha256sum shared/app-compose.json                  # MUST equal the approved entry's compose hash
dstack-cloud deploy                                # prints the external IP (~75 s)
gcloud compute firewall-rules create <name>-8444 --allow tcp:8444 \
    --source-ranges <your ip>/32 --target-tags <tag from app.json>    # 8443: the gateway's addresses

# What is it? Pushes nothing.
python scripts/inference_provision.py --inspect --provision-address http://<ip>:8444

# Show the registry's miner terms and accept them (recorded locally; asked at a
# terminal, or --accept-terms <version>), then verify, push the keys sealed,
# verify what it then attests, write the public record. No key is pushed before
# the current terms are accepted.
python scripts/inference_provision.py \
    --registry https://<gateway> \
    --provision-address http://<ip>:8444 --relay https://<ip>:8443 \
    --approved <base>:<compose_hash> --instance-id <from --inspect> \
    --hotkey-ss58 <hotkey address> \
    --node-secret-file ~/.fugal/relay-node.secret \
    --key-file anthropic=~/.fugal/anthropic.keys --key-file openai=~/.fugal/openai.keys \
    --out relay-worker.json

# Register (sends the terms version you accepted above) and offer.
python scripts/inference_miner.py register --registry https://<gateway> \
    --worker-file relay-worker.json --node-secret-file ~/.fugal/relay-node.secret \
    --wallet <name> --hotkey <name>
python scripts/inference_miner.py offer    --registry https://<gateway> \
    --provider anthropic --model <model id> --discount-bp 1500 --wallet <name> --hotkey <name>
# Signed by the hotkey: the detailed view (--hotkey-ss58 <address>: anyone's public view).
python scripts/inference_miner.py status   --registry https://<gateway> --wallet <name> --hotkey <name>
# New terms later: accept them without a push, then register again.
python scripts/inference_provision.py --terms-only --registry https://<gateway> \
    --hotkey-ss58 <hotkey address>
# Take an offer back.
python scripts/inference_miner.py withdraw --registry https://<gateway> \
    --provider anthropic --model <model id> --wallet <name> --hotkey <name>
```

Key files hold one key per line and must be mode 0600. The node secret file is
made (0600) when it does not exist. Neither script prints a key or the node
secret. The node secret is what the gateway presents to the relay, so the
registration carries it, inside the signed body, to the registry; it is sent
over https only.

## What the gateway reads

- Statuses of a forwarded request: 401 wrong node key, 421 unknown slot, 501
  missing or unknown provider, 429 saturated. Any other status is the
  upstream's own, passed through.
- `POST` carries a model call. The one `GET` forwarded is an upstream's model
  list (`/v1beta/models` for Google), which the gateway reads before it spends
  a token on a key. To let it do the same for another upstream, add that
  upstream's list path (one ending in `/models`) to `upstreams.json`: a new
  image.
- The attestation document's `attestation` member is `{"kind": "tdx", "quote":
  "<hex>"}`, where `quote` is the guest agent's whole answer (TDX quote, event
  log and TPM quote), the bytes `fugal_subnet.tee.verify.unwrap_attestation`
  takes. The relay sends no `tpm_intermediates`: a verifier builds them from
  the attestation key's certificate inside `quote`
  (`fugal_subnet.tee.provision.operator_tpm_chain`). In mock mode the member
  is `{"kind": "mock"}`.

## Rehearsal without hardware

```bash
python -m fugal_subnet.inference.relay --mock-attestation --port 8443 --provision-port 8444
python scripts/inference_provision.py --mock --registry http://127.0.0.1:<registry port> \
    --provision-address http://127.0.0.1:8444 --relay https://127.0.0.1:8443 \
    --hotkey-ss58 <address> --node-secret-file /tmp/node.secret \
    --key-file anthropic=/tmp/anthropic.keys
```

Mock mode proves nothing about the machine or the image and says so in every
attestation it gives. Never push real keys to it.

## Release (owner-run, not done)

Nothing in this repository builds or publishes the relay image today. A release
has to do, in this order:

1. Run `python deploy/relay/lock_requirements.py` (it must report no difference
   from `uv.lock`), and the relay's tests.
2. Build from a tagged commit of a clean clone and push to the public registry
   **by digest**, the way `.github/workflows/image.yml` does for the miner image:
   `docker build -f deploy/relay/Dockerfile .`. A workflow for this does not
   exist yet; adding one is part of the release, not of this change.
3. Put the digest in `docker-compose.yaml`, run `dstack-cloud prepare`, and commit
   the resulting file as `deploy/relay/app-compose.frozen-<tag>-<network>.json`
   (raw bytes: the compose hash is their sha256, never re-serialise).
4. Deploy it on a GCP `c3` instance and **measure the base on that live TD**
   (`--inspect` prints it). The base is the dstack OS image and GCP's firmware,
   so it is expected to equal the router miner's base measured on the same day,
   and that has to be seen, not assumed.
5. Work through "Not yet confirmed on hardware" below on that instance.
6. Publish the approved entry `<base>:<compose_hash>` for the relay through the
   relay's own approved list, signed like the miner's.

## Not yet confirmed on hardware

A test build ran once on real TDX hardware on 2026-11-27 (GCP, one VM in
`us-central1`). Established by that test: the base measurement of the relay TD
equals the router miner image's, and the gateway's real verifier accepted the
relay's attestation and refused every tampered case. **Not run in that test:**
whether the relay sees each caller's real source address, a container-only
crash (as opposed to a VM restart), and any region other than `us-central1`.
TO CONFIRM against the test record which of the other items below it
observed; until then treat an item as unconfirmed. Recommendation from that
test: create the relay VM (and a router miner VM) with no service account.

Each of these is believed true and none has been checked for the release image:

- The guest agent's `POST /v1/Attest` accepts all 64 bytes of `report_data` as
  given. The router miner sends a 32-byte digest padded with zeros; the relay
  sends a full SHA-512 (attestation) or a nonce and a key hash (provisioning).
- The container's user (uid 10001) can use `/var/run/dstack.sock`, as the miner
  image's does.
- `memfd_create` and `/proc/self/fd` work inside the container, so the TLS key
  is loaded without touching a disk. If they do not, the relay refuses to
  start; it never falls back to writing the key.
- A dstack CVM on GCP publishes a second container port (8444) and passes raw
  TLS on 8443 through to the container untouched, so the certificate a caller
  sees is the relay's own.
- The base image's trust store verifies the certificates of every host in
  `upstreams.json`, and the VM has outbound access to them on port 443.
- A quote takes well under the relay's 45-second bound, and two quotes at once
  do not fail (the relay makes at most two at a time).
- The base measurement of a relay TD equals the router miner's for the same
  dstack OS image and GCP firmware.
- The TPM half of the attestation chains to Google's root for a relay TD
  exactly as it does for a miner TD (same verifier, `fugal_subnet/tee/verify.py`),
  with intermediates the VERIFIER builds: the relay carries none, because
  outside the one vendored region they have to be fetched from an address that
  is not in `upstreams.json`.
- The relay sees each caller's real source address. The open paths are rate
  limited per address; behind an address-rewriting hop every caller would
  share one small bucket.
- `restart: unless-stopped` after a crash leaves the relay unprovisioned and
  waiting, and a new push and a new registration bring it back.
- The three `attested_host` entries in `upstreams.json` are examples. Their
  host names resolved on 2026-11-26 and nothing more is claimed: no request
  was sent to them, and whether each serves the listed path with bearer
  authentication has to be checked before a release keeps it.
