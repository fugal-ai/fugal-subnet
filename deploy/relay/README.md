# Deploying an inference relay under dstack on GCP

A relay is what a mechanism-1 miner runs: a small server inside a TDX
confidential VM that holds the miner's own model-provider API keys, takes
requests only from the gateway, and forwards each to one host of a fixed list
that ships inside the image. Code: `fugal_subnet/inference/relay/`.

> **STATUS: RELAY IMAGE 4 (relay 2.1.0), MEASURED ON REAL TDX (2026-12-29).**
> Image `ghcr.io/fugal-ai/fugal-inference-relay@sha256:1cf684f9dba3546cf298a2147277d2dbd3e1f19c1bdd77e1d817b0a64af75950`
> (linux/amd64), built with Cloud Build from a clean `git archive` of `8ed72a3`.
> Frozen compose: `app-compose.frozen-2026-12-29-finney.json`, compose hash
> `bd22606c0fd5443da3f802ed557a659bea40a73677f1980cc194dfef4e75bd0c` (image 3's frozen
> compose with only the digest changed). Measured on one live GCP TD in
> `us-central1`: base `19420d69ab3736d24d2c1009d12b6855bc591e24fc48f1be985389fcac05f10e` (a pinned base), so the entry is
> `19420d69ab3736d24d2c1009d12b6855bc591e24fc48f1be985389fcac05f10e:bd22606c0fd5443da3f802ed557a659bea40a73677f1980cc194dfef4e75bd0c`; RTMR1 and RTMR2 are
> the pinned image's, so the same compose on the other pinned base (`f4be9383…a427`)
> is the same image. Providers in the image: `openrouter`, `saygm`, `saygm_gemini`,
> `venice` (SayGM's key is pushed under both SayGM ids). On that TD, real requests
> through the relay to `saygm_gemini` (generateContent), `saygm` and `venice` (each
> with a reasoning effort) answered 200 with a receipt that verified against the
> attested TD key. Not yet published under a signed tag.
>
> Image 3 (relay 2.0.0, measured 2026-12-15): image
> `ghcr.io/fugal-ai/fugal-inference-relay@sha256:08e3d9fd1726eacd7bad3d50e7f4303ef607053cd080de70aecb8900390ddd8f`
> (linux/amd64), built with Cloud Build from a clean `git archive` of `339d1e0`.
> Frozen compose: `app-compose.frozen-2026-12-15-finney.json`, compose hash
> `a4264d9051e413ffa6aca8d2c31f527cfc4fae0985465223b575812b551dd018`. Measured on one live
> GCP TD in `us-central1`: base `f4be9383e31c6cc87707b2b01ace9114ed958435b524425677e63d65065aa427` (a pinned base), so the entry is
> `f4be9383e31c6cc87707b2b01ace9114ed958435b524425677e63d65065aa427:a4264d9051e413ffa6aca8d2c31f527cfc4fae0985465223b575812b551dd018`; RTMR1 and RTMR2 are the
> pinned image's, so the same compose on the other pinned base (`19420d69…f10e`)
> is the same image. Providers in the image: `openrouter`, `saygm`, `venice`.
> Still approved while its relays move to image 4.
>
> Image 2 (`inference-image-v2026.12.01`, measured 2026-11-30): image
> `...@sha256:51b413534edc5bdd58f5826a06a6af75f93d35a3a3b47c27ea360bde8377c47e`
> (linux/amd64; the build is not bit-reproducible, so the digest names those
> exact blobs). Frozen compose: `app-compose.frozen-2026-12-01-finney.json`,
> compose hash `95f8572b85cfb01adb006b5244e3e79c603a36295576fc3b4327cb721eaf8aa1`.
> Approved entry, measured on one live GCP TD in `us-central1`:
> `f4be9383e31c6cc87707b2b01ace9114ed958435b524425677e63d65065aa427:95f8572b85cfb01adb006b5244e3e79c603a36295576fc3b4327cb721eaf8aa1`,
> published in the signed tag `inference-image-v2026.12.01`. Providers
> in the image: `openai`, `anthropic`, `google` (Gemini API), `openrouter`,
> `saygm`, `engy`, `cheaperinference`, `chutes`.
>
> Image 1 (`inference-image-v2026.11.29`, measured 2026-11-29): image
> `...@sha256:a7fda581028e39e58c9162abb6b8ecabec556c8dcea749586fc676d14ac40159`
> from commit `7be3d53`, frozen compose `app-compose.frozen-2026-11-29-finney.json`
> (compose hash `f8338111c9ca57ae61127f9ae2258bd9b94cf99788b1522a9518da99dd4fbe5d`),
> providers `openai`, `anthropic`, `google`, `openrouter`. "Not yet confirmed
> on hardware" below says what is still unchecked.
>
> The comment block at the top of `docker-compose.yaml` still says "NOT
> RELEASED" and calls the digest a placeholder. Those bytes are inside the
> measured compose hash, so they stay as they are (images 3 and 4 kept them
> too, so each compose differs from image 2's only in the digest): editing them would
> change the hash and the approved entry.

This directory is `deploy/relay/`, never `deploy/dstack/`: every frozen compose
under `deploy/dstack/` is a router miner's identity, and a relay is not one.

## Files

| File | What it is |
|---|---|
| `Dockerfile` | The image. Build context is the repository root. |
| `requirements.txt` | The image's two libraries and their dependencies, hash-pinned. Written from `uv.lock` by `lock_requirements.py`; never edited by hand. |
| `docker-compose.yaml` | The dstack application. Frozen into `app-compose.frozen-<tag>-<network>.json` at a release. |
| `app-compose.frozen-2026-11-29-finney.json` | Image 1's frozen compose (raw bytes from `dstack-cloud prepare`; its sha256 is the compose hash in the approved entry). |
| `app-compose.frozen-2026-12-01-finney.json` | Image 2's frozen compose, made the same way. |
| `app-compose.frozen-2026-12-15-finney.json` | Image 3's frozen compose (relay 2.0.0), made the same way. |
| `app-compose.frozen-2026-12-29-finney.json` | Image 4's frozen compose (relay 2.1.0), made the same way. It embeds this directory's `docker-compose.yaml` byte for byte. |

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
    --key-file openai=~/.fugal/openai.keys \
    --out relay-worker.json

# Register (sends the terms version you accepted above) and offer.
python scripts/inference_miner.py register --registry https://<gateway> \
    --worker-file relay-worker.json --node-secret-file ~/.fugal/relay-node.secret \
    --wallet <name> --hotkey <name>
python scripts/inference_miner.py offer    --registry https://<gateway> \
    --provider openai --model <model id> --discount-bp 1500 --wallet <name> --hotkey <name>
# Signed by the hotkey: the detailed view (--hotkey-ss58 <address>: anyone's public view).
python scripts/inference_miner.py status   --registry https://<gateway> --wallet <name> --hotkey <name>
# New terms later: accept them without a push, then register again.
python scripts/inference_provision.py --terms-only --registry https://<gateway> \
    --hotkey-ss58 <hotkey address>
# Take an offer back.
python scripts/inference_miner.py withdraw --registry https://<gateway> \
    --provider openai --model <model id> --wallet <name> --hotkey <name>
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
    --key-file openai=/tmp/openai.keys
```

Mock mode proves nothing about the machine or the image and says so in every
attestation it gives. Never push real keys to it.

## Release (owner-run)

There is no workflow that builds the relay image yet. A release does, in this
order (the first one, `inference-image-v2026.11.29`, followed it by hand):

1. Run `python deploy/relay/lock_requirements.py` (it must report no difference
   from `uv.lock`), and the relay's tests.
2. Build from a clean `git archive` of the release commit and push to the
   public registry **by digest**: `docker build -f deploy/relay/Dockerfile .`.
   The build is not bit-reproducible (layer timestamps): pin the digest of the
   blobs you actually pushed, never a rebuild's.
3. Put the digest in `docker-compose.yaml`, run `dstack-cloud prepare`, and commit
   the resulting file as `deploy/relay/app-compose.frozen-<tag>-<network>.json`
   (raw bytes: the compose hash is their sha256, never re-serialise).
4. Deploy it on a GCP `c3` instance and **measure the base on that live TD**
   (`--inspect` prints it). The base is the dstack OS image and GCP's firmware,
   so it is expected to equal the router miner's base measured on the same day,
   and that has to be seen, not assumed.
5. Work through "Not yet confirmed on hardware" below on that instance.
6. Publish the approved entry `<base>:<compose_hash>` for the relay through the
   relay's own approved list, signed like the miner's
   (`scripts/publish_approved_entry.py --list inference`).

## Not yet confirmed on hardware

A test build ran on real TDX on 2026-11-27, and the release image on
2026-11-29 (GCP, one VM each, `us-central1`). Seen on the release image's TD:
attestation kind `tdx` with the event log replaying RTMR3; the base equal to
the router miner's (`f4be9383…a427`); the compose hash above; a wrong approved
entry refused before any key was pushed; one sealed push of four keys; the
gateway's real verifier accepting the worker's attestation; and one real
request per provider, each served and settled with the exact charge. **Not
run on either:** whether the relay sees each caller's real source address, a
container-only crash (as opposed to a VM restart), two quotes at once, any
region other than `us-central1`, and the VM without a service account
(`dstack-cloud` attaches the project's default one; it is outside the
measurement). Recommendation: create the relay VM with no service account.

The list below was written before either run. Items the runs above settled
are marked; the rest are still unconfirmed:

- The guest agent's `POST /v1/Attest` accepts all 64 bytes of `report_data` as
  given. The router miner sends a 32-byte digest padded with zeros; the relay
  sends a full SHA-512 (attestation) or a nonce and a key hash (provisioning).
  **Seen 2026-11-29** (both quotes verified).
- The container's user (uid 10001) can use `/var/run/dstack.sock`, as the miner
  image's does. **Seen 2026-11-29.**
- `memfd_create` and `/proc/self/fd` work inside the container, so the TLS key
  is loaded without touching a disk. If they do not, the relay refuses to
  start; it never falls back to writing the key. **Seen 2026-11-29** (it started).
- A dstack CVM on GCP publishes a second container port (8444) and passes raw
  TLS on 8443 through to the container untouched, so the certificate a caller
  sees is the relay's own. **Seen 2026-11-29** (the gateway's checks passed over both).
- The base image's trust store verifies the certificates of every host in
  `upstreams.json`, and the VM has outbound access to them on port 443.
  **Seen 2026-11-29** for the four hosts the image lists.
- A quote takes well under the relay's 45-second bound, and two quotes at once
  do not fail (the relay makes at most two at a time).
- The base measurement of a relay TD equals the router miner's for the same
  dstack OS image and GCP firmware. **Seen 2026-11-27 and 2026-11-29.**
- The TPM half of the attestation chains to Google's root for a relay TD
  exactly as it does for a miner TD (same verifier, `fugal_subnet/tee/verify.py`),
  with intermediates the VERIFIER builds: the relay carries none, because
  outside the one vendored region they have to be fetched from an address that
  is not in `upstreams.json`. **Seen 2026-11-29** (the gateway's verifier accepted it).
- The relay sees each caller's real source address. The open paths are rate
  limited per address; behind an address-rewriting hop every caller would
  share one small bucket.
- `restart: unless-stopped` after a crash leaves the relay unprovisioned and
  waiting, and a new push and a new registration bring it back.
- Every entry in `upstreams.json` answers on its listed path with its listed
  auth style. **Seen 2026-11-29** for the four entries of the first image (one
  real request each through the release image), and **2026-11-30** for the
  four entries image 2 adds (one real request each through a test build of
  image 2 running the same relay code). A provider joins a later
  image only after the same check with one owner-approved request
  ([docs/INFERENCE_UPSTREAMS.md](../../docs/INFERENCE_UPSTREAMS.md), last
  section).
