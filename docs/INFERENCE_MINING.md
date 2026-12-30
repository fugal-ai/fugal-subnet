# Fugal Subnet - Inference Mining Guide

> **Relay 2.1 (image 4), measured 2026-12-29.** Image 4 adds `saygm_gemini`
> (SayGM's Gemini models, on SayGM's `generateContent` API) and lets `saygm` and
> `venice` carry a reasoning effort, which router picks need. Its digest is
> pinned in `deploy/relay/docker-compose.yaml`, its frozen compose is
> `deploy/relay/app-compose.frozen-2026-12-29-finney.json`, and its approved
> entry is in [deploy/relay/README.md](../deploy/relay/README.md). It serves
> only once validators and the gateway carry its entry (announced separately);
> until then keep running image 3. To move: deploy image 4 on a new VM, push your
> keys (SayGM's key under both `saygm` and `saygm_gemini` to serve both), and
> register the new relay.

> **Relay 2.0 (image 3).** Mechanism 1 pays from the signed ledger the gateway
> publishes each epoch (`FINNEY_INFERENCE_LEDGER_ON_BLOCK` in
> `fugal_subnet/config.py`). Relay 2.0 adds a **signed receipt** for every
> request a relay serves. From the receipts block
> (`FINNEY_INFERENCE_RECEIPTS_ON_BLOCK`) validators pay only receipt-backed
> earnings (see [How Payment Works](#how-payment-works)). Receipt checking is
> **not active yet**: it comes with validator v0.17.0, which is not released
> (on 2026-12-23 the released validator is v0.16.2, which pays from the signed
> ledger and reads no receipts), and v0.17.0 carries the block as None, so a
> later release names it. The current relay image is
> **image 3** (`RELAY_VERSION` 2.0.0), measured on a live GCP TD on
> 2026-12-15: its digest is pinned in `deploy/relay/docker-compose.yaml`, its
> frozen compose is `deploy/relay/app-compose.frozen-2026-12-15-finney.json`,
> it is on the relay list in v0.17.0's code, and its approved entry is written
> out in [deploy/relay/README.md](../deploy/relay/README.md) (image 3 is not
> yet published under a signed `inference-image-v<date>` tag; see Step 1). It
> ships three providers: `venice`, `saygm` and `openrouter`. The
> gateway refuses relays older than 2.0.0, so images 1 and 2 no longer serve
> billed traffic. Entry is open: register on SN70 and you're let in
> automatically within about 10 minutes. A new hotkey's traffic is capped at
> first, and the caps rise as it serves paying buyers
> ([The New-Miner Ramp](#the-new-miner-ramp)). The registry is
> `https://api.fugalai.com/registry/v1` and the ledger store is
> `https://api.fugalai.com/ledger`. Push a real key only to a relay whose
> attestation matches the approved entry.

Serve model requests from your own provider accounts and, once payment
starts, earn alpha for it.
This is separate from router-head mining (see [MINER_GUIDE.md](MINER_GUIDE.md)),
which is not changed by anything here. You can do either, or both.

## What You're Building

A **relay**: a small sealed virtual machine that holds your model-provider API
keys. An owner-run **gateway** sends buyer requests to relays. For each request
the relay adds one of your keys, forwards the request to a provider, and at the
end of the reply signs a **receipt**: the usage the provider reported and a
hash of the bytes it relayed, signed with a key that only exists inside your
attested relay. The gateway publishes a signed record each epoch of the dollars
each miner served, together with every receipt behind them and one Merkle root
per miner. Validators check the receipts and turn the record into mechanism-1
weights.

**You pay your own provider bill.** You are paid in alpha, not dollars (see
[How Payment Works](#how-payment-works)).

### What the relay can and cannot see

- It sees the request and the reply, because it must forward them.
- It holds your keys. They are sent in over an attested channel and are meant
  to stay inside the relay. Nobody who runs the host machine can read them.
- It calls only the hosts listed in a file built into its image. It cannot be
  told to call anything else.
- It removes the gateway's own headers and the buyer's credential headers
  before the request leaves.
- It talks to a provider in that provider's own format. All three providers
  in image 3 use the OpenAI chat-completions format. (The relay code also has
  Anthropic's and Google's formats, for later images.)
- It signs a receipt at the end of every reply it relays to completion (see
  [Receipts](#receipts)). A reply that is cut or fails midway gets no receipt
  and earns nothing.
- For version 1 it does not pass provider beta features or server-side tool
  features through: the `anthropic-beta` and `openai-beta` headers are
  dropped, and the Responses API (`/v1/responses`), whose purpose is tools the
  provider runs on its own side, is not a path it forwards. The relay does not
  read or filter the request body itself, so a tool a provider runs on an
  allowed path without any beta header is not stopped by the relay.
- It does not see the buyer's account, only the request.

## Requirements

- **A hotkey registered on subnet 70**, for example
  `btcli subnet register --netuid 70 --wallet.name <coldkey name> --wallet.hotkey <hotkey name>`.
  The registry refuses a hotkey that has no UID on the subnet. One
  registration serves both mechanisms: the same UID and hotkey. Once the
  second mechanism is added the subnet has 128 UIDs, not 256.
- **Nothing to ask for.** Entry is open to every hotkey registered on SN70
  (since 2026-12-16). Register on SN70; you're let in automatically within
  about 10 minutes. There is no one to message and no list to join.
- **The registry address and the catalog's model ids.** The registry is
  `https://api.fugalai.com/registry/v1`: in the commands below,
  `<gateway>` is `api.fugalai.com`. An offer names a model by the catalog's id (for
  example `openai/<model>`), not by the provider's own id; the gateway's
  public `GET /v1/models` (its buyer API, not the registry) lists the
  catalog's ids.
- **At least one permitted provider key**: a key for one of the providers on
  the fixed list inside the relay image ([Providers and Classes](#providers-and-classes)).
- **A GCP project with Intel TDX VMs.** The relay image is approved on GCP only.
- **Acceptance of the [miner terms](INFERENCE_MINER_TERMS.md).** You accept
  before your provider keys are first pushed into a relay (Step 3): the
  provisioning script shows the version the registry publishes and pushes
  nothing until you accept it. Registering (Step 4) sends that version, and
  the registry records it against your hotkey.
- Python 3.11-3.12 and the repo set up as in the Miner Guide, to run the
  scripts (`scripts/inference_provision.py` and `scripts/inference_miner.py`).
  Run them from the repository root. Both read wallets from
  `~/.bittensor/wallets` unless you pass `--wallet-path`.
- **The dstack toolchain** (`dstack-cloud`) and `gcloud`, set up as for a router
  miner ([deploy/dstack/README.md](../deploy/dstack/README.md), "Toolchain").

## Providers and Classes

The relay can call only the providers built into its image
(`fugal_subnet/inference/relay/upstreams.json`). Each is listed with its
**class**, and buyers see that class on every request your relay serves for
it. The class is fixed by the image, per provider: you cannot choose or change
it, and you must offer each model under the provider that actually serves it.

| Provider id | Class | Supply label | Notes |
|---|---|---|---|
| `venice` | aggregator | Best price | requests always carry `venice_parameters: {"include_venice_system_prompt": false}` (a request with any other `venice_parameters` is refused) |
| `saygm` | marketplace | Best price | the model is run by independent operators, through their own keys behind one routing gateway |
| `saygm_gemini` | marketplace | Best price | image 4 only: SayGM's Gemini models on SayGM's `generateContent` API (the same account and key as `saygm`) |
| `openrouter` | marketplace | Best price | requests always carry `provider.data_collection: "deny"`, and replies served with an account's own provider key are refused |

"Direct only" supply can serve both kinds of buyer (below); "Best price"
supply serves only buyers who chose Best price.

Image 3 ships only these three. Providers that earlier images carried
(`openai`, `anthropic`, `google`, `engy`, `cheaperinference`, `chutes`) are not
in it. The relay code supports more, and any provider joins a later image only
after a real request through a real attested relay, each time as a new image
and a new approved entry. Models a provider documents as a customer's own (OpenAI `ft:`
fine-tunes, for example) are refused by the relay; offer only the provider's
public catalog models. Azure OpenAI and Microsoft Foundry were considered and
are not offered. Hosts, paths, sources, test status and what was left out are
in [INFERENCE_UPSTREAMS.md](INFERENCE_UPSTREAMS.md).

**What the class means for your traffic.** A buyer chooses either "Direct
only" or "Best price". Through a miner, "Direct only" requests may go to
makers, clouds, hosts and attested hosts. "Best price" requests may go to any
class. So a route through an aggregator, a reseller or a marketplace can
receive only "Best price" requests, which can be much less traffic than a route through a maker for the
same model at the same discount. How many buyers choose each is not known yet.

**Resold supply is labelled.** A request served through an aggregator, a
reseller or a marketplace is shown to the buyer as such. Supply offered under a
class it does not have is mislabelled supply, and the operator may suspend the
worker for it ([miner terms](INFERENCE_MINER_TERMS.md), sections 3 and 6).

The other providers the relay code knows are not in the current image; their
setup is documented when an image ships them
([INFERENCE_UPSTREAMS.md](INFERENCE_UPSTREAMS.md)).

**Content stays out of your provider account.** The relay protects your key
and the usage it reports; it cannot see your provider account's settings. The
[miner terms](INFERENCE_MINER_TERMS.md) (version 3, section 3) require that
you do not enable or use any provider-side logging, storage or review of
request or response content (for example Bedrock model invocation logging,
Vertex AI request-response logging, stored completions) and that you turn on
a provider's no-retention setting where one exists. Breach is a ground for
removal.

**Your provider's terms are yours to check.** You confirm, when you accept the
miner terms, that your provider accounts permit supplying capacity this way.
Several providers' terms restrict sharing keys or reselling access; read yours.

## Setup order

### Step 1: Deploy the relay image

Deploy the relay image on a GCP TDX VM, the same way as a router miner. The
relay's own recipe is [deploy/relay/README.md](../deploy/relay/README.md)
(application settings, ports, what is measured); the toolchain is the router
miner's ([deploy/dstack/README.md](../deploy/dstack/README.md)). The compose
file is `deploy/relay/docker-compose.yaml`, with image 3
(`ghcr.io/fugal-ai/fugal-inference-relay`, relay 2.0.0) pinned by digest.
Use it byte for byte, comments included: every byte is inside the compose hash.

The steps, in order (the commands are in the relay README):

1. `dstack-cloud new fugal-relay`. Keep that project name: it is inside the
   compose hash.
2. Replace the generated files with the release's: `docker-compose.yaml` from
   this repository, and `prelaunch.sh` exactly as the frozen compose has it
   (its `pre_launch_script`). Both are part of the hash.
3. In `app.json`, set the application settings in the relay README (the
   defaults that `new` writes are different: `key_provider` `kms`,
   `gateway_enabled`, `public_logs`, `public_sysinfo` and `public_tcbinfo` all
   true), and set `gcp_config.project`, `bucket` and `tags`.
4. **Delete the `.env` file that `new` creates.** The relay's identity has no
   `.env`, and `deploy` refuses one when `key_provider` is not `kms`.
5. `dstack-cloud prepare`, then `sha256sum shared/app-compose.json`. **The
   result must equal the compose hash of the approved entry** (the part after
   the colon). If it does not, something above differs: do not deploy, because
   the gateway will refuse the relay.
6. `dstack-cloud deploy`, and note the external IP it prints. In the test on
   2026-11-27 the deploy took about 75 seconds and the relay answered about 50
   seconds later.

The relay listens on two ports: 8443 (TLS, the gateway calls it) and 8444
(provisioning, for you only). Open 8443 to the gateway's addresses (the
operator gives them) and 8444 to your own address only, with firewall rules on
the VM's network tag, for example
`gcloud compute firewall-rules create <name> --allow tcp:8444 --source-ranges <your ip>/32 --target-tags <the tag in app.json>`.

The relay image is approved on a list of its own, never on the router miner's.
Approved relay entries are published as signed `inference-image-v<date>` tags;
the router miner's list (`image-v<date>` tags, `FUGAL_TEE_MEASUREMENTS`) is
separate, and one image is never on both. The gateway checks your relay's
attestation against the relay list before it sends you traffic: the gateway
operator keeps the approved entries in a file the gateway reads. From the
receipts block, validators check it too: each relay key that signed a receipt
in the epoch's ledger must attest to an approved relay image, and the
validators' list is compiled into their release (both GCP bases with the
relay composes that release commits), so run the image the release names.
Image 3's frozen compose is the
`deploy/relay/app-compose.frozen-<date>-finney.json` its release names (the
frozen composes of images 1 and 2 stay beside it for the record; the gateway
no longer accepts them for billed traffic). See
[APPROVED_ENTRY_ROTATION.md](APPROVED_ENTRY_ROTATION.md), "Relay image list".
You can read the entry a tag approves yourself:

```bash
python scripts/fetch_approved_entries.py --list inference \
    --tag inference-image-v<date> --network finney
```

Image 3 is not yet published under a signed tag: the two tags that exist,
`inference-image-v2026.11.29` and `inference-image-v2026.12.01`, approve
images 1 and 2. Until its tag is published, image 3's finney entry
(`<base_measurement>:<compose_hash>`) is the one written out in the status
block at the top of [deploy/relay/README.md](../deploy/relay/README.md).
`sha256sum shared/app-compose.json` after `prepare` must print the part after
the colon, which is also the sha256 of
`deploy/relay/app-compose.frozen-2026-12-15-finney.json`. A base measurement
can move when Google updates its TD firmware; the approved list then carries
both values for a while. Two GCP bases are pinned today
(`fugal_subnet/validator_setup.py`): the README's entry names the one image 3
was measured on, and the same compose on the other is the same image.

### Step 2: Check its attestation

Before you send it a key, check that the relay is the image you meant to run.
The relay answers `GET /attestation/info?nonce=<hex>` with a hardware quote. The
quote ties together your hotkey, the relay's signing key, the relay's TLS key
and a fresh nonce you choose. A quote that does not match means you must not
push keys.

The provisioning script makes this check for you before it sends anything.
To look first, and push nothing:

```bash
python scripts/inference_provision.py --inspect --provision-address http://<ip>:8444
```

It prints the base measurement, the compose hash and the instance id the relay
attests to. The first two must be the approved entry
(`<base_measurement>:<compose_hash>`). Note the instance id: Step 3 takes it,
and refuses a relay that attests to another one (a TD somebody else booted).
Port 8444 answers about a minute after `deploy` finishes; until then the script
fails to connect. `curl -sk https://<ip>:8443/healthz` answers `503` until your
keys are pushed, then `200`.

### Step 3: Accept the terms and push your keys

```bash
python scripts/inference_provision.py \
    --registry https://<gateway> \
    --provision-address http://<ip>:8444 --relay https://<ip>:8443 \
    --approved <base_measurement>:<compose_hash> --instance-id <from --inspect> \
    --hotkey-ss58 <your hotkey's address> \
    --node-secret-file ~/.fugal/relay-node.secret \
    --key-file venice=~/.fugal/venice.keys \
    --out relay-worker.json
```

**The terms come first.** Before it contacts the relay, the script reads the
registry's current terms (`GET /registry/v1/terms`: a version and the sha256
of the exact text), prints them with a short summary, and asks you to type the
version to accept. For a run without a terminal, pass `--accept-terms
<version>` once you have read them; a version that is not the current one is
refused. The acceptance is recorded on your machine (`--terms-record`, default
`~/.fugal/inference-terms.json`, mode 0600), and no key is pushed without it.
A later push for the same hotkey and the same terms does not ask again. When
the registry publishes a new version, accept it without a push:

```bash
python scripts/inference_provision.py --terms-only --registry https://<gateway> \
    --hotkey-ss58 <your hotkey's address>
```

Keys never go on the command line. Each `--key-file` is `PROVIDER=PATH`: a file
of one provider's keys, one per line, mode 0600 (the run refuses otherwise).
Give one `--key-file` per provider you serve (`venice`, `saygm`,
`openrouter`, and on image 4 `saygm_gemini`, with the same SayGM key file as
`saygm`); the example pushes Venice keys only.
The node secret file is made (0600) if it does not exist. Only your hotkey's
address is given; no hotkey private key is read or sent. `--dry-run` checks
everything locally and contacts nothing.

The script checks the attestation, seals the keys to the relay and sends them,
then reads the relay's attestation again over TLS and checks that it now binds
your hotkey, the TLS key of that connection and the slots your keys make. For
each key the relay holds an opaque 12-character id (a "slot"). The gateway
uses the slot to pick a key without ever seeing the key. A provider can have up
to 8 slots. The public result is written to `relay-worker.json`; it holds no
secret. A relay keeps keys in memory only, so a restarted relay needs a new
push and a new registration.

**One push per boot.** The provisioning port closes after the push. To change a
key (a wrong one, a leaked one, one more provider), restart the relay
(`dstack-cloud stop` then `start`, or deploy a new VM), which makes a new TLS key
and a new attestation, then run Step 2, Step 3 and `register` again. The key is
checked against the provider only after you register (Step 5), not by the push.

`--approved` takes the entry the tag signs (above, Step 1).

### Step 4: Register and declare offers

Register and offer. `register` sends the terms version you accepted in Step 3
(read from `--terms-record`); it refuses when none is recorded for the hotkey
at this registry, or when the registry now publishes another version (accept
it with `--terms-only` first). `inference_miner.py terms` prints the current
terms at any time.

```bash
python scripts/inference_miner.py register --registry https://<gateway> \
    --worker-file relay-worker.json --node-secret-file ~/.fugal/relay-node.secret \
    --wallet <coldkey name> --hotkey <hotkey name>
python scripts/inference_miner.py offer --registry https://<gateway> \
    --provider venice --model <model id> --discount-bp 1500 \
    --wallet <coldkey name> --hotkey <hotkey name>
```

This does two things, both signed with your hotkey (read from your local
wallet; it never leaves your machine):

1. **Register the worker.** The registration holds the relay's HTTPS endpoint,
   its signing key, its TLS key, the providers and slots it holds, and the terms
   version you accepted. It also carries the node secret, which the gateway
   presents to the relay, so it is sent over https only.
2. **Declare offers.** An offer is one model from one provider, with a
   **discount** in basis points off the catalog list price (100 basis points is
   1%). The discount can be 0 to 9990. A higher discount makes you cheaper, and
   so more likely to be chosen, but you earn less per token. `--provider` is a
   provider name in the relay's `upstreams.json` (`venice`, `saygm`,
   `openrouter`, see [Providers and Classes](#providers-and-classes)) for
   which you pushed a key; `--model` is the catalog's id for
   the model. An id the catalog does not list is accepted but never eligible
   (`product_not_in_catalog`).

To take an offer back:

```bash
python scripts/inference_miner.py withdraw --registry https://<gateway> \
    --provider venice --model <model id> \
    --wallet <coldkey name> --hotkey <hotkey name>
```

To change a discount, run `offer` again with the new value; no withdrawal is
needed. A larger discount (a lower price) applies at once. A smaller discount
(a higher price) waits a day (the gateway's setting; one day by default), and
the old, lower price stays in force until then. Withdrawing and offering again
does not skip that wait.

### Step 5: Check status

```bash
python scripts/inference_miner.py status --registry https://<gateway> \
    --wallet <coldkey name> --hotkey <hotkey name>
```

The registry gives the detailed view (each worker's state and reason, its
attestation and health, each offer's eligibility, whether your accepted terms
are current) only to a request signed by that hotkey. The script signs it with
your wallet's hotkey: three headers, `X-Fugal-Timestamp` (Unix seconds),
`X-Fugal-Nonce` (fresh random hex) and `X-Fugal-Signature` (the hotkey's
sr25519 signature over the canonical JSON of
`{"schema":"fugal.inference.miner_status_request/1","hotkey":...,"nonce":...,"timestamp":...}`).
Keep your clock right: the timestamp must be within a few minutes of the
gateway's. With `--hotkey-ss58 <address>` (any hotkey) or `--public` the
request is unsigned and the registry answers a short public view: registered
or not, active or not, and counts of workers and offers.

You want to see that the worker is registered, that its attestation was
accepted, and that it is eligible. If it is not eligible, see
[What Makes a Worker Ineligible](#what-makes-a-worker-ineligible).

What to expect, in order. The attestation is checked within seconds of
`register` (`attestation ok`). The worker is then `pending (health_probation)`
until it has passed three health checks in a row, a minute apart, so it is
`active` about three minutes after it registers. Until then every offer reads
`eligible False (no_active_worker)`.

Each provider you offered then has to pass three capability checks in a row.
A capability check is a one-token request to the provider for one of your
offered models, through your relay, on **your** provider credit. The first
runs soon after the first health check passes; while a provider is proving
itself the next ones run every ten minutes by default (the gateway's setting),
so with the default settings a new worker's offers become eligible about 20
minutes after it registers. Without an offer there is no capability check, so
offer before you wait. Meanwhile an offer reads
`eligible False (provider_check_failing)` even while every check is passing:
the status script adds a note saying the checks are still in progress. The
summary prints each provider's check: `provider venice probation` while it is
passing so far, `provider venice healthy` once it has passed three in a row,
and `provider_key_rejected` if the provider refused your key (see "One push
per boot" in Step 3).

## The New-Miner Ramp

A new hotkey does not get unlimited traffic on its first day. The gateway
gives each hotkey a **tier**, and the tier rises with the hotkey's **credited
answers**. A tier caps two things for the hotkey, over all its workers: the
requests the gateway has in flight to it at once, and, if the tier sets one,
the buyer dollars collected on its answers in one ledger epoch. When a dollar
cap is reached, the hotkey's routes are left out until the next epoch.

The tiers are a gateway setting, not part of this repository
(`FUGAL_GATEWAY_MINER_RAMP_TIERS` in `deploy/tdx/docker-compose.yaml` of
[fugal-ai/fugal-gateway](https://github.com/fugal-ai/fugal-gateway)). From the
gateway release that follows `gateway-tdx-v2026.12.29a` they are:

| Credited answers | In flight | Collected per epoch |
|---|---|---|
| 0 to 19 | 32 | no cap |
| 20 to 79 | 48 | no cap |
| 80 to 249 | 64 | no cap |
| 250 and up | no cap | no cap |

No tier has a dollar cap of its own. The one dollar limit is the pool: the
gateway stops sending requests to every miner for the rest of an epoch once
the earnings collected in it reach 95% of the epoch's miner pool. (In
`gateway-tdx-v2026.12.23a` to `.29a` the tiers were 16, 24 and 32 in flight with
$60, $120 and $240 an epoch.)

A credited answer is one your relay served that a paying customer paid for in
full:

- it was served to the buyer and its bill is settled;
- it was on the paid tier, from an account that has bought credit (the free
  tier, a stake allowance and an account funded only by the starter credit do
  not count);
- the whole bill was collected, and it was at least $0.0005;
- your discount does not matter: an answer counts at any price;
- one buying account credits a hotkey at most 20 answers, ever, and a hotkey
  is credited at most 40 answers in one ledger epoch.

Health checks and capability checks never count. So the top tier, 250 credited
answers, needs at least 13 paying accounts and 7 epochs of service.

The signed status view (Step 5) carries a `ramp` object for each worker:
`tier`, `successes` (your credited answers), `max_concurrent` (your in-flight
cap) and `open` (false once the epoch's dollar cap is reached). The full rule
is section 6a of the gateway's
[MINERS_OPERATIONS.md](https://github.com/fugal-ai/fugal-gateway/blob/main/docs/MINERS_OPERATIONS.md);
the values in force are the release's compose setting, not the defaults that
document's table lists.

## How Payment Works

**What validators do.** Every validator sets mechanism-1 weights every epoch.
Each epoch pays the previous epoch's signed record, read from the ledger store
(`https://fugalai.com/ledger` in the released validators; from v0.17.0
`https://api.fugalai.com/ledger` first, which serves the same bytes) and
believed for its signature, never for its URL. The rule
switched on at a block compiled into the release (the same block on every
validator; no local setting on mainnet changes it). Receipt checking switches
on the same way, at the receipts block (`FINNEY_INFERENCE_RECEIPTS_ON_BLOCK`).
It is not active yet: validator v0.17.0, which carries the check with the
block set to None, is not released, and a later release names the block (see
[Receipts](#receipts)) ("Mechanism 1's scorer" in
the [Validator Guide](VALIDATOR_GUIDE.md); [INVARIANTS.md](INVARIANTS.md),
"Mechanism 1", M5 and "Mechanism 1: the ledger scorer").

**Which requests reach your relay.** Only a buyer's request for a named model
that is paid for (paid credit, a stake allowance, or a funded wallet) and that
the gateway could reserve the full bill for before calling anyone. A free-tier
request never reaches a relay. A request left to the router (`fugal/auto`, or a
model name the gateway does not list) reaches a relay in one of two ways:

- a router entry whose pinned call has a passing, signed equivalence
  ("parity") record for that miner's route (the gateway's operator tests one
  entry on one worker at a time and publishes the record; a re-registered
  worker needs a new one); or
- from the gateway release that follows `gateway-tdx-v2026.12.29a`, without a
  record, when your price for the picked model is at or under the price the
  pick may be billed at (the model's official price), and your relay can send
  every setting of the router entry's call unchanged except its OpenRouter
  provider order, which is not sent. A router entry's reasoning effort is one
  of those settings: it can reach your relay only through a provider entry
  that documents a reasoning field in the relay's upstream list. Relay image
  3's SayGM and Venice entries document none, and every entry on the current
  router menu sets an effort, so under image 3 no router pick reaches a relay
  this way yet.

Otherwise the router's pick is served by the router's own supplier. A router
pick a relay serves is billed and paid like any other request your relay
serves.

For a request your relay serves, you earn:

    earning = list price, less your discount, on the tokens used
              (scaled by the part of the buyer's bill the gateway collected)

You earn only on what the gateway collected. If a buyer's credit did not cover
the bill, the earning is scaled down in the same proportion. A request the
gateway could not charge at all earns nothing. The tokens used are the counts
in your relay's signed receipt, capped at what the request could have used. A
request with no valid receipt is not billed and earns nothing. The part of a
bill that a stake allowance paid counts as collected. A fee the gateway adds
to a paid buyer's bill is the gateway's and is never part of your earning.

**Prompt caching.** The gateway removes prompt-cache markers from every
request before it sends it to a relay (since 2026-12-20), so a buyer's markers
never ask your provider for a cache write. For a model whose catalog entry
does not mark prompt caching as automatic, your price has no cache-write rate:
a cache write a provider reports is priced at your discounted input rate.

You pay your provider for the same tokens at your own price. The gap between
the two is yours to manage. It can be negative.

**Promo bonus and standing bonus.** The gateway may pay a bonus on top of this
earning: a promo bonus for a stated run of epochs, and a standing bonus from a
stated first epoch with no end. During a run, a request that qualifies is in the ledger at its
earning plus the stated share:

    ledger earning = earning + earning x bonus

A request qualifies when an account that has bought credit paid the whole bill
from its credit balance, and the bill was at least $0.0005. A request paid from
a stake allowance, one from an account that has never bought credit, and one
the buyer's credit did not cover earn as above, with no bonus.

The bonus is alpha from the same epoch pool as the earning. No buyer pays it,
so on a bonus request the ledger shows you more than the gateway collected.
While the pool is not full it is alpha that would have burned; once the pool is
full it comes out of the share of earnings that carry no bonus. The ledger has
no separate field for it: it is inside `earnings_ndollars`, in your rows and in
your receipt leaves alike.

A promo run has a first and a last epoch, both included, and ends by itself.
The run in force, if any, is one line of the gateway's public compose file
(`FUGAL_GATEWAY_MINER_PROMO_BONUS`, written `<basis points>:<first epoch>:<last
epoch>`), and is announced before it starts. A promo promises nothing beyond
its stated run.

The standing bonus is another line of the same file
(`FUGAL_GATEWAY_MINER_STANDING_BONUS`, written `<basis points>:<first epoch>`).
It is paid on the same qualifying requests in every epoch from its first epoch
on that a promo run does not cover; in a promo epoch the promo's rate is paid
instead, never both. From the gateway release that follows
`gateway-tdx-v2026.12.29a` the line is `1100:27475`: 11% from epoch 27475, the
epoch after the current promo run (`1000:27195:27474`) ends. It has no end
date, but it is a setting of the gateway's release: a later release may change
or end it, and any change is announced before it applies. With no bonus in
force, everything above is unchanged.

Your earnings are measured in dollars, but they are paid in the subnet's alpha
through mechanism-1 emission. Each epoch:

    weight = your earned dollars / the larger of
             (the epoch's emission pool in dollars,
              the total earned by all miners)

- If miners together earned **less** than the pool, the rest is burned.
- If miners together earned **more** than the pool, everyone is scaled down in
  proportion.
- The pool is converted to dollars using the alpha price. If the alpha price or
  the emission falls, the pool in dollars falls with it.

So the alpha price and the size of the pool both change what you receive, and
you carry that risk. This guide does not say what you will earn.

### Worked example (made-up numbers, for illustration only)

Take one epoch. You offer one model with a list price of $2.00 per million
tokens and a discount of 2000 basis points (20%).

- You earn $2.00 less 20%, so $1.60 per million tokens.
- You serve 10 million tokens, so you earn **$16.00**.
- Your provider bills you whatever it bills you. That is separate.

Now three cases for the same $16.00:

| Case | Pool (dollars) | All miners earned | Denominator | Your weight |
|---|---|---|---|---|
| A: pool is not filled | $100 | $60 | $100 | 16.0% |
| B: miners earned more than the pool | $100 | $200 | $200 | 8.0% |
| C: alpha price halves, pool halves | $50 | $60 | $60 | 26.7% (rounded) |

In case A, $40 of the pool went unearned and is burned. In case B, everyone is
scaled down. In case C the pool shrank because alpha is worth less. Your weight
rose, but it is a share of an emission worth less per alpha: 26.7% of a $50 pool
is about $13.33, against $16.00 in case A. When your earnings come in alpha, what
they are worth is set by the alpha price when you sell. These numbers are not a forecast.

## Receipts

From relay 2.0 every request your relay serves to the end carries a signed
receipt (schema `fugal.inference.receipt/2`, in
`fugal_subnet/inference/relay/receipt.py`). In short:

- **What it holds:** your hotkey, the relay's TD signing key, the epoch and the
  gateway's request id, the provider and host it called, the model it asked for
  and the model the provider reported, the input, output and cached token
  counts the provider reported, and the SHA-256 and length of the reply bytes
  it relayed.
- **Who signs it:** an Ed25519 key that is made inside your relay at boot and
  is bound to your hotkey by the relay's TDX attestation. Nobody, you and the
  gateway operator included, can sign a receipt for a relay that did not serve
  the request.
- **When there is none:** the provider did not answer `200`, reported no usage,
  or the reply was cut or failed midway. No receipt means no earning for that
  request.
- **How it travels:** on a whole JSON reply in two response headers; on a
  stream as one final event, `fugal_relay_receipt`, which the gateway removes
  before the buyer sees it. For an OpenAI-style streamed chat request the
  relay asks the provider for its usage chunk
  (`stream_options.include_usage: true`), so a stream has usage to sign.

**The receipt-backed ledger.** Each epoch the gateway publishes, beside the
signed ledger files validators already read, every receipt behind the
epoch's earnings (`receipts.jsonl`), the attestation that binds each relay key
to its hotkey (`relays.jsonl`), and a signed manifest with **one Merkle root
per miner** over that miner's receipts (RFC 6962). Anyone can recompute the
roots. You can check that each of your requests is in your root, and that your
earnings in the ledger match your receipts.

**What validators pay.** From the receipts block a validator checks every
receipt: the signature, the relay's attestation against the approved relay
list, the hotkey, epoch, request id and provider. Per ledger row it pays the
smaller of the row's earnings and the sum of its valid receipts; the rest
burns. When every receipt is valid this gives exactly the weights a validator
on an earlier release sets, so honest ledgers pay the same either way.

**A late ledger.** If the gateway publishes an epoch's ledger too late for the
next epoch, validators from the receipts block score it one epoch later
instead of losing it. A ledger is scored once, never twice.

## What Makes a Worker Ineligible

An ineligible worker is not sent requests and earns nothing. Reasons include:

- **Your hotkey is not registered on the subnet,** was registered less than
  about 10 minutes ago, or has been suspended by the operator.
- **You have not accepted the current terms version.**
- **The attestation does not check out:** the quote is missing, stale, or does
  not match an entry on the gateway's approved relay list, or the relay's TLS
  key is not the one you registered.
- **The relay runs a version older than 2.0.0,** or its replies stop carrying
  valid receipts.
- **The model check fails.** The gateway compares the model a provider reports
  with the one it asked for. A mismatch counts against the worker.
- **The relay is unreachable** or fails its health check.
- **No usable key** is held for a provider you offered.
- **Mislabelled supply:** a model offered under a provider that does not
  actually serve it.

*The exact thresholds, how long a worker stays out, and how to get back in: to
be confirmed.*

## Key Handling Rules

- Push keys only to a relay whose attestation you have just checked.
- Use keys made for this purpose. Do not reuse a key that you use elsewhere.
- Set a spending limit at the provider where you can.
- Never put a key in a file in this repo, in a chat, in a ticket or in a log.
  The scripts do not print keys, and you should not either.
- If you think a key has leaked, revoke it at the provider first, then push a
  new one to a restarted relay (a relay takes one push per boot; see Step 3).
- Remove keys you no longer want to serve by revoking them at the provider and
  withdrawing the matching offers.

## Not Yet Available

- **Clouds other than GCP.** Only GCP is supported for image 3 (its base
  measurements are the only ones approved).
- **Providers other than image 3's three** (`venice`, `saygm`, `openrouter`).
  The relay code knows more; each joins a later image only after its own real
  request through an attested relay.
- **Azure OpenAI and Microsoft Foundry.** Not offered: a deployment can serve
  a customer's own weights under any name, and the relay cannot bind a
  deployment to a catalog model yet ([INFERENCE_UPSTREAMS.md](INFERENCE_UPSTREAMS.md)).
