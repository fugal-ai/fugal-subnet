# Fugal Subnet - Inference Mining Guide

> **Draft. This mechanism is not live.** It is not announced, nothing here is
> open to the public, and details will change. Commands marked **(to be
> confirmed)** are not final: the relay scripts are not in the repository yet,
> so no command line is shown for them. Do not push a real key anywhere until
> the mechanism is announced and you have the final image digest.

Serve model requests from your own provider accounts and earn alpha for it.
This is separate from router-head mining (see [MINER_GUIDE.md](MINER_GUIDE.md)),
which is not changed by anything here. You can do either, or both.

## What You're Building

A **relay**: a small sealed virtual machine that holds your model-provider API
keys. An owner-run **gateway** sends buyer requests to relays. For each request
the relay adds one of your keys and forwards the request to a provider. The
gateway publishes a signed record each epoch of the dollars each miner served.
Validators turn that record into mechanism-1 weights.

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
- It does not see the buyer's account, only the request.

## Requirements

- **A hotkey registered on subnet 70.**
- **An invitation.** Entry is by invitation at first: the hotkey must be on an
  allowlist. Ask the operator.
- **At least one permitted provider key.** For version 1 that means a key from
  a model maker called directly, or from one of the attested hosts on the fixed
  list inside the relay image. Resellers and aggregators are not allowed.
- **A GCP project with Intel TDX VMs.** The relay image is approved on GCP only.
- **Acceptance of the [miner terms](INFERENCE_MINER_TERMS.md).** You accept once,
  before your keys are first pushed. Acceptance is recorded against your hotkey.
- Python 3.11-3.12 and the repo set up as in the Miner Guide, to run the
  scripts.

## Setup order

### Step 1: Deploy the relay image

Deploy the relay image on a GCP TDX VM, the same way as a router miner. The
recipe in [deploy/dstack/README.md](../deploy/dstack/README.md) shows the
toolchain and application settings. Use the compose file and image digest given
in the announcement. Always pin the image by digest.

The relay image is approved on a list of its own, never on the router miner's.
Approved relay entries are published as signed `inference-image-v<date>` tags
and read from `FUGAL_INFERENCE_TEE_MEASUREMENTS`; the router miner's list
(`image-v<date>` tags, `FUGAL_TEE_MEASUREMENTS`) is separate, and one image is
never on both. A relay's frozen compose is committed under `deploy/relay/`. See
[APPROVED_ENTRY_ROTATION.md](APPROVED_ENTRY_ROTATION.md), "Relay image list".
You can read the entry a tag approves yourself:

```bash
python scripts/fetch_approved_entries.py --list inference \
    --tag inference-image-v<date> --network finney
```

*Relay compose file, image digest and the first `inference-image-v<date>` tag:
to be confirmed.*

### Step 2: Check its attestation

Before you send it a key, check that the relay is the image you meant to run.
The relay answers `GET /attestation/info?nonce=<hex>` with a hardware quote. The
quote ties together your hotkey, the relay's signing key, the relay's TLS key
and a fresh nonce you choose. A quote that does not match means you must not
push keys.

The provisioning script makes this check for you before it sends anything.

*How to run the check on its own: to be confirmed.*

### Step 3: Push your keys

*Command: to be confirmed. The provisioning script (expected name
`scripts/inference_provision.py`) is not in the repository yet.*

The script shows the miner terms and asks you to accept them if you have not
yet. It then checks the attestation and sends each key to the relay. For each
key, the relay gives back an opaque 12-character id (a "slot"). The gateway
uses the slot to pick a key without ever seeing the key. A provider can have up
to 8 slots.

### Step 4: Register and declare offers

*Command: to be confirmed. The miner script (expected name
`scripts/inference_miner.py`) is not in the repository yet.*

This does two things, both signed with your hotkey:

1. **Register the worker.** The registration holds the relay's HTTPS endpoint,
   its signing key, its TLS key, the providers and slots it holds, and the terms
   version you accepted.
2. **Declare offers.** An offer is one model from one provider, with a
   **discount** in basis points off the catalog list price (100 basis points is
   1%). The discount can be 0 to 9990. A higher discount makes you cheaper, and
   so more likely to be chosen, but you earn less per token.

*Flags, and how to change or withdraw an offer: to be confirmed.*

### Step 5: Check status

*Command: to be confirmed (the same miner script).*

You want to see that the worker is registered, that its attestation was
accepted, and that it is eligible. If it is not eligible, see
[What Makes a Worker Ineligible](#what-makes-a-worker-ineligible).

*Status output: to be confirmed.*

## How Payment Works

**What is built today.** Validators already have the mechanism-1 step: once the
subnet runs a second mechanism, each validator sets its mechanism-1 weights
every epoch. Until the scoring rule below is built, the whole of that weight
goes to the burn UID, so mechanism 1 pays no miner yet
(`FUGAL_INFERENCE_MECH1` in the [Validator Guide](VALIDATOR_GUIDE.md);
[INVARIANTS.md](INVARIANTS.md), "Mechanism 1"). The rule below is the planned
one. *Its final form, and the block it starts at: to be confirmed.*

For every request your relay serves, you earn:

    earning = list price, less your discount, on the tokens used

You pay your provider for the same tokens at your own price. The gap between
the two is yours to manage. It can be negative.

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

## What Makes a Worker Ineligible

An ineligible worker is not sent requests and earns nothing. Reasons include:

- **Your hotkey is not on the allowlist,** or is no longer registered on the
  subnet.
- **You have not accepted the current terms version.**
- **The attestation does not check out:** the quote is missing, stale, or does
  not match an entry on the relay's approved list
  (`FUGAL_INFERENCE_TEE_MEASUREMENTS`), or the relay's TLS key is not the one
  you registered.
- **The model check fails.** The gateway compares the model a provider reports
  with the one it asked for. A mismatch counts against the worker.
- **The relay is unreachable** or fails its health check.
- **No usable key** is held for a provider you offered.

*The exact thresholds, how long a worker stays out, and how to get back in: to
be confirmed.*

## Key Handling Rules

- Push keys only to a relay whose attestation you have just checked.
- Use keys made for this purpose. Do not reuse a key that you use elsewhere.
- Set a spending limit at the provider where you can.
- Never put a key in a file in this repo, in a chat, in a ticket or in a log.
  The scripts do not print keys, and you should not either.
- If you think a key has leaked, revoke it at the provider first, then push a
  new one.
- Remove keys you no longer want to serve by revoking them at the provider and
  withdrawing the matching offers.

## Not Yet Available

- **Clouds other than GCP.** Only the GCP base measurement is approved.
- **Cloud-account upstreams.** A relay cannot use a key from a cloud provider's
  hosted model service. Only makers called directly and the fixed attested
  hosts are permitted.
- **Resellers and aggregators** as an upstream.
- **Open entry.** Entry is by invitation, through a hotkey allowlist.
- **Final commands, image digest and compose file.** See the markers above.
