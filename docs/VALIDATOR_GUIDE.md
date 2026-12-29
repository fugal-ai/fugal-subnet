# Fugal Subnet — Validator Guide

Run a validator on the Fugal subnet. Validators verify TEE-attested proofs
from miners, compare every head on the same questions, and pay the champion
seat. **Validators never call models** — miners pay for their own inference
inside Intel TDX confidential VMs.

**Protocol v3 from block 9,527,760** (epoch 26466, ~2026-11-17 17:34 UTC),
release v0.5.0; the seat on odds from block 9,530,640 (~2026-11-18 03:10 UTC).
The blocks are compiled into v0.5.0: upgrade, fetch the embeddings file once
(`python -m fugal_subnet.embeddings_file fetch`), add the v0.5.0 image's
approved entry beside the current one, and restart before the block.

This guide describes **protocol v2**. Until the published activation block the
subnet scores by the v1 rules; the switch is the one procedure every validator
must perform, in "Protocol v2: flip procedure" below.

## What Validators Do

Epochs are aligned to chain blocks (`EPOCH_INTERVAL/12` blocks per epoch), so
every validator processes the same epoch on the same slice. Each epoch, your
validator:

1. Derives a nonce from the epoch **boundary block's** hash
2. Selects 300 questions by the published category quotas (40% knowledge,
   30% hard, 25% math, 5% instruction), then by benchmark share within each
3. Commits the question slice + grader hash (commit-reveal integrity)
4. Derives the epoch's exploration assignment from the same nonce
5. Reads every head commitment at the boundary block and the epoch's
   metagraph pinned to it
6. Queries all registered miners for TEE-attested benchmark proofs
7. Verifies each proof against every binding (see "TEE Proof Verification")
8. Builds the **shared grades**: one grade per (question, model) cell, the
   median across the coldkeys that routed there, so every head that chose the
   same model gets the same grade
9. Adds the epoch to the **comparison window** (the last 48 epochs) and runs
   the **seat decision**: hold, take, first, ghost or resume, by the paired
   net-value test against the champion (`docs/MINER_GUIDE.md`, "Scoring")
10. Pays the seat: 85% to the champion, 10% and 5% to the two before it, the
    rest to the burn UID; sets weights on-chain
11. Publishes the epoch reveal artifact (shared grades, the seat decision and
    its detail, every head's routing, the weights)
12. On the root: publishes the bytes of verified heads, by sha256: a seat
    holder's with the reveal that lists it, any other head 32 epochs after it
    first verified ("Published heads", below)

## Requirements

- Linux or WSL2
- Python 3.11-3.12
- CPU sufficient (no model inference required). **From v0.11.0 (protocol
  v5.1, block N)** a validator also runs the pinned 0.6B embedding model on
  CPU, for a few minutes per epoch, to embed that epoch's exam questions.
  Plan for about 4 GB of extra RAM while it embeds, so **8 GB on the host** (see "v0.11.0: live
  exam embeddings" below)
<!-- lane: exam (epoch embeddings): confirm RAM/time on the validator host -->

- TAO for subnet registration
- **At least `FUGAL_MIN_VALIDATOR_STAKE` (default 50) stake on the subnet,
  as the chain reports it for your UID: alpha on this subnet plus root TAO
  at the 0.18 root weight, after childkey inheritance, and a validator
  permit.** Neither alone qualifies. In `--live` a miner's axon (v0.11.0 and
  later) answers only hotkeys with a permit and at or above that floor; below it you receive no proofs and see "No valid
  proofs received" every epoch with no error on either side. The validator
  warns at startup when its own stake is below the floor
- Reliable server with good uptime

**No OpenRouter API key needed** — validators verify proofs, not call models.

## Setup

```bash
# Clone and install
git clone https://github.com/fugal-ai/fugal-subnet.git
cd fugal-subnet
python3 -m venv .venv
source .venv/bin/activate

# If cargo isn't installed (needed for bittensor build):
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"

# The DCAP verifier lives in the `tee` extra; --live refuses to start without it.
uv sync --locked --extra tee          # or: pip install -e ".[tee]"
```

## Step 1: Create a Wallet

```bash
btcli wallet create --wallet.name fugal_validator
btcli wallet create --wallet.name fugal_validator --wallet.hotkey default --type hotkey
```

## Step 2: Register on the Subnet

```bash
btcli subnet register \
  --netuid <NETUID> \
  --wallet.name fugal_validator \
  --wallet.hotkey default \
  --network finney
```

## Step 3: Run the Validator

```bash
python neurons/validator.py \
  --netuid <NETUID> \
  --network finney \
  --coldkey fugal_validator \
  --hotkey default \
  --live
```

Before that command can start on mainnet, four things must be true, and the
validator refuses to start until each is (deliberately — the alternative was a
validator that scored the whole field zero while looking healthy):

1. `FUGAL_TEE_MEASUREMENTS` holds at least one `<base>:<compose_hash>` entry
   from a signed release (`docs/APPROVED_ENTRY_ROTATION.md`).
2. `FUGAL_EPOCH_INTERVAL` equals the chain tempo × 12 s (**4320** for the
   default tempo of 360). Misaligned, some epochs' weights are overwritten
   before Yuma reads them, silently (`docs/MAINNET_LAUNCH.md` §2).
3. `data/reference_frame.json`, the hash-pinned bootstrap reference frame, is
   present in the checkout (or `FUGAL_FRAME_BOOTSTRAP` names a directory of
   published reveals to rebuild from). Under v2 the frame is published for
   information only; the check stays until protocol v1 is removed.
4. The token manifest shipped in the checkout is `reviewed`, not `candidate`
   (`docs/SUCCESS_CONTRACT.md`).
5. The pinned embeddings file (protocol v3) is fetched by the validator itself
   at startup when it is missing or does not match `config.EMBEDDINGS_SHA256`;
   it is written in place only if it matches. To fetch it ahead of a restart:

   ```bash
   .venv/bin/python -m fugal_subnet.embeddings_file fetch   # -> data/embeddings/pool_v3.npz
   ```

   `FUGAL_EMBEDDINGS_FILE` points elsewhere if you keep it on another disk. In
   Docker, keep `data/embeddings` on a volume so it survives a container restart.

### Upgrading (every release)

(Or let the opt-in auto-updater do these steps: "Auto-update (optional)" below.)

```bash
git pull                       # or check out the release tag
uv sync --locked --extra tee
uv run python neurons/validator.py --check   # optional: the startup checks, then exit (0 = ready)
sudo systemctl restart fugal-validator   # or restart your container
```

`--check` (with the same flags and environment as your service) runs every
startup check and prints the READY line without running an epoch, setting
weights or committing anything, so a problem shows before the restart.
Then check the startup log for one line:

```
READY: approved entries N (newest app-compose.frozen-<tag>-finney.json), v3 inputs ok (pool 48320, embeddings ok), archive ok, collateral ok, role follower (verified), v4 not scheduled
```

`NOT READY: …` names each missing item and the one command that fixes it.
Once a release schedules protocol v4 the line ends `v4 ok (block N, seed …,
mix …, list …, published seed … through e…, root hotkeys …, v4 digest …)`
(the published-set seed is the memorisation check's starting point; the
validator brings it forward by folding the public reveals after it, keeps it
beside its state as `<state>.published_v4.json`; the set advances only by the
root's reveals its commitments name at each boundary, so a root that is down
freezes it and nothing else; a validator that lost the file takes the snapshot
the named reveal names from the root's bucket, or reads every boundary from
the seed, about 1.4 MB a reveal: nothing to do by hand), or `v4 MISSING from block N
(runs v3 until then, stops there): …`: before the v4 block a missing v4
input never stops the validator (it runs v3 and says what is missing); at
the first v4 epoch a validator that still lacks it stops, and after the
block it refuses to start until it is fixed.
Nothing else is manual: the approved entries come from the frozen composes
committed in the release (`fugal_subnet/validator_setup.py`), the embeddings
file is fetched and verified, and on finney the archive and fallback endpoints
default to OpenTensor's when unset.

**v0.10.0 (mechanism 1 pays) timing:** update and restart (the commands
above) **before the activation block the release notice gives**
(`FINNEY_INFERENCE_LEDGER_ON_BLOCK` in `fugal_subnet/config.py`). Nothing to
set. From that block each epoch pays the gateway's signed ledger of the
previous epoch, read from `https://fugalai.com/ledger` and checked against the
ledger key the release pins ("Mechanism 1's scorer" below). Mechanism 0 is
unchanged.

- *How to tell it worked, before the block:* `--check` prints the same READY
  line as v0.9.0, a follower logs `fugal v0.10.0`, and the mechanism-1 line
  ends `burn-only (before_activation)` instead of `burn-only (not_scheduled)`.
- *From the block:* the mechanism-1 line names the ledger's epoch and the
  UIDs it paid, or `burn-only (...)` with the rule that refused the ledger.
  A ledger that is late is asked for again about every minute.
- *Something looks wrong:* set `FUGAL_INFERENCE_SCORER=burn` and restart
  (burn-only from the next step), and tell the owner. Not
  `FUGAL_INFERENCE_MECH1=0`.
- *Rollback:* check out v0.9.0 again and restart. That validator then burns
  mechanism 1 again; mechanism 0 is the same in both releases.

**Receipts release (relay 2.0) timing:** the release notice gives the
receipts activation block (`FINNEY_INFERENCE_RECEIPTS_ON_BLOCK`, an epoch
boundary). Update and restart before it; nothing to set. From that block the
validator also checks the signed relay receipts published with each ledger
and pays only receipt-backed earnings ("Receipts (relay 2.0)" below). It reads
the ledger from `https://api.fugalai.com/ledger` first and falls back to
`https://fugalai.com/ledger` (same bytes). **If you have not upgraded by the
block, your mechanism-1 weights stay identical to an upgraded validator's
whenever every receipt is valid**: the receipts change the result only when a
receipt is missing or does not verify, or when a ledger arrives late.

- *Before the block:* the mechanism-1 line is the same as on the release
  before; the receipts block is named in the release notice.
- *Rollback:* check out the release before the receipts release (the one you
  ran until then, not v0.9.0) and restart. Its mechanism-1 weights equal an
  upgraded validator's whenever every receipt is valid; it keeps paying
  mechanism 1 from the ledger, so nothing burns that would not.

**v0.9.0 (mechanism 1, switched off) timing:** update and restart (the
commands above) **at least 24 hours before the block the subnet owner adds
the second mechanism at**, as announced. Nothing to set. Mechanism 1 pays
nobody in this release: it ships no activation block, no ledger store and no
ledger key ("Mechanism 1's scorer" below).

- *How to tell it worked, today (one mechanism):* `--check` prints the same
  READY line as v0.8.1, and the service runs its epochs as before. A follower
  logs `fugal v0.9.0` in its `Following root:` line. The mechanism-1 step
  reads the mechanism count once an epoch and logs nothing above debug.
- *From the owner's change (two mechanisms):* once an epoch, after the
  router's weights, the journal shows `Mechanism 1 weights set: [<burn UID>]
  -> [1.0] (commit recorded; the weights apply at the reveal; burn-only
  (not_scheduled))`, and the same outcome is appended to `inference.jsonl`
  beside the epoch log. `Mechanism 1 weights NOT set (...)` names what
  failed; the step asks again about every minute and never holds up the
  router's epoch.
- *A validator not on v0.9.0 at the change* sets no mechanism-1 weights until
  it upgrades. Its mechanism 0 is not affected.
- *Rollback:* check out v0.8.1 again (`git checkout <v0.8.1 commit> && uv
  sync --locked --extra tee`, restart), or with auto-update see "Disable"
  below. Before the owner's change this is exactly the old behaviour. After
  it, the validator simply stops setting mechanism-1 weights; its last
  mechanism-1 vector (all burn) stays in force on chain. Mechanism 0 is the
  same in both releases, so a rollback does not split it.

**v0.7.0 (protocol v4) timing:** update and restart **before block
9,572,760** (the boundary of epoch 26591), at or after the merge that adds
the v0.7.0 frozen composes, so the v4 miner image is approved. Every
validator must run v0.7.0 before the root's first v4 commitment, which
older releases cannot read. `--check` should end `v4 ok (block 9572760, seed
a9fc6275, mix e2146137, list serial 1, published seed 2aa4da74 through
e00026509, root hotkeys 1, v4 digest ..., chain history: pinned reads N blocks back are served)`; `v4 MISSING`
names each fix, and the validator keeps running v3 until the block. Across
the block the validator reads the published set from that seed forward, one
pinned chain read per epoch since e00026509: keep the default archive
endpoint (or your own archive node) in `FUGAL_ARCHIVE_ENDPOINTS`. The
`chain history:` line checks three epochs back only. No new variable; the
seat and window start empty at the block.

**v0.6.0 (menu B) timing:** update and restart **before block 9,531,000**
(~2026-11-18 04:22 UTC), at or after the composes PR merge, so the new miner
image is approved; a validator still on v0.5.0 after the block keeps the old
menu and diverges. Running your own finney node (`--network ws://…`) is fine:
the release's entries and default endpoints follow the chain's genesis hash.

### v0.16.0: what changes for a validator (protocol v5.5, from block 9,720,360, epoch e00027001)

- **Upgrade at least 3 epochs before the block** (the first v5.5 exam is built two epochs
  ahead). `git pull` and restart; no environment change is needed.
- **No new backbone.** A second routing backbone is built into the release but off; exams
  are embedded on the current one, as before.
- From the block: answers capped at 2,048 tokens, exams up to 640 calls per hotkey, the seat
  restarts empty, and only miner images whose compose sets `FUGAL_V5_5_BLOCK` are approved.

### v0.13.0: what changes for a validator (protocol v5.2, from block 9,653,400, epoch e00026815)

v0.13.0 switches the subnet to protocol v5.2 at block 9,653,400. Until
that block it runs exactly as v0.12.x: every earlier epoch replays as
published. What the new rules are: "Protocol v5.2" below,
`docs/HOW_IT_WORKS.md` and `docs/INVARIANTS.md`.

- **Upgrade before the switch**, the usual way ("Upgrading" above). Aim for
  at least three hours before it. The root commits the new starting menu
  two epochs ahead of the switch, and a follower builds the first exam on
  that menu one epoch ahead of it, so a follower upgraded later than that
  voids its first exams. No new variable to set.
- **The READY line gains a part.** After the newest approved entry it says
  how many entries are approved from v5.2's first epoch:

  ```
  READY: approved entries N (newest app-compose.frozen-<tag>-finney.json), M of them from v5.2's first epoch e00026815, ...
  ```

  M is the number of entries whose frozen compose carries the v5.2 block.
  With none, the line is `NOT READY: no approved entry from v5.2's first
  epoch …: no frozen compose in this checkout sets FUGAL_V5_2_BLOCK; update
  the checkout to the release that ships the v5.2 image's composes (git
  pull), or set FUGAL_TEE_MEASUREMENTS`: from that epoch every proof would be
  refused.
- **Old images stop being approved at the switch.** An entry from a frozen
  compose that does not set `FUGAL_V5_2_BLOCK` is approved only for epochs
  before the switch; from it, a proof from that image is refused
  (`Unapproved application for this epoch`). The new image is approved
  before the switch too, so miners can move to it at any time once you have
  upgraded (`docs/APPROVED_ENTRY_ROTATION.md`).
- **Remove old entries from `FUGAL_TEE_MEASUREMENTS`.** Entries you name
  there are not cut at the switch. The validator names, at startup, any such
  entry whose compose lacks the v5.2 block. You do not need them: the code
  approves the old entries until the switch by itself.
- **The pool file is replaced once.** v5.2 asks every model the same
  questions in Fugal's own wording, and renders them from a stored pool
  that keeps each question's source row. At the first start of this
  release, a v5.1 pool file at the default path
  (`data/benchmarks/pool_v5.json.gz`) is moved to
  `pool_v5.pre-v52.json.gz`. The validator then first downloads the stored
  pool's public copy (`FUGAL_POOL_URL_V5`, by default
  `https://storage.googleapis.com/fugal-reveals/pools/v5/pool_v5_stored-<content hash>.json.gz`,
  about 38 MB) and keeps it only if it passes the same pinned-manifest checks
  as a pool built here; if the download fails or does not verify it is
  discarded and the stored pool is built from the pinned sources: about
  4 minutes, about 2.3 GB of RAM, about 3 GB of downloads unless they are
  cached. Either way the verified stored pool is written to the default path,
  so later starts read it (and verify it again) instead of fetching or
  building. A file you name yourself (`FUGAL_BENCHMARK_POOL_V5` or
  `FUGAL_POOL_FILE_V5`) that holds a v5.1 pool is refused, with what to do:
  remove it (and the variable) so the pool is fetched or built, or put the
  stored pool built by `scripts/build_pool_v5.py` there. Set
  `FUGAL_POOL_URL_V5=` (empty) to never download.
- **A follower that missed an epoch catches up in the next one.** A follower
  that did not run epoch E - 1 (a restart, a missed epoch) now waits after
  collecting E, polling the root's reveals until three quarters of the epoch,
  logs `Caught up: v5 state rebuilt from the root's reveal of epoch …`, and
  scores E. If the reveal has not come by then it logs `Catching up: the
  root's reveal of epoch … did not arrive by block …` and the epoch is not
  scored here (said before the work, not at its end); it rebuilds at the next
  epoch. A router epoch that fails after its weights deadline still sets
  mechanism 1's weights for the epoch the chain is in.
- **Followers' audit lines.** At the switch epoch the `menu_audit` in your
  reveal says `the re-seed epoch: every node runs on the pinned v5.2 seed`.
  From the next epoch the root prices models by RouterArena's rule and
  names the listing document its prices came from in its reveal (a
  `rule_listing` event). Your audit fetches that document by its sha256
  from the root's bucket (`<netuid>/rule_listings/<sha256>.json`),
  recomputes the prices and compares the menu as before. The audit's
  `rule_listing` field shows the hash it used, or says it had no bytes and
  audited with no rule prices.
- **What a validator still on v0.12.x sees at the switch.** The root's menu
  for that epoch is the pinned starting menu (serial 0). An old release
  cannot follow it: it refuses that menu, carries its old one and logs an
  `ALARM`. Miners' proofs name the new menu, so it refuses them. It keeps
  v5.1.1's seat rules, and its weights stop following the root's. Upgrade.
- **What to expect after the switch.** The seat state (holder, history,
  fallback) is kept, but grades start clean: nothing recorded before the
  switch is read. Nobody is paid while the bar warms up (at most 16
  epochs, about 19 hours), and then not until a router is proven against
  the bar: about a day without miner pay. The log's seat line shows event
  `warmup` meanwhile, and the whole miner weight of mechanism 0 burns.
  Mechanism 1 is not affected.

### v0.11.0: what changes for a validator (protocol v5.1, from block N)
<!-- lane: exam / cost / coverage: integrator fills N, file names and exact settings -->

- **The subnet resumes.** v0.10.1 paused miner pay. v0.11.0 scores and pays
  again from block N. Until N, v0.11.0 behaves exactly like the running
  release.
- **Live exam embeddings.** Exam questions are remixed every epoch, with
  multiple-choice options shuffled after routers are committed, so their
  embeddings cannot come from the pinned file. From block N:
  - The **root** embeds the epoch's exam candidates with the pinned 0.6B
    model and publishes the result (`70/<epoch_id>/emb.npz`) before its
    reveal. Its hash is in the exam spec.
  - **Every other validator** embeds the same texts itself, fetches the
    root's file, checks the two agree within the published tolerance, and
    then routes with the root's exact numbers.
  - A validator that cannot fetch the root's file, or finds it out of
    tolerance, **does not score that epoch**. It logs why, and does not
    drift onto a different result.
  - The model is the same pinned Qwen3-0.6B used everywhere else, with files
    checked by hash. It runs on CPU in float32, batch 1, on up to 4 threads:
    measured 6.4 minutes for a 212-question exam on 2 CPUs. Peak RAM while
    embedding is about 4.1 GB, released afterwards; **an 8 GB host is
    recommended** (the pool load also peaks at ~2 GB for ~15 s at startup).
- **v0.11.1 (from block 9,642,240, epoch e00026784):** dense coverage
  (every menu model answers the same few coverage questions each epoch; proof
  checks expect that layout), re-hosting a menu entry by proposal, and host
  service tiers (such as Gemini "flex") when the owner's signed list names them.
  Upgrade to v0.11.1 before that block. Nothing else to set.

### Minimum mainnet environment (finney, netuid 70)

> Everything a finney validator must set, in `/etc/fugal/validator.env`. The
> shipped example (`deploy/env/validator.env.example`) is pointed at the TEST
> network on purpose, so copying it unchanged runs against testnet with no
> error.
>
> ```
> FUGAL_NETWORK=finney
> FUGAL_NETUID=70
> FUGAL_EPOCH_INTERVAL=4320
> FUGAL_V2_ACTIVATION_BLOCK=9485640
> FUGAL_VALIDATOR_IP=<this host's public egress IPv4>
> FUGAL_STATE_PATH=/var/lib/fugal/validator_state.json
> FUGAL_EPOCH_DIR=/var/lib/fugal/epochs
> FUGAL_EPOCH_LOG_DIR=/var/lib/fugal
> ```
>
> - **Approved entries are not set by hand any more.** The validator approves
>   every frozen compose committed in its own checkout (minus any listed as
>   superseded), with the pinned base measurement. `FUGAL_TEE_MEASUREMENTS`
>   still adds entries if you set it; `FUGAL_APPROVED_FROM_CODE=0` uses it alone.
>   To check an entry against the signed release:
>   `python scripts/fetch_approved_entries.py --tag <image tag> --network finney`.
> - **Archive endpoint**: on finney, unset `FUGAL_ARCHIVE_ENDPOINTS` /
>   `FUGAL_FALLBACK_ENDPOINTS` default to `wss://archive.chain.opentensor.ai:443`
>   and `wss://entrypoint-finney.opentensor.ai:443`. Set them to use your own.
>   **What endpoint protocol v4 needs:** every v4 read of the chain is pinned
>   to a block (the root's commitments at each boundary, the join read 30
>   blocks before it). A node that is not an archive keeps only its last few
>   hundred blocks (finney's public entrypoint: about 256), so such a read is
>   read again from the archive endpoint (`FUGAL_ARCHIVE_ENDPOINTS` in order,
>   finney's public archive when unset; `fugal_subnet/chain_reads.py`) when the
>   node answers that the block's state is discarded. In steady state the reads are at most one epoch old. After
>   missed epochs, the published set and the menu re-anchor on the root's
>   newest snapshot and reveal where the endpoint no longer serves the
>   boundaries missed, which needs pinned reads three epochs back (about
>   1,100 blocks); the window's fill reads older reveals' hashes from the
>   follower sync's ledger and leaves an epoch it cannot verify unfilled.
>   Across the v4 activation the published set is read from the release's
>   seed, up to 150 epochs back: only an archive serves that. `--check` and
>   the READY line make one such read, back to the seed's boundary while the
>   activation is near, and say `chain history: pinned reads N blocks back are
>   served` or that it FAILED; a FAILED line before the block means this
>   validator will not read the published set at the block.
> - **`FUGAL_VALIDATOR_IP`**: `curl -s https://ifconfig.me` from this host.
> - **Nothing to set to follow the root.** A validator that is not the root
>   fetches the root's published reveals itself. Only the root sets
>   `FUGAL_ROOT=1`.
> - On finney the validator **refuses to start**, saying which, if
>   `FUGAL_V2_ACTIVATION_BLOCK` is unset or different, if no approved entry is
>   a v2 miner image, or if `FUGAL_VALIDATOR_IP` is not a public IPv4 address.
>   Each of these used to start, look healthy, and burn the validator's weight.
> - **What a healthy start logs**: one `READY: …` line (see "Upgrading" above),
>   and before it, in this order: `Approved entries: N`,
>   `Protocol v2 activation: boundary block 9485640`, `Consensus environment
>   digest: <16 hex>` (the same on every validator of one release),
>   `v2 role: follower of the reveals in …` (or `ROOT`), `validator IP <ip>
>   published on chain` (or `already on chain`), and then every epoch
>   `Following root: seat uid N (head …) …`.

### Test run (mock mode, test chain only)

`--mock` accepts unattested proofs and is **refused on finney**. To exercise
the loop against a test subnet before going live:

```bash
python neurons/validator.py \
  --netuid <NETUID> \
  --network test \
  --coldkey fugal_validator \
  --hotkey default \
  --mock \
  --once
```

`--once` exits after a single epoch.

### Running as a service

Use the unit and environment file in the repository rather than writing your
own: they carry the settings whose absence has failed before (`LimitNOFILE`
for the collateral fetch's descriptor leak, `EnvironmentFile` so approved
entries never appear in `ps`, `Restart=always` because state is persisted).

```bash
sudo cp deploy/systemd/fugal-validator.service /etc/systemd/system/
sudo install -D -m 0600 deploy/env/validator.env.example /etc/fugal/validator.env
sudoedit /etc/fugal/validator.env      # network, netuid, approved entries, epoch interval, bucket, paths
sudo systemctl daemon-reload && sudo systemctl enable --now fugal-validator
journalctl -u fugal-validator -f
```

Edit **every** value in the environment file; the example ships pointed at the
test network.

### Auto-update (optional)

An opt-in timer that does the "Upgrading" steps above for you when the project
publishes a signed validator release. If you do not install it, nothing changes.

**What it trusts.** Only an annotated git tag named `validator-vX.Y.Z` whose
SSH signature verifies against the release signers pinned **when you install
it** (a copy of `deploy/keys/allowed_signers` in
`/etc/fugal/autoupdate/allowed_signers`; the signers file in fetched code is
never read). The tag's own name must equal the ref's name, it must point at a
commit, nothing may follow the signature, and the version must be newer than
anything this host has run: it never downgrades or reinstalls. It makes no
network call except `git fetch` of those tags from the configured remote (and
the `uv sync` and `--check` it runs, as you would).

**What it does**, every 10 minutes (`deploy/autoupdate/fugal_autoupdate.py`):
stage the new release side by side in `/opt/fugal-releases/fugal-subnet-X.Y.Z`
(clone at the signed commit, copy `data/benchmarks/*.json.gz` and
`data/embeddings/*.npz` from the running directory, `uv sync --locked --extra
tee`, `neurons/validator.py --check` as the service user with
`/etc/fugal/validator.env`). Only on exit 0 (READY) does it switch, and only in
the idle part of an epoch, read from the journal: after `Weights set
successfully` and `Waiting for next epoch boundary`, or while `Waiting for
collection block` has more than 10 minutes left; never during collection or
scoring. The switch is a systemd drop-in
(`/etc/systemd/system/fugal-validator.service.d/50-fugal-autoupdate.conf`)
pointing `WorkingDirectory` and `ExecStart` at the new directory, then a
restart. If the READY line does not appear in the journal (20 minutes), it
restores the previous drop-in, restarts, and does not try that version again
until a newer one is published. It keeps the running and the previous release
directories and deletes older ones; your original checkout is never modified.
Budget disk for two more locked venvs (about 6 GB each without uv's hardlinks).

**Before installing:** the validator's state must live outside the code
directory (`FUGAL_STATE_PATH`, `FUGAL_EPOCH_DIR`, `FUGAL_EPOCH_LOG_DIR` set to
absolute paths, as in "Minimum mainnet environment"; it refuses otherwise),
your checkout should run the current release, and `uv` must be installed for
the service user.

```bash
cd /opt/fugal/fugal-subnet                       # the checkout the service runs
sudo deploy/autoupdate/install.sh                # pins the signers, prints their fingerprints
sudoedit /etc/fugal/autoupdate.conf              # only if your unit differs from the shipped one
sudo python3 /usr/local/lib/fugal-autoupdate/fugal_autoupdate.py status
journalctl -u fugal-autoupdate -f                # one line per action
```

Compare the printed fingerprints with `deploy/keys/README.md`. The first
install records the version in your checkout's `pyproject.toml` as the
baseline: only newer releases are installed (`--baseline X.Y.Z` to set it).
Re-running `install.sh` from a newer checkout updates the updater and re-pins
the signers; nothing else updates them.

- **Disable:** `sudo systemctl disable --now fugal-autoupdate.timer`. The
  validator keeps running the release it is on. To go back to your own
  checkout, bring it to at least that release, then
  `sudo rm /etc/systemd/system/fugal-validator.service.d/50-fugal-autoupdate.conf
  && sudo systemctl daemon-reload && sudo systemctl restart fugal-validator`.
- **A version that failed:** the log and `status` say why (the `--check` and
  `uv sync` output are in `/var/lib/fugal-autoupdate/`). After fixing the cause,
  `sudo python3 /usr/local/lib/fugal-autoupdate/fugal_autoupdate.py reset-failed`.
- With the timer on, `git pull` in your checkout no longer changes what runs.

#### pm2

If pm2 runs your validator instead of systemd, install with `--pm2` and the
process name (`pm2 ls`). Run it from the checkout the process runs, as root;
under nvm, pass pm2's path (sudo's PATH does not have it):

```bash
cd /root/.bittensor/subnets/fugal-subnet                 # the checkout pm2 runs
sudo deploy/autoupdate/install.sh --pm2 sn70-validator --pm2-user root \
     --pm2-bin "$(command -v pm2)"
sudo python3 /usr/local/lib/fugal-autoupdate/fugal_autoupdate.py status   # manager: pm2
```

**What it changes, once (adoption).** It reads the process from `pm2 jlist`
and:

- writes `/etc/fugal/validator.env` (mode 0600), if missing, from the
  process's environment (its variables, without the shell's and pm2's own; the
  names are printed, the values never). `FUGAL_STATE_PATH`, `FUGAL_EPOCH_DIR`
  and `FUGAL_EPOCH_LOG_DIR` must be absolute paths outside
  `/opt/fugal-releases`: if not, it stops and says what to set. Set them there,
  move the files in the idle part of an epoch, and run the install again;
- sets `base_dir`, `validator_args` and `service_user` in
  `/etc/fugal/autoupdate.conf` from the process (its directory, its arguments,
  its user);
- in the idle part of an epoch (`--now`: at once), after printing every
  command and asking (`--yes`: without asking), points the link
  `/opt/fugal-releases/current` at your checkout and re-creates the process
  through it with the same name, arguments and log files:
  `pm2 delete sn70-validator`, then `pm2 start
  /opt/fugal-releases/current/neurons/validator.py --name sn70-validator --cwd
  /opt/fugal-releases/current --interpreter
  /opt/fugal-releases/current/.venv/bin/python --output ... --error ... --
  <arguments>` with the environment file, then `pm2 save`. It waits for READY
  in pm2's log, keeps the old entry in
  `/var/lib/fugal-autoupdate/pm2-before-adopt-sn70-validator.json` and prints
  the command that undoes it. Other pm2 options the old process had (a memory
  limit, a restart delay) are not carried over: set them again.

**Each update** is staged and checked as above; the idle window and the READY
line are read from pm2's log files (`pm2 jlist`'s `pm_out_log_path` and
`pm_err_log_path`). The switch points the link at the new release (a new link
renamed over the old one) and runs `pm2 restart sn70-validator --update-env`
with `/etc/fugal/validator.env`; no READY within 20 minutes, or the process
stopping or crashing, points the link back and restarts. From adoption on,
change the validator's environment in `/etc/fugal/validator.env`, not in pm2:
each switch applies that file. A process that no longer runs through the link
(re-created by hand) is not switched; the log says so.

- **Disable:** `sudo systemctl disable --now fugal-autoupdate.timer`. pm2
  keeps running the release the link points at.
- **Back to your checkout:** bring it to at least that release, then
  `sudo ln -sfn /root/.bittensor/subnets/fugal-subnet /opt/fugal-releases/current
  && sudo pm2 restart sn70-validator`, or run the undo command printed at
  adoption to leave the link entirely.

**For the release signer.** After the release is merged, sign one tag on the
merged commit (its `pyproject.toml` version must equal the tag's), check it
with the updater's own verifier, and push it:

```bash
git -c gpg.format=ssh -c user.signingkey=$HOME/.ssh/fugal_release.pub \
    tag -s validator-vX.Y.Z -m "validator vX.Y.Z" <commit>
python3 deploy/autoupdate/fugal_autoupdate.py verify-tag validator-vX.Y.Z   # OK ... signed by ...
git -c gpg.ssh.allowedSignersFile=deploy/keys/allowed_signers tag -v validator-vX.Y.Z
git push origin validator-vX.Y.Z
```

A pushed tag reaches every auto-updating validator within about 10 minutes
plus one idle window, so push it only when the release is ready to run now
(for a release that must run before a block, early enough for the stragglers
to update by hand). Never move or re-sign a pushed `validator-v*` tag: a
validator that has it will not reinstall that version; publish the next patch
version instead.

### Version note (v0.12.2, nothing to set)

From v0.12.2 a validator writes the release it runs into its on-chain
commitment when it starts (the same Commitments field miners commit their head
to), so the owner and other validators can see who has upgraded:

    fugal-validator:0.12.2;auto=1

`auto=1` means the process runs from an auto-updater release directory
(`/opt/fugal-releases/fugal-subnet-X.Y.Z`, or a directory a
`50-fugal-autoupdate.conf` drop-in names as its `WorkingDirectory`); a hand-run
checkout writes `auto=0`. It is one transaction at startup, only when the note
differs from what the chain holds, and best effort: a failure (a rate limit, a
node that is down) is logged as `Version note: ...` and the validator starts
as it would have. It is never written by `--check` (so the auto-updater's
staging check writes nothing), in mock mode, by the root (its commitment is its
reveal pointer), by a hotkey this release names as a root hotkey, or by a
validator that publishes its own reveals (`FUGAL_REVEAL_BUCKET` set: its
commitment is its own reveal pointer). A commitment that holds anything other
than an older note is never overwritten.

Nothing scored reads it, and no reader of commitments can take it for a head,
a proposal, a join, a reveal or a schedule pointer (`docs/INVARIANTS.md`,
"Validator version note"; `tests/test_validator_note.py`). To see every
validator's note, stake and how long ago it last set weights (read-only, no
wallet):

```bash
uv run python scripts/validator_versions.py                    # finney, netuid 70
uv run python scripts/validator_versions.py --network test --netuid 552
```

A validator older than 0.12.2 shows `no note: older than 0.12.2`.

### The protocol schedule (nothing to set)

From the release that switches it on (`config.FINNEY_SCHEDULE_FROM_BLOCK`;
none yet), the block of a schedulable switch comes from a schedule the
release key signs rather than from a release
(`docs/decisions/SIGNED_SCHEDULE.md`). The root names it in its commitment;
your validator reads that pointer at every boundary, fetches the document by
its digest from the root's bucket, verifies the signature against the signers
in your checkout, and keeps the result beside its state
(`<state>.schedule.json`, documents in `<state>.schedule.d/`). A move needs no
upgrade, no restart and no environment change. Log lines start `Protocol
schedule:`; an `ERROR ... which no source serves` means the bucket did not
serve a named document: the schedule held still decides the next two epochs,
and the validator catches up once the document is served.

### Mechanism 1's scorer (nothing to set)

Mechanism 1 (inference) burns its whole weight until the release you run
says otherwise. When the owner turns the ledger scorer on, it is turned on by
a block shipped in a release (and, once the protocol schedule above is on, by
a block in a signed schedule): every validator on that release switches at
the same epoch, with the store URL and the ledger signing keys the release
compiles. **You install the release; nothing else.** No `FUGAL_INFERENCE_*`
variable is needed, and on finney none can turn the scorer on early, move its
block, or point it at another store or key: the validator ignores them there
and logs one warning naming each.

The one setting that matters is the emergency switch:
`FUGAL_INFERENCE_SCORER=burn` forces this validator to burn mechanism 1's
whole weight from its next step on, whatever the release says. It is honoured
on every network, finney included, because it can only reduce payouts; use it
when something looks wrong and tell the owner. Leave the variable unset
otherwise: unset follows the release. (`FUGAL_INFERENCE_MECH1=0` is **not**
the emergency switch: it stops submitting mechanism-1 weights at all, and the
last vector this validator submitted stays in force on chain and keeps
paying. A validator started that way while its last vector pays miners logs a
warning naming `FUGAL_INFERENCE_SCORER=burn`.)

Each epoch's choice is in the mechanism-1 log line and in `inference.jsonl`:
`burn-only (not_scheduled)` before any activation, `burn-only
(before_activation)` before the block, the ledger's vector from it,
`burn-only (deactivated)` after a stop, and `burn-only (operator_override)`
when you forced it.

**What the ledger scorer does each epoch** (from the activation block on).
In your epoch E it scores the gateway's ledger of epoch E-1. A ledger is
accepted only if its pool block is exactly the first block of epoch E (the
block the gateway reads the pool inputs at), so the validator reads the same
chain values there itself and requires them to match the ledger's; any other
block, a bad signature or a mismatched pool makes the epoch all-burn at once.
A ledger that is not published yet is not a failure: the validator submits
nothing and asks again about every minute (five blocks). If the ledger is
still not usable 30 blocks before the epoch's weights deadline (which is 5
blocks before the epoch ends), it submits all-burn once and stops asking, so
a ledger that never arrives does not leave the last epoch's weights paying.
Nothing here needs a setting.

### Receipts (relay 2.0)

Validator v0.17.0 carries receipt checking switched off:
`FINNEY_INFERENCE_RECEIPTS_ON_BLOCK` ships as None, so until a release sets it
every epoch is scored exactly as before, and the release that sets it names
the block. From that block each ledger epoch carries, beside the ledger files
the scorer already reads, a **receipt bundle**: every relay receipt behind the
epoch's earnings (`receipts.jsonl`), the attestation binding each relay's
signing key to its hotkey (`relays.jsonl`), and a manifest signed by the same
ledger key with the two files' hashes and **one Merkle root per miner**
(RFC 6962) over that miner's receipts. The validator:

1. checks the ledger exactly as before;
2. checks the bundle: sizes, hashes, the manifest signature, its link to the
   ledger manifest, sort order and every Merkle root, recomputed from the
   receipts. A bundle that fails any check backs nothing that epoch;
3. checks each relay's attestation (a real TDX quote on finney, bound to the
   hotkey and the signing key, with a measurement on the approved relay list
   and relay major version 2). A key that fails backs nothing;
4. checks each receipt's signature and its fields against the ledger (hotkey,
   epoch, request id, provider). A receipt that fails backs nothing; the
   others stand;
5. pays, per ledger row, the smaller of the row's earnings and the sum of its
   valid receipts. The weight formula is unchanged and the denominator is the
   ledger's own, so unbacked dollars burn. **When every receipt is valid the
   vector is identical to that of a validator without the release.**

**The approved relay list.** Relay images are approved by the release itself:
both GCP bases with the committed relay composes (relay image 3,
`deploy/relay/app-compose.frozen-2026-12-15-finney.json`, relay 2.0.0, and
relay image 4, `deploy/relay/app-compose.frozen-2026-12-29-finney.json`, relay
2.1.0, from the release that adds it). There
is no variable to set, and on finney `FUGAL_INFERENCE_TEE_MEASUREMENTS` is
ignored. The validator checks each relay key's attestation itself (Intel DCAP
and the GCP TPM quote, as for router proofs), so install the `tee` extra as
you already do for `--live`; once a receipts block is compiled, a validator
that cannot logs an error every epoch.

**A late ledger.** A ledger published too late for the next epoch is scored
one epoch later, together with the following ledger, each capped by its own
pool. A ledger is scored once at most: on time or one epoch late, never both
and never later. A validator without the release burns such an epoch.

**The ledger store.** The validator reads `https://api.fugalai.com/ledger`
first and `https://fugalai.com/ledger` if that store does not serve a ledger
that verifies.

**The ledger key.** The release may pin a next ledger signing key with its own
activation block, overlapping the current key by one epoch. A validator
without the release never trusts the new key, so a rotation happens only
after validators holding most of the stake have upgraded; the release notice
says when.

Log lines name the bundle's outcome per epoch, and `inference.jsonl` records
it beside the ledger outcome. Beyond the `tee` extra nothing here needs a
setting; `FUGAL_INFERENCE_SCORER=burn` stays the emergency switch.

**Mixed releases.** A validator on a release without the activation block
keeps burning mechanism 1 after it. Mechanism 1's weights then differ between
validators on the old release (all to the burn UID) and on the new one (the
ledger's vector) until everyone upgrades. Yuma consensus clips each miner to
what a stake majority gives it, so until validators holding most of the stake
upgrade, mechanism 1 stays close to all-burn, and a validator on the minority
side earns less of mechanism 1's dividends meanwhile. Mechanism 0 is not
affected either way: no
mechanism-0 score, reveal or consensus digest reads anything of mechanism 1.
With the opt-in auto-updater ("Auto-update" above) the gap is the time a
signed `validator-v*` tag takes to reach every host; without it, upgrade
before the block the release announces.

### Scheduling mechanism 1 (owner)

What the owner does, and nothing a validator does (`docs/INVARIANTS.md`, M5;
`fugal_subnet/inference/activation.py`):

- **Schedule an activation (by release).** In `fugal_subnet/config.py` set
  `FINNEY_INFERENCE_LEDGER_ON_BLOCK` (an epoch boundary after the upgrade
  deadline you announce), `FINNEY_INFERENCE_LEDGER_URL` (the gateway's
  https store) and `INFERENCE_LEDGER_KEYS` (the gateway's public key by key
  id, with `first_epoch` at or before the epoch before the activation epoch:
  the first ledger paid is that epoch's). `python
  scripts/check_safety_invariants.py` refuses a block that is not a boundary,
  an activation without a store or a covering key, and a shipped schedule
  that contradicts the compiled block. Cut the release and sign the
  `validator-v*` tag early enough for every validator to upgrade.
- **Schedule or move an activation (by signed schedule, once the protocol
  schedule is on).** Ship the store URL and the keys in a release with
  `FINNEY_INFERENCE_LEDGER_ON_BLOCK = None`; then draft a schedule that sets
  `inference_ledger_on` (`scripts/release.py schedule draft --set
  inference_ledger_on=<block>`; it warns that the name is not one of
  `config.SCHEDULE_SWITCHES`, which is expected: those are mechanism 0's),
  sign it and publish it as for any schedule. A
  block may be set, moved or removed only at least two epochs ahead, and not
  after it has passed. A block the release compiles cannot be moved by a
  schedule: the epoch burns on every validator if one tries.
- **Cancel or stop.** Before the block: a schedule without
  `inference_ledger_on` (if the schedule set it), or one that sets
  `inference_ledger_off` at or before it (which also cancels a compiled
  activation). After the block: a schedule (or a release) that sets
  `inference_ledger_off` / `FINNEY_INFERENCE_LEDGER_OFF_BLOCK` to a later
  boundary; from it every validator on the release burns again. In an
  emergency faster than two epochs, ask validators to set
  `FUGAL_INFERENCE_SCORER=burn` (honoured on every network; each validator
  submits the burn vector from its next step). Not `FUGAL_INFERENCE_MECH1=0`:
  that leaves each validator's last vector in force.
- **Rotate the ledger key.** Ship the next key in a release with a
  `first_epoch` in the future, and close the current key's window with
  `last_epoch` set to the epoch before it; have the gateway sign with the new
  key from that epoch. A ledger signed by a key outside its window is refused
  (that epoch burns), so a rotated-out key cannot pay anyone. A key whose
  window has not opened yet cannot either.

### Host reference

Measured on a validator host on 2026-11-03, so the numbers are a starting
point, not a floor.

- **Shape.** A 2 vCPU / 4 GB / 80 GB x86 cloud VM on Ubuntu 24.04 with
  Python 3.12. The validator verifies proofs and does
  arithmetic; it never runs the model. The locked venv is 5.7 GB on disk
  because `torch` is pinned from PyPI with its CUDA libraries, so give the
  disk 20 GB of headroom. 2 GB of swap is cheap insurance on a 4 GB box.
- **Users.** The service runs as a system user (`fugal`, no login shell
  access over SSH) that owns `/opt/fugal/fugal-subnet`, `/var/lib/fugal` and
  the wallet directory. A separate admin user holds the SSH key and `sudo`.
  The hotkey is regenerated on the host, as the service user, by the person
  who holds the words; it is never copied over the network.
- **Inbound.** The validator listens on nothing but SSH, so the host accepts
  **SSH only** (it records its egress IP on chain, `FUGAL_VALIDATOR_IP`, for
  miners' firewalls; nothing listens behind that record):
  provider firewall and host firewall (`ufw`) both deny everything else, root
  login and password authentication are off in `sshd`, `fail2ban` guards the
  SSH jail, and unattended security upgrades are on.
- **Outbound.** The chain endpoints (wss), the miners' axons (8091), the PCCS
  (`FUGAL_PCCS_URL`), Hugging Face for the benchmark datasets the pool is
  built from (not needed when a manifest-matching `pool.json.gz` is
  provided; the token manifest ships in the repo), GitHub and PyPI for the
  build, the reveal bucket, and the inference ledger store
  (`https://api.fugalai.com/ledger/...`, falling back to
  `https://fugalai.com/ledger/...`, HTTPS).
- **Reveal uploads.** `google-cloud-storage` is not in the lock, so
  `reveal_publisher` uses the `gcloud` CLI. Install it on the host and
  activate the bucket's writer service account **as the service user**
  (`gcloud auth activate-service-account --key-file=...`); the key file
  belongs to that user, mode 0600, and never enters the repo. Published heads
  use the same account and the same CLI (`gcloud storage cp --no-clobber`):
  it must be able to create objects under `heads/` in the bucket and to see
  whether one exists.
- **Archive endpoint per network.** `FUGAL_ARCHIVE_ENDPOINTS` must be on the
  same chain as `FUGAL_NETWORK`: a finney archive is the wrong chain for a
  testnet subnet. Probed from the host: `wss://test.finney.opentensor.ai:443`
  served state 100 000 blocks back in 1.6 s, and
  `wss://archive.chain.opentensor.ai:443` did the same on finney in 3.2 s.
  Switching a host from testnet to finney changes four values in
  `validator.env`: network, netuid, the archive endpoint, and the approved
  entry; `FUGAL_EXPLORE_FRACTION` is removed (a finney neuron refuses it).

### Hourly watch with an alert

`deploy/systemd/fugal-watch.timer` runs `scripts/watch_subnet.py` for one
epoch boundary every hour from the validator host and raises an alert when
any assertion fails or the run dies. The script's own epoch-interval default
is 3600 s; the wrapper passes `FUGAL_WATCH_EPOCH_INTERVAL` (4320) so it
watches the subnet's real boundaries.

```bash
sudo cp deploy/systemd/fugal-watch.{service,timer} /etc/systemd/system/
sudo install -m 0600 deploy/env/watch.env.example /etc/fugal/watch.env
sudoedit /etc/fugal/watch.env     # your hotkey, the epoch interval, the alert URL
sudo systemctl daemon-reload && sudo systemctl enable --now fugal-watch.timer
systemctl list-timers fugal-watch.timer
journalctl -t fugal-watch         # every FAIL, with or without an alert URL
```

`FUGAL_ALERT_URL` is an ntfy topic (`https://ntfy.sh/<topic>`, no account,
pushes to a phone) or a Discord channel webhook (`FUGAL_ALERT_KIND=discord`).
**ntfy topics are public: anyone who knows the name can read every alert, and
alerts carry the hostname and the FAIL lines.** Use a long random topic, for
example `fugal-` followed by 32 random characters, and treat it like a
password. For Telegram, create a bot with BotFather, send it one message, then
run `sudo deploy/systemd/fugal-alert-telegram-setup.sh` on the host: it asks
for the token without echo, finds the chat id, writes the three alert values
into `/etc/fugal/watch.env` and posts a test message. Left empty, failures go
to the journal only. A run waits until the current epoch is
`FUGAL_WATCH_SETTLE_BLOCKS` (340) blocks old, then judges it: a validator
sets weights only after collection (boundary + 180 blocks on a 360-block
epoch) and may spend up to its 1800 s (150-block) post-collection budget
first, so as late as about boundary + 330. A check made earlier reports "did
not set weights this epoch" for a healthy validator; 340 is about four
minutes before the next boundary. One run lasts at most one epoch, 72 minutes on a 4320 s
epoch; systemd does not start a second instance while one is active, so the
hourly tick simply skips. The alert URL (which carries the Telegram bot token)
reaches curl on stdin, never on its command line.

## Configuration

Operational settings are read from the environment (see `fugal_subnet/config.py`).
Constants that decide a score are **not** settable on a live validator: they
are consensus state, their values are in the digest every reveal carries, and
`--live` refuses to start if any of them is set in the environment
(`fingerprint.assert_environment`). They are listed separately below.

| Variable | Default | Description |
|----------|---------|-------------|
| `FUGAL_NETWORK` | `test` | Network: `finney`, `test`, `local` |
| `FUGAL_NETUID` | `1` | Subnet netuid |
| `FUGAL_EPOCH_INTERVAL` | `4320` when `FUGAL_NETWORK=finney`, else `3600` | Seconds between epochs. **Mainnet: 4320** (tempo 360 × 12 s); must equal tempo × 12 on every neuron. An explicit value always wins. A finney validator whose network comes only from `--network` (or a URL) with this unset is refused at startup with the fix; the startup log names the epoch length in use (`Epoch length: … s = … blocks`) |
| `FUGAL_V2_ACTIVATION_BLOCK` | unset | The epoch boundary block at which protocol v2 activates. A consensus input: identical on every validator, recorded in the consensus digest; refused at startup if it is not an epoch boundary. **Finney: 9485640**; a live finney validator with any other value, or none, is refused at startup. Elsewhere, unset means v1 forever. See "Protocol v2: flip procedure" |
| `FUGAL_TEE_MEASUREMENTS` | — | Comma-separated approved entries, each `<base_measurement>:<compose_hash>`. Required for `--live`, which refuses a bare base: one would accept any application on that image, and the application fixes the model upstream (see `deploy/dstack/README.md`) |
| `FUGAL_PCCS_URL` | `https://pccs.phala.network` | Where DCAP collateral is fetched. Not a trust root; point at a local caching proxy to remove the third party from the epoch path |
| `FUGAL_COLLATERAL_TIMEOUT` | `10` | Seconds one collateral fetch may take before the proof is recorded `unverifiable` |
| `FUGAL_COLLATERAL_EPOCH_BUDGET` | `600` | Seconds the whole verification phase may spend fetching collateral (I6) |
| `FUGAL_BENCHMARK_POOL` | — | Leave unset. A materialised pool file is accepted only if it matches the pinned manifest and the size floor; a non-pinned pool must declare `FUGAL_POOL_UNPINNED=1` and is for local rehearsals only |
| `FUGAL_VALIDATOR_IP` | — | This host's public egress IPv4: the address miners SEE your queries come from (`curl -s https://ifconfig.me` from this host; behind NAT, the NAT's address, and it must be a single stable one). Recorded on chain at startup (only when it changed) so miners can admit validators, and only validators, at their firewall (`scripts/axon_firewall.py`). Nothing listens on it. Unset: miners that firewall their axon cannot be reached by this validator, so **a live finney validator without a public IPv4 here is refused at startup** |
| `FUGAL_REVEAL_BUCKET` | — | Public-read GCS bucket each epoch's `reveal.json` is published to, after the weight commit-reveal window, with its sha256 committed on chain by this hotkey (`reveal:<epoch_id>:<sha256>`). Unset: reveals stay on local disk. The ROOT must set it (the other validators read its reveals); for any other validator it is optional |
| `FUGAL_ROOT` | unset | `1` on the ROOT validator only (the subnet owner's): it follows nobody. Unset, a validator is the root only if its `FUGAL_REVEAL_BUCKET` is the reference bucket. `0` makes even that validator a follower, for a root that is recovering lost state (see "The root"). Any value other than `1`, `true`, `yes`, `0`, `false`, `no` is refused at startup |
| `FUGAL_REFERENCE_BUCKET` | finney: `fugal-reveals` | The root's public reveal bucket a follower fetches from. Built in on finney; set it on a testnet that has a root |
| `FUGAL_ROOT_HOTKEY` | finney: the root's hotkey (built in) | The root validator's hotkey. A follower verifies every reveal it fetches against this hotkey's on-chain reveal commitment. Built in on finney, where any other value is refused at startup; set it on a testnet that has a root (unset there: fetched reveals are not verified, with a warning) |
| `FUGAL_PUBLISH_HEADS` | unset (the root publishes) | Whether this validator uploads the heads it verified to its reveal bucket, by sha256, with or after the reveal that lists them ("Published heads"). Unset: only the ROOT does. `1`: this validator does too (it needs `FUGAL_REVEAL_BUCKET`). `0`: off, the root included. Operational: no reveal, hash or score changes either way. Any other value is refused at startup |
| `FUGAL_PUBLISH_HEADS_AFTER_EPOCHS` | `32` | When a head that has never held a seat is published: this many epochs after the epoch it first verified in (32 is about 38 hours). A head that holds or has held a seat is published with the reveal that lists it, whatever this is. `0`: every head with the first reveal that lists it. Operational, like `FUGAL_PUBLISH_HEADS`; a negative or non-numeric value is refused at startup |
| `FUGAL_REVEAL_DELAY_EPOCHS` | `0` (read from chain) | Epochs to hold a reveal before publishing; the chain's commit-reveal period when enabled, else 1 |
| `FUGAL_FRAME_BOOTSTRAP` | — | **Not needed on a follower any more**: it fetches the root's reveals itself. Still honoured: a directory of a reference validator's reveals that the operator keeps in sync, used as the v2 reference in place of the built-in fetch. On a root, a directory of its own (or a peer's) published reveals to rebuild lost state from at startup |
| `FUGAL_POOL_FILE` | `data/benchmarks/pool.json.gz` | Where the materialised pool built by `scripts/export_pool.py` is looked for; verified against the manifest on load |
| `FUGAL_POOL_FILE_V2` | `data/benchmarks/pool_v2.json.gz` | The same for the protocol v2 pool (`scripts/export_pool.py --protocol 2`). Place it before setting `FUGAL_V2_ACTIVATION_BLOCK`: with the block set the validator loads the v2 pool at startup, and in `--live` refuses to start if it cannot |
| `FUGAL_ARCHIVE_ENDPOINTS` | — | Comma-separated archive-capable subtensor endpoints. **Set it on mainnet**: the validator pins reads to the boundary and collection blocks, and a non-archive node refuses blocks older than ~300 |
| `FUGAL_FALLBACK_ENDPOINTS` | — | Comma-separated endpoints the SDK falls back to when the primary drops |
| `FUGAL_WEIGHTS_SET_RETRIES` | `3` | In-epoch re-submits of `set_weights` after a failure, while blocks remain and the rate limit allows |
| `FUGAL_INFERENCE_MECH1` | `1` | Whether the validator also sets its mechanism-1 (inference) weights when the subnet runs two or more mechanisms, once an epoch, after the router's epoch has ended, with the scorer the release selects ("Mechanism 1's scorer" above). Does nothing while the subnet runs one mechanism. `0` switches the step off without a downgrade, and then **the last mechanism-1 vector this validator submitted stays in force on chain and keeps paying**: off is not the emergency switch. **In an emergency, leave this on and set `FUGAL_INFERENCE_SCORER=burn`**: each epoch's vector is then the burn vector. A validator started with this at `0` while its last submitted vector pays miners logs a warning saying so. Operational: no router score, reveal or digest reads it. Outcomes other than "nothing to do" are appended to `inference.jsonl` beside the epoch log |
| `FUGAL_INFERENCE_SCORER` | unset | **Leave it unset**: mechanism 1's scorer follows the release (burn-only until a release's activation block; "Mechanism 1's scorer" above). `burn`: **the emergency switch**, honoured on every network, finney included: this validator's mechanism-1 vector is the burn vector from the next step on, whatever the release says. `ledger`: off finney only, the ledger scorer from block 0 (a rehearsal); ignored on finney. Any other value is unset. Operational, in no consensus digest |
| `FUGAL_INFERENCE_LEDGER_URL` | — | Off finney only: the https base URL the ledger is read from (`<url>/inference/v1/<epoch id>/`). **Ignored on finney**, where the release compiles the store |
| `FUGAL_INFERENCE_LEDGER_KEYS` | — | Off finney only: `key_id=<64 hex>[:<first epoch>[:<last epoch>]][,…]`, ed25519 ledger signing keys for a rehearsal. **Ignored on finney** (and whenever the chain's genesis hash cannot be read), where only the keys compiled into the release count |
| `FUGAL_INFERENCE_LEDGER_ON_BLOCK` / `FUGAL_INFERENCE_LEDGER_OFF_BLOCK` | — | Off finney only: the epoch-boundary blocks the ledger scorer is on from and off from on a test or local chain (digits only; anything else burns). **Ignored on finney**, where the release compiles them |
| `FUGAL_COLLATERAL_MAX_TIMEOUTS` | `10` | Consecutive abandoned collateral fetches before the validator stops dialling the PCCS for the epoch |
| `FUGAL_STATE_PATH` | `results/success-v1/validator_state.json` | Persisted scoring state. Put it on durable disk |
| `FUGAL_EPOCH_DIR` | `results/success-v1/epochs` | Where each epoch's `reveal.json` is written |
| `FUGAL_EPOCH_LOG_DIR` | `results` | Where `epoch_logs/` is written |
| `FUGAL_LAMBDA` | `2.0` | Legacy preference-training knob only. Benchmark routing uses the success contract's fixed λ=1 (`fugal_subnet/routing_protocol.py`) |
| `LOG_LEVEL` | `INFO` | Logging level |

**Consensus constants — read-only on mainnet.** Shown so you know what the
digest covers. Setting any of them makes a neuron refuse to start on finney
(identified by genesis hash, as `--mock` is); on a test or local chain it
starts with a warning naming the override, which is how the netuid-552
warm-up runs `FUGAL_EXPLORE_FRACTION=0.5` on every neuron.

| Variable | Value | What it decides |
|----------|-------|-----------------|
| `FUGAL_SLICE_SIZE` | `300` | Questions per epoch |
| `FUGAL_SLICE_SHARE_FACTOR` | `1.5` | Cap on a benchmark's share of the slice relative to its share of the pool |
| `FUGAL_COLLECT_FRACTION` | `0.5` | How far into the epoch proofs are collected |
| `FUGAL_EXPLORE_FRACTION` | `0.05` | Exploration quota, as a fraction of the slice (the testnet warm-up sets `0.5` on every neuron, miners' compose included) |
| `FUGAL_REQUIRE_COMMITMENT` | `1` | Require on-chain commitment before scoring |
| `FUGAL_EVIDENCE_HALF_LIFE` | `200` | EWMA decay half-life for evidence accumulation |
| `FUGAL_FRAME_HALF_LIFE` | `500` | Reference-frame decay half-life, in epochs |
| `FUGAL_FRAME_PRIOR_STRENGTH` | `20` | Frame prior strength, in pseudo-observations |
| `FUGAL_FRONTIER_MIN_TRIALS` | `300` | Distinct exploration observations per hull model before the frontier pays in full |
| `FUGAL_BURN_IN_QUESTIONS` | `3000` | Scored questions before a fresh head reaches full score (v1) |
| `FUGAL_V2_BURN_IN_QUESTIONS` | `1500` | Scored questions since the last reset or miss before a head can take a v2 seat (E'') |
| `FUGAL_WILSON_CONFIDENCE` | `0.95` | Wilson LCB confidence level |
| `FUGAL_SCORE_QUALITY_FLOOR` | `0.8` | Share of the frontier's best accuracy below which a head scores zero |
| `FUGAL_MAX_WEIGHT_DELTA` | `0.3` | Max weight change per UID per epoch |
| `FUGAL_CHAMPION_WINDOW_EPOCHS` | `48` | Epochs in the v2 comparison window |
| `FUGAL_CHAMPION_ACCURACY_VALUE` | `30` | One extra correct answer is worth this many questions of the anchor's spend (V) |
| `FUGAL_CHAMPION_ANCHOR_MODEL` | `anthropic/claude-fable-5.1` | The model whose expected spend per question prices V |
| `FUGAL_CHAMPION_HARD_WEIGHT` | `2` | Weight of a `hard`-category question in the net-value test |
| `FUGAL_CHAMPION_MARGIN` | `0.2` | NV points a challenger's lower bound must clear to take the seat |
| `FUGAL_CHAMPION_CONFIDENCE` | `0.99` | One-sided confidence of the paired bootstrap lower bound |
| `FUGAL_CHAMPION_BOOTSTRAP_RESAMPLES` | `2000` | Resamples in the paired bootstrap |
| `FUGAL_CHAMPION_MIN_PAIRED_QUESTIONS` | `1500` | Paired questions a take needs |
| `FUGAL_CHAMPION_MIN_ACCURACY` | `0.30` | Window-accuracy floor to take or hold a seat, or be paid as a former champion |
| `FUGAL_CHAMPION_HARD_GATE_MIN_QUESTIONS` | `100` | Hard questions in the window before the hard-accuracy gate applies |
| `FUGAL_CHAMPION_TIME_GATE_FACTOR` | `2` | Per-call time gate (not applied at launch) |
| `FUGAL_CHAMPION_GHOST_OFF` / `_RETIRE` | `3` / `24` | Epochs a missed / retired champion's ghost bar stands |
| `FUGAL_CHAMPION_CONFIRM_QUESTIONS` | `1500` | Fresh questions (drawn after its first pass) a challenger must pass the take test on again before it takes a settled champion's seat. From the confirmation activation block |
| `FUGAL_CHAMPION_CONFIRM_OPEN_EPOCHS` | `5` | Epochs after a seat is filled from empty during which it can still be taken by the plain test |
| `FUGAL_CHAMPION_GHOST_RETIRE_CONFIRM` | `8` | Epochs a retired champion's ghost bar stands from the confirmation activation block (instead of 24) |
| `FUGAL_PAYOUT_SEAT_SHARES` | `0.85,0.10,0.05` | The miner share across the champion and the two before it |
| dedup, exploration-integrity and head-bound constants | see `config.py` | `FUGAL_DEDUP_*`, `FUGAL_EXPLORE_*`, `FUGAL_HEAD_*`, `FUGAL_POOL_MIN_SIZE`, `FUGAL_MODEL_PRICES` |

### CLI options

| Flag | Default | Description |
|------|---------|-------------|
| `--network` | `test` | Network: `finney`, `test`, `local` |
| `--netuid` | `1` | Subnet netuid |
| `--coldkey` | `default` | Wallet coldkey name |
| `--hotkey` | `default` | Hotkey name |
| `--once` | off | Run one epoch and exit |
| `--live/--mock` | `--live` | Live (default, requires real TDX) or mock (accepts unattested proofs; refused on finney) |
| `--wallet-path` | SDK default | Bittensor wallet root directory |
| `--log-level` | `INFO` | Logging level |

## TEE Proof Verification

When a miner submits a proof, the validator checks:

1. **DCAP Attestation** — The TDX quote is cryptographically verified against
   Intel's DCAP infrastructure. The quote proves the benchmark ran inside a
   genuine Intel TDX confidential VM.

2. **Measurement Match** — `measurement_id(quote)` — sha256 over the quote's
   MRTD, RTMR1 and RTMR2, which the CPU fills in and Intel's signature covers —
   must be the base half of an approved entry, and the `compose-hash` event
   replayed out of the quote's RTMR3 log must be that entry's application half.
   RTMR0 is excluded because it records host-chosen virtual hardware and would
   fork the approved list by instance size.

   This deliberately does **not** use the proof's `source_hash` field. DCAP
   proves the hardware is real; it says nothing about the code inside it, so an
   attacker with a genuine TDX machine can run a modified harness and still
   produce a valid quote. What distinguishes them is the measurement register,
   which they cannot choose — unlike a field the workload writes about itself.

3. **Report Data Binding** — The proof's content hash is embedded in the TDX
   quote's `report_data` field. Tampering with any proof field after attestation
   invalidates the binding.

4. **Nonce and Questions** — The proof's nonce and questions hash must match
   this epoch's. Prevents replay across epochs.

5. **Assigned Slice** — The result question ids must equal the assigned slice
   exactly. The questions hash is a public value, so matching it proves nothing
   on its own: a miner can copy it while grading an easier set of its own
   choosing.

6. **Exploration Set** — Every nonce-assigned exploration question must be
   present and routed to the model the nonce assigned. Exploration costs the
   miner money and earns it nothing directly, so rejection is the only thing
   that makes it happen.

7. **Committed Head** — `proof.weights_hash` must equal the on-chain commitment
   *and* the sha256 of the head shipped in the bundle. Otherwise a miner
   commits one head, runs another, and keeps a stable evidence key while
   swapping heads every epoch.

8. **Advertised Bundle** — The downloaded proof must hash to the `proof_hash`
   the miner advertised over its axon.

9. **Cost Consistency** — Per-question and per-model costs must both reconcile
   with the attested total. This is a **rejection**, not a warning: understating
   the total lowers the miner's cost per question and so its frontier reference, and under real attestation every
   figure comes from the same metered image, so an inconsistency means the proof
   is not what it claims to be.

## Monitoring

### Epoch logs

Structured JSONL logs are written to `results/epoch_logs/`. Each entry includes:

- Epoch ID, block hash and protocol version
- Number of miners queried; valid, invalid and `unverifiable` proofs; per-UID
  failed-call counts
- `collection`: for every UID with a head committed at the boundary (and any
  UID that answered), how the query to its axon ended (the status and the
  seconds it took) and what became of its proof (`valid`, `invalid`,
  `unverifiable`, `absent`). The console says the same in one line per epoch:
  `Collection: 256 queried; 14 valid, 0 invalid, 0 unverifiable, 242 absent.
  Committed miners without a valid proof (2): uid 128 (absent; query 408
  Timeout after 120.0s), …`. This is what answers a miner who asks whether
  it was never reached, was slow, or was refused
- The seat event (`first`, `hold`, `take`, `ghost`, `empty`), the champion,
  the former champions, and the comparison detail per head (which gate
  failed, or the NV and its lower bound against the champion)
- Weight assignments (at most three miner UIDs plus the burn UID)
- Whether the metagraph was read pinned to the boundary block or fell back to
  the live one (`metagraph_unpinned`)
- Anomaly flags
- Phase timing breakdown
- Commit-reveal verification status

### Published heads

The root publishes the bytes of every head it verified, so the product (and
anyone else) can fetch the champion's head from a public place. Nothing to
set on the root beyond what reveals already need; on any other validator it
is off unless `FUGAL_PUBLISH_HEADS=1`.

    gs://<bucket>/heads/<netuid>/<sha256>.npz      the head, as the miner served it
    gs://<bucket>/<netuid>/<epoch_id>/heads.json   beside the reveal: where each of its heads is

- **When.** Never before the reveal that lists a head is published (one
  epoch later at the current commit-reveal period), and then:
  - a head that **holds or has held a seat** (the champion, the former
    champions in the seat's history, a champion's ghost) goes up with that
    reveal;
  - **any other verified head** goes up once it is
    `FUGAL_PUBLISH_HEADS_AFTER_EPOCHS` epochs (default 32, about 38 hours)
    past the epoch this validator first verified it in, with that epoch's
    reveal or the next one published, whether or not it is still served.
    `0` publishes every head with the first reveal that lists it.

  The startup log says `Verified heads publish to gs://…/heads/<netuid>/ by
  sha256: a seat holder's with the reveal that lists it, any other head N
  epoch(s) after it first verified`; each epoch logs `Heads for publication:
  N new, …` after verification, `Epoch e…: N head(s) public by hash, K not
  yet due, M not held here` when an epoch's list is up, and `Head … is past
  its hold and public by hash` for a head published after it stopped being
  served. The hold counts from the first epoch a head is verified in after
  this is switched on (or after the outbox is lost): later than the rule
  allows at worst, never earlier.
- **What.** Only heads that verified, at most `HEAD_MAX_BYTES` each, whose
  bytes still match their hash. Until they are sent they wait in
  `head-outbox/` beside `FUGAL_EPOCH_DIR` (private, 0700; at most 4,096
  heads, each with the epoch it first verified in). Keep it on durable disk
  with the epoch directory. The private archive (`FUGAL_HEAD_ARCHIVE_DIR`) is separate and is
  never uploaded. Existing objects are never overwritten.
- **If the bucket fails.** Nothing else is affected. Uploading is the last
  step of an epoch, after the weights, the reveal and the saved state, and it
  is given 120 seconds. A failure is a WARNING (`Head … not published
  (<error type>); will retry`, or `Head publication used its whole time
  budget`), the heads stay in the outbox, and they are retried every epoch.
  An epoch whose heads never all went up is dropped after 20 epochs; a head
  that is still served goes up with a later reveal.
- **`heads.json`** lists, per head hash of that reveal that is public, the
  object's name, its `gs://` URL and its size (`heads`); the hashes that are
  verified but not due yet, each with the index of the epoch from whose
  reveal it is due (`not_yet_due`; the object appears at the same path
  then); the hold in force (`hold_epochs`); and `unavailable`: hashes the
  reveal lists that this validator holds no bytes for (verified before
  publication was switched on, or dropped from a full outbox). It is not in
  the reveal, so reveals are identical whether or not a validator publishes
  heads, and whatever its hold.
- **Reading one.** `https://storage.googleapis.com/<bucket>/heads/<netuid>/<sha256>.npz`.
  The store is not trusted: check that the sha256 of the bytes is the hash the
  reveal names (`fugal_subnet.reveal_sync.fetch_head` does), and load them
  with pickle disabled, `np.load(..., allow_pickle=False)`
  (`fugal_subnet.head_eval.load_head_from_npz` does, with the size limits).

Tell miners before switching it on for the first time: their verified heads
become public, a seat holder's at once and the others after the hold
(docs/MINER_GUIDE.md, "Reading the published reveals").

### Anomaly detection

The validator automatically flags:

- Epochs where no miners respond
- Weight concentration (>80% of weight on one miner)
- Suspiciously uniform accuracy
- Commit-reveal verification failures

## Safety Features

- **Zero validator spend** — validators verify proofs, never call models
- **TEE attestation** — hardware-attested proofs prevent result fabrication
- **Measurement pinning** — only approved runtime images are accepted
- **One seat, no margin to hold it** — a champion keeps the seat unless a
  challenger is measurably better on the same questions (99% lower bound of
  net value above the margin, over at least 1,500 paired questions), so the
  seat cannot change hands on noise
- **The copy rule** — a head belongs to the coldkey that first committed it;
  the same bytes under another coldkey are an exact copy and earn nothing; a
  junior head must also beat every senior seat holder by the margin
- **The E″ miss rule** — a missed epoch decays a head's evidence and restarts
  its burn-in; selective publication (skip bad epochs) is penalized
- **Weight capping** — weights change at most ±0.3 per UID per epoch (not
  under protocol v4; below)
- **Commit-reveal** — questions committed before miner queries
- **State persistence** — scoring state, the seat and the comparison window
  survive restarts; a lost window is rebuilt from published reveals
- **Seniority from chain** — the first commitment block, read at the epoch
  boundary; commitments at or before the activation block tie and are ordered
  by a salted hash, so nothing can be gamed by committing early

## Protocol v4: the seat (from block 9,572,760, epoch 26591)

From a v4 activation block (`docs/decisions/SEAT_MINIMAL_V4.md`; the rules
are `fugal_subnet/seat_v4.py`) your validator decides the seat by three
rules on one statistical bound, each a pure function of published data:

- **The bar** is the seat holder while it was verified (on its exploration
  proof alone) in this epoch or one of the two before it, the reference R
  does not beat it
  on odds, and the memorisation check does not refuse it; otherwise R, and
  the seat is open.
- **A head takes the seat** when it beats the bar on odds by 0.1 Brier
  points (rule A, at least 300 labels drawn after both heads were
  committed and supplied by neither head's operator, the bound tuned to 100),
  its one-epoch challenge (500 or 1,000 questions of the epoch's list, its
  picks and the holder's where they differ, every pick recomputed here from
  the heads and the holder the root's reveal of two epochs back names) is
  not shown to be more than 1.5 points worse than the holder's (rule B, 500
  items of its unbroken run of challenge epochs), and it
  beats on odds every earlier head still in the race (rule C, by first
  commit, R the earliest). Of those, the one committed last takes the seat;
  if none qualifies the holder keeps it, even unpaid, so the seat is never
  emptied without a replacement.
- **The holder's head.** Checking a challenge needs the holder's bytes. Your
  validator takes them from what it holds (the heads verified this epoch,
  its replay store), then from the bytes miners served this epoch, then
  from the root's head publication (which publishes a holder, and a
  holder's successor, with the reveal that names it). If none has them it
  logs an error and does not score that epoch rather than guess; it scores
  the next one normally.
- **New entries.** A proposal a miner commits on chain joins at the next
  boundary as a provisional entry; for two epochs its labels score no head
  and its calls are outside the failure bound, then the gates make it full
  or retire it. From full, a head without its row is scored at odds 0 on it
  from the start of its line (a successor that adds the row later keeps
  those epochs at odds 0). A follower audits the root's joins
  (`join_audit` in its reveal; an ALARM line on a difference).
- **Pay** is 85 / 10 / 5 over the holder and the two holders before it,
  each seat paid only while its head is verified (the holder on its
  exploration alone), R does not beat it and the memorisation check does not refuse it;
  an unpaid former holder's share goes to the holder and an unpaid holder's
  share burns.
- **What no longer runs under v4**: the bootstrap, the confirmation phase,
  ghosts, burn-in, the high-water marks, the accuracy floor, the senior bars
  as a separate rule, v1 dedup, the frame and agreement detectors, and the
  ±0.3 weight cap (Yuma's stake-weighted consensus clips a validator that
  diverges). A head adding a row for a new entry from the same hotkey and
  coldkey, every existing row unchanged, keeps its place (succession).
- **What to watch.** The log line `v4 seat: <event>, holder ..., bar ...,
  paid ...` each epoch; the reveal's `seat_v4` block (each head's standing,
  its bounds and the reasons it did not qualify) and `v2_state.seat` (the
  seat state, which a rebuild from the root's reveals reproduces). At the
  activation the seat is empty and the miner share burns for about five
  epochs, until the first head qualifies.

## Protocol v4: new menu entries (from block 9,572,760, epoch 26591)

Under protocol v4 a miner proposes a menu entry by committing the hash of a
small proposal document beside its head and serving the document from its
axon (`docs/decisions/FAST_CROWN_V4.md` 18). Nothing to configure; what each
validator does:

- **The root validator**, each epoch after setting weights and before writing
  its reveal, waits for the block about 30 blocks before the next boundary
  (`chain_proposals.read_block`), reads every commitment there, fetches each
  proposal document from its miner's axon (miners must admit it: the same
  firewall rule as for proofs) and each model's public listing, admits by
  the compiled rules, publishes the join delta to its reveal bucket, and
  commits a second commitment field `join:<epoch>:<sha256>` beside its
  reveal pointer before the boundary. Late, it commits nothing: the
  proposals wait for the next boundary. Its state keeps
  `<state>.menu/joins.json`.
- **Every validator** reads the root's join pointer at the boundary, fetches
  the delta by hash, checks it (the admission re-run on its own contents)
  and runs the epoch on the base menu plus the delta's entries, which are
  provisional for two epochs: every miner's exploration is aimed at them
  and their labels score no head. The step scoring the join epoch makes
  each full or retires it. A follower also recomputes the admission from
  its own chain read and fetches and publishes the differences in its
  reveal (`join_audit`); a difference logs `ALARM`, like the menu audit.
- **What to watch.** `join_audit` in your reveals (empty differences), the
  root's `Joins for epoch N committed: A admitted of C considered`, and an
  `ALARM` on a delta the check refuses (every node then runs the base menu).

## Protocol v5 (from block 9,585,720, epoch e00026627)

**v0.8.1 (tonight, by ~03:00 ET Thu; fix from block 9,587,520):** update and
restart (`git pull && uv sync --locked --extra tee`, `--check`, restart).
From that block v5 records a head's raw commitment block, so the seat can
fill (CHANGELOG 0.8.1). Nothing to set: approved entries, embeddings and the
archive endpoint come from the release.

v0.8.0 switches finney to protocol v5 at block 9,585,720; until then
everything runs v4. Design record: `docs/decisions/ARENA_V5.md`.

**Upgrade before the block**, the usual way:

```bash
git pull                       # or check out the release tag
uv sync --locked --extra tee
uv run python neurons/validator.py --check
sudo systemctl restart fugal-validator
```

Every validator must run v0.8.0 before the block: an older release keeps
scoring v4 and its weights diverge from every v5 validator's. No new
variable. Keep an archive endpoint behind the connection
(`FUGAL_ARCHIVE_ENDPOINTS`, default finney's public archive): a follower
reads the root's reveal of two epochs back for the exam spec and the
window, and that state is older than the default endpoint keeps.

**What a v5 epoch does.**

1. Reads each verified proof's exam votes and coverage votes; a coldkey
   whose exam votes stray from the other coldkeys' on the same cells is
   flagged and its votes count nowhere that epoch.
2. Recomputes the exam spec the root published for this epoch (two epochs
   ago) from the same inputs; if its own spec differs, that epoch's exam is
   void here (logged) and nobody is scored on it.
3. Picks B*, the best full menu entry by RouterArena's score on the
   window's coverage votes.
4. Decides the seat (`v5 seat: <event>, holder …, history …, paid …, B* …`
   in the log) and sets the weights; a seat that does not beat B* burns.
5. As the root, builds and publishes the spec of epoch + 2.

**What to watch.** From the block each epoch line reads
`=== Epoch eN (…, protocol v5) ===`. The first two v5 epochs are coverage
only and burn; the first exam is the third; no seat fills before about 21
epochs (B* is compared on 100 questions an epoch, the bound needs 2,000).
The reveal carries `seat_v5`, `votes_v5`, `baseline_v5`, `heads_v5` and,
on the root, `exam_spec_v5`. A follower that disagrees with the root logs
the void exam; send that line to the operators' channel. The `READY:` line
is unchanged in this release (its v4 part); a v5 input problem shows in the
first v5 epoch's log.

## Protocol v5.1: the exam remix (v0.11.0, from `FINNEY_V5_1_BLOCK`)

From the v5.1 block exam items are remixed each epoch so routers are scored on
unseen variants (`docs/INVARIANTS.md`, "the exam remix and its agreed
embeddings"). What changes for a validator:

- **It runs the embedding model.** Each exam's candidate questions (about 200)
  are embedded when the spec is built, on CPU with the pinned Qwen3-0.6B
  (downloaded once from Hugging Face at its pinned revision and checked by
  hash). Plan for **~4 GB more RAM** while it runs (an 8 GB host) and about
  6 minutes of 2 CPUs per epoch.
- **The root publishes the exam's embeddings** to its reveal bucket
  (`<netuid>/emb/<epoch>.bin`) before its reveal. A follower computes its own,
  fetches the root's from the reference bucket, checks they agree within a
  small tolerance and uses the root's bytes, so every validator makes the
  same picks. A follower that cannot get them (or gets ones that do not
  agree) logs it and does not score that epoch; it catches up as after a
  missing seat head. Keep the reference bucket reachable.
- No pinned v5.1 embeddings file is needed.

## Protocol v5.2 (v0.13.0, from `FINNEY_V5_2_BLOCK`)

From the v5.2 block (9,653,400, epoch e00026815; call its first
epoch R) a v5 epoch differs in these ways (`docs/INVARIANTS.md`, the v5.2
sections). Nothing to configure.

1. **Only a timeout is a vote against a model.** A failed call that ran to
   its deadline (600 s for a full entry, 300 s per attempt for an entry
   provisional on the epoch's menu, less one second of slack) is a timeout.
   A call that was refused or errored is no vote at all: not a wrong
   answer, no cost. A timeout counts only when at least half of the
   coldkeys with a vote on that entry in that epoch (exam and coverage
   together) also timed out on it. The reveal's vote rows keep their form;
   from R every failed row in them is a timeout.
2. **Clean window.** From R the seat, B\* and the bar read only records of
   epochs from R on, and the menu step reads no summary from before R. The
   seat state is kept.
3. **The bar.** The seat measures every router against one menu entry, the
   bar, kept in the seat state (`seat_v5.state.bar`) and published with
   each step in `baseline_v5.bar` (`before`, `top`, `bar`, `event`:
   `warmup`, `set`, `keep`, `switch`, `left` or `kept: nothing eligible`).
   An entry is eligible with at least 100 grades in the clean window. The
   bar is set once every starting entry still on the menu has 100 grades, or
   16 epochs after R. It then moves only to a clearly better entry (about
   two standard errors ahead), or at once when it is no longer eligible.
   Only exams built against today's bar count against it.
4. **Warm-up.** Until the bar is set the seat does not move and nobody is
   paid: the seat line reads `v5 seat: warmup, …` and the whole miner weight
   of mechanism 0 burns. The site section names B\*.
5. **Pay.** 85/10/5, scaled by 1/2, as before, but a seat that is empty or
   not payable now burns its own share instead of giving it to the holder.
6. **The menu.** The menu of R is the pinned starting menu on every node
   (the menu read's status is `reseed`, `menu_publish.reseed_read`); no join is admitted for R. From R + 1 the
   root's step retires an entry as failing only when no coldkey answers it,
   counts only timed-out failures in its cost estimates, admits a new entry
   when one coldkey answers at least 95% of 20 or more calls, and prices by
   RouterArena's rule. A follower's `menu_audit` recomputes those prices
   from the listing document the root names (`rule_listing`).
7. **Questions.** The exam and coverage calls of an epoch from R ask the
   same questions in Fugal's own instruction wording. The answer formats,
   golds, graders and the text routers see (`route_text`) are unchanged.

## Protocol v6 (from block 9,818,640, epoch e00027274)

From the block in this heading every epoch is a v6 epoch, scored by
`fugal_subnet/v6/wiring.ValidatorV6`; v5 does not run. Before it nothing of v6 runs and
every earlier epoch replays as published. A release that sets no block leaves v6 off. The
rules and their checks: `docs/INVARIANTS.md`, "Protocol v6".

**Upgrade before the block**, the usual way ("Upgrading" above). A follower sets no new
variable.

**What changes for a validator.**

- **No CPU exam embedding.** Picks read the embeddings released with each question; the
  signed batch table commits to every row and its embedding before the batch is used, and
  each release is checked against it. Each epoch the validator re-embeds 4 of the released
  rows on CPU (with `Qwen/Qwen3.5-0.8B`, optionally from a local copy in
  `FUGAL_BACKBONE_V6`; about 1–3 minutes), chosen by a key kept beside its state
  (`<state>.v6.embed-check-key`), and the epoch is void when they do not match or the check
  cannot run, so the backbone must be on disk. The GPU-against-CPU tolerance still needs a
  measurement before batch 1.
- **One epoch**, in order: read the root's `plan:` field, fetch the plan and its release
  by hash and check the release against the batch table (no plan, or one that does not
  check, makes the epoch void: nobody examined, the seat carried, every share burns);
  collect the v6 proofs at the collection block; count each proof only when it names this
  epoch and plan, holds exactly the cells assigned to its hotkey and prices each at its
  attested tokens; decide the seat; save the state; set weights; publish the reveal after
  its hold; publish winners that are due.
- **The plan audit.** Before scoring, a follower rebuilds the root's plan from its own
  pinned cutoff read and state, logs `v6: the root's plan of N agrees with this node's` or
  an error naming the differences, and appends `{"epoch", "differences"}` to
  `<state>.v6.audit.jsonl` (with the default `FUGAL_STATE_PATH`,
  `results/success-v1/validator_state.json.v6.audit.jsonl`). The epoch is still scored on
  the root's plan. A non-empty `differences` is worth sending to the operators' channel.
  The first epoch a process runs has nothing to audit from and logs so.
- **State.** v6 keeps its own state file, `<state>.v6` (the seat, B*'s coverage window,
  the recipe and publish books, the last menu, the batch's key and cursor, the trailing
  votes and specs). It rebuilds from reveals alone.
- **Digest.** A v6 reveal carries the consensus digest with its `v6` section
  (`fugal_subnet/consensus_v6.py`): the activation block, every v6 constant and the hash of
  every v6 consensus file. Two validators whose v6 sections agree run the same v6 code.
- **Each epoch's log line** reads `v6 epoch N: <event>, holder <hash>, weights {...}`, or
  `void`.

**The root's extra duties.**

- **The batch.** `FUGAL_V6_BATCH_DIR` names the root's private copy of the current batch
  (`manifest.json`, `rows.jsonl`, `emb.f32`, `salts.bin`, as `scripts/v6/build_batch.py`
  writes them). Without it the root builds no plan and the next epoch is void. The public
  `manifest.json` and `table.bin` must be in the reveal bucket at
  `<netuid>/v6/batches/<batch id>/` before the first plan on the batch; the validator does
  not upload them.
- **The plan.** At minute 66 of each epoch (30 blocks before the boundary) the root makes
  one pinned chain read, reads OpenRouter's public models and endpoints listings for the
  menu step, builds the next epoch's plan, publishes the plan and its release under
  `<netuid>/v6/plans/` and `<netuid>/v6/releases/`, and commits `plan:<epoch id>:<sha256>`
  by 5 blocks before the boundary, always together with its reveal pointer. In the last
  epoch before the block it builds the first v6 plan from the seed menu
  (`data/v6/menu_v6_seed.json`).

## Protocol v2: flip procedure

Protocol v2 switches every validator from the v1 rules to the v2 rules at one
named epoch boundary, the **activation block**. The rules an epoch is scored
under depend only on that epoch's boundary block
(`slicer.protocol_version_for_boundary`), never on when a validator happens to
run it. So a late or retried epoch is scored the same way on every peer.
What changes for miners is in `docs/MINER_GUIDE.md`, "Moving from v1 to v2".

Values marked `<LIKE_THIS>` are published in the signed v2 release
(`<V2_RELEASE_NOTE>`) at the announcement, at least 24 hours before the flip.
Do not fill them in from anywhere else.

### Before the flip

1. **Upgrade the validator to the v2 release** (`<V2_RELEASE_TAG>`) any time
   in the notice period. Until the activation block it scores exactly as v1
   does: the same weights, and reveals with no v2 fields. Upgrading early is
   safe.
2. **Set `FUGAL_V2_ACTIVATION_BLOCK=<ACTIVATION_BLOCK>`** in the environment
   file, and restart. Every validator must use the **identical** value.
   - It is a consensus input like `FUGAL_EPOCH_INTERVAL`. It is written into
     the consensus digest every reveal carries, so a validator with a
     different value, or none, shows a different digest from its first epoch,
     long before the flip.
   - It must be an epoch boundary (a multiple of the blocks per epoch). The
     validator refuses to start on a block that is not
     (`FUGAL_V2_ACTIVATION_BLOCK: ... not an epoch boundary`).
   - Unset, v2 never activates. That validator keeps v1 rules after the flip
     and disagrees with every peer that flipped.
   - The startup log confirms it:
     `Protocol v2 activation: boundary block <ACTIVATION_BLOCK> (epoch index N); v1 rules before it`.
3. **Add the v2 approved entry beside the v1 entries** in
   `FUGAL_TEE_MEASUREMENTS`, from `scripts/fetch_approved_entries.py --tag
   <V2_IMAGE_TAG> --network finney` (`--network test` on testnet 552), and restart. Follow the transition window in
   `docs/APPROVED_ENTRY_ROTATION.md`: every validator carries **both** before
   any miner moves. Before the flip a v2 miner holds its axon, so no v2 proof
   arrives early. Carrying the entry early costs nothing, and carrying it late
   scores every v2 miner absent at the flip.
4. **Set `FUGAL_VALIDATOR_IP`** to this host's public egress IPv4, and
   restart. The startup log says `validator IP <ip> published on chain` (or
   `already on chain`). Miners admit only published validator IPs at their
   firewall, so a validator without one cannot reach them; and the miners'
   script will not switch the allowlist on while any active validator is
   missing, so one missing validator leaves every miner exposed.
5. **Do not set any other v2 constant.** The `FUGAL_CHAMPION_*`,
   `FUGAL_PAYOUT_SEAT_SHARES` and `FUGAL_BURN_IN_QUESTIONS` values are
   consensus constants. `--live` refuses to start on finney with any of them
   set.

A restart at any point is safe. State is written only when an epoch
completes, so a validator killed mid-epoch resumes from the previous epoch and
scores the interrupted one again, identically. From the flip, the state also
holds the champion seat and the comparison window (`<state>.v2window.npz`
beside the state file). Keep both on durable disk. A validator that has seat
state but has lost the window logs `v2 seat state present but its comparison
window is missing`. It keeps holding the seat (hold, resume and ghosts go on)
but makes no `first` or `take` decision until the window is rebuilt from
the reference reveals (a restart does it) or has refilled for
`CHAMPION_WINDOW_EPOCHS` (48) epochs.

**A missed epoch heals itself.** The validators form a star around one ROOT
validator (the subnet owner's), whose reveals are public:
- **On the root:** set `FUGAL_ROOT=1`. It references nobody.
- **On every other validator: nothing.** It fetches the root's reveals itself,
  at startup and before every epoch, over HTTPS from the public bucket
  (finney: `gs://fugal-reveals/70`), into `reference-reveals/<netuid>/` beside
  its state file. It needs outbound HTTPS to `storage.googleapis.com` and no
  credentials. Every reveal it fetches is checked against the root's
  on-chain commitment (the `reveal:<epoch>:<sha256>` the root's hotkey
  commits); one that differs is never used and is logged as an ERROR
  (`… differ from the root's on-chain commitment and were NOT used`): tell
  the subnet owner. The root's hotkey is built in on finney; a testnet names
  it in `FUGAL_ROOT_HOTKEY`. The startup log says `v2 role: follower of the reveals in …`,
  and every epoch `Root reveals from gs://…: N fetched, …` and `Following
  root: seat uid N (head …) at e…, entries N, fugal vX (root vY), reference
  lag K epoch(s); own seat …`. The lag is normally the commit-reveal hold.
  If this validator's champion has differed from the root's for longer than
  the re-sync below takes, it logs an ERROR that says what to check: the
  approved entries, `FUGAL_VALIDATOR_IP`, and the release version.
  A validator with no reference reveals and no way to fetch any refuses to
  start. (Before this release a follower ran a `gsutil rsync` timer and set
  `FUGAL_FRAME_BOOTSTRAP`; that still works and takes precedence, and both
  can be removed.)

After a v2 epoch a follower did not run (it was down, or it scored
nothing), it logs `v2 epochs ... were not run by this validator` and keeps
working as usual; once the root has published past the gap (the commit-reveal hold) it
logs `re-anchored on it`, and once a later epoch matches, `gap closed`.
Nothing to do by hand. A follower that observed every epoch but still
differs from the root (it did not receive one miner's proof that the root
did, or the other way round) logs `ALARM: ... differs from its reference's`;
if that persists for 3 reference epochs it logs `treating it as a gap` and
re-anchors the same way. The root is the arbiter: every follower converges
on it.

**The root.** Its outages count for the whole network: an epoch the root
missed is followed by everyone (a champion that was not seen leaves a ghost
and resumes when seen; a challenger's burn-in run restarts). Keep it up and
monitored.

**If the root misses epochs.** After an epoch in which it verified no proof,
the root logs a WARNING, `Root: no verified proof in the v2 epoch(s) through
e…`. If no miner served that epoch there is nothing to do: the seat state is
unchanged. It matters only when the root was down while followers scored.
Then the followers re-anchor on the root as it publishes, and converge on it.

A root that lost its state files (a dead disk) rebuilds from a follower:
1. Stop the root. Move its state files aside: `$FUGAL_STATE_PATH` and every
   `$FUGAL_STATE_PATH.*` next to it (`.v2window.npz` among them).
2. Copy a follower's reveals (its `$FUGAL_EPOCH_DIR`, or its bucket) to a
   directory on the root. Set `FUGAL_FRAME_BOOTSTRAP` to that directory and
   `FUGAL_ROOT=0`, so that for now it follows them.
3. Start the root. It rebuilds from the follower's reveals, re-anchors as the
   directory is refreshed, and logs `gap closed` after the hold.
4. Set `FUGAL_ROOT=1` again, unset `FUGAL_FRAME_BOOTSTRAP`, and restart it.
Followers need nothing.

### The seat-confirmation rule (after the flip)

From the confirmation activation block, a challenger that beats a settled
champion on the paired test is first recorded as *pending* and takes the seat
only when it passes the same test again on at least 1,500 questions drawn
after that first pass (INVARIANTS I3, "a take is confirmed on fresh
questions"). The champion is paid meanwhile. From the same block a retired
champion's ghost bars for 8 epochs instead of 24.

- **Nothing to set.** Finney's block is part of the release; the startup log
  says `Fresh-data confirmation of a seat take: from the first epoch whose
  boundary is at or after block N` (or `not scheduled on this chain`).
  Setting `FUGAL_CONFIRM_ACTIVATION_BLOCK` on finney to anything else is
  refused. Testnets set it.
- **Upgrade before the block.** Until it, the release scores exactly as the
  one before: the same weights and the same published seat. The consensus
  digest changes with the release (three new constants and the block are in
  it), so compare digests among validators on the same release.
- **In the log**, a waiting challenger shows as `v2 <head>: passed the take
  test; takes the seat when it passes again on 1500 questions drawn from the
  next epoch on`, then per epoch `vs fresh questions, <champion>: n=… NV=…
  LCB=…`, and finally `confirmed on questions drawn since epoch N` with the
  seat event `take`. The reveal's `v2_state.seat.pending` lists who is
  waiting and since when.

### At the flip

- The first epoch whose boundary block is `<ACTIVATION_BLOCK>` is scored under
  v2. The epoch header in the log reads `protocol v2`. The previous one reads
  `protocol v1`.
- **Retire the v1 entries at the flip.** v1 images are not valid after it, a
  hard date published in the release. Remove them from
  `FUGAL_TEE_MEASUREMENTS` and restart, at or after the activation block,
  never before.
- **Expect the miner share to burn for the first hours.** Every head is new at
  the flip, and no head can take the seat until it has scored
  `V2_BURN_IN_QUESTIONS` (1500, five epochs, about six hours) in an unbroken
  run. Until then each epoch logs `v2 seat: empty` and the weight goes to the
  burn UID; an epoch with no valid proof at all burns too (`No valid proofs:
  the miner share burns`). This is intended, not a fault.

### What to watch

Per epoch, in the log and in `reveal.json`:

| Signal | Healthy | If not |
|---|---|---|
| `consensus_digest` | identical to every peer's, before and after the flip | the activation block, a consensus constant or a package differs: compare `environment` in the two reveals |
| `protocol_version` in the reveal | absent before `<ACTIVATION_BLOCK>`, `2` from it | the block is unset or different on this validator |
| `v2 seat: <event>` log line, `champion` in the reveal | `empty` until a head is burned in; then `first`, then `hold` / `take` / `ghost` | weights disagree with peers' when the seat does. Find the first epoch where the `champion.detail` lines differ |
| weights | identical to every peer's. At most three miner UIDs are paid (85/10/5), plus the burn UID | see `docs/INVARIANTS.md`, I1 |
| `shared_grades` in the reveal | present in every v2 epoch | the v2 wiring is not running: check the release |
| `unverifiable` / `invalid` counts | v2 miners verify from the flip | the v2 entry is missing (a v2 proof on a validator without it is `invalid`) |

`scripts/watch_subnet.py` compares validators epoch by epoch. Run it across the
flip and for the first day after. Weights still move by at most
`FUGAL_MAX_WEIGHT_DELTA` per epoch, so a new champion's weight reaches its seat
share over a few epochs.

### Rehearse it first

The flip is rehearsed locally with the shipped neurons on a local chain, at no
cost:

```bash
python scripts/dress_rehearsal.py --scenario v2_flip   # Docker, ~30-60 min
python scripts/rehearsal_v2.py                         # in process, seconds
```

Both check that validators agree across the flip, that v1 epochs are
unchanged, the seat and the 85/10/5 split, the E″ miss rule, and a restart
mid-epoch. The chain scenario shortens burn-in and a few other constants so it
finishes in minutes, and prints the overrides it used.

## Troubleshooting

**"Hotkey not registered"** — Register on the subnet first.

**"No valid proofs received"** — No miners responded or all proofs failed
verification. The epoch is skipped and logged. If it happens every epoch,
check your stake first: in `--live` miners answer only hotkeys with at least
`FUGAL_MIN_VALIDATOR_STAKE` (default 50) stake on the subnet as the chain
reports it and a validator permit (neither alone qualifies), and a refused query looks exactly
like an absent miner from your side. The startup log says so when it applies.

**Refused at startup on finney** — the message names the cause:
`FUGAL_V2_ACTIVATION_BLOCK is … on finney` (set it to 9485640);
`FUGAL_TEE_MEASUREMENTS approves no protocol v2 miner image` (add the current
entry with `scripts/fetch_approved_entries.py`); `FUGAL_VALIDATOR_IP is …, not
a public IPv4 address`; `Could not fetch the root validator's reveals` (allow
outbound HTTPS to `storage.googleapis.com`, or set `FUGAL_ROOT=1` if this is
the root). See "Minimum mainnet environment".

**"This validator's champion has differed from the root's"** — it verifies a
different set of proofs from the root. In order of likelihood: an approved
entry is missing (compare `Approved entries: N` with the root's), miners'
firewalls do not admit this host (`FUGAL_VALIDATOR_IP` must be the address
they see, and on chain), or the release differs (the `Following root` line
shows both versions). The `Collection:` line shows which committed miners
this validator did not get a valid proof from, and how each query ended.

**Weight-setting failed** — Check that your validator has enough stake.

**DCAP verification fails** — Install the verifier with the project's own
lock (`uv sync --locked --extra tee`; `--live` refuses to start without it) and
make sure the host has outbound HTTPS to the PCCS named by `FUGAL_PCCS_URL`
(default `https://pccs.phala.network`, not Intel). The PCCS supplies
Intel-signed collateral that `dcap-qvl` verifies against a compiled-in Intel
root, so it is an availability dependency, not a trust root. A stalled PCCS
does not stop the epoch: fetches are bounded per proof and per epoch, and
proofs that could not be checked are logged as `unverifiable`, never as
invalid. To take the third party and the ~700 ms round trip out of the epoch
path, run a caching proxy in front of it and point `FUGAL_PCCS_URL` at that
(measured: a cache hit verifies in ~15 ms against ~780 ms direct).
