# Changelog

All notable changes to this project will be documented here. Releases follow [Semantic Versioning](https://semver.org/).

## [0.17.4] - 2026-12-31 (validator-v0.17.4)

**B\* no longer lapses, and the v6 validator fixes written for 0.17.3.** Validators upgrade; miners change nothing
(same image and compose, image-v2026.12.27b). Followers score on the root's committed plan either way; until a
follower upgrades, its logged plan audit reports a different B\*.

B\* (the best single menu entry, the bar every head is paid against):
- The pilot's labels (`data/v6/pilot_labels.json`, sha256 pinned) are now a fixed base of B\*'s count: every plan
  reads them from the pinned file and counts them beside the trailing 40 epochs of live coverage labels (once, also
  while the seed rows are still in the window). Before this they left the window 40 epochs after activation; live
  coverage adds only a few labels per entry per epoch, so no entry reached 80 labels, B\* was empty, no seat could
  fill and every share burned.
- When no entry qualifies, the B\* of the previous plan stays while it is on the next menu (else there is no B\*,
  as before). The previous plan's B\* is read from the specs every validator holds, so followers compute the same.
- Nothing in the saved validator state changes form; the first plan after the upgrade names a B\* again.

The validator fixes below were written for 0.17.3 (2026-12-28) and ship here:
- Backbone: the validator downloads only the backbone's pinned files, and a hub snapshot that already holds
  files the text model never loads (an earlier download of the whole repository) loads from a folder of the
  pinned files alone, beside the cached snapshot. Nothing in the cache is deleted and no manual cleanup is
  needed; every pinned file is still hash-checked before it loads. Before this, the embedding check could not
  load the backbone and the validator refused every v6 epoch.
- Embedding check: after a backbone load that failed, the next epoch loads it again (it stayed broken until
  the validator restarted).
- Root: the first v6 plan is built inside the last v5 epoch, after its weights and before the steps that wait
  for the next boundary, so it is committed in time; and a root restarted after scoring an epoch still builds
  the next epoch's plan at its cutoff (that epoch was void).

## [0.17.3] - 2026-12-29 (validator-v0.17.3, inference relay image 4)

**Validators approve relay image 4 beside image 3; mechanism 0 and its miner image are unchanged
(image-v2026.12.27b).** Validators upgrade; router miners do nothing. Mechanism-1 miners move
their relay to image 4 (docs/INFERENCE_MINING.md) when announced.

**Relay 2.1 (inference relay image 4, mechanism 1).**
- New upstream entry `saygm_gemini`: SayGM's Gemini-compatible `generateContent` API on `api.saygm.com`, so
  miners can serve the Gemini models SayGM offers (SayGM serves them on that shape only).
- Two entries may share a host when they are one service's two APIs: the same class and auth style, and no
  request path both entries cover (`upstreams._same_service_fixed`).
- `saygm` and `venice` carry `reasoning_effort` (none to max), so router picks, which all pin an effort, can
  be served through them.
- `RELAY_VERSION` 2.1.0 (major 2: receipts and the approved list are unchanged in form).
- Image 4 measured on a live GCP TD (2026-12-29): `ghcr.io/fugal-ai/fugal-inference-relay@sha256:1cf684f9…5950`
  (from `8ed72a3`), frozen compose `deploy/relay/app-compose.frozen-2026-12-29-finney.json`
  (compose hash `bd22606c…bd0c`), base `19420d69…f10e`. Validators approve it beside image 3 through
  `attested.RELAY_COMPOSE_VERSIONS` (relay 2.1.0) from the release that carries this change.

## [0.17.2] - 2026-12-27 (validator-v0.17.2, image-v2026.12.27b)

Fix before the v6 block: v6 miners and follower validators had no source for the root's public plans,
releases and the D28 dataset on finney (the reveal bucket was set only on the root).
- Miner compose: `FUGAL_REFERENCE_BUCKET=fugal-reveals` (same image digest as image-v2026.12.27; new frozen
  compose, image-v2026.12.27b). Miners redeploy with the new compose; no new image pull.
- Validators: a follower reads v6 plans from FUGAL_REFERENCE_BUCKET, else finney's public reveal bucket.
Thanks to the miner who reported it.

## [0.17.1] - 2026-12-27 (validator-v0.17.1)

Packaging only: `uv.lock` now records the project's own version, so `uv sync --locked` (the auto-updater
and the validator guide) installs the release. Code, consensus and the miner image (image-v2026.12.27) are
unchanged from 0.17.0; validators install 0.17.1 instead of 0.17.0.

## [0.17.0] - 2026-12-27 (validator-v0.17.0, image-v2026.12.27)

**Protocol v6 for mechanism 0: a chat and agent router.** Activates at block 9,818,640 (epoch e00027274).
Validators upgrade first; miners redeploy on the new image and provision a `train.py` (docs/MINER_GUIDE.md, v6).

- Exam: code-graded agent and chat tasks (tool calls, repository fixes, multi-turn chat and structured output,
  code and reasoning) from signed, hash-committed question batches; each question is used once and published after
  use. Routing input is read by Qwen3.5-0.8B (frozen, shared).
- Heads: one hidden layer of up to 128 units, up to 36 model rows; picks priced per request from its input tokens.
- Scoring: linear utility u = y − L·cost at OpenRouter list prices; one third-party vote per exam cell; a challenger
  takes the seat on a paired anytime bound; 100% of mechanism 0's miner emission is paid 85/10/5 to the holder and
  the two previous holders (one slot per coldkey) while each beats the best single entry by 0.20 pt.
- Heads are trained inside the miner's TD from public inputs; a winner's training recipe opens 24 hours after it
  first takes the seat.
- Menu: up to 24 model@effort entries from the signed lab and host allowlist; new models join at the next boundary
  and reach the exam about two epochs after release.
- Miner calls go to the Fugal gateway first and fall back to OpenRouter.
- Owner decisions for v6 are recorded in docs/decisions/OWNER_DECISIONS.md; consensus rules in docs/INVARIANTS.md.

## [0.16.2] - 2026-12-20 (validator-v0.16.2, image-v2026.12.20)

Validators first, then miners. Every validator must run this release before miners move to
the new image: it carries the image's frozen compose and reads TDX quote v5, so validators
should upgrade together. Scoring is unchanged: every epoch is scored exactly as in 0.16.1.
The v5 section of the consensus digest adds the five quote-v5 layout constants (below); no
other constant moves. No activation block: a v4 quote reads exactly as before.

- **A miner started without state proves again** (#261). Since the pinned seed fell more than
  `MAX_FOLD_EPOCHS` (512) boundaries behind, a new or restarted miner TD refused every epoch.
  A v5 epoch no longer builds the v4 plan, which a v5 proof never reads, so the TD does not
  replay the published set at all: it proves in its first epoch with no archive reads.
- **The published set replays in several goes** (#263, by @onel0ck). A node further behind
  than 512 boundaries with no snapshot to anchor on keeps what one go read and goes on from
  there on the next call, instead of starting again from the seed and refusing. This is what
  lets a validator started without `.published_v4.json` catch up. The miner also writes its
  set after every go and reads it back with the v5 pool's ids known, so a restart keeps it.
- **TDX quote v5.** `parse_quote` and `extract_report_data` read quote format v5 (body type 2,
  TD report 1.0, or type 3, TD report 1.5) at its own offsets, the v4 offsets plus 6. GCP TDX
  hosts began returning v5 in December 2026, and every v5 quote was refused as unparseable.
  Any other version, body type or size, a quote shorter than its declared body, and a type-3
  body with a non-zero MRSERVICETD are refused. v4 quotes read exactly as before.
  Consensus-affecting (a validator with it accepts a genuine v5 quote that one without it
  refuses): it ships to all validators together. The five v5 layout constants are registered
  in the v5 section of the digest; the v4 section does not move. docs/INVARIANTS.md, "I8 —
  TDX quote v5 is read at its own offsets".

## [0.16.1] - 2026-12-16 (validator-v0.16.1)

Validators only. No scoring or consensus change: every epoch is scored exactly as in 0.16.0
and no digest moves. Upgrading is optional for a validator that already sets
`FUGAL_EPOCH_INTERVAL=4320`.

- **Finney's epoch length is the default on finney.** With `FUGAL_EPOCH_INTERVAL` unset and
  `FUGAL_NETWORK=finney`, config fills it in with 4320 s (360 blocks, netuid 70's tempo) before
  `EPOCH_INTERVAL` reads it, so such a validator runs and fingerprints exactly as one that sets it.
  The unset default elsewhere stays 3600, and an explicit value always wins. A finney validator
  whose network comes only from `--network` or a URL, with the variable unset, is refused at
  startup with the fix instead of a message about an activation block; an explicit non-4320
  value on finney is kept and logged as an error. The validator logs `Epoch length: <s> s =
  <n> blocks (<source>)` at startup.
- **Test-only:** the corrupt-pool test parameter ids no longer depend on the clock (gzip
  mtime 0), so a parallel test run collects the same ids on every worker.


## [0.17.0] - TBD (validator-v0.17.0, mechanism 1 receipts)

Mechanism 1 only: nothing of mechanism 0 changes, and no mechanism-0 digest moves.
`FINNEY_INFERENCE_RECEIPTS_ON_BLOCK` ships as None (off); the release that sets it names the
block. Before the block every epoch is scored exactly as in 0.16.0.

- **Receipt-backed pay.** From the block a miner is paid only for the ledger dollars that
  per-request receipts, signed inside its attested relay (relay 2.0), back. The receipts
  come in a bundle published beside the ledger, signed by the ledger's key, with one Merkle
  root per miner so a miner can check its own requests. The validator verifies each relay
  key's attestation (`inference/attested.py`) and each receipt (`inference/receipts.py`).
  When every receipt is valid the vector is exactly the 0.16.0 vector; receipt-less or
  bad-receipt dollars burn.
- **Outage window.** From the block a ledger published after its epoch's cutoff is paid
  once, in the next epoch, under its own pool, instead of burning.
- **Relay approved list for validators, compiled.** Both known GCP bases (`f4be9383…`,
  `19420d69…`) paired with the committed relay composes the release states are relay major 2
  (`attested.RELAY_COMPOSE_VERSIONS`), plus a grace for a future GCP firmware roll that keeps
  the dstack image registers. On finney no variable adds to it. The release check refuses a
  receipts block without a major-2 finney relay compose; image 3's
  (`app-compose.frozen-2026-12-15-finney.json`, relay 2.0.0) is the one this release lists.
- **Ledger store.** `https://api.fugalai.com/ledger` is read first, `https://fugalai.com/ledger`
  as the fallback (the store earlier releases read).
- **Ledger key rotation, pinned by constant.** `INFERENCE_LEDGER_KEY_ROTATION` names the next
  key and the ledger epoch it takes over at; the retired key keeps one epoch of overlap. Its
  public key is a placeholder (None) in this release, so nothing rotates yet.

## Relay 2.0.0 - unreleased (relay image 3, not yet built or measured)

Mechanism 1's relay (`fugal_subnet/inference/relay/`). Validators and router miners are not
affected; the released relay image (image 2, `inference-image-v2026.12.01`) is unchanged
until image 3 is built, measured on a live TD and published under its own signed tag.

- **Receipts on streams.** A streamed reply now ends with one signed receipt event,
  `fugal_relay_receipt`, written after the upstream's last byte; a whole JSON reply keeps its
  two receipt headers. Addressed in relay 2.0: a streamed reply previously had no receipt.
- **Receipt v2** (`fugal.inference.receipt/2`): the hotkey, the TD key, the gateway's billing
  epoch (new request header `x-fugal-epoch`), the requested and echoed model, the cache read
  and cache write parts of the input on every wire, and the sha256 and length of the body
  bytes sent. Signed over a receipt domain prefix. No receipt without the request id and the
  epoch header, without readable usage, or for a reply that does not end properly.
- **Usage on streams.** A streamed OpenAI-wire chat request is sent with
  `stream_options.include_usage: true`; a request that sets it otherwise is refused.
- **Upstreams.** The shipped list is exactly `openrouter`, `saygm` and `venice` (new,
  aggregator, with `venice_parameters.include_venice_system_prompt: false` forced). The other
  rows stay in the reference list the request-path tests use.
- `RELAY_VERSION` is `2.0.0`.
- **Image 3 built and measured (2026-12-15).** Image
  `ghcr.io/fugal-ai/fugal-inference-relay@sha256:08e3d9fd1726eacd7bad3d50e7f4303ef607053cd080de70aecb8900390ddd8f`,
  built from `339d1e0`; frozen compose `deploy/relay/app-compose.frozen-2026-12-15-finney.json`
  (compose hash `a4264d9051e413ffa6aca8d2c31f527cfc4fae0985465223b575812b551dd018`), measured on a
  live GCP TD on pinned base `f4be9383…a427`. Not yet published under a signed tag.

## [0.16.0] - TBD (validator-v0.16.0, protocol v5.5)

Protocol v5.5 activates on finney at block 9,720,360 (epoch e00027001). Validators must
run this release at least 3 epochs before that block (the first v5.5 exam is published two
epochs ahead). Miners must run the miner image released with it from that block. Before that
block every epoch replays exactly as published.

- **RouterArena's answer limit.** From the block every exam and coverage call asks for at
  most 2,048 completion tokens, reasoning included (`config.ANSWER_BUDGET_V5_5`, task profile
  `arena-v5.5`), as RouterArena grades. An entry whose own limit is lower keeps it. Before
  it each call asked for its entry's own limit (65,536 to 131,072 on the live menu).
  `HARNESS_MAX_TOKENS` (16,384) is unchanged: v5 never read it.
- **Routing backbone v2: built, off.** The head contract carries a second backbone
  (`backbones.BACKBONE_V2`, Qwen3-0.6B with a merged routing LoRA, pinned by revision
  and hashes) and every reader can be told which backbones it accepts, but this release ships
  it off (`config.ROUTING_BACKBONE_V2_AT_V5_5 = False`): heads stay on v1 at every epoch and
  nothing about heads changes. `scripts/train_head.py --v5 --backbone v2` can fit a head on it
  for offline measurement.
- **A wider exam.** From the block each verified hotkey makes up to 640 exam calls an epoch
  (`EXAM_CALLS_PER_HOTKEY_V5_5`, was 320), so a seat comparison reaches 1,000 paired
  questions about twice as soon.
- **A clean seat.** At the block's first epoch R the holder, its fallback and the reverted
  list are cleared (history and bar kept), and the seat reads only exams from R + 2 on (the
  first picked by v2 heads and answered under the 2,048 limit).
- **Image cut.** From R only miner images whose compose sets `FUGAL_V5_5_BLOCK` are
  approved.
- **Release lead.** `scripts/release.py` refuses a compiled block under 6 epochs ahead
  (was 8); validators still upgrade at least 3 epochs before it (owner decision 2026-12-13).
- **Consensus digest.** As with v0.15.0, a v0.16.0 node's `consensus_digest` differs from a
  v0.15.0 node's from the moment it upgrades (new v5 names registered). Diagnostic only.
## [0.15.1] - 2026-12-13 (validator only; no block, no new miner image)

- **TDX base rotation.** GCP rolled its TDX firmware: a TD restarted on 2026-12-13 measures
  base `19420d69…f10e` (MRTD and RTMR0 moved; RTMR1 and RTMR2, the kernel and image, are the
  2026-11 values). Validators now approve every frozen compose on both bases
  (`validator_setup.PINNED_BASE_MEASUREMENTS`), so a miner that restarts onto the new
  firmware keeps proving. Validators: `git pull` and restart. Miners: nothing to do.

## [0.15.0] - 2026-12-10 (validator-v0.15.0, protocol v5.4)

Protocol v5.4 activates on finney at block 9,695,880 (epoch e00026933, about 2026-12-11 02:06 UTC).
Validators must run this release at least 3 epochs before that block (the first v5.4 exam is
published two epochs ahead). Miners must run the miner image released with it from that block.
Before that block every epoch replays exactly as published: v5.2 before block 9,689,760
(e00026916), and from it v5.2 with the 128-unit head limit on validators (v5.3).

- **Correction to v0.14.0.** v5.3 changed only the format-2 head limit (up to 128 hidden
  units, validator side). The refilled pool and menu seed it listed were not loaded by any
  node, and the miner image did not receive the v5.3 block, so it still capped heads at 64.
- **The miner's TD now receives the v5.3 block** (`neurons/miner.py` `_v5_session`), so a
  128-unit head is proven from e00026916 on the image built from this release. The miner's
  startup check and `scripts/train_head.py` state the limit the chain and image accept.
  The live compose carries `FUGAL_V5_3_BLOCK`.
- **Protocol v5.4 (from its block): the v5.4 pool.** The v5.2 pool plus the questions
  `pool_manifest_v5_4.json` pins, each substitute under its own source name
  (`metadata.source_dataset`) and weighted inside its RouterArena dataset family; the exam
  draws families at the manifest's shares and, inside a family, sources by their
  sub-weights (`exam_v5.draw_exam_v54`). Validators and miners load and verify the pool at
  start-up and refuse to start without it once the block is set. From the block only miner
  images whose compose sets `FUGAL_V5_4_BLOCK` are approved.
- **Consensus digest.** A v0.15.0 node's `consensus_digest` (and `environment.v5`)
  differs from a v0.14.0 node's from the moment it upgrades, before any block: the
  registered v5 names changed (the unread v5.3 names out, the v5.4 names in). It is a
  diagnostic only: no score, weight, spec or re-anchor reads it (`v2_sync.consensus_view`
  compares the seat state, weights and menu). While versions are mixed,
  `scripts/watch_subnet.py` reports "validators share one consensus environment digest"
  as failed; that is expected until every validator runs v0.15.0.
- **The v5.4 exam order.** The candidates come in an order whose every prefix holds the
  family mix to within about one question, since the spec examines a budget-cut prefix.
  Across epochs the shares track RouterArena's closely but not exactly (a family under
  one question per spec can be under-drawn). A source with no unpublished question left
  reuses its published ones so the mix holds; the validator logs reused questions per
  family. A reused question never counts for a head committed after its labels were
  published (the existing per-comparison rule).
- **Release order.** The v5.4 block, the miner image built for it and its frozen compose
  ship in one release (one image change for miners). Validators upgrade at least 3 epochs
  before the block: the spec of its first epoch is published 2 epochs before it.
  `release.py` refuses a compiled block less than 8 epochs ahead (release work, validators
  3 epochs early, margin) and warns under 20 epochs.
- **Exam reserve alarm (operational).** Each epoch the validator logs the days of exam
  questions left per family (WARNING under 30, ERROR under 14), and
  `scripts/watch_subnet.py --reserve-warn-days N` fails below N. The burn is the mean spec
  size, not the exam's candidate count.
- **Menu lint (operational).** New menu seeds must list two or more hosts for an entry with
  fallbacks off (`check_safety_invariants`); the miner warns on a single-host proposal.
- **Wording.** The score is a linearised RouterArena score, not RouterArena's formula.
- **Mechanism 1.** A follower's early mechanism-1 step asks again until the cutoff instead
  of dropping a "not yet" answer.

## [0.13.0] - 2026-12-04

### Upgrade before block 9,653,400 (epoch e00026815): protocol v5.2
One restart (the owner's decisions of 2026-12-04, `docs/decisions/OWNER_DECISIONS.md`).
Each part of the subnet does one job: the menu holds the models worth routing
to, the labels say whether a model answered, the score ranks routers as
RouterArena does, pay goes to the best router, and the questions look like
RouterArena's within its rules. Every rule below applies from the block; before
it every epoch replays exactly as v0.12.x published it (`FINNEY_V5_2_BLOCK`,
`fugal_subnet/v5_rules.py`). Exact rules: `docs/INVARIANTS.md`, the v5.2 sections.

- **Only a timeout counts against a model.** A failed call counts only when it
  ran to its deadline (600 s for a full entry, 300 s per attempt for a
  provisional one, less one second; `call_outcome.timed_out`, from the proof's
  attested wall time). A refused or errored call is no vote: not a wrong
  answer, not a cost. A timeout counts only when at least half of the coldkeys
  with a vote on that entry in that epoch (exam and coverage together) timed
  out on it too. The reveal's vote rows keep their form.
- **A clean window.** From the block the seat, B\* and the menu step read only
  what was recorded from the block on. Earlier grades are not reused; the seat
  state (holder, history, fallback) is kept.
- **The bar.** The seat measures every router against one menu entry, the bar
  (`seat_v5.state.bar`, `baseline_v5.bar`). It is set once every starting
  entry still on the menu has 100 grades, or 16 epochs after the block, and
  then moves only to a clearly better entry (its lead d over the bar with
  d² > 4 × the sum of the two accuracies' variances: about two standard
  errors), or at once when the bar leaves the menu or falls under 100 grades.
  Only exams built against today's bar count against it, so a bar change
  restarts the counts.
- **Warm-up.** Until the bar is set nobody is paid and the seat does not move
  (event `warmup`): about a day without miner pay after the switch, counting
  the time a router then needs to be proven against the bar.
- **Same-picks files.** A new router file of the same coldkey whose picks are
  identical to an older file's on every shared exam, over at least 200
  questions, keeps the older file's count. One difference ends it.
- **Empty seats burn.** Pay is still 85/10/5, scaled by 1/2, but a seat that is
  empty or not payable burns its own share instead of giving it to the holder
  (`payout.seat_weights(empty_to_champion=False)`).
- **Menu health.** An entry leaves as failing only when no coldkey answers it
  (none has 5 answered calls in the window); "gone" is unchanged.
- **Cost estimates** (token means, pick costs) count a failed call only when it
  timed out.
- **Join gate.** A provisional entry passes the answered gate when one coldkey
  made at least 20 calls to it and had 95% of them answered. The other gates
  are unchanged.
- **A new starting menu at the block.** The menu of the first v5.2 epoch is the
  pinned `routing_data/menu_v5_2_seed.json` (about two dozen entries, each
  copied from its last published entry, or for a model never on a published
  menu built as a proposal's request with token means measured for the
  release) on every node, whatever is committed,
  and no join is admitted for that epoch. Entries it leaves out may be proposed
  back at once. The menu cap stays 64.
- **Prices by RouterArena's rule.** From the menu after the block the root
  prices a model as RouterArena does (standard tier, active endpoints, listed
  prices, the lab's lowest price, else the median over hosts without 4-bit
  quantizations; `fugal_subnet/ra_pricing.py`), at a refresh and when an entry
  becomes full. It publishes the listing document by its sha256 and names it in
  its reveal; followers' audits recompute the prices from it.
- **Fugal's own instruction wording.** Exam and coverage calls ask the same
  questions in Fugal's own words (`benchmarks/fugal_prompts_v5_2.json`, pool
  manifest `pool_manifest_v5_2.json`). Questions, sources, mix, golds, graders
  and each dataset's answer format are unchanged, and so is the text routers
  see (`route_text`), so routers need no retraining for it.
- **Images are approved by epoch.** An entry whose frozen compose does not set
  `FUGAL_V5_2_BLOCK` is approved only for epochs before the block
  (`validator_setup.ApprovedByEpoch`, `docs/APPROVED_ENTRY_ROTATION.md`).
- `scripts/set_v5_2_block.py` sets the block in `config.py`, the miner's
  compose and these notes. The image is built after it is set. The block is
  chosen so that the epoch after it is not a refresh epoch (a multiple of 20),
  which would drop the seed's pick-cost tables at once: the script refuses such a
  block, and `check_safety_invariants.py --release` refuses it too and re-runs
  `scripts/build_menu_v5_2_seed.py build --check` on the saved root reveals
  named by `FUGAL_SEED_MENUS_DIR`, so the seed is rebuilt at freeze.

### Validators
- Upgrade before the block, at least three hours ahead if you can (the root
  commits the starting menu two epochs ahead). No new variable.
- The READY line adds `, N of them from v5.2's first epoch e…`; none is NOT
  READY.
- At the first start, a v5.1 pool file at the default path is moved to
  `pool_v5.pre-v52.json.gz`. The stored pool is then downloaded from its public
  copy (`FUGAL_POOL_URL_V5`, operational; kept only if it passes the pinned
  manifests exactly as a built pool does) or, failing that, built from the
  pinned sources (about 4 minutes, about 2.3 GB of RAM). Either way it is kept
  at the default path, so later starts neither fetch nor build. A v5.1 pool file
  named by `FUGAL_BENCHMARK_POOL_V5` / `FUGAL_POOL_FILE_V5` is refused with what
  to do.
- A follower that did not run the previous epoch (a restart, a missed epoch)
  now waits, after collecting, for the root's reveal of that epoch (polled to
  three quarters of the epoch) and rebuilds from it before scoring, instead of
  failing at the end of the epoch and missing the next one too. If the reveal
  does not come in time it says so before doing the work (operational: what is
  scored is unchanged).
- A router epoch that fails after its weights deadline now sets mechanism 1's
  weights for the epoch the chain is in, so they do not go stale while
  mechanism 0 recovers.
- Remove old entries from `FUGAL_TEE_MEASUREMENTS`: entries named there are not
  cut at the switch (the validator names them at startup).
- A validator still on v0.12.x at the block cannot follow the new starting
  menu: it carries its old menu with an `ALARM`, refuses the miners' proofs and
  its weights stop following the root's. See `docs/VALIDATOR_GUIDE.md`, "v0.13.0".

### Miners
- **Redeploy on the signed v0.13.0 image** once validators have upgraded, and
  before the block. It behaves exactly like the current image until the block.
  From the block the current image is no longer approved, and it cannot follow
  the new starting menu either.
- Check your provider account: a call your account cannot make no longer counts
  against the model, but a proof with more than 34% of its coverage calls
  failed is still not counted that epoch.
- The starting menu is lean. Propose more models as before (automatic proposals
  stay on by default; `--v4-proposal`); joins resume at the epoch after the
  block. See `docs/MINER_GUIDE.md`, "Moving to v0.13.0".

### What does not change
- The score formula (RouterArena's), the take and update margins, N_MIN, the
  85/10/5 split scaled by 1/2, the menu cap of 64, the router file format and
  its caps, `route_text`, the exam remix, the live exam embeddings, the 34%
  failure bound on a proof, and mechanism 1's scorer.
- Before the block every epoch, menu, spec and reveal is what v0.12.x computes.

## [0.12.6] - 2026-12-04

### Root validator: the menu keeps an entry that some miner still answers
- From the menu of epoch 26810 (`menu_rules.HEALTH_HOLD_FIRST_EPOCH`), the menu
  step does not retire an entry as `failing` while at least one coldkey still
  answers it: at least 5 of its exploration calls in the window answered, with at
  most 30% of them failed. Calls that fail for some miners while another's are
  answered point at those miners' accounts, not at the model. An entry whose
  calls fail for every eligible coldkey retires as before; `gone` is unchanged.
  The step logs such an entry as `retire_waits` (`failing`).
- Menus before that epoch are derived exactly as before. No reader of a
  published menu changes: followers and miners' TDs accept a menu that keeps the
  entry and one that retires it alike. The root needs this release; a follower
  on an older release runs the root's menu as always, and its menu audit may show
  the kept entry as a difference.

## [0.12.5] - 2026-12-03

### Validators: a hotfix (no consensus change)
- **Mechanism-1 weights are set again every epoch.** Since v0.12.0 the loop waits
  for the next boundary to build the next exam spec, and the mechanism-1 step ran
  after that wait, past the epoch's weights deadline, so validators on v0.12.0 to
  v0.12.4 stopped setting mechanism-1 weights (100% burn) from e00026782. The step
  now runs right after the router's weights, before that wait. Every validator on
  v0.12.x should take this release (the auto-updater installs it by itself).

## [0.12.4] - 2026-12-03

### Root validator: a hotfix (no consensus change)
- **The root's menu publisher now checks its menu under the v5.1.1 rules** (host
  service tiers, request updates), as every other reader does. Without them it
  refused its own menu adopting the signed list serial 2 (which names Gemini's flex
  tier) at e00026788, so the menu stopped advancing and the epoch ran on the
  previous one. Followers were unaffected (they always used the gated rules); only
  the root needs this release.

## [0.12.3] - 2026-12-03

### Validators (no consensus change)
- validators: the auto-updater supports pm2. `install.sh --pm2 <name>` adopts the
  pm2 process once (it then runs through `/opt/fugal-releases/current`); each
  update repoints that link and runs `pm2 restart --update-env`, reading the
  idle window and READY from pm2's log files, and points it back on failure.
  The systemd path is unchanged ("Auto-update (optional)", "pm2", in the guide).

## [0.12.2] - 2026-12-03

No consensus change: scores, weights, exam specs, reveals' consensus fields,
menu decisions and both consensus digests (v4 and v5 sections, `CLASS_PINS`)
are what v0.12.1 computes (`scripts/check_determinism.py --perturb`: every
stage identical).

### Validators: a version note on chain
- **Each non-root validator writes the release it runs into its commitment
  at startup:** `fugal-validator:0.12.2;auto=1` (`auto=1` when it runs from an
  auto-updater release directory). One write, only when it changed, never in
  `--check` or mock mode, and best effort: a failure is logged and the
  validator starts as before. Never written by the root, by a root hotkey, by
  a validator that publishes its own reveals, or over a commitment it does
  not recognise (`fugal_subnet/validator_note.py`). No reader of commitments
  can take it for a head, a proposal, a join, a reveal or a schedule pointer
  (`docs/INVARIANTS.md`, "Validator version note"; `tests/test_validator_note.py`).
  The auto-updater needs no change: its release directories are recognised by
  their layout, so updaters installed before this release are too.
- **`scripts/validator_versions.py`** (read-only, no wallet): every validator
  UID with a permit, its stake, its note (or `no note: older than 0.12.2`)
  and how long ago it last set weights. See `docs/VALIDATOR_GUIDE.md`,
  "Version note".
- The per-epoch `Collection:` line no longer counts a validator's note as a
  miner's head commitment.

### Miners: smarter automatic proposals (needs a new TD image)
- **Host choice:** only hosts the signed list in force allows and the public
  listing shows healthy; the lab's first-party host first (from the list's
  first-party rule, e.g. google-ai-studio for Google, amazon-bedrock for Amazon),
  then third-party hosts at 8 bits or more, and a sub-8-bit third-party
  quantization only when nothing better passes.
- **Health re-hosts:** an entry the miner saw on the menu that is retired
  `failing` or `gone` is re-proposed under the same id on a healthy allowed
  host order other than the one that failed, when the re-pin rule allows it
  (request updates, from the v5.1.1 block). Each epoch: re-hosts first, then
  new models, newest first; still one proposal at a time, an explicit
  `--v4-proposal` wins, ids in cooldown for any other reason are skipped.
  Public pages only: no key, no spend. See `docs/MINER_GUIDE.md`.
- **Where it runs:** the auto-proposer is part of `neurons/miner.py`, which is
  the TD image's entrypoint (`deploy/dstack/docker-compose.yaml`). Miners get
  this only on a release image built from v0.12.2 (a new image digest, compose
  hash and approved entry); a TD on the current image keeps proposing the
  v0.12.0 way, which stays valid.

## [0.12.1] - 2026-12-02

### Validators: an upgrade fix (no consensus change)
- **A v5 pool file from before v0.11.0 at the default path no longer stops the
  validator.** `data/benchmarks/pool_v5.json.gz` holding the old 63,411-question
  pool (placed for v5, kept by an in-place upgrade, or copied forward by the
  auto-updater) is moved to `pool_v5.pre-v51.json.gz` and the v5.1 pool is built.
  A file named explicitly (`FUGAL_BENCHMARK_POOL_V5` / `FUGAL_POOL_FILE_V5`) is
  still refused with what to do. Found upgrading the root validator. Miners: no
  change (the miner image stays `image-v2026.12.02`).

## [0.12.0] - unreleased

### Upgrade before block 9,642,240 (epoch e00026784): one switch to protocol v5.1 + v5.1.1, and the subnet resumes
- **One release, one block.** v0.11.0 and v0.11.1 were never shipped on their own:
  v0.12.0 carries both, and the v5.1 and v5.1.1 blocks are the same block
  (`scripts/release.py blocks v5_1=BLOCK v5_1_1=BLOCK`). Upgrade before it.
- **The pause ends at the v5.1 block.** `SUBNET_PAUSED` stays set in this
  release, but with the v5.1 block compiled a validator runs its epochs in
  full before the block (collection, exam specs, seat evidence, reveals) and
  burns the whole miner weight of mechanism 0. From the block it pays under
  protocol v5.1. A validator that never upgrades keeps burning (v0.10.1).
- **Protocol v5.1** (the seat and exam fixes decided 2026-11-29): the seat
  goes with the router file; the holder's update takes over at its first
  verification with a fallback; a win needs 1,000 paired questions; vote cost
  is the menu price times attested tokens; random referees with the
  all-failed rule; the exam sized by coldkeys with a calmer plausibility
  check; the ~95k question pool; the Ethics_justice answer key corrected; the
  holder's router published with its reveal.
- **Remixed exam items.** From the block, each multiple-choice exam item's
  options are shuffled (its answer key remapped) with randomness that exists
  only after the routers it judges were committed, so routers are scored on
  unseen variants.
- **Live exam embeddings.** From the block, the root validator computes the
  epoch's exam embeddings and publishes them; every other validator
  recomputes them, verifies them within a tolerance and uses the root's bytes.
  **Validators now load the pinned Qwen3-0.6B backbone** (peak ~4.1 GB of RAM
  while embedding, about 6 minutes per epoch on 2 CPUs; an 8 GB host is
  recommended).
- **Task profiles and honest cost:** see `docs/HOW_IT_WORKS.md`.
- `scripts/set_v5_1_block.py` sets the block (also through `scripts/release.py
  blocks v5_1=BLOCK`). The miner's TD reads the block from its image, so the
  image is built after the block is set.
- **Dense coverage.** From the block, each exam spec carries the epoch's coverage
  layout: a few coverage questions answered by every full menu entry, spread
  across the ring's hotkeys (the per-hotkey call budget and spend cap are
  unchanged; new entries keep their scattered coverage for the join gates).
  Validators check coverage as a set of (question, entry) cells; B* counts a
  cell once, at its coldkeys' median. Every grade is published as before.
- **Re-hosting by proposal.** A proposal may change only the hosts of an entry
  already on the menu (or one retired for failing/gone hosts within 48
  epochs): the entry keeps its id at the next revision, and its cost
  measurements restart.
- **Host service tiers.** A signed allowlist of format 3 may name a host's
  service tier (e.g. `google-ai-studio/flex`); an entry may pin a tier only
  when the list in force names it. The owner signs and publishes the list.
- **The site follows the leader early.** From the block each reveal's seat
  evidence carries every comparison's point estimate (`mean`, in the bound's
  units) and a `site` section (holder, B\*, each contender against the holder
  and B\*); `fugal_subnet/site_leader.serve_choice` reads it: fugalai.com
  serves a challenger estimated ahead of the holder and B\* on 1,000+ paired
  questions, else the holder, else B\* itself. Published only: seat and pay
  are unchanged, and earlier reveals are byte for byte the same.
- `scripts/set_v5_1_1_block.py` (also `scripts/release.py blocks v5_1_1=BLOCK`)
  sets the v5.1.1 block; v0.12.0 sets it to the v5.1 block (one switch), and
  the image is built after both are set.

### New models in about two epochs
- **A new model is examined the epoch after it joins.** From the v5.1.1 block
  the exam spec of k+2 is built on the menu of k+1 with its joins applied,
  read at k+1's boundary by every validator (`v5_epoch.spec_menu_epoch`);
  validators write reveal k just after that boundary. A router that carries
  a row for an entry admitted for E is examined on it at E+1 (was E+2).
- **No coverage gap after the gates.** With dense coverage, a newly full
  entry keeps its drawn coverage cells until the menu counts 100 pairs
  (`dense_coverage.keeps_drawn`); before, it had no coverage label in its
  first two full epochs.
- **Fix: a re-pin of a provisional entry is refused** (`refused:provisional_repin`).
  Admitted, it made every node refuse the epoch's whole join delta.

### Miners
- **Automatic proposals, on by default** (`--no-auto-propose` /
  `FUGAL_AUTO_PROPOSE=0` to turn off; an explicit `--v4-proposal` wins): each
  epoch, after serving a proof, the miner proposes the newest model on
  OpenRouter's public listing that the signed list and the rules would admit.
  Public pages only; no key, no model call, no spend.

### Router heads
- **Head format 2 (from the v5.1.1 block).** A head may carry one hidden layer
  (`W1`, `b1`, `W2`, `b2`, H <= 64, `head_format` = 2), evaluated exactly on every
  validator (exact products, `fsum`, float32 rounding, ReLU, the pinned odds table).
  Picks are priced at each entry's pick cost, as for a linear head. It is optional:
  on unseen RouterArena questions it ties a linear head, and the exam decides. Before
  the block every head loads exactly as today. `fugal_subnet/head_v2.py`.
- **Row-norm caps on every head (from the v5.1.1 block).** Each linear row within
  `HEAD_ROW_NORM_CAP_LINEAR` = 10, each hidden-layer row within
  `HEAD_ROW_NORM_CAP_HIDDEN` = 3, checked exactly; an over-cap head is refused.
- **No trial for format-2 heads** (`HEAD_V2_TRIAL_EPOCHS` = 0): a hidden-layer head
  competes for the seat from the block, like a linear one (verified across x86 and
  aarch64, against fugal-core, and in both rehearsals). The head book marks a format-2 head with a sixth
  `heads_v5` field.
- **Reference trainer:** `scripts/train_head.py --v5` trains a capped linear or
  hidden-layer head by projected gradient.

## [Unreleased]

- **Relay image 2 (`inference-image-v2026.12.01`)** adds SayGM, Engy, Chutes
  and Cheaper Inference as upstreams, beside image 1's OpenAI, Anthropic,
  Google and OpenRouter. Digest
  `sha256:51b413534edc5bdd58f5826a06a6af75f93d35a3a3b47c27ea360bde8377c47e`,
  frozen compose `deploy/relay/app-compose.frozen-2026-12-01-finney.json`
  (compose hash `95f8572b85cfb01adb006b5244e3e79c603a36295576fc3b4327cb721eaf8aa1`);
  image 1's frozen compose stays. Miners only: validators need nothing, and
  mechanism 0 is unchanged.

## [0.10.1] - 2026-11-30

### The subnet is paused
- `config.SUBNET_PAUSED = True`: a validator on this release collects and
  scores nothing, and every epoch sets the whole weight of mechanism 0 to the
  burn UID (`neurons/validator._run_paused`). Mechanism 1 is unchanged.

## [0.10.0] - 2026-11-30

### Upgrade before block 9,628,200 (about 16:27 UTC on 2026-12-01): mechanism 1 (inference) starts paying
- **What this release is.** It schedules mechanism 1's payment on mainnet.
  It compiles the activation block (`config.FINNEY_INFERENCE_LEDGER_ON_BLOCK`
  = 9,628,200, epoch 26745), the ledger store
  (`FINNEY_INFERENCE_LEDGER_URL` = `https://fugalai.com/ledger`) and the
  gateway's ledger signing key (`INFERENCE_LEDGER_KEYS`: key id `a45aa4d1e8aeb43d`,
  valid from ledger epoch 26744). No deactivation block.
- **Before the block,** a v0.10.0 validator does what v0.9.0 does: while
  the subnet runs two mechanisms it sets mechanism-1 weights all to the burn
  UID, now logged `burn-only (before_activation)` instead of
  `burn-only (not_scheduled)`.
- **From the block,** in each epoch E it fetches the gateway's signed ledger
  of epoch E-1, verifies it against the pinned key and the chain values at
  the ledger's pinned block, and sets mechanism-1 weights from the dollars
  each miner served. Any failure burns that epoch. A ledger that is late is
  asked for again about every minute until 30 blocks before the weights
  deadline, then that epoch burns.
- **If the subnet still runs one mechanism at the block,** nothing happens
  until it runs two: the mechanism-1 step reads the count and stops, as in
  v0.9.0 (no fetch, no submission). Mechanism 0 is not affected either way.
- **Mechanism 0 is unchanged:** no constant, score, reveal or consensus
  digest moves (the activation values are mechanism 1 only and in no
  digest).
- **Validators:** `git pull && uv sync --locked --extra tee`, `uv run python
  neurons/validator.py --check`, restart, before the block. Nothing to
  configure. Outbound HTTPS to `fugalai.com` is needed from the block on.
  Emergency switch: `FUGAL_INFERENCE_SCORER=burn` (not
  `FUGAL_INFERENCE_MECH1=0`). A validator still on v0.9.0 after the block
  keeps burning mechanism 1; while validators holding most of the stake run
  v0.10.0, the miners are paid. Details: `docs/VALIDATOR_GUIDE.md`,
  "Upgrading" and "Mechanism 1's scorer".
- **Changed since the v0.9.0 notice: the emission split is 50/50.** The
  subnet owner's split call is `[32768, 32767]` of 65535 (mechanism 0,
  mechanism 1), not `[58982, 6553]` as v0.9.0's notes said. No code reads a
  fixed split: validators and the gateway read it from the chain.
- **Router miners (mechanism 0):** nothing to do. From the split, mechanism 0
  receives half of the miner emission; with half of mechanism 0's share
  burning under v5, the v5 seat's holder then receives 25% of all miner
  emission (50% before the split).
- **Inference miners (mechanism 1):** mechanism 1 receives the other half of
  the miner emission. A miner's weight is capped by the dollars it served
  (`docs/INFERENCE_MINING.md`, "How Payment Works"); what is not earned
  burns. The first relay image is released:
  `ghcr.io/fugal-ai/fugal-inference-relay@sha256:a7fda581028e39e58c9162abb6b8ecabec556c8dcea749586fc676d14ac40159`,
  frozen compose `deploy/relay/app-compose.frozen-2026-11-29-finney.json`,
  approved entry in the signed tag `inference-image-v2026.11.29`
  (`f4be9383e31c6cc87707b2b01ace9114ed958435b524425677e63d65065aa427:f8338111c9ca57ae61127f9ae2258bd9b94cf99788b1522a9518da99dd4fbe5d`).
  Four providers: OpenAI, Anthropic, Google (Gemini API) and OpenRouter;
  each served one real request through that image on a live GCP TD on
  2026-11-29. Entry is by invitation. In each epoch a validator pays the
  previous epoch's ledger, and only while the subnet runs two mechanisms: the
  first ledger that can be paid is epoch 26744's (the epoch before the
  block). If the subnet is not yet running two mechanisms at the block, the
  first ledger paid is the one before the first epoch in which it does, and
  earlier ledgers are never paid. Guide: `docs/INFERENCE_MINING.md`.
- **Not checked yet:** a paid epoch on mainnet; the ledger store at
  `https://fugalai.com/ledger` serving a real ledger to a validator; the
  relay's view of callers' source addresses, a container-only crash, two
  quotes at once, regions other than `us-central1`. The relay code ships
  more providers than the image lists; they are not usable until a later
  image adds them after their own real test.

### Added — mechanism 1: the first relay image
- The relay source the image was built from (the measured relay build,
  commit `7be3d53`): the upstream list trimmed to the four tested providers,
  the wider relay code (more wire formats and provider rules, a Vertex AI
  token path and logging check, OpenRouter's BYOK refusal) and its tests.
  The image's `fugal_subnet/config.py` and `__init__.py` are 0.9.0's, and
  its `fugal_subnet/inference/__init__.py` differs from this release's only
  in the docstring: the relay reads neither the version nor any mechanism-1
  ledger value.
- `deploy/relay/docker-compose.yaml` pins the image by digest and is byte
  for byte the compose that was measured; its header comment still says
  "NOT RELEASED", because those bytes are inside the compose hash.
- `scripts/release.py validator-tag` refuses while `fugal_subnet/config.py`
  says `PLACEHOLDER`.
- Package version 0.10.0.

## [0.9.0] - 2026-11-29

### Upgrade before block 9,614,410 (about 18:30 UTC on 2026-11-29), the earliest block at which the second mechanism is added: mechanism 1 (inference) ships switched off
- **What this release is.** The code for the subnet's second incentive
  mechanism, inference ("mechanism 1"), **switched off on mainnet**: no
  activation block, no ledger store and no ledger key
  (`config.FINNEY_INFERENCE_LEDGER_ON_BLOCK`, `_OFF_BLOCK` and
  `FINNEY_INFERENCE_LEDGER_URL` are `None`, `INFERENCE_LEDGER_KEYS` is
  empty). **Mechanism 1 pays no miner in this release.**
- **While the subnet runs one mechanism, as it does today,** a v0.9.0
  validator does what v0.8.1 does. Mechanism 0 is unchanged: no constant,
  score, reveal or consensus digest moves (the v4 and v5 digests are
  v0.8.1's). Once an epoch the mechanism-1 step reads the mechanism count and
  stops: no submission, and no log line above debug unless that one chain
  read fails (then a warning, asked again about every minute until the read
  answers; the router's epoch is not affected).
- **From the block the subnet owner raises the mechanism count to 2,** a
  v0.9.0 validator also sets its mechanism-1 weights once an epoch, all to
  the burn UID (commit-reveal, as for mechanism 0). Mechanism 1's share of
  the miner emission burns until a later release sets the block where
  payment starts.
- **Validators:** `git pull && uv sync --locked --extra tee`, `uv run python
  neurons/validator.py --check` (same flags and environment as your
  service; exit 0 = ready), restart. Nothing to configure: no
  `FUGAL_INFERENCE_*` variable is needed, and on finney none can turn
  mechanism 1's payment on. A validator not on v0.9.0 when
  the count changes sets no mechanism-1 weights until it upgrades; its
  mechanism 0 is not affected. Emergency switch, should it ever be needed:
  `FUGAL_INFERENCE_SCORER=burn` (not `FUGAL_INFERENCE_MECH1=0`, which leaves
  the last vector in force). Details: `docs/VALIDATOR_GUIDE.md`, "Upgrading"
  and "Mechanism 1's scorer".
- **Router miners (mechanism 0):** nothing to do. No new image, no
  re-provisioning, no rule change. At the on-chain change the subnet moves
  from 256 to 128 UIDs: the chain keeps the 128 UIDs that received the most
  emission (with the owner's UID and any UID still in its immunity period),
  deregisters the rest, and renumbers the ones that stay to 0-127. Your
  hotkey keeps its registration if it keeps a seat, but its UID number may
  change. From then on the miner emission is split between the two
  mechanisms: about 90% to mechanism 0 and 10% to mechanism 1 (split
  `[58982, 6553]` of 65535). With half of mechanism 0's miner share burning
  under v5, the v5 seat's holder then receives 45% of all miner emission
  instead of 50%. Mechanism 1's 10% burns until payment starts.
- **Inference miners (mechanism 1):** entry is by invitation at first. No
  relay image is released yet (the digest in
  `deploy/relay/docker-compose.yaml` is a placeholder), and the relay
  release, the registry and the final miner terms come separately. Draft
  guide: `docs/INFERENCE_MINING.md`.
- **Next:** a later release sets the activation block, the ledger store and
  the ledger key. Payment starts at that block, on every validator running
  that release, and it is announced at least 20 epochs (about 24 hours)
  ahead.
- Also in this release, merged since v0.8.1: the signed protocol schedule
  (built, off), `scripts/release.py` and the opt-in validator auto-update
  (the last two entries below).
- Package version 0.9.0.

### Changed — mechanism 1: operator scripts and the relay image
- The miner accepts the registry's current terms before provider keys are
  first pushed into a relay: `scripts/inference_provision.py --registry`
  reads `GET /registry/v1/terms`, shows it, requires acceptance (typed at a
  terminal, or `--accept-terms <version>`), records it locally
  (`--terms-record`) and pushes nothing without it; `--terms-only` accepts a
  new version without a push. `scripts/inference_miner.py register` sends
  the recorded version and no longer takes `--accept-terms`.
- `scripts/inference_miner.py status` signs its request with the wallet's
  hotkey (`X-Fugal-Timestamp`, `X-Fugal-Nonce`, `X-Fugal-Signature` over a
  `miner_status_request`) for the registry's detailed view; unsigned
  (`--hotkey-ss58`, `--public`) it shows the short public view.
- The detailed status also prints each worker's attestation and health
  check and each provider's capability check, with a plain-words note for
  the states a miner can act on (a refused key above all), and each offer's
  reason. An offer the registry calls `provider_check_failing` while its
  provider's checks are still passing (a new worker) says so, with how long
  that normally takes.
- `scripts/inference_provision.py` refuses, before anything is sent, a key
  whose prefix names another issuer than the provider it is pushed for (for
  example an aggregator's key in the `openai` file): a relay takes one push
  per boot, so a wrong key would otherwise cost a relay restart.
- The relay release note `scripts/publish_approved_entry.py` writes says the
  gateway operator, not validators, uses the relay entries.
- `deploy/relay/Dockerfile` copies the relay package and the package
  `__init__` on its path only, not the validator's scorer or its attack
  suite; `fugal_subnet.inference` loads its validator-side names on first
  use. No image is built.
- Mechanism 1's step is handed the validator's protocol schedule at all four
  call sites, the wait's re-ask included (held by the shape check).

### Added — mechanism 1: the ledger scorer turns on by block (built, off)
- `fugal_subnet/inference/activation.py`: which scorer an epoch's
  mechanism-1 weights come from is a pure function of the epoch's block and
  the release's data: burn-only before `config.FINNEY_INFERENCE_LEDGER_ON_BLOCK`,
  the signed ledger from it, burn-only again from `_OFF_BLOCK`; the store
  (`FINNEY_INFERENCE_LEDGER_URL`) and the keys (`INFERENCE_LEDGER_KEYS`, now
  each with the ledger epochs it signs for, so the gateway's key rotates at
  an epoch) ship in the release. Once the protocol schedule is on, a signed
  schedule may set either block a release leaves None
  (`inference_ledger_on`, `inference_ledger_off`); mechanism 1 reads the
  validator's schedule view and changes no schedule code. **Off**: no block,
  store or key is set, so nothing changes.
- Validators: nothing to set. On finney no local variable can turn the
  scorer on, move it, or point it at another store or key; they are ignored
  there. **`FUGAL_INFERENCE_SCORER` now defaults to unset** (follow the
  release); `burn` is the emergency switch that forces burn-only, honoured
  on every network; `ledger` is for another chain only. New, off finney only:
  `FUGAL_INFERENCE_LEDGER_ON_BLOCK`, `_OFF_BLOCK` (`CONSENSUS_ENV_INPUTS_MECH1`).
- `docs/INVARIANTS.md` M5, `check_safety_invariants.check_mechanism_1_activation`,
  `tests/test_inference_activation.py`, ten switch cases in the attack
  suite. **The v4 and v5 digests are unchanged by this entry.**

### Added — mechanism 1 (inference): the validator's plumbing, burning everything
- `fugal_subnet/inference/`: a subnet can run a second incentive mechanism
  with its own weights and its own share of emission. When the subnet's
  mechanism count is 2 or more, the validator sets its mechanism-1 weights
  once an epoch, and until an inference score exists the whole vector goes to
  the burn UID (`scoring.burn_everything`). **While the subnet runs one
  mechanism, as it does today, the step reads the count and does nothing**:
  no submission, no log line, no behaviour change.
- The step runs when the router's epoch has ended (`_inference_step` in
  `neurons/validator.py`): after its weights and saved state on a scored or a
  no-proof epoch, and, when the router's epoch failed, once in the wait
  before its retry. It never raises, makes one submission attempt by the
  router's own deadline, and reads and writes nothing of mechanism 0's. An
  epoch is submitted once however often it is retried: the record is
  mechanism 1's own `LastUpdate` on chain (storage index `netuid + 4096`).
  It submits through the SDK's weight extrinsics with `mechid=1`, because
  `subtensor.set_weights(mechid=1)` in bittensor 10.5.0 decides from
  mechanism 0's `LastUpdate` and sends nothing right after the router's
  weights.
- `FUGAL_INFERENCE_MECH1` (default on; `0` switches the step off without a
  downgrade). Operational, and classified in a list of its own,
  `OPERATIONAL_ENV_VARS_MECH1`, that no consensus section hashes: **the v4
  and v5 digests are unchanged by this entry.**
- The inference relay's approved images are a list of their own,
  `FUGAL_INFERENCE_TEE_MEASUREMENTS` (`CONSENSUS_ENV_INPUTS_MECH1`, in no
  consensus section), read by `fugal_subnet/inference/approved.py` and never
  mixed with the router miner's `FUGAL_TEE_MEASUREMENTS`: signed
  `inference-image-v*` tags, `approved-inference-entry` lines, and
  `--list inference` in `scripts/publish_approved_entry.py` and
  `scripts/fetch_approved_entries.py` (`docs/APPROVED_ENTRY_ROTATION.md`,
  "Relay image list"). Without `--list` both scripts behave as before.
  No validator reads the list: the gateway checks relays against its own
  approved-images file.
- `docs/INFERENCE_MINING.md` and `docs/INFERENCE_MINER_TERMS.md`: drafts of
  the inference miner's guide and terms. The mechanism is not live.
- `docs/INVARIANTS.md`, "Mechanism 1" (M1-M4), with
  `check_safety_invariants.check_mechanism_1_isolated` and
  `tests/test_inference_mech1.py`: nothing of mechanism 0 imports the
  package, a mechanism-1 failure pays no miner and cannot change or delay the
  router's weights, and one mechanism means no step.
- `scripts/dress_rehearsal.py --scenario inference_mech1` (Docker, a
  subtensor v493 local chain, not part of `all`): the owner's trim and count
  calls, both mechanisms' weights each in its own storage, mechanism 1's
  miner emission burned. `--chain-image` moves any scenario to another local
  chain image; the rehearsal's wallets honour `FUGAL_WALLET_PATH`.
- Validators: nothing to set. Miners: nothing changes; mechanism 1 pays
  nobody.

### Added — mechanism 1: the ledger scorer (built, off)
- `fugal_subnet/inference/artifact.py`, `pool.py`, `ledger_scorer.py`: a
  second scorer for mechanism 1, which turns the gateway's signed per-epoch
  ledger of dollars served into weights, in integers:
  `w_i = 65535 * earnings_i // max(pool, total)`, at least 1 for every UID
  that earned, the rest to the burn UID, exactly 65535 in all. **Off**: the
  scorer is still everything-to-burn (the release decides when that changes;
  see the entry above), no release pins a ledger signing key, and without one
  the ledger scorer burns everything too. Nothing changes for a validator or a miner.
- A ledger is believed only if its manifest's ed25519 signature verifies
  under a pinned key, both file hashes and sizes match, every row and the
  summary pass the published schema and the validator's own stricter checks
  (integers that are not floats or bools, no duplicate or out-of-order row,
  no unknown field, the right netuid, mechanism and epoch, totals that add
  up), and the pool the summary states is the pool the validator computes
  from the chain at the summary's pinned block (alpha valued at the larger
  of the pool's spot price and the chain's moving price, so one trade in
  that block cannot shrink the pool). Anything else is all-burn.
  A ledger not published 30 blocks before the weights deadline is all-burn
  too; before that nothing is submitted and the step asks again.
- A hotkey is paid only for a UID it held at the ledger's pinned block and
  still holds. The integer vector is submitted as integers
  (`mech1.submit_u16`), not through the SDK's float conversion.
- New, all operational and in no consensus digest:
  `FUGAL_INFERENCE_SCORER` (`burn`, the emergency switch on every network;
  `ledger` off finney only), `FUGAL_INFERENCE_LEDGER_URL` (the https store,
  off finney only), `FUGAL_INFERENCE_LEDGER_KEYS` (rehearsal signing keys,
  ignored on finney). **The v4 and v5 digests are unchanged by this entry.**
- `docs/INVARIANTS.md`, "Mechanism 1: the ledger scorer" (L1-L8), each with
  checks in `tests/test_inference_scorer*.py`; a mechanism-1 attack suite,
  `python -m fugal_subnet.inference.attacks` (42 cases, 0 broken).
- `tests/fixtures/inference_example_epoch/` and
  `tests/test_inference_example_epoch.py`: one epoch's five files as the
  gateway's finalizer wrote them (constructed, signed with a test key no
  release pins), verified and scored on their real bytes. The chain they
  name is made up, so the comparison with a chain is stubbed there.

### Added — mechanism 1: the relay an inference miner runs (built, not released)
- `fugal_subnet/inference/relay/`: a small server for a TDX confidential VM
  that holds its miner's own model-provider API keys, takes requests only
  from the gateway and forwards each to one host of a fixed list inside the
  image (`upstreams.json`). `python -m fugal_subnet.inference.relay`.
  **Not released**: no release relay image has been built or published,
  there is no frozen compose, and the digest in
  `deploy/relay/docker-compose.yaml` is a placeholder. A test build ran once
  on real TDX on GCP on 2026-11-27 and the gateway's real verifier accepted it
  (`deploy/relay/README.md` says what that test did and did not settle).
  Nothing changes for a validator or a router miner.
- `scripts/inference_provision.py` (verify the relay's attestation, push the
  keys sealed, verify again, write the public worker record) and
  `scripts/inference_miner.py` (`terms`, `register`, `offer`, `withdraw`,
  `status`). `docs/INFERENCE_MINING.md` shows their command lines.
- The relay's sealed push has a closed field list of its own
  (`relay/keys.py`: the hotkey's address, a node secret, the provider keys).
  The router miner's provisioning payload and its field list
  (`fugal_subnet/tee/provision.py`, `tests/test_provision_schema.py`) are
  unchanged.
- A `relay` extra in `pyproject.toml`: `aiohttp==3.14.5` and
  `cryptography==50.0.1`, the versions `uv.lock` already resolved (aiohttp
  through the chain SDK). An extra, not a dependency of validators; no
  locked version moved. The relay image installs from
  `deploy/relay/requirements.txt`, written from the same lock.
- `check_safety_invariants.check_mechanism_1_isolated` holds the relay to an
  import list of its own (`MECH1_RELAY_MAY_IMPORT`): the relay and the
  validator's side of the package import nothing of each other, and nothing
  mechanism 0 imports may import any of `fugal_subnet.inference`.
- **The root `Dockerfile` copies `fugal_subnet/` whole, so the next router
  miner image will contain the files of `fugal_subnet/inference/` (the
  validator's side and the relay) as well.** The miner imports none of them
  and nothing in the TD runs them, but they are bytes of the measured image:
  that image's digest, compose hash and approved entry are new ones, as for
  any release that changes a file under `fugal_subnet/`. The root
  `Dockerfile` is unchanged. **The v4 and v5 digests are unchanged by this
  entry.**

### Changed — mechanism 1: fixes from an independent review (built, off)
- A "not yet" answer is asked again: while the step's answer is pending,
  deferred, a failed submission or the rate limit, the validator's wait for
  the next epoch steps mechanism 1 again every 60 seconds until it has
  submitted for that epoch, so a ledger that never arrives burns once at the
  cutoff instead of leaving last epoch's vector paying. A fourth call site,
  held by `check_mechanism_1_isolated`.
- The whole step has one time budget (90 s, a worker thread) and does not
  start within 8 blocks of the epoch's weights deadline, so it ends before
  the router's next epoch; a step left running past its budget submits
  nothing. The UID table is read as the selective metagraph's hotkey field.
- A ledger's pinned block must be exactly the first block of the epoch after
  the ledger's (it was: that block or any later one up to publication).
- Every pool read refuses its storage item's default (a node that no longer
  keeps the block can answer defaults instead of an error) and asks the
  archive, or waits; it no longer computes a pool from defaults and burns
  while its peers pay.
- The ledger fetch asks for `identity`, refuses any declared content encoding
  and caps the bytes on the wire.
- `FUGAL_INFERENCE_MECH1=0` leaves the last vector in force; the emergency
  switch is `FUGAL_INFERENCE_SCORER=burn`, honoured on every network, finney
  included. A warning at start says so when the
  step is off and the last vector pays miners.
- The relay no longer forwards `anthropic-beta` or `openai-beta`, and
  `/v1/responses` is off its upstream list (a new relay image measurement).
- **The v4 and v5 digests are unchanged by this entry.**

### Added — a signed protocol schedule (built, off) and a release tool
- `fugal_subnet/protocol_schedule.py`: a switch whose code ships in a
  release can take its block from a document the release key signs. The
  root names it in its commitment (`sched:<serial>:<digest>`, a third field
  old readers do not look at), and every validator and miner's TD folds that
  pointer at every boundary, verifying the signature against the signers
  inside the image. Forward only; a block may be set or moved only two epochs
  (`SCHEDULE_LEAD_EPOCHS`) after the chain first shows it, and a passed one
  never moves. Design and trust argument: `docs/decisions/SIGNED_SCHEDULE.md`.
  **Off**: `FINNEY_SCHEDULE_FROM_BLOCK` is `None` and no switch is
  schedulable, so nothing reads or writes the pointer on finney and no
  behaviour changes. A later release switches it on.
- `scripts/release.py`: one command for a release (blocks, the schedule,
  build tag, freeze via `dstack-cloud prepare`, approved-entry tag message,
  strict tag verification, validator tag, Discord notice). Dry run by
  default; it never signs, pushes or uploads.

### Added — opt-in validator auto-update (ops only)
- `deploy/autoupdate/`: a timer that installs signed `validator-vX.Y.Z` release
  tags side by side, runs `--check`, switches the service with a systemd
  drop-in only in the idle part of an epoch, and rolls back when the READY line
  does not appear. It trusts only tags signed by the release keys pinned at
  install time and only moves forward. Opt-in: nothing changes for a validator
  that does not install it, and no scoring or runtime behaviour changes
  (`docs/VALIDATOR_GUIDE.md`, "Auto-update (optional)").
- Releases that validators should pick up automatically get one signed
  `validator-v*` tag on the merged commit (the signer's command is in the
  guide).

## [0.8.1] - 2026-11-25

### Upgrade TONIGHT (by ~03:00 ET Thu): v5 commit blocks from block 9,587,520 (e00026632, ~Wed 2026-11-25 19:52 ET)
- **The v5 seat can fill.** v0.8.0 recorded a head's commitment as the v1
  seniority key (registration × 10^10 + commit), so its commit epoch looked
  far in the future and every earlier exam dropped out of the memorisation
  filter: each epoch scored only its own exam and no comparison reached
  N_MIN_V5 (reported 2026-11-25). From block 9,587,520
  (`FINNEY_V5_COMMIT_FIX_BLOCK`) v5 records the raw commitment block; the
  head book, its owner and the walk order use it too (a stored key reads as
  key % 10^10). Earlier v5 epochs replay as published.
- **Commit epochs are block epochs.** `v5_epoch.commit_epoch` divided a block
  by EPOCH_INTERVAL (seconds); it is now slicer's epoch index (block //
  blocks_per_epoch). With only the raw block, every published question would
  have counted.
- Validator-only: no new miner image. `git pull && uv sync --locked --extra
  tee`, restart. Nothing else to set.
- **Why an early block is safe:** until a comparison reaches N_MIN_V5 (the
  first exams count from e00026629, so not before about 04:00 ET Thu) no seat
  can fill, and a v0.8.0 and a v0.8.1 validator set the same weights (every
  share burns). Every validator must run v0.8.1 before then.
- Package version 0.8.1 (v0.8.0 still reported 0.7.0).

## [0.8.0] - unreleased

### Upgrade BEFORE block 9,585,720 (e00026627): protocol v5
- **Protocol v5 switches on at block 9,585,720** (compiled as
  `FINNEY_V5_ACTIVATION_BLOCK`; the finney compose sets
  `FUGAL_V5_ACTIVATION_BLOCK` to the same value). Until that block everything
  runs v4 exactly.
- **Validators:** update, `uv sync --locked --extra tee`, `python
  neurons/validator.py --check`, restart, before the block. Keep an archive
  endpoint behind the connection (`FUGAL_ARCHIVE_ENDPOINTS`).
- **Miners:** a new TD on the v0.8.0 image with its frozen finney compose
  before the block; keep the v4 TD serving until then. Retune your head's
  `lam` (it is now read) and retrain for the new exam (`docs/MINER_GUIDE.md`,
  "Moving to protocol v5").
- At the block the seat and the evidence window start empty, and every share
  burns until a router beats the best single model.

### Changed — protocol v5: routers are paid for RouterArena's score (consensus)
- **The score is RouterArena's own trade-off.** A head is judged on the
  answers its real picks get and what they cost, on fresh questions:
  S = accuracy − ln(mean cost per query)/k, with k taken from RouterArena's
  formula at the two compared routers' costs (`fugal_subnet/arena_score.py`,
  `docs/decisions/ARENA_V5.md`). Prediction odds no longer decide the seat.
- **A RouterArena-like exam pool:** questions from the same public source
  datasets RouterArena samples, none of RouterArena's own items, weighted to
  its dataset mix and graded the way it grades them (`graders_arena.py`,
  pinned).
- **Heads pick with their own `lam`** (in (0, 10000]): argmax of the
  predicted success minus lam × the entry's pick cost.
- **The exam.** Each epoch the root publishes, two epochs ahead, the exam
  questions, every contender's picks and the cells (question, entry) where
  picks differ (`fugal_subnet/exam_v5.py`); every validator recomputes it.
  Each cell is answered by three miners of different coldkeys inside their
  TDs; neither compared operator's votes ever judge a comparison.
- **The seat** (`fugal_subnet/seat_v5.py`): a contender takes it by a bound
  over the holder above +1/4 S-points; every payable seat must also beat the
  best single menu entry (B*); an empty seat fills on merit, never by a draw;
  the holder's own retrained successor replaces it unless shown worse.
  Pay stays 85/10/5; a seat that does not beat B* burns its share.
- **Half the miner emission burns** (`MINER_PAID_FRACTION_V5` = 1/2): the
  85/10/5 seat vector is scaled by 1/2 and the other half goes to the burn uid
  every epoch. Validator-only; the miner image is unchanged.
- **Removed from the v5 path:** the odds test and the reference R, the
  challenge (`--v4-challenge*` do nothing from the block), the activation
  tie draw, the cost-aware random exploration share (a small coverage share
  stays, so new entries still get labels).
- **Spend:** about $0.9 an epoch of measured calls per hotkey (exam cells
  plus coverage), plus the confidential VM.
- **Release tooling:** `scripts/set_v5_activation_block.py`,
  `check_safety_invariants.py --release-v5`, `scripts/rehearsal_v5.py` and
  `dress_rehearsal.py --scenario v5_flip`.

## [0.7.0] - 2026-11-22

### Upgrade BEFORE block 9,572,760 (epoch 26591): protocol v4
- **Protocol v4 switches on at block 9,572,760** (compiled as
  `FINNEY_V4_ACTIVATION_BLOCK`; the finney compose sets
  `FUGAL_V4_ACTIVATION_BLOCK` to the same value). Until the block everything
  runs v3 exactly.
- **Validators:** update to `main` at or after the merge that adds the
  v0.7.0 frozen composes, run `uv sync --locked --extra tee`, then
  `python neurons/validator.py --check` (exit 0, a `READY:` line ending
  `v4 ok (block 9572760, ...)`), then restart, before the block. Every
  validator must run v0.7.0 before the root's first v4 commitment. Keep an
  archive endpoint (finney's default) behind the connection: across the
  block the published set is read from the release's seed forward.
- **Miners:** provision a TD on the v0.7.0 image with its frozen finney
  compose before the block, with a v4 head (rows keyed by menu entry id);
  keep the v3 TD serving until the block (`docs/MINER_GUIDE.md`, "Moving to
  protocol v4").
- At the block the seat and the evidence window start empty.

### Added — protocol v4 (consensus; from block 9,572,760)
- **A live menu.** The menu starts as the pinned seed
  (`menu_v4_seed.json`, a9fc6275..., 59 entries) and changes by published
  rules: provider prices followed at refresh epochs, failing entries
  retired, and new entries proposed on chain by any miner from a lab and
  host on the signed list, measured by the field and joined without a
  release (`docs/decisions/LIVE_MENU_V4.md`, `docs/decisions/FAST_CROWN_V4.md`).
- **The first signed lab and host list** ships:
  `fugal_subnet/signed_lists/menu_allowlist.json`, serial 1, 19 labs and 26
  hosts, signed by the release key under `fugal-list@fugalai.com`.
- **The seat on odds, with an optional challenge.** A head takes the seat by
  beating the holder (or the reference) on odds over fresh labels, showing
  its real picks are not worse in a challenge of 500 or 1,000 questions it
  chooses to pay for, and beating earlier contenders
  (`docs/decisions/SEAT_MINIMAL_V4.md`). Every miner answers exploration
  each epoch (about $0.78 of measured calls); the 200 daily scored questions
  go away.
- **Measured costs.** Routing is priced from the menu's measured costs, not
  a fixed table.
- **Miner options** over provisioning: `--v4-challenge` (0, 500, 1000),
  `--v4-challenge-usd` (the dollar ceiling on a challenge's realised spend,
  default 100, checked against an estimate first) and `--v4-proposal`.
- **A memorisation check** on questions published before a head's commit,
  from the published-set seed (`published_v4.json`, through e00026509),
  brought forward by the root's reveals.
- **`--check`** on both neurons, and READY lines that say what v4 needs.
- `scripts/set_v4_activation_block.py` sets the block in the code, the
  finney compose and these notes together.

### Added — verified heads are published by hash (validators; a notice for miners)
The root validator now uploads the bytes of every head it verified to the
reveal bucket, `heads/<netuid>/<sha256>.npz`. A head that holds or has held a
seat is published with the reveal that lists it (one epoch later at the
current commit-reveal period); any other verified head 32 epochs (about 38
hours) after the epoch it first verified in, whether or not it is still
served. A `heads.json` beside each reveal says where each published hash is
and which are not due yet. Operational: the reveal, its commit hash and the
consensus digest are unchanged, and an upload failure costs a warning and a
retry, never an epoch. `FUGAL_PUBLISH_HEADS` (unset: the root only; `1`: this
validator too; `0`: off) and `FUGAL_PUBLISH_HEADS_AFTER_EPOCHS` (default 32;
`0`: every head with the first reveal that lists it).
`fugal_subnet/head_publisher.py`, `reveal_sync.fetch_head`,
`docs/VALIDATOR_GUIDE.md` ("Published heads"), `docs/INVARIANTS.md`.
- **Miners:** from v0.6.1 your verified head's bytes become public, not only
  its hash, routing and odds: with the reveal once it holds or has held a
  seat, otherwise 32 epochs after it first verified. Scoring and the copy
  rule are unchanged (`docs/MINER_GUIDE.md`, "Reading the published
  reveals").
- **Validators:** nothing to do. A validator that is not the root publishes
  nothing unless it sets `FUGAL_PUBLISH_HEADS=1`.

### Fixed — a TD outside us-central1 can be provisioned (issues 129, 179)
- Validators have accepted an attestation key from any region since proofs
  began to carry their Google intermediates: the chain is held to the pinned
  EK/AK root by signature, and no region is named in it. The operator's own
  check was not: `provision.push` and `provision_td.py --inspect` verified a TD
  against the vendored us-central1 intermediate only, so a TD anywhere else was
  refused before it got its key and head. They now build the chain a proof
  would carry (`provision.operator_tpm_chain`: vendored, else fetched from the
  issuer address in the TD's certificate, from Google's CA content addresses
  only and never through a redirect), or take it from `--tpm-intermediate`.
  `--inspect` prints the key's zone and chain.
- Miner (next image): a miner whose startup fetch of its intermediates failed
  asks again before each epoch instead of producing refused proofs until it is
  restarted, and the fetch takes http(s) addresses only.
- No change to what a validator accepts; nothing a validator runs fetches.
  `run_tee_attacks` gains four cases (a certificate that may not issue, an
  expired intermediate, a CA of the attacker's own at a Google CA address, an
  issuer address aimed at the operator's machine).

### Added — protocol v4 building blocks (no effect on v3; nothing reads them before a v4 activation block)
- `fugal_subnet/menu_rules.py`: the compiled rules a v4 menu entry must pass
  (lab and host allowlists, a pinned host order with fallbacks off, one
  quantization, the fixed reasoning settings, the answer limit, duplicates
  and cooldowns), each a pure function that names the rule it refused under;
  and signed lists, verified in process and offline
  (`docs/decisions/LIVE_MENU_V4.md`, sections 6 and 13.4).
- The release keys in `deploy/keys/allowed_signers` are also listed for the
  signature namespace `fugal-list@fugalai.com`. Tag verification is
  unchanged. `deploy/keys/README.md` has the signing and verification
  commands; `scripts/signed_list.py` prepares and checks a list.
- `data/menu_allowlist.draft.json`: an unsigned draft of the first lab and
  host allowlist, derived from the v3 menu, for the owner to review and sign.
- `scripts/check_safety_invariants.py` pins the list signers and requires a
  shipped list to carry a valid signature and a pin.
- `fugal_subnet/menu_state.py`: the v4 menu as published state (`MenuState`,
  integers and strings only), its one canonical encoding and `menu_hash`,
  the pure derivation step, and `menu_for_epoch`, the one rule for which
  menu an epoch runs on (`docs/decisions/LIVE_MENU_V4.md`, sections 4, 5 and
  9). `routing_protocol.identity_v4(menu_hash)` is the v4 proof namespace;
  the v1-v3 identities are unchanged.
- The step and the reader apply the compiled rules themselves: the step is
  handed the signed list and decides what a newer list retires and which
  filings pass; the reader refuses a committed menu that fails the rules and
  names the carried menu as the one the epoch runs on.
- `data/menu_v4_seed.json` (copy in `fugal_subnet/routing_data/`): the menu
  of the first v4 epoch, hash-pinned, rebuilt byte for byte by
  `scripts/build_menu_v4_seed.py` from a saved public listing and integer
  sums of named published reveals. Every entry passes the compiled rules
  against that listing.
- `scripts/check_determinism.py` gains the `menu_derivation` stage.
- Protocol v4 exploration (W5, inert): shares from the menu state's measured
  costs, a 16-call coverage part per miner (damped, expected-spend capped at
  $0.40) beside the 24-call cost-aware part, and each pair weighted by the
  probability of its own draw (`explore_weights.plan_shares_v4`,
  `epoch_plan.explore_shares_v4` / `exploration_plan_v4`). The
  `explore_shares_v4` determinism stage.

## [0.6.0] - 2026-11-17

### Upgrade BEFORE block 9,531,000 (~2026-11-18 04:22 UTC)
- **Miners:** re-provision on the v0.6.0 image with its new frozen compose
  (published in the follow-up composes PR) before the block. The v0.5.0 image
  plans exploration over menu A's 53 entries; from the block validators plan
  it over menu B's 60, so a v0.5.0 miner's proofs fail from that block.
- **Validators:** update to `main` at or after the composes PR merge and
  restart before the block (approved entries are read at startup, so the new
  image is approved only after the restart). A v0.5.0 validator left running
  past the block keeps menu A and diverges from upgraded validators.

### Fixed — v0.6.0 review
- The menu B grace length is consensus like the blocks: finney's 20 epochs
  are compiled in (`FINNEY_MENU_GRACE_EPOCHS`), a `FUGAL_MENU_GRACE_EPOCHS`
  that differs is refused on finney, and it must be positive everywhere
  (`config.menu_grace_epochs`).
- Approved entries and the finney default endpoints follow the chain's genesis
  hash, so a finney validator on its own node (`--network ws://…`) gets the
  release's entries too (`validator_setup.apply_for_chain`).

### Added — v3 menu B: seven OpenAI entries from block 9,531,000, with a 20-epoch grace (validators and miners)
`openai/gpt-6.2-astra@{low,high,max}` ($8 / $40 per M tokens) and
`openai/gpt-6.2-sol@{low,medium,high,max}` ($2 / $10) join the v3 menu from
block 9,531,000 (epoch 26475, ~2026-11-18 04:22 UTC). That block is compiled
in for finney and comes one epoch after the odds seat block. Their token
rows were measured: 10 calls each on the v3 request path. Menu A is unchanged,
so heads, seats, burn-in and the window carry over, and nothing changes
before the block. Exploration draws the new entries from the block. For 20
epochs (~24 h) their pairs are pooled but scored for no head. After that, a
head must give odds for all 60 entries to take or hold the odds seat.
New pinned files: `data/models_v3b.json` and
`data/benchmark_tokens_protocol_v3b.json`. See `docs/decisions/V3_MENU_B.md`.

### Changed — the miner takes its protocol from the release's compiled blocks (miners)
The miner reads its protocol, flip block and menu B block from the release's
compiled finney blocks, keyed on the chain's genesis hash. It no longer
relies on its compose's environment alone. On finney the variables may only
repeat the compiled values.

### Changed — validator upgrades are "update + restart" (validators)
Every earlier release asked each operator to paste a new approved entry, fetch
the embeddings file and set an archive endpoint by hand. Now
(`fugal_subnet/validator_setup.py`):
- approved entries come from the code: every frozen compose committed in the
  checkout (`deploy/dstack/app-compose.frozen-*-<network>.json`) with the pinned
  base measurement, except composes listed as superseded (the 2026-11-17 pair,
  which lacked the v3 block). `FUGAL_TEE_MEASUREMENTS` still adds entries;
  `FUGAL_APPROVED_FROM_CODE=0` uses it alone;
- the pinned embeddings file is fetched at startup when missing or wrong, and
  verified against the pin before it replaces anything;
- on finney, unset `FUGAL_ARCHIVE_ENDPOINTS` / `FUGAL_FALLBACK_ENDPOINTS` default
  to OpenTensor's archive and entrypoint endpoints;
- one `READY: …` line at startup, or `NOT READY: …` with the fix for each item.
Consensus-neutral: the consensus digest, every score and every reveal outside
`environment` are unchanged.

### Fixed — no "invalid escape sequence" warnings from code questions
Python 3.12 printed a SyntaxWarning for each backslash in the code questions'
test text while building the v3 pool. The parsed values were never affected;
the parse now runs with those warnings filtered.

### Fixed — the collateral startup probe only warns, and names itself (validators)
v0.5.0's startup probe of the DCAP collateral endpoint refused to start a live
finney validator when the probe failed. pccs.phala.network answers urllib's
default User-Agent with 403 while serving the verifier's own requests, so the
probe failed against a healthy endpoint and stopped the validator. The probe
now sends a named User-Agent with a 5 s timeout, and a failed probe only logs a
warning on every chain.

### Fixed — the finney compose carries the v3 block (miners)
The miner reads FUGAL_V3_ACTIVATION_BLOCK only from its compose; the first v3
composes left it out, so a miner on them would have kept serving v2 after the
v3 block. The finney compose sets it (9527760) and is re-frozen as
`app-compose.frozen-2026-11-17b-finney.json` (image unchanged);
check_safety_invariants now requires the finney compose to carry every block
the miner reads from its environment at the compiled value.

## [0.5.0] - 2026-11-17

One upgrade for validators and miners: protocol v3 and the seat-confirmation
rules. Finney blocks are compiled in: v3 and seat confirmation from block
9,527,760 (epoch 26466, ~2026-11-17 17:34 UTC); the seat is decided on odds
from block 9,530,640 (~2026-11-18 03:10 UTC). Before v3's block the release
runs v2 exactly as v0.3.2 does.

### Added — validators check the DCAP collateral endpoint at startup
A live validator asks its collateral endpoint once at startup; on finney a
dead endpoint refuses to start instead of leaving an epoch unverified.

### Fixed — v3 log labels, dedup logging with an unknown block, verify_live_miner exit
A v3 node's logs no longer name v2; dedup no longer fails to log a cluster
whose commitment block is unknown; `scripts/verify_live_miner.py` exits after
its verdict instead of hanging in interpreter teardown.


### Fixed — a follower rebuilt across the v3 flip keeps only v3 epochs (consensus, v3)
A live validator empties its comparison window when the protocol changes
(v2 -> v3). A rebuild from reveals replayed every reveal in the last 48
epochs, so a follower that rebuilt or re-anchored during the first 48 epochs
after the flip held v2 epochs in its v3 window and decided seats and weights
differently from its peers. `v2_rebuild` now replays only the reveals built
under the newest reveal's protocol (`v2_state.rules`, else
`protocol_version`); the seat-only change at the odds block keeps the
window, as live. Found by the new in-process rehearsal
(`scripts/rehearsal_v3.py`: v2 -> v3 -> odds seat, three validators, one
restarted from disk and one rebuilt from reveals, 37 checks).

### Fixed — v3 review, 2026-11-16 (consensus, v3; nothing here changes v2)
- **Startup rebuild prices.** A validator rebuilt from reveals after the v3
  flip priced the v3 epochs at v2's table, so 51 of 53 menu entries were
  unpriced and every later epoch failed ("an answered question has no
  cell"). A rebuild or re-anchor now prices the replayed epochs at their own
  protocol's table and categories.
- **Re-anchor across the flip.** A re-anchor on a reference epoch from before
  the flip, with the validator's own epochs after it, carried the old
  protocol's seat into the new window. It is now refused, state and gap
  kept, until the reference publishes an epoch after the flip.
- **A head gives odds for every menu entry.** A model a head had no row for
  was scored at the reference's odds, so a copy of the champion with its
  weakest row removed beat the champion with no skill of its own. A missing
  row now scores as certainly wrong, a head that does not cover the menu is
  published with no odds, and such a head is not eligible for the odds seat.
- **First fill on odds needs significant skill**, the test a challenger's
  odds pass against the reference, not a point estimate ≥ 0.
- **Code grader** (`graders_code.py`, new pin `8ed4730b…`): priority,
  scheduling, `fchmod` and `fchown` calls refused; thread capacity and the
  CPU count a program sees no longer depend on the TD; wider wall backstop
  (20 s a run, 60 s a question). CPU limits and the comparison are unchanged.
- **Release gate for code questions** (`fugal_subnet/code_gate.py`): a v3
  miner refuses to start with code questions in its pool unless its harness
  grades them with the code grader and the sandbox self-test passes.
- The validator refuses a v3 or odds-seat block that is not an epoch
  boundary (the miner already did), and the cost-aware exploration constants
  are in the consensus digest.

### Added — the v3 image carries the shared system prompt and the embeddings file
- `config.HARNESS_SYSTEM_PROMPT_V3`: the product's house prompt, with one
  change so it never fights a graded answer format (a format the request
  asks for takes precedence). Hash-pinned (`SYSTEM_PROMPT_V3_SHA256` in
  `check_safety_invariants.py`); the product must send the same text.
- `python -m fugal_subnet.embeddings_file fetch`: downloads the pinned
  embeddings file from `config.EMBEDDINGS_URL` and writes it only if its
  sha256 matches `config.EMBEDDINGS_SHA256`. The image build runs it, so the
  file's bytes are measured; validators run it once at setup
  (VALIDATOR_GUIDE, step 3).
- `check_safety_invariants.py`: a release that schedules v3 on finney must
  pin the embeddings hash and URL and the system prompt (`--release`).

### Added — protocol v3, not scheduled: the seat decided on a head's odds (consensus; needs a new miner image, pool, menu and embeddings file before any chain can schedule it)
Everything below is inert until a release pins the v3 pool, menu and
embeddings file and compiles in finney's blocks. v2 epochs are scored exactly
as before (the determinism check's v2 digests are unchanged).
- **Exact odds** (`head_odds.py`): a head's chance per model, as an integer in
  0..10,000 identical on every host: exact products, `math.fsum`, and a
  pinned logit threshold table instead of an exponential.
- **Every miner measures the models** (`epoch_plan.exploration_plan_v3`,
  `slicer.select_private_explore`): 8 shared exploration pairs and 24 drawn
  for each miner's hotkey, pooled per epoch (`explore_pool.py`) with one vote
  per operator, a cap per operator and a plausibility check.
- **The seat on odds** (`odds_score.py`, `champion._challenge_odds`): paired
  Brier test with a margin, skill over a per-model, per-benchmark reference,
  and net value kept as a guard; odds computed and published for every head
  from the v3 block, deciding the seat from the odds seat block.
- **Published per epoch:** `exploration_pool`, `head_odds`, `odds_shadow`,
  `single_model_table`; `v2_state.odds_digest` and `v2_state.rules`.
- **Menu entries as pinned requests** (`routing_protocol.request_for`):
  `model@effort` ids, one reasoning setting, the answer budget and pinned
  providers per entry.
- V pinned in dollars from v3 (`CHAMPION_VALUE_PER_CORRECT_USD`).
- **The v3 menu is pinned** (`data/models_v3.json`, hash in
  `check_safety_invariants`): 23 models, 53 `model@effort` entries (the
  arena.ai Text, Agent and WebDev Pareto frontiers available on OpenRouter,
  plus Qwen4 Max, Muse Spark 1.3 and Muse Wonder), each with pinned OpenRouter
  hosts, the dearer host's price, and its own answer budget (`max_tokens`, up
  to 131,072; provisional until the 128k measurement).
- **A provisional v3 token manifest** (`benchmark_tokens_protocol_v3.json`,
  pinned, status `candidate`): no paid calls; 4 rows reused from v2's
  measured means, 49 estimated by the rule in
  `scripts/build_token_manifest_v3.py`. Replaced row by row from the attested
  token medians v3 exploration publishes, at the monthly menu update.
- **Each entry's own call deadline** (`config.call_deadline_s`): 10 min at low
  effort, 15 at medium or none, 30 at high/xhigh/max, all inside the 36-minute
  collection point; v1 and v2 calls keep 420 s. The harness names the entry to
  the metering proxy (`X-Fugal-Entry`), which prices v3 calls by entry id (it
  priced by the provider model id, which a multi-effort entry is not).
- **Cost-aware exploration** (`explore_weights.py`): entries are drawn for
  exploration with a probability that falls with expected cost (floor: a
  quarter of a uniform share; exponent: the most uniform whose expected spend
  per miner per epoch is within $0.20), and every pooled pair carries its
  inverse-probability weight, which the odds score applies, so the seat test
  still estimates what uniform sampling would have. Pooled pairs also publish
  the attested call time (`latency_ms`), for routers to learn from.
- **The v3 question pool** (`loader.load_pool(3)`, `pool_manifest_v3.json`): the
  v2 sets, the v3 sets and code questions (LeetCodeDataset train, MBPP+,
  HumanEval+, CodeContests train; `benchmarks/code_sets.py`), graded by the
  pinned code grader. Categories: knowledge 20%, hard 20%, math 10%,
  instruction 15%, everyday 15%, easy maths 5%, code 15%. Left out, each as a
  counted step: every question RouterArena evaluates on, and questions every
  model failed (most likely wrong answer keys). Code problems and tests are
  fixed by a pinned keep-list built by running the sources' reference solutions
  in the grader's sandbox (`scripts/build_code_keep_v3.py`). The v3 manifest
  hashes every field a grader reads. The miner refuses to start if the code
  sandbox self-test fails, and the grading identity in commitments, reveals and
  the digest names both grader files. Pinned: 48,320 questions (pool_hash
  546db512…, content_hash 0c02baaf…), 4,867 of them code.
- `tests/test_head_odds.py`, `test_explore_private.py`, `test_odds_seat.py`,
  `test_v3_epoch.py`, `test_v3_wiring.py`, `test_v3_call_budgets.py`,
  `test_explore_weights.py`; five new stages in `scripts/check_determinism.py`.

### Fixed — failed model calls in the miner harness (next miner image)
Reported by a miner with logs and a reproduction.
- The metering proxy's accept queue was 5 while 24 calls connect at once: the
  first burst of an epoch could reset connections. It is 128, and the harness
  reconnects once when not a byte of a reply arrived.
- A 200 with a body that is not JSON, or that carries an error and no
  `choices`, is retried within the same attempts and deadline as a 429 or 5xx,
  and is recorded as a FAILED call when they run out. It used to be graded as
  a wrong answer, which also voted in the shared grade other miners are
  graded on. A content-policy or forbidden error fails at once.
- `tests/test_proxy_error_bodies.py`.

### Added — a take is confirmed on fresh questions (consensus, validators only; from an activation block compiled into the release)
The take test runs every epoch for every challenger, so heads with no real
edge over the champion pass it by luck now and then, and more heads means more
lucky passes. From the confirmation activation block a challenger that beats a
settled champion is recorded as pending, the champion keeps the seat and is
paid, and the challenger takes the seat when it passes the same test again on
at least 1,500 questions drawn after its first pass (INVARIANTS I3, "a take is
confirmed on fresh questions"). No miner image changes.
- `champion.py`: `Pending`, `SeatState.pending` / `confirm_from`,
  `seat_step` and `_live_pending`; the fresh test is the same `paired_test`
  on epochs after the pass, with its own resampling stream. A seat filled
  from empty can be taken by the plain test in the 4 epochs after the fill
  and is settled from fill + 5 (`CHAMPION_CONFIRM_OPEN_EPOCHS`). A
  champion that only missed is still confirmed against; a retired ghost is
  not (it answers no new questions).
- From the same block a retired champion's ghost bars for 8 epochs
  (`CHAMPION_GHOST_RETIRE_CONFIRM`) instead of 24: a head committed after the
  retirement can never be paired with the ghost, so the old window could
  leave the seat empty and burning for about 29 hours.
- `config.confirm_activation_block`: finney's block is in the release
  (`FINNEY_CONFIRM_ACTIVATION_BLOCK` = 9,527,760, the v3 block), and the variable
  cannot move it there; other chains read `FUGAL_CONFIRM_ACTIVATION_BLOCK`.
  Before the block nothing changes: the same weights and a byte-identical
  published seat. The consensus digest changes with the release (three new
  constants and the block).
- Measured with the shipped rule
  (`scripts/experiments/experiment_seat_confirmation.py`): ten challengers
  with no edge took a settled champion's seat in 8% to 18% of 60-epoch runs
  before and in none of 120 with the rule (thirty near-copies: 22.5% and
  2.5%). A challenger with a real edge still takes the seat, in about twice
  the epochs (+1.5 points: epoch 5 becomes 10; +0.85: median 8 becomes 18;
  +0.5: 94% of runs inside 150 epochs).
- A validator whose window is not trusted (lost or refilling) makes no take,
  and it now also passes the pending records through as published instead of
  judging them against that window, where every record read as a broken run.
- The consensus digest leaves out an activation variable
  (`FUGAL_CONFIRM_ACTIVATION_BLOCK`, `FUGAL_V3_ACTIVATION_BLOCK`,
  `FUGAL_ODDS_SEAT_BLOCK`) equal to finney's compiled block (the only value
  finney accepts), so two finney validators on the same rule publish the same
  digest whether or not they set it.
- `tests/test_seat_confirmation.py`; a `seat_confirmation` stage in
  `scripts/check_determinism.py`.

### Changed — a validator that is not the root follows it with nothing to set up, and finney refuses the configurations that failed silently (validator only; not a consensus change)
- **Followers fetch the root's reveals themselves** (`fugal_subnet/reveal_sync.py`):
  plain HTTPS from the public bucket, at startup and before every epoch. No
  `gsutil` timer and no `FUGAL_FRAME_BOOTSTRAP` (both still work). The root
  sets `FUGAL_ROOT=1`, or is recognised by publishing to the reference bucket.
- **Followers verify downloaded reveals against the root's on-chain
  commitment** (`reveal:<epoch>:<sha256>`): the reveal at the committed epoch
  must match; one newer than the commitment waits for it; every commitment a
  follower reads is recorded beside its reference directory
  (`reference-reveals/<netuid>.pointers.json`) and older reveals with a
  recorded commitment must match it; a reveal that differs is never used and
  is logged as an ERROR. The root's hotkey is in the release on finney
  (`config.FINNEY_ROOT_HOTKEY`; a different `FUGAL_ROOT_HOTKEY` is refused at
  startup); a testnet names it in `FUGAL_ROOT_HOTKEY`. Reveals published
  before a follower first ran have no recorded commitment and are accepted as
  before; hash-chained reveals in the v3 reset will cover those too. Not a
  consensus change: no reveal or digest changes.
- **Refused at startup on finney (live):** `FUGAL_V2_ACTIVATION_BLOCK` unset
  or not 9485640; no approved entry for a v2 miner image; no public IPv4 in
  `FUGAL_VALIDATOR_IP`; a follower with no reference reveals and no way to
  fetch any. Each of these used to start, look healthy and burn the
  validator's weight.
- **`Following root: seat uid N (head …), entries N, fugal vX (root vY),
  reference lag K epoch(s)`** at startup and every epoch, and an ERROR naming
  what to check when this validator's champion has differed from the root's
  for longer than verify-and-resync takes to correct.
- **Per-UID collection record:** one `Collection:` line per epoch naming the
  committed miners that ended it without a valid proof and how each query
  ended (status, seconds), and a `collection` map in the epoch log. It tells
  "never reached" from "slow" from "refused".
- The root's "v2 epochs … were not observed and no reference is set" ERROR
  after an epoch with no proofs is now a WARNING that says it is harmless
  unless the root was down. A follower without `FUGAL_REVEAL_BUCKET` is told
  once, at INFO: only the root's reveals are read.
- VALIDATOR_GUIDE: a "Minimum mainnet environment" box.
- `FUGAL_ROOT` accepts only `1`, `true`, `yes`, `0`, `false`, `no` (or
  unset); any other value is refused at startup. `FUGAL_ROOT=off` used to make
  a validator the root.
- The reveal sync's time budget also bounds a paged bucket listing, not only
  the downloads after it.
- APPROVED_ENTRY_ROTATION: a validator on finney starts only if one of its
  approved composes is frozen in its own release, so a rotation that keeps
  only a newer image's entry needs the validator release that ships it.

### Fixed
- `fugal_subnet.__version__` said 0.3.1 in the 0.3.2 release, so reveals named
  the previous version (`environment.fugal_version`; not in the consensus
  digest). A test now holds it equal to `pyproject.toml`.

## [0.3.2] - 2026-11-12

### Fixed — proof collection no longer makes miners wait behind axons that never answer (validator only; not a consensus change)
The validator queried every axon through bittensor's default dendrite session,
whose aiohttp pool allows 100 connections. An axon that never answers holds its
connection for the full 120 s timeout, so with more than 100 of them on netuid
70 the rest of the field was not contacted until those timed out. Miners whose
proof was ready and served were recorded as absent. In v2 a miss before burn-in
resets the head's burn-in, so this could keep resetting a miner through no
fault of its own. Seen on finney in e00026350 (nine miners, all UID ≥ 128; one
miner's log shows the request arriving ~127 s after the query) and e00026351,
reported by two miners from their own logs and firewall records.
- `fugal_subnet/collect.py`: `CollectDendrite`, a `bt.Dendrite` with an
  unbounded connection pool; the validator collects with it. The timeout, the
  axons queried and scoring are unchanged; the consensus digest is unchanged
  (`728bd86eb90ae405` on finney).
- `tests/test_collect_pool.py` reproduces the delay with 110 hanging axons
  against the default session and shows the fix reaching the honest miner at once.

## [0.3.1] - 2026-11-10

### Changed — the letter rule reads the answer models actually give (consensus: a new grader hash, before the v2 flip)
`letter_mcq` grades MMLU, MMLU-Pro and SuperGPQA, about two thirds of a v2
slice. It read "answer is" without regard to case and took a word's first
letter ("the answer is approximately …" read A; "the answer is clearly (B)"
read C), and otherwise looked only at the last 40 characters, so a reply that
gave its letter on the first line and then its working was misread. A miner
reported it for claude-fable-5.2 on SuperGPQA. Measured on 1,703 real replies
from the 19 v2 models through the harness: 1,321 graded correct before, 1,363
now, and none that was graded correct before is graded wrong now;
claude-fable-5.2 on SuperGPQA 29 to 39 of 50. The rule now reads an explicit
marker (a capital standing alone), then a line that is only the letter, then
a marked-up letter opening the reply, then the old fallback (INVARIANTS, I4).
- `graders.py` changes, so the grader hash changes: `GRADER_SHA256` in
  `check_safety_invariants.py` (was `IMMUTABLE_V1_GRADER_SHA256`), every
  validator's epoch commitment and the consensus digest. Grading runs only in
  the miner image, so no validator scoring code changes.
- **The image `build-v2026.11.10` is superseded and was never signed.** The
  v2 image is rebuilt from this release, with new compose hashes and approved
  entries.
- Tests: `tests/test_letter_mcq.py` (shapes from the measured replies); seven
  new letter cases in the grader attack suite.
- Nightly: the dress rehearsal checks out the ref that triggered it, so a
  branch can be rehearsed against a real chain before it merges.
- Version 0.3.1 (0.3.0 was cut on 2026-11-10 and never tagged or activated).

### Docs — fable-5.2 is no longer single-provider
MINER_GUIDE and SUCCESS_CONTRACT said `anthropic/claude-fable-5.2` had two
endpoints, both Anthropic. OpenRouter's public endpoint list on 2026-11-10
shows five endpoints across four providers (Anthropic, Google, Amazon Bedrock,
Azure), so it meets the three-endpoint rule. One Anthropic endpoint still
lists twice the catalogue price. Docs only: the price table, the token
manifest and every pin are unchanged.

### Docs — v2 is on main; the v2 embedding pass, measured
MINER_GUIDE and APPROVED_ENTRY_ROTATION pointed miners at the `release/v2`
branch, merged and deleted at v0.3.0: they now say `main`. MINER_GUIDE gains
the first measurement of the v2 pool's embedding pass (8 h 28 min on a
`c3-standard-8` in TDX, testnet 552, 2026-11-10); it had only the v1 figure.

### Fixed — the subnet watcher against a real reveal (tooling; no consensus change)
Found on the first v2 epoch of the testnet rehearsal (552, e00023374).
- `scripts/watch_subnet.py` read each uid's score as a bare number; a
  validator publishes a dict per uid, so the watcher raised a TypeError on
  the first reveal that scored a miner. Its test fixture used a bare number.
- `consensus.compute_consensus` (the offline audit; no validator calls it)
  took the consensus weights over scored uids only, so weight on the burn
  uid read as 100% divergence: two validators with identical vectors were
  both reported as outliers on every all-burn epoch. Weights are now compared
  over every weighted uid.
- Nightly: the dress rehearsal checked out `release/v2`, deleted at the
  v0.3.0 merge; both scenarios now run on main.

### Changed — the v2 composes are frozen (image `build-v2026.11.10b`, activation blocks)
Both live composes name the v2 miner image by digest
(`ghcr.io/fugal-ai/fugal-miner@sha256:6c1f85e6…3a2040f`, built from main
`3d39339`, v0.3.1 with the 2026-11-10 letter rule) and carry
`FUGAL_V2_ACTIVATION_BLOCK`: **9,485,640 on finney** (netuid 70, about
2026-11-11 21:10 UTC) and 8,414,640 on test (netuid 552, already active
there). `deploy/env/validator.env.example` carries the finney block. Frozen
files: `app-compose.frozen-2026-11-10b-{finney,test}.json`, compose hashes
`5408259ffb5e1971f7552fdef7011415737651eb5aa737996b222dd638c7e796` (finney)
and `ba6eb6f254dd6b4ef7f3f9860af1aeba00061b96f4a4d7260700f041eab5d458` (test).
The `2026-11-10` pair (image `7ba5217d…`, finney block 9,484,920) is removed:
that image carried the old letter rule and was never signed, so no approved
entry exists for it. The testnet rehearsal of 2026-11-10 ran on it (flip,
five v2 epochs, first seat; identical reveals on two validators); the
testnet twin drops `FUGAL_EXPLORE_FRACTION` as before.

## [0.3.0] - 2026-11-10

### Fixed — pre-launch review (Fable, 2026-11-09): lost proofs, no-proof epochs, the miner's hold, the release flow
- **One lost proof no longer splits a validator for good.** A validator that
  did not receive one miner's proof (the root did) had no gap, so it only
  alarmed, and its state differed for good (28 of 30 simulated cases).
  A follower that differs from the root on 3 consecutive verified root epochs
  (`v2_sync.drifted`, `DRIFT_CHECKS`) now re-anchors on it: in a star the
  root is the arbiter. The root's own outages are then followed by everyone
  (documented); a root that lost its state rebuilds from a follower.
- **A v2 epoch with no valid proof burns.** The validator set no weights, so
  after the flip the chain kept paying the v1 winners until the first v2 proof
  verified. It now sets the capped all-burn vector (`_burn_epoch_weights`;
  never raises). v1 epochs unchanged.
- **The miner's hold for the flip survives a failed chain read** (retried, as
  the validator's wait does); one dropped connection ended the process.
- **Release flow:** the image builds from a `build-v<date>` tag and
  `image-v<date>` is signed once (a moved tag was refused by validators that
  fetched it early); `fetch_approved_entries.py` takes the remote's tag (the
  signature is verified after), needs no `gh` (public API fallback), and
  refuses a tag name that is a refspec; `check_safety_invariants.py
  --release` now requires each live compose to pin its image by digest and
  set a valid `FUGAL_V2_ACTIVATION_BLOCK`.
- Docs: V is $0.49 (anchor $0.0163), confidence 0.99, the flip's burn lasts
  hours not days, followers set `FUGAL_FRAME_BOOTSTRAP` (launch step 11, env
  example), the model list is 19 since fable-5.2.

### Changed — v2 question mix: the hard category splits by pool size (consensus)
`BENCHMARK_WEIGHT_V2` is empty. The hard category was 50% SuperGPQA, 50%
integer olympiad math, so the olympiad sets and IFEval (2,118 questions,
memorisable, every cell's grade published) carried 27% of the seat test's
net value. By pool size: about 19 olympiad slots an epoch instead of 45, the
set every 99 epochs (longer than the 48-epoch window), 14% of net value. The
v2 pool manifest records no weights (its pool and content hashes are
unchanged; its file hash, in the consensus digest, moves). Golden selection
hashes updated on purpose; the slicer's weighted path keeps its vectors as a
fixture.

### Documented — best-of-N runs (accepted residual, INVARIANTS)
An operator can run several TDs on one hotkey and serve the best run. Upper
bound for a zero-edge challenger (own answers): 2 runs 6%, 5 runs 28%, 10 runs
50% of 30-epoch runs take the seat; shared cell grades limit it where many
coldkeys answer the same cell. "One run per epoch" is a v2.1 design.

### Documented — a cell with several voters is graded by majority (accepted residual, INVARIANTS)
The coldkey median of three or more votes is their majority, so a route
several coldkeys share is graded slightly above the same route under one.
Measured on mainnet v1 reveals: +0.39 points per differently-routed question
with three voters, +0.58 with five; about 0.1 to 0.15 points of net value
between typical heads, below the 0.2 margin. A mean across coldkeys would
remove it: a consensus change, to be decided on v2 reveals (v2.1).

### Documented — the accuracy marks are absolute (accepted residual, INVARIANTS)
The high-water marks are set when a champion is seated and do not follow the
field down: after a field-wide accuracy drop a better challenger takes the
seat later (12 of 20 simulated runs after a 3-point drop, 20 of 20 with
none). A mark measured on the paired questions is a v2.1 consensus change.
MINER_GUIDE: the token manifest's review date and call count corrected
(2026-11-09, 758 calls).

### Documented — the provider is the miner's account's choice; m stays 30
Measured with a few metered calls (2026-11-09): identical harness requests are
answered by different providers at different precisions, and OpenRouter
applies the account's provider settings to every request. It moves only that
operator's vote in a cell; the fix (a pinned provider per model, recorded in
the proof) is v2.1 (INVARIANTS, accepted residual). `CHAMPION_ACCURACY_VALUE`
stays 30 at launch (the whole price range is worth about 4 points); revisit
after the first week with reveal data (MAINNET_LAUNCH).

### Changed — the v2 pool leaves out 50 items the pinned grader cannot judge

Measured on the real items: IFEval's `number_bullet_lists` prompts ask for
markdown `* ` bullets, but the pinned `bullet_lines` check accepts only `- `,
so compliant answers graded 0 (31 items); `json_object` with an empty
`required` passed only the literal `{}`, so a real JSON answer graded 0 (17
items). One AIME gold is "080 or 081 (both were accepted)" and one Omni-MATH
gold exceeds 2^53, where `integer_exact`'s float comparison cannot match. Every
honest miner failed all 50, about 2.8 of each slice's 15 instruction questions.
`graders.py` is immutable, so the v2 loaders leave them out: the v2 pool is
28,986 questions (was 29,036), with a new `pool_manifest_v2.json`. The v1 pool
and its manifest are unchanged.

### Fixed — v2 seat: a ghost's seat-1 share burns even when its head serves again; a watched head with no copy record is retired
A champion that retired its head and re-committed the same hash was paid seat 1
as its own ghost while the ghost barred challengers; seat 1 taken from a ghost
is now never paid (c6df719). A champion whose copy-rule record had aged out read
as merely missed (a 3-epoch ghost) instead of retired (24 epochs); a watched
head with no copy record is now retired (2e66391). Both consensus.

### Fixed — v1 epochs compute exactly what main computes through the upgrade window
F-061's exploration rule and a float rewrite of the frame accessors had leaked
into v1, so release/v2 and main validators disagreed on v1 frames in most
random cases. Both now apply from v2 only; v1 is main's arithmetic (2c0d36d).

### Added — v2 proofs carry and bind their TPM intermediates; issuers are chosen by signature

Launch step 2. The miner builds its attestation key's intermediate chain once
at startup (`tpm.intermediates_for`: the vendored intermediate when it signed
the key, else the certificate's AIA caIssuers URL; the whole chain is
re-verified against the pinned root, and nothing that does not chain is
carried) and attaches it to every **v2** proof. `content_hash` includes
`tpm_intermediates` only when non-empty, so proofs without them keep their
hash and v1 proofs from the v2 image are unchanged for validators not yet
upgraded. Fixed while building it: Google names every EK/AK intermediate the
same, and `verify_ak_chain` took the first name match, so a key from any CA
instance other than the vendored one was refused even with its own
intermediate in the proof. Issuers are now chosen by signature among
same-named candidates, in a fixed order.

### Added — a v2 validator that missed epochs agrees with its peers again by itself

A validator that missed a v2 epoch (down, or it scored nothing) carried a
different seat state from its peers' and, through the seat's history, never
agreed again. Verify-and-resync (`fugal_subnet/v2_sync.py`,
`neurons/validator._v2_sync_step`), in a star around one root validator: a
missed epoch opens a gap on a follower (it decides as usual, and its reveals
are marked `v2_sync.unverified`); once the root's published reveals pass the
gap, the follower re-anchors on the root's state there, keeps its own
observations since, carries burn-in forward, and closes the gap on a verified
match. Only a validator with a gap follows; one without logs an alarm; the
root never marks itself unverified. Zero weights are left out of the
comparison: they never reach the chain, and a validator started from a rebuild
does not list them. Measured in simulation: exact again `hold` epochs after
the gap after one re-anchor, including a validator started from a rebuild; it
needs a stretch of about twice the hold with no seat change to converge.
`v2_rebuild` can take its snapshot from a chosen epoch. Agreement checks
(`watch_subnet`, `rehearsal_v2`) share one definition,
`v2_sync.comparable_reveal`. No scoring rule changes.
### Added — anthropic/claude-fable-5.2 on the v2 model list (19 models)

At the public OpenRouter price ($8 / $40 per million tokens), with fable-5.1's
reasoning setting; 40 metered calls on the pinned v2 pool ($0.78, billed at the
table price) give 232 prompt and 442 completion tokens on average, $0.0195 per
question, the dearest per question. Two endpoints, both Anthropic: an accepted
exception to the three-endpoint rule, documented in MINER_GUIDE. fable-5.1
stays the anchor (V unchanged). The price table pin and the token manifest move
(review record amendment); the 18 other rows are unchanged.

### Changed — v2 token means re-measured on the pinned v2 pool

`data/benchmark_tokens_protocol_v2.json` (and its `routing_data/` copy) is
rebuilt from 718 metered calls on a deterministic 40-per-model sample of the
PINNED v2 pool (the 2026-11-04 manifest was measured on a stand-in sample;
MAINNET_LAUNCH v2 release step 1). Prompt tokens rose 50-120% for every model
and completion tokens fell for most: per-question cost moves -53% to +22% by
model, and the anchor (`anthropic/claude-fable-5.1`) falls 37%, so
V = accuracy_value x anchor spend falls from 0.774 to 0.490 and spend weighs
relatively more against accuracy in the seat test. The observations replace
`data/observations/benchmark_tokens_protocol_v2.jsonl`; the review record
carries the billing check (provider $3.50 against $3.39 at the pinned table;
four models billed 19-71% off the table, recorded, prices not re-pinned: the
table is the shared yardstick). The protocol identity and consensus digest
move; every scoring stage of check_determinism is unchanged. MINER_GUIDE's
cost table is recomputed.

### Added — validators publish their egress IP; miners can admit only validators

Only validators need to reach a miner, and from protocol v2 a champion kept
offline past its 3-epoch ghost loses the seat (INVARIANTS I3, "Accepted
residual: a champion kept offline"). Validators now record their egress IP on
chain at startup (`FUGAL_VALIDATOR_IP`; a serve_axon with nothing listening,
only when the IP changed; never stops startup), and
`scripts/axon_firewall.py` keeps a miner's GCP firewall rule admitting exactly
the active validators' IPs (permit, stake, weights in the last three epochs)
to the axon. It dry-runs by default, never writes an
empty allowlist, refuses while any active validator has not published an IP
(that validator would see the miner as offline while its peers did not), and
reports any other rule still open to the world. Operational: no score or
weight depends on it.

### Changed — the v2 empty seat goes to the best measured head

Found by a new adversarial test suite (`tests/test_v2_attacks.py`) and fixed
before the flip:

- The empty seat went to the most senior eligible head, and every pre-flip
  commit ties at the seniority floor, so the first seat was a salted draw:
  N coldkeys bought N tickets, and a junk head above the accuracy floor
  could win it. It now goes to the eligible head with the highest measured
  net value over its current run (`champion.solo_value`, exact integer
  units); an exact tie (in practice a copy) goes to the earlier real commit.
- Not changed, documented (INVARIANTS I3, "Accepted residual: a champion
  kept offline"): a champion kept offline past its 3-epoch ghost loses the
  seat, and a copy that ties it keeps it. The defence is operational:
  `scripts/axon_firewall.py` admits only validator IPs to a miner's axon.
  (A first fix kept a missing seat holder in the comparison set for 24
  epochs; it let a former champion that served rarely bar every junior and
  stretched an honest outage's burn from 3 epochs to 24, so it was removed
  before release.)

### Changed — the v2 seat test runs at 99% confidence (was 90%)

The take test is re-run every epoch on a growing, then sliding, window, so a
challenger with no real edge had about 10% each epoch: in simulation with the
shipped test and constants it took the seat in 22% (near-copy) to 35%
(independent router) of 30-epoch runs, and one of ten sybil heads in 70%. At
99% those are 3%, 6% and 27%, and a challenger 2 net-value points better still
takes the seat in every run (1 point better: 63% within 30 epochs).
`CHAMPION_CONFIDENCE` = 0.99; a consensus constant.

### Fixed — a truncated TPM signature is a rejection, not a crash

A TPMT_SIGNATURE cut inside r or s raised `struct.error`, which escaped
`unwrap_attestation` and `verify_proof` (contracted not to raise on miner
input). The validator contained it to that one miner; `provision.push` and
the scripts crashed. It is now a `TpmError`. Found by planted bugs and by
fuzzing the real attestation blobs (3,000 mutations; no other escape).
Also: tests for each certificate-chain rule against a throwaway CA (an
issuer must be a CA, a missing basicConstraints, the depth bound, the root
pin, an RSA attestation key, a certificate naming the root but signed by
another key), and for each TPM and SCALE format rule at its own layer.

### Changed — DCAP collateral is fetched once per platform per epoch; stale collateral is an outage

`verify_dcap` fetched collateral for every proof. The epoch's
`CollateralBudget` now keeps it per platform (FMSPC, CA, quote type), so a
field on one platform costs one fetch instead of about 256. The certificate
chain `get_collateral` copies from the asking quote is dropped first, so each
quote is judged by its own chain and not by the first miner's. A refusal
while the collateral is outside its validity window (a stale PCCS or a wrong
clock) now raises `CollateralUnavailable` (unverifiable) instead of marking
the proof invalid. `verify_dcap` takes an optional `now`. New
`tests/test_dcap_verdict.py` runs the real library against collateral
recorded from the configured PCCS, with no network.

### Removed — the miner no longer extends RTMR3

The miner's startup extend of a "runtime identity" into RTMR3 was advisory and
never enforced (the app identity is the compose hash replayed from dstack's
log). On the live compose it could not write `/sys` and logged a misleading
warning at every start; on a compose that could, the extend would be missing
from dstack's log and every honest proof would stop replaying. The extend and
`attestation.extend_rtmr3` are removed, and a test keeps shipped code from
writing a measurement register.

### Changed — a quote from a debug TD is refused

`verify_proof` now refuses a quote whose TDATTRIBUTES DEBUG bit is set (a
debug TD's host can read and change its memory), in every mode and before any
collateral fetch. It previously relied on the cloud offering no debug TDs and
on the DCAP library. Honest TDs are unaffected (both real GCP quotes checked).
Also: tests pin the quote version and minimum length checks; an unused
`TDXQuote.report_data_bytes` property is removed.

### Security — live verification accepts only a compose hash replayed from the log

`parse_approved(require_app=True)` accepted any app half, and `verify_proof`
checked a non-compose-hash half by comparing RTMR3 with one extend of it, an
extend the miner's own code can perform. Live entries are now exactly
`<64-hex base>:<64-hex compose hash>` (case-insensitive), the single-extend
comparison is gone, and a live proof without an event log is refused. The
live validator refuses to start with any other entry shape. `run_tee_attacks`
now runs its control and every case through the live shape (entry + event
log), with cases for a runtime-identity entry and a proof with no log;
`tests/test_app_identity_chain.py` holds the chain through `verify_proof`.

### Security — the event-log replay binds each digest to its payload

`attestation.replay_event_log` proved that the chain of digests in a miner's
TDX event log reproduces RTMR3, then read the `compose-hash` payload beside
those digests without checking that the digest was computed from it. A log
with every genuine digest and a rewritten payload replayed to the signed
register, so `verify_proof` approved an application nobody had approved.
Verified on the real fixtures. The replay now recomputes each event's digest
from its name and payload (both dstack encodings) and refuses a mismatch, and
refuses an event name outside `[A-Za-z0-9._-]{1,64}` (a `:` let one digest
be read as a different name) or one that appears twice. The unused `preimage`
check (the wire format carries none) and the `upto` parameter are removed. Regression tests on synthetic and real
logs; four new `run_tee_attacks` cases.

### Fixed — epoch artifacts are written atomically; the publisher refuses a partial reveal

`commit.json` and `reveal.json` were written in place with `json.dump`, so a
crash or a full disk mid-write left a truncated file that `publish_due_reveals`
then uploaded and whose hash it committed on chain, and the `.published`
marker stopped any later retry from replacing it. Both files now go through
`write_json_atomic` (temp file, fsync, rename, like the state file), and the
publisher refuses to upload or commit a reveal that does not parse as a
complete reveal for its epoch.
### Fixed — the neurons price v1 proofs from the copy the protocol identity hashes

The validator priced v1 proofs from `data/models.json` while the protocol
identity it stamps on every reveal hashes `fugal_subnet/routing_data/models.json`;
the two are byte-identical today but nothing on the v1 path checked it. Both
neurons now read `routing_protocol.price_table(1)` (the miner keeps the
`FUGAL_MODEL_PRICES` override, which finney refuses), and
`scripts/check_safety_invariants.py` requires the two copies to be identical,
as it already did for the v2 table.
### Fixed — a pool skip-list mismatch is refused in strict mode

`loader._verify_against_manifest` returned early with a warning when the
process's `FUGAL_SKIP_BENCHMARKS` differed from the list the manifest was
built with, so a live neuron on its own skip list scored a pool nobody else
had and the check that would have said so switched itself off. Strict mode
(the live neurons) now refuses to start on a mismatch; non-strict keeps the
warning.
### Fixed — a frame rebuilt from reveals drops the voters the live epoch excluded

The live validator keeps a flagged operator's exploration samples out of the
reference frame (the two-sided detector) but published every observation and
no exclusion list, so `rebuild_from_reveals` re-admitted the flagged voter and
a validator that rebuilt its frame scored the field against a different
frontier from its peers (I1). Reveals now carry `frame_excluded_coldkeys`
and the replay applies it. Reveals from before the field re-admit as before.
### Fixed — every `FUGAL_` variable the package reads is classified; the pool inputs are digested; the reveal names the code

The classification check scanned `config.py` only, so `FUGAL_SKIP_BENCHMARKS`,
`FUGAL_POOL_UNPINNED` (benchmarks/loader.py) and `FUGAL_OPENROUTER_BASE`
(tee/runtime.py) changed which questions a neuron scores, or whether the pool
is verified at all, without being in the consensus digest or refused on
finney. The check now scans all of `fugal_subnet/` and `neurons/`; those three
are consensus variables; the fingerprint's `epoch` block carries the pinned
pool manifests' hashes, the skip list in effect, the unpinned flag and the
upstream override; and a new `code` block (`source_sha256`, `git_commit`)
names the code in every reveal while staying outside the digest.
**Every validator's consensus digest changes with this release**: upgrade
together.
### Changed — a live compose must be a frozen one; the activation block is part of the v2 compose

Both `deploy/dstack/docker-compose*.yaml` were edited after the 2026-11-03c
freeze (`FUGAL_POOL_CACHE_V2`) and matched none of the eight frozen
app-compose files, so a miner deploying from the checkout would compute a
compose hash no approved entry names. `scripts/check_safety_invariants.py`
now reports a live compose that no frozen file embeds (a warning in CI, a
failure with `--release`: the launch gate), and
`scripts/publish_approved_entry.py` refuses to write a note for a frozen file
that does not match a live compose (`--allow-drift` overrides). The docs and
`validator.env.example` now say where the activation block lives: in the
validator's environment AND in the v2 miner compose, so choosing it fixes the
v2 compose hash and the approved entry.
### Fixed — operator scripts: protocol-aware verification, a probe that can pass, tempo-derived defaults

`scripts/verify_live_miner.py` selected the slice and exploration with the v1
functions over the v1 table, so from the activation block it computed a
different slice from the validator and refused every v2 proof; it now picks
the epoch's inputs by the boundary-keyed version as the validator does.
`scripts/tdx_measurement.py --verify` built a proof with no hotkey, which
`verify_proof` refuses outside mock before the measurement check runs, and
told the operator to export a bare base that `--live` refuses; both corrected.
`scripts/provision_subnet.py` and `scripts/watch_subnet.py` defaulted the
epoch interval to 3600 (mainnet is 4320), reporting an aligned subnet as
MISALIGNED when the flag was forgotten; they now take `FUGAL_EPOCH_INTERVAL`
from the environment, else the chain's tempo x 12, and say which.
### Docs — the v2 numbers and formulas the guides and comments still had wrong

The v2 burn-in is 1500 questions (`V2_BURN_IN_QUESTIONS`), not 3000, in
MINER_GUIDE, VALIDATOR_GUIDE (new table row), the min-paired-questions comment
and `evidence.py`; V is 30 x the pinned anchor's expected spend (about $0.77),
not the champion's own spend, in MINER_GUIDE, `config.py` and `champion.py`
(whose docstring also said spend came from the frame's verbosity: it is the
cell's attested completion tokens); the Omni-MATH hard threshold is
difficulty >= 5 (`v2_sets.OMNI_HARD_DIFFICULTY`), not 7; the current published
image is `image-v2026.11.03c`, the digest the composes pin.
### Fixed — v2 rebuild refuses a malformed reveal by name; restored burn-in survives; the metagraph fallback is logged

The startup rebuild from reveals crashed with KeyError/ValueError tracebacks
on a truncated or malformed peer reveal and silently accepted a string
`models`; it now validates what it reads and refuses the file by path and
epoch. Records created to restore a head's E'' burn-in carried the head's
first committing hotkey, so an owner serving from a newer hotkey lost the
restored burn-in on its first verified proof; they now carry no hotkey (unknown,
kept). When the pinned metagraph read at the collection block fails and the
live one is used, the epoch log now records `metagraph_unpinned`, so a
divergence that epoch is attributable from the published artifacts.
### Fixed — the frame's first weighted epoch is continuous; the detector needs a measured model

`accumulate_exploration` started the weighted (v2) sums empty, so the first
weighted epoch valued every explored model at its single newest sample
(0.863 -> 0.000 on the shipped frame) until the weighted sums refilled; the
weighted sums now start from the raw history. `implausible_exploration`
judged a miner against a model the frame had seen once, i.e. against the
prior, so on a cold frame every honest miner on a good model was flagged on
some epochs, its samples dropped and a false `exploration_excluded_from_frame`
published; a model now counts only after `min_trials` (8) raw trials and
at its raw mean (the frontier's valuation), not the prior-pulled posterior.
**Consensus note (v1, live):** the detector decides which samples enter the
frame, so validators must take this in the same inter-epoch window.

### Fixed — v2 proxy: a reply that closes the connection no longer fails the call

The wall-clock call deadline set a per-read timeout on the connection's socket.
When an upstream answered with Content-Length and closed the connection (HTTP/1.0,
or HTTP/1.1 with `Connection: close`), `http.client` marked that socket closed
while the reply was still being read, and the next `settimeout` raised EBADF:
every such call failed. The watchdog now shuts the connection down through a
plain socket on a duplicated descriptor (not `sock.dup()`, which raises on the
TLS sockets every production call uses), and the per-read timeout tolerates the
closed socket. HTTP and HTTPS regression tests cover keep-alive, closing and
dripping replies.
Found by the v2_flip dress rehearsal; regression tests in tests/test_proxy_deadline.py.

### Changed — v2 model list: x-ai/grok-4.7 removed (18 models)

grok-4.7's provider does not bound reasoning by `max_tokens`: 17,763 completion
tokens were measured here, and 48,132 (47,656 reasoning) in an external
measurement, against 16,384. That is about five times the call's budgeted cost.
Removed from `data/models_v2.json` (and its copy) and from the v2 token manifest,
whose 18 other rows are unchanged; the call log keeps its rows.
`PINNED_PRICE_TABLE_V2_SHA256` and `identity_v2()` move. Consensus from
`V2_ACTIVATION_BLOCK`. grok-4.7 can return in v2.1, once the harness streams
calls and can abort one at its deadline (which stops billing on providers that
support it).

### Fixed — the proxy's call deadline is wall-clock

`PROXY_CALL_DEADLINE_S` (420 s) was a per-read socket timeout. OpenRouter keeps
a non-streamed request alive while the model reasons, so a call could run far
past it (917 s measured externally), keeping its proxy thread and upstream
connection open after the harness had given up. The proxy now sets the time
left as the timeout of every read, with a watchdog that shuts the socket down at
the deadline. The call ends by 420 s with its connection closed and is
recorded failed; the harness gets the proxy's 502 before its own 450 s wait. A
non-streamed reply is still billed in full by the provider. Miner-side only.
### Changed — protocol v2 seniority: pre-flip commits tie at the activation block

From an outside review: a UID with no v1 role could commit a v2 head days
before the flip and be the most senior head at it, taking the first seat by
timing. Every first commit at or before `FUGAL_V2_ACTIVATION_BLOCK` is now
ranked at the activation block, ties broken by sha256 over the activation
boundary's block hash, the head and its owner, a salt nobody holds while
pre-flip commitments are being made, so the order cannot be ground in advance.
Commits after the flip keep their real block. Validator-only; published in
the v2 reveal as `v2_seniority`.

### Changed — v2 miner: 24 calls in flight, the in-flight-budget 402 is retried, the pool is cached

- `HARNESS_CONCURRENCY` is 24 (was 8). At the 16,384-token v2 answer budget,
  reasoning models run long. A latency model calibrated on the v2 token run puts
  the p95 epoch of a head leaning on cheap reasoners at about 33 minutes with 8
  in flight, which misses the 36-minute collection block. With 24 it is about 14.
- An OpenRouter 402 is split by `metadata.reason`. `in_flight_budget_exhausted`
  (a low-balance or new account's in-flight holds are full) is temporary and is
  retried like a 429, honouring Retry-After. `weight_exceeds_budget` is an
  operator error. Any other 402 is the balance, never retried, as before.
- `FUGAL_POOL_CACHE_V2` (set in the dstack compose to
  `/app/results/pool_v2.json.gz`): the v2 pool is written to the results volume
  after its first manifest-verified load, and verified again on every read. A
  cache that fails is deleted and rebuilt from the pinned revisions. Restarts no
  longer need Hugging Face.

Miner-side only (an image and compose change; no consensus change).

### Fixed — the v2 miner retries its pre-flip commitment

The v2 image committed its head once, 10 blocks after the last v1 boundary. If
that one transaction failed, the commit fell back to after the flip, and the
miner's first v2 epoch(s) were rejected as committed late. It now retries every
`COMMIT_RETRY_BLOCKS` (2) until `COMMIT_DEADLINE_BEFORE_FLIP_BLOCKS` (20) before
the activation block. It logs each failure and an ERROR if the deadline passes;
the post-flip fallback is unchanged. Miner-side only (an image change; no
consensus change).

### Changed — protocol v2 NV: V is pinned to an anchor, not the champion

`V = CHAMPION_ACCURACY_VALUE x anchor_spend_per_question(CHAMPION_ANCHOR_MODEL)`,
the anchor (Claude Fable 5.1) priced from the reviewed v2 token manifest and the
pinned v2 prices (about $0.026 a question, V about $0.77 at m = 30), instead of
the champion's own mean spend. The exchange rate between accuracy and cost no
longer depends on who holds the seat; a cheap champion no longer blocks a more
accurate, pricier router. `CHAMPION_ANCHOR_MODEL` is a consensus constant and
the derived `CHAMPION_ANCHOR_SPEND_PER_Q` is in the digest. Validator-only.

### Changed — protocol v2 burn-in is 1,500 questions (v2 only)

`V2_BURN_IN_QUESTIONS` (1,500, about five epochs) is the E'' burn-in a head
needs before it can take a v2 seat; the validator and `update_scores` use it in
v2 epochs, v1 keeps `BURN_IN_QUESTIONS` (3,000). Every head is new at the flip,
so the seat is empty, and the miner share burns, for about six hours after it.
Challengers still need `CHAMPION_MIN_PAIRED_QUESTIONS` (1,500) from an unbroken
run. Consensus constant, in the digest. Both rehearsals override it alongside
the v1 one.

### Added — the metering proxy names any reply over the answer budget (protocol v2 image)

Some providers bound reasoning tokens loosely. Measured 2026-11-04: one model returned 17,763
completion tokens against `max_tokens` 16,384. The proxy now logs the model and the overrun on
every such call. Nothing is refused: the call happened and is attested and billed either way.
This logs from every call rather than a one-off startup probe, and spends nothing.

### Changed — protocol v2 image wiring: the miner serves v2 only, holds until the flip, and skips epochs it cannot finish

- The harness takes `protocol_version`:
  - questions come from `epoch_plan`;
  - v2 heads are priced with `benchmark_costs_for(head, 2)` (the reviewed v2 token manifest and table);
  - every v2 call carries the model's pinned `reasoning` setting;
  - v2 proofs carry `identity_v2()`.
  v1 behaviour is unchanged.
- The TEE runtime's metering proxy takes the epoch's price table (`setup(prices=...)`).
- Miner: with `FUGAL_V2_ACTIVATION_BLOCK` set (the v2 compose), the pool, prices and model space
  are v2's. After embedding, the miner **holds**: it commits its head in the epoch before the
  activation block, `COMMIT_AFTER_BOUNDARY_BLOCKS` (10) after the last v1 boundary. Validators read
  commitments at the boundary block, so the last v1 epoch still sees the old head, and the flip
  boundary sees the new one. It registers its axon from the activation block. Unset means v1,
  as before.
- Miner: an epoch is not started with fewer than `LATE_START_MARGIN_BLOCKS` (60) blocks left
  before its collection block. Missing the block is a miss either way, and the calls are paid.

### Added — protocol v2 epoch inputs chosen by version in the validator

From `FUGAL_V2_ACTIVATION_BLOCK` the validator selects the scored slice and
exploration with `epoch_plan.scored_slice` / `exploration_plan`, and scores on
the v2 pool (`loader.load_pool(2)`), price table and model index space
(`routing_protocol.price_table(2)` / `models_for_protocol(2)`), all picked per
epoch by the boundary-keyed version; v1 is byte-identical. v2 inputs load at
startup when an activation block is set; live refuses to start without them.
New determinism stage `epoch_plan_v2`. INVARIANTS: "I1 — every epoch input is
chosen by the boundary-keyed version".

### Changed — protocol v2 wiring uses the copy rule for ownership and seniority

`run_v2_epoch` replaces its interim per-hotkey ownership with the copy rule
(`copy_rule.py`): it folds the boundary commitment snapshot (`observe`),
serves each head from its canonical owner UID only (`classify`), takes
seniority and the comparison's first epoch from the first commit
(`v2_seniority`, `first_epoch`), retires on the owner's commitment
(`retired_hashes`), and passes `senior_bars` (seat holders only) to
`seat_step`. The copy rule's state is persisted, published in the v2 reveal's
`v2_state` under `copy_rule`, and restored by the rebuild (`from_rebuild`).
The reveal also carries per-UID `copy_verdicts`.

### Added — protocol v2 model list: a second pinned price table, selected by protocol version (lands with v2)

- `data/models_v2.json` (identical copy in `fugal_subnet/routing_data/`): 19 models, prices
  from the public OpenRouter catalogue of 2026-11-04, each with at least three endpoints. Each
  pins exactly one OpenRouter `reasoning` setting: `effort` for OpenAI and xAI, a `max_tokens`
  budget for Anthropic, Google and Qwen, `enabled` otherwise. The unified parameter accepts
  `effort` or `max_tokens`, not both. Hash-pinned in `check_safety_invariants.py` like
  `data/models.json`.
- `routing_protocol.price_table(version)`, `models_for_protocol(version)` (the global model
  index space) and `reasoning_for(version, model)` serve the table of the epoch being scored,
  keyed on `slicer.protocol_version_for_boundary`. A release/v2 validator scores v1 epochs until
  the activation block, so the v1 table and `routing_protocol.identity()` are unchanged. The
  v2 table's hash is in the consensus fingerprint's epoch block.
- The v2 token manifest **candidate** (`data/benchmark_tokens_protocol_v2.json`, mirrored),
  built from 757 metered calls through the v2 harness. Review findings are in
  `docs/SUCCESS_CONTRACT.md`. Also: `routing_protocol.manifest_path(version)`,
  `benchmark_costs_for(head, version)` and `identity_v2()` (a new namespace; v1's
  `identity()` is unchanged).

### Fixed — protocol v2 payout: a ghost keeps seat 1

During a champion's ghost window the payout seats shifted down a seat (the
previous champion paid 5% instead of 10%, the third seat nothing), because the
ghost is the newest entry in the champion history. Seat 1 is now the ghost's:
its 85% burns and seats 2 and 3 keep paying the previous two champions.
Found by the v2 flip rehearsal.

### Added — protocol v2 state rebuilt from reveals (snapshot + replay)

`fugal_subnet/v2_rebuild.py`: the seat, owners, serving UIDs, burn-in
progress and any later v2 fields are read from the newest v2 reveal's
`v2_state`; the comparison window is replayed from the last
`CHAMPION_WINDOW_EPOCHS` v2 reveals. The frame rebuild applies the v2 mix
weights. A validator with no local v2 state and `FUGAL_FRAME_BOOTSTRAP` set
rebuilds at startup and restores burn-in counters. INVARIANTS: "I1 — v2 state
is rebuilt from reveals: snapshot + replay", including the trust model.

### Added — protocol v2: exploration weighted by the scored mix in the frame

From the activation block each aggregated exploration observation is
weighted by `slicer.mix_weights` (its benchmark's scored share over its
exploration share this epoch). `ReferenceFrame` keeps weighted sums for
accuracy and verbosity beside the raw ones; the raw trial count, which the
frontier's confidence reads, is unweighted. v1 frames serialise unchanged.
`aggregate_observations(..., with_question=True)` carries the question id.
The weights are in the v2 reveal (`frame_mix_weights`). INVARIANTS: "I9 — v2:
the frame is estimated on the scored mix".

### Added — `epoch_plan`: the single, versioned question-selection entry point for both neurons

`epoch_plan.scored_slice(version, nonce, pool, size)` and
`exploration_plan(version, nonce, pool, scored_ids, models, size)`. v1 is byte-identical to
`select_slice` and `expected_exploration`; v2 uses the category-first slicer with the v2
targets, map and weights. The exploration model assignment moves to
`exploration.assign_explore_models`, shared by both versions (v1 output unchanged).

### Added — protocol v2 wired into the validator (from the activation block)

`fugal_subnet/v2_epoch.py`: from `FUGAL_V2_ACTIVATION_BLOCK` the validator
runs one v2 epoch after verification. It computes shared cells (grades and
coldkey-median attested completion tokens) and the comparison window, steps
the seat, and sets the 85/10/5 seat vector with `paid_fraction = 1`. Nothing
that pays reads the frame: spend comes from cell tokens at pinned prices,
and the frame-based quality floor and epsilon clause do not run in v2. The
reveal carries the cells with tokens, per-UID failed questions and the seat
decision. The seat, owners and window persist (window as an `.npz`) and are
rebound only at the commit point. A failed call is graded 0 and costs 0 in v2.
New determinism stage `v2_epoch`. INVARIANTS: "I3/I4 — v2 pays from the paired
rule alone; the frame is informational".

### Added — protocol v2 model list: a second pinned price table, selected by protocol version (lands with v2)

- `data/models_v2.json` (identical copy in `fugal_subnet/routing_data/`): 19 models, prices
  from the public OpenRouter catalogue of 2026-11-04, each with at least three endpoints. Each
  pins exactly one OpenRouter `reasoning` setting: `effort` for OpenAI and xAI, a `max_tokens`
  budget for Anthropic, Google and Qwen, `enabled` otherwise. The unified parameter accepts
  `effort` or `max_tokens`, not both. Hash-pinned in `check_safety_invariants.py` like
  `data/models.json`.
- `routing_protocol.price_table(version)`, `models_for_protocol(version)` (the global model
  index space) and `reasoning_for(version, model)` serve the table of the epoch being scored,
  keyed on `slicer.protocol_version_for_boundary`. A release/v2 validator scores v1 epochs until
  the activation block, so the v1 table and `routing_protocol.identity()` are unchanged. The
  v2 table's hash is in the consensus fingerprint's epoch block.
- The v2 token manifest **candidate** (`data/benchmark_tokens_protocol_v2.json`, mirrored),
  built from 757 metered calls through the v2 harness. Review findings are in
  `docs/SUCCESS_CONTRACT.md`. Also: `routing_protocol.manifest_path(version)`,
  `benchmark_costs_for(head, version)` and `identity_v2()` (a new namespace; v1's
  `identity()` is unchanged).

### Added — protocol v2 copy rule (module; wiring follows)

`fugal_subnet/copy_rule.py`, from the activation block (v1 keeps
`commitments.seniority_key` and every `dedup.py` clause unchanged):
seniority is the block at which a head's exact weights hash was first
committed by any hotkey (same-block ties by a coldkey digest); a hash belongs
to the coldkey that first committed it, and the same hash under another
coldkey is an exact copy (`classify`; wiring names `owner`,
`first_commit_block`, `is_exact_copy`, `v2_seniority`); a retired head (its owner no longer
commits it) stays in the comparison set, unpaid, for `CHAMPION_GHOST_RETIRE`
epochs from its first retirement, and a head that missed for
`CHAMPION_GHOST_OFF`. `champion.seat_step(senior_bars=...)`: a head takes a
seat, first or by challenge, only by beating every senior SEAT HOLDER in that
set (the paid seats 1-3 and the champion's ghosts, `seat_holders`) by
`CHAMPION_MARGIN` on the same paired test; no second margin, no resemblance
test. A chain coldkey swap keeps the author's head: ownership follows the
first committer's hotkey. The state is a fold over boundary commitment snapshots, published as
plain JSON (`CopyState.to_reveal` / `from_reveal`: `epoch`, `first_commit`,
`ownership`, `first_hotkey`, `active`, `retired_at`) for the v2 reveal state block, rebuilt
from the newest reveal or replayed from an archive node (`from_rebuild` reads it from
`v2_rebuild.rebuild_v2_from_reveals`). New determinism stage
`copy_rule`. INVARIANTS: "I3/I4 — the v2 copy rule", including the accepted
front-running residual until commitments are bound to the coldkey.

### Added — protocol v2 benchmark pool: open licences only, category map and weights, its own manifest (lands with v2)

- `fugal_subnet/benchmarks/v2_sets.py`: knowledge = MMLU-Pro + a 3,000-question MMLU subset;
  math = MATH levels 3–5 + Omni-MATH integer items below difficulty 5; hard = SuperGPQA "hard"
  (all 7,050) + AIME 1983–2025 + BeyondAIME + Omni-MATH integer items at difficulty ≥ 5;
  instruction = IFEval (the mapped subset). **No gated datasets:** every miner embeds and every
  validator rebuilds the pool, and reveals publish its text. Licences per benchmark: MIT,
  Apache-2.0, ODC-BY, CC0-1.0. Subsets are chosen in sha256 order of a stable id, never load
  order. Revisions are pinned in `DATASET_REVISIONS`.
- `BENCHMARK_CATEGORY_V2`, `BENCHMARK_WEIGHT_V2` (hard: 50% the multiple-choice set, 50% integer
  olympiad math by pool size), `CATEGORY_TARGETS_V2` (40/25/30/5: instruction stays at 5% in v2.0 because only 259 IFEval items are checkable by the pinned constraint kinds, repeating every ~17 epochs at 15 a slice; a generated instruction set is v2.1).
- `loader.load_all_v2` / `load_pool(protocol_version)`: a separate pool, file
  (`data/benchmarks/pool_v2.json.gz`, `FUGAL_BENCHMARK_POOL_V2`) and manifest
  (`pool_manifest_v2.json`, with licences, categories and weights), verified the same way as v1.
  `scripts/build_pool_manifest.py --protocol 2` and `scripts/export_pool.py --protocol 2`. The v1
  pool is unchanged.
- No grader change: the new sets use `letter_mcq` (A–J) and `integer_exact` as pinned.

### Fixed — v2 slicer: unbiased apportionment (systematic sampling of the leftover units)

The v2 allocation gave leftover slots to the largest fractional parts every epoch. When a
category's or benchmark's fractions don't tie, that's a fixed bias the nonce never rotates. At
the v2.0 targets (40/25/30/5) the 15 exploration slots always split 6/4/4/1 instead of
6/3.75/4.5/0.75 on average, under-exploring the hard category by a sixth; inside a weighted
category a small benchmark could never win its fraction. Leftover units are now assigned by
systematic sampling over the fractional parts (one nonce-keyed offset), so each key's expected
quota equals its exact share. Exact rational arithmetic keeps every validator identical.
Integer allocations (e.g. 300 at 30/25/30/15) are unchanged.

### Added — protocol v2 champion scoring (module; wiring follows)

`fugal_subnet/champion.py`: the paired net-value test (NV quantised to exact
integers, V = m times the champion's own mean spend on the paired questions,
paired bootstrap within category, PCG64 seeded per pair and epoch), the
bounded comparison window (`CHAMPION_WINDOW_EPOCHS`, 48), and the seat state
machine (the most senior eligible head takes an empty seat, hold at no
margin, take at `CHAMPION_MARGIN`, high-water accuracy gates from the first
champion's lower bound, ghost bars, resume inside the ghost window), and an absolute
accuracy floor `CHAMPION_MIN_ACCURACY` (0.30, unmeasured on v2 benchmarks) for
taking and holding, which replaces the frame-based quality floor. A
challenger is measured only on its current unbroken run of served epochs; a
take needs `CHAMPION_MIN_PAIRED_QUESTIONS` (1,500) paired questions; a missed
ghost whose owner commits a new head becomes a retire ghost. Not wired
into the validator yet. INVARIANTS: "I3 — one champion; taking the seat needs
the margin, holding it needs none".

### Added — protocol v2 payout: 85/10/5 across the last three champions (module)

`fugal_subnet/payout.py`: `seat_weights` splits the miner share across seats
held by the current and two previous champions (`PAYOUT_SEAT_SHARES`). A seat
pays only while its head is live and eligible, otherwise to the current
champion, and burns when there is none; seats are paid to the serving UID, so
one hotkey keeps the seats it holds and extra registrations buy nothing. Not
wired into the validator yet. INVARIANTS: "I3 — seats, not shares".

### Added — protocol v2 miss rule E'' (from the activation block)

`Evidence.burn_in_n` counts scored questions since the last reset or miss.
From `FUGAL_V2_ACTIVATION_BLOCK`, a miss before burn-in resets the evidence
fully and a miss after it decays the evidence with no phantom zeros and
restarts burn-in (`apply_miss_v2`, `accumulate_epoch_v2`, `burn_in_complete`).
Pre-existing records migrate lazily (the counter reads as `n_total`). v1
epochs are unchanged. INVARIANTS: "I3 — the v2 miss rule (E'')".

### Added — v2 slicer: explicit benchmark weights inside a category

`select_slice_v2` and `select_explore_set_v2` take an optional `bench_weight` map. Within a
category a benchmark's share is its weight over the category total (default: pool size, as
before). The approved v2 hard category weights an open multiple-choice set and integer
olympiad math 50/50, rather than by raw pool size. A category that weights any benchmark must
weight all of them (a partial map is refused). The share cap and the exploration draw use the
same weighted shares, so expected exploration share still equals expected scored share.

### Added — protocol v2 slicer: category-first allocation; exploration matches the scored mix (not yet wired; lands with v2)

- `select_slice_v2` allocates the scored slice by category at published targets (largest
  remainder, no floor; ties keyed on the nonce), then by pool share within each category under
  the existing share cap (diligence finding 6), applied within the category.
- `select_explore_set_v2` allocates exploration the same way by category, and draws each slot's
  benchmark by a nonce-keyed weighted draw on pool share within the category. A benchmark's
  expected exploration share now equals its expected scored share at any size. Measured on
  mainnet with the v1 sampler: 15 exploration slots split five benchmarks 1:1:1:5:7, putting a
  benchmark that is 1.7% of the scored slice at 6.7% of exploration and over-weighting it ~4x
  in the reference frame.
- `mix_weights(scored, explored)` returns the per-benchmark correction (scored share ÷
  exploration share) for an epoch, so the frame can weight what 15 slots observed back to the
  scored mix.
- The v1 `select_slice` is unchanged. Dispatch by protocol version, and the benchmark→category
  map and targets, arrive with the v2 benchmark list.

### Changed — protocol v2 harness: a 16k answer budget, nested call deadlines, 403 as an operator status (image change; lands with v2)

- The harness asks for `max_tokens` = `HARNESS_MAX_TOKENS` (16384; was 2048). Measured on a
  320-question × 17-model matrix: at 2048 most long-reasoning models' wrong answers were
  cut-off answers; at 8192, 4.1% of all answers still stopped at the cap, nearly all graded
  wrong. Exploration (the reference frame's only source in v2) runs on this same harness,
  so miners and the frame ask for the same answer.
- Call deadlines nest so each layer reports before the next gives up: one upstream attempt
  ≤ the proxy's per-call deadline (`PROXY_CALL_DEADLINE_S` 420 s, was 180 s) < the harness's
  wait (`HARNESS_CALL_TIMEOUT_S` 450 s, was 200 s); no new retry after
  `PROXY_RETRY_BUDGET_S` (300 s, was 120 s). A 16k answer from a slow model takes ~330 s.
- Each result carries `latency_ms`: the harness's wall time for the call, retries included,
  attested and hashed. It's present only when set, so v1 proofs hash unchanged. The v2 time
  gate needs it.
- 403 joins 401/402 in `PROXY_OPERATOR_STATUS`: never retried, logged as
  `OPERATOR ACTION REQUIRED` (a key's total spend limit returns 403 on every call).
- Not yet in this change: the per-model reasoning setting (`reasoning.effort` or
  `reasoning.max_tokens`, one per model) and the startup output-length self-test. Both need
  the v2 model list (`data/models.json` is hash-pinned) and follow in that PR.

### Added — protocol v2 shared grades (from the activation block)

`fugal_subnet/shared_grades.py`: one coldkey-median grade per (question,
model) cell of the scored slice, with failed calls dropped. A head's own failed
call stays wrong. From `FUGAL_V2_ACTIVATION_BLOCK` the validator computes the
cells each epoch and the reveal carries `protocol_version` and
`shared_grades`; v1 reveals are unchanged. Nothing scores from them yet: the
paired champion comparison reads them in the next change. New determinism
stage `shared_grades`. INVARIANTS: "I4 — shared grades: a cell is a vote of
operators".

### Added — protocol v2 activation block and v2 constants (no behaviour change yet)

`FUGAL_V2_ACTIVATION_BLOCK` names the epoch boundary at which validators switch
to the v2 rules. The version an epoch is scored under is a function of its
boundary block (`slicer.protocol_version_for_boundary`), so retries and late
validators agree; a block that is not an epoch boundary is refused at startup;
the value is a consensus input in the digest's `epoch` block. Unset means v1
for every epoch. The v2 champion and payout constants (`CHAMPION_*`,
`PAYOUT_SEAT_SHARES`) are added as consensus constants. Nothing reads them yet;
the v2 rules land behind the activation block in later changes. INVARIANTS:
"I1 — protocol v2 activates at one named boundary".

### Docs — MINER_GUIDE: where the reveals are published; no GPU needed

The public reveal bucket (`fugal-reveals/70/<epoch_id>/reveal.json`), what a
reveal holds, and how to check it against the validator's rolling on-chain commitment. The
requirements list no longer recommends a GPU: success-contract heads embed on
CPU float32, which the contract enforces.

### Fixed — proofs can carry their own TPM intermediates (validator half)

`verify_ak_chain` accepted `extra_certs` and INVARIANTS said a proof could
carry its own intermediates, but `unwrap_attestation` never passed any, so only
the vendored us-central1 intermediate could chain: a Google rotation, or a
miner in another region, would have failed every proof at once.
`BenchmarkProof.tpm_intermediates` (optional DER list, bounded at 4 x 8 KB) is
now passed through. It is outside `content_hash`, so no `report_data`,
`proof_hash` or existing proof changes, and it is omitted when empty. A supplied
certificate still has to chain to the pinned Google root by signature; two new
`run_tee_attacks` cases pin that. Known gap: being outside `content_hash`,
the intermediates are not bound to `proof_hash`, so a miner can show different
validators different chains for its own proof (INVARIANTS). The miner half (the
harness embedding its chain, and adding it to `content_hash` when non-empty)
needs an image change and is not part of this.

### Docs — MINER_GUIDE: failed model calls score as wrong answers

New section under Scoring. `mistral-large-2512` is rate-limited upstream with a
single OpenRouter provider; the section gives the mainnet failure measurements,
says to treat availability as part of accuracy, and covers the OpenRouter
account itself (no total key limit, a low-balance alert: 403/402 are not
retried).

### Added — a private archive of verified miner heads on the validator (diagnostics only, opt-in)

Every axon response carries the miner's head; the validator checked it
against `weights_hash` and the on-chain commitment and then discarded it.
With `FUGAL_HEAD_ARCHIVE_DIR` set, heads that verified are kept as raw bytes
at `<dir>/<sha256>.npz` (written once per hash) with one `index.jsonl` row
per (epoch, uid): hotkey, coldkey, weights_hash, `first_seen` or `repeat`.
The directory is 0700 and files 0600; nothing is uploaded. Heads are never
parsed by the archive, a hash the bytes don't match is skipped (so no miner
string becomes a path), and a disk error is logged, not fatal. Unset (the
default), behaviour is unchanged. No change to scoring, any hash, the reveal
or the fingerprint.

### Added — per-UID failed-call counts in the epoch log (diagnostics only)

A failed upstream call is scored `correct=False`, so from the score alone a
miner whose calls failed looked identical to one whose answers were wrong, and
the validator kept nothing that could tell them apart (proofs are not stored;
the reveal's matrix records 0/1). `epochs.jsonl` now carries `n_failed`
(UID → scored calls the proof marks `failed`; exploration excluded, as from the
score), and the per-UID score line ends `(N/M correct, K failed)`. No change to
scoring, any hash, the reveal or the consensus digest; logs written earlier
read `n_failed` as absent.

### Added — approved entries for image-v2026.11.03c (the retry image), one per network

`image-v2026.11.03c` (signed, commit `1a0bce0`) built
`ghcr.io/fugal-ai/fugal-miner@sha256:843460e6…4a6f8`, public. Both composes pin
it; the frozen `app-compose.frozen-2026-11-03c-{finney,test}.json` embed them
byte for byte and their raw-byte sha256 are the compose halves of the entries
(finney `9ab870cf…f166`, test `c9b5c43b…0dad8`). The base half was re-measured
on the first TD booted from this image before publication (rotation table).
The 03b entries stay approved alongside for the 48-hour transition window per
`docs/APPROVED_ENTRY_ROTATION.md`; seed 1 keeps serving 03b until seed 2 has
served a verified epoch on 03c.

### Changed — the miner's proxy retries transient upstream errors; 401/402 are named as operator problems; failed results carry canonical number types (next image rotation)

Mainnet day one: one provider's 429s failed ~13% of a seed's calls and each
was scored as a wrong answer, which held an otherwise frontier-level head
0.11 below the frontier; an exhausted OpenRouter balance (402) failed ~55% of
an epoch and looked, at first, like a bad head. `MeteringProxy` now retries
408/409/425/429/5xx up to three attempts with 1/3/9 s jittered backoff,
honouring `Retry-After`, capped at 20 s per wait and 120 s per call, inside the
harness's own wait; 401 and 402 are never retried and are logged as
"OPERATOR ACTION REQUIRED". The harness writes a failed call's `cost_usd` as
`0.0` and its tokens as ints, so the JSON the validator hashes is the JSON the
miner hashed (the validator-side half is #120). All of this is inside the
measured image: it ships with the next `image-v*` tag and approved entry.

### Fixed — a proof with a failed call no longer fails verification on the validator

`QuestionResult.from_dict` coerced `cost_usd` to float; the harness records a
failed call's cost as the integer `0`; canonical JSON distinguishes the two, so
the validator's `content_hash` differed from the miner's attested `report_data`
on every proof that contained a failed call. Both seed miners' first mainnet
epoch was rejected for it (2026-11-03). `from_dict` now keeps every JSON number
as it arrived and rejects bools, strings and non-finite values. Validator-side
only; the image is unchanged. INVARIANTS states the rule.

### Added — the bootstrap reference frame, built from direct logged calls

`data/reference_frame.json` ships and is pinned (`PINNED_BOOTSTRAP_FRAME_SHA256`).
It was built by the new `scripts/build_frame_from_calls.py`: 17 models × 300
nonce-stratified pool questions, called through the miner's own `MeteringProxy`
with the harness's prompt and token cap, graded by `graders.grade` with the
harness's exec setting, folded with `aggregate_observations` and
`accumulate_exploration`. Every call is a row in
`data/observations/bootstrap_frame_calls_v1.jsonl` (model, question, correct,
token counts, provider cost, response hash, pool hash, protocol identity,
source hash, commit), so anyone with the pool and a key can re-issue and
re-grade it. The provenance trade (logged calls, not TEE quotes) is stated in
`INVARIANTS.md` item 3 and in the script. `build_bootstrap_frame.py` (from
reveals) is unchanged. OPEN_WORK records what the launch day taught: the base
measurement follows GCP's firmware, a rate-limited model caps everyone's
payout, the CUDA wheels in the image, model-list v2, and key spend limits.

### Added — the first signed release's approved entries, one per network

`image-v2026.11.03b` (signed by the key in `deploy/keys/allowed_signers`,
commit `bac2a33`) built `ghcr.io/fugal-ai/fugal-miner@sha256:3f6e3e2d…fda12`,
public. Both composes now pin that digest and their status comments describe
it (the previous comment, baked into the attested compose, still named the
September private image). The frozen files are
`deploy/dstack/app-compose.frozen-2026-11-03b-test.json` (test/552, the
warm-up, `FUGAL_EXPLORE_FRACTION=0.5` inside) and `…-finney.json` (finney/70);
they embed exactly the repo composes, were produced by `dstack-cloud prepare`
from `Phala-Network/meta-dstack-cloud` at tag `v0.6.1` (`5a1bfea`), and their
raw-byte sha256 are the compose halves of the entries. The base half was
re-measured on the first two warm-up TDs on 2026-11-03 and is
`f4be9383…aa427`, not the September `12a1f2f5…9141`: RTMR1 and RTMR2 (the
dstack image) are unchanged, MRTD and RTMR0 (GCP's TDX firmware) moved. The
entries are therefore `f4be9383…aa427:dcd0dd8d…2d7f` (test) and
`f4be9383…aa427:ed2be85f…85c4` (finney); the frozen files differ only in
`docker_compose_file`, and the two composes only in network, netuid and the
warm-up's exploration fraction. Every doc that quoted the September base as
current now quotes the measured one with the date, and `tests/test_tpm.py` pins
today's registers beside the September fixtures. The September entries are
retired in the rotation table; no mainnet validator ever carried them.

### Added — OCI labels on the miner image

`Dockerfile` now sets `org.opencontainers.image.source`, `title`,
`description`, `licenses` and `vendor`. Without them the ghcr.io package page
showed the base image's (uv's) description and was not linked to this
repository. The labels live in the image config, so they are in the digest:
the first build carrying them is a new image and a new approved entry.

### Added — the release signing trust root has its first key

`deploy/keys/allowed_signers` now exists, with one ED25519 key
(`release@fugalai.com`, fingerprint
`SHA256:MpaQWZxhrW77AJg8HAR2TxgFrag5HAo+i9oDnUiIBO8`, git namespace only).
Until now the file was absent by design and `scripts/fetch_approved_entries.py`
failed closed; from here a `git tag -s image-v<date>` by that key verifies, and
the first signed release can be cut. Adding or rotating a key stays a reviewed
pull request to this file.

### Changed — consensus overrides are refused on finney by genesis hash and allowed with a warning elsewhere; the testnet twin compose explores at 0.5

A live neuron with a consensus constant in its environment was refused at
startup on every chain, and `FUGAL_ALLOW_ENV_DRIFT=1` was the only way past,
which also waived the library and CPU-dispatch pins. Both neurons now check
the overrides against the connected chain's genesis hash, as `--mock` already
is: refused on finney, and the drift flag no longer lifts that; allowed with a
warning that names the override and the consensus digest on a test or local
chain. The reason is the netuid-552 warm-up: the reference frame needs
`FRONTIER_MIN_TRIALS` (300) distinct exploration trials per model before the
frontier pays in full, which is about 17 days at the shipped 0.05 and about 2
days at 0.5 (150 slots an epoch over 17 models), and the frame does not depend
on the fraction. `deploy/dstack/docker-compose.test.yaml` therefore sets
`FUGAL_EXPLORE_FRACTION=0.5` (the testnet entry attests it; the mainnet compose
does not set it, so the two twins now differ in that line as well as network
and netuid) and `validator.env.example` documents the matching validator line.
`MAINNET_LAUNCH.md` corrects §1 (before `start_call`, root-staked validators
do hold permits and do land weights, measured on netuid 70 at block 9422854;
only staking fails) and records that the protocol label
`fugal-testnet-success-v1` is not renamed for mainnet, since it is in the
identity the bootstrap frame is built under; the same note sits beside the
string in `routing_protocol.py`.

### Changed — the deploy files name mainnet: finney, netuid 70

The subnet is registered on finney as netuid 70 (block 9364303, 2026-10-26;
`start_call` not yet called as of block 9422441). `deploy/dstack/
docker-compose.yaml` now targets `finney`/`70`; its testnet twin for the
netuid-552 warm-up is `docker-compose.test.yaml`, identical except for
network and netuid, so one image digest yields one compose hash and one
approved entry per network. `image.yml` freezes and attaches both. The image
line in both is still the pre-transition testnet digest until the first
`image-v*` release. `MAINNET_LAUNCH.md` records the chain facts that bind
the launch (tempo, commit-reveal, the immunity end block and the pruning
rule) and its commands name netuid 70; `validator.env.example` and
`APPROVED_ENTRY_ROTATION.md` point at the right compose.

### Changed — a validator permit no longer admits a caller to a live miner's axon; the stake floor is 50

Review 2026-11-02 (miner surface), decided 2026-11-03. `caller_allowed`
admitted any hotkey with a validator permit, and subtensor grants a permit
to any nonzero stake while fewer than `max_allowed_validators` hotkeys are
staked, so on a young subnet a dust-staked hotkey could download every head.
Stake at or above `MIN_VALIDATOR_STAKE` is now required of every caller; the
permit is reported in the reason, not trusted. The quantity compared is
`metagraph.S`, the chain's `total_stake` for the UID — alpha on this subnet
plus root TAO at the chain's 0.18 root weight, after child/parent-key
inheritance (`get_stake_weights_for_network`) — which is what the chain
itself uses for permits. The default drops from 1000 to 50 in those units:
the gate is a speed bump in front of dedup, not the defence, and a floor set
too high silently starves every validator of proofs while one set too low
only cheapens a download that dedup already makes worthless. The value ships
inside the measured image, so changing it is an image rotation. A live
validator now logs a warning at startup when its own stake is below the
floor, instead of discovering it as "No valid proofs received" every epoch.

### Changed — Python 3.11 is the floor; the miner image moves to 3.12

GitHub's Dependabot alerts reported 17 open advisories on `main` (1 high,
GHSA-v4x8-3wr5-3wq8) while `pip-audit` in CI was clean: every one was
`filelock` 4.1.0, the resolution fork the lockfile kept for Python 3.10,
and every fixed `filelock` requires Python 3.11 or newer. The miner image
was built on Python 3.10 (`Dockerfile`), so it shipped the vulnerable one.
`requires-python` is now `>=3.11,<3.13`, the lockfile has one `filelock`
(4.2.6), the CI matrix is 3.11 and 3.12, ruff targets py311, and the image
base is `uv:0.8.14-python3.12-bookworm-slim`, pinned by digest. The image
digest changes, so the compose hash and approved entry change with it — as
they do for the reviewed manifest in the same release.
### Fixed — the validator checks the chain's weight parameters, retries a failed submit, and keeps a state backup

Validator review 2026-11-02, findings 3, 4 and 6. At startup a live
validator now reads `CommitRevealWeightsVersion` and the subnet's
`weights_version` and refuses to run if the SDK would commit a version the
chain rejects at reveal, or a `version_key` below the subnet's — failures
that never appear in `set_weights`'s result and would have looked healthy
for as long as nobody checked emission. `set_weights` is wrapped: the
chain's rate limit is read first so a refusal is named instead of logged as
`None`, and a failed submit is retried up to `FUGAL_WEIGHTS_SET_RETRIES`
(3) times while blocks remain in the epoch. `save_state` fsyncs before the
atomic rename and keeps the previous epoch's file as `.bak`; `load_state`
falls back to it with a loud error when the main file is unreadable, and
ignores fields a newer or older release added, so an upgrade or a power
loss no longer makes deleting the state the only recovery.
`FUGAL_ARCHIVE_ENDPOINTS` / `FUGAL_FALLBACK_ENDPOINTS` reach
`bt.Subtensor`, and a live validator without an archive endpoint is warned
at startup. `tests/test_validator_chain_guards.py`.
### Fixed — the provisioning receiver takes one push, bounds every connection, and refuses oversized bodies

The TD-side receiver (`fugal_subnet/tee/provision.py`) accepted any number of
pushes for the life of the miner, and each replaced the session key, so anyone
who reached port 8092 after provisioning could lock the operator out of the
TD's logs; the attest endpoint stayed open as a quote oracle; the server was
single-threaded with no socket timeout, so one half-open connection stalled
provisioning for good; and `Content-Length` was unbounded (security read
2026-11-02, finding 7). Now: one push per process (`409 already provisioned`
on both `/provision` and `/provision/attest` afterwards; re-provisioning is a
stop/start of the instance, which the miner guide says), a 3 MB body cap
refused before a byte is read, a per-connection timeout, and a threaded
server. `/provision/logs` is unchanged. Three new tests in
`tests/test_provision_transport.py`.
### Changed — verification runs every free check before the collateral fetch

`verify_proof` ran DCAP (a network fetch against the per-epoch collateral
budget every miner shares, whose FMSPC target is unsigned at parse time) and
the measurement match FIRST, then the free local bindings. A replayed or
stale proof — wrong nonce, wrong report_data, wrong advertised hash, wrong
slice, relayed from another hotkey — cost every validator a fetch that a
comparison would have refused (I4, I6; security read 2026-11-02, finding 5).
The order is now: hotkey, unwrap (TPM half), report_data, nonce, questions
hash, slice, exploration, head commitment and bytes, head compatibility,
advertised hash, gold, failed flags, exploration failure rate, cost
consistency, and only then DCAP and the approved image/application. No
rule changed; `tests/test_verify_order.py` counts the fetches. A leaf
certificate whose signature algorithm the pinned root's key cannot verify is
now a rejection in `verify_ak_chain` rather than an escaping `TypeError`
(finding 6).
### Changed — CONSENSUS: the token manifest is reviewed, from fresh observations

The success contract's token manifest (`data/benchmark_tokens_v1.json`) was a
`candidate` built from 945 pre-transition calls with three samples for most
models, and a live validator or miner refused to start until it was reviewed.
It is now rebuilt from 664 metered calls recorded on 2026-11-02 through the
benchmark's own proxy and call path on a stratified sample of the pinned pool
(40 per model; 24 for mistral-large, upstream-rate-limited), reviewed, and
promoted to `reviewed` with the record inside the file. **This changes the
protocol identity**: every head, state file, reveal and proof produced under
the candidate identity is rejected, the rehearsal fixture
(`tests/fixtures/success_bundle`) is regenerated, and the measured miner image
and approved entry are rebuilt from this commit. Billing cross-check on the
sample: table-priced $2.158 vs provider-billed $2.159. `docs/SUCCESS_CONTRACT.md`
has the review; `scripts/record_token_observations.py` is how to record more.

### Changed — CONSENSUS: the success contract (2026-09-21, PR #32)

Recorded here on 2026-11-02; it shipped without a changelog entry, which
CONTRIBUTING's own rule forbids for a consensus change, and it is the reason
every pre-2026-09-21 head, state file, reveal and proof is rejected.

The benchmark now routes with core's shared success contract
(`fugal_subnet/vendor/success_contract.py`, vendored from a pinned core
commit and proven against it in CI): independent per-model sigmoid success
predictions minus λ × estimated dollars per query at a fixed benchmark λ of
1, rounded on the 1e-4 grid, ties in artifact row order. The embedding profile
is pinned — Qwen3-0.6B at one tokenizer revision, the exact core system prompt,
2048 total input tokens, right-padded batches of two, mask-mean pooling,
L2-normalised, **CPU float32 only** (CUDA and float16 are refused). Heads must
carry the contract metadata (contract and profile ids, backbone revision,
provenance, default λ, per-model measured input/output token means, the token
manifest identity); legacy preference heads cannot enter the benchmark.

A protocol identity (`fugal_subnet/routing_protocol.py`) binds the contract,
profile, λ, token manifest and price snapshot. It is written into every proof,
state file, frame snapshot and reveal, and `require_identity` rejects anything
carrying a different one — so old state and reveals cannot be resumed or
replayed, and state paths moved to `results/success-v1/`. The token manifest
`data/benchmark_tokens_v1.json` is a **review candidate** built from 945
recorded calls; **a live validator or miner refuses to start until it is
promoted to `reviewed`**, and promotion changes the identity again, which
means a rebuilt measured image and a new approved entry. The transition and
rollback runbook is `docs/SUCCESS_CONTRACT.md`. Rewards, graders, exploration
and the number of paid calls per benchmark were unchanged.

### Changed — CONSENSUS: the 2026-10-14 diligence batch (PRs #68–#82)

Fourteen pull requests from an external review, each re-scoring or re-gating
miners; `docs/INVARIANTS.md` has the analysis per finding.

- **Frontier valued at the raw sample mean, not the prior** (finding 3). The
  neutral prior let a constant policy collect the gap between a model's true
  accuracy and its shrunk estimate. `FRONTIER_MIN_TRIALS` is now 300
  *distinct* observations per hull model, and a live validator starts from a
  hash-pinned bootstrap frame `data/reference_frame.json` (file pending).
- **One observation per (question, model) per epoch; one vote per coldkey;
  failed calls attested as failed and excluded** (finding 2). A proof whose
  exploration fails more than `EXPLORE_FAIL_MARGIN` above its scored calls is
  rejected; exploration is interleaved with scored calls.
- **Two-sided, baseline-free exploration detector** (finding 4); a flagged
  operator's samples are kept out of the frame for the epoch, never scored.
- **Dedup gains a parameter clause** (`DEDUP_PARAM_DISTANCE`) **and the
  epsilon rule** (`DEDUP_EPSILON`, `DEDUP_EPSILON_AGREEMENT`); seniority is
  registration block, then commitment block, read from chain at the boundary;
  the per-validator `first_commit_blocks` map is gone (findings 5, A4).
- **Live miners answer only validator permits or stake ≥
  `MIN_VALIDATOR_STAKE`** (finding 5); a live miner refuses to start with the
  threshold at 0.
- **Slice shares capped at 1.5× pool share** (`SLICE_SHARE_FACTOR`, finding 6).
- **Bare base approved entries refused outside mock**; the app half is the
  compose hash replayed from RTMR3 (finding 1). `check_upstream_is_inside_the_
  measurement` fails CI on a compose that allows an env, names an image by
  tag, or sets the upstream.
- **Every scoring constant is in the consensus digest; a live validator
  refuses to start with any of them set in its environment** (A2).
- **Validator is live by default; both neurons refuse `--mock` on finney**
  (A3; the shipped genesis hash was corrected in #87).
- **Burn UID resolved from the subnet owner on chain** at the boundary block
  (A5), not hard-coded 0.
- **Reveals published** to a public-read bucket with the hash committed on
  chain (A1).
- **Pool materialised once** by `scripts/export_pool.py` and preferred by
  `load_all()` (finding 8); **miner image published by digest and approved
  entries as signed releases** (finding 7; `deploy/keys/allowed_signers`
  pending).
### Fixed — CONSENSUS: the TPM half of a dstack attestation must be bound to its TDX quote

On GCP a proof carries two signatures: Intel's over the TDX quote and
Google's over a vTPM quote. `unwrap_attestation` verified the TPM quote's
signature and certificate chain but never checked that it was *this* TDX
quote's TPM quote. dstack puts `sha256(tdx_quote)` in `TPMS_ATTEST.extra_data`
(measured on both real fixtures), so a genuine TPM quote from any Confidential
VM could have been stapled onto any TDX quote and the second trust root proved
only that some GCP vTPM existed. The binding is now checked and a mismatch is
a rejection (I8). Every honest dstack blob already satisfies it; a validator
without this change accepts envelopes one with it rejects, so all validators
take it together. `tests/test_tpm.py` holds both the fact and the refusal.
### Fixed — an epoch is applied once, or not at all

`update_scores` mutated the validator's records in place and the reference
frame was rebound as soon as it was computed, before the epoch was durable.
Any exception between scoring and `save_state` — a dropped websocket in
`set_weights`, a failed owner-hotkey read, a disk error on the reveal — left
the loop with the state already advanced, and the retry of the same epoch
accumulated every miner's evidence twice, applied every miss twice and decayed
the frame twice, then persisted it (I1, I3). `update_scores` is now
copy-on-write and the loop holds the epoch's state in epoch-local names until
the commit point just before `save_state`. The on-chain commitments are read
at the boundary block the moment the epoch starts, not after the collection
wait and the 120 s query, and a failed read in live raises (the outer loop
retries) instead of degrading to an empty map that rejected every proof and
marked the epoch processed with no weights (I6). `tests/test_epoch_atomicity.py`
holds the shape of both fixes and was checked to fail against the previous
loop.
### Changed — `provision_subnet.py` no longer needs the owner coldkey to check or register

`--status` loads no wallet, so the read-only activation and tempo check from
MAINNET_LAUNCH §1-2 runs on a validator host, which holds a hotkey and never
the owner coldkey. `--owner-wallet` is optional: without it the owner steps
(identity, `start_call`, hyperparameters) are skipped and the script refuses
to register or stake into a subnet that is inactive or whose tempo does not
equal the epoch length, the two failures that have each silently cost epochs
before. `--create` still needs the owner. MAINNET_LAUNCH shows the owner half
and the operator half. `tests/test_provision_subnet_cli.py` drives `main()`
against a stubbed chain with wallet loading replaced by an assertion.
### Fixed — `scripts/export_pool.py` could not run

The documented way of building the consensus pool for every neuron
(MAINNET_LAUNCH §3) failed on every Linux host and nothing ran it. It set
`FUGAL_POOL_FILE=os.devnull` to mean "no file"; the loader tested the path
with `os.path.exists`, true for `/dev/null`, and fed a device node to the JSON
parser. Behind that, `gzip.open(..., mtime=0)` raised `TypeError` (only
`GzipFile` takes `mtime`), and the gzip header carried the output file name,
so the "file sha256" operators are told to compare differed by path alone.
The loader now ignores anything that is not a regular file; the script uses a
sentinel that can never be one and writes a header free of time and name.
Verified against the pinned revisions: 21,553 questions, `pool_hash` and
`content_hash` equal to the manifest, and the file reloads as the pinned pool.
Three tests in `tests/test_pool_file.py`, one of which runs the script's
`main()`.

### Changed — CONSENSUS: the score is headroom above the constant-policy frontier

Re-scores every miner; decided in `docs/I3_DECISION.md` (option 3). The
reference is no longer the best single model but the upper convex hull of what
every single model, and every random mixture of models, achieves at each cost
per question — built from the reference frame's nonce-assigned exploration
samples and the pinned price table (`fugal_subnet/frontier.py`). The score is
`max(0, wilson_lcb(accuracy) − frontier(cost per question)) × burn_in ×
frontier_confidence`, zero below `SCORE_QUALITY_FLOOR` (0.8) of the frontier's
best accuracy. Every policy that does not read the question scores zero by
construction; a router earns the accuracy it adds. Measured motivation: under
the old score a W=0 head that always called one mid-priced model beat the best
trained router by 12%. While the frontier is cold (`FRONTIER_MIN_TRIALS`
decayed trials per hull model) scores scale down and unassigned weight burns to
UID 0 rather than paying constant policies for the frame's ignorance.
*(Superseded 2026-10-14: the threshold is 300 distinct observations and the
burn goes to the subnet owner's UID read from chain — see the diligence entry
above.)*
`SCORE_QUALITY_EXPONENT`, `SCORE_QUALITY_CAP` and `SCORE_THRIFT_CAP` are gone;
`Evidence` gains `n_priced` so a skipped epoch cannot make a miner look cheaper.
New tests: `tests/test_frontier.py`; `tests/test_degenerate_constant_policy.py`
rewritten; `tests/test_scoring_tradeoff.py` removed with the exponent it pinned.

Two defects found on the first live frontier epoch (testnet 552, e00022118)
and fixed the same day: the confidence factor is common to every miner and so
cancelled when scores were normalised — nothing burned; `compute_weights` now
takes `paid_fraction` (the frontier's confidence) and burns the rest after
normalising. And evidence migrated from a pre-`n_priced` state file divided a
whole history of cost by one epoch of questions (4.4x the real cost per
question); `Evidence.priced_n` reads a zero `n_priced` as `n_total` on every
path. Both change the weight vector; both validators moved together.

### Fixed — the operator's live-proof check refused every live proof

`scripts/verify_live_miner.py` never passed `expected_hotkey` to
`verify_proof`, which the verifier requires outside mock mode (a proof not
bound to a miner can be relayed by anyone). It fetched and saved a genuine
315-result attested proof and then refused to verify it. Found on the first
real proof, 2026-09-07. The validator's own call was correct.

### Changed — the miner's benchmark calls models concurrently

Measured 2026-09-07 on the first live epoch on real TDX: 315 serial calls to
the three cheapest models with 2048-token completions were still running 49
minutes after the boundary, against a collection point 36 minutes in — real
replies on math prompts take ~10 s, not the 6 s the config note assumed, and
one 180 s timeout alone is 5% of the window. `HARNESS_CONCURRENCY` (default 8,
miner-side) keeps that many calls in flight. What it must not change is
pinned by `tests/test_harness_concurrency.py`: results stay in slice order,
each question is billed exactly its own calls (the proxy attributes records by
an `X-Fugal-Request` id, not by list position), a stalled call costs one
worker rather than the epoch, and cost totals use `math.fsum` so the attested
figures are identical whatever order the records landed in. The metering
proxy is now a threading server; grading stays on the main thread. Also: the
miner drops the SDK's `UnknownSynapseError` log spam from internet scanners
(114 probes in the first minute on a public axon).

### Fixed — one non-text model reply aborted the miner's whole epoch

Found 2026-09-07 on the first live epoch of the first real TDX miners, both of
which failed it. A chat completion carried `"content": null`; `_call_model`
returned `None`; `run_benchmark` called `.encode()` on it and raised, so no
proof existed for the epoch — for one reply out of three hundred. Every test
stub returns a string, so the path had never run. Replies that are not text
(null, missing, a parts list, an error body) now grade as a wrong answer with
the hash of the empty string, and the epoch completes.
`tests/test_harness_non_text_reply.py` drives the null reply through the real
HTTP path and through `run_benchmark`.

### Added — the validator says which entries it approved

`Approved entries: N — <base>…:<compose>…; …` at startup, before any chain
connection, and a malformed entry (a bare trailing colon would silently accept
any application) fails there instead of at the first proof. During a rotation
two validators must carry the same two entries; until this line the only
evidence of what a validator had loaded was its env file on its own host.

### Changed — the backbone thread count is a miner-side knob

`FUGAL_BACKBONE_THREADS` (default 1, unchanged; `0` = all cores) sets torch's
intra-op threads for the backbone. The single-thread pin cost a 4-vCPU TD
about 13 hours of startup and bought no consensus property: validators never
run the backbone, `check_determinism.py --perturb` already proves the scoring
path is thread-independent, and embeddings shape only the miner's own routing
choices. numpy's OpenBLAS stays at one thread. The dstack compose sets `0`.

### Fixed — the attested channel was authenticated, not confidential

The pusher verified an Intel-signed quote over its nonce and then POSTed the
head, the hotkey keyfile and the OpenRouter key over plain HTTP. Found the
same day as the first real pushes, by reading `push()` and `serve()` together.
The TD now binds an ephemeral X25519 public key into the attested
`report_data` beside the nonce; the pusher encrypts to it (HKDF, ChaCha20-
Poly1305, nonce as associated data); the TD refuses plaintext, refuses nonces
it never attested, and consumes each once. The same session key gives the
provisioning operator — and nobody else — an encrypted pull of the miner's
recent log lines (`provision_td.py --logs`), so `public_logs=false` no longer
makes a miner a black box to its own operator. INVARIANTS § "I8 — the
attested channel was authenticated, not confidential".

### Fixed — found preparing the first `--live` run on netuid 552

- **A dstack TD had no permitted way to receive its hotkey.** The miner signs
  `serve_axon` and the head commitment itself, so the keyfile must be inside
  the TD, and every route in had been ruled out: the compose is public, the
  shared disk is plaintext to the cloud provider, and the attested channel
  allowed only the head, the public hotkey address and the API key. The
  channel now carries `hotkey_keyfile_b64` and `coldkeypub_b64` (the SDK reads
  the coldkey address to serve); the TD holds them in tmpfs. Operator side:
  `scripts/provision_td.py`, which never prints a secret and refuses an
  encrypted hotkey. INVARIANTS § "I8 — the wallet crosses the attested channel".
- **`FUGAL_BENCHMARK_POOL` bypassed both pool guards.** The override returned
  before the manifest check and the size floor, so the documented production
  path was the unguarded one; a 150-question pool served 40+ live epochs
  unremarked. The override is now checked like the loader path, and a
  deliberately non-pinned pool must say so with `FUGAL_POOL_UNPINNED=1`.

### Removed — the pre-TEE pipeline's residue

Found by reference scan and executed removal (gate green after each), not by
reading: `fugal_subnet/matrix.py` (validators no longer build a matrix by
calling models), `fugal_subnet/tee/confine.py` (nothing imported it),
`scripts/launch_testnet.py` and `scripts/test_real_api.py` (both drove the
validator-calls-models design and advertised an `--epoch-budget` the validator
does not have; `scripts/dress_rehearsal.py` is the local-chain path), the empty
`fugal_subnet/v2` and `fugal_subnet/sandbox` packages, the integration test of
the removed pipeline, and nine `config.py` constants nothing read
(`NETWORK`, `NETUID`, `LIVENESS_MAX_MISSED`, `TEE_PROOF_TIMEOUT`,
`API_CONCURRENCY`, `CACHE_STALENESS_TTL`, `EXEC_TIMEOUT`, `EXEC_MAX_BYTES`,
`MAX_MODEL_COST_PER_QUERY`). `docs/VALIDATOR_GUIDE.md` no longer documents a
timeout that did nothing.

### Docs — corrected against the code and against measurement

README described validators building ground-truth matrices and a paid
`--epoch-budget` mode; TDX_VALIDATION gave the measurement formula with RTMR0;
VALIDATOR_GUIDE said DCAP needs Intel's PCS and described the approved list
without its `base:compose_hash` form; SECURITY listed a `0.1.x` support line
and code execution on the validator host; CONTRIBUTING required "an explicit
positive budget" for paid runs. Each is now what the code does. Every new
number in the guides (cache-hit verify time, base measurement) is measured and
says where.

### Added

- `deploy/systemd/`, `deploy/env/`, `deploy/dstack/` — the production shapes of
  a validator service (raised fd limit, restart, env file) and of the dstack
  miner compose (image by digest, persistent embedding cache, provisioning
  port), with the recipe that produces an approved `<base>:<compose_hash>`.
- `scripts/make_rehearsal_heads.py` — distinct, balanced heads over the three
  cheapest pinned models, for rehearsals that must spend cents rather than
  dollars. Synthetic-trained heads collapse onto one model on real embeddings
  and would be deduplicated as copies.

## [0.2.0] - 2026-09-05

### Fixed — first run against a real chain

`scripts/dress_rehearsal.py` runs the shipped binaries against a real local
subtensor node. Its first run surfaced eight defects no in-process test could
see, every one of them in the gap between "the library works" and "the program
works":

- **The neurons' own logging was disabled.** Importing bittensor runs a
  dictConfig with `disable_existing_loggers` at its default of True, disabling
  every logger created before it. A miner failing every epoch logged nothing
  and looked idle; the traceback went nowhere.
- **`--once` never exited**, hanging in a websocket teardown during interpreter
  finalization — so any orchestrator, cron job or systemd oneshot waited
  forever on a validator that had already finished.
- **The reveal block crashed** on a call site missed during the scoring rework.
  The epoch verified, scored and built the frame, then died.
- **Weights were reported set while the chain held none.** The subnet uses
  commit-reveal, so values appear only after the reveal period. The new
  confirmation handles both modes and turned the claim into a fact.
- **The miner made itself unreachable**, committing its head hash immediately
  before serving its axon; per-hotkey rate limits rejected the second
  extrinsic and the axon stayed at 0.0.0.0. It also now explains that
  subtensor rejects loopback addresses, instead of retrying silently.
- **The pool was re-embedded every epoch** though embeddings never change.
  Computed once at startup now, and `release_backbone()` returns the memory to
  the OS — 3194 MB to 749 MB, measured — rather than leaving it in allocator
  arenas where the kernel eventually OOM-kills a co-tenant miner.
- **The two neurons loaded different question pools.** The miner took a file
  while the validator called `load_all()`. Both now use the same source, with
  `pool_hash()` making a mismatch nameable.
- **Epoch geometry was duplicated** across both neurons — the same class of
  divergence as the epoch_id bug — and now lives in `slicer` with it.

### Changed — proof delivery

The bundle now travels inline in the synapse instead of through a HuggingFace
dataset repo, and `tee/store.py` is deleted. The HF pattern was inherited from
ThirtySpokes, whose artifact is a multi-gigabyte model; Fugal's is ~230KB,
where the ecosystem does the opposite. An external store's only remaining job
here was availability — for one party, once, from a miner provably online —
so it bought a round trip, a second party that must be up, and an account per
miner, in exchange for nothing.


### Fixed — the TEE path had never run end to end

- **Epoch identity diverged between the neurons.** The miner built its epoch_id
  from the block hash and the validator from the epoch index. Since the nonce is
  `sha256(f"{epoch_id}:{block_hash}")`, their question slices overlapped 45/300
  and `verify_proof` rejected every proof — the subnet could not have set
  weights. Epoch identity now has one source, `slicer.epoch_id_for_block`, and a
  structural check in `check_safety_invariants.py` prevents a second one.
- **The miner imported a backbone function that does not exist**
  (`get_hidden_states`; the real name is `compute_hidden_states`). Every epoch
  died inside an `except` clause that only logged the message.
- **The TEE harness passed a raw loader dict to the grader**, which reads
  `task["checker"]["id"]` / `task["domain"]` — keys the loader schema does not
  have. `grade()` caught the KeyError and returned 0, so every TEE-graded answer
  scored wrong. The translation is now shared (`fugal_subnet/grading_task.py`)
  by both the matrix builder and the harness.

CI did not catch any of these because it drove the pre-TEE pipeline end to end
and the TEE pipeline only in pieces. `tests/test_tee_e2e.py`,
`scripts/check_determinism.py` and the docker-compose entry point now all drive
the live path.

### Fixed — attested claims were not bound to anything

Five exploit classes verified against production code, each now blocked and kept
as an executable regression in `fugal_subnet/attacks/run_tee_attacks.py`:

- Approved-image matching used `proof.source_hash`, a field the workload writes
  about itself, so an attacker with genuine TDX hardware could run a modified
  harness and pass. It now uses `measurement_id(quote)` — the CPU's own MRTD and
  RTMR0-2, covered by Intel's signature.
- Results were never checked against the assigned slice, and `gold_answers` was
  the whole 21K pool, so a miner could grade 300 easy questions of its choosing
  while copying the (public) expected questions hash.
- `proof.weights_hash` was never compared to the on-chain commitment, so a miner
  could commit one head and run another while keeping a stable evidence key.
  The head now ships in the bundle and is hash-verified.
- The downloaded bundle was never checked against the advertised `proof_hash`.
- Cost inconsistency was a warning. Understating `total_cost_usd` raises a
  miner's score, so advisory treatment paid the attacker; it is now a rejection.

### Changed — scoring

- Replaced the 0.55/0.35/0.10 composite with `quality^0.8 * thrift^0.2`,
  measured against the best single model. A score of 1.0 means "matched the best
  single model's quality per dollar". The exponent is derived from the product
  claim, not chosen: giving up 40% of quality must not outscore matching the
  best model at its own price, forcing `w > 0.778`.
- Added the exploration quota and reference frame. Under TEE a miner only calls
  the model it routed to, so the counterfactual — and therefore any honest cost
  denominator — was unobservable. Miners now answer a nonce-chosen ~5% of extra
  questions with a nonce-chosen model; the samples pool over time into a
  per-model accuracy estimate.
- `_proof_to_head_score` used `min(per_model_costs.values()) * n` as its
  denominator, which treated totals as per-query prices and drew every term from
  the miner's own proof. Any single-model router scored a perfect 1.0. Measured
  on the real price table the incentive ran exactly backwards: all-frontier
  1.000 vs genuinely cheap 0.177; it is now 0.008 vs 1.000.
- `MeteringProxy` priced every model identically (a TODO stub). Costs now come
  from the hash-pinned `data/models.json`; the provider's own reported figure is
  recorded alongside so drift is detectable.
- Dropped `ROUTING_LAMBDA` from the routing rule, which is now
  `argmax(softmax(Wh+b))`. `p - lambda*cost` mixed a probability with dollars and
  asserted what a correct answer is worth. It survives as a miner-side training
  hyperparameter.
- Dropped the KL term (a constant 0.0731 for every miner under TEE) and the
  coverage multiplier (pinned to 1.0 under TEE).
- Capped Wilson's effective n at the distinct-question count, added a burn-in
  ramp so evidence reset is no longer a free penalty wash, and bound
  `MinerRecord` to a hotkey so a recycled UID does not inherit standing.
- Dedup now indexes routing decisions in a global model space. Per-miner indices
  clustered two distinct single-model routers as clones and let a real copy
  evade detection at 96.7% identical routing.

### Removed

- `neurons/validator_legacy.py` and `neurons/miner_legacy.py`.
- `MAX_MODEL_COST_PER_QUERY`, `MAX_MODEL_POOL`, `MAX_MODELS_PER_MINER` and
  `EPOCH_BUDGET_USD`. All existed to bound a shared model pool the validator
  paid for; under TEE there is no shared pool and the miner pays.

### Added

- TEE-attested benchmarks: miners run inside Intel TDX confidential VMs,
  validators verify hardware-attested proofs. Validators never call models —
  zero inference cost. Miners pay for their own API calls via an attested
  MeteringProxy inside the TEE.
- New `fugal_subnet/tee/` package with TDX quote parsing, DCAP verification,
  MeteringProxy, TEERuntime, network confinement, BenchmarkProof model,
  proof verification, and benchmark harness. TDX patterns forked from
  ThirtySpokes/Chutes (MIT licensed).
- New protocol: `FugalProofSynapse` — validator sends epoch_id + nonce,
  miner returns proof_bundle_url + proof_hash + weights_hash.
- Evidence accumulation (`fugal_subnet/evidence.py`): EWMA-decayed binomial
  with Wilson LCB scoring, artifact-keyed reset on retrain, miss=0 accounting
  to prevent selective publication.
- TEE safety invariant checks in `scripts/check_safety_invariants.py`
  (`check_tee_safety`): miner annotation check, harness grader import check,
  verify module model-call check.
- 24 TEE unit tests + 4 TEE attack tests in `tests/test_tee.py`.
- 11 evidence accumulation tests in `tests/test_evidence.py`.

### Changed

- Rewrote `neurons/miner.py` as TEE miner — runs benchmarks each epoch inside
  TDX, produces hardware-attested proofs. Old miner saved as
  `neurons/miner_legacy.py`.
- Rewrote `neurons/validator.py` as verify-only validator — checks TEE proofs,
  accumulates evidence, never calls models. Old validator saved as
  `neurons/validator_legacy.py`. Removed `--epoch-budget` flag (miners pay
  their own costs).
- Replaced fixed-cap model pool with routed-model pool: the matrix now includes
  only models that heads actually route to, eliminating the pool-eviction
  griefing vector (I4). Budget is the natural limiter; no fixed 30-model cap.
  When budget pressure requires dropping models, those routed by fewer heads are
  dropped first (least scoring signal lost).
- Added coverage multiplier to composite scoring: a head covering a fraction of
  the pool has its composite scaled by `intersection_size / pool_size`,
  preventing narrow-surface gaming.
- Pinned CPU kernel dispatch (ATEN_CPU_CAPABILITY, MKL_CBWR, DNNL_MAX_CPU_ISA,
  OPENBLAS_CORETYPE) and thread counts before both torch and numpy import,
  eliminating cross-machine embedding and scoring divergence between AVX2 and
  AVX-512 hosts. Pins are centralized in `fugal_subnet/determinism.py`.
- Validator backbone always runs on CPU in float32 — CUDA would select float16,
  so a GPU validator and a CPU validator would score the same head differently.
- Quantized routing utilities to a fixed grid (`ROUTING_DECISION_QUANTUM=1e-4`)
  before argmax, so near-tie routing decisions agree across validators even when
  BLAS kernels produce slightly different floats.
- Made mock operation the default and required explicit `--live` authorization
  plus a positive `--epoch-budget` for every paid OpenRouter workflow.
- Added atomic worst-case spend reservations (reserve/reconcile/forfeit),
  conservative retry accounting, and greater-of-canonical/live price protection.
  Provider overages are now charged (not raised), preventing double-payment on
  reasoning models whose completion_tokens exceed max_tokens.
- Removed the in-process validator re-exec watchdog; restart responsibility now
  belongs to systemd or the container supervisor.
- Pinned every direct runtime dependency to exact versions.
- Dedup seniority now tracks the earliest block a hotkey was ever seen
  committing, not its current commitment block. Prevents a copier from
*(Superseded 2026-10-14: seniority is the registration block, then the
commitment block, both read from chain at the boundary; no per-validator map.)*
  outranking the author after the author retrains.
- Added environment fingerprint (package versions, BLAS config, kernel dispatch,
  grader hash) to every reveal.json for post-hoc divergence diagnosis.
- Added startup environment assertion — live mode refuses to start on mismatched
  library versions or unpinned CPU dispatch.
- Added `--wallet-path` option to both miner and validator.
- Added head model-ID length cap (256 chars) and zero-model rejection.

- `scripts/check_determinism.py` — two-process differential determinism harness
  with 7 stages and `--perturb` mode simulating a second host. In CI.
- `fugal_subnet/attacks/run_miner_attacks.py` — 14 hostile head payloads (zip
  bombs, NaN, pickle, oversized IDs, etc.) verified blocked at the boundary.
- `tests/test_head_properties.py` — Hypothesis property-based tests on the head
  loader.
- `tests/test_non_interference.py` — regression tests for the dedup seniority
  inversion (I4).
- `docs/INVARIANTS.md` — the eight consensus invariants, what enforces each, and
  known gaps (including the I4 pool-eviction griefing vector).
- Doc/code flag consistency checker in `check_safety_invariants.py`.
- Ruff linting, pip-audit, CodeQL security scanning, CODEOWNERS, and structured
  issue templates.
- Bittensor Axon registration smoke test in CI.

### Security

- Added budget protection regression tests covering live-mode gates, concurrent
  reservation races, forfeit accounting, and spend-protection price computation.
- Prevent concurrent or retried API calls from passing a check-then-record race
  and overshooting the configured local epoch budget.

## [0.1.0] - 2026-08-31

### Added

- Initial validator and miner implementation for Bittensor SDK v10.
- Deterministic benchmark slicing and seven mechanical graders.
- Ground-truth matrix construction, soft targets, head evaluation, scoring, rewards, and behavioral deduplication.
- On-chain head commitments and epoch commit-reveal artifacts.
- Mock integration pipeline, adversarial grader suite, and Docker local-testnet tooling.
- Miner and validator operating guides.

[Unreleased]: https://github.com/fugal-ai/fugal-subnet/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/fugal-ai/fugal-subnet/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/fugal-ai/fugal-subnet/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/fugal-ai/fugal-subnet/compare/v0.3.2...v0.5.0
[0.3.2]: https://github.com/fugal-ai/fugal-subnet/compare/v0.3.1...v0.3.2
[0.3.1]: https://github.com/fugal-ai/fugal-subnet/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/fugal-ai/fugal-subnet/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/fugal-ai/fugal-subnet/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/fugal-ai/fugal-subnet/releases/tag/v0.1.0
