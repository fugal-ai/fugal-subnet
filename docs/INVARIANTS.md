# Consensus Invariants and Threat Model

This subnet is a mechanism-design problem with a distributed determinism
requirement. Almost every risk follows from two facts:

1. **Money flows from a score.** Every miner is motivated to find the cheapest
   path to a high score. Anything that raises a score without improving routing
   is an exploit, whether or not it is a "bug".
2. **Independent validators must agree.** Scores are computed on machines
   nobody controls centrally. If two honest validators disagree, weights split,
   the incentive signal degrades, and miners can farm the disagreement.

So the question to ask of any change is not "is this code correct?" but
**"what must be true, and what makes it false?"**

This file is the answer to the first half. It exists because a real
consensus bug (`I1`, below) survived five separate code reviews: the property
was never written down, so nobody checked it, and a line that had been correct
for months silently contradicted a newly added claim in the README. Reviews
sample. Written invariants with executable checks hold.

**Adding a consensus-affecting change means adding or updating an invariant
here, and a check that enforces it.**

## The invariants

| | Invariant | Enforced by |
|---|---|---|
| **I1** | **Determinism.** Same epoch inputs ⟹ byte-identical scores on any honest validator. | `scripts/check_determinism.py` (both modes, in CI — 47 stages: the live path, and `menu_derivation`, `seat_v4`, `explore_shares_v4`, `endpoint_vote`, `token_means`, `provisional_gates`, `retirement`, `menu_publication`, `head_odds_v4`, `pool_mix_v4`, `bound_v4`, `pick_cost_v4`, `picks_v4`, `memo_v4`, `v4_replay` and `published_v4` for the v4 menu state, the labels, odds and seat, exploration, the menu step's inputs, the menu's publication, heads, the question mix, the seat's one bound, the pick-cost table, the real-picks check, the memorisation check, a re-anchor's replay of its own epochs and the published set as nodes move it, built ahead of v4; `protocol_schedule` for the signed schedule's fold; the v5 stages, with `seat_v51` and `v51_epoch` for v5.1's seat and epoch and `site_evidence_v511` for v0.12.0's site evidence), `fugal_subnet/determinism.py`, `check_safety_invariants.check_epoch_id_single_source`, `slicer.protocol_version_for_boundary` (`tests/test_v2_activation.py`), TEE proof verification (all validators verify the same attested proof) |
| **I2** | **Bounded ingestion.** No miner-supplied bytes reach deserialization, allocation, or execution without size, shape, and value bounds. | `run_miner_attacks.py`, `tests/test_head_properties.py`, `tests/test_head_v4.py`, `check_safety_invariants.py` (no-pickle) |
| **I3** | **Monotonic incentive.** A miner cannot raise its score except by routing better or more cheaply, and **no policy that does not read the question can score above zero**. Artifact-keyed evidence with miss=0 prevents selective publication; the burn-in ramp prevents penalty-washing by reset. | Constant-policy frontier (`frontier.py`, `tests/test_frontier.py`, `tests/test_degenerate_constant_policy.py`), the v2 copy rule (`copy_rule.py`, `tests/test_copy_rule.py`), the v2 champion rule (`champion.py`, `tests/test_champion.py`; constant policies are no longer zero by construction in v2, see its entry), commit-reveal, behavioural dedup (global model index), evidence accumulation, `run_attacks.py`, `run_tee_attacks.py` |
| **I4** | **Non-interference.** A miner cannot lower another miner's score, prevent them being scored, or move the reference they are scored against — including by being present or absent. | `tests/test_non_interference.py`, TEE architecture (no shared model pool), nonce-derived exploration targets, reference frame pooled over time, coldkey-median shared grades from v2 (`tests/test_shared_grades.py`) |
| **I5** | **Bounded spend.** No miner behavior can make a validator exceed its budget. Validators verify proofs — zero inference cost. | TEE architecture (miners pay their own inference), `tests/test_paid_safety.py` |
| **I6** | **Liveness.** No miner behavior **and no external dependency** can stop a validator completing an epoch and setting weights, and the validator collects at a point where proofs can exist. Every call that leaves the process on the epoch path is bounded. | `run_miner_attacks.py`, property test P1, TEE proof timeout, `slicer.collect_block_for_epoch`, `tests/test_collection_point.py`, `tests/test_collateral_timeout.py`, `check_safety_invariants.check_external_calls_bounded` |
| **I7** | **Auditability.** Any divergence between two validators is diagnosable after the fact from published artifacts. | `fugal_subnet/fingerprint.py`, `environment` block in every `reveal.json` |
| **I8** | **TEE integrity.** Every claim a proof makes is bound to something the miner cannot forge: the hardware's own measurement registers, or a hash chain rooted in the attestation. No miner-influenced code executes inside the enclave that produces the proof. | `fugal_subnet/tee/verify.py`, `attestation.measurement_id`, `tests/test_app_identity_chain.py` (the app-identity chain through `verify_proof`), `run_tee_attacks.py` (34 cases, in CI), `check_tee_safety`, `config.HARNESS_ALLOW_EXEC`, `tests/test_grader_policy.py` |
| **I9** | **Reference-frame agreement.** Every validator derives the same reference frame from the same published exploration samples, and no single miner can materially move it. | `fugal_subnet/reference_frame.py` (order-independent accumulation), `check_determinism.py` `frame` stage, `tests/test_non_interference.py` |

## How TEE resolves prior gaps

### I3 — RESOLVED 2026-09-08: the score is headroom above the constant-policy frontier

**Status: decided (`docs/decisions/I3_DECISION.md`, option 3) and implemented.** The
score is no longer `quality^0.9 * thrift^0.1` against the best single model.
It is the accuracy a miner achieves **above what any non-routing policy buys at
the miner's own cost**, where the reference is the upper convex hull of the
per-model (cost, accuracy) points from the reference frame plus the origin
(`fugal_subnet/frontier.py`, `fugal_subnet/scoring.py`). Every constant
policy — one model, or a random mixture of models — has zero headroom by
construction; a router earns exactly the value of reading the question. A
quality floor (`SCORE_QUALITY_FLOOR`, 0.8 of the frontier's maximum accuracy)
keeps "match frontier quality" a requirement rather than a suggestion, and the
frontier's own confidence (`FRONTIER_MIN_TRIALS` decayed exploration trials on
every hull model) scales scores so that a cold frame pays nobody rather than
paying constant policies for the frame's ignorance. Until the frontier is
trusted, the whole weight vector burns to UID 0 — deliberately.

Enforced by `tests/test_frontier.py` (every constant policy and every mixture
scores zero; a router above the hull scores its headroom; the frontier is
unmoved by other miners; two validators build identical frontiers; a cold
frame pays nothing; skipping epochs does not make a miner look cheaper) and
`tests/test_degenerate_constant_policy.py` (the measured finding, pinned in
the form "constant policies score zero, a trained router beats them all").
The unconfident share of emission burns in `compute_weights(paid_fraction=frontier.confidence)`, after normalising — inside `composite` the factor cancels (measured on the first live frontier epoch; `test_the_unconfident_share_of_emission_burns_after_normalisation`).

### I3 — the frontier is valued at the raw mean, not the prior (fixed 2026-10-14)

The 2026-10-14 diligence review found the frontier paying constant policies
at launch, and the repo's own code reproduces it. The frame valued every model
at its posterior mean under a neutral 0.5 prior worth 20 samples; after 50
real samples a 90% model read as 78.6%, which was exactly where
`FRONTIER_MIN_TRIALS` (then 50) let the frontier pay headroom in full. A head
that always calls that model was scored at its true 90% against a frontier
that believed 78.6% was the best constant policy, and collected the
difference. Duplicate exploration answers counted as fresh samples, so thirty
miners reached full payout in a few epochs on two distinct questions per
model. And `test_every_constant_policy_scores_zero` scored each policy at the
frame's *own* estimate of its accuracy, which is zero against a frontier built
from that estimate whatever the estimate is — a test that could not fail.

| samples per model | top model, frame estimate | best constant-policy score |
|---|---|---|
| 50 | 0.786 | 0.109 |
| 200 | 0.864 | 0.031 |
| 650 | 0.888 | 0.006 |
| 2000 | 0.896 | 0.000 |

Three changes:

1. **Valuation uses the raw sample mean**, `ReferenceFrame.frontier_accuracy`,
   with no prior. The miner is judged on its lower bound, so a constant policy
   at its true accuracy sits on the frontier and its lower bound below it:
   zero headroom at every sample count, by construction. An unmeasured model
   is valued at 1.0 — nothing is known, nothing is paid above it. An upper
   confidence bound was tried first and rejected: its width (four points at
   500 samples) taxed every honest router for a certainty the miner-side
   lower bound already provides. The prior still serves `accuracy` and
   `best_model`, which select and report; it no longer values.
2. **`FRONTIER_MIN_TRIALS` is 300 distinct observations**, where a trial is
   one (question, model) per epoch however many miners answered (I9). The
   ramp is a count of what has been measured and cannot be filled by
   duplicates.
3. **A live validator starts from the shipped bootstrap frame**,
   `data/reference_frame.json`, hash-pinned in `check_safety_invariants.py`
   (`check_bootstrap_frame_pinned`). It is measured evidence, not a prior:
   exploration counts, valued exactly as live samples are. Without it
   epoch 1 pays nobody and full payout arrives after roughly 340 epochs at
   fifteen exploration slots over seventeen models. `load_bootstrap(require=
   True)` makes a missing file a startup error in live, because one validator
   starting cold is one validator scoring the field against a different
   frontier (I1). Two builders produce the same structure: `scripts/
   build_bootstrap_frame.py` replays published reveals (attested samples), and
   `scripts/build_frame_from_calls.py` makes the exploration calls directly,
   through the miner's own proxy, prompts and graders, and commits the call log
   beside the frame (re-gradeable, not attested). **The 2026-11-03 launch frame
   is the second kind**: 17 models × 300 nonce-stratified questions,
   `data/observations/bootstrap_frame_calls_v1.jsonl`, chosen so the subnet
   could launch with a full-confidence frontier in a day instead of waiting two
   days of chain epochs. The trade is stated in the script's docstring and
   here: the bootstrap's provenance is Fugal's logged calls, which anyone can
   re-issue and re-grade, rather than TEE quotes. Live exploration folds in from
   epoch 1 and the bootstrap decays out at `FRAME_HALF_LIFE`.

Enforced by `tests/test_finding3_prior_bias.py` and the rewritten
`test_every_constant_policy_scores_zero`, both of which score constant policies
at their TRUE accuracy against frames built from exact-count samples at
several sizes.

What follows is the analysis as it stood when the defect was open, kept
because it is the reason the reference is a curve and not a point.

**Status when found: measured, unfixed, and a product decision rather than a tuning one.**

I3 says a miner cannot raise its score except by routing better or more
cheaply. On the shipped constants that holds in the letter and fails in
substance. Measured on 5,000 held-out questions with the shipped trainer and
the shipped routing rule:

| strategy | score |
|---|---|
| **always gpt-4o-mini** — `W=0` plus a one-hot bias | **1.183** |
| trained head (SFT) | 1.058 |
| trained head (+CMA) | 1.060 |
| per-benchmark lookup | 1.036 |
| best single model *(the reference)* | 0.985 |
| random head | 0.868 |
| always cheapest | 0.479 |

**The head is not the problem.** It genuinely routes — 13 models used,
within-source top share 0.45 where a benchmark lookup would be 1.00 by
construction — and it beats chance by 0.24, the reference by 0.07, and a domain
lookup. On MATH it reaches 0.895 against best-single's 0.775 by routing to a
model 12x cheaper and better at maths. That is the product working. The problem
is that a head which never reads the question beats it by 12%, costs nothing to
build, and any miner finds it on day one.

**Why the existing defence misses it.** `scoring.py` argues the geometric mean
stops degenerates because "neither axis can rescue the other". That was tested
at the ENDS of the price range and holds there — always-cheapest scores 0.479.
The winner is in the MIDDLE. `config.py` derives `w` from "a router that gives
up **40%** of quality must not outscore a quality match"; this one gives up
**5%** and wins. The constraint was applied to the wrong corner.

**It is not an artefact of the dataset it was found on.** The break-even is a
property of the scoring constants alone:

    acc_k / acc_best  >  thrift ^ (-(1-w)/w)

At `w=0.9` and `SCORE_THRIFT_CAP=10`, a constant policy beats the reference on
**77.4%** of its accuracy and beats the trained head on **82.3%**. On
`data/models.json` the 17 pinned models span **168x** in cost and **8 of 17**
sit at or beyond the thrift cap. Establishing whether any pinned model clears
82.3% costs ~$688 of real inference and has not been run — so this is treated
as LIVE on the pinned table.

**Three resolutions, and they are not the same kind of change:**

1. **Re-tune** (exponent, thrift cap). Cheapest to act on, and constrained:
   the pairwise bound already forces `w > 0.9002`, the cap is *already* binding
   at 10 against gpt-4o-mini's raw 14.7 and still leaves the exploit
   profitable, and pushing `w` toward 0.96 leaves the subnet nearly
   indifferent to cost — the thing it exists to measure.
2. **Accept it.** The subnet's claim is quality per dollar, and by that measure
   a cheap-and-decent model honestly *is* better value than a router costing
   9x more for 5% more accuracy. If so, routing is not worth doing on this
   model set, and no exponent hides that.
3. **Change the reference.** Scoring against the best *single* model hands a
   cheap model a large thrift ratio for free. A cost-matched frontier prices it
   differently. This is a consensus redesign.

Recorded here rather than patched because (1) is the cheapest to reach for and
the analysis does not support it being obviously right.

`tests/test_degenerate_constant_policy.py` pins the break-even so the constants
cannot move without meeting this. **The check that would have caught it
originally is 13 evaluations** — assert a trained head beats every constant
policy — and it would have failed on the commit that moved `w` to 0.9.

### I1 — two accuracy definitions exist, and only one is consensus

They differ by about **7 points**, and both are defensible:

| | Denominator | Where |
|---|---|---|
| `proof.accuracy` | every scored question | `proof.py` — **this is what scoring reads**, via `_proof_to_head_score` |
| `head_eval.evaluate_head` | scored questions *minus* those no model in the pool answered correctly | `head_eval.py:203` — "carry no routing signal" |

Excluding unanswerable questions is reasonable for measuring routing skill:
nobody could have got them right, so they say nothing about the router. Keeping
them is reasonable for scoring: it is the miner's realised accuracy on the slice
it was given. The problem is not that either is wrong. It is that **two exist
and one is called the obvious name.**

`evaluate_head` is not on the consensus path — verified, it has zero callers
under `fugal_subnet/` or `neurons/`, and every reference is in tests, scripts or
comments. So there is no bug in the shipped subnet. What there is, is a trap:
it is the function you would reach for to reason about head scoring, and it is
not the scoring function. Someone did reach for it and got a reference model
scoring **1.065 against itself** — impossible under the shipped definitions,
where the reference's thrift is exactly 1 and its quality cannot exceed 1.

`check_one_accuracy_definition_on_the_consensus_path` fails CI if anything under
`fugal_subnet/` or `neurons/` imports or calls it. A docstring was considered and
rejected: docstrings are read by people already looking at the function, and the
failure mode is someone grepping for a scoring function and finding one with the
right name. Wiring it in would move every miner's apparent accuracy by ~7 points
while reading as a refactor.

The invariant is not "use this function". It is that **every validator divides
by the same denominator**, and the denominator comes from the proof.

### I1 — matrix agreement (resolved by architecture)

**Previous gap:** Two validators calling the same model on the same question
get different responses. The matrix diverges, scores diverge, validators
disagree. LLM APIs are not deterministic even at temperature 0.

**Resolution:** With TEE, validators no longer compute their own matrices.
Miners run benchmarks inside Intel TDX confidential VMs and produce
hardware-attested proofs. All validators verify the same attested proof, so
they agree by construction. The I1 gap is closed.

**Measured across architectures.** The whole validator scoring path — slice,
exploration, routing decisions, proof, verification, reference frame, scores,
weights — was run on x86_64 (AVX2) and on aarch64 (Ampere) and produced
byte-identical digests at all nine stages. That is the property consensus
actually rests on, and it is now evidence rather than assertion.

**Re-measured 2026-12-02 (v0.12.0, 46 stages, x86_64 vs aarch64):** 45 stages
identical, including every v5/v5.1 stage and both head-format-2 stages
(`head_v2_forward`, `head_v2_picks`). The one difference is the protocol-v1
`scores` stage: its `thrift` floats differ in the last bit (e.g.
0.5039370078740157 vs ...156), also between the live v0.10.1 and v0.12.0
builds on x86. Protocol v1 has not scored an epoch since the v2 block
(9,485,640), and that stage's `weights` digest is identical everywhere, so no
live path reads it.

The backbone is a separate question and a weaker one. `check_determinism.py`
feeds the pipeline `rng.randn` embeddings, not Qwen3-0.6B — the stage is named
`synthetic_hidden` for that reason. Measured directly, the real forward pass
differs between x86_64 and aarch64 in the last bits of float32 (~2e-9 per
element). This does **not** fork consensus:

- Validators never run the backbone. Only miners do, and only for their own
  routing; a validator recomputes nothing float-dependent from the head.
- Under `--live` the architecture is pinned by the approved TDX measurement,
  and TDX is Intel-only, so every attested miner is x86_64 by construction.

The residual is that two miners running an identical head on different
architectures could in principle diverge on a routing decision whose top two
logits are within 1e-9, which would make a copied head marginally harder to
deduplicate. Under `--live` that path does not exist. It is recorded here
rather than fixed because the fix — pinning a cross-architecture backbone — buys
nothing that the measurement does not already buy.

### I6/I9 — when a validator collects proofs is consensus state

A miner cannot begin benchmarking until its epoch's boundary block exists,
because that block's hash is what selects the questions — hiding the slice
until that moment is the whole anti-overfitting design. There is therefore an
unavoidable gap between an epoch starting and any proof existing for it.

A validator that queries at the boundary asks before anyone can answer. With
real models on a 300-question slice the miner needs minutes; the validator
collects nothing, and then marks the epoch processed and never returns to it.
Every epoch, forever, logged as `no valid proofs` as though the miners were at
fault. That is a liveness failure (I6) wearing the costume of a miner problem.

Retrying until proofs appear would fix the symptom and break I1. How long a
validator happened to wait would decide which miners it scored, so two honest
validators would grade different fields and publish different weights — a
divergence with no bug behind it and nothing in the artifacts to explain it.

So the collection point is derived, not chosen: `collect_block_for_epoch`
returns `boundary + fraction × blocks_per_epoch`, clamped strictly inside the
epoch, and it is the only place that computes it (`tests/test_collection_point.py`
asserts that structurally, because a test that derives the value once and hands
it to both sides cannot catch a second implementation — which is exactly how
the epoch id came to be formatted two different ways). The metagraph is read at
that same block, so every validator queries the same axons at the same chain
state. `EPOCH_COLLECT_FRACTION` is in the consensus digest, so a validator
collecting at a different offset diverges visibly instead of silently.

Half the epoch is the default: miners get half to benchmark, validators get
half to verify, score, set weights and publish the reveal.

### I4 — pool manipulation (resolved by architecture)

**Previous vulnerability:** Sybil registrations declaring cheap models could
evict a victim's models from the shared pool, zeroing the victim's accuracy.

**Resolution:** With TEE, each miner runs their own benchmark inside their
own TEE VM. There is no shared model pool to manipulate. The attack is
eliminated by architecture, not by a code fix.

### I5 — cost asymmetry (resolved by architecture)

**Previous concern:** A $1 miner registration could waste $30+ of validator
inference per epoch. The validator computing the matrix was the wrong
architecture — every other Bittensor subnet has miners pay for expensive work.

**Resolution:** Validators verify proofs, never call models. Zero validator
inference cost. Miners pay for their own API calls inside the TEE, metered by
the attested MeteringProxy.

### I8 — image identity and code identity are two claims, and only one is in the measurement

The two are routinely collapsed, in this repo's own documentation twice, in
opposite directions at the same time. `docs/MINER_GUIDE.md` simultaneously
over-claimed what the base measurement proves ("running a modified harness
produces an unapproved measurement" — it does not) and mis-stated which
registers compose it ("MRTD, RTMR0-2" — RTMR0 is excluded). One document, one
section apart, wrong both ways. That is not carelessness so much as a sign that
the distinction was never named as a pair, so there was nothing to be
consistent with.

Named as a pair:

| Claim | What proves it | What it does NOT prove |
|---|---|---|
| **Image identity** — which OS image booted | `measurement_id` = `sha256(MRTD ‖ RTMR1 ‖ RTMR2)`, filled by the CPU and covered by the Intel signature | Which Fugal code ran. On a stock VM the repo is git-cloned onto an unmeasured filesystem; **measured directly**, editing `harness.py` left the value byte-identical |
| **Code identity** — which application ran | The `compose-hash` event replayed out of RTMR3 and checked at `verify.py:366`, which covers the image the compose names | Anything, unless the image is pinned by digest — a moving tag leaves the hash stable while the code beneath it changes |

Three consequences follow, and each has previously been rediscovered rather
than read:

- **RTMR0 is excluded and its exclusion is load-bearing.** It records the TDVF
  configuration the host builds — CPU count, memory size, device config — which
  the cloud provider chooses, not us. Including it would fork the approved list
  by instance size while proving nothing about the code. This is why miners may
  pick any machine shape, and a document that lists RTMR0 as measured silently
  revokes that permission.
- **RTMR3 is excluded from `measurement_id` but is not ignorable.** It carries
  code identity. Excluding it from the *image* identity is correct; treating it
  as unused is the error that would make dstack adoption buy nothing.
- **`--live` requires dstack for this reason and no other.** Not because a
  stock TDX VM cannot produce a genuine quote — it can — but because nothing on
  it binds the code to the quote.

The general form, which is the reason this is here rather than only in the
guide: **a measurement is evidence for exactly the claim its inputs cover, and
the inputs are not in the sentence.** "Attested" reads as covering whatever the
reader had in mind. Whenever this document or any other asserts that something
is attested, it should name the registers, because two readings that differ by
one register differ by the whole security property.

`check_measured_registers_documented` enforces the membership half. It derives
the expected register set from `measurement_id`'s own body rather than
hardcoding it, so changing the code to include RTMR3 for dstack fails the check
until the documentation follows — which is the direction the failure should
point. Falsified against both the sentence this audit removed and a plausible future
drift naming RTMR3 in place of RTMR2; it fires on each and passes clean.

Note the shape of its one limitation, discovered by it firing on the sentence
above when that drift was written out in full: **the check cannot tell an
assertion from an illustration.** A membership claim quoted as an example of
what NOT to write reads identically to the claim itself. That is the same
precision-over-recall trade as the `s.get` false positive, and the cost is
borne here rather than by loosening the pattern — prose that needs to discuss a
wrong register set should describe it rather than format it as a claim.

### I8 — BROKEN AS IMPLEMENTED: the measurement does not cover the miner's code

**`measurement_id` proves which operating system booted. It does not prove which
Fugal code ran.** Measured directly on a live TD: a line was appended to
`fugal_subnet/tee/harness.py` and the TD re-measured.

    before   a68d0ccd3473a6c44fa9689cfdcf22066bc83e232efeaf33cc0341d0c532ae65
    after    a68d0ccd3473a6c44fa9689cfdcf22066bc83e232efeaf33cc0341d0c532ae65

Identical. **Those two values are stale and must not be copied into an approved
list.** They were computed while `measurement_id` still included RTMR0. The same
image, same machine shape, now measures
`a1ecb6273d38bd8b5ad629edf12f48d1c3b861fa8f506d1e1e303783e68461f3`. They are
kept here because they are what the experiment produced, and the finding is
unaffected either way: editing the harness moves neither the old value nor the
new one.

`measurement_id` is sha256 over MRTD, RTMR1 and RTMR2 — the image, the kernel,
the cmdline and initrd — and `attestation.measurement_id` excludes RTMR3
deliberately, because RTMR3 is application-extendable and including runtime data
would mean no image could stay on an approved list. That reasoning is sound and
its consequence is fatal: the repo is git-cloned onto an **unmeasured
filesystem** at runtime, and nothing measures it.

So a miner can edit the line in `harness.py` that records results, inside a
genuine TD running a genuinely approved image, and produce a proof that passes
every check in `verify.py`. The chain this module documents:

    measurement_id(quote) in approved_measurements
      -> the image that ran is the published one          <- OS only
    report_data == proof.content_hash()
      -> the proof body is exactly what that image produced  <- FALSE

The second claim does not hold. It is "exactly what *something running on that
OS* produced". `verify.py` correctly rejects `proof.source_hash` as
self-declared and names the exact attack — *"DCAP verification passes for an
attacker who simply runs modified code on real hardware"* — then defends against
it with a measurement that does not include the code. The right kind of defence,
over the wrong bytes.

**What the real-hardware negative control actually proved.** A second VM on the
same machine type but a **different OS image**
(`ubuntu-2204-jammy-v20260826`, measurement `498288bb2464…`) produced a genuine
Intel-signed quote that passed DCAP and was still rejected as an unapproved
runtime image. That is real and worth having: a different boot chain is refused.
It is *not* what an earlier revision of this document claimed — that modified
*code* is refused. Modified code on an approved image is accepted.

**What would fix it.** The code has to be inside the measured boot chain:
baked into a purpose-built guest image so it lands in MRTD/RTMR1/RTMR2, or on a
dm-verity volume whose roothash sits on the kernel command line, which the
bootloader measures. Extending RTMR3 *from the application itself* cannot work —
an attacker who controls the code controls what it extends.

**RTMR3 is not categorically useless, and this matters for the dstack decision.**
`measurement_id()` excludes RTMR3 with this reasoning: it is the
application-extendable register, so including runtime data would mean no image
could ever stay on an approved list. That is correct for a register extended by
the workload at arbitrary times with arbitrary values. It is **wrong** for a
register extended once, at boot, by measured launch code, with a deterministic
hash of the application — which is exactly what dstack does, extending RTMR3
with the app/compose hash before the workload runs.

So adopting dstack **without changing `measurement_id()` would reproduce this
exact gap at the cost of weeks**: a better-built base image, still not binding
the miner's code, because the register that binds it is the one being thrown
away. Any decision to adopt dstack must include the consensus change to
`attestation.py` that brings RTMR3 into the identity — deliberately, with the
distinction above written down, not discovered afterwards.

The general form, worth keeping: *an exclusion justified by an assumption
survives the assumption's death unless someone re-reads the justification.*

### I8 — two changes made now, ahead of the image work

Neither closes the gap above. Both are prerequisites for closing it, and both
are cheap enough that deferring them to the image migration only means doing
them under more pressure.

**1. RTMR0 is no longer part of `measurement_id()`.** It records the TDVF
configuration the host builds — virtual hardware setup, CPU count, memory size,
device layout — which the cloud provider chooses and we do not. It is not a
per-image discriminator: the same pinned image on two machine shapes produces
two identities, so an approved list forks by instance size while proving
nothing about the code. Measured on live TDX, and dstack documents the same
behaviour. Thirty Spokes (Bittensor SN99), whose attestation patterns this
module was forked from, excludes RTMR0 for exactly this reason; the fork kept
RTMR0 and dropped RTMR3, which is backwards on both counts.

The identity is now `sha256(MRTD || RTMR1 || RTMR2)` — the image, the kernel,
and the cmdline/initrd. **Every previously published measurement value changes.**
Nothing is live on the old values, so there is no migration; a `--live` subnet
would have needed a coordinated approved-list update.

Checks: `tests/test_tee.py::test_measurement_id_ignores_rtmr0_machine_shape`,
`::test_measurement_id_ignores_rtmr3_application_register`,
`::test_measurement_id_tracks_the_boot_chain`.

**2. The runtime now extends RTMR3 at startup, and this is ADVISORY.**
`attestation.runtime_identity()` is `sha384(source_hash || pool_hash ||
grader_hash)` — the three things that decide what a proof means — and
`extend_rtmr3()` writes it through the kernel's tsm-mr interface
(`/sys/class/misc/tdx_guest/mr/rtmr3`) before any proof exists.

It proves nothing today, for the reason stated above: an attacker who controls
the code controls what it extends. It is written anyway because when the image
is locked, the same value is extended from a measured initrd instead of from
userspace, and at that point it becomes evidence without a new mechanism. The
value is deliberately free of per-epoch data — no nonce, no slice, no results —
so it is fixed for a deployment and computable off-hardware from the repo,
which makes an approved list of it reviewable in a pull request rather than
requiring someone to hold a quote.

`extend_rtmr3()` returns False rather than raising when the interface is absent,
and the miner logs a warning naming what is not bound. A silent success would be
indistinguishable from a binding that never happened — the same failure shape as
the humaneval zero.

**Verified on hardware**, and the verification found a bug that testing could
not. On a live `c3-standard-4` TD (6.17.0-1022-gcp):

- The interface is at
  `/sys/class/misc/tdx_guest/measurements/rtmr3:sha384`, **not**
  `/sys/class/misc/tdx_guest/mr/rtmr3` as first written. The directory is
  `measurements` and the register name carries its hash algorithm. With the
  wrong path `extend_rtmr3` returned False forever and logged *"this kernel may
  predate the tsm-mr interface"* — a wrong diagnosis of a path typo,
  indistinguishable from the feature genuinely being absent. Unit tests passed
  throughout, because a missing file is exactly what they assert on a
  non-TDX host.
- The write succeeds, and the new RTMR3 **appears in the next Intel-signed
  quote** — sysfs value and quote value identical.
- `measurement_id` is unchanged by the extend, as designed.

**Removed 2026-11-08.** The userspace extend never became evidence: the image
binding went to the compose hash in dstack's RTMR3 log instead. On the live
compose the miner container cannot write `/sys` (Docker mounts it read-only),
so the extend failed and logged a misleading warning at every start; on a
compose that could write it, the extra extend would be missing from dstack's
log and every honest proof would stop replaying. `neurons/miner.py` no longer
extends RTMR3, `extend_rtmr3` is gone, and
`tests/test_tee.py::test_nothing_writes_rtmr3_from_userspace` keeps any
shipped code from writing a measurement register.

### I8 — verified on hardware: the upstream binding, and a fresh TD

The upstream is genuinely bound, measured rather than argued. Two boots of one
c3-standard-4, everything held constant except `FUGAL_OPENROUTER_BASE`:

| upstream | RTMR3 after one extend |
|---|---|
| `https://openrouter.ai/api/v1` | `9c16a3b5987a572b…` |
| `http://127.0.0.1:8799` | `61f579c30c23d544…` |

In both cases `expected_rtmr3(identity)` reproduced the value inside the
Intel-signed quote exactly. A miner who repoints the upstream at a server of
their own can no longer present the same runtime identity as an honest one.
Advisory until the image is locked, like everything in this register — but the
mechanism is measured, not asserted.

**A fresh TD starts from zero.** A GCP confidential VM stop/start produces a new
Trust Domain with RTMR3 cleared — confirmed on both boots above. So a miner
cannot accumulate extends across restarts to walk the register toward a chosen
value: the chain restarts from 48 zero bytes every boot. That closes the obvious
question about an advisory, userspace extend.

### I8 — the TPM half on GCP, and why it is not a service call

On GCP, dstack's attestation is a distinct variant: a TDX quote **and** a TPM
quote. Verifying only the TDX half is not an option, and if some validators
check the TPM half while others do not they disagree on validity — a consensus
fork with no bug behind it. It has to be one rule for everyone.

`tpm-qvl` does not exist on PyPI, so the rule has to be built. Three paths were
examined and the middle one is a trap:

| | |
|---|---|
| **`cryptography`, hand-rolled — CHOSEN** | Parse `TPMS_ATTEST`, verify the quote signature against the vTPM attestation key, chain the AK certificate to Google's root. ~200 lines, deterministic, no native dependency, no external service, pinnable and auditable the way `graders.py` is |
| **`google-cloud-confidentialcomputing` — REJECTED** | Google's Attestation Verifier: hand it the attestation, receive a signed verdict |
| `tpm2-pytss` | CFFI over `libtss2`. Every validator would need the native library installed, to marshal structures we can parse ourselves. Fine as a cross-check, poor as the dependency |

**Why the service call is rejected**, since it is the easy option and looks
harmless: it would make Google a **trust root and a per-proof availability
dependency for every validator**, which is the exact property that ruled out
GCP Confidential Space when the stack was chosen. It is strictly worse than the
Intel PCS dependency already accepted — PCS serves *static collateral* every
validator can cache, whereas a per-proof verdict from a live service can in
principle differ between callers or over time, and two validators disagreeing on
validity is a consensus fork. A subnet whose notion of a valid proof is "what
Google's API said this morning" is not verifying anything.

**Budget it as real work.** ~200 lines of security-critical binary parsing plus
certificate-chain validation, consensus-affecting, and it needs the same pinning
and attack-suite discipline as `dcap-qvl`. It is not a dependency bump.

### I8 — built: the TPM half, and the second trust root it adds

`fugal_subnet/tee/tpm.py`, verified against two real dstack attestations from
two different GCP Confidential VMs (`tests/fixtures/attestation_{A,B}.bin`).
Both real ECDSA P-256 signatures verify; a single flipped bit in the quote
fails; one machine's quote presented under the other's certificate fails.

**This adds Google's CA as a trust root, alongside Intel's.** Stated plainly
because it is a change to the threat model, not an implementation detail: the
subnet now believes a TPM quote because a certificate chains to
`CN=EK/AK CA Root, O=Google LLC`. Intel attests the TD; Google attests that the
machine underneath is a genuine Confidential VM. Neither replaces the other and
a validator must check both — checking one and not the other is a fork.

**The chain is pinned, never fetched.** The AK certificate's AIA extension
points at `http://privateca-content-<uuid>.storage.googleapis.com/.../ca.crt`.
Fetching it per proof is refused on three grounds, in increasing order of
seriousness: it is plain HTTP; it is a live availability dependency for every
validator; and two validators fetching at different moments can get different
answers, which is a consensus fork with no bug behind it — the same objection
that ruled out Google's Attestation Verifier service. The root is vendored at
`fugal_subnet/tee/roots/google_ek_ak_root.der`, hash-pinned in **two** places
that `check_safety_invariants.py` forces to agree (`tpm._ROOT_SHA256` and
`PINNED_TPM_ROOT_SHA256`). A substituted anchor does not fail loudly on its
own — it just starts accepting a different CA's attestations — so it gets the
grader treatment.

**Intermediates rotate, so they are not the anchor.** The observed intermediate
was issued 2026-05-19 and lives at a per-CA-instance URL that cannot be
enumerated in advance; pinning it would reject miners the day Google rotates,
and pinning a per-region set would reject any region not yet vendored. Instead
a proof carries its own intermediates in `BenchmarkProof.tpm_intermediates`
(DER), which `verify_proof` passes through `unwrap_attestation` to
`verify_ak_chain(..., extra_certs=...)`, exactly as TLS does: a supplied
certificate is worthless unless it chains to the pinned root by signature
(`run_tee_attacks`: a rogue CA named as Google's intermediate, and one named as
the root, are both refused). Determinism is preserved because the bytes are in
the proof rather than on the network, and so no validator's verdict depends on
when it asked. The field is **outside** `content_hash`: it is untrusted input
checked against the anchor, so forging with it is impossible, and keeping it
out changed no `report_data`, no `proof_hash` and no existing proof.

**The gap that was here is closed for v2 proofs (2026-11-08).** Outside
`content_hash`, the intermediates were not bound to `proof_hash` or
`report_data`, so a miner could send a valid chain to one validator and junk to
another under one `proof_hash` (I1). Now `content_hash` includes
`tpm_intermediates` **only when non-empty**, so a proof without them keeps its
hash byte for byte (`tests/test_tpm_proof_intermediates.py` pins one), and a
proof with them binds them through `report_data`. The miner half is built:
`tpm.intermediates_for` runs once at startup inside the TD, takes each issuer
from the vendored intermediates when one signed the AK and otherwise fetches it
from the certificate's AIA caIssuers URL, re-verifies the whole chain
(signatures and validity) against the pinned root, and returns `[]` rather than
carry anything that does not chain. The miner attaches the list to **v2 proofs
only**, so a v1 proof from the v2 image is byte-identical for a validator that
has not upgraded yet. Bounded in `from_dict` (at most 4 certificates of 8 KB;
I2); the fetch is bounded to the same 8 KB.

**Issuers are chosen by signature, not by name (2026-11-08).** Google gives
every EK/AK intermediate the same subject (`CN=EK/AK CA Intermediate, OU=Google
Cloud, ...`), one per CA instance. `verify_ak_chain` used to take the first
certificate whose subject matched the leaf's issuer, which is the vendored
us-central1 intermediate, so a leaf from any other CA instance failed its
signature check and was refused **even when its proof carried the right
intermediate**: the proof-carried path could never have worked outside
us-central1. The old rotation test removed the vendored file, which hid it.
`tpm._issuer_of` now tries every same-named candidate in a fixed order (the
root, the vendored files sorted by name, then the proof's own in proof order)
and takes the first that may issue and whose signature verifies, so the
verdict is deterministic (I1) and order-independent in outcome.

**The operator's own check builds the same chain (2026-11-18).** A validator
reads the chain from the proof. The operator has no proof yet when it checks a
new TD (`provision.push`, `provision_td.py --inspect`), and held the TD to the
vendored us-central1 intermediate alone: a TD in any other region was refused
before it could be given its key and head, so it never produced a proof for a
validator to accept (issues 129 and 179). `provision.operator_tpm_chain` now
builds the chain a proof would carry, with `tpm.intermediates_for`, and
`provision.unwrap_td_attestation` holds the TD to the pinned root through it.
Nothing about what a validator accepts changed, and nothing a validator runs
fetches (`tests/test_tpm_other_region.py` reads `verify.py` and
`neurons/validator.py` for it). Three things are particular to the operator's
side:

- The issuer address comes from a certificate that a machine not yet
  identified handed over, and the request is made from the machine that holds
  the wallet. Only Google's CA content addresses are asked
  (`tpm._GOOGLE_CA_ADDRESS`, the whole address matched), and a redirect is
  refused, so the answer to `/provision/attest` cannot aim a request at a local
  file, a metadata service or the operator's network. The rule decides where a
  request may go and nothing else: anyone can publish a CA on Google's CA
  service, and what is believed is still only what chains to the pinned root
  by signature (`run_tee_attacks`: own CA published at a Google CA address;
  issuer address aimed at the operator's machine).
- `--tpm-intermediate FILE` supplies the intermediate and skips the fetch.
  It is untrusted like the proof's own: a file that does not chain changes no
  verdict.
- Inside the TD the miner's fetch keeps an unrestricted host (a host rule
  compiled into the image would stop every miner outside the vendored set the
  day Google moved its CA content, until a new image) and takes http(s) only.
  A miner with no chain asks again before each epoch
  (`neurons.miner._tpm_intermediates_for_epoch`): one failed fetch at boot
  used to mean refused proofs for the life of the process.

**Signature and chain are one check, not two.** Either alone proves nothing: a
signature without a chain accepts a quote the miner signed with their own key
and their own certificate; a chain without a signature accepts a genuine
certificate stapled to somebody else's quote. `verify_tpm_quote` exists so no
caller can do one half and believe it did both. `tests/test_tpm.py` defeats each
half separately and shows neither defeat survives composition.

**Certificate validity is the one time-dependent input**, so it is a parameter
(`at=`) rather than a hidden call to the clock, and two validators evaluating a
certificate across its expiry boundary would disagree. Observed leaves are valid
for 30 years, so the window is wide — but this was not theoretical while writing
it: the fixture's `notBefore` was 56 minutes in the past, and the same test
written an hour earlier would have failed for a reason that has nothing to do
with correctness.

**A proof is not anonymous.** The AK certificate's subject is
`CN=<instance id>, OU=<GCP project>, O=Google Compute Engine, L=<zone>`. Every
miner's project name, instance id and zone are public in their proof. Not a
vulnerability, but miners are told in `MINER_GUIDE.md` rather than discovering
it.

**Wired into `verify_proof`, and the shape is decided by the bytes.** A miner
under dstack sends the whole attestation envelope, not a bare quote.
`unwrap_attestation` reads a u16 little-endian version at offset 0: 4 or 5 is a
bare TDX quote and passes through unchanged, anything else is decoded as a
dstack blob. Which shape arrived is therefore never a configuration question —
two validators configured differently would otherwise disagree about identical
bytes.

**If an envelope carries a TPM quote, it is verified there and then.** Not
optionally, not later: a validator checking only the TDX half accepts proofs
another validator rejects. A genuine TDX quote inside an envelope whose TPM half
fails is rejected whole, and there is a test that does exactly that — flips one
bit inside TPMS_ATTEST, leaves the TDX quote untouched, and requires rejection.
A missing `cryptography` raises rather than returning invalid, for the same
reason a missing `dcap-qvl` does: it is the operator's misconfiguration, and
downgrading it to "this proof is bad" lets a --live validator reject the entire
field while appearing healthy.

### I8 — the TPM half is bound to the TDX half (fixed 2026-11-02)

The section above says a GCP attestation has two halves and a validator must
check both. It checked both *in isolation*: the TPM quote's signature and its
chain to Google's root, and the TDX quote's DCAP chain — and nothing tied the
two together. dstack's agent writes `sha256(tdx_quote)` into
`TPMS_ATTEST.extra_data`, measured equal on both real fixtures, and that field
was parsed and ignored. So fixture A's TDX quote with fixture B's TPM quote
passed `unwrap_attestation`: two genuine signatures from two different
machines, accepted as one attestation. The second trust root proved only that
some Confidential VM's vTPM existed somewhere.

`unwrap_attestation` now requires `extra_data == sha256(tdx_quote)` and
rejects otherwise. Consensus-affecting in the direction every verification
rule is: a validator without it accepts what one with it rejects, so it ships
to all validators together, and no honest dstack blob changes outcome.
`tests/test_tpm.py::test_the_tpm_half_is_bound_to_its_own_tdx_quote` holds the
measured fact; `::test_a_tpm_quote_from_another_machine_cannot_be_stapled_onto_a_tdx_quote`
holds the refusal and was checked to fail against the previous code.

### I8 — TDX quote v5 is read at its own offsets (2026-12-20)

GCP TDX hosts began returning quote format v5 in December 2026 (first seen
2026-12-18 on a running TD; no reboot, so the host's quoting side changed, not
the image). A v5 quote has the v4 header, then a body descriptor (`u16` type,
`u32` size) at `[48:54]`, then the TD report. `parse_quote` refused every
version but 4, so every check of such a TD failed as an unparseable quote, and
`extract_report_data` read `[568:632]` whatever the version.

Both now read a quote through one layout check (`attestation._layout`):

- version 4: the v4 offsets, as before;
- version 5 with body type 2 (TD report 1.0, 584 bytes) or type 3 (TD report
  1.5, 648 bytes): every field at its v4 offset plus 6, so `report_data` at
  `[574:638]`;
- anything else is refused before a field is read: another version, another
  body type (type 1 is an SGX report, not a TD), a size that is not its type's,
  a quote that ends inside the body it declares, a non-TDX `tee_type`;
- in a type-3 body, MRSERVICETD (body `[600:648]`, the service TDs bound to
  this TD) must be all zero. `measurement_id` does not cover it and no approved
  image binds a service TD, so a non-zero value is refused, not ignored.

The v4 constants keep their values. The v5 layout is five new constants
(`_TDX_QUOTE_V5`, `_V5_BODY_DESCRIPTOR`, `_V5_BODY_SIZES`, `_V5_SHIFT`,
`_V5_MRSERVICETD`), registered in the v5 section of the digest (consensus_v5)
and classified NOT_V4: protocol v4 ended at the v5 block (9,585,720) before the
first v5 quote, and every v4-era quote parses as before, so the frozen v4
section does not move. Consensus-affecting in the opposite direction to the rule above: a
validator with it accepts a genuine v5 quote that one without it rejects, so it
ships to all validators together. No v4 quote changes outcome. DCAP verification
(dcap-qvl 0.6.3) already accepted v5; measured on the real quote below.
`tests/test_tdx_quote_v5.py` holds a real v5 quote (a GCP TDX VM, body type 3;
the bare quote and its event log) and checks it against facts that do not come
from the parser: RTMR3 equals the replay of its event log, the compose hash in
that log is the VM's, the measurement is the base measured on that TD at
deploy, and `report_data` is the binding the VM's answer claimed. At v4 offsets
none of them hold.

### I1 — one entry point selects an epoch's questions (protocol v2)

The scored slice and the exploration targets are consensus inputs. A miner and a validator that
compute them differently disagree on every proof, and the failure names `questions_hash`, not
the cause. Both neurons therefore call `fugal_subnet.epoch_plan.scored_slice(version, ...)` and
`exploration_plan(version, ...)` with the epoch's protocol version
(`slicer.protocol_version_for_boundary`), and nothing else selects questions.
- v1 delegates byte for byte to the functions v1 always used (`tests/test_epoch_plan.py` pins it).
- v2 selects by category with unbiased apportionment.
- The model list is an argument, so both sides pass the same versioned list
  (`routing_protocol.models_for_protocol`).
- The round-robin model assignment exists once (`exploration.assign_explore_models`).

### I8 — per-call latency is attested (protocol v2)

The v2 time gate compares a router's per-call time with the anchor's, so the time has to be
a fact the miner cannot choose. `QuestionResult.latency_ms` is the harness's own monotonic
wall time for the call, retries included, written inside the TD and covered by
`content_hash` like every other result field. It follows the `failed` precedent: present
only when set, so a proof without it hashes exactly as before and v1 miners and validators
keep agreeing on every honest proof. `from_dict` keeps the integer exactly as carried and
rejects a bool, float, string or negative value (the #120 lesson: re-typing a number changes
the hash). A validator treats a missing field as "time gate not applied". Enforced by
`tests/test_proof_latency.py`.

### I8 — a proof names the miner it was produced for

`content_hash` covers the epoch, the slice, the head and the runtime — and,
now, the **hotkey**. It is bound into the TDX `report_data`, so the hardware
attests whose proof this is.

**What it was before.** A proof was bound to no miner at all. The attack, which
is now `a_relayed_proof` in the TEE suite:

    A commits weights_hash_A, runs an honest TD, serves head + proof.
    B reads A's head off A's own axon response — it is served inline, publicly.
    B commits weights_hash_A as its own; nothing prevents committing another
      miner's hash.
    B relays A's proof verbatim.
    verify_proof PASSED.

What stopped it was `dedup.find_duplicates` plus seniority (registration
block, then commit block): B's routing vector is identical and B is junior, so
B is disqualified.
That defence is real and still stands as defence in depth — but it is a cosine
threshold and a block ordering, which is a **statistical** answer to a question
with a **cryptographic** one.

**Two moves, two different failures.** Relaying A's proof under B's hotkey fails
the identity check. Rewriting the field to B's hotkey fails `report_data`,
because the quote was signed over the original `content_hash`. Both are in the
attack suite, and the second is the canary: if it ever reports EXPLOITED, the
hotkey has fallen out of `content_hash` and the binding is decorative.

**Enforced in every mode**, like the `report_data` binding and for the same
reason: this is a property of the proof's content, not of the silicon, so a
local testnet catches relay too. Mock mode is the absence of hardware checks,
not a weaker set of rules.

**A missing `expected_hotkey` raises rather than skipping.** Verifying without
it silently restores the property this removes, which is the failure shape this
document exists to catch. Callers that genuinely have no metagraph — attack
fixtures, determinism runs — pass `mock=True`, which is the honest way to say
"not checking hardware".

**The hotkey is public, so binding it costs no confidentiality.** It is on
chain. It reaches the TD over the provisioning channel as `hotkey_ss58`, which
is MAY-CROSS by the channel's own rule. A miner who pushes somebody else's
hotkey produces proofs bound to *that* hotkey, which their own uid cannot use.

**Checked first**, before unwrapping or DCAP: it is the cheapest check that can
reject, it needs no hardware, and a relayed proof should not cost a DCAP
verification to refuse.

### I8 — measured on real hardware: what a live dstack CVM actually reports

Three questions that two sessions failed to settle by reading, answered by one
run on a `c3-standard-8` dstack CVM in GCP us-central1. **Measured**, not
modelled and not read.

**`.status` is `UpToDate`, `advisory_ids` empty**, across three consecutive
`verify()` calls. So a real dstack TDX platform on GCP c3 is up to date, and
none of `OUT_OF_DATE`, `SW_HARDENING_NEEDED` or `CONFIGURATION_NEEDED` arose.

**Whether `verify` raises on `Revoked` is STILL UNANSWERED.** No revoked
platform was observed, so the question did not arise — and an absent observation
is not a null result. Recorded as open rather than quietly closed, because the
temptation after a clean run is to treat "we did not see it" as "it does not
happen".

**`verify` did not raise at all on this path** — three calls, zero exceptions,
every one returning a report. Combined with `verify_dcap` discarding `.status`,
the operational consequence is exact and it is the finding rather than the
timing:

> **An `UpToDate` box and a `REVOKED` box are currently indistinguishable to
> this validator.**

**Timing, GCP us-central1 to Phala** (a validator on a home connection or
another continent will see something else, so the number is labelled with its
network):

    788.39 ms   cold, first call after boot
    687.85 ms
    698.75 ms
    quote generation 252.12 ms, blob 39,467 bytes — measured separately so the
    network cost is isolated

Against the 2.68 ms local verify cost measured elsewhere, **the Phala round trip
is ~99.6% of the cost of verifying a proof.** Serially, 100 miners is roughly
70 seconds of verification per epoch. So collateral-in-proof is a **throughput**
argument as well as a trust-surface one — which neither the fork analysis nor
the local CPU measurement showed on its own.

### I8 — the base measurement is independent of instance shape AND application

`measurement_id` is `sha256(MRTD ‖ RTMR1 ‖ RTMR2)`. Byte-identical across three
real deploys in September 2026:

    12a1f2f56907f80576be553f3d71031ec86f2848877ac05c82db5d8627fc9141

and across two fresh deploys on 2026-11-03:

    f4be9383e31c6cc87707b2b01ace9114ed958435b524425677e63d65065aa427

The two differ because MRTD (and RTMR0) changed between the dates while RTMR1
and RTMR2 did not: GCP rolled the TDX virtual firmware, the image stayed. The
invariant (shape- and application-independent) holds on both dates; what it
does not promise is platform-independence over time, which is why an entry is
published from a live measurement and a firmware roll is a base rotation.

    fixture A   c3-standard-4, nginx/socat test app
    fixture B   c3-standard-4, nginx/socat test app
    rehearsal   c3-standard-8, the real Fugal miner image

Two different instance shapes and two different applications, one value. This
was reasoned when RTMR0 was dropped and explicitly flagged as unverified; it is
now measured, and it confirms the `base_measurement:app_identity` split doing
exactly what it was designed for — the base identifies **what booted**, the app
half identifies **what ran**, and neither leaks into the other.

Consequence for miners: **instance size is a free choice.** It is stated in
MINER_GUIDE as a permission, because a miner who assumes they must match a
reference shape will over-provision for no reason.

### I8 — an approved image must be publicly pullable

An approved-list entry is `<base_measurement>:<app_identity>`, and the app half
is a compose hash. **If the image that hash names cannot be pulled by anyone,
the approved list is an assertion rather than evidence.**

That is the reason, and it outranks the practical one. The practical one is that
dstack has no private registry authentication at all — its only registry feature
sets `registry-mirrors` in `daemon.json`, which is a mirror list, not
credentials, so there is nowhere for a pull secret to live.

The point of computing the app identity off-hardware (`compute_app_identity.py`)
is that **what the subnet accepts is reviewable in a pull request**. A private
image breaks that at the last step: the compose file is reviewable, the hash is
reproducible, and the thing the compose actually runs is opaque. Reviewing the
first two while the third is unavailable is the shape of check this document
exists to reject — one that reports success while examining nothing.

Nothing in a Fugal miner's image is secret. The API key arrives at runtime and
is deliberately excluded from the compose because `/v1/Info` publishes it; the
head is pushed after boot. So publishing costs nothing that is not already
public by design.

### I8 — the app-identity chain, closed against hardware

Every link verified on a real deploy rather than argued, in
`tests/test_tpm.py::test_the_compose_file_bytes_reach_the_signed_register`:

    sha256(app-compose.json RAW BYTES)  ==  the compose-hash event in the log
    each event's digest                 binds its (name, payload), either encoding
    the event log                       replays to RTMR3
    RTMR3                               is inside the Intel-signed quote

`ced4501de5b82ea9...`, from `tests/fixtures/app-compose_A.json` through to
`attestation_A.bin`. The compose file's provenance matters: it is the
`app_compose` string the **guest** returned from `/v1/Info` — the bytes the
guest itself hashed, not a local reconstruction — so the two fixtures are
evidence about each other rather than two copies of one assumption.

This is what makes an approved entry computable off-hardware, and it is the
check that was missing when the compose hash was computed from normalised JSON.
That version produced a hash dstack never extends: it would have rejected every
honest miner while looking correct.

**The second link was missing until 2026-11-05.** `replay_event_log` proved
that the SEQUENCE OF DIGESTS reproduces RTMR3 and then read the `(name,
payload)` pairs beside them as if the two were one thing. They are not: a
miner keeps every genuine digest, rewrites the `compose-hash` payload to an
approved value, and the log still replays to the register the CPU signed —
verified on the real fixtures, where the forged log passed `verify_proof`.
dstack computes each digest from the event's type, name and payload (two
encodings; the GCP fixtures use the first), so the replay now recomputes it
and refuses an event whose digest binds neither.

**Each digest has one reading, and each name one value.** The first encoding
joins type, name and payload with `:`, so a name that holds `:` can absorb
payload bytes: a miner varies its own compose until the hash starts with
`:`, presents the genuine `compose-hash` digest as the name `compose-hash:`,
and a later extend under `compose-hash` becomes the only one, over the same
register. So event names are an allow-list, `[A-Za-z0-9._-]{1,64}` (every
name dstack extends fits; checked on both real logs): no `:`, nothing empty,
nothing non-ASCII, where `json.dumps` and the canonical JSON of the second
encoding would part ways. A name that appears twice is refused too: the
initrd extends each event once before any container runs, and a second one
can only be the application's. `tests/test_tee.py`, `tests/test_dstack_blob.py`
(on the real logs) and four `run_tee_attacks` cases hold it, and
`tests/test_app_identity_chain.py` holds every link of the chain through
`verify_proof` itself, including the log the live validator actually reads
(the one inside the miner's attestation): each check, disabled on its own,
fails that file without the attack suite.

**Do not re-serialise.** Fields are in insertion order, not sorted. dstack's
bytes happen to equal `json.dumps(obj, indent=2)` exactly, and that is asserted
so a change is noticed — but nothing depends on it. Hashing a re-serialisation
instead of the bytes is guessing at their writer again, and that has already
been paid for once.

**`report_data` is right-zero-padded by the guest, not hashed.** Measured: a
5-byte value came back as those bytes followed by 59 zeros, and the guest
neither hashes nor rejects a short value. A 32-byte content hash therefore
appears in the quote as `content_hash || 32 zero bytes`, which is exactly what
`verify_proof` compares against. A different convention here would fail every
live proof on a binding check that looks like tampering rather than a mismatch.

### I8 — the miner's per-instance data channel (decided: the attested push; was an OPEN DECISION)

*Status 2026-11-06:* decided and built. Per-miner data (head, hotkey keyfile,
coldkeypub, API key) crosses an attested, encrypted push from the operator to
the TD (`tee/provision.py`; the entries "the wallet crosses the attested
channel" and "the attested channel was authenticated, not confidential"
below), and nothing per-miner is in the compose. The analysis that led there
is kept as written.

**At the time: unresolved, and it changes what a miner's `app-compose.json`
looks like, so it blocks packaging.** Recorded here rather than decided,
because it is a product question and not a packaging one.

The constraint chain, each link verified in dstack's source rather than inferred:

    encrypted env vars       are decrypted with a key fetched from KMS at boot
    therefore .env           is refused unless key_provider == "kms"
                             (a hard client-side raise, hit in practice)
    key_provider == "kms"    boot-loops against Phala's public KMS
    key_provider == "local"  needs dstack-vmm, which a GCP CVM does not have
    therefore                key_provider == "tpm", and .env is unavailable

So `allowed_envs` — the obvious answer, and one this guide briefly stated as a
requirement before it was falsified — **cannot deliver the key**.

**Putting it in the compose is not the fallback.** `app-compose.json` is
returned in full by the guest agent's `/v1/Info` as the `app_compose` field;
that is how this repo's reference fixture was obtained. A key there is readable
by anyone who reaches the agent and becomes part of an approved entry's
provenance. Unwithdrawable.

Three options, none free, none chosen:

| | Cost |
|---|---|
| **Self-hosted KMS** — dstack-cloud can stand one up (`kms deploy`/`attest`), restoring encrypted env with `key_provider=kms` | Either every miner runs a KMS, or the subnet runs one and miners trust it — a new centralisation, which is the thing dstack was chosen to avoid |
| **Miner fetches its key at runtime** from an endpoint it controls, after boot | Keeps the key out of the measurement entirely, but makes the fetch endpoint miner-controlled input reaching inside the TD — the `FUGAL_OPENROUTER_BASE` problem in a different coat |
| **The subnet supplies the key** | Changes who pays for inference; an economic decision, not a deployment one |

Note the first two converge: a self-hosted KMS *is* an attested key-fetch
endpoint. The real axis is who operates it and who is trusted.

**Nothing should be improvised here.** A miner who invents a fourth answer will
most likely put the key somewhere `/v1/Info` publishes it.

#### The question is bigger than the key, and that makes it easier

An API key is not the only per-miner value a miner needs inside the TD. From
`neurons/miner.py`, the minimum is:

| | |
|---|---|
| the **wallet keyfile** | a secret, and a different one per miner |
| the **head artifact** (`--head-path`) | per miner, and it *changes between epochs* — updating it is the entire competitive activity |
| the **API key** | a secret, per miner |
| netuid, network, port | uniform across miners; these can live in the compose |

Two of those three cannot be in `app-compose.json` for a reason that has nothing
to do with secrecy: **the compose hash must be identical across every honest
miner.** It is the app identity in the approved list. Put anything per-miner in
that file and every miner has a distinct hash, the approved list needs an entry
per miner, and the whole single-approved-application model collapses. The head
settles it on its own — a value that changes every epoch can never live in a
measured file.

So a post-boot channel for per-instance data is **required regardless of how the
key question is answered**. The key is a passenger on a channel that has to
exist anyway. That is the useful reframing: we are not choosing a secret-delivery
mechanism, we are choosing the miner's data channel, and encrypted env was only
ever one candidate for it.

It also means the "miner-controlled input inside the TD" objection is not an
argument against the channel — the channel is unavoidable — but a constraint on
what may travel it. The existing pattern already handles this correctly and
should be extended rather than replaced: the head arrives as untrusted bytes and
is *bound* by an on-chain `weights_hash` committed before the nonce. Untrusted
input that is bound is safe; unbound input is not. Concretely, what may cross:

  - **secrets and per-miner artifacts** — wallet, head, API key. Bound where
    consensus depends on them (the head already is), irrelevant where it does
    not (the wallet and key are the miner's own).
  - **NOT the upstream URL, the pool, the grader, or anything else consensus
    reads.** Those are in the measurement precisely so a miner cannot choose
    them, which is what `runtime_identity(source, pool, grader, upstream)` is
    for. A channel that can carry `FUGAL_OPENROUTER_BASE` hands a miner the
    upstream-substitution exploit that `scripts/stub_upstream.py` demonstrates.

That line — secrets and bound artifacts yes, consensus inputs never — is the
thing to decide and then enforce, and it is narrower than "how do we do KMS".

#### Resolved on hardware: the channel exists, and it is not confidential

Measured on a GCP `c3-standard-4` dstack CVM, not read from documentation.

**`key_provider` is `tpm`.** It boots clean — no KMS contact, no restart loop —
and `tpm-attest` maps both `Platform::Dstack` and `Platform::Gcp` to the dstack
PCR policy, sealing a 32-byte seed into the vTPM so app keys survive a redeploy
and are bound to the measured boot state. `kms` boot-loops against the public
KMS, `local` needs a `dstack-vmm` a confidential VM does not have. It is the
only workable value and also the best one.

**`key-provider` is its own RTMR3 event**, carrying `{"name":...,"id":...}`.
So a validator can require a provider by reading the *authenticated log*,
independently of the compose hash — meaning a provider change does not mint a
new app identity to approve. Verified against both fixtures, which carry
`"none"`. No rule is enforced yet; the field is asserted so that deciding to
require it later is a small change rather than a discovery.

**The compose bytes survive upload unchanged**, diffed local-vs-guest on a real
boot: 807 bytes, identical, `sha256(local) == guest compose_hash`. Nothing
re-serialises on the way in, so `compute_app_identity.py --compose` is
trustworthy in a pull request. Worth moving to dstack's `app_compose_file` mode
regardless, so the property holds by construction rather than by observation.

**`.user-config` is the per-instance channel.** Operator-supplied JSON shipped
on the shared disk, read only when `requirements.launch_token_hash` is set, and
**not part of the compose hash** — exactly the unmeasured per-miner shape the
head requires. The shared-disk file list is fixed (`app-compose.json`,
`.sys-config.json`, `.instance_info`, plus `.encrypted-env` and `.user-config`),
so nothing arbitrary rides along.

**But the shared disk is plain FAT32 and is not encrypted.** It is built
locally, uploaded to GCS and registered as a GCP disk, so anything in
`.user-config` is readable by Google and by anyone with read access to the
miner's project. Against the may-cross list above:

| Payload | Verdict |
|---|---|
| **head artifact** | **Fits.** Not secret, changes every epoch, and already bound by the on-chain `weights_hash` committed before the nonce. This is the payload that made a channel unavoidable, and this is the channel for it. |
| **wallet hotkey** | **No.** Plaintext to Google, and it signs the miner's on-chain identity. |
| **API key** | **No.** Plaintext to Google, and it is the miner's money. |

So the channel is free and solves the hard payload, and **the open question is
now narrowed to secret delivery only** — a self-hosted KMS, or a post-boot fetch
the miner authenticates. Those converge: a self-hosted KMS *is* an attested
key-release endpoint.

`/dstack/persistent` is **not** an ingress path, despite appearances: the guest
LUKS-formats it with a key derived from the app keys, which under `tpm` come
from the TPM-sealed seed. The operator holds no key and cannot pre-populate it.
It is persistence *for* the TD — useful for the embedding cache across restarts,
useless for delivery.

**The ceiling is 50 MB, enforced in the guest.** Written as a number because
"plenty of room" ages badly and "50 MB" does not. `dstack-util`'s `HostShared::copy`
size-checks every host-shared file as it copies it in and bails rather than
truncating:

| File | Limit |
|---|---|
| `app-compose.json` | 50 MB |
| `.user-config` | **50 MB** |
| `.encrypted-env` | 256 KB |
| `.sys-config.json` | 32 KB |
| `.instance_info` | 10 KB |

The 8 MB figure that appeared here first was a floor, not a ceiling, and reading
it as a ceiling was backwards: the shared disk is sized
`max(8 MB, contents + 4 MB)` and grows to fit what is put on it. Against a real
head — `data/rehearsal/head_m1.npz` is 77,234 bytes — that is roughly **679x
headroom**, so a head would have to grow three orders of magnitude before the
channel is threatened. Settled, not pending.

Note `.encrypted-env` caps at 256 KB. That is the real constraint on the KMS
path if it is ever revisited, and it is far tighter than the one that was
worried about here.

**Five unidentified trailing bytes.** Real `TPMT_SIGNATURE` fields carry five
bytes past the structure (`0000010000`). They are not identified and are not
guessed at. Ignoring them is safe because `r` and `s` are read from fixed
offsets at the front, so nothing appended can change what is verified. Recorded
so that nobody later mistakes silence for knowledge.

### I8 — the wallet crosses the attested channel

Found on 2026-09-06 while preparing the first `--live` run against merged
`main`: **a dstack TD had no permitted way to receive its hotkey.** The miner
signs `serve_axon` and the head commitment itself, so the keyfile must be inside
the TD, and every route into a TD had been ruled out in turn — the compose is
public, `.user-config` is plaintext to the cloud provider, and the attested
channel's allow-list carried only the head, the public hotkey address and the
API key. The earlier "TDs" that did register on 552 got their hotkeys by
`gcloud compute scp` onto a stock VM, which dstack forbids. So the design said
"wallet, head, API key may cross" while the code allowed two of the three.

Resolved the way the design already implied: `hotkey_keyfile_b64` and
`coldkeypub_b64` join `ALLOWED_FIELDS`. The keyfile is the same trust class as
the API key — a secret, and only the miner's own; a miner who pushes it to a TD
they have not verified has handed over their own identity and nobody else's.
`coldkeypub` is public and is there only because the SDK's `serve_axon` reads
the coldkey **address** off the wallet, so a hotkey alone does not serve
(measured: `bt.Wallet` with hotkey only signs fine and raises on
`coldkeypub`). The TD writes both under a tmpfs root (`/dev/shm`, 0700/0600)
and opens that as its wallet path; nothing reaches the data volume, so a key
never outlives the attestation that released it.

Checks: `tests/test_provision_schema.py` (the allow-list literal),
`tests/test_provision_transport.py::test_a_pushed_wallet_lands_in_tmpfs_with_private_modes`.
Operator side: `scripts/provision_td.py`, which refuses an encrypted hotkey (a
TD cannot answer a password prompt, and a miner hung on one is indistinguishable
from a healthy unprovisioned miner) and never prints a secret.

### I8 — the attested channel was authenticated, not confidential

Found the same day, hours after the first real pushes, by reading `push()` and
`serve()` side by side while designing an operator log path. The pusher
verified an Intel-signed quote over its nonce and then POSTed the payload — the
head, the **hotkey keyfile**, the **OpenRouter key** — to `http://<td>:8092` in
**plaintext**. A quote authenticates; it does not encrypt anything. Everyone on
the path between the operator and the cloud edge could read both secrets, and
the firewall on the port narrows who may *connect*, not who may *observe*. The
word "attested" had been doing the work "encrypted" was needed for.

**Fix, measured by test.** The quote now covers a key to encrypt to. The
receiver generates an ephemeral X25519 key when it starts and puts
`sha256(pubkey)` in the second 32 bytes of `report_data`, next to the
operator's 32-byte nonce, so the Intel signature says "this TD, on this
measured image, holds this key". The pusher checks exactly that
(`report_data_for`), then seals the payload — X25519 with a fresh operator key,
HKDF-SHA256 salted with the nonce, ChaCha20-Poly1305 with the nonce as
associated data — and sends only the envelope. The TD refuses plaintext,
refuses an envelope whose nonce it never attested, consumes each nonce once
(replay), and reports one error class for every decryption failure so a
rejection leaks nothing. A TD that returns no key is refused by the pusher as
an old receiver that would accept plaintext.

The canary is `test_refuses_a_key_the_hardware_did_not_sign_for`: the quote is
genuine and over our nonce and the TD's real key, but the TD *offers* a
different public key — the shape of a man-in-the-middle substituting their key
after a genuine attestation. If that test ever passes, the seal encrypts to
whoever asks.

**The same secret closes the black-box finding.** The push's session key is
kept on both sides (in memory in the TD, in a 0600 file on the operator's
machine — `provision_td.py --session-file`), and `GET /provision/logs` returns
the miner's recent log lines sealed under it to a caller presenting a bearer
token derived from it. So an approved miner's own operator can read its logs
with `public_logs=false`, and nobody who can merely reach the port learns
anything (`test_logs_are_operator_only_and_encrypted`).

What this does not change: every check *before* the push — nonce, base
measurement, event-log replay, compose hash, instance id — is as it was, and
`ALLOWED_FIELDS` is unchanged (the payload is validated after decryption). It
does change the miner image, so the entry approved for netuid 552 on
2026-09-06 (`cf31a1a4…`) is the last one whose receiver speaks plaintext; the
next image built from `main` requires a new approved entry, as any image
change does.

### I8 — there is no hourly TDX bare metal, so there is no quick fallback

Recorded because the obvious escape hatch from the Google trust root does not
exist in the form everyone assumes. Checked, and both first guesses were wrong:
Equinix Metal was sunset 30 June 2026, and Latitude.sh's confidential compute is
AMD SEV-SNP only, not TDX. Providers that do rent TDX bare metal — OpenMetal,
Hydra Host, OVHcloud — bill **monthly**, and OpenMetal states outright that
there is no per-hour tier. Realistic figure for an Emerald Rapids box:
$500–1500/mo, some of it behind a sales conversation.

Two consequences, and the second is the one that matters:

**Bare metal cannot be spun up to dodge a problem.** It is a migration with lead
time, not an afternoon's work. Anything in the GCP path that turns out to be a
dead end is a real schedule event.

**Therefore the Google trust root is a permanent, named cost, not a temporary
one.** The three properties above — Google's CA as a second trust root, its
intermediate served over plain HTTP, the GCP project and instance named in every
proof — are properties of the design we are committing to, not inconveniences we
are passing through on the way to something else. That is also the argument for
permissionlessness: a subnet whose miners must sign a monthly contract and talk
to a salesperson has no miners.

**The recorded alternative, not proposed and not built.** AMD SEV-SNP bare metal
is roughly a third of the price (~$207/mo observed) and dstack supports SNP on
its stable line, with measurements derivable the same way. That would replace
Intel with AMD as the sole silicon root and remove Google from the chain
entirely. The blocker is ours: `attestation.py` hard-checks
`tee_type == TDX (0x81)` and `parse_quote` rejects anything else, so it is a
porting job rather than a configuration change. Written down so that if the
Google trust root ever becomes a problem, nobody concludes the only alternative
costs $1000/mo and drops the question.

### I8 — why we believe `dcap-qvl==0.6.3` is safe

CVE-2026-22696 (GHSA-796p-j2gh-9m2q, critical): `dcap-qvl` lacked mandatory
Quoting Enclave identity validation, so a verifier could accept quotes from an
unauthorised QE — a direct attack on this invariant. The advisory names <0.3.9
as affected and 0.3.9 as patched, and says nothing about 0.6.x.

**Version ordering is not evidence**, so the source was read rather than
inferred: v0.6.3 carries a `qe_identity` module and calls
`verify_qe_identity_signature` unconditionally in the main verify path with `?`,
so a failure is fatal; it rejects on `mr_signer` and `isv_prod_id` mismatch and
gates the expected QE id to `TD_QE`. The fix is present and mandatory.

Recorded because the next person will ask, and "we pin a version above the
patched one" is a weaker answer than "we read it". A pinned security-critical
verifier that silently misses a fix is a bad failure mode, and pinning is what
makes it possible.

### I8 — why `cryptography` is pinned at 50.0.1, and what pinning cost

The first pin was `46.0.3`, chosen because it was what the resolver produced.
CI rejected it: `pip-audit` found **11 known vulnerabilities** in that version,
with fixes spread across 46.0.5, 46.0.6, 46.0.7, 48.0.1, 49.0.0 and 50.0.0.
Clearing all of them requires >= 50.0.0, so the pin is 50.0.1.

**This is the failure mode the `dcap-qvl` note warns about, caught in the act.**
An exact pin freezes a security-critical dependency at whatever the resolver
happened to pick, and it stays frozen while advisories accumulate behind it.
Pinning is still right — a behaviour change in the TPM verifier is a consensus
change and must arrive deliberately — but it is only safe when something
actively re-checks the pinned version. `pip-audit` in CI is that something, and
it is why the audit step is not optional decoration.

The bump was verified, not assumed: 46 -> 50 is four major versions, and the
verifier does real X.509 chain building and ECDSA verification against real
Google certificates. All TPM, SCALE and dstack-client tests pass under 50.0.1
against the committed fixtures, so the artifacts confirm the API surface we use
is unchanged.

### I8 — the approved entry is a PAIR, not a hash

An approved-list entry is `<base_measurement>:<app_identity>`. (Written
2026-09; since 2026-10-14 a bare `<base_measurement>` is **refused** outside
mock — see "The model upstream is miner-controlled" under Known gaps — and the
app half that is enforced is the sha256 of the frozen `app-compose.json`'s raw
bytes, replayed out of the RTMR3 log. That is the only live app half:
`parse_approved(require_app=True)` accepts exactly 64 hex in each half, and
`verify_proof` checks nothing but a compose hash read from a log that replays
to the quote, so a proof with no log is refused. The sha384 `runtime_identity`
below was a userspace extend the miner's own code performs, so it is evidence
of nothing and is not accepted live; the shape argument is unchanged.)

    base_measurement = sha256(MRTD || RTMR1 || RTMR2)     what booted
    app_identity     = sha384(source || pool || grader || upstream)   what ran

**Kept as two halves rather than one hash, deliberately.** They have different
lifecycles and different approvers: the base rotates when the image or kernel
changes, on the cloud provider's schedule; the app identity rotates when our
code, pool, grader or upstream changes, on ours. Hashing them together would
force one rotation for either event and make "what code is approved"
unreadable. Apart, the app identity is computable off-hardware straight from the
repo — so **what code the subnet accepts is reviewable in a pull request**
instead of requiring someone to hold a quote.

Rotation follows from the shape rather than needing a mechanism of its own:
publish the new value, approve both during the transition window, retire the
old. Each half rotates independently. A bare base remains valid and means "this
image is approved, nothing is required of RTMR3" — which is the honest state on
an unlocked image, where an RTMR3 match proves nothing because an attacker
running modified code simply extends the expected value.

**What locking the image changes is which half is trustworthy, not what the
halves are.** That is why this definition is not dstack-specific: dstack moves
the extend into a measured initrd and adds entries to the log, and the pair
above is unchanged.

**It is an extend, not a set.** The hardware computes
`RTMR = SHA384(RTMR || input)` from 48 zero bytes at boot, so the register never
holds the value written. Confirmed by replay: writing
`sha384(b"fugal-runtime-test")` to a fresh TD produced
`f6fdca9f66372d80685dc6be023d9e6ae25a42334f3b59de24c78da941883a64…`, equal to
`sha384(bytes(48) + input)`.

The consequence is a design constraint for the verifier: **RTMR3 can never be
compared to `runtime_identity()` directly.** A verifier must replay the chain of
extends from zero and check the result equals the quote's RTMR3 — the same
event-log replay dstack requires, now confirmed as a property of the hardware
rather than a dstack convention.

Checks: `tests/test_tee.py::test_runtime_identity_is_register_width_and_deterministic`,
`::test_rtmr3_is_replayed_not_compared`.

**Until then `--live` binds less than it appears to**, and no rotation procedure
changes that: rotating an approved list of measurements that do not cover the
workload rotates a value proving only which OS booted.

Operational consequence for validators: **collateral is fetched from Phala's
PCCS, not from Intel.** This was recorded here as Intel for months and was
wrong. `verify_dcap` calls `get_collateral_and_verify(quote)` with no
`pccs_url`, and `dcap-qvl` 0.6.3 resolves that as:

    url = (pccs_url or "").strip() or PHALA_PCCS_URL   # https://pccs.phala.network

So a `--live` validator needs outbound HTTPS to `pccs.phala.network`, and a
validator firewalled to `api.trustedservices.intel.com` on the strength of the
old sentence would fail every verification while its configuration looked
correct.

**What Phala is and is not.** It is an availability dependency and a privacy
leak: every miner's quote is sent to a third party, and a PCCS outage degrades
verification for every validator at once. It is **not** a correctness trust
root. Collateral is Intel-signed TCB info, QE identity and CRLs, and `verify`
checks those signatures against an Intel root CA compiled into the library
(`IntelSGXRootCA.der`; `verify_with_root_ca` exists to supply a different one).
A malicious mirror cannot forge collateral — it can only withhold it. That
distinction is why this is an operational finding rather than a repeat of the
Google Attestation Verifier decision, which was rejected because a live service
returned a *verdict*. A mirror returns *evidence* we verify ourselves.

**Two related defects in the same function**, found with it. *Status
2026-11-06:* the first is fixed (every collateral fetch runs under a
per-proof allowance and a per-epoch budget, and a timeout records the proof
as `unverifiable`; I6, "a bare timeout trades a visible halt for a silent
fork"). The second is a standing policy, not a fix: every DCAP status is
accepted so that cloud firmware lag does not drop honest miners
(`docs/decisions/OPEN_WORK.md` §4), and whether `dcap-qvl` 0.6.3 raises on `Revoked` is
still unanswered. As found:

  - The `timeout=30` guards only the `ThreadPoolExecutor` branch, which runs
    when an event loop is already running. On the validator's synchronous path
    `loop.is_running()` is False, so `run_until_complete` is used with **no
    timeout at all**. Measured: a stub sleeping 60s blocked `verify_dcap` for
    the full 60s.
  - `verify_dcap` **discards the verdict**. `get_collateral_and_verify` returns
    a `VerifiedReport` with `.status` and `.advisory_ids`; the function logs it
    and returns True for anything that does not raise. So **at minimum,
    out-of-date, configuration-needed and software-hardening-needed platforms
    pass** — those are observable return values that are thrown away.
    **Whether `Revoked` also passes is UNCONFIRMED.** The compiled library
    contains the literal "TCB status is invalid: Revoked", which would mean
    `verify` raises and `verify_dcap` returns False via its except branch — but
    that string cannot be disambiguated from a string table, because Rust
    concatenates adjacent literals and `Revoked` is also an enum name. Pulling
    the other way: `.status` is documented as returning `REVOKED`, and
    `QuotePolicy.allow_status` would be pointless if plain `verify` already
    rejected everything but UpToDate. **Settling it needs a real quote**, not
    more reading. Recorded at the strength the evidence supports rather than the
    strength that makes the better warning.

**How the wrong endpoint got recorded, because the shape recurs.** Nobody
measured Intel. The observation was "no local PCCS is configured and
verification succeeds", and the conclusion drawn was "therefore it goes to
Intel directly". The real explanation was a library default nobody looked for.
An inference was written down as a measurement, and an endpoint appeared in
this document that had never been seen in a packet or a line of source. The
correction came from reading `dcap_qvl/__init__.py`, not from observing traffic.
Fourth instance today of a real observation describing a neighbouring thing.

### I1/I6 — the DCAP verdict is already a function of network luck

The deepest version of the PCCS findings, and the one that decides what the fix
has to be. `verify_dcap` ends:

    except Exception:
        return False

A transient network failure is therefore not "unverifiable", it is **invalid**.
Two validators verifying the *same proof* over *different network luck* reach
*different verdicts*. That is a consensus fork with no bug and no attacker
behind it, and it exists **today**, with no caching and no status enforcement
anywhere. At 256 miners fetching per proof, transient failures are not an edge
case; they are expected.

**So "does caching introduce a consensus hazard?" is the wrong question.** The
verdict is already nondeterministic across validators. Caching, status
enforcement and the time source are not three independent choices — they are
three faces of one requirement:

> **The verification verdict must be a function of the proof, not of the
> validator's network or clock.**

Anything short of that leaves a fork surface. Note that discarding `.status`
currently *hides* this: every non-exception collapses to True, so the only
divergence left is the raise/no-raise boundary. The discard is load-bearing for
determinism by accident, which is why enforcing status without fixing the fetch
would make things worse, not better.

**The fix that satisfies it, and it is the shape this codebase already chose
once.** `dcap-qvl` exposes `verify(quote, collateral, now_secs)` separately from
`get_collateral`, and `QuoteCollateralV3` has `to_json` / `from_json`. So
collateral can travel **with the proof**:

  - the miner fetches collateral once and ships it in the bundle;
  - the validator calls `verify` directly, with **no network in the epoch loop
    at all**;
  - a miner cannot forge it, because collateral is Intel-signed TCB info, QE
    identity and CRLs, checked against the Intel root CA compiled into the
    library. Untrusted carrier, pinned anchor.

That is exactly the decision already taken for Google's AK intermediate
certificates, which rotate at per-CA-instance URLs and therefore travel with the
proof rather than being fetched or pinned. Same problem, same answer, and the
precedent is evidence the pattern fits rather than a coincidence.

It removes the fork, the hang, the availability dependency, the privacy leak and
the throughput cost in one change, because all five are consequences of fetching
inside the epoch.

**The argument for it is NOT "Intel signs it, so the carrier does not matter."**
That is true and insufficient. Collateral includes `root_ca_crl` and `pck_crl`
— **the revocation lists**. So collateral-in-proof hands delivery of the
revocation mechanism to the platform holder, and revocation is the one control
in the entire chain specifically designed to operate *against* them.

The attack, and its exact limit:

  - A miner whose PCK certificate has been revoked ships a **stale but validly
    Intel-signed CRL** from before the revocation. Every signature checks out,
    every chain reaches the pinned root, the quote verifies.
  - **They CAN also supply the certificate chain. Demonstrated, not inferred.**
    An earlier draft of this entry claimed they could not, on the evidence that
    `QuoteCollateralV3` exposes nine Python properties and none is a PCK chain.
    That described the **PyO3 wrapper**, not the Rust struct that `to_json` /
    `from_json` serialise:

        $ strings -a _dcap_qvl.abi3.so | grep -o "struct QuoteCollateralV3 with [0-9]* elements"
        struct QuoteCollateralV3 with 10 elements

    The tenth is `pck_certificate_chain`, and the field-name run in the binary
    places it immediately after `qe_identity_signature`. Confirmed by
    experiment rather than by reading:

        from_json(json | {"pck_certificate_chain": "ATTACKER"})  -> accepted
        ...round-tripped through to_json                          -> "ATTACKER"
        from_json(json | {"totally_made_up_field": "x"})          -> dropped

    Unknown keys are discarded, so a key that **survives** the round trip is a
    real struct field. A miner shipping collateral as JSON therefore supplies
    the PCK certificate chain **and** the CRL — the full chain, not an old
    revocation list alone.

    Supporting evidence pointing the same way: `get_collateral`'s own docstring
    says the returned collateral "has the PCK certificate chain attached, so it
    works for quotes with any supported certification data type (including types
    2 and 3 where the PCK cert isn't embedded in the quote)", and the binary
    contains both "Failed to extract PCK certificates from collateral" and
    "...from quote" — both paths are live.

  - **Still open:** whether `verify` *prefers* the collateral's chain over the
    quote's for certification type 5, which is what a dstack TDX miner produces.
    That decides how bad this is, and it cannot be answered from the stub — it
    needs the Rust source or a live quote.

  - **The sanitiser already exists, and it is the wrapper.** The nine-argument
    Python constructor builds a collateral whose `pck_certificate_chain` is
    `None` (verified). So a validator must **never hand miner JSON to
    `from_json`**; it should parse the JSON itself, take the nine known fields,
    and rebuild through the constructor — discarding anything else, including a
    supplied chain. The field the wrapper hides is exactly the field that must
    be dropped, which makes the wrapper a usable choke point rather than the
    liability it first appeared to be. Any implementation that skips this step
    is the full exploit.

    Demonstrated end to end — hostile JSON in, chain gone, the nine honest
    fields byte-identical:

        via from_json  -> pck_certificate_chain present
        via sanitiser  -> pck_certificate_chain ABSENT, nine fields preserved

    **The encoding is pinned, not guessed.** The constructor is type-strict
    where `from_json` is not: four fields are `bytes` (`root_ca_crl`, `pck_crl`,
    `tcb_info_signature`, `qe_identity_signature`) and five are `str`. Passing
    strings throughout raises `TypeError: Can't extract 'str' to 'Vec'`. In the
    JSON the four are **lowercase hex** — `bytes([0,1,254,255])` serialises as
    `"0001feff"` — so they are rebuilt with `bytes.fromhex`, not base64 and not
    a byte array. Splatting nine JSON values into the constructor does not work,
    which is where a "cheap and unconditional" sanitiser stops being either.

    **A real dstack quote carries its own PCK chain, so stripping the
    collateral's is safe in practice.** Measured on `attestation_A.bin`:
    `cert_chain_pem_bytes` is **3677 bytes** and `ca` is `platform`, i.e. the
    certification data embeds the chain in the quote itself. So forcing the
    quote's chain cannot break a legitimate dstack miner — which is what makes
    the sanitiser viable rather than merely correct. Whether `verify` *prefers*
    a collateral-supplied chain when both are present is still open, but the
    sanitiser is safe either way for the quotes this subnet actually receives.

    **It is the security boundary, so it needs an attack case, not a unit
    test.** `run_miner_attacks` must feed hostile collateral through the real
    path and assert the chain is gone. A test that only checks the honest
    round trip would pass against an implementation that forwards the miner's
    JSON untouched.

**Therefore the freshness bound is not a staleness nuisance with defence in
depth behind it. With collateral-in-proof it is the ENTIRE security of
revocation, single-layered** — and it only holds at all if the supplied
certificate chain is stripped on receipt, per the sanitiser note above. Written at that strength deliberately: stated as
"bound the collateral age", someone later relaxes it for miner convenience;
stated as "this is the only thing standing between the subnet and revoked
hardware", nobody does.

**Freshness is implementable** — `tcb_info` is exposed as a JSON string, so
`issueDate` / `nextUpdate` / `tcbEvaluationDataNumber` parse in pure Python with
no binding change. That question is settled, not open.

**The real argument for the trade** is structural, not performance. Today a PCCS
problem is a **globally correlated validator-side failure**: every validator
hits one host at the same deterministic block, so one outage degrades everyone
simultaneously. Afterwards it is an **uncorrelated per-miner failure**: a miner
who cannot fetch their own collateral fails alone. That is the same philosophy
as I5 — miners bear their own costs — and it, not the saved milliseconds, is
why the trade is good. What is being traded is a **liveness and privacy
dependency for a revocation-freshness dependency**.

**Collateral would be miner-supplied input, and I2 applies.** It reaches a Rust
JSON parser via `from_json` carrying certificate chains and CRLs: size caps
before parse, and cases in `run_miner_attacks`. Note explicitly that collateral
is **not covered by `content_hash` / `report_data`** — it is unattested data
riding inside an attested bundle. Everything else in that bundle is attested, so
the assumption that this is too will be made unless it is written down. (Binding
it into `content_hash` would stop an outside process swapping it after the TD
produced the proof, but would do nothing about staleness, because the TD is the
miner's own.)

**Two things it does NOT remove, and both must be decided with it:**

  - **Stale collateral.** A miner may ship old but validly-signed collateral
    that predates a revocation of their platform. This needs a freshness bound
    checked against `tcb_info`'s issue/next-update fields — and that bound must
    be a **pinned constant every validator shares**, not a local TTL each
    operator tunes, or it reintroduces the divergence it was meant to remove.
  - **`now_secs`, and this is load-bearing rather than tidy-up.** The freshness
    bound is `next_update > now`. With local clocks, collateral near expiry is
    valid for validator A and expired for validator B — so the fork *moves*
    rather than closes. Epoch-block time is what makes the bound consensus-safe
    at all, which means the two land together or the change is net-negative.
    Same reasoning that made certificate validity an explicit `at=` parameter in
    the TPM verifier rather than a hidden call to the clock.

Not built. Recorded because the throughput work will otherwise fix the symptom
that was measured rather than the property that is wrong.

### I4/I6 — no fetch before the free checks pass (fixed 2026-11-02)

The section below says the fetch target is derived from the miner's own
bytes and the fetch is charged to a budget every miner shares. Until
2026-11-02 `verify_proof` ran that fetch FIRST, before the report_data,
nonce, slice, hotkey and advertised-hash comparisons that cost nothing, so a
proof copied from a public source (this repository's own fixtures hold two
real quotes), or last epoch's proof replayed, bought a fetch from every
validator before being refused by ten lines of comparison. Every local
binding now precedes DCAP and the measurement match; a fetch only ever
follows a fresh quote over a fresh content hash that names this miner, this
epoch and this slice. `tests/test_verify_order.py` counts the fetches; four
of its six cases fail against the previous order (the hotkey check was
already first, and a sound proof fetched once either way). The residual (a
quote that parses but carries an unknown FMSPC) is unchanged and still needs
collateral-in-proof.

### I4 — "unverifiable" is a privilege, and the miner picks the fetch target

If a proof can be classified *unverifiable* rather than *invalid*, that outcome
must be unreachable by miner action. Otherwise a miner triggers it deliberately
and becomes **unscoreable at will** — neither rewarded nor punished, immune to
the attack suite, and invisible in the invalid count. That is an I4 problem
(non-interference) wearing an I6 costume.

**Two facts make this harder than picking the right exception, and both were
checked in the library rather than assumed:**

  - **The fetch target is derived from the miner's own bytes.**
    `get_collateral(pccs_url, raw_quote)` parses the quote and extracts the
    FMSPC to build the request. A miner supplying a well-formed quote with an
    unknown FMSPC causes a fetch that fails for a reason that is entirely their
    doing — and at fetch time nothing has verified that FMSPC yet.
  - **dcap-qvl collapses every failure into one exception type.** Its own
    docstring: *"ValueError: If the quote is invalid, the HTTP client can't be
    built, or the PCCS / PCS fetch fails (all Rust-side errors are surfaced as
    ``ValueError`` for consistency with the rest of this module)."* So
    "Failed to find Fmspc" (the miner's bytes) and "Failed to get collateral"
    (the network) are **indistinguishable at the Python boundary**.

**The exception type carries zero information — demonstrated, not inferred.**
With every fetch pointed at a closed local port so nothing left the host,
garbage bytes, a truncated header and a mock quote all produced the identical
`ValueError`. Branching on the type is impossible; branching on the message is
the "never branch on prose" failure the flag exists to prevent.

**But splitting the calls filters more than first stated.** All three of those
failed at **parse**, before any network call — the unreachable URL never
mattered. `parse_quote` is separately exposed, so a parse-first split cleanly
classifies every malformed-bytes case as *invalid*, and those are the cases a
miner reaches by sending rubbish. Confirmed against a **real dstack TDX quote**
as well as against garbage: it parses, `fmspc` is `00806F050000`, `ca` is
`platform`.

**The residual is one case, and its size is unmeasured:** a quote that *parses*
but carries an FMSPC the upstream does not know, producing a fetch-time 404
that is the miner's doing. That stands as **reasoned, not run** — demonstrating
it needs a real upstream, and crafted quotes are not worth sending to a third
party to find out. The binary does carry "Failed to find Fmspc" as a literal
distinct from "Failed to parse quote", so the case is *classifiable in
principle* if the library ever surfaced a code; it is not inherently
indistinguishable, it is merely inaccessible without branching on prose.

So the accurate claim is **not** that item 1 is unimplementable. It is that
item 1 is implementable with a residual hole of unknown size that cannot be
closed through this API.

**The conclusion is unchanged: this is another consequence that only
collateral-in-proof resolves.** With collateral supplied by the miner
there is no fetch, therefore no fetch-failure class, and `unverifiable` narrows
to genuinely local conditions — a missing dependency, which no miner can cause.
The I4 hole closes by construction rather than by classification.

Whatever lands, it needs a `run_miner_attacks` case: hostile proof in, assert
the outcome is **invalid** and never **unverifiable**.

### I1/I6 — a bare timeout trades a visible halt for a silent fork

The obvious fix for the hang is a timeout on the collateral fetch. **It is not
safe on its own**, and the trace is four lines long:

    TimeoutError inside get_collateral_and_verify
      -> verify_dcap's `except Exception: return False`
      -> VerifyResult(False, "DCAP attestation verification failed")
      -> validator: n_invalid += 1; continue

So a timeout converts a network problem into **a false accusation**: the miner
is logged and scored as having failed verification, indistinguishable from a
forged quote. And because it fires per proof, a slow-but-alive PCCS produces a
**partial field** — some proofs verified, some timed out — which is the
divergence case already identified as worse than a total outage. Two validators
with different network luck publish different weights and neither logs anything
unusual.

**"Unverifiable" must therefore be a distinct outcome from "invalid" before any
timeout lands.** That is the prerequisite, not the follow-up.

**But it does not, by itself, close the fork — and this is the part that is easy
to miss.** Whether a fetch succeeds is a per-validator, per-proof network event.
Two validators will hold different sets of verifiable proofs no matter how
honestly each labels them. Distinguishing the outcomes stops the slander; it
does not make the weights agree.

What decides that is the **granularity of the fail-closed**:

| Granularity | Consequence |
|---|---|
| **Per miner** — skip the unverifiable ones | Validator A scores 256, B scores 255. Divergent weight vectors. Smaller and more honest than a false accusation, but still a fork. |
| **Per epoch** — publish nothing unless everything verified | **Refuted: this is the most dangerous of the three, not the safe one.** It was recorded here as "consensus-safe with an abstention cost". That was wrong. I6 says no *miner* behaviour may stop a validator completing an epoch and setting weights — and with the crafted-FMSPC path open, per-epoch abandon hands **every miner a subnet kill switch**, fired simultaneously across all validators because the collection point is a deterministic block. One miner, one malformed FMSPC, no weights anywhere. A threshold hybrid inherits the same property at the price of N+1 registrations. |

**So skip-the-miner is the only I6-compatible answer**, and that is what
`validator.py` already does — `if not result.valid: n_invalid += 1; continue`.
The epoch already completes and weights already get set. What remains is
therefore **accounting, not behaviour**: count unverifiable separately from
invalid, so an outage reads as an outage rather than as mass fraud.

That still does not make the weights agree — **no local handling of a
per-validator network failure can, because the divergence is in the input and
not in the handling.** Error handling cannot repair a nondeterministic input.
Skip-the-miner is the least bad option available locally, not a fix.

So items like the timeout, the `unverifiable` outcome, widening I6 and making
`pccs_url` explicit are **honesty and hygiene improvements, and all of them are
worth doing** — but none restores determinism. The only fix for the fork is to
remove the per-validator network dependency from the verdict entirely, which is
what collateral-in-proof does. Anything short of that is choosing which bad
outcome to prefer.

### I6 — the invariant was wrong, not merely unenforced

I6 read "no **miner** behaviour can stop a validator completing an epoch". The
hang that halted the subnet did not arrive through a miner. It arrived through
a third party, so **no reading of the old invariant was violated** while every
validator in the field blocked simultaneously on a stalled PCCS.

That is worth stating plainly, because the tempting conclusion — "we forgot a
timeout" — is the wrong one and leads to the wrong fix. A timeout on the one
call that happened to be unbounded repairs today. It does nothing about the
next call added inside the epoch loop, and there will be one. What failed was
the **scope of the property**: the invariant named the adversary (a miner)
rather than the requirement (the epoch completes). Anything outside the process
can stall, whether or not it is hostile, and whether or not it is a miner.

So I6 now reads **"no miner behaviour and no external dependency"**, and
`check_external_calls_bounded` enforces it syntactically: every `_run_coro`
call and every blocking network primitive under `fugal_subnet/` and `neurons/`
must pass a `timeout`. The check asserts the argument is *present*, not that
its value is *right* — a wrong budget is a tuning bug, an absent budget is
unbounded, and only the second kind stops the subnet.

**What the timeout actually cost to get right, and why it is recorded here.**
The pre-existing `timeout=30` was not merely inapplicable to the validator's
synchronous path. It was **ineffective on both branches**:

- `run_until_complete` had no bound of its own. Measured: a stub sleeping 60 s
  blocked for the full 60 s.
- `Future.result(timeout=30)` does raise on time, but `with
  ThreadPoolExecutor()` calls `shutdown(wait=True)` on exit, so the
  `TimeoutError` cannot propagate until the hung call finishes anyway.
  Measured: a 2 s bound over a 6 s stall returned at **6.01 s**.

Reading the code found a timeout and stopped there. Only running it showed the
timeout was decorative — the same lesson recorded in the method note of
`docs/decisions/OPEN_WORK.md`, arrived at again by the same route. The fix is
`asyncio.wait_for` **inside** the coroutine, because it *cancels* the work
rather than abandoning the wait: the loop unwinds, the worker thread finishes,
and shutdown has nothing to wait for. One mechanism, both branches.

`tests/test_collateral_timeout.py` therefore asserts the bound in **wall-clock
time**. An assertion that a timeout argument was *passed* passes against the
broken code; only a clock distinguishes a bound that fires from one that is
merely present. Falsified against the pre-fix implementation: the suite takes
120 s and fails, and 5 s and passes after.

**The bound must ABANDON the fetch, not cancel it — and this was found by
crashing the interpreter, not by reading.** The obvious implementation,
`asyncio.wait_for`, bounds the call correctly and then cancels the coroutine.
Cancelling *this* coroutine unwinds a Rust future inside pyo3, whose tokio
worker then touches the interpreter during finalization:

    thread 'tokio-rt-worker' panicked at pyo3/src/interpreter_lifecycle.rs:
    assertion failed: The Python interpreter is not initialized

Measured against a local socket that accepts and never answers: the bound fires
correctly at 2.01 s, the process stays usable, and then exits 134 or 139 — **4
runs in 10**. `neurons/validator.py` contains no `async def`, so it takes that
path for every proof of every epoch. A hang had been traded for an intermittent
crash.

The whole test suite passed throughout, because every case stubbed
`get_collateral` with an `asyncio.sleep`. **A Python coroutine cancels cleanly;
the Rust future does not.** The stub differed from the real thing at exactly
the point under test — the same error as the decorative `timeout=30` those
tests were written to catch, committed while writing them. So
`tests/test_collateral_timeout.py` now runs the real binding in a subprocess
against a stalled socket and asserts the **exit code**, six times, because the
broken version passed six runs in ten.

The fix is a daemon thread with a bounded `join`. On timeout the thread is left
running: the fetch finishes on its own, or the process exits without it.
Nothing is cancelled, so pyo3 is never unwound. Measured 12/12 clean.

**The cost of abandoning is a leaked file descriptor per abandoned fetch**
(measured: 1.02), because the socket outlives the wait. A container on the
common 1024 default would exhaust it within a few epochs against a stalled
PCCS and lose its axon and subtensor sockets — an I6 failure by a different
road. The only way to leak fewer is to dial fewer times, so `CollateralBudget`
carries a circuit breaker: `TEE_COLLATERAL_MAX_TIMEOUTS` (10; see below for why not 3) consecutive
timeouts and this validator stops dialling that endpoint for the rest of the
epoch.

**The threshold is 10, and 3 — the intuitive answer — was measurably wrong.** A
breaker turns a graded failure into an all-or-nothing cliff, so where the cliff
sits decides how far two honest validators *on the same PCCS* diverge.
Simulated over 400 validator-epochs per cell at the real defaults, the p10..p90
spread in proofs verified was 11 with no breaker and 11 at K=10, but **136 at
K=3** once one call in ten stalls: one validator trips at proof ~5 and verifies
100 while its neighbour never trips and verifies 236. The breaker was free when
the endpoint was healthy and maximally divergent exactly when it was degraded,
which is the only case it exists for. K=10 is indistinguishable from no breaker
on divergence and still caps a dead PCCS at 10 abandoned fetches.

The fd cost of the higher threshold is also smaller than the first measurement
suggested: abandoned descriptors **are** reclaimed once the connection dies, by
peer close or by the kernel's retransmit timeout (~15 min, well inside a 3600 s
epoch). The leak is transient, not cumulative across epochs. The original
"exhausts 1024 in four epochs" came from a stall server that held every
connection open forever, which no real PCCS does. Consecutive rather than cumulative — an upstream answering in between is
slow, and slow is what the time budget is for. That bounds the leak at 10 per
epoch instead of one per miner.

**The per-proof bound does not by itself satisfy I6 at field scale**, and that
is worth stating because "the fetch has a timeout now" reads like the problem
is solved. The verify loop is serial over every UID, so a slow-but-alive PCCS
costs N x the per-call bound: 256 proofs at 10 s is 2560 s against an 1800 s
post-collection window. The epoch completes in the sense that the function
returns, and misses its weight-setting window regardless — an I6 failure
wearing the costume of a successful run.

So the bound is **two bounds**. `CollateralBudget`
(`config.TEE_COLLATERAL_EPOCH_BUDGET`, 600 s) caps what the whole phase may
spend, is charged on every exit rather than only on success, and refuses
without dialling once spent. Sized at ~3.4x the measured healthy cost
(256 x 690 ms = 178 s) and a third of the post-collection window.

Two consequences that are not obvious:

- **Verification order became a fairness question.** When the ceiling binds,
  whoever is last in line goes unverified. In UID order that is the same miners
  every epoch. The order is therefore derived from the epoch nonce — identical
  across validators, not miner-influenceable, and it rotates the exposure.
- **A time ceiling biases persistently, not just once.** A count cap would cut
  at the same index on every validator; a time budget cuts where each
  validator's network luck puts it. That difference is not noise — a validator
  on a poor link verifies systematically fewer proofs **every epoch**, so the
  divergence is correlated with infrastructure quality rather than averaging
  out. It is a real cost of choosing time over count, it is accepted because a
  count cap cannot bound time at all (to avoid binding a healthy epoch it must
  exceed the field size, which is the 2560 s overrun being fixed), and only
  collateral-in-proof removes it.
- **A shared ceiling is a shared resource**, so I4 applies to it. A malformed
  quote cannot drain it, because parsing happens before fetching and is judged
  locally; that is now asserted by a test rather than left as a property of the
  code's current shape. The crafted-FMSPC residual still reaches the fetch, but
  buys one fetch per miner per epoch, so exhausting the ceiling also requires
  the upstream to be slow.

  That last clause turned out to rest on a quantity **nobody has measured**:
  how long a PCCS takes to refuse an FMSPC it does not recognise. A fast 404
  (~0.7 s) needs >850 hostile UIDs to drain 600 s and the attack is impossible
  at 256; a stall to the full per-call bound needs ~60, and with the circuit
  breaker as few as three landing consecutively in the permutation would end
  verification for the rest of the field. Registration is at the floor
  (~$0.12/UID).

  So the allowance enforces a **per-proof fair share** —
  `min(per_call, remaining, remaining/proofs_left)` — which bounds what any one
  proof can take from the miners behind it regardless of that timing. The
  design is no longer conditional on an unmeasured fact. Measuring it is still
  worth doing, but it decides tuning now rather than safety.

### I6 — a PCCS hang halts the subnet, and does it invisibly

Two facts recorded separately above are far worse together, so they are stated
here as one:

  - every validator fetches collateral for every proof from **one host**, with
    no caching, and they do it **simultaneously** because the collection point
    is a deterministic block (I6/I9);
  - the `timeout=30` does not apply on the validator's synchronous path, so a
    slow PCCS blocks for as long as the HTTP client allows, per proof, serially.

**The outage is the safe case; the hang is the dangerous one.** That is the
counterintuitive part and it is why this needs writing down:

| Phala state | What happens |
|---|---|
| **Down** — fast connection error | `verify_dcap` catches, returns False, every proof invalid, the epoch is skipped and logged with the `no_valid_proofs` anomaly. Visible, recoverable, no weights set. |
| **Hanging** — accepts and stalls | The validator blocks with no timeout. The epoch never completes. No weights, **no log line, no anomaly** — the code that would record the failure is downstream of the block and never runs. |

So the failure that looks less severe is the one that stops the subnet, and it
stops it silently, on every validator at once.

**I6 as written does not cover this.** It says *"No **miner** behavior can stop
a validator completing an epoch and setting weights"*, and its guard is the TEE
proof timeout — which bounds the miner query, not the collateral fetch. The
hostile miner who hangs an epoch was anticipated and defended; the same hang
arriving through a third-party dependency was not, because the invariant names
miners rather than naming the property. **A liveness invariant scoped to one
source of delay is not a liveness invariant.** Whatever fix lands here should
widen I6 to "no external party" and give the fetch a bound that holds on both
code paths.

### I1/I6 — one collateral fetch per platform per epoch (2026-11-08)

`verify_dcap` fetched collateral once per PROOF. Collateral depends only on
the platform (FMSPC), the PCK issuing CA and the quote type, and both real
deploys share one platform (FMSPC `00806F050000`), so the epoch's
`CollateralBudget` now keeps what it fetched per platform and every later
quote on that platform verifies with no network call. About 256 round trips
become about one: most of the verify time, most of the network-luck
divergence between validators (the verdict on a cached platform no longer
depends on each proof's own fetch), and the per-proof PCCS dependency go
with them. No trust is added: the collateral is Intel-signed and checked on
every use; only successful fetches are kept.

**The trap, found by running it.** `get_collateral` copies the asking
quote's PCK certificate chain into the collateral, and `verify` judges a quote
by the collateral's chain when one is present (a garbage chain fails a
genuine quote; no chain falls back to the quote's own and passes). Shared as
fetched, every miner would be judged by the FIRST miner's PCK certificate:
honest miners on other machines refused, and one miner choosing the chain
the rest are judged by (I4). The chain is dropped before the collateral is
used or kept (`_without_pck_chain`), so each quote is judged by the chain it
carries, which every dstack quote does.

**Stale collateral is an outage, not an accusation.** Measured on recorded
collateral: past its window, `verify` fails every genuine quote ("TCBInfo
expired", "CrlExpired"), and before its issue date too. Those failures read
as every miner's proof being bad at once. When `verify` refuses a quote and
the collateral is outside `collateral_window` (latest issue date of TCB info
and QE identity; earliest next update of those and both CRLs; the PCK CRL
expires first, by minutes), `verify_dcap` raises `CollateralUnavailable`
instead of returning False. The window only ever explains a refusal; it never
refuses what the library accepted.

**Residual, accepted.** An abandoned fetch keeps its thread and socket until
the connection dies. The breaker bounds abandonment per epoch; across epochs
nothing does, so a PCCS that accepts connections and never answers leaks a
few descriptors per epoch. A process-wide cap was built and dropped: once the
PCCS recovered, connections that never close would keep it engaged and the
validator would stop dialling for good, a silent stop, whereas descriptor
exhaustion ends in a crash that the service manager restarts.

`tests/test_dcap_verdict.py` (real library, real fixtures, collateral
recorded from the configured PCCS on 2026-11-09, pinned time, no network):
genuine quotes pass, one changed byte is refused, a signature failure is a
refusal (until then no test saw `verify_dcap` say no: every attack case stubs
it), stale and unreadable collateral are outages, one fetch serves a
platform, and each quote is judged by its own chain.

### I8 — what "attested" actually means

DCAP verification proves a quote is genuine and Intel-signed. It proves the
*hardware* is real. It says nothing about whether the code inside it is the
published code — an attacker who owns a TDX machine produces a perfectly valid
quote while running a modified harness.

For a period this subnet checked `proof.source_hash`, a field the workload
writes about itself, against the approved-image list. That is not an attestation
of anything: the attacker simply writes an approved value. The check now reads
`measurement_id(quote)`, derived from MRTD, RTMR1 and RTMR2 (RTMR0 was dropped later; see above), which the CPU fills in
and the Intel signature covers. RTMR3 is excluded because it is
application-extendable, so including it would make an image identity change
with runtime data and no image could stay on an approved list.

The full chain a proof must satisfy:

```
Intel DCAP signature          -> the quote is genuine, from real TDX hardware
TDATTRIBUTES.DEBUG clear      -> the host could not read or change the TD
measurement_id(quote)         -> the image that ran is the published one
report_data == content_hash   -> the proof body is what that image produced
weights_hash == commitment    -> the head that ran was committed before the nonce
sha256(bundled head)          -> the head shipped is the head attested
result ids == assigned slice  -> those answers are to the questions we asked
exploration == nonce targets  -> the sampling quota was actually performed
per-question costs == total   -> the cost figures are internally consistent
```

The DEBUG line is checked by `attestation.td_is_debug` in `verify_proof`, in
every mode, before any fetch (2026-11-08). Until then it rested on two things
outside the repo: Google offering no debug TDs (every live proof carries
Google's TPM half), and the DCAP library probably refusing them (its binary
carries "Debug mode is enabled"; never observed on a real debug quote).
`tests/test_tee.py::test_verify_proof_refuses_a_debug_td`, and
`tests/test_dstack_blob.py` confirms both real GCP quotes read as non-debug.

Each line was, at some point, absent — and `run_tee_attacks.py` keeps an
executable exploit for each, because every one of them fails *silently*: the
proof verifies, the miner is paid, and nothing in a log says otherwise.

### I4 — the reference frame must not move with the field

The constant-policy frontier needs an estimate of how good each model is,
and that estimate is built from miners' exploration samples. If it tracked the
miner population, every miner would move every other miner's score and the
same head would be worth more in a thin epoch than a busy one.

Three things keep it from doing so. The frame accumulates over *time*, not
over miners, so one epoch's samples are a single decayed contribution to a
long-running estimate. Since 2026-10-14 an epoch contributes one observation
per (question, model) however many miners answered it (I9), so the number of
trials — and with it the frontier's confidence — no longer depends on field
size at all. And every frontier point is valued at the raw sample *mean*
rather than a confidence bound (either direction): a bound's width shrinks as
evidence accumulates, which made the old ceiling a function of sample count
(measured, when sample count tracked field size: 0.14 of score between a
3-miner and a 50-miner field). A thin frame is discounted once, through the
frontier's confidence factor (`FRONTIER_MIN_TRIALS`), which is the same for
every miner in the epoch and so cannot reorder them.

Residual: a small subnet gathers distinct observations no more slowly than a
large one now — exploration slots per epoch are fixed — but a field below a
handful of honest operators per question loses the median's protection (I9).

### I4 — seniority squatting (residual, accepted; v1 only)

Superseded from protocol v2 by first-commit seniority (the v2 copy rule).
Under v1, dedup seniority is `commitments.seniority_key(registration block, commitment
block)`, both read from chain state at the epoch boundary. A squatter who
registered *before* its victim therefore still holds earlier seniority. This is
far weaker than the copy-and-outrank bug it replaced — it requires predicting
the victim well in advance — but it is not zero.

### I1 — commitments and seniority come from the boundary block (fixed 2026-10-14)

Two things the 2026-10-14 diligence review found under "additional findings".
On-chain commitments were read at the chain head, at whatever moment in the
epoch a validator reached that phase, so two validators could see different
commitment sets for the same epoch. And seniority was the earliest commitment
block each validator had ever *seen* for a hotkey, persisted in its own state
file: deterministic for one validator and different for each, so two
validators could disqualify different members of the same dedup cluster. Both
are I1 breaks with no bug behind them.

`get_commitments_with_blocks(subtensor, netuid, block=boundary_block)` pins
the read. Seniority is `seniority_key(registration block, commitment block)`,
the registration block from the metagraph pinned at the collection block and
the commitment block from the pinned read; the per-validator
`first_commit_blocks` map is gone from the state file. Registration comes
first so a retrained author keeps rank over whoever copied its previous head
(`tests/test_seniority.py`, and the original guard in
`tests/test_non_interference.py`).

### I9 — the frame is a vote of operators, not a sum of answers (fixed 2026-10-14)

The 2026-10-14 diligence review rated this critical, and reproduced it with the
repo's own code: every miner answers the same exploration questions, each copy
was added to the frame as a fresh trial, and a failed model call was graded as
a wrong answer. A coalition that dropped its own network during exploration —
which ran as a separate pass after the scored questions, so it was a separate
thing to block — pulled every model's measured accuracy down by exactly its
share of the field. At 10% of miners, 9 of 17 always-one-model policies became
profitable; at a third, 15 of 17.

| colluding share | frontier peak | constant policies paid |
|---|---|---|
| 0% | 0.898 | 0 of 17 |
| 10% | 0.809 | 9 of 17 |
| 20% | 0.719 | 12 of 17 |
| 33% | 0.603 | 15 of 17 |

Four changes, which ship together because they share the sample schema:

1. **A failed call is attested as failed.** `QuestionResult.failed` is set by
   the harness when there is no reply to grade (None from `_call_model`, as
   distinct from "" for a reply with no text): the call did not complete, or
   what the upstream returned carries no `choices`. The second case is an
   error inside a 200 body (`{"error": ...}`), or a body that is not JSON or
   is cut short. The metering proxy retries it within the same attempts and
   wall-clock deadline as a 429/5xx status and relays only a reply that has
   `choices`; an operator status as the body's error code (401, 403, and 402
   other than OpenRouter's temporary in-flight-budget refusal), or an error
   code or type naming a content-policy or moderation refusal, is not
   retried. A reply with `choices` and no text is still a wrong answer.
   Any 200 body that reports tokens used is metered, answered or not, so a
   failed result can carry a cost. `failed` is hash-bound, and is held to
   its meaning by `verify_proof`: a failed result cannot be correct and cannot
   carry a reply. `failed` enters `content_hash` only when True, so a proof
   with no failures hashes as it did before the field existed. Enforced on
   the miner side by `tests/test_proxy_error_bodies.py`.
2. **Failing exploration is not free.** `verify_proof` rejects a proof whose
   exploration failure rate exceeds its scored failure rate by more than
   `EXPLORE_FAIL_MARGIN` (0.34, six of fifteen slots). It is the difference
   that is judged, so an outage that takes both down is a bad epoch and not a
   rejection.
3. **Exploration is interleaved with scored calls** in nonce order, so the
   network sees one stream. This removes the cheap form of the attack; TLS
   record sizes could still in principle single out a request, which is why
   it is 1 and 2 that close it and this is defence in depth.
4. **One sample per (question, model) per epoch**, via
   `reference_frame.aggregate_observations`: failed answers dropped, one vote
   per coldkey (hotkeys under one coldkey are one operator), the median across
   coldkeys. `frame.trials` therefore counts what has been measured — thirty
   identical answers are one observation, which is also what finding 3 (the
   prior's confidence filling on duplicates) needed. Reveals carry `coldkey`
   and `failed` per exploration entry so `rebuild_from_reveals` regroups the
   same way, and `frame_excluded_coldkeys`, the operators the detectors kept
   out of the frame that epoch, so the replay drops the same voters (without
   it a rebuilt validator re-admitted them and valued the frontier from a
   different frame, found 2026-11-05); entries written before those fields
   existed are each their own voter, which is what they were.

**The assumption, stated plainly.** The frame is robust while honest coldkeys
are a majority of those answering each question. Sybils are not a lever — the
coldkey is the unit — and each coldkey costs a registration and a TDX VM that
runs the whole benchmark. Below a majority a coalition cannot move a single
observation; above it the frame is theirs, and the two-sided detector
(finding 4) is what makes that attributable.

Enforced by `tests/test_finding2_frame_manipulation.py`,
`tests/test_proof_failed_flag.py`, the `run_tee_attacks.py` cases "block the
network during exploration only" and "a failed call that is also correct", and
the `frame` stage of `check_determinism.py`, whose synthetic miners share
exploration questions so the aggregation is what is hashed.

### I4 — the detector is two-sided, baseline-free, and enforces for the frame (fixed 2026-10-14)

`implausible_exploration` flagged a miner only when its exploration accuracy
beat the frame's expectation by more than 35 points, compared against the
frame the attack of finding 2 was moving, and changed nothing: a log line and
an anomaly entry. The 2026-10-14 diligence review rated this high. Now:

**Numbers in a proof hash as the miner serialised them (2026-11-03, mainnet
day one).** `content_hash` canonicalises `hash_payload()` with `json.dumps`,
and JSON tells `0` from `0.0`. The harness records a failed call's
`cost_usd` as the integer `0`; the validator's `QuestionResult.from_dict`
coerced every cost to `float`, so for any proof containing a failed call the
validator re-hashed `"cost_usd":0.0` where the miner had hashed
`"cost_usd":0`, and `report_data == content_hash` failed on a genuine quote.
Both seed miners' first mainnet epoch (e00026188, 42 and 39 failed calls,
nearly all `mistral-large-2512` upstream errors) was rejected this way; no
rehearsal had ever produced a proof with a failed call. Fix: `from_dict`
keeps each JSON number as it arrived (int stays int, float stays float) and
rejects bools, strings and non-finite values instead of reinterpreting them.
Rule, stated generally: **the validator must hash the bytes the miner hashed;
any parse that normalises a value changes the hash of some honest proof.**
Enforced by `tests/test_proof_json_number_types.py`. The miner-side
normalisation (record failed costs as `0.0`) is deliberately NOT part of this
change: it alters the image and therefore the approved entry, and belongs to
the next rotation.

1. **Both directions.** `|observed - expected| > margin`, against the frame
   as it stood before the epoch's samples are folded in (the call order in
   `neurons/validator.py`), where `expected` is each model's RAW mean and a
   model counts only once the frame holds 8 trials of it (2026-11-05: judged
   against the prior-pulled posterior from one trial, a cold frame flagged
   every honest miner on some epochs and dropped their samples). A miner
   serving itself gold and a miner dropping its network during exploration
   are the same distance from plausible.
2. **Cross-miner agreement, with no baseline.** `disagreeing_exploration`:
   while exploration is shared, every coldkey asks the same model the same
   question; per (question, model) with at least `EXPLORE_DISAGREE_MIN_VOTERS`
   coldkeys the majority of per-coldkey votes is the consensus, and a miner
   that disagrees with it on more than `EXPLORE_DISAGREE_MAX` of at least
   `EXPLORE_DISAGREE_MIN_SAMPLES` answers is flagged. Nothing the attacker can
   move is the reference here; the threshold is loose because OpenRouter
   serves one model id from several providers.
3. **The consequence is exclusion from the frame, never a score.** A flagged
   operator's observations are passed to `aggregate_observations` as
   `exclude_coldkeys` for that epoch. I4 says a miner's score may not depend
   on other miners; the frame is built from everyone and is the one place that
   is already true of, so keeping a flagged miner's samples out of it protects
   every other miner's reference and moves nobody's score. The flag is in the
   published epoch log as `exploration_excluded_from_frame`.

Enforced by `tests/test_finding4_two_sided_detector.py`.

### I3 — copy-and-tweak (fixed 2026-10-14)

*Protocol v4:* v1 dedup is not run for a v4 epoch (`validator.main`); a near-copy is held by rule C, precedence (the entry "I3 — v4: the seat in three rules" (package S4)).

Any registered hotkey could pull a miner's full head off its axon, because the
stake needed to query defaulted to zero; dedup compared routing decisions at
cosine ≥ 0.99, and a copy that rerouted 3 of 300 questions passed (measured
with `find_duplicates`); weight was proportional to score, so N near-copies
collected close to N shares for one TDX VM each. Diligence 2026-10, finding 5.

1. **Access.** In `--live` the miner's axon admits stake ≥
   `MIN_VALIDATOR_STAKE` (default 50, in the chain's `total_stake` units for
   the UID: alpha plus 0.18 × root TAO, childkey-inherited) and nothing else;
   a validator permit alone was dropped 2026-11-03 because the chain grants one
   to any nonzero stake on a young subnet. From v0.11.0 a permit is required
   as well: only validators read proofs, so stake alone admits no one (the
   "active validator" notion of `axon_allowlist`, less its recent-weights test,
   which a new validator cannot pass before it first queries). It refuses to
   start with the threshold at zero (`neurons/miner.py`, `caller_allowed`).
   Mock stays open.
2. **Parameter clause.** `head_distance.relative_distance`, rows aligned by
   model id; below `DEDUP_PARAM_DISTANCE` (0.2) two heads are one. Measured
   (`docs/decisions/HEAD_EFFICACY.md`, experiment 3): independent heads sit at 0.42+,
   a copy nudged until 15 decisions change sits at 0.10. Renaming rows to
   dodge alignment fails at load, because every model id must be priced.
3. **Epsilon rule.** `dedup.epsilon_disqualified`: a head agreeing with a
   senior one on ≥ `DEDUP_EPSILON_AGREEMENT` (0.95) of decisions must beat
   its composite by `DEDUP_EPSILON` (0.5%) or is disqualified. Independent
   heads agree on at most 92%, so the rule lives only where copies live.

A consequence worth knowing: the shipped trainer is deterministic from a zero
start, so two honest miners training it on the same public data produce one
head and are deduped as one. Independence is data.

Enforced by `tests/test_finding5_near_copy_dedup.py`.

### I1 — every scoring constant is in the digest, and none can be overridden live (fixed 2026-10-14)

Diligence 2026-10, additional finding A2. `config.py` reads its constants from
the environment, and the consensus digest covered five of them. A validator
with `FUGAL_SCORE_QUALITY_FLOOR=0.5` exported scored the field by its own
rules, and the digest two validators compare to explain a divergence said
nothing. Now every `FUGAL_` variable read anywhere under `fugal_subnet/` or
`neurons/` is in exactly one of three lists (`CONSENSUS_ENV_VARS`,
`CONSENSUS_ENV_INPUTS`, `OPERATIONAL_ENV_VARS`;
`check_every_env_constant_classified` fails CI on an unclassified one — until
2026-11-05 it scanned `config.py` alone, and `FUGAL_SKIP_BENCHMARKS`,
`FUGAL_POOL_UNPINNED` and `FUGAL_OPENROUTER_BASE`, read elsewhere, were
consensus-affecting and neither digested nor refused on finney), the
fingerprint carries a `scoring` block with every consensus constant's value
as in effect, an `epoch` block that now also names the pinned pool manifests,
the skip list in effect and whether pool verification is switched off, and a
`code` block (`source_sha256`, the miner's own `source_hash` algorithm, and
the git commit) that is in the reveal but deliberately outside the digest, so
two validators on different commits are a divergence only when a
score-affecting input differs, `consensus_digest` hashes it along
with the routing-protocol identity (which covers the price table), and
`assert_consensus_overrides_allowed` refuses any consensus constant set in the
environment on finney, identified by genesis hash as `--mock` is, in both
neurons, and `FUGAL_ALLOW_ENV_DRIFT` does not lift that. On a test or local
chain the override is allowed with a warning that names it and the digest
(2026-11-03): the netuid-552 warm-up runs `FUGAL_EXPLORE_FRACTION=0.5` on every
neuron, miners' compose included, so the reference frame reaches
`FRONTIER_MIN_TRIALS` in days, and the frame does not depend on the fraction.
Inputs — the epoch length, the approved entries — are set per deployment on
purpose and are recorded, not refused.

### I8 — the validator is live by default, and nothing runs mock on finney (fixed 2026-10-14)

Diligence 2026-10, additional finding A3. `--live/--mock` defaulted to mock
on the validator, so the mode that accepts unattested proofs was the one a
missing flag produced. The validator makes no model calls and spends nothing,
so there was no reason for it to share the miner's mock default; it is live
by default now. Both neurons read the chain's genesis block hash after
connecting and refuse `--mock` when it is finney's
(`config.FINNEY_GENESIS_HASH`, `fingerprint.assert_mock_allowed`); an
unreadable genesis is refused too, since it cannot be shown not to be
mainnet. The miner keeps `--mock` as its default because `--live` spends
real money.

### I7 — the burn UID is read from chain (fixed 2026-10-14)

Diligence 2026-10, additional finding A5. Unassigned weight burned to a
hard-coded UID 0, which is the owner's UID by convention only. The validator
now resolves `get_subnet_owner_hotkey(netuid, block=boundary_block)` each
epoch and maps it through the pinned metagraph (`resolve_burn_uid`);
`compute_weights` takes `burn_uid` as a required keyword. Live refuses to
guess on a failed lookup, because burning to the wrong UID pays someone;
mock falls back to 0 for local chains without an owner query.

### I7 — reveals are published, hash on chain (fixed 2026-10-14)

Diligence 2026-10, additional finding A1. The reveal — ground truth,
exploration observations, routing decisions, scores and weights — is the
subnet's stated product and was written to the validator's local disk and
never left it. `fugal_subnet/reveal_publisher.py` uploads each epoch's
`reveal.json` to a public-read GCS bucket (`FUGAL_REVEAL_BUCKET`) once the
validator is past the weight commit-reveal window (the hold is read from the
subnet's hyperparameters, so a reveal never leaks weights the chain is still
hiding), and commits `reveal:<epoch_id>:<sha256>` on chain with the validator
hotkey. Anyone can fetch the file and check it against the chain. Two
validators' reveals for the same epoch agree on everything except
`environment` (each records its own Python, platform and packages), so their
file hashes differ; `scripts/watch_subnet.py` compares them with `environment`
removed (I1).
A `.published` marker is written only after the upload, so failures are
retried and nothing is marked that was not sent. Operational, not consensus:
an unset bucket skips with a warning. `tests/test_reveal_publisher.py`.
The heads a published reveal names go to the same store by hash ("verified
heads are published by hash", below).

### I1/I6 — an epoch is applied once, or not at all (fixed 2026-11-02)

Found by reading the loop, not by a failure, which is the point of recording
it: the shape was invisible to every test because no test re-entered an epoch.
`update_scores` mutated records in place and the frame was rebound as soon as
it was computed, before the epoch was durable; an exception anywhere between
scoring and `save_state` — a dropped websocket in `set_weights`, a failed
owner-hotkey read, a disk error on the reveal — landed in the outer handler
with the loop-level state already advanced, and the retry of the SAME epoch
applied it again: evidence accumulated twice, misses applied twice, the frame
decayed twice, then persisted. One chain blip at the wrong moment made one
validator's evidence differ from every peer's until it decayed (half-life 200
epochs). Now `update_scores` is copy-on-write and the loop rebinds its durable
names only at the commit point; `tests/test_epoch_atomicity.py` asserts that
structurally against the AST and fails against the previous loop.

The same pass moved the pinned commitments read to the moment the boundary
block is known. It sat after the collection wait and the 120 s query, by
which time the boundary block was ~250 behind the head and a non-archive node
(which keeps ~300) was one slow epoch from refusing it — and the refusal was
swallowed into an empty map, which under `REQUIRE_COMMITMENT` rejected every
proof and marked the epoch processed with no weights while peers that read in
time set theirs. In live a failed read now raises and the epoch is retried.
A validator should still run against an archive endpoint; this removes the
window, not the dependency.

### I6 — a submitted weight vector that the chain will discard (fixed 2026-11-02)

Three parameters decide whether a `set_weights` the SDK reports as
submitted ever reaches Yuma, and none of them is visible in the result. The
chain checks the commit-reveal VERSION at reveal time
(`IncorrectCommitRevealVersion`), not at commit, so a validator committing
with the wrong version logs "Weights set successfully" every epoch while
every reveal is rejected; `WeightsVersionKey` must be at or below the SDK's
`version_key`; and `min_allowed_weights` / `max_weights_limit` bound the
vector. `assert_chain_weight_parameters` reads all of them once at startup,
logs them, and refuses live on the first two. The SDK also returns
`(False, None)` without attempting anything while the rate limit has not
elapsed, which the loop logged as a failure with no reason and then marked the
epoch done; `set_weights_with_retry` names the rate limit when that is the
cause and otherwise retries a transient failure while the epoch has blocks
left. Finney at runtime 486 (2026-11-02): `CommitRevealWeightsVersion` 4, a
fresh subnet's `weights_version` 0, `min_allowed_weights` 1,
`max_weights_limit` 65535. `tests/test_validator_chain_guards.py`.

### I1 — protocol v2 activates at one named boundary (v2 release; not yet active)

v2 changes how the miner share is decided (a champion chosen by a paired
net-value comparison, seats for the last three champions, a new copy rule, a
new miss rule). Old and new rules cannot be mixed within one epoch, or across
validators in one epoch, without splitting weights. So the switch is a single
block, `FUGAL_V2_ACTIVATION_BLOCK`, and three properties hold:

1. **The epoch's boundary block decides, not the validator's current
   block.** `slicer.protocol_version_for_boundary(boundary_block,
   activation_block)` is the only place the version is computed. Every block
   inside an epoch maps to the same boundary, so a retried epoch (I1/I6, "an
   epoch is applied once") and a validator that reaches the epoch late apply
   the same rules as every peer. v2 applies from the activation boundary
   itself.
2. **The activation block is a boundary.** `validate_activation_block`
   refuses, at validator startup and before any chain connection, a block that
   is not a multiple of `blocks_per_epoch`, rather than rounding it: a block
   inside an epoch would give that epoch rules that depend on where a
   validator looked.
3. **It is in the consensus digest.** The value sits in the fingerprint's
   `epoch` block. It is a consensus *input* (`CONSENSUS_ENV_INPUTS`, like the
   epoch length), so it is set per deployment and recorded, not refused, but a
   validator configured to flip at a different block, or never, shows a
   different digest from its first epoch.

Unset means v2 never activates: a validator running the v2 code without the
variable scores every epoch under v1. That is the safe failure for code
deployed ahead of the flip, and the dangerous one after it, so the activation
block is part of the release instructions and the digest is what makes a
missing value visible.

**After the flip, finney refuses the dangerous failures at startup**
(`neurons/validator._check_chain_configuration`, once the chain's genesis
hash is read; live only). Each was a configuration a mainnet validator
actually ran with, healthy by its own log:
- `FUGAL_V2_ACTIVATION_BLOCK` unset, or not finney's flip block
  (`config.FINNEY_V2_ACTIVATION_BLOCK`): every epoch scored by the v1 rules.
- No approved entry for a v2 miner image (`v2_compose_hashes`: the frozen
  composes in the checkout that set the activation block; an approved entry's
  second half is the sha256 of one). Every v2 proof then fails the
  runtime-image check, the seat stays empty and all weight burns.
- No public IPv4 in `FUGAL_VALIDATOR_IP`. Miners admit only the validator
  addresses recorded on chain, so the validator verifies fewer proofs than
  its peers and its seat can differ from theirs.
Other chains and mock keep their warnings: a rehearsal legitimately runs
without some of these. `tests/test_follower_setup.py`.

The v2 scoring constants (`CHAMPION_*`, `PAYOUT_SEAT_SHARES`) are ordinary
consensus constants from the start: in `CONSENSUS_ENV_VARS`, in the
fingerprint's `scoring` block, and refused as live overrides on finney like
every other. They have no effect before the activation block. The promotion
margin, `CHAMPION_MARGIN` (0.2 net-value points at 99% paired-bootstrap
confidence), is the single margin of v2: it replaces the absolute headroom
margin (0.004) an earlier draft used, both for a challenger taking the seat
and for a junior head beating a senior one.

Enforced by `tests/test_v2_activation.py`.

### I4 — shared grades: a cell is a vote of operators (v2 release; from the activation block)

From protocol v2 a challenger is compared with the champion question by
question, and every head is graded from **one shared grade per (question,
model) cell** of the epoch's scored slice
(`fugal_subnet/shared_grades.py`): failed calls dropped, one vote per coldkey
(the mean over its hotkeys), the median across coldkeys. A head's grade on a
question is the grade of the cell it routed to, except that its own failed
call stays a wrong answer: a miner whose call failed did not answer and does
not collect the answer other miners paid for.

**Why.** Two heads that route a question to the same model are asking the
same thing of the same model, so a difference between their own answers there
is the provider answering differently on the second call, not routing.
Measured on mainnet reveals, two independent answers to one cell disagree on
about 8% of cells, and the paired comparison's variance falls to 0.48 of the
unpaired comparison with own answers and to 0.23 with shared cells. That is
the difference between a promotion margin the field can clear and one it
cannot.

**What this costs I4, stated plainly.** A head's grade now depends on other
operators' answers. What they contribute is attested model output graded by
the pinned grader, so it is a measurement of the model on that question, not
a judgement of the head, and it is the same measurement for every head that
routed there. A cell moves only when at least half of its voting coldkeys
answer differently; at exactly half it moves halfway, and a cell answered by
one coldkey is that coldkey's own answer. Hotkeys are not a lever: the
coldkey is the unit, as in the frame (I9). Residual: a cell with few voting
coldkeys is only as robust as those few, so on a thin field a single operator
can move a cell it shares with one other operator halfway. The majority
assumption is the frame's, applied per cell.

**Accepted residual: several voters grade a cell by majority.** The median of
three or more votes is their majority, so a cell several coldkeys answered is
graded at the majority answer and a cell one coldkey answered at its single
answer. Where a model is right more often than wrong on a question, more
voters raise the cell's expected grade (right 80% of the time: 0.80 with one
vote, 0.90 with three, 0.94 with five); where it is more often wrong they
lower it. Measured on mainnet v1 reveals (2026-11-10: 123 epochs, 1,653 cells
with 20 or more independent answers, two answers disagreeing on 7.7% of
cells, the figure above): a three-voter cell is graded +0.39 points above a
one-voter cell on average (95% interval +0.20 to +0.59), a five-voter cell
+0.58 (+0.32 to +0.85). It acts only on the questions two heads route
differently (the top heads differ on a median 24% of questions), so between
typical heads it is worth about 0.1 to 0.15 points of net value, below the
margin, and more the more differently two heads route. Two consequences: an
operator running one routing under several coldkeys gains that much on its
own routes (each coldkey costs a registration, a TDX VM and the epoch's
inference), and a head routing where nobody else does is measured that much
below a route the field shares. With the shipped `paired_test` and constants
and the measured cells, a challenger with no real edge that routes 30% of
questions differently took the seat in 1 of 60 30-epoch runs alone and in 3
of 60 with three or with five coldkeys. A mean across coldkeys does not
depend on the number of voters; it is a consensus change, to be decided on
v2 reveals (v2.1).

**The letter rule reads one letter: a marker, then a letter line, then the
tail (changed 2026-11-10, before the flip; v0.3.1).** `letter_mcq`
(`graders.py`) grades MMLU, MMLU-Pro and SuperGPQA: 573 of the 900 questions
in the first three v2 slices on testnet 552. It tries, in order, and takes the
last match of the first rule that matches:
1. an explicit marker with the letter a capital standing alone: "answer is
   X", "Answer: X", "answer is option X", or a heading ending in "answer"
   with a marked-up letter opening the next line;
2. a line that is only the letter (heading marks, markdown, brackets);
3. a marked-up letter opening the reply, with text after it on the line;
4. the last standalone capital A to J in the final 40 characters.

Until then it was rule 1 without regard to case and without requiring the
letter to stand alone, then rule 4. "the answer is approximately 4.2 eV …
option C" read A, "The answer is clearly (B)" read C, and a reply that put
the letter on its own first line and added working after it was read from
its last 40 characters only. A miner reported it for
`anthropic/claude-fable-5.2` on SuperGPQA (121 of 500 correct answers graded
0). **Measured 2026-11-10** on 1,703 real replies (the 19 v2 models, 50
SuperGPQA + 30 MMLU-Pro + 10 MMLU questions each, through `MeteringProxy` and
`harness._call_model` with each model's pinned reasoning setting):

| | graded correct, old rule | new rule |
|---|---|---|
| All replies (1,703) | 1,321 | 1,363 |
| SuperGPQA (944) | 684 | 713 |
| MMLU-Pro (569) | 476 | 489 |
| MMLU (190) | 161 | 161 |
| claude-fable-5.2, SuperGPQA (50) | 29 | 39 (its stated letter equals gold in 39) |

No reply graded correct by the old rule is graded wrong by the new one. Ten
models gain (fable-5.2 12, mimo-v2.6-flash 7, glm-5.3-flash 6, glm-5.3 5,
minimax-m3.1-flash 4, opus-5.5 2, qwen3.8-27b 2, mimo-v2.6-pro 2, sonnet-5.5
1, haiku-5.5 1); every gain was read by hand and is the model's own stated
letter. The old rule under-measured exactly the models that explain their
answer, so routers trained on it would have avoided them on a quarter of the
slice.

**Why before the flip, and why it is confined.** `grade()` is called only in
the TEE harness, inside the miner image; a validator never grades, it carries
the grader's hash in its epoch commitment and in the consensus digest. So the
change is this file, its pin (`check_safety_invariants.py`, `GRADER_SHA256`)
and a new miner image with new approved entries; no validator scoring code
changes. Done before v2 activates, it costs one image and one notice instead
of a second coordinated flip after it, and no v2 head is trained against the
old readings. v1 epochs are graded by v1 images until the activation block
and are unaffected; a validator on this release shows the new grader hash in
its commitment and digest from the moment it upgrades.

**What it still does not read (accepted):** a reply with no text (37 of the
1,703: reasoning used the whole budget) and "none of the options" grade 0,
correctly; an answer naming two letters reads at most one; a letter given
only inside running text more than 40 characters from the end, with no
marker and no letter line, is not found (none in the sample: the 27 replies
graded 0 that mention the gold letter were read by hand, and each gives a
different final answer or two letters); rule 4 still reads the pronoun in "..., I think" as I (the attack
suite's KNOWN case). Exactly one letter is ever read, so naming several
cannot score, and a reply is attested model output a miner cannot shape.

Enforced by `tests/test_letter_mcq.py` (shapes from the measured replies),
the letter cases of `fugal_subnet/attacks/run_attacks.py`, and the grader pin.

**Determinism.** Every step is order-independent and the published form is
sorted (`cells_for_reveal`); the `shared_grades` stage of
`check_determinism.py` feeds proofs in the opposite order to the frame stage.
From the activation boundary the reveal carries `protocol_version` and
`shared_grades`, so anyone can recompute every head's v2 grades from the
reveal alone; a v1 reveal is byte-for-byte unchanged.

Enforced by `tests/test_shared_grades.py` and the `shared_grades` stage of
`scripts/check_determinism.py`.

### I3 — one champion; taking the seat needs the margin, holding it needs none (v2 release; from the activation block)

*Protocol v4:* none of this entry's v2/v3 rules decides a v4 epoch's seat (the bootstrap test, ghosts and resume, the high-water marks, the accuracy floor, the hard weight, the first-fill ranking): the entry "I3 — v4: the seat in three rules" (package S4). It stays while a v3 epoch can still be rebuilt.

From protocol v2 the miner share is not proportional to score. It goes to a
**champion** (and, from the payout change, to the last three champions), and
the seat changes hands by a paired test (`fugal_subnet/champion.py`):

- **Net value per question** of a challenger over the champion,
  `NV_i = u_i·(g_challenger − g_champion) − (s_challenger − s_champion)/V`,
  in points. g is the shared cell grade (I4, shared grades) and s the policy
  spend from pinned prices and the frame's verbosity, so neither side is a
  miner's self-report. `V = CHAMPION_ACCURACY_VALUE ×` a pinned anchor's
  expected spend per question: `CHAMPION_ANCHOR_MODEL` (Claude Fable 5.1) at
  the reviewed v2 token manifest's mean input and output tokens and the
  pinned v2 prices (`v2_epoch.anchor_spend_per_question`, about $0.0163, so V
  is about $0.49 at m = 30), recorded in the digest as
  `CHAMPION_ANCHOR_SPEND_PER_Q`. One extra correct answer is worth m of the
  anchor's questions, whoever holds the seat.
  **Why pinned.** With the champion's own spend as the anchor, the champion
  set the exchange rate between accuracy and cost: a cheap champion (about
  $0.0004 a question) priced every pricier, more accurate router's spend at
  its own rate, and a router five points more accurate at $0.01 a question
  lost about 80 points of NV to spend and could never take the seat. The rate
  depended on history, and it ran against accuracy first. **What it costs:**
  a router that only spends less, at the champion's accuracy, now gains a
  fraction of a point (saving $0.0015 a question is 0.2 points), so cost
  decides between heads of near-equal accuracy and rarely on its own.
  `u_i = CHAMPION_HARD_WEIGHT` on the hard-reasoning category, fixed by the
  benchmark's category and therefore the same for every head and active from
  the first epoch.
**Why 99% (2026-11-08).** The take test is re-run every epoch, so its false
positives accumulate: at 90%, a challenger with no real edge took the seat in
22-35% of simulated 30-epoch runs, and one of ten sybil heads in 70%. At 99%
those fall to 3-6% and 27%, while a head 2 net-value points better still takes
the seat in every run (simulation: shipped `paired_test`, window 48, 1,500
paired questions, hard weight 2).

- **Take.** A challenger takes the seat only if its point estimate AND the
  one-sided paired-bootstrap lower bound (`CHAMPION_CONFIDENCE`,
  `CHAMPION_BOOTSTRAP_RESAMPLES` resamples within category, both heads'
  answers to a question kept together) exceed `CHAMPION_MARGIN` points, and it
  has at least `CHAMPION_MIN_PAIRED_QUESTIONS` (1,500) paired questions
  against the bar, and passes the accuracy gates: overall accuracy at or above
  a high-water mark,
  and the same on the hard subset once it has
  `CHAMPION_HARD_GATE_MIN_QUESTIONS` questions. The marks are zero until the
  first champion, then that champion's lower bound (Wilson, at
  `WILSON_CONFIDENCE`), then each new champion's. They never fall while a
  champion or its ghost stands; when the last ghost expires with the seat
  empty they reset to zero, so a departed champion's bar cannot keep the
  share burning and the next eligible head can be first. The point
  estimate is part of the rule, not only a shortcut: no bootstrap runs for a
  mean at or below the margin.
  **Accepted residual: the marks are absolute.** The seat is accuracy-first:
  net value decides only among heads at or above the mark, so a head that is
  cheaper but below it does not take the seat at any price (intended). The
  mark is fixed when a champion is seated (about 1.6 points under its
  accuracy for a champion seated on 1,500 questions at 90%) and does not
  follow the field down. If every head's measured accuracy later falls, as
  when a provider changes a model, challengers are measured against the old
  mark: simulated with the shipped `seat_step` and constants, a challenger
  one point more accurate than the champion took the seat in 20 of 20
  60-epoch runs with no drop and in 12 of 20 after a 3-point drop for
  everyone. A mark measured on the paired questions would follow the field;
  it is a consensus change (v2.1).
- **Eligibility.** To hold a seat, or resume one inside its ghost window, a
  head must be live, not be an exact copy, and have window accuracy (shared
  grades over the window) at or above `CHAMPION_MIN_ACCURACY` (0.30). That
  absolute floor replaces v1's frame-based quality floor, because nothing that
  pays in v2 reads the frame; its job is only to keep a broken head out of the
  seat, and the value is unmeasured on the v2 benchmarks. To
  *take* a seat (first or by challenge) it must pass the same floor and also
  have completed burn-in
  since its last reset or miss (E''), so a champion that misses an epoch
  keeps its seat while a head that is not seated re-earns burn-in first.
- **Hold.** A live, eligible champion keeps the seat with no margin, so two
  near-equal heads cannot trade it on noise. An identical head has NV exactly
  0, so copies of the champion never take the seat, and any number of equal
  juniors earn nothing.
- **First.** With no champion and no ghost, the empty seat goes to the
  eligible head (full burn-in, quality floor, not an exact copy) that passes
  the high-water gates and the copy rule with the highest MEASURED net value
  over its current run (`champion.solo_value`: the seat test's integer NV
  units against an empty baseline, compared as an exact fraction, I1). An
  exact tie, which in practice only a copy produces, goes to the earlier REAL
  first-commit block, then to seniority. Until 2026-11-09 it went to the most
  senior such head, and since every pre-flip commit ties at the floor the
  first seat was a salted draw: N coldkeys bought N tickets and a junk head
  above the floor could win (v2 attack review). Until any
  head is eligible the champion share burns, as in v1. **Pre-flip commits
  tie.** Every first commit at or before the activation block is ranked at
  the activation block, and the tie is broken by sha256 over the activation
  boundary's block hash, the head and its owner (`copy_rule.seniority`,
  `floor_block`/`salt`; published per epoch as the reveal's `v2_seniority`).
  So the first seat among heads committed before the flip is decided by that
  tie-break, not by who committed earliest: committing days ahead buys
  nothing, and the order cannot be ground in advance, because the salt does
  not exist until the activation block and every pre-flip commitment is
  fixed by then. Commits after the flip keep their real block. Any better
  head still displaces the first champion by the margin.
- **Ghost.** A champion that stops being live or eligible leaves a ghost bar
  for `CHAMPION_GHOST_OFF` epochs (missed) or `CHAMPION_GHOST_RETIRE` (its
  owner serves a different head; `CHAMPION_GHOST_RETIRE_CONFIRM` from the
  confirmation activation block, next entry). While it stands, a challenger must beat the
  ghost by the margin, the seat is otherwise empty and its share burns, and a
  champion that only missed resumes its seat if it returns inside the window.
  A missed ghost whose owner then commits a different head is upgraded to the
  retire window, counted from when it first stood, and no longer resumes.
  The windows are as short as the copy rule allows, because an empty seat
  burns.
  **Accepted residual: a champion kept offline.** Absent beyond its ghost,
  a champion loses the seat to the best other head, and a re-serialised copy
  of it (new hash, same routing: its routing is published every epoch, so a
  behavioural copy needs no access to its bytes) that ties it keeps the seat,
  because the original can never beat a tie by the margin; the original is
  paid seat 2. An attacker therefore needs a copy AND to keep the champion's
  axon offline for more than `CHAMPION_GHOST_OFF` epochs (about 3.6 h)
  without a break. The defence is operational, not a seat rule: only
  validators need to reach a miner, each validator records its egress IP on
  chain at startup (`FUGAL_VALIDATOR_IP`, `axon_allowlist.publish_validator_ip`:
  a serve_axon with nothing listening; a validator needs no inbound traffic),
  and `scripts/axon_firewall.py` keeps a GCP firewall rule that admits only
  the active validators' IPs (permit, stake at or above
  `MIN_VALIDATOR_STAKE`, weights in the last three epochs: stake alone is not
  a validator, under dTAO an earning miner holds stake too) (MINER_GUIDE,
  "Protect your axon"). It refuses to apply while any
  active validator has not published one: a miner that one validator cannot
  reach looks offline to that validator alone, and validators would disagree. Why not a seat rule: unlike subnets
  whose validators evaluate a stored model, a Fugal head runs inside the
  miner's TD and is scored only while it serves, so "offline because
  knocked" and "offline by choice" look the same. Every rule that kept an
  absent champion's claim (four designs, eight independent review rounds,
  2026-11-09) either let a rarely-present champion block better heads, let
  copies game the claim, or split validators; a claim limited to heads that
  route like the absent champion is the candidate for a later release.
  `tests/test_v2_attacks.py` (A3).

**What I3 no longer guarantees, stated plainly.** v1's frontier made every
constant policy score zero. v2 has no constant-policy reference: a head that
does not read the question (always one model) can be the first champion, and
holds the seat until a router beats it by the margin on the same questions.
That is accepted. Every later promotion is a paired, margin-sized gain in net
value over the head it replaces, so the subnet still pays only for routing
that measurably beats what is seated, and a constant-policy champion is the
easiest seat there is to take. What still holds: no head raises its standing
except by beating the champion, and extra registrations do not buy seats.

**Accepted residual: withholding.** The comparison pairs only epochs in
which both heads were scored, and an operator sees its own grades before it
serves. A champion can therefore withhold an epoch it did badly on, and that
epoch never enters any challenger's comparison. It is accepted because it is
bounded and expensive: every withheld epoch empties the seat for that epoch,
so the champion forgoes its whole seat share. Measured (v2 attack review,
2026-11-09; `tests/test_v2_attacks.py`): with a champion that knows each
epoch's paired NV, withholding out-earned honest play against a challenger
up to about 2.5x the margin better (0.30 points: 2.3x the earnings, the take
delayed from epoch 15 to 85; 0.53 points: 1.1x) and gained nothing from about
0.6 points up. Counting a champion's missed
epoch as wrong answers in the pairing was considered and rejected: axons are
public addresses, so knocking the champion offline for one collection would
then be cheaper than building a better router.

**Accepted residual: serving the luckiest of several runs (best-of-N).**
A proof binds the hotkey, the epoch's nonce and the head, but nothing makes
it the only run: an operator can run N TDs on one hotkey, each producing a
valid proof, and serve the one that scored best. Unlike withholding it never
misses an epoch, so the miss rule does not price it; it helps a challenger
take the seat and a champion keep it, and different proofs to different
validators split them (one lost proof's worth each, which verify-and-resync
now heals). Measured with the shipped `paired_test` and constants for a
challenger with no real edge, grading each run on its own answers (Fable
review 2026-11-09, item 3): one run 0%, two 6%, three 16%, five 28%, ten 50%
of 30-epoch runs took the seat. That is an upper bound: a head is graded on
the shared cell, the coldkey median (I4), so a lucky run moves a grade only
where few other coldkeys answer the same (question, model). It costs N times
the inference. Closing it needs "one run per epoch": the TD's identity
committed with the head and a measured harness that refuses a second run of
an epoch, a v2.1 image and consensus change.

**The challenger is measured on its current run.** A challenger's paired
epochs are only its current unbroken run of served epochs (back from the
newest epoch to the first one it missed, and from its first commit). An
unseated head is not paid, so sitting out a bad epoch would otherwise be free:
it could withhold its bad epochs and then serve a burn-in's worth in a row,
and be compared on epochs it chose. A miss restarts both its burn-in (E'')
and its pairing, and its take gates read the same run. The champion's side is
every window epoch it was scored in (its withholding is the accepted residual
above). An epoch with no proofs at all is not in the window and breaks no run.

**The window.** The comparison reads the last `CHAMPION_WINDOW_EPOCHS`
epochs by calendar, only epochs in which both heads were scored, and for the
challenger only its current run. Per epoch the window holds what is
common to every head (slice, categories, hard flags, every cell's grade and
spend) and per head only its routing and its failed calls, so it is bounded
and reconstructable from the published reveals.

**The bar is never the field.** What a challenger must beat is the champion
or its ghost and, under the copy rule (next entry), the senior seat holders.
No junior head's presence moves it (I4).

**Determinism (I1).** Each NV_i is computed elementwise and quantised to an
integer number of `NV_UNITS_PER_POINT` units, so every sum is exact on any
CPU; V is a `math.fsum` mean. The resampling stream is numpy's PCG64 seeded
from sha256(epoch id, bar, challenger). (`Generator.integers` is stable within
a numpy version, not across them; numpy's version is in the consensus digest
every reveal carries, so a validator on another version shows it at once.) The lower bound is an order statistic
of integer sums (the k-th smallest, k = round((1 − confidence) × resamples),
0-based: 20 of 2,000 at 99%), and the margin comparison is done in the same
integer units. Per-question NV is clipped to ±`UNIT_CLIP` before it becomes an
integer, so no sum can overflow, and a NaN is refused. Former champions kept
in the seat state are bounded (`HISTORY_KEEP`). Candidates are visited in
seniority order and ties go to the most senior, so
the decision does not depend on the order proofs arrived.

**Superseded margin.** An earlier draft used an absolute headroom margin
(0.004) for both taking the seat and beating a senior head. v2 has one
margin, `CHAMPION_MARGIN`, in NV points.

**Not yet enforced.** The per-call time gate (`CHAMPION_TIME_GATE_FACTOR`)
needs a hash-bound per-call latency in the proof. Until proofs carry it the
gate is not applied, and the published policy says so.

Enforced by `tests/test_champion.py`.

### I3 — a take is confirmed on fresh questions (from the confirmation activation block)

*Protocol v4:* there is no confirmation phase, pending record or open period in a v4 epoch: the bound is valid at every look (the entry "I3 — v4: the seat in three rules" (package S4); I1/I3 "v4: one bound").

**The property.** Registering more heads must not buy more chances at the
seat. The take test above is re-run every epoch for every challenger, so its
false positives add up over epochs and over challengers: k heads with no real
edge over the champion pass it by luck about k times as often as one does
(the best-of-N figures above: one of ten heads with no edge took the seat in
27% of 30-epoch runs at 99%). A pass is therefore a *selection*, and a
selection is only evidence on data it did not see.

**The rule** (`champion.seat_step`, `Pending`, `_live_pending`). From the
first epoch whose boundary is at or after the confirmation activation block:

- **Pass.** A challenger that passes every condition of a take against a
  settled champion does not take the seat. The epoch is recorded: a *pending*
  record (head, epoch of the pass, the champion it passed against) in the
  seat state. The champion holds the seat and is paid.
- **Confirm.** At a later epoch the challenger takes the seat when it again
  passes every condition of a take on its whole run, AND passes the same
  paired test (the same margin, confidence and resample count; a resampling
  stream of its own, seeded with the epoch id suffixed `:confirm`) on the
  questions of epochs AFTER the recorded one only, with at least
  `CHAMPION_CONFIRM_QUESTIONS` (1,500) of them. Those questions were drawn
  after the pass, so the selection never saw them. There is still one margin.
- **A record stands** while the champion it passed against holds the seat (or
  is a ghost that has only missed), its head is verified every epoch since
  the pass (the comparison reads the current run only, so a miss leaves
  nothing fresh to confirm on), and the epoch of the pass is still inside the
  comparison window. Once the pass has left the window every question in the
  window would count as fresh, and the second test would be the first one
  over again; the head is recorded anew the next time it passes. A new
  champion clears every record: each was a pass against the previous holder.
- **A seat filled from empty is open first.** The first fill, and a take over
  a retired ghost, beat nobody: the first fill is the best of several noisy
  measurements. Such a seat is settled from epoch fill +
  `CHAMPION_CONFIRM_OPEN_EPOCHS` (5) (`SeatState.confirm_from`); in the four
  epochs between the fill and then, it can be taken by the plain test,
  exactly as before this rule, and a head that takes it that way gets the
  same open period from its own epoch. A champion that was itself
  confirmed is settled at once. Without the open period the rule would also
  protect a lucky first fill.
- **A champion that only missed is still confirmed against.** While its ghost
  stands as "missed" the bar is the same as when it is live, so a short
  outage does not reopen a settled seat to one lucky pass. A **retired**
  ghost answers no new questions, so nothing fresh can be paired with it: it
  is beaten by the plain test.

**What it buys, measured**
(`scripts/experiments/experiment_seat_confirmation.py`: the shipped
`seat_step` and `paired_test` with the shipped constants, except 400
bootstrap resamples; window 48; per-question spread matched to mainnet pairs;
60 epochs against a settled champion). Share of runs in which a challenger
with NO edge took the seat, before and with the rule: ten near-copies, 8.3%
and 0 of 120 runs; ten independently trained heads, 17.5% and 0 of 120; thirty
near-copies, 22.5% and 2.5% (1 of 40).

**What it costs, measured** (the same script, 120 runs each). A challenger
with a real edge still takes the seat, in about twice the epochs (every run
inside 150 epochs at +0.85 and above; 94% at +0.5): +1.5 points over a near-copy champion, epoch
5 becomes 10; +0.85, median 8 becomes 18; +0.5, median 31 becomes 57 (94% of
runs inside 150 epochs); an independently trained head +2 points better, 5
becomes 11. On the mainnet reveals e00026349 to e00026384, the one take in
them (+0.83 points at its pass) measured +1.06 on its first 1,500 fresh
questions and confirms at 2,400 (eight epochs after the pass).

**What it does not do.** It does not tell copies from originals, and it does
not look at who owns a head: it is the same for everybody. Among heads of
truly equal value, which one fills an EMPTY seat is still the best of their
measurements. And the withholding and best-of-N residuals above apply to the
fresh questions as they do to the run.

**The retired ghost's window is shorter from the same block:**
`CHAMPION_GHOST_RETIRE_CONFIRM` (8) epochs instead of `CHAMPION_GHOST_RETIRE`
(24). A retired head answers nothing, so a head committed after it retired
can never be paired with it, and for the whole window the seat can go only to
a head that already overlapped it; otherwise the miner share burns, for up to
about 29 hours at 24 epochs. What the window is for is giving the owner's
replacement head time to finish burn-in (five epochs) and compete for the
empty seat on equal terms with copies of the retired one; eight epochs is
that plus slack for one early miss. A ghost created before the block keeps
the expiry it was given.

**Activation.** `config.confirm_activation_block(genesis)`: finney's block is
compiled into the release (`FINNEY_CONFIRM_ACTIVATION_BLOCK`; `None` until the
protocol v3 release sets it with the v3 and odds seat blocks: 9,527,760 in v0.5.0), and `FUGAL_CONFIRM_ACTIVATION_BLOCK` set to anything
else on finney is refused at startup. Other chains read the variable. The
v2 flip relied on every operator setting a variable, and a validator that had
not set it ran the old rules with nothing in its log to say so. Which rule
set an epoch uses is decided by its boundary block, as for v2
(`v2_epoch.seat_params_from_config`). Both the compiled block and the
variable are in the consensus digest (`epoch.confirm_activation_block`), with
the three constants (`scoring`).

**Determinism and rebuild (I1).** The pending records and `confirm_from` are
part of the seat, so they are published in every reveal's `v2_state.seat`,
are in the consensus view two validators are compared on (`v2_sync`), and are
restored by a rebuild or a re-anchor; a validator rebuilt while a challenger
waits confirms it at the same epoch as one that never stopped. They are
published only when there are any, so before the block the seat is
byte-identical to the one before this rule. Records are kept sorted by head
hash, and a published seat is validated and bounded when read
(`v2_epoch.seat_from_dict`).

Enforced by `tests/test_seat_confirmation.py` and the `seat_confirmation`
stage of `scripts/check_determinism.py`.

### I3 — seats, not shares: the v2 payout (v2 release; from the activation block)

*Protocol v4:* the shares are the same 85 / 10 / 5; a seat pays while its head is live (verified; the holder with its scored answers), R does not beat it and the memorisation verdict does not refuse it; no ghost keeps seat 1, there is no weight ramp, and `MAX_WEIGHT_DELTA` is not applied to a v4 vector (the entry "I3 — v4: the seat in three rules" (package S4)).

From protocol v2 the miner share is split across **seats** held by the last three champions
(`fugal_subnet/payout.py`, `PAYOUT_SEAT_SHARES` 0.85 / 0.10 / 0.05: current,
previous, the one before), never across the field.

- **A seat pays only while its head is live and eligible** this epoch
  (verified, window accuracy at or above `CHAMPION_MIN_ACCURACY`, not an exact
  copy: the hold rule, so burn-in is not required and a champion that resumes
  after a miss is paid at once). An unpaid seat's
  share goes to the current champion; with no current champion it burns,
  along with the champion's own share. A seat no champion has filled yet is
  an empty seat and pays the champion.
- **Seats are paid to the UID serving the seat's head.** An owner (the
  coldkey that first committed the head; the copy rule) keeps every seat its
  heads hold. One operator holds several seats only by having won each in
  turn, so registering more hotkeys buys nothing: under proportional pay an
  operator with eight passing heads took eight shares, and under seats it
  takes at most the seats it has won.
- **The burn UID is never a paid seat.** Its share goes to the champion.
- **A ghost keeps seat 1.** While the champion is gone but its ghost bar
  stands, seat 1 is the ghost's: its share burns, and seats 2 and 3 keep
  paying the two champions before it. The seats do not shift down for the
  ghost window (`v2_epoch.run_v2_epoch`,
  `test_a_ghost_keeps_seat_one_and_the_other_seats_do_not_shift`).
- The weight-change cap (`MAX_WEIGHT_DELTA`) still applies to the vector
  afterwards, as in v1, so a change of champion takes several epochs to
  complete.

`validate_seat_shares` refuses a split that does not sum to one, has a
negative share, or pays a later seat more than an earlier one.

Enforced by `tests/test_payout.py`.

### I3 — the v2 miss rule (E'') (v2 release; from the activation block)

*Protocol v4:* there is no burn-in counter and no miss rule in a v4 epoch: odds are computed for every epoch after a head's commit whether or not it served, and rule B reads the head's answered run (the entry "I3 — v4: the seat in three rules" (package S4)). The reveal carries no `burn_in`.

v1's miss rule (`apply_miss`) is replaced from protocol v2: it recovers too
slowly from an honest outage. A miss cannot be free either: an operator sees
its own grades before it serves and could withhold a bad epoch. From protocol v2 (`update_scores(...,
protocol_version=2)`):

- **Before burn-in is complete** (`Evidence.burn_in_progress` <
  `V2_BURN_IN_QUESTIONS`, 1,500, counted in scored questions since the last reset or
  miss, undecayed), a miss **resets the evidence fully**
  (`evidence.apply_miss_v2`). A young head cannot shape its record by
  withholding, because withholding restarts it.
- **After burn-in**, a miss **decays the evidence with no phantom zeros** and
  **restarts the burn-in counter**. The record survives an honest outage, and
  the head must re-earn burn-in before it can take a seat. A seated champion
  keeps its seat (holding needs no burn-in; I3, the champion rule).
- **Migration.** `Evidence.burn_in_n` is new; a record written before it reads
  `-1` and counts as its `n_total`, so at the flip every head keeps the
  burn-in its evidence already shows. A state file without the field loads.
  Before the flip, a validator running this code writes `burn_in_n: -1.0` into
  its local state file for every record (v1 accumulation never sets it). That
  is local state only: it is in no reveal, no hash and no score, and it reads
  as "not yet counted".

Simulated over 400 runs of 300 epochs: withholding below-mean epochs earns
3.07 against honest play's 3.19 under E'', where plain decay without the reset
let a young head out-earn honest play by 6.3%. An isolated honest outage costs
about 4.5 epochs. v1 epochs keep `apply_miss` unchanged.

Enforced by `tests/test_miss_rule_v2.py`.

### I3/I4 — v2 pays from the paired rule alone; the frame is informational (v2 release; from the activation block)

From the activation boundary the validator runs one v2 epoch
(`fugal_subnet/v2_epoch.run_v2_epoch`) after verification: shared cells,
the comparison window, the seat (`champion.seat_step`) and the seat payout
(`payout.seat_weights`). Three rules keep it independent of the reference
frame, which in v2 has no paid bootstrap and fills at roughly 0.8 trials per
model per epoch:

1. **Nothing burns for frame confidence.** v2 passes `paid_fraction = 1`.
   Under v1 the unconfident share of a cold frame burns; with an empty v2
   frame that would burn most of the miner share for about a month. v2 burns
   only when the seat is empty.
2. **Eligibility does not read the frame, nor v1 dedup.** v1's quality floor (a
   fraction of the frontier's maximum accuracy) is replaced by
   `CHAMPION_MIN_ACCURACY` on window shared-grade accuracy, and v1's dedup
   clauses (routing similarity, parameter distance, the epsilon clause) do not
   decide v2 eligibility. In v2 a copy is decided by the copy rule
   (`copy_rule.py`): an exact hash owned by another coldkey, or a junior head
   that fails the margin against a senior seat holder.
3. **Spend is measured, not modelled (I4).** A head's spend on a question is
   the pool's prompt tokens plus the cell's coldkey-median attested completion
   tokens (`shared_grades.shared_cell_tokens`), at the pinned prices, not
   the frame's per-model verbosity. Tokens are aggregated exactly like
   grades: failed calls dropped, one vote per coldkey, the median across
   coldkeys, so a coalition below half of a cell's voting coldkeys cannot
   move its spend either. A failed call is graded 0 and costs 0.
   **Accepted residual: thin cells.** The cells that decide a paired test are
   the ones where the two heads route differently, and those are thin by
   construction: often the only other voter is one head. A coalition of as
   many coldkeys as a cell's honest voters moves it halfway, one more flips
   it (`tests/test_v2_attacks.py`, A1). The lever is weaker than the test's
   upper bound: grades and tokens are attested model output a voter can only
   bias (through provider choice on its own account), not choose. Using a
   head's own answer when a cell has fewer than K other coldkeys is the
   candidate fix for a later release.
   **Accepted residual: the miner's account chooses the provider.** Measured
   2026-11-09 (Fable review item 7, a few metered calls): one model is served
   by many providers at different precisions (qwen3.8-27b 24, from 4-bit to
   16-bit; deepseek-v4.1-flash 37), identical harness requests were answered
   by different providers, and OpenRouter applies the ACCOUNT's default sort
   and allowed/ignored provider lists to every request. The harness pins
   model, URL and token budget, not the provider, and does not record which
   one answered. So an operator can steer its own calls to the best or the
   cheapest precision. It moves only that operator's vote in a cell (the
   coldkey median), never the price (pinned) and never the model. The fix,
   for v2.1: a pinned provider per model in the request (`provider.order`,
   `allow_fallbacks: false`), so an account setting can only make that
   operator's own calls fail, and the answering provider recorded in the
   proof; it needs an availability decision per model (single-provider
   outages fail every call to it).

**What still reads the frame in v2, all informational:** the v1 composite,
headroom, quality and thrift (computed and published as diagnostics, deciding
nothing); the exploration detectors (they decide only which samples enter the
frame); and `best_model` / `reference_cost` (they feed only the diagnostics).

**Ownership, seniority and retirement are the copy rule's.** Each epoch the
validator folds the boundary snapshot of commitments (every committed hotkey
with its owning coldkey, read pinned at the boundary) into the copy rule's
state (`copy_rule.observe`). A hash belongs to the coldkey that first
committed it; only its canonical owner UID serves it (`copy_rule.classify`),
so a UID serving another coldkey's bytes is a copy and is not paid as it, not
measured as it, and cannot retire it. A head's seniority and the first epoch
of its comparison are its first commit (`v2_seniority`, `first_epoch`), never
a registration block. A champion is *retired* (24-epoch ghost) only when its
owner stops committing it (`retired_hashes`), and *missed* (3-epoch ghost)
otherwise; a standing missed ghost is checked every epoch and upgraded. A
watched head (the champion or a ghost) with no copy record at all is treated
as retired: the copy rule drops a record whose first retirement is older than
the retire window, and reading that as "missed" shortened a retired ghost to
three epochs (2e66391). A
head takes a seat only by also beating every senior seat holder in the
comparison set by the margin (`senior_bars`, holders from `seat_holders`).
The fold is idempotent across a retried epoch. Payout eligibility is the hold
rule (live, canonical owner, window accuracy at or above the floor), so a
champion that resumes after a miss is paid at once.

**The reveal.** From the activation boundary it carries `protocol_version`,
`shared_grades` (each cell's grade and median completion tokens), each UID's
failed questions, and the seat decision (event, champion, bar, seat state,
and the comparison detail), so every head's grades, spends and NV, and the
seat decision, can be recomputed from the published reveals (the window from
the last `CHAMPION_WINDOW_EPOCHS` of them, the rest from the newest). It also
carries a
`v2_state` block (`v2_epoch.v2_state_for_reveal`): the post-epoch snapshot of
everything the next epoch reads (seat, head owners, the UID chosen for each
head, each head's burn-in progress), the single place later v2 state is
published too, and what a rebuild from reveals reads. The `v2_epoch` stage of
`check_determinism.py` runs the whole v2 epoch on the synthetic proofs in
reverse order.

**State.** The seat and head owners are in the JSON state; the window is an
`.npz` beside it (loaded with `allow_pickle=False`), written before the JSON.
Adding an epoch to the window is idempotent (it replaces that epoch), so a
crash between the two writes, or a `--once` re-run, retries the epoch to the
same result instead of failing it. A seat with no window behind it (the
`.npz` lost) **fails closed**: hold, resume and ghosts continue, but no first
or take decision is made until the window is rebuilt from reveals or has
refilled, and the validator says so every epoch.
All three are durable names, rebound only at the commit point
(`tests/test_epoch_atomicity.py`). On an epoch with no proofs at all the seat
is not advanced; ghost windows are counted in epochs and still expire on
time.

**The weight-change cap still applies.** `MAX_WEIGHT_DELTA` (0.3 per epoch)
limits the vector after the seat payout, as in v1, so a change of champion
takes about three to four epochs to reach the chain in full, with weight split
between old and new during the ramp. The seat itself changes at once.

**Bounded token counts (I2).** `verify_proof` refuses a result whose prompt or
completion token count is outside `0..PROOF_MAX_TOKENS` (ten million): a JSON
integer is unbounded, and every value a validator computes with must be
bounded before it is used (I2).
`run_tee_attacks.py` cases "a token count no call can produce" and "a negative
token count".

**Hard needs the category map.** The hard weight applies to the category
`config.BENCHMARK_CATEGORY_V2` labels `"hard"`; a live validator with the
activation block set and no category map refuses to start.

Enforced by `tests/test_v2_epoch.py`, `tests/test_shared_grades.py`,
`tests/test_champion.py` (re-adding an epoch, no take on an untrusted window)
and the `v2_epoch` stage of `scripts/check_determinism.py`.

### I1 — every epoch input is chosen by the boundary-keyed version (v2 release; from the activation block)

A v2 epoch must be scored on v2's questions, v2's prices and v2's model index
space, by the miner and every validator alike, or every proof fails on
`questions_hash` and the v2 window is indexed in the wrong model space. So
every epoch input that differs by version is chosen by the epoch's
`protocol_version` (the boundary block, I1 above), in one place each:

- **Questions:** `fugal_subnet/epoch_plan.scored_slice(version, …)` and
  `exploration_plan(version, …)`, the only selection functions either neuron
  calls; v1 delegates to the v1 functions byte for byte.
- **Pool:** `loader.load_pool(version)`, v1 and v2 each with its own pinned
  manifest and pool file.
- **Prices and model space:** `routing_protocol.price_table(version)` and
  `models_for_protocol(version)`.
- **Proof namespace and head cost profile:** `verify_proof(...,
  protocol_version=)` requires the proof's `routing_protocol` to be the
  version's (`identity()` for v1, `identity_v2()` for v2, which the harness
  stamps per version) and checks the head with
  `benchmark_costs_for(head, version)`; a v1 proof does not verify in a v2
  epoch, nor the reverse.

The validator loads v1's inputs as before and, when an activation block is
set, v2's as well, at startup; a live validator that cannot load v2's refuses
to start rather than fail at the flip. Each epoch it picks one set by version
before selecting anything. The v2 comparison window starts empty at the flip,
so the two model spaces never meet in one window.

Enforced by `tests/test_v2_epoch_inputs.py` and the `epoch_plan_v2` stage of
`scripts/check_determinism.py`.

### I3/I4 — the v2 copy rule: a head must beat every senior seat holder by the margin (v2 release; from the activation block)

*Protocol v4:* the senior bars are not a separate rule in a v4 epoch; ownership, first commit and the salted tie at the (v4) activation block stay, and rule C protects every earlier contender, not only seat holders (the entry "I3 — v4: the seat in three rules" (package S4)).

v1 recognised copies by resemblance (`dedup.py`) and ordered seniority by
registration (`commitments.seniority_key`). v2 replaces both: seniority is
the first commit of the head, and a junior head must be measurably better
than every senior seat holder rather than look different from it. From
protocol v2
(`fugal_subnet/copy_rule.py`, enforced inside `champion.seat_step`):

- **Seniority is the head's first commit.** A head's age is the block at
  which its exact weights hash was first committed by any hotkey on the
  subnet, read from the commitments pinned at each boundary. Ties inside one
  block go to the lowest sha256("fugal-v2-owner:" ‖ hash ‖ ":" ‖ coldkey),
  which no hotkey address steers. A head never seen committed is junior to
  every head that was. At the flip, every head committed at or before the
  activation block ties at that block, broken by a salted hash
  (`seniority(..., floor_block, salt)`; I3, "Pre-flip commits tie").
- **A hash belongs to the coldkey that first committed it** (`classify`).
  The same hash under another coldkey is an exact copy and is ineligible; a
  hash a copier still commits stays on record as the author's, so a copier
  never inherits its age. Ownership is by coldkey, so an operator whose
  hotkey is pruned and re-registers keeps its head. A chain coldkey swap
  moves the first committer's hotkey to a new coldkey; ownership follows that
  hotkey (`is_exact_copy` is False for it, and `observe` moves the record),
  while any other hotkey serving the hash under a coldkey that is not the
  owner is still a copy. Two hotkeys of the owner
  serving one hash are one head: the earliest commitment (then hotkey, then
  UID) is canonical and the other earns nothing.
- **A junior must beat every senior seat holder by the champion margin.**
  To take a seat, first or by challenge, a head must beat each senior SEAT
  HOLDER in the comparison set by `CHAMPION_MARGIN` on the same paired test
  (`paired_test`, at least `CHAMPION_MIN_PAIRED_QUESTIONS` paired questions).
  There is no second margin and no resemblance test: a copy is simply a head
  that is not measurably better than its source, whatever it looks like. The
  ranking among heads that qualify is still their margin over the champion or
  its ghost; the copy rule is pass/fail. The v1 clauses stay v1-only.
  **Seat holders** (`seat_holders`) are the heads the payout pays: the
  champion and the former champions in seats 2–3, plus the champion's
  ghosts. Only seats pay, so a copy of a head that holds no seat earns
  nothing anyway; barring it against every older head would turn one 90%
  test into many and let noise against weak seniors block a genuinely better
  head.
- **The comparison set** (from which the seat holders are taken) is every
  head with answers in the champion
  window that is live this epoch; or that its owner still commits and that
  was scored within `CHAMPION_GHOST_OFF` epochs; or that is **retired** (its
  owner no longer commits it: it committed a different head, or its hotkey
  left the subnet) within `CHAMPION_GHOST_RETIRE` epochs of its FIRST
  retirement. These ghost incumbents are unpaid. They exist so that perturbed
  copies of a retired seat holder cannot become incumbents the epoch its
  author moves on: a
  copy that served alongside the head has to beat it on that pairing, and a
  copy that only started after it retired has no pairing and is barred until
  the ghost expires. After that a copy can win, if it is then the best live
  router; that is accepted.

**What the copy rule costs honest miners, stated plainly.** A head that only
ties a senior seat holder earns nothing, even if it is independent. Rewarding ties
is what made copying pay.

**I4: a senior seat holder can delay a junior, and only one can.** The bar
now includes seats 2–3 as well as the champion, so their presence can stop a
junior taking a seat. It is bounded. Only seat holders committed before the
junior count; a head never scored has no evidence and bars nobody, so committing a
hash early buys nothing; a head that misses bars for at most
`CHAMPION_GHOST_OFF` epochs after its last scored epoch, and every epoch it
does serve adds to the pairing, after which a worse senior is beaten; and a
retired head bars for at most `CHAMPION_GHOST_RETIRE` epochs over its
lifetime, because the retirement epoch is the first one and re-committing the
hash does not restart it. A head that retires must have been scored, so each
such delay costs its operator a served epoch.

**Accepted residual: front-running a commitment (until commitments are bound
to the coldkey).** A commitment is the plain public weights hash. Whoever
gets a hash on chain first is its first committer and its owner, so an
operator who sees an author's commitment before it lands (or lands in the
same block) can claim the hash. Bounded: the claimant cannot serve the head
until the author serves it, and the author can re-commit a retrained head.
A commitment bound to the coldkey (`sha256(weights_hash ‖ coldkey)`) closes
it and is planned for a later release.

**State and rebuild (I1, I2).** First-commit blocks, owners and retirements
are history, so every validator must hold the same record. The state is a
fold (`observe`) over the boundary snapshots the validator already reads
pinned at the boundary block (hotkeys registered at the boundary, each with
its owning coldkey), so it depends only on chain state. It is published
after every epoch as plain JSON (`CopyState.to_reveal`: `epoch`,
`first_commit`, `ownership`, `first_hotkey`, `active`, `retired_at`) in the reveal's single
v2 state block, and a validator that loses its state loads the newest
reveal's (`rebuild_from_reveals`, or `from_rebuild` on the result of
`v2_rebuild.rebuild_v2_from_reveals`, which carries it verbatim) or re-derives
it from an archive node (`replay`). Bounds: a commitment is accepted only as 64 lowercase hex
characters with ss58-length hotkey and coldkey and a block in
(0, boundary]; a snapshot is capped at `MAX_COMMITMENTS` entries in
(block, hotkey) order; a record is kept only while some hotkey commits the
hash or while it is a ghost, so the state is bounded by hotkeys ×
(`CHAMPION_GHOST_RETIRE` + 1); and a loaded state is validated field by field
and refused above `MAX_STATE_HEADS`. Every function is order-independent, and
the `copy_rule` stage of `scripts/check_determinism.py` feeds the snapshot in
reverse under `--perturb`.

Enforced by `tests/test_copy_rule.py` and the `copy_rule` stage of
`scripts/check_determinism.py`.

### I9 — v2: the frame is estimated on the scored mix (v2 release; from the activation block)

Exploration draws a handful of slots an epoch, so its benchmark mix rounds
away from the scored slice's (measured on v1: one benchmark was 6.7% of
exploration against 1.7% of the scored slice), and the frame's per-model
accuracy and verbosity were estimates of the wrong mix. From protocol v2 each
aggregated exploration observation (one per (question, model), I9) is
weighted by its benchmark's scored share over its exploration share that
epoch (`slicer.mix_weights`, the same epoch's scored slice and exploration
set), and the frame keeps **weighted sums** (`successes_w`, `trials_w`,
`prompt_tokens_w`, `completion_tokens_w`) beside the raw ones. Accuracy and
verbosity read the weighted sums; the **raw trial count is never weighted**,
because it counts how much has been measured, and that is what the
frontier's confidence reads. A v1 frame has no weighted sums and serialises
byte for byte as before; the first weighted epoch seeds the weighted sums
from the raw history (every past trial at weight 1), so no estimate jumps at
the transition (found 2026-11-05: without the seed a model with 300 raw
trials was valued at its single newest sample), and once a frame is weighted
every later epoch keeps the weighted sums current.

In v2 the frame is informational (I3/I4, "v2 pays from the paired rule
alone"): this keeps the exploration detectors and the published diagnostics
honest, and nothing that pays reads it. The weights are published in the v2
reveal (`frame_mix_weights`, and `explore_benchmarks` for each explored
question), so a rebuild from reveals reproduces them.

Enforced by `tests/test_frame_mix_v2.py`.

### I1 — v2 state is rebuilt from reveals: snapshot + replay (v2 release; from the activation block)

A validator that lost its state, or has just joined, must reach the v2 state
its peers hold, or it seats a different champion (I1). The v2 decision state
cannot be replayed from reveals alone: some of what decided it (dedup
verdicts, per-head evidence, chain commitments, seniority) is not in them. So
`fugal_subnet/v2_rebuild.rebuild_v2_from_reveals` rebuilds it in two parts,
ordered by epoch id and never by filesystem order:

- **Snapshot.** The seat, head owners, the UID chosen for each head, each
  head's E'' burn-in progress, and every later v2 field (the copy rule's
  state) are read from the `v2_state` block of the newest v2 reveal.
- **Replay.** The comparison window is re-derived from the last
  `CHAMPION_WINDOW_EPOCHS` v2 reveals: each epoch's questions, its
  `shared_grades` (grades and median tokens) at the pinned prices, and each
  served head's routing and failed calls. The reference frame's rebuild
  applies the same v2 mix weights (`frame_mix_weights`,
  `explore_benchmarks`).

The validator uses it at startup when it has no local v2 state, or has a
seat but lost its window, and it has reveals to rebuild from: a follower's
reference reveals (below), or the directory a root's operator names in
`FUGAL_FRAME_BOOTSTRAP` to rebuild from its own. Per-head v1 evidence is not rebuilt (as before); only the burn-in
counter is restored, into fresh records.

**A malformed reveal is refused by name.** The replay validates every field it
reads (lists where lists are expected, one routing index per question, every
index inside the model space, well-formed epoch ids) and refuses the file by
path and epoch rather than crashing or, for a non-list `models`, silently
accepting it; a window missing one epoch is a different window from every
peer's, so the operator fixes the file.

**Exact only when the reveals are current.** Published reveals lag by the
commit-reveal hold. A rebuild is exact when the newest reveal is the epoch
just before the one the validator resumes at (its own reveals after a lost
state, or a peer's once the hold has passed). If they lag by k epochs, the
window lacks those epochs and the seat is as of the newest reveal; the
validator then stays degraded (hold, resume and ghosts only; no first or take
decision) until its window has refilled, and says so. Start a rebuilding
validator after the hold.

**The trust model, stated plainly.** A validator that rebuilds trusts the
publishing validator's snapshot, as it trusts a frame rebuilt from someone
else's reveals. That trust is bounded: every reveal's sha256 is committed on
chain by the validator that published it, so a rebuilt snapshot is pinned to
a specific, attributable artifact that cannot be altered after the fact; and
the window part is not trusted at all, because anyone can re-derive it from
the cells and routing every reveal carries. Rebuilding from your own reveals
after a lost disk is self-trust.

**Verify-and-resync: a validator that missed epochs agrees again by itself
(2026-11-09).** Each epoch's proofs can only be observed live, so a validator
that missed a v2 epoch (it was down, or it scored nothing) carries a seat
state that differs from its peers' and, through the seat's history, keeps
differing: before this, it never agreed again. Its peers' state is published
in their reveals only after the hold, so some lag is unavoidable.
`fugal_subnet/v2_sync.py` and `neurons/validator._v2_sync_step`:
- **Shape: a star.** One ROOT validator (the subnet owner's) sets no
  reference; every other validator verifies against the root's published
  reveals (`<netuid>/` prefix of its bucket).
  **A follower fetches them itself** (`fugal_subnet/reveal_sync.py`): at
  startup and before every v2 epoch, over plain HTTPS from the public bucket,
  into a directory beside its state. On finney the bucket is built in and a
  follower sets nothing; the root is the validator with `FUGAL_ROOT=1`, or
  the one whose `FUGAL_REVEAL_BUCKET` is the reference bucket. Before this
  the operator ran a `gsutil rsync` on a timer and pointed
  `FUGAL_FRAME_BOOTSTRAP` at the result (still honoured as it is); a mainnet
  validator without either started with an empty seat, burned its weight and
  logged no error. **Followers verify downloaded reveals against the root's
  on-chain commitment** (`reveal:<epoch_id>:<sha256>`, which the root's
  hotkey commits for the newest reveal it publishes): the reveal at the
  committed epoch must match it; a reveal newer than the commitment is not
  taken (and removed from disk) until the root commits it; every commitment
  read is recorded beside the reference directory, and an older reveal with a
  recorded commitment must match it; without a readable commitment nothing is
  fetched. The root's hotkey is in the release on finney
  (`config.FINNEY_ROOT_HOTKEY`, refused if `FUGAL_ROOT_HOTKEY` names another);
  elsewhere `FUGAL_ROOT_HOTKEY`, unset meaning unverified. **Known limit:** the
  pallet keeps one commitment per hotkey, so a reveal published before the
  follower first ran has no recorded commitment and is accepted as before;
  reveals that each carry the previous reveal's hash would close this
  (planned with the protocol v3 reset). Operational, not consensus: it
  decides which files a follower accepts, never how an epoch is scored, and
  it changes no reveal and no digest. Otherwise the fetch adds no trust (the
  model is the paragraph above): a file that fails the listing's size or MD5,
  does not parse, or names another epoch never reaches disk; object names are
  matched exactly;
  every request and the sync as a whole are bounded; and in the epoch loop a
  failed fetch is a log line, never the epoch's failure (I6). At startup, a
  live follower with no reference reveals at all and no way to fetch any is
  refused. `tests/test_follower_setup.py`.
- **Gap.** A v2 epoch a follower did not observe (or scored nothing in), or a
  startup rebuild that ends before the present, opens a gap (`gap_until`,
  persisted). A gap changes NOTHING the validator decides: blocking its takes
  only guaranteed it diverged whenever its peers took (review 2). It marks the
  validator's reveals `v2_sync.unverified` (outside the compared view) and
  makes it re-check itself against the reference.
- **Re-anchor, once.** When the reference's reveals reach an epoch k at or
  after the gap that the reference had itself verified, and its consensus
  view (`v2_state`, `weights`) differs from this validator's reveal for k (or
  there is none), the follower adopts the reference's state at k
  (`snapshot_epoch_id`), keeps its own window entries after k, carries the
  burn-in counters over them by the `update_scores` rule, and records the
  epoch (`anchor_at`). Durable at once; a retry recomputes it.
- **Verify.** The gap closes on a match at an epoch at or after both the gap
  and the last re-anchor; a mismatch there re-anchors again. A gap is bounded
  by one window, after which it closes with a warning.
- **Under protocol v4 a re-anchor replays its own epochs; it never keeps
  them** (2026-11-20; `fugal_subnet/v4_replay.py`,
  `neurons/validator._v4_reanchor`). A v4 epoch's label pool depends on the
  window it is pooled on (the plausibility check's reference R is fitted on
  the window's earlier pairs), and so do its late odds and its seat step, so
  an epoch first run on a window that differed is a different epoch: kept,
  it carried the difference past every re-anchor (a follower that missed
  the first v4 epoch re-anchored every two epochs and agreed again only when
  the root's exclusions stopped changing). So a v4 follower records each
  epoch's inputs to `run_v2_epoch` beside its state once it is scored (the
  slice and menu tables, every verified proof's scored results, every
  exploration answer with its coldkey and private flag, every verified
  head's bytes once by hash, the boundary commitments, the nonce, the
  weight tables, the menu state, the real-picks input, the seniority floor
  and salt; the pinned embeddings and question sets are the release's; the
  reveal publishes only the pool, not the answers it was drawn from, and no
  head bytes), and a re-anchor on the reference's state at k rebuilds the
  reference's whole window at k (its reveals k-47 .. k) and runs each own
  epoch k+1 .. now-1 again through `run_v2_epoch`, in order, on it. The
  result is the state a validator that ran every epoch holds, copy-rule and
  seat events included; the replayed epochs' weights and reveals are
  dropped (nothing is republished, recommitted or set again: the reveals
  published for them stand as published), and the reveal of the epoch the
  state was replaced in says so (`v2_sync.reanchored`: the reference epoch
  and the epochs replayed; per-validator, outside the compared view). A
  span longer than the bound below, or with an epoch whose record or heads
  do not read back, replaces nothing: the state is kept, the error log names
  the epochs, and the gap moves past them, so the next re-anchor is on a
  later reference epoch (never a silent keep). Records are kept for the
  window plus two epochs; a replay holds one epoch's inputs at a time and
  costs one `run_v2_epoch` per replayed epoch. **It replays at most three
  epochs, or the reveal hold if longer** (`neurons/validator._v4_replay_span`;
  the steady state's span is the hold). The arithmetic: one replayed epoch
  costs what the live epoch costs, measured at 256 UIDs on the adversarial
  shapes of `scripts/experiments/time_v4_epoch.py` (2026-11-21, after the
  batched comparisons, vectorised odds and the v4 window file) at 6.5
  minutes (the ladder) to about 7.5 (every served head a rule C candidate
  against all 768 kept heads, `--served-last`); with 8 minutes an epoch,
  three replayed epochs and the live step take about 32 of the 72 minutes,
  under half the epoch, and a fourth would leave less than half for
  everything else the epoch does. A window's worth (48) could never run
  inside an epoch. A longer span (the reference's reveals behind, or read
  late) waits for a later reference epoch. **Bound, measured in the shipped loops**
  (`tests/test_v4_resync_replay.py`, `tests/test_v4_flip.py`): a follower
  whose last missed epoch is b publishes the root's whole consensus state
  and sets the root's weights from b + 2 on, after one re-anchor, whether
  it missed the first v4 epoch, a later one in which the root's check left
  operators out, five in a row, or nine while the root's seat was filled
  two epochs after its return (before this, that follower filled the seat an
  epoch early and set different weights). Epoch b + 1 is run before the
  root's reveal of b can be read, so it may differ. v1-v3 re-anchors keep
  their own epochs as before (same code path, same bytes).
  **Under v4 two more events are re-anchor points, without waiting for
  drift detection** (`neurons/validator._root_came_back`, `reanchor_now`):
  (1) the root's first reveal after a gap in its own reveals (an epoch this
  follower ran and the root did not: the root was down). During the outage
  each follower publishes and sets its own best knowledge, as any node with
  no reference does; the root's reveal of its first epoch back, k, is read
  from k + 2, and a follower re-anchors on it and replays its own epochs
  since, whether or not the views compared at k differ (its window holds
  epochs the root's does not), so from k + 2 it publishes the root's state
  and weights (a take the followers saw while the root was down and the root
  did not is undone then: the root is the reference). (2) A follower restarted
  without its window file (its state kept) rebuilds from the root's newest
  reveal and at once re-anchors on it, replaying its own epochs since from
  their records, so it publishes the root's state from its first epoch back;
  its own reveals from before the restart verify nothing (`anchor_at` is the
  epoch it came back in). `tests/test_v4_reanchor_points.py`.
  **A replayed epoch's holder head** comes, when the replayed seat names a
  holder the epoch's record does not hold (the reference's holder, not this
  node's), from the node's head store and then the root's head publication,
  checked by hash, as the live epoch seeks it (`v4_replay._holder_heads`);
  without it the epoch is `Missing` and nothing is replaced.
  The determinism stage `v4_replay` (I1) replays twenty live v4 epochs
  (a seat fill, late odds, an entry joining and leaving, each epoch's
  memorisation memo) from three anchor epochs; each replay must end in the
  live state byte for byte, and the stage's digest must be the same on both
  hosts.
  **Each replayed epoch runs with the memo the epoch loop built for it**
  (`neurons/validator._v4_memo_for`, the replay's `memo_for(epoch, its
  recorded nonce)`): `memo_v4.epoch_memo` on the published set as of the
  epoch (`memo_sync.ChainSet.view`: the chain's word at the boundaries
  through the epoch's, the same whatever the node has read since; the set
  is brought forward to the current epoch before the sync step), the plan
  `epoch_plan.plan_v4(pool, published=<that view>, epoch=j)` on the epoch's
  pool object, and the nonce the record kept. Nothing is folded during a
  replay, and the set never comes from the node's own reveals; a set not
  read through the epoch's boundary is `Missing` (nothing replaced). Held
  in the shipped loops: every epoch a follower replays ran with the root's
  memo for it (`tests/v4_world.check_replayed_memos`) in the flip and resync
  worlds and in the memorisation scenario with the follower down for five
  epochs while the root's check first refuses the holder, where it agrees
  from b + 2 (`tests/test_v4_replay_seat.py`); with the function removed
  each of those tests fails. A refusal opens the seat without changing its
  state, so in these runs the follower's state and weights agree even
  without the memo; the memo decides the replayed epoch's seat evidence and
  any take of the opened seat.
- **Followers converge on the root; the root never marks itself
  unverified.** A follower with no gap that disagrees with its reference logs
  an alarm; once it has differed on `v2_sync.DRIFT_CHECKS` (3) consecutive
  verified reference epochs (`v2_sync.drifted`) it treats that as a gap at
  the newest one and re-anchors. That is how a LOST PROOF heals: a miner's
  reply that reached the root but not this validator (or the other way
  round) leaves no gap, since the epoch was observed, but leaves the burn-in
  counters, and sometimes the seat, apart for good (Fable review, item 5:
  28 of 30 simulated cases never agreed again). In a star the root is the
  arbiter, and agreement is what Yuma pays. More than one check, so a
  difference that heals by itself (the weight cap converging after an
  outage) is not followed. A reveal published while unverified is never used
  to verify or to detect drift, so two validators with gaps cannot confirm
  each other's wrong state.
- **An epoch with no valid proof burns.** In v2 a seat pays only while its
  head is live, and with no proof no head is, so the validator sets the
  capped all-burn vector (`neurons/validator._burn_epoch_weights`); it used
  to set nothing, which left the last vector on chain and, at the flip, kept
  paying the v1 winners until the first v2 proof verified (Fable review,
  item 6). v1 epochs keep main's behaviour. A v4 epoch sets it uncapped (no
  v4 vector is capped): the burn uid at 1.0, the same on every validator
  whatever each set before.
- **Never stops an epoch (I6).** Any failure (a malformed reference reveal
  included) keeps the state and the gap.
- **Zero weights are not compared.** The weight cap keeps, at 0.0, every
  uid a validator's own previous weights held, so a validator started from a
  rebuild (no previous weights) lists none of them; the SDK drops zero
  weights before `set_weights`, so the chain never sees the difference.
  Comparing them kept a rebuilt validator re-anchoring every few epochs until
  its gap timed out (final review, finding 1; `v2_sync.consensus_view`).
  Agreement checks (`scripts/watch_subnet.py`, `rehearsal_v2`) use the same
  rule via `v2_sync.comparable_reveal`, which also ignores `v2_sync`.
Measured (`tests/test_v2_sync.py`): without it a validator that missed one
epoch never agreed again; with it, it agrees exactly again from `hold` epochs
after the gap after one re-anchor (holds 1-6), including a validator started
from a rebuild of the root's reveals. Through v3, seat or copy-rule events
inside the re-anchor span are applied late (v4 replays them on time, above),
so **convergence needs a stretch of about
twice the hold with no seat change**: with a change every 6 epochs and a hold
of 4 it took 14-34 epochs and 3-7 re-anchors; with a change every 4 epochs
and a hold of 2-3 it did not converge inside the window (the gap then closes
with a warning, and the follower alarms). A take needs at least five epochs
of paired questions, so changes that fast are not expected. A network-wide
epoch with no proofs changes nobody's agreement (everyone burns). One lost
proof heals within about the hold plus `DRIFT_CHECKS` epochs (12 simulated
cases, holds 1 and 3). **Accepted residuals:** the root's outages count for
the whole network: an epoch the root missed is followed by every follower
within a few epochs (a champion not seen leaves a ghost and resumes; a
challenger's burn-in run restarts), so the root is kept up and monitored. A
root that lost its state rebuilds from a follower (VALIDATOR_GUIDE, "The
root"; simulated: it agrees again, followers never move). Validators
referencing each other that miss overlapping epochs wait out the window
instead of recovering (use a star).
Nothing here changes a scoring rule: it chooses which state the rules run
from, so it can be improved without a coordinated upgrade.

Enforced by `tests/test_v2_rebuild.py`: the rebuild equals the live state
after 30 epochs with intermittent misses, a validator continuing from a
rebuild produces the same next epoch (weights and reveal) as one continuing
from its own state, reveal order does not matter, later v2 fields are carried
verbatim, and the frame rebuild reproduces the weighted frame.

### I3 — v2 burn-in is 1,500 questions, and the flip starts with an empty seat (v2 release; from the activation block)

*Protocol v4:* no burn-in; the v4 activation starts an empty seat, filled by the first qualifier (the entry "I3 — v4: the seat in three rules" (package S4)).

Every miner serves a new head at the flip, so every evidence record starts
from zero and no head can take a seat until it has completed v2 burn-in:
`V2_BURN_IN_QUESTIONS`, 1,500 scored questions (five epochs of a
300-question slice) in an unbroken run since its last reset or miss. Until
then the seat is empty and the miner share burns, for about six hours after
the flip. v1 epochs keep `BURN_IN_QUESTIONS` (3,000).

The shorter burn-in does not shorten what a seat demands. The first seat goes
to the best measured eligible head that passes the copy rule (exact ties to
the earlier real commit); and a challenger still needs
`CHAMPION_MIN_PAIRED_QUESTIONS` (1,500) paired questions from its unbroken run
against the champion and every senior seat holder, at the margin, before it
can take a seat. Holding or resuming a seat needs no burn-in.

Enforced by `tests/test_miss_rule_v2.py` (the v2 constant is used in v2 epochs,
v1 keeps its own) and `tests/test_v2_activation.py` (in the digest).

### I1 — protocol v3 activates at one named boundary, and the seat objective at another (v3 release; not scheduled)

Protocol v3 changes what is asked (a new pool and a new menu), what every
miner measures (its own exploration pairs), and what the seat is decided on
(a head's odds). As for v2, an epoch's rules are decided by its BOUNDARY block:
`slicer.protocol_version_for_boundary(boundary, v2_block, v3_block)` returns 3
from the v3 block, and `v2_epoch.seat_params_from_config(...,
odds_seat_block=)` puts the seat on odds from the odds seat block, which is
never before the v3 block. Between the two the seat is decided on net value
while every head's odds are computed and published, so the new objective is
visible, to miners and across validators, before it decides anything.

- **Finney's blocks are compiled in** (`config.FINNEY_V3_ACTIVATION_BLOCK`,
  `FINNEY_ODDS_SEAT_BLOCK`; v0.5.0 schedules them: v3 from block 9,527,760, the
  seat on odds from block 9,530,640), and the
  variables (`FUGAL_V3_ACTIVATION_BLOCK`, `FUGAL_ODDS_SEAT_BLOCK`) cannot
  move them there; other chains read the variables
  (`config.v3_activation_block`, `odds_seat_block`). Both pairs are in the
  consensus digest.
- **A state built under other rules is not carried over**
  (`run_v2_epoch(rules=, state_rules=)`). The first v3 epoch starts from an
  empty window and an empty seat: v3's questions and model list are different
  ones, so a v2 window cannot be compared with and a v2 champion was seated on
  other questions. The first epoch on odds keeps the window and empties the
  seat, which is then filled by the best measured skill. What a state was
  built under is published (`v2_state.rules`) and kept with the local state,
  so a validator that was down across either block, or rebuilt from a reveal,
  recognises a stale state instead of carrying it. A rebuild does what the
  live epoch did (v3 review, 2026-11-16): it replays only the reveals of the
  newest reveal's protocol, prices them at THAT protocol's table and
  categories (`rebuild_v2_from_reveals(tables=)`; a v3 window priced at v2's
  table left every v3 cell unpriced and the next epoch failed), and a
  re-anchor whose reference snapshot predates the protocol change is refused,
  state and gap kept, until the reference publishes an epoch after it
  (`tests/test_v3_rebuild_flip.py`).
- **Nothing is shipped inert by accident.** A live validator with v3
  scheduled loads the v3 pool, the v3 menu and the embeddings file at
  startup and refuses to start without them, as for v2. Until a release pins
  them (`routing_data/models_v3.json`, its token manifest, the v3 pool
  manifest, `config.EMBEDDINGS_SHA256`) no chain can schedule v3.

`tests/test_v3_wiring.py`, `tests/test_v3_epoch.py`.

### I1/I3 — v3 menu B applies from one named boundary, with a grace period (v0.6.0)

Menu B adds entries to the v3 menu without a protocol change. Every per-epoch
reader picks the epoch's menu from its BOUNDARY block through
`routing_protocol.menu_for_epoch(3, boundary, config.menu_b_block(genesis))`:
the validator's slice, exploration, pricing and proof checks, and the miner's
run inside the TD. Menu A is used before the block and menu B from it.
Finney's block is compiled in (`FINNEY_MENU_B_BLOCK` = 9,531,000, one epoch
after the odds seat block). The variable `FUGAL_MENU_B_BLOCK` cannot move it
there; other chains read the variable. The block, `MENU_GRACE_EPOCHS` and both
menu B files are in the consensus digest. The rationale is in
`docs/decisions/V3_MENU_B.md`.

- **Menu A is unchanged and menu B extends it.** Menu B's first 53 entries and
  token rows are menu A's, byte for byte, and its index space is menu A's
  followed by the added entries. A head built for menu A stays valid on menu B.
  Its seat, burn-in, seniority and window carry across the block, and nothing
  resets. Before the block every output (reveals, seats, the saved window,
  exploration draws, requests) is identical to v0.5.0. Both menu B files are
  hash-pinned, and the extension property is checked
  (`check_safety_invariants.check_menu_v3b_pinned`).
- **During grace the added entries are explored but scored for nobody.** For
  `MENU_GRACE_EPOCHS` epochs from the block, the added entries' pooled pairs
  are marked unscored (`EpochPairs.scored`, published as
  `odds_unscored_entries`) for every head alike, then and afterwards. The odds
  seat's full-menu rule covers menu A only during this time. Scoring a missing
  row at R's odds instead would let a head omit exactly the rows where R beats
  it. After grace the full-menu rule covers all of menu B: a head with no row
  for an added entry may not take or hold the odds seat.
- **A rebuild reproduces it.** A rebuild prices every v3 reveal at menu B's
  table (a superset with menu A's prices) and reads the mask from the reveal.
  A saved window keeps the mask. `check_determinism` runs the odds stage with a
  grace mask.

`tests/test_v3_menu_b.py`.

### I3 — v4 grace is per entry (REPLACED for v4 by "new entries are usable at once", package S2)

This entry described a v4 rule that no longer exists. Protocol v4 had made
menu B's grace general: each entry's pairs pooled but scored for no head
until its own `scored_from`, and a head without its row disqualified from
the odds seat after it. `docs/decisions/SEAT_MINIMAL_V4.md` (4.1, 12)
replaces it, and the v4 code no longer has it: `routing_protocol.grace_excluded`
and `scored_menu` refuse a v4 epoch (and any menu state), a v4 odds input
names no `menu` and no `unscored` entries, and no v4 pair is masked. What
holds instead is the I3/I4 entries "v4: the labels a head is scored on" and
"v4: new entries are usable at once" below. For v1-v3 the two functions are
what they were: v3 menu B's tests run unchanged, and a v3 run across the menu
B block and its grace publishes the same reveals and weights byte for byte
(`tests/test_v4_labels.py::test_v3_epochs_score_byte_for_byte_as_before`).
`scored_from` stays in the hashed menu state with a new meaning: the end of
the entry's allowance. The `grace_scoring` determinism stage is replaced by
`seat_v4`.

### I1 — the menu of an epoch is a pure function of published inputs, read through one function (v4; built ahead of v4, nothing reads it before a v4 activation block)

Protocol v4 (`docs/decisions/LIVE_MENU_V4.md`, section 4) makes the menu a
value, `MenuState`, that changes by one step an epoch without a release. Its
hash is in every v4 proof's namespace, so two nodes that hold different menus
for an epoch refuse each other's proofs. `fugal_subnet/menu_state.py` is that
value and the two functions that decide it. No v1-v3 code path imports it, no
release has set a v4 block, and `identity()`, `identity_v2()`, `identity_v3()`
and `identity_for` are unchanged. This entry records what must stay true when
the rest of v4 is wired to it.

1. **One value, one encoding, one hash.** A state holds integers and strings
   only (two fixed booleans aside: `allow_fallbacks`, always false, and a
   `reasoning` of `enabled`): prices are integer picodollars per token, token
   means integer milli-tokens, every integer below 2^53. `canonical_json` is
   sorted keys, no whitespace, ASCII; `menu_hash` is its sha256; `from_json`
   accepts those bytes and no others (no fractional number, no repeated
   field, no other layout), so a hash names exactly one state.
   `routing_protocol.identity_v4(menu_hash)` is the proof namespace of the
   epoch that runs on it.
2. **One step, pure and exact.**
   `MenuState(k + MENU_LAG) = step(MenuState(k + MENU_LAG - 1), inputs(k), params)`
   reads its three arguments and nothing else: no clock, network, chain, file
   or environment variable. The inputs are plain values (the signed list the
   node holds, voted endpoint reads, token sums, health statistics, the
   gates' reads of provisional entries, the epoch's nonce), read by key, so
   the order they arrive in cannot change the result; a key given twice is
   an error, never resolved by order. All arithmetic is on integers and
   Fractions and every rounding is half up. No entry joins in a step: new
   entries join at the boundary, from the root's join delta (the entry "v4:
   the menu lifecycle" below), and the step decides them.
3. **The compiled rules are applied, never reported.** The step is handed the
   signed lab and host list (the one the state names, or a newer one) and
   calls `menu_rules` itself: when a newer list is adopted, `check_entry` on
   every entry, provisional ones included. (A proposal is judged under the
   list in force by `chain_proposals.admit`, at the boundary.)
   Which entries a list refuses is never an input, so two validators cannot
   be told different things about the same list. The list's hash is
   recomputed from its content before it is used, so the hash the state
   names is the list the rules were applied under. A state that names no
   list (the seed) adopts one in its first step; no step runs without one.
4. **One rule for which menu an epoch runs on**, `menu_state.menu_for_epoch`
   (v0.13.0: at v5.2's first epoch R, for a node whose reader parameters
   name R, the pinned v5.2 seed whatever is committed; item 7):
   with no commitment by the root for the epoch, the previous menu carried
   unchanged; with a commitment to the carried menu, that menu; with a
   commitment to another, the state whose hash it names, accepted from any
   source because the bytes are checked against the hash, **and only if it
   can follow the previous one**: at most `MENU_MAX_BYTES` (refused before
   it is parsed, by the reader and by every lookup of the list the bytes
   name), this epoch, the next serial, the lists in force or newer ones
   (never none, never an older one), within the compiled caps
   (`check_caps`: at least `MENU_MIN_ENTRIES` (8) full entries, provisional
   ones not counted, and at most `MENU_CAP`
   entries, every entry with an expected cost a call above zero; at most
   `MENU_MAX_PROVISIONAL` (8) provisional entries, each with its record
   (`MenuState.provisional`); at most `RETIRED_KEEP` records in `retired` and
   `coldkey_cooldown_cap` (400) coldkeys in cooldown, so every list in a
   menu is capped and the largest document stays under `MENU_MAX_BYTES`),
   one step on from the previous menu (`check_transition`:
   no entry joins in a step (`joins in a step`); a provisional entry that
   joined by the scored epoch is decided in it, full from the new epoch
   (`scored_from`, its measured rate from its labels) or retired with its
   gate's record, and one that joined after it stays provisional; no full
   entry's `joined_epoch` or `scored_from` moves; an entry made full starts
   at its call cost (no pick table); an entry leaves only with the
   `retired` record a retirement writes (why, this epoch, the full
   cooldown), at most `health_retirement_bound` (max(2, a tenth of the
   menu)) of them for health, a displacement only from a menu the step
   leaves one below its cap and never of a shielded entry (provisional, or
   full for fewer than `ENTRY_SHIELD_EPOCHS`, 20); `retired` and the
   coldkeys' cooldowns are exactly what the step leaves (`_records_follow`:
   a record new or changed only for an id that left in this step, at this
   epoch, for a reason the step gives that, with exactly the compiled
   cooldown; a coldkey's only by a failed gate in this step; a record
   dropped only by the step's own pruning or because its id joined), so no
   running cooldown is dropped or shortened and none is invented or
   lengthened;
   prices, answer limits, token means and exploration-pair counts move
   only at the refresh cadence, a price by at most `MENU_PRICE_STEP` (4) up
   or down, item 8), and the compiled rules passed under the list it names,
   where what leaves for a list reason is what that list refuses for that
   reason (`_list_verdicts`, which needs the list). All but the list's
   verdicts and the rules are decided on the bytes and the previous menu
   alone. A newer
   list, lab and host or device, is adopted only with the list itself
   (`held_list`, `held_device_list`: its content hashes to the reference),
   never from a reference. **Any bytes that are not a menu that passes
   these checks are `MenuRefused`**, whatever they make a check raise (a
   value of another type anywhere is a refusal, never an error), which
   names the carried menu as the one the epoch runs on: the verdict depends
   on the bytes, the previous menu and the list alone, so every node holding
   them carries the same menu and logs an alarm. A miner's TD checks the
   carried menu under the list the menu it holds names (`td_v4.epoch_menu`'s
   `held_allowlist`), never under one the refused bytes name, so a refused
   menu costs every node one epoch of menu changes and nothing else. A node
   without the bytes for the committed hash, or without the list the menu
   names, gets `MenuUnavailable` and no menu: it never guesses, and a
   miner's TD in that state produces no valid proof for the epoch.
   `MenuUnavailable` means only that. A second way to obtain an
   epoch's menu is a consensus break of the same kind as a second epoch-id
   format. Every menu the step derives is accepted by this reader. What the
   step derives from the root's own proofs (prices, answer limits, token
   means, each entry's exploration-pair count `explore_pairs`, retirements,
   gate verdicts) is not checked against anything a node could recompute:
   it is the publisher's, and other validators' `menu_audit` shows a
   difference. `LIVE_MENU_V4.md` 4.3 lists what the root can still do.
5. **Who may propose is part of the hashed state.** The ids in cooldown
   (`retired`) and the proposers' coldkeys in cooldown (`coldkey_cooldowns`)
   are in the state, so two validators cannot disagree on whether a
   proposal is refused. `retired` has a fixed size and never drops a
   cooldown that is still running: only records whose cooldown has run out
   make room, and a proposal whose id would have no place in the record
   finds no place. A coldkey's cooldown is written only by a failed gate
   and leaves when it can no longer refuse a join, so at most
   `coldkey_cooldown_cap` are held. Every node holds a committed menu's
   records and cooldowns to exactly those the step leaves (item 4), so one
   published menu cannot ban an id or a coldkey beyond the compiled
   cooldown.
6. **No proposer measures, and nothing waits.** A proposal is measured by
   the field's own exploration in its join epoch (coverage aimed first at
   it); there is no measurement report, spend ceiling, make-up epoch,
   pending list or queue. An epoch the root published no step for leaves a
   provisional entry provisional (it is decided by the next step that runs,
   on the labels of its join epoch onward), and a boundary with no join
   pointer adds nothing: the proposals stay on chain and are considered at
   the next boundary.
7. **The seed is pinned.** The first v4 epoch's menu is
   `routing_data/menu_v4_seed.json` at that epoch (`seed_state`). The file is
   hash-pinned, mirrored under `data/`, and rebuilt byte for byte by
   `scripts/build_menu_v4_seed.py` from two committed input files (a saved
   public listing and integer sums from named published reveals). Every
   entry in it passes the compiled rules as an entry on the menu, against
   that listing and the lab and host list (the signed list a release ships;
   the draft under review until the first is signed). Its entries are
   full from the first v4 epoch: a seed entry is never provisional. From
   v0.13.0 two seeds ship: this one and the v5.2 seed
   (`routing_data/menu_v5_2_seed.json`, the menu of v5.2's first epoch R on
   every node that knows R, whatever is committed: "v5.2: the menu restarts
   from a pinned seed at R", below). It is pinned and mirrored the same way,
   and no other menu document ships in the package
   (`check_safety_invariants.check_no_other_v4_menu_ships`).
8. **Refreshes follow a compiled cadence.** Prices, answer limits, token
   means, exploration-pair counts and pick-cost tables (and provisional
   entries' prices and limits) move in the published state only in a step
   whose new epoch is a multiple of `menu_state.MENU_REFRESH_EPOCHS` (20,
   about a day). The one exception is the entry the gates make full in that
   step, which takes its own measured values and no pick-cost table (the
   W13 entry); a structural change does not license a refresh of anything
   else. A refreshed price moves by at most a factor of
   `MENU_PRICE_STEP` (4) up or down (`price_step`), so one published state
   can do that much to a price and a larger real move arrives over
   consecutive refreshes. A refreshed price above the price ceiling
   (`menu_rules.check_price`: $25 / $100 per million prompt / completion
   tokens) is never taken: the entry leaves the menu (reason
   `price_ceiling`, its id's cooldown), unless that would leave fewer than
   `min_entries`, when nothing about it moves; the reader accepts that
   reason only in a refresh step whose price move could pass the ceiling.
   An entry the gates make full is not priced above it either (the next
   refresh retires it). A voted price of 0 is no change, and token means
   that would make a call cost nothing are not taken. The cadence is read
   from the state's own epoch, so the step stays pure, and every node checks
   it from the two menus (`check_transition`). It keeps the menu hash, and
   so the bytes a miner's box must fetch, unchanged in most epochs.
9. **Every menu the reader accepts can run an epoch.** The exploration
   draw (`epoch_plan.explore_shares_v4`) and every head's picks
   (`head_odds.picks_and_odds_v4`) need a non-empty menu and a positive
   expected cost for every entry; `check_caps` holds both, so they compute
   for any menu it passes. The step keeps them: it never leaves fewer than
   `MENU_MIN_ENTRIES` full entries. Provisional entries do not count toward
   the minimum, since the gates may retire them all in one step whatever
   else it does: health and price-ceiling retirements and displacement of
   a full entry wait when they would go below it (`retire_waits`,
   `menu_full`), it retires at most
   `health_retirement_bound` entries for health a step, holds back a newer
   list that would leave fewer than the minimum of full entries (joins meanwhile are
   judged under the list in force, the base menu's, and the newer list is
   adopted in the first step where it leaves enough; until then the entries
   it would refuse stay on the menu), keeps one place free for a join on a
   full menu by displacing its least-used unshielded entry, and fails a
   provisional entry whose measured call costs nothing (`gate_cost`). "Gone"
   has an outage guard like "failing": an epoch whose decided listing reads
   show more than `RETIRE_OUTAGE_RATE_BP` of hosts unlisted is not counted
   (`menu_inputs.listing_outage`).

Enforced by `tests/test_menu_refresh.py` (the cadence in the step and the
reader, and an honest walk across a refresh epoch), `tests/test_menu_reader_checks.py` (each cap, each transition
check and each list rule, every menu an honest step derives over twenty
steps read back through them, and a one-value mutation fuzz of committed
bytes: the menu or `MenuRefused`, nothing else), `tests/test_menu_root_limits.py`
(each thing 4.3 says a root cannot do), `tests/test_menu_liveness.py`
(item 9, with the property that every menu `check_caps` passes draws and
picks), the root's-menu cases of `run_miner_attacks` (through the miner's
own TD session: a moved scored epoch, a refresh outside the cadence, a
dropped cooldown, an entry added in a step, bytes over the limit unread),
`tests/test_menu_state.py` and
`tests/test_menu_step.py` (one
encoding per state, the same bytes under key reordering, input reordering and
in a second process; every derived state passes the compiled rules and the
reader), `tests/test_v4_budget.py` (filed at k, on the menu of k + 1,
full from k + 3), `tests/test_menu_v4_seed.py`, the
`menu_derivation` stage of `scripts/check_determinism.py` (the seed and ten
steps across a refresh epoch, each followed by the root's join step at the
boundary and the delta every node checks, with every input collection reversed under
`--perturb`, every derived menu read back through `menu_for_epoch` from the
menu it followed, and a guard that the steps exercise a refresh epoch, a
quiet step that refreshes nothing and structural steps) and
`check_safety_invariants.check_menu_v4_seed_pinned`.

Not yet enforced, because the code does not exist yet: that no code path
other than `menu_state.menu_for_epoch` produces a menu (a static
single-reader check, like the one for epoch ids; the chain read that feeds
it on a validator is now `menu_publish.read_menu_commitment`, the entry
below); that the validator hands the step the aggregations over its
verified proofs (`menu_inputs.step_inputs`, with its own determinism
stages: `endpoint_vote`, `token_means`, `provisional_gates`,
`retirement`); that the lists handed to the step and to the reader came
from `verify_signed_list` (both kinds must be the list itself, with a
signer named and a hash that matches the content, which a caller could
still construct; a bare reference is refused; on a validator they come
from `menu_publish.ListBook`, which holds only lists it verified);
and that the step's constants (`menu_state.MENU_LAG`, `MENU_CAP`,
`MENU_REFRESH_EPOCHS` and the rest) are in the consensus digest. Until those
land this module is inert. Publish before commit is enforced (the entry
below).

### I1/I6/I7 — the v4 menu is published before its hash is committed, read at the boundary, audited, and rebuilt by walking the chain (v4; built ahead of v4, nothing reaches it before a v4 activation block)

`fugal_subnet/menu_publish.py` moves the menu between nodes
(`LIVE_MENU_V4.md` 4.3). The validator reaches it only in its `_v4_`
helpers, under protocol version 4 and a v4 activation block that no release
sets; nothing on the v1-v3 path imports it.

1. **The commitment.** The root's reveal commitment for epoch k is
   `reveal:<epoch_id>:<reveal sha256>:<menu hash token>`
   (`reveal_publisher.commitment_for`): the menu hash as its 32 bytes in
   unpadded base64url, 43 characters, one token per hash
   (`decode_menu_hash` refuses any other spelling). In hex it would be 146
   bytes, and `set_commitment` writes one `Raw<len>` field of at most 128
   bytes (`COMMITMENT_MAX_BYTES`); the token form is 125 for every epoch id
   of the next 10^8 epochs. The first three fields are v3's, so a follower
   reads the reveal pointer of either form (`reveal_sync.parse_pointer`). A
   commitment without the fourth field, for another epoch, or that does
   not parse, names no menu.
2. **Publish before commit.** `publish_due_reveals` asks its `menu` hook
   (`MenuPublisher`) for a hash only for the newest reveal it commits, only
   when that reveal carries `menu_next`. The hook returns the hash only
   when the document is the one the reveal names by hash, for epoch k + 2;
   it follows, through `menu_for_epoch`, from the menu this node read from
   the chain for k + 1 (the root never commits a menu its own reader would
   refuse or could not check); the menu bytes and every signed list it
   newly names are put in the store create-only, named by hash
   (`<netuid>/menus/<hash>.json`, `<netuid>/lists/<kind>/<sha256>.json` and
   `.json.sig`); and each is read back from the public store, byte for
   byte, within `PUBLISH_BUDGET_S`. Anything else, or any exception, and the
   commitment goes out without the hash: the menu carries, and no epoch,
   reveal or weight waits on it (I6). The marker records the hash and
   whether the commitment was made, which is how the root knows which menu
   the chain will hold at k + 1 when it steps for k.
3. **The boundary read.** Every node reads the root's commitment for
   E - MENU_LAG pinned at E's boundary block (`read_menu_commitment`), finds
   bytes for a changed hash (its own copy, the store, a mirror:
   `reveal_sync.fetch_menu_bytes` checks them against the hash), and calls
   `menu_for_epoch` (`read_epoch_menu`): no commitment, carried; refused,
   carried with an alarm; no bytes or no list, no menu, every offered proof
   counted unverifiable, and the epoch log says `menu_unavailable`. A chain
   read that fails is not "no commitment" (that would carry on this node
   while its peers moved): it fails the epoch, which is retried, as for head
   commitments.
4. **The root steps after it publishes.** In a v4 epoch the root publishes
   its due reveals before it writes reveal k, then steps from MenuState(k+1)
   as the chain will hold it (MenuState(k) and its own recorded commitment
   for k - 1). A prediction the chain does not bear out (a commitment that
   landed after the boundary) is caught by item 2 at the next publication:
   the menu is not committed, never refused.
5. **The audit.** Every other validator keeps epoch k's step inputs and, at
   the boundary of k + 2, steps from MenuState(k + 1) and publishes how its
   result differs from the root's committed menu as `menu_audit` (paths
   into the published document, no secret), with an alarm when it differs.
   With no commitment for k + 2 (the root published no step for k: it was
   down, or its publication failed) the epoch runs on the carried menu by
   rule, and there is no root step to compare with: the audit compares the
   menu the epoch runs on with the carry of MenuState(k + 1), says why in
   `why`, and still publishes its own step's hash (`own`); an alarm there
   means the node's own record is inconsistent. It runs on the root's menu
   either way. `tests/test_menu_audit_carried.py`; `scripts/rehearsal_v4.py`
   fails when any validator logs an alarm in a scenario that expects none.
   `menu`, the menu an epoch ran on, is `{epoch, hash, source: {epoch,
   hash}}`: `source` is the last published menu it was carried from (the
   first epoch at which its content, `epoch` aside, was held: a committed
   menu, in the store before its commitment, or the pinned seed, which the
   root also puts there), so any reader rebuilds a carried epoch's menu from
   one reveal and the store and checks it against `hash`
   (`menu_from_field`). Each node derives it from the menus it held
   (`MenuBook.source_of`, kept in `sources.json` beside `held.json`, and
   built link by link by a rebuild), so root and followers publish the same
   bytes (`tests/test_menu_source.py`). `menu`, the menu an epoch ran on, joins the view validators
   are compared on (`v2_sync.consensus_view`); the role fields (`menu_next`,
   its hash, the events, the lists, the audit) are left out of it.
6. **The rebuild.** A node with no menu for E - 1 walks the root's
   commitments forward from the last menu it holds, or from the pinned seed
   at the first v4 epoch (`rebuild`), each link a pinned read through
   `read_epoch_menu`, at most `REBUILD_MAX_LINKS` a call. Each epoch's
   commitment is read under the root hotkey in force for that epoch: the
   root's hotkeys are a compiled table of (first epoch, hotkey)
   (`config.FINNEY_ROOT_HOTKEYS_V4`, `root_hotkeys_v4`;
   `menu_publish.hotkey_for_epoch`), so a walk across a change of the
   root's key reaches the menus the live nodes ran on. A link it cannot
   verify (a read that fails, an epoch no row of the table covers, bytes or
   a list it cannot get) stops the walk there and says why: it holds every
   menu before and none from it on, since every later menu follows from
   that one, never goes on from a menu it could not verify, and goes on from
   there at the next boundary. The root also puts the bytes of the menu
   each reveal's epoch ran on in its store (`MenuPublisher`, best effort,
   after the menu it commits), so a TD can anchor on its newest reveal.
7. **Startup.** A validator refuses to run v4 (live) when the chain holds
   reveals longer than MENU_LAG - 1 epochs, when a root delays its own
   reveals longer, when no root hotkey is known, when the commitment would
   not fit one field, when a root has no bucket, or when the step's mix is
   not pinned (`startup_refusals`, `_v4_menu_setup`).

Enforced by `tests/test_menu_publish.py` (on a fake store and a fake chain
that keeps one commitment per hotkey: the order upload, put, read back,
commit, and a chain that refuses any commitment whose bytes a reader cannot
fetch at that moment; a store that fails, reads back other bytes or hangs,
and a list the root cannot publish, each costing only the menu change; an
absent root; a menu every node refuses; a missing link; a follower with the
root's proofs and with another proof set; a restart; a rebuild after a gap;
the cadence across a refresh epoch, where a follower fetches bytes once;
a v3 reveal published and committed exactly as before) and the
`menu_publication` stage of `scripts/check_determinism.py` (two validators
given the same proofs in opposite orders derive the same `menu_next` bytes,
and a follower's audit of the honest root is empty, across a refresh epoch).

The step's inputs are W4a's (`menu_inputs`, `tee/verify.expected_v4`,
`explore_pool.pool_pairs` with both weight tables), called in the
validator's `_v4_` helpers in this order: each proof verified against its
hotkey's `expected_v4` on MenuState(k); the epoch's pairs pooled with v4's
weights and operator cap; the epoch summarised (`summarize_epoch`, each
proof with the coldkey of the metagraph pinned at the collection block) and
kept in a window beside the validator's state; and the step's inputs
(`step_inputs(start, MenuState(k), window, proofs_k, ...)`) built as a
function of `start`, which the root calls with the MenuState(k + 1) it
predicts and every other validator with the one the chain gave, at k + 2.
The window is not rebuilt after a lost state: it refills over
CHAMPION_WINDOW_EPOCHS, and until then this validator's own step (the
root's menu, or another validator's audit) reads fewer epochs than its
peers'. The step's mix and floor (`config.MENU_STEP_PARAMS_V4`) and the
scored category mix (`config.CATEGORY_TARGETS_V4`) are not pinned yet; a
live v4 validator refuses to start without them. Mirrors are a parameter of
the read helpers and are not configured on a validator.

### I1 — odds are computed exactly by the validator (v3)

A head's prediction for a (question, model) pair is a function of two pinned
things: the head's bytes (attested by hash) and the question's embedding (the
pinned embeddings file). So the validator computes it, and the proof carries
no new field (`fugal_subnet/head_odds.py`).

It must be the same integer on every host, because per-pair losses are summed
exactly and compared with a margin. A float sigmoid of a BLAS dot product is
not: `exp` is the platform's, and the sum depends on kernel, SIMD width and
FMA. So p, an integer in 0..10,000, is computed with no rounding that depends
on the host:

- each product w_i·h_i is one IEEE-754 multiply, elementwise (for float32
  inputs the product is exact in a double);
- the sum is `math.fsum`, the correctly rounded sum of its arguments in any
  order;
- no exponential is evaluated: z is compared with a table of 10,000
  thresholds, logit((k + 0.5)/10,000), built with `decimal` arithmetic and
  pinned by digest (`THRESHOLDS_SHA256`, in the consensus digest). A host
  that builds a different table raises instead of scoring.

Under protocol v4 a validator computes millions of these an epoch, so the v4
callers (`pair_odds_v4`, `pair_odds_v4_many`, `picks_and_odds_v4`,
`labels_v4.odds_on`) compute them many at a time (`head_odds.odds_matrix`,
`odds_grid`): every logit by float64 matrix products (any BLAS, any order,
any threads), with a proven bound E on its distance from the exact path's
logit (2u(n + 8)(||w||_1 ||h||_inf + |b|) doubled, plus 2^-50 |z| and an
absolute term for flushed subnormals; the proof is in `head_odds`). Where no
threshold lies within E of the float logit its count of thresholds is the
exact one; elsewhere (and wherever anything is not finite) the exact path
above computes it. So every integer is the exact path's by construction;
the v1-v3 path (`head_odds.head_odds`) is unchanged. Enforced by
`tests/test_head_odds_vectorised.py` (320,000 random cells, heads at the
10^6 limits and built to cancel, logits on and beside thresholds, which must
take the exact path, and the pinned embeddings file when present).

`HEAD_MAX_ABS_PARAM` (10^6) bounds a v3 head's weights and biases, checked
when the proof is verified (a head outside it is refused), and the embeddings
file is checked to hold finite values no larger than a unit vector's, so
every logit is finite. A constant row is not refused: it is a base rate, and
the score prices it at zero skill.

The pooled pairs and every head's odds are published in the reveal
(`exploration_pool`, `head_odds`), their hash is in `v2_state.odds_digest`,
and `v2_state` is the consensus view validators are compared on, so two
validators that pooled different pairs or computed one odds value differently
differ visibly in that epoch. A rebuild reads the published odds
(`v2_rebuild.pairs_from_reveal`, validated and bounded), so it needs neither
the heads nor the embeddings file.

`tests/test_head_odds.py`, `tests/test_v3_epoch.py`; `head_odds`,
`explore_pool` and `odds_seat` stages of `scripts/check_determinism.py`.

### I4 — every miner measures the models (v3)

In v2 every miner answers the same 15 exploration pairs, so the field
measures 15 pairs an epoch whatever its size. In v3
(`epoch_plan.exploration_plan_v3`):

- **A shared set** of `EXPLORE_SHARED_SIZE` (8) pairs, chosen as v2 chooses
  its whole set, the same for every miner. Miners answering the same pairs is
  what the cross-miner agreement check reads.
- **A private set** of `EXPLORE_PRIVATE_SIZE` (24) pairs per miner, drawn from
  the epoch nonce and the miner's hotkey (`exploration.private_nonce`,
  `slicer.select_private_explore`): disjoint from the scored slice and the
  shared set, on the scored slice's category mix, each sent to an entry drawn
  by the epoch's cost-aware shares (below) with the same per-miner nonce. A
  proof is bound to its hotkey, and the validator derives the same set from
  the hotkey it queried, so the proof check is still an exact match of what
  was assigned. A miner learns its set only when the epoch nonce exists.

**Cost-aware exploration, unbiased by weights** (`fugal_subnet/explore_weights.py`).
Drawn uniformly over the v3 menu (53 entries, answer budgets up to ~128k
tokens), exploration would charge a miner as much for a Fable 5.2 @max call
(~$5 at 128k) as for hundreds of cheap ones. So entry e is drawn with
probability pi_e = (1 - floor) * r_e / sum(r) + floor / M, with
r_e = (c_max / c_e)^alpha and c_e its expected dollars per call (pinned prices x
token means). `EXPLORE_COST_FLOOR` (1/4) keeps every entry at a quarter of a
uniform share or more; alpha is the most uniform of 0, 1/2, ... 2 whose
EXPECTED spend for a miner's 32 calls is within `EXPLORE_SPEND_CAP_USD`
($0.20). The questions take their entries by systematic sampling on the
share line (uniform shares give a round-robin), so each question's entry has
probability exactly pi_e. Each pooled pair carries w_e = 1 / (M * pi_e)
(`weight`, WEIGHT_SCALE units, in the reveal and the window file), and
`odds_score.brier_units` / `skill_units` multiply each pair's units by it:
under the sampling distribution E[w] = 1, so the seat's paired test estimates
what uniform sampling would have counted (Horvitz-Thompson), at a variance
cost bounded by w <= 1 / floor. Pair COUNTS (min_pairs) stay counts.
Per-entry statistics (the reference R's rate per entry and benchmark, the
single-model table) condition on the entry and take no weight. The cap is on
expected spend, deliberately: a rule that stopped at a realized total would
make an entry's chance depend on the draws before it, and the weights would
no longer undo the sampling. Everything is exact: Fraction costs, an integer
square root, integer shares and weights (I1; `explore_weights` stage of
`scripts/check_determinism.py`). `tests/test_explore_weights.py`.

The pooled pairs (`fugal_subnet/explore_pool.py`) are built the way a shared
grade is: failed calls dropped; one vote per coldkey per pair; the outcome
the median across coldkeys. Two rules bound what one operator contributes:

- **The cap.** An operator's private pairs are cut to `EXPLORE_COLDKEY_CAP`
  (36) an epoch, keeping those with the lowest HMAC of the epoch nonce, the
  coldkey and the pair, so it cannot choose which. Fifty hotkeys supply a
  twelfth of a twenty-operator pool, not most of it.
- **The plausibility check** (`private_implausible`). An operator whose
  private answers are more than `EXPLORE_PRIVATE_Z` (4) standard deviations
  from what the reference expects of those models on those kinds of question,
  in either direction, has its pairs left out of the epoch's pool. The
  expectation is built from EARLIER epochs only, and an answer counts only
  once the window holds `EXPLORE_PRIVATE_MIN_TRIALS` (50) pairs of its model:
  with no history the reference is one half, and every honest operator on a
  90% model would be thrown out for being right.

A flag, like the cap, only decides what enters the pool. It never touches the
flagged miner's own score: its head is still scored on everyone else's pairs.

**Accepted residual: a private pair usually has one voter.** Its outcome is
then that operator's attested answer: a real model call made inside its TD,
graded by the pinned grader. The operator cannot choose the pair, the reply or
the grade. It can make calls fail (dropped, and bounded per proof by
`EXPLORE_FAIL_MARGIN`), and an operator that controls where its TD's traffic
goes is the upstream-binding question I8 already answers. What a dishonest
operator could add is bounded by the cap and the check above.

**Accepted residual: published outcomes.** Every pooled pair is published, so
a head can memorise them. It is scored only on pairs drawn after it was
committed (next entry), and the pool it is drawn from is the whole question
pool times the menu, so a memorised pair almost never comes up again.

`tests/test_explore_private.py`, `tests/test_odds_seat.py`.

### I3 — the seat goes to honest, sharp odds (v3; from the odds seat block)

*Protocol v4:* a v4 epoch's seat is decided by `seat_v4`, not by this entry's rules (the net-value guard as described here, the senior bars, ghosts, the high-water marks): the entry "I3 — v4: the seat in three rules" (package S4).

**The property.** What is paid for is what the product serves: for any
question, each model's chance of answering it correctly. With that, any
trade between cost and quality picks correctly; a router that only names a
model cannot be used at any other price point.

**The score** (`fugal_subnet/odds_score.py`). On a pooled pair nobody chose, a
head said p and the model was right or wrong (y): its loss is (p − y)², the
Brier score, a proper scoring rule. Integer units throughout: p and y are in
0..10,000, a pair's loss is an integer, and 0.01 of Brier score ("one Brier
point") is exactly the paired test's unit, so `champion.paired_test` is used
unchanged with a margin in Brier points.

**The reference R** is what a head that does not read the question can say:
each model's success rate on each benchmark, from the pooled pairs of the
OTHER epochs in the window (leave one epoch out), shrunk toward the model's
overall rate with strength `ODDS_REF_PRIOR` (20). A head's **skill** is how
much lower its loss is than R's on the same pairs. A table of rates has about
zero skill by construction (`test_reference_skill_gate`).

**The rules** (`champion._challenge_odds`, `seat_step` with
`SeatParams.odds`):

- **Take.** All of: the challenger's odds beat the champion's by
  `BRIER_MARGIN` (0.1 Brier points) at `CHAMPION_CONFIDENCE`, on at least
  `ODDS_MIN_PAIRS` (1,500) pairs both were scored on; its odds beat R (the
  same test, no margin); its net value on the scored questions has a lower
  bound above −`NV_NONINFERIORITY` (0.5) points, so the new champion is not a
  worse router; and the accuracy gates and burn-in as before. Fresh-data
  confirmation applies as for net value, on `ODDS_CONFIRM_PAIRS` (1,500)
  pairs drawn after the first pass.
- **Hold.** A seated head loses the seat when R's odds beat its own on the
  window's pairs by that same test (no margin). A test, not a point estimate:
  a head whose skill is near zero would otherwise lose and regain the seat on
  noise, and an epoch without a champion burns the miner share.
- **First.** An empty seat goes to the highest measured skill among heads
  with at least `ODDS_MIN_PAIRS` pairs, odds for every menu entry, and skill
  over R that is significantly positive: the one-sided test with no margin
  that a challenger's odds pass against R, at `CHAMPION_CONFIDENCE`. Until
  the v3 review (2026-11-16) a point estimate of skill ≥ 0 was enough, so a
  head with no skill could fill the seat on noise and then hold it until R
  beat it significantly (`test_an_empty_seat_is_filled_on_odds_only_by_significant_skill`).
- **Senior bars** (the copy rule) use the same test.

**Fresh pairs only.** A head is scored on the pairs of epochs in its current
unbroken run. It was committed on chain before each of those epochs' nonces
existed, so it cannot have been fitted to their outcomes; earlier pairs are
published history and are never read for it
(`test_a_head_is_scored_only_on_pairs_from_its_own_run`).

**A head gives odds for every menu entry.** A head whose rows do not cover
the menu is published with no odds at all (every pair -1,
`v2_epoch._pool_and_odds`), a pair whose model a head has no row for is
scored as certainly wrong (`odds_score.head_odds_on`), and a head with any
such pair is not eligible for the odds seat: it cannot take, confirm, fill
or hold it (`champion._no_full_menu`, stated in its reveal detail). Until the
v3 review (2026-11-16) a missing row was scored at R's odds. R is fitted on
the window's outcomes, so a copy of the champion with its weakest row
removed beat the champion with no skill of its own
(`test_a_copy_of_the_champion_with_a_row_removed_does_not_take_the_seat`).
R stays what heads are compared against, never what fills a head's gaps.

**V is pinned in dollars from v3** (`CHAMPION_VALUE_PER_CORRECT_USD`, 0.49:
what the v2 rule gave on the day it was pinned), so the menu can change, the
former anchor model included, without moving the exchange rate between
accuracy and cost.

**Accepted residual: the seat can be empty.** If no head's odds beat a table
of rates, no head takes an empty seat, and the miner share burns until one
does. That is the rule doing what it says; it is the reason the odds are
published for every head from the v3 block, before they decide.

**Accepted residual: published odds.** Every scored head's odds on every
pooled pair are published, so a head can be fitted to another head's
published odds without its bytes. A faithful copy has no edge over the head
it copies, so it does not take the seat from it (the margin, and
confirmation); a copy that drops rows is not eligible at all (above); the
copy rule's ownership is by exact hash, as before. A copy that ALTERS rows
gains only where its own odds are better, which is real skill.

`tests/test_odds_seat.py`, `tests/test_v3_epoch.py`.

### I9 — the single-model table is measured, published, and decides nothing (v3)

Every v3 reveal carries `single_model_table` (`fugal_subnet/single_model.py`):
per model, from the window's pooled pairs, its accuracy weighted to the
scored mix, its mean attested tokens and its spend per question at the pinned
prices. A model with fewer than `SINGLE_MODEL_MIN_PAIRS` (300) pairs is not
listed: it is never assumed to be perfect, or anything else, until measured.
The table is a diagnostic. No seat and no weight reads it, because a
per-model estimate on a few hundred pairs is too noisy to gate a payout on
and a gate that failed closed would empty the seat. It is also where the next
release's token statistics and menu pruning come from, at no cost to anyone.

### I1/I4 — the v3 pool: what is in it, what is left out, and what pins it (v3)

`loader.load_pool(3)` is the v2 sets (v2's IFEval mapping replaced by v3's), the
v3 sets (`v3_sets.LOADERS_V3`) and the code sets (`code_sets.LOADERS_CODE`), then
two explicit exclusion steps from `fugal_subnet/benchmarks/exclusions_v3.json`,
each counted in the manifest (`exclusion_counts`):

1. **RouterArena.** RouterArena is an evaluation-only set: routers trained on its
   questions are rejected. Every pool question whose text matches one of its
   8,400, and the LeetCode problems it takes from LiveCodeBench (by slug), are
   left out, so the subnet never trains on the exam it will be measured on.
2. **All-fail.** Questions every graded model failed on random v2 exploration
   calls, with at least four models and two strong ones failing, are left out:
   most are wrong answer keys, which no router can learn and the Brier score
   punishes as noise.

**Code questions are a pure function of pinned inputs.** `code_sets` turns each
source's rows into candidates without running anything; the pinned keep-list
`code_keep_v3.json` (built by `scripts/build_code_keep_v3.py`, which runs the
sources' reference solutions in the grader's own sandbox) names the problems and
test indices kept. Nothing executes at load time.

**The v3 manifest hashes every field a grader reads** (`loader.content_hash_v3`):
the id, prompt, gold, checker id, benchmark and the checker parameters
`build_grader_task` passes on (constraints, code tests, function names,
tolerances). `exclusions_v3.json` and `code_keep_v3.json` are also pinned by
sha256 in `check_safety_invariants.py` and recorded in the manifest.

**Categories** (`config.CATEGORY_TARGETS_V3`): knowledge .20, hard .20, math .10,
instruction .15, everyday .15, easy maths .05, code .15. `tests/test_pool_v3.py`
holds that the 2,500 questions with the highest share of net value (what a head
can memorise) carry at most 15% of it.

**Grading identity.** Commitments, reveals and the consensus digest carry
`fingerprint.grader_hash()`, which names both `graders.py` and `graders_code.py`.
A miner's harness grades a code question only after `sandbox_selftest()` passed
(`harness.require_code_sandbox`), checked before any model call; the miner
refuses to start on a pool with code questions if it fails.

### I8 — a v3 menu entry is a pinned request (v3)

From v3 a menu entry's id is `<model>@<effort>` when a model is offered at
more than one reasoning effort. The id is what a head has a row for and what
prices, the token manifest and every reveal are keyed on; what goes on the
wire is the entry's request: the provider's model id, one reasoning setting,
the answer budget and a provider order with fallbacks forbidden
(`routing_protocol.request_for`, `validate_menu_v3`). The harness sends it as
pinned, with one shared system prompt (`config.HARNESS_SYSTEM_PROMPT_V3`), so a
model is measured the way it is called. The table is part of the measured image
and of the consensus digest, like v2's.

**The shared system prompt is consensus text.** Every v3 call carries it, so a
byte change moves every v3 grade and every token mean. It is pinned as
`SYSTEM_PROMPT_V3_SHA256` in `scripts/check_safety_invariants.py` (an empty
prompt also fails) and ships in the measured image. The product (fugal-core)
must send the same text, or the subnet measures models under a prompt users
never get. It may not fight a graded answer format: fugal-core's "lead with the
answer, then supporting detail" was dropped because `numeric_final` reads the
last number and `letter_mcq` lost replies that open with a bold letter and then
explain; the v3 text says a format the request asks for takes precedence.

### I7 — verified heads are published by hash (operational; v0.6.1)

A reveal names every verified head by its sha256 (`head_hashes`) and
publishes how it routed and, from v3, its odds; the bytes themselves reached
only the validators that queried the miner. The validator that publishes
reveals now publishes the bytes too (`fugal_subnet/head_publisher.py`), so
the product, or anyone, can fetch the champion's head from a public place and
check it against the reveal and the miner's on-chain commitment. The root
does this by default; any validator with a reveal bucket may
(`FUGAL_PUBLISH_HEADS`).

**What is published when.** Every verified head is published, at one of two
times:

- a head that **holds or has held a seat** (the reveal's seat: the champion,
  the former champions in its history, a champion's ghost; a challenger
  awaiting confirmation is not one) is published with the reveal that says
  so, at that reveal's hold;
- **any other verified head** is published once it is
  `FUGAL_PUBLISH_HEADS_AFTER_EPOCHS` epochs (default 32, about 38 hours) past
  the epoch it first verified in on the publishing validator: with the reveal
  of that epoch, or the first one published after it, whether or not the head
  is still served. So a head is measured for that long before its bytes are
  public, and the top result is public as soon as it is the top result.

`0` publishes every head with the first reveal that lists it. The variable is
operational, like the switch. A reveal's sidecar names the hashes of that
reveal that are not due yet (`not_yet_due`, each with the index of the epoch
from whose reveal it is due) instead of leaving them out
(`test_a_head_that_never_held_a_seat_waits_the_hold_after_it_first_verified`,
`test_a_head_that_holds_or_has_held_a_seat_is_public_with_the_reveal`,
`test_a_held_head_that_stops_being_served_is_still_published_when_due`,
`test_over_many_epochs_with_a_hold_nothing_is_early_and_nothing_due_is_missing`).

    gs://<reveal bucket>/heads/<netuid>/<sha256>.npz      the bytes the miner served
    gs://<reveal bucket>/<netuid>/<epoch_id>/heads.json   beside the reveal: where each hash is

**It is not consensus, and nothing consensus moves.** No score, weight, seat
decision, rebuild or follower reads a published head or the sidecar. The
locations are in a sidecar and not in the reveal because reveals are what
validators are compared on: a field present only on validators that publish
heads would read as a divergence. With the feature on or off an epoch's
commit hash, its `consensus_digest` and the reveal file itself are byte for
byte the same, and the switch is classified operational
(`tests/test_head_publisher.py`:
`test_the_commit_hash_the_digest_and_the_reveal_are_identical_with_the_feature_on_and_off`,
`test_the_switch_does_not_move_the_consensus_digest_or_the_commit_hash`).
Head objects are kept outside the `<netuid>/` prefix: followers list that
prefix every epoch within a page limit (`reveal_sync.list_reveals`), and how
many distinct heads exist is decided by miners.

**A head is never public before the reveal that scores it.** An epoch's heads
are uploaded only after that epoch's reveal has its `.published` marker and
the epoch is past the reveal's hold (`reveal_publisher.delay_epochs_for`;
both conditions are checked by the head publisher itself), and only the
hashes that published reveal lists. A head first verified in epoch `k` is
therefore public no sooner than reveal `k` is, and later than that unless it
holds a seat (above). The epoch a head first verified in is recorded when it
enters the outbox and is not moved when the head is seen again; a head with
no record is not assumed to be old
(`test_a_head_is_not_public_before_its_reveal_is`,
`test_only_hashes_a_published_reveal_lists_are_uploaded`,
`test_the_first_verified_epoch_is_kept_and_a_head_without_one_waits`).

**Only verified bytes, within the caps (I2).** The outbox is filled from the
same `verified_heads` the reveal's `head_hashes` come from. The sha256 is
recomputed when a head enters the outbox and again before upload,
`HEAD_MAX_BYTES` is applied both times, a file that fails is removed, and a
head is never parsed on this path. Objects are created only if absent, so one
validator cannot replace another's object, and they carry no metadata beyond
their name. Heads verified before the feature was switched on are not
uploaded from the private archive (`FUGAL_HEAD_ARCHIVE_DIR`); they are
published only if a miner serves them again, and for a head that holds no
seat the hold then counts from the first epoch it verified in after the
switch. The outbox is bounded (`SPOOL_MAX_HEADS`, 4,096); past it the heads
seen longest ago are dropped and are not published unless served again.

**It cannot cost an epoch (I6).** Uploading is the last step of an epoch,
after the weights are set, the reveal is published and the state is saved. It
runs in a worker thread under a time budget (`PUBLISH_BUDGET_S`, 120 s). A
store that fails, is slow or never answers produces a warning; unsent heads
stay in the outbox and the epoch stays open for `RETRY_EPOCHS` (20) epochs,
and a head that is still served is kept again every epoch and goes up with a
later reveal (`test_a_failing_store_costs_nothing_and_is_retried_on_a_later_epoch`,
`test_a_hanging_store_never_holds_the_epoch_longer_than_the_budget`).

Under protocol v4 heads are files as they are under v3, and the step is the
same one: the root's v4 epoch spools the heads it verified and publishes the
due ones last, after its reveals and saved state (`tests/test_v4_loop.py`
checks that every head the published v4 reveals list is in the store by
its hash, with its sidecar, and no other head is).

**Readers do not trust the store.** A fetched head must have the sha256 the
reveal names (which is the object's name and the miner's commitment) and must
be loaded with pickle disabled, `np.load(..., allow_pickle=False)`, within
the size limits (`head_eval.load_head_from_npz`). `reveal_sync.fetch_head`
fetches and checks the hash. The reveal itself is checked against the
publishing validator's on-chain commitment, as before.

**What changes for miners.** Before this, the bytes of a head were held by
its miner and by the validators that queried it; what was public was its
hash, its routing and its odds. Now every verified head becomes public: with
the reveal (one reveal hold) once it holds or has held a seat, otherwise
`FUGAL_PUBLISH_HEADS_AFTER_EPOCHS` epochs after it first verified. The seat
rules are unchanged and are what applies to a head made from published
bytes: the same bytes under another coldkey are an exact copy and are
ineligible; different bytes are a different head, scored only on pairs drawn
after it was committed, which takes a seat only by beating every senior seat
holder by the margin and gains only where its own odds are better. The
accepted residuals recorded above for published routing ("a champion kept
offline") and published odds are to be read with this: a copy can now be made
from the bytes rather than fitted to what was published.

### I8 — v4 entry rules and signed lists (built ahead of v4; nothing reads them before a v4 activation block)

Protocol v4 (`docs/decisions/LIVE_MENU_V4.md`) moves the menu out of the image
and into published state, so the image carries the **rules** an entry must
pass instead of the entries. The first piece is in the tree and inert:
`fugal_subnet/menu_rules.py`. No v1-v3 code path imports it, and no release
has set a v4 block. This entry records what it must keep true when the rest
of v4 is wired to it.

1. **A rule's verdict is a function of its arguments.** `check_entry`,
   `check_menu` and `check_proposal` read no clock, no network and no
   environment variable, and their constants are compiled, not
   env-overridable. The same entry, list and state view give the same
   `Refusal` (code and detail) on every node, because the refusal of a
   proposal is published in reveals. Each constant has one definition: the
   rules' (`MAX_ANSWER_TOKENS`, `MENU_MAX_HOSTS`) here, the state's
   (`MENU_CAP`, `MENU_MAX_PROVISIONAL`, `MENU_LAG`, `ENTRY_SHIELD_EPOCHS`) in
   `menu_state`, and a test holds that neither module restates the other's.
   A new proposal and an entry already on the menu differ in one rule only:
   a proposal needs every pinned host listed with an answer limit
   (`check_request`, `check_proposal`), while an entry is limited by its
   pinned hosts that are still listed, provided one is (`check_entry`).
2. **A list is trusted only through `verify_signed_list`.** It checks, in
   process and offline, an OpenSSH signature over the list's exact bytes:
   namespace `fugal-list@fugalai.com`, a key that
   `fugal_subnet/signed_lists/allowed_signers` lists for that namespace by
   name, Ed25519 over SHA-512. The check is not delegated to an installed
   `ssh-keygen`: a verdict that depended on each node's OpenSSH would be a
   consensus input nobody pinned. `cryptography` is pinned exactly, for the
   reason given under "why `cryptography` is pinned".
3. **One content, one byte string.** A list is refused unless its bytes are
   the canonical encoding of its content, with no repeated key or item, so
   its sha256 names it and two parsers cannot read it differently.
4. **Serials only go up.** A list is adopted only above the serial held;
   serial 0 is a draft and is refused whatever signs it. The kind of list is
   inside the signed bytes, so a device list is never a menu allowlist.
5. **The list signers are a trust root.** They are a byte-identical copy of
   `deploy/keys/allowed_signers`, pinned in `menu_rules.LIST_SIGNERS_SHA256`
   and in `scripts/check_safety_invariants.py`, and inside the measured image.
   Changing who may sign a list is a release and a new image.

Enforced by `tests/test_menu_rules.py`, `tests/test_signed_lists.py` (which
holds the verifier to OpenSSH's own verdicts on real `ssh-keygen` output) and
`check_safety_invariants.check_signed_lists`
(`tests/test_signed_list_safety.py`). The menu's own two functions call the
rules themselves (`menu_state.step` and `menu_state.menu_for_epoch`, the I1
entry above), and the `menu_derivation` determinism stage runs them. The TD
reaches its menu and files its proposal through them (the next entry, W3).
Not yet enforced, because the code does not exist yet: that the validator does
the same (work package W4).

### I2/I5/I8 — the v4 TD runs on its menu, reads the listing, and attests what it was billed (built ahead of v4; nothing reaches it before a v4 activation block)

Work package W3 of `docs/decisions/LIVE_MENU_V4.md`: the miner's side of
protocol v4, in `fugal_subnet/tee/td_v4.py`, `fugal_subnet/tee/endpoint_reads.py`
and the protocol v4 path of `tee/harness.py` (`run_benchmark(protocol_version=4,
v4=...)`). No release sets a v4 block, the miner's `main()` never selects
protocol 4, and the v1-v3 path imports none of the v4 menu modules
(`tests/test_harness_v4.py` checks the import graph). What must stay true:

1. **The TD runs an epoch on the menu its state names, or on none** (I8).
   Before any model call or listing read, the harness reads the epoch's menu
   through `menu_state.menu_for_epoch` against the committed hash, from bytes
   of any source, and then applies the compiled rules to every entry and
   every proposal itself (`td_v4.check_menu_in_td`; a state that names no
   signed list must be the pinned seed). A committed menu the reader refuses
   is carried, as on every node, and checked in the TD under the list the
   menu it holds names (`V4EpochInputs.held_allowlist`, which the session
   picks itself), never under one the refused bytes name. A menu the TD
   cannot check
   (`MenuUnavailable`: no bytes for the hash, or not the list the menu names)
   or that fails the rules inside the TD (`MenuRejected`: an operator-held
   menu with a forbidden entry) ends the epoch with no call and no proof. The
   lists themselves, lab and host and (for a menu that newly names one)
   device, are trusted only through `menu_rules.verify_signed_list`. Bytes
   that carry the committed hash reach the reader whatever their size, so a
   document over `MENU_MAX_BYTES` is refused and carried in the TD exactly
   as on every node, never treated as missing.
2. **What goes on the wire is the entry's named fields** (I8): `model`,
   `reasoning`, `max_tokens`, and `provider` with the pinned order and
   fallbacks forbidden (`td_v4.wire_request`, equal to `menu_state.request_for`
   for an entry), plus the harness's `messages`. Every request is checked for
   exactly those keys before it is sent.
3. **The listing read is bounded and keyless** (I2, I6). One GET per model
   under the TD's one base URL, with no key, the model id checked before it
   enters the path, no redirect followed, the body capped and the read held
   to a deadline (`runtime.fetch_endpoints_page`). A page is parsed strictly
   (`endpoint_reads.parse_listing`): size, endpoint count, one entry per host,
   string shapes and number ranges; prices are decimal strings converted to
   integer picodollars with integer arithmetic. A read that fails leaves no
   record (no vote) and the epoch goes on.
4. **Billed cost is read exactly** (I1). `usage.cost` is read from the
   reply's own text, not through a float, as integer nanodollars rounded half
   up (`runtime.billed_nanodollars`); the serving host is the provider the
   reply names, bounded. Both are attested per result. Protocol v5 read the
   billed cost as a vote's cost; from v5.1 a vote costs the menu price of its
   attested tokens and the bill decides nothing ("v5.1: a vote's cost").
5. **A TD measures no proposal; a provisional entry's calls are bounded**
   (I3, I5, I6). There is no measurement in a v4 proof and no spending
   ceiling: a proof that carries a proposal, or a result with
   `measure_for`, is refused as it is read (`proof.BenchmarkProof.from_dict`).
   A provisional entry is called like any other (its exploration draw,
   aimed first at it in its join epoch), with three limits of the TD's own
   (`harness._call_all_v4`): each call asks the proxy for
   `PROVISIONAL_CALL_DEADLINE_S` (300 s, shorter than any entry's own; the
   proxy honours only a shorter deadline, `runtime._shorter_deadline`), a
   failed call is retried once, and no call starts once
   `PROVISIONAL_BUDGET_S` (1200 s) has passed since the epoch's calls began;
   a call not made is reported failed. An entry whose price on the TD's own
   listing read is more than four times its menu price is not called
   (`td_v4.overpriced`). Validators leave every provisional call out of
   the exploration failure bound, the outage rule and the health counts
   (`menu_inputs`), so a slow or broken new host moves only its own gates.
6. **A TD that starts or falls behind does not replay history** (I6).
   `td_v4.V4Session` starts each epoch's walk from the first of: the last
   menu it accepted (kept in memory and as `<state dir>/menu.json`, its
   canonical bytes), when at most `RESUME_MAX_EPOCHS` old; the menu the
   root's newest reveal says its epoch ran on (the reveal verified against
   the root's commitment read pinned at the epoch's boundary, its `menu`
   field's bytes against the hash, the compiled caps and the rules in the
   TD: `menu_publish.read_root_anchor`); the operator's anchor
   (`--v4-anchor`); the kept menu however old; the seed. It then walks
   forward with the full reader checks. Each pinned commitment read is
   kept, and the epoch's own menu is kept when it is read, so a node that
   serves only recent blocks costs at most the epoch whose older boundary
   it cannot read; the session never goes on from a menu it could not
   verify. The miner connects with the archive and fallback endpoints the
   validator uses (`FUGAL_ARCHIVE_ENDPOINTS`, `FUGAL_FALLBACK_ENDPOINTS`).
   **How far back a v4 node reads, pinned.** Every v4 chain read (the
   published set's commitment reads, the menu walk and the join pointer,
   the window fill's reveal hashes, the root's join read at B, the TD's
   anchor) goes through the neuron's one `bt.Subtensor`, built with the
   archive endpoints, whose connection switches to the archive when a node
   answers that a block's state is discarded (the real-chain rehearsal's
   "the localnet node refuses, the archive serves"). Steady state: at most
   one epoch back (the current boundary, B). After missed epochs, where a
   read of an old boundary fails as pruned (`memo_sync.is_pruned`, told apart
   from a transient failure, which still raises as before), the published
   set re-anchors once on the root's newest snapshot named by the current
   commitment (`ChainSet.advance_to`), and a validator's menu walk on the
   menu the root's newest reveal names (`MenuNode._anchor`, the TD's
   anchor rule, held to the caps and the compiled rules): each needs pinned
   reads `memo_sync.ANCHOR_HISTORY_EPOCHS` (3) epochs back; when even that
   fails the set is `PublishedUnavailable` (no proof checked or made that
   epoch) and the menu unavailable, saying an archive endpoint is needed,
   and the next epoch tries again from a newer anchor. Across the v4
   activation (no snapshot named yet) the set is read from the release's
   seed, up to `PUBLISHED_V4_SEED_MAX_AGE_EPOCHS` (150) epochs back: an
   archive. A node on a full-history endpoint never re-anchors and reaches
   the same states as before (tests/test_memo_sync.py,
   tests/test_menu_publish.py, tests/test_v4_pruned_loop.py).
   Trust: an anchored TD takes the root's word for the menu its newest
   reveal's epoch ran on (the same root whose commitments name every
   menu); the menu is still held to the caps and the compiled rules.
7. **A TD applies the root's join delta as every node does.** The epoch's
   menu is the base menu (the committed or carried one) with the entries of
   the delta the root's join pointer names at the boundary
   (`td_v4.epoch_menu`, `chain_proposals.check_delta` on the delta's own
   contents); no pointer, a pointer to no joins, or a delta the check
   refuses is the base menu. A TD without the bytes of a named delta has no
   menu (no proof), like one without a committed menu's bytes.
8. **A v4 field never changes an earlier proof** (I1, I7). Each v4 field
   (`menu_hash`, `endpoint_reads`; per result `provider_cost`, `served_by`)
   is hashed and serialised only when present,
   bounded, and has one encoding. A v1, v2 or v3 proof keeps its bytes and
   its `content_hash` (pinned at their pre-v4 values), and the largest v4
   proof fits `PROOF_JSON_MAX_LEN`. A proof whose `routing_protocol` names a
   v1-v3 namespace is read as before the fields existed: its v4 keys are not
   read at all, so a validator on this release and one on the release before
   reach the same verdict on it whatever such keys hold.

Enforced by `tests/test_proof_v4_fields.py`, `tests/test_endpoint_reads.py`
(every page of the committed listing snapshot, and hostile pages),
`tests/test_runtime_v4.py` (a loopback upstream: redirects, oversize, deadline,
no key), `tests/test_harness_v4.py` (including a run through the real proxy),
`tests/test_td_v4_session.py` and `run_miner_attacks.py` (v4 proof fields,
listing pages, menu bytes). The validator's side of these checks (the v4
fields required, the namespace against the epoch's menu) is the entry
"I1/I3/I4 — a v4 proof is checked against the epoch's
menu" below. Not yet enforced, because the code does not exist yet: the
slice mix (W8), which the harness takes through `td_v4.V4Plan`. The exploration a
TD runs is W5's draw on the epoch's menu alone (`td_v4.exploration_v4`,
`epoch_plan.explore_shares_v4(state)`).

### I8 — a TD miner's own v4 options cross the attested channel, checked at the boundary (built ahead of v4; nothing reaches it before a v4 activation block)

A miner in a TD reads nothing of its own from its compose: the frozen compose
is every miner's, its hash is the approved identity, and it allows no
environment (`allowed_envs: []`, I8 above). Its two v4 options, the
proposal it serves and commits (`FUGAL_V4_PROPOSAL`) and whether it answers
the scored questions (`FUGAL_V4_SCORED`), therefore join `ALLOWED_FIELDS` as
`v4_proposal` and `v4_scored` (`tee/v4_options.FIELDS`), strings, each
optional. (A spending ceiling was an option of v4 drafts; with no proposer
measurement there is none, and the field is refused as unknown.)

1. **Checked at the boundary, whole.** `provision.validate_payload` checks
   each value with `tee/v4_options` before the store keeps anything, on the
   operator's side before sending and in the TD on receipt, and refuses the
   whole push when one fails, naming the option and the rule, never the
   value. A proposal: printable ASCII, at most `MAX_PROPOSAL_CHARS`, JSON
   with no key twice and no NaN, exactly its four keys, and every compiled
   entry rule that does not depend on a list (`menu_rules.check_request`:
   the model's form, the reasoning setting, at most two hosts, none twice,
   no service tier, one quantization). It is not checked against a signed
   lab and host list at provisioning, on either side: lists change without
   a release, so a lab or host a newer signed list adds can be proposed from
   an image that predates it. The list check is the root's, at admission
   (item 2). Scored: `auto`, `on` or `off`. A field sent twice in the sealed payload is
   refused (`unseal`), for every field.
2. **Their effect is the option's and nothing else.** None is an input of the
   grader, the pool, the slice, the menu or the cost model. The miner serves
   the proposal as a document (`chain_proposals.ProposalDoc`, over the
   `FugalProposalSynapse`) and commits its hash beside its head in one
   transaction; the root admits it only under the signed list in force at
   that boundary (`chain_proposals.admit`). Where the image ships a list,
   the READY line says whether that list allows the proposal and why not
   (`v4_options.listed_refusal`, informational); the scored mode is visible
   in every proof (`scored`). The compose hash and the image do not depend on them.
3. **One source, one push.** The miner takes them from the push only under
   `--await-provisioning` and refuses to start when one is also set on its
   own command line or environment (`neurons/miner._v4_pushed_options`). The
   TD takes one push per start, so changing an option is a stop/start and a
   new push.
4. **The channel before v4 is unchanged.** A push without them is the push
   before v4, accepted by the old receiver; the new receiver accepts the old
   push and the miner runs with no proposal and `auto`. An old
   receiver refuses a push that carries one, as an unknown field.

Enforced by `tests/test_td_v4_options.py` (every rule, the real receiver,
the miner's resolution, both directions against the v0.6.0 module where the
checkout has its tag), `tests/test_provision_schema.py` (the allow-list
literal), the `v4 option:` cases of `fugal_subnet/attacks/run_tee_attacks.py`,
and the release gate (`check_safety_invariants --release-v4`,
`_td_option_gaps`): every `FUGAL_V4_` option the miner reads, other than the
two with an image default, must map to a field in `v4_options.FIELDS`, be in
`ALLOWED_FIELDS`, have a parser in `v4_options.PARSERS`, and be handed on and
applied by the miner's provisioning path; a new option without that path is a
blocker (`tests/test_release_gate_v4.py`).

### I4/I5 — v4 exploration measures every entry, and each pair is weighted by its own draw (built ahead of v4; nothing reads it before a v4 activation block)

v3's exploration (the I4 entry "every miner measures the models") draws dear
entries at a quarter of a uniform share, so on a 60-entry menu a dear entry
collects about one pair an epoch. Protocol v4
(`docs/decisions/LIVE_MENU_V4.md`, section 8, at the sizes of
`docs/decisions/SEAT_MINIMAL_V4.md`, sections 5.3 and 8: the owner's label
budget of 112 calls a hotkey-epoch) drops v3's shared set and draws each
miner's private set in a cost-aware part and a coverage part. The code is in
the tree and reached only with protocol version 4
(`epoch_plan.exploration_plan(4, ...)`, `explore_shares_v4`,
`exploration_plan_v4`; `explore_weights.plan_shares_v4`):

- **No shared set** (`EXPLORE_SHARED_SIZE_V4` = 0; v3's `EXPLORE_SHARED_SIZE`,
  8, is read by v1-v3 only). Its only reader was the cross-miner agreement
  detector, and a pair every operator voted on judges no head (SEAT_MINIMAL_V4
  2.3 item 33).
- **Cost shares** are v3's rule on the epoch's menu state's measured costs
  (`menu_state.costs`), with `EXPLORE_SPEND_CAP_USD_V4` ($0.55) over the
  calls they draw: the cost-aware part (`EXPLORE_COST_AWARE_SIZE_V4`, 68)
  and the shared set (none).
- **Coverage shares** (`explore_weights.coverage_draw`, 44 calls):
  d_e = max(0, 100 - n_e), with n_e the entry's exploration pairs (never a
  proposer's measurement pairs) in the window as published `MENU_LAG` epochs
  back, read from the epoch's menu (`MenuState.explore_pairs()`, which
  `explore_shares_v4(state)` reads and nothing else); f = min(1, sum d / 1,400); q_e = f d_e / sum d + (1 - f) / M; then
  pi_e = t q_e + (1 - t) / M with t the largest value in [0, 1] whose
  expected spend is within `EXPLORE_COVERAGE_SPEND_CAP_USD_V4` ($1.10). When
  uniform coverage alone costs more than the cap, no t meets it and t is the
  end with the lower expected spend.
- **The split.** A miner's 112 private questions are drawn as v3 draws its 24,
  then ranked by HMAC(its exploration nonce, the question id): the first 68
  take entries by the cost shares, the rest by the coverage shares
  (`exploration.private_parts`, `coverage_nonce`).

**Weights stay exact inverse probabilities (I1, I3).** A shared pair (none
under v4; the table is kept, and pooling refuses a pair answered in both
sets) carries v3's weight, 1 / (M pi_cost). A private question is in the
cost-aware part with probability 68/112 whatever its benchmark (the split is
keyed on its id alone), so its entry was drawn with
pi_private = (68 pi_cost + 44 pi_cov) / 112 exactly, and a private pair
carries 1 / (M pi_private). Weighting a private
pair by its part's probability alone would not be unbiased: a coverage part
can give an entry probability zero (f = 1 and the entry at target), and two
miners can answer the same pair from different parts. Every probability is a
Fraction and every share an integer (`exact_shares` puts the coverage
probabilities over their common denominator, so the cap holds exactly). No
weight exceeds 112 / (68 x 1/4) = 6.6; at the W0 replay's measured costs the
largest is 4.8 (the dearest entry at target while the others are short) and
in steady state the design effect of the pool is 1.11 against v3's 1.31.

**Spend (I5).** A miner's expected exploration spend is at most $0.55 for the
calls drawn by the cost shares and $1.10 for the coverage part, whenever the
menu's uniform cost allows each cap to be met (v3's cost-aware cap has the
same limit: with no exponent within it, the largest exponent is used). That
and its VM is the whole bill of an odds-only miner (the scored questions
off, the default for a head that does not hold the seat: the S3 entry
below); the scored questions add about $4.65 an epoch, only in the epochs a
miner answers them.
Both caps are on expected spend, for the reason v3 gives: a rule that stopped
at a realised total would make an entry's chance depend on the draws before
it, and the weights would no longer undo the sampling. At the replay's costs
(W0's model re-run on these sizes, SEAT_MINIMAL_V4.md 5.6) the cost-aware part
costs $0.35, uniform coverage $0.43, the steady state $0.78 an epoch
(0.67-0.91), and the dearest entry joining costs $1.15 at its worst epoch:
its damped draw ($0.81 of coverage) is under the cap, which at these sizes
binds only when a dozen or more of the menu's dearest entries are short at
once.

The validator pools a pair with the weight of the set it was drawn in:
`explore_pool.pool_pairs(weights=SharesV4.shared_weights(),
private_weights=SharesV4.private_weights())` gives a pair on a question of
the miner's private set (`verify.V4Expected.private_ids`) the private
mixture's weight and any other the shared set's, and refuses a pair answered
in both sets (every node draws them disjoint). `explore_pool.coldkey_cap(4)`
is `EXPLORE_COLDKEY_CAP_V4` (168, 1.5 private sets). Without `private_weights`
pooling is v3's, byte for byte.

n_e is each entry's `explore_pairs`, published in the epoch's `MenuState`
(`MenuState.explore_pairs()`, which `epoch_plan.explore_shares_v4(state)`
reads and nothing else; measurement pairs never count). The validator's
epoch passes both weight tables and `coldkey_cap(4)` to the menu step's
pool (`validator._v4_pool`) and to the seat's (`validator._v4_odds_input`).
The sets are drawn on the pinned v4 mix (the next entry).

**Not yet enforced, because the code does not exist yet:** the v4 constants
are compiled and not yet in the consensus digest (W11 adds them at
activation).

Enforced by `tests/test_explore_v4.py` (the sizes and caps, probabilities,
exact weights as a property test, the damping and the cap on the replay's
worked cases, v3's weights against every weight published in reveals
e00026466..e00026489), `tests/test_v4_budget.py` (section 8's sizes end to
end),
`tests/test_explore_pool_v4.py` (each set's weight on a pooled pair, the v4
cap, and v3's pooled rows under every published v3 weight, pinned before the
v4 tables were added), the `explore_shares_v4` stage of
`scripts/check_determinism.py`, and its v4 input stage, which stops unless
every pooled pair weighs its own set's table and some private pair weighs a
private weight that differs from the shared one.

### I1/I3/I4 — a v4 proof is checked against the epoch's menu, and the menu step's inputs are votes of operators (built ahead of v4; nothing reads it before a v4 activation block)

Work package W4 of `docs/decisions/LIVE_MENU_V4.md`, its verification and
aggregation half: `verify_proof(protocol_version=4, v4=...)` in
`fugal_subnet/tee/verify.py`, and `fugal_subnet/menu_inputs.py`. No release
sets a v4 block, and nothing on the v1-v3 path imports `menu_inputs`,
`menu_state` or `td_v4` (`tests/test_menu_inputs.py`,
`tests/test_harness_v4.py` check the import graph). What must stay true:

1. **A v4 proof is judged against the epoch's menu and nothing the miner
   says about it** (A7). `verify.expected_v4(MenuState(E), ...)` gives one
   hotkey's `V4Expected`: the menu and its hash, the exploration the nonce,
   the hotkey and the menu's shares assign (the shared set, the cost-aware
   part, the coverage part, aimed first at the entries that joined
   provisional in E: the TD's own `td_v4.exploration_v4`). Under protocol 4
   `verify_proof` requires it (a caller error otherwise) and refuses a proof
   whose `menu_hash` is not the epoch's, whose namespace is not
   `identity_v4` of it, or that carries no `endpoint_reads`; a scored route
   to an id off the menu; exploration that is not exactly the assigned set;
   a proposal or a measurement in the proof (refused as it is read); a
   scored set that is not the
   whole slice or none, or that disagrees with the proof's `scored` field
   (the S3 entry below); and a head with no row on the menu. v1-v3 proofs
   are verified as before.
2. **One coldkey is one voter.** Every vote and count an operator could
   inflate with hotkeys is taken per coldkey, the coldkey being the one the
   chain names for the proof's hotkey (`menu_inputs.VerifiedProof`; no proof
   field names one). The endpoint vote (section 7.1): per coldkey, its
   hotkeys' reads of a host are one vote (listed when at least half read it
   listed, then the median of their values); across coldkeys the host is
   listed when at least half vote it listed, `voters` is then the coldkeys
   voting it listed and each value their median, rounded half up to a whole
   picodollar. The step moves nothing on fewer than `ENDPOINT_MIN_VOTERS`.
   A read that is not in the field's one shape (a host twice, a value that
   is not an integer in range) is no vote, here as in the parser.
3. **Health is the replay's rule** (section 9.2). Over the last
   `RETIRE_WINDOW_EPOCHS` (12) counted epochs, an epoch being an outage and
   not counted when its median coldkey failed more than
   `RETIRE_OUTAGE_RATE_BP` (30%) of all its exploration calls: a coldkey
   with at least `RETIRE_MIN_CALLS` (5) calls to an entry's current revision
   is eligible, and failing when more than `RETIRE_FAIL_RATE_BP` (30%) of
   them failed in at least `RETIRE_FAIL_MIN_EPOCHS` (3) distinct epochs; the
   step (`menu_state.health_retires`) retires the entry when at least
   `RETIRE_FAIL_MIN_COLDKEYS` (4) are eligible and more than half fail. Gone
   is `RETIRE_GONE_EPOCHS` (6) consecutive epochs, ending with the scored
   one, in which the vote shows every pinned host unlisted by at least
   `ENDPOINT_MIN_VOTERS` coldkeys. In a field smaller than those minimums
   need, both follow it (`menu_state.retire_minimum`): a majority of the
   coldkeys serving, never more than the compiled minimum and never fewer
   than `RETIRE_MIN_FLOOR` (2), so one operator never retires an entry
   alone (its listing reads are attested; it can only drop its own calls,
   one failing coldkey). An epoch whose decided reads show more
   than `RETIRE_OUTAGE_RATE_BP` of all hosts unlisted is a listing outage
   and is not counted (`listing_outage`). **From v0.12.6** (the menu of
   epoch `menu_rules.HEALTH_HOLD_FIRST_EPOCH` on; every menu before it is
   derived exactly as before), the step does not retire an entry as
   failing while at least one coldkey still answers it
   (`menu_state.health_held`; `HealthStat.answering`: at least
   `RETIRE_MIN_CALLS` of its window calls answered, at most
   `RETIRE_FAIL_RATE_BP` of them failed, so it is eligible and not failing):
   calls are made and graded inside attested TDs through the measured
   upstream, so an answered call is the model answering, and calls that
   fail for some coldkeys while another's are answered are those coldkeys'
   trouble. The entry waits (`retire_waits`, `failing`); one that every
   eligible coldkey fails still retires, and "gone" is unchanged. **From
   v5.2** (the menu of R + 1 on) the entry retires as failing only when no
   coldkey had `RETIRE_MIN_CALLS` of its window calls answered, while at least
   `RETIRE_MIN_FLOOR` coldkeys are eligible ("v5.2: health, cost estimates
   and the join gate read answered calls", below). The gate
   is read by the step alone (the root's, and each follower's audit of it):
   no reader of a published menu (`menu_for_epoch`, `check_transition`, a
   miner's TD) recomputes a retirement, so a menu that keeps such an entry
   and one that retires it both follow the previous menu. The step retires at most
   `health_retirement_bound` entries for health a step, never below
   `MENU_MIN_ENTRIES`; the rest wait for later steps. A published summary
   is read strictly (`summary_from_dict`: each field of exactly its type),
   so one that is not well-typed is refused whole and its epoch is absent
   from a window rebuilt from it. A provisional entry's calls count toward
   its gates only (each coldkey's calls and failures, `gate_stats`), never
   toward health or the outage rule.
4. **Pairs belong to one run of an id.** An entry's exploration-pair count
   (section 8's n_e) is its pooled exploration pairs of its current revision
   in the window, and its token sums and accuracy are over those. Pairs from
   before an entry's `joined_epoch` belong to an earlier run of the id and
   are not counted.
5. **Exact and order-free.** Medians of Fractions rounded half up once; the
   useful gate's bounds are Wilson's at z = 1.645 on the mix-weighted rate
   with the stratified effective size, through an integer square root
   (lower bound rounded down, upper rounded up, in ppm); every collection is
   read sorted by its key. A window summary (`EpochSummary`) has one JSON
   form, read back strictly.
6. **A proposer's coldkey is the chain's** at the root's pinned read
   (`chain_proposals.ChainRead.coldkey_of`), and whether a proposal passes
   the compiled rules (no duplicate, no cooldown, room) is the admission's
   verdict, which every node re-runs on the delta (the lifecycle entry).

Enforced by `tests/test_verify_v4.py` (the honest proof; each refusal, and
each attack verifying once the one rule that refuses it is taken out),
`tests/test_menu_inputs.py`, `tests/test_v4_input_attacks.py` (each step-input
attack breaking once its rule is taken out), `tests/test_menu_step.py` (the
step's health rule), `run_tee_attacks.py` (stale and foreign menus, a route
off the menu, a proof that carries a proposal or a measurement) and
`run_miner_attacks.py` (one operator's hotkeys on a price and a listing,
forged reads, one coldkey failing an entry, three epochs of failed calls),
`tests/test_menu_retire_field.py` (the field-sized minimums),
`tests/test_menu_health_hold.py` (v0.12.6's hold: the step before and after
its gate, the count from the window, and every reader taking both the held
and the retired menu, the follower's audit and the TD included), and the
`endpoint_vote`, `token_means`, `provisional_gates` and
`retirement` stages of `scripts/check_determinism.py`.

Not yet enforced, because the code does not exist yet: that the validator's
epoch builds `V4Expected` for every hotkey it verifies, keeps an
`EpochSummary` per epoch in its window and hands the step
`menu_inputs.step_inputs(...)` (the wiring, W4b); which heads count for use
(`counted_heads`: those that held the seat or were senior bars) is the seat
machine's to name.

### I1/I2 — a v4 head's odds and picks are one exact function of its bytes and the epoch's menu (built ahead of v4; nothing reaches it before a v4 activation block)

Protocol v4 keeps today's head format (`docs/decisions/LIVE_MENU_V4.md`,
11.2) and changes how a head meets the menu and its costs (11.1, 7.3). The
code is reached only from the v4 path of the harness (`run_benchmark(
protocol_version=4)`); `load_head_from_npz`, `head_odds.head_odds` and the
v3 picks are unchanged, and the vendored contract is unchanged and still
byte-equal to its upstream. What must stay true:

1. **What a v4 head is** (I2; `head_eval.load_head_v4`). Today's byte and
   archive bounds first (`HEAD_MAX_BYTES`, the expanded-size cap, at most 32
   `.npy` members, no object dtype, no pickle), through the same reader as
   v1-v3. Then, required: `W` (rows x 1024) and `b` (rows), each
   little-endian float32 or float64 (`V4_PARAM_DTYPES`: half, extended and
   quad precision, big-endian, complex, integer and object arrays are refused
   before any value is read), finite with every value
   within `HEAD_MAX_ABS_PARAM` (10^6); `models`, 1
   to `HEAD_MAX_ROWS_V4` (72: `MENU_CAP` plus `MENU_MAX_PROVISIONAL`) unique,
   non-empty ids of at most 256 characters; `contract`, `profile_id` and
   `backbone_revision` equal to the pinned values; a non-empty `provenance`;
   a finite non-negative `lam`. Optional: `mean_in_tokens`,
   `mean_out_tokens` and `cost_profile_id`, checked as today when present
   and never read. Any other field is refused. Every head valid today
   with float32 or float64 parameters is a valid v4 head.
2. **Rows are matched by entry id, to the epoch's menu**
   (`head_odds.menu_rows`). Odds are computed for the MenuState's entries in
   the state's order; a row's position in the head never matters; a row
   for an id not on the menu is never read; an entry with no row has no odds
   (-1), which the grace rule prices (the I3 per-entry grace entry), never an
   exception; a request update keeps the id and so the row.
3. **One function, exact** (I1; `head_odds.picks_and_odds_v4`). The odds are
   v3's exact integers (`head_odds.odds`). A pick maximises
   odds / 10,000 - lambda x cost over the entries with odds, where cost is
   `menu_state.pick_costs(state)` (prices x the token means of the entry's
   graded scored-question cells, shrunk toward its call cost: the W13 entry
   below; a Fraction) and lambda `routing_protocol.BENCHMARK_LAMBDA` as a Fraction: no float enters
   the comparison, and equal utilities go to the first entry in the state's
   order. The TD's harness routes with it; a validator recomputing a pick
   calls it, and scores pooled pairs with `pair_odds_v4`, which gives the
   same cells. Nothing the head says about cost is read.
4. **The TD checks the head before anything else of the epoch** (I8): a
   head that does not load as a v4 head, or has no row for any entry on the
   epoch's menu (`head_eval.v4_head_verdict`), stops the epoch before any
   listing read or model call.

Enforced by `tests/test_head_v4.py` (the fields, every bound, rows in any
order, extra and missing rows, a request update, picks that follow a state
price and not the head's own token means, exact ties, and property tests on
random menus, rows and bytes), `tests/test_harness_v4.py` (the TD's scored
routes equal the shared function's picks), the v4 cases of
`run_miner_attacks.py`, and the `head_odds_v4` stage of
`scripts/check_determinism.py`. Not yet enforced, because the code is in
other packages: that the validator's v4 head check (W4) is
`v4_head_verdict` rather than the v1-v3 loader, which refuses a head
without token means; that the v4 epoch's pooled odds (W4/W11) come from
`pair_odds_v4`; that `HEAD_MAX_ROWS_V4` is in the consensus digest (W11);
and the product's parity with these picks (W10, after fugal-core's contract
accepts a v4 head; `LIVE_MENU_V4.md` 11.2).

### I1/I4 — v4 prices a pick at the measured pick cost, and exploration at the call cost (W13; built ahead of v4, nothing reaches it before a v4 activation block)

An entry has two measured costs, and v4 keeps both in the published menu
(`docs/decisions/SEAT_MINIMAL_V4.md` 3.4 and 8; the earlier seat design's
8.1-8.4, kept as designed). The **call cost** (`menu_state.costs`: prices
x token means over the entry's exploration pairs) is what one call costs on
a question drawn at random; the **pick cost** (`menu_state.pick_costs`,
`pick_cost`) is what a call costs on the questions routers actually send the
entry. On the published v3 reveals a call cost under-states the cost of the
cells heads picked about twofold, while the pick-cost table is within about
7% of it (leaving one epoch out, e00026466..e00026502: real over predicted
1.058 on the champion's picks and 1.066 on every head's, against 2.36 and
2.04 for the exploration mean per entry; `scripts/build_menu_v4_seed.py
accuracy`, `tests/test_pick_cost_accuracy.py`). What must stay true:

1. **Who reads which.** Exploration's shares, weights and spend caps read
   the call cost (`epoch_plan.explore_shares_v4`). A head's pick
   (`head_odds.picks_and_odds_v4`: the TD routes with it, a validator
   recomputes with it, the product reads the same per-entry table) reads
   the pick cost per entry, because a pick is made without knowing a
   question's category. Net value on the scored questions prices each
   answered call at its entry's pick cost in the question's category, the
   entry's own where the table does not list the category
   (`v2_epoch.build_epoch_slice(pick_spend=)`, built by the validator's
   `_v4_tables` from the epoch's menu; a rebuild prices a v4 reveal the
   same way), never at the call's own tokens. Changing the pick table
   changes picks and not exploration; changing the call table changes
   exploration and not picks (`tests/test_menu_pick_cost.py`).
2. **The cells are votes of operators** (I4; `menu_inputs.graded_cells`).
   A graded cell is a (question, entry) of the scored questions some
   verified proof answered without failing. Each coldkey's answers to it
   are one vote (the mean over its hotkeys); its prompt and completion
   tokens are the median across coldkeys, rounded half up, and no cell
   counts more completion tokens than the entry's answer limit on the
   epoch's menu, nor more prompt tokens than the answer cap
   (`menu_rules.MAX_ANSWER_TOKENS`). So one operator's many hotkeys are one
   vote in a cell, and a cell one operator answered alone moves a table by
   a bounded amount. The epoch summary keeps them per (entry, revision,
   category) as counts and token sums (`EpochSummary.graded`, strictly typed
   by `summary_from_dict`, which refuses a row with more tokens than its
   cells hold at the cap); `pick_stats` sums the window's for each entry's
   current revision from its join epoch and hands them to the step.
3. **The table, exactly** (I1; `menu_state.pick_table`). Per token kind, in
   milli-tokens: pick = (1000 x T + 30 x the call mean) / (n + 30), and per
   category pick_c = (1000 x T_c + 20 x pick) / (n_c + 20), each rounded half
   up, the category shrinking toward the entry's published value
   (`PICK_COST_PRIOR_CELLS_ENTRY`, `PICK_COST_PRIOR_CELLS_CATEGORY`, also in
   `MenuParams`). An entry with no graded cell of its revision has no table
   and is priced at its call cost; a category the table does not list is
   priced at the entry's pick cost; means that would make a pick cost
   nothing are not taken. The table is an optional `pick` object on an
   entry (cells, means, at most `PICK_MAX_CATEGORIES` (8) categories named
   in at most `PICK_CATEGORY_MAX_CHARS` (32), sorted, each with a cell,
   adding up to the table's), absent while the entry has none, so a state
   still has one document and is hashed whole.
4. **Refreshed at the cadence, reset by a join or an update.** The step
   recomputes every table at a refresh (`refresh_due`) from `pick_stats`,
   after the token means it shrinks toward; outside a refresh every table
   stays as published. An entry that joins, and a request update, start
   with no table. The reader holds both from the two menus
   (`check_transition`: a table that moves outside a refresh epoch, or one
   on a joining or updated entry, is refused) and holds every table to
   what its cells could give (`check_caps`: between its prior's share of
   what it shrinks toward and that share plus every cell at the answer cap,
   and never a pick that costs nothing). Like the call means, a table's
   values at a refresh are the publisher's, from its own proofs; a price
   moves the pick cost and the call cost alike and is held to
   `MENU_PRICE_STEP`.
5. **The seed's tables are measured.** Each seed entry's table is the
   step's rule on its graded cells in the 44 published v3 reveals
   e00026466..e00026509 (`data/observations/
   menu_v4_seed_picks_e00026466-e00026509.json`, built by
   `scripts/build_menu_v4_seed.py picks`), the prompt side at the call mean
   (a v3 reveal publishes no prompt tokens for a cell), and the safety check
   holds the seed to the compiled caps.

Enforced by `tests/test_menu_pick_cost.py` (the shrinkage's arithmetic, the
call-cost fallback, the encoding and its bounds, the step at and outside the
cadence, the reader's checks, an honest twenty-step walk with tables, picks
against exploration), `tests/test_pick_cost_inputs.py` (the coldkey median,
failed calls, the bounds on a cell, the summary's form and types, the window
sums), `tests/test_pick_cost_net_value.py`, `tests/test_menu_v4_seed.py`,
`tests/test_pick_cost_accuracy.py`, the pick-cost cases of
`run_miner_attacks.py` (one operator's twenty hotkeys on every cell; a cell
past every bound; a root repricing the table outside a refresh epoch,
beyond what its cells could give, or on a joining entry), and the
`pick_cost_v4` stage of `scripts/check_determinism.py` (six epochs of
proofs with failures, a request update mid-window and an unrouted entry,
every input reversed under `--perturb`). Not yet enforced, because the code
is in other packages: the seat step reading the real-picks check (S3 built
it, `picks_v4.picks_check`, pricing each answered call at
`menu_state.pick_cost` per (entry, category) of its own epoch's menu; S4
wires it); fugal-core's selector reading
the per-entry table (W10); and the constants in the consensus digest with
the step's others.

### I1/I4 — the v4 question mix is derived from named reveals, pinned, and read through one plan (built ahead of v4; nothing reads it before a v4 activation block)

Protocol v4 (`docs/decisions/LIVE_MENU_V4.md`, section 10) draws its scored
slice, its exploration (shared set and both private parts) and every
proposal's measurement questions on one mix, which is data:
`routing_data/pool_mix_v4.json` (reviewed copy `data/pool_mix_v4.json`,
byte-identical, sha256 pinned in `scripts/check_safety_invariants.py`), read
by `epoch_plan.mix_v4`. Integers only: each category's target in whole
per-cents, each question set's share in millionths of the slice, summing
within a category to its target exactly, so every node draws on the same
exact proportions.

- **The rule** (`scripts/build_mix_v4.py`, run once, never at run time: a
  mix that moved with the window would be a feedback loop inside a
  consensus input). A category's target is proportional to p(1 - p), p the
  accuracy of an entry drawn uniformly from the seed menu on the category's
  exploration pairs, each pair weighted by the inverse of its published
  draw probability; at least `MIX_FLOOR_PCT_V4` (5%); rounded to
  `MIX_STEP_PCT_V4` (5%) by largest remainder. Inside a category sets split
  by their own p(1 - p) x pool size (the category's value for a set with
  fewer than `MIX_MIN_PAIRS_V4`, 100, pairs), and no set's share of the slice
  exceeds pool size / (slice x `MIX_CYCLE_EPOCHS_V4`): no set is drawn
  through faster than two 48-epoch windows. A category that cannot place its
  share under the caps, or a set that would get no share, stops the build.
  All of it is exact rational arithmetic.
- **Its inputs are files.** The observations
  (`data/observations/mix_v4_cells_e00026466-e00026489.json`) are integer
  sums reduced from the 24 published v3 reveals the W0 replay used, each
  named with its sha256; `build --check` rebuilds the mix byte for byte.
  From them the rule gives the replay's targets: hard 30, code 15, math 15,
  knowledge 15, instruction 15, easy maths 5, everyday 5.
- **Built for 200 questions, where no cycle cap binds.** `SLICE_SIZE_V4` is
  200 (SEAT_MINIMAL_V4.md 8: the real-picks check prices picks at the
  measured pick-cost table, so 1,000 questions, five epochs, are its
  minimum), and the mix was rebuilt for it (`build --slice 200`, re-pinned
  2026-11-19). The targets do not depend on the slice; inside a category the
  sets take their uncapped shares (`supergpqa_hard` 52 questions an epoch,
  the whole set about every 131 epochs). At 300 every hard set but `aime`
  and two code sets were held at their caps. A different slice size needs a
  rebuild: the mix records the slice it was built for, and
  `scored_slice(4, ...)` and `plan_v4` refuse another. The miner and the
  validator pass `SLICE_SIZE_V4`, not v1-v3's `SLICE_SIZE`, for a v4 epoch.
- **No question leaves the pool for being answered by every entry.** The
  mix holds every set of the v3 pool at its full size with a positive
  share; a saturated set is held at the floor (ARC) or keeps its share
  (`aime25`, `code_humanevalplus`, every observed pair right).
- **One plan.** `epoch_plan.plan_v4(pool)` is the one constructor of a v4
  epoch's `td_v4.V4Plan`: the scored slice, the exploration on the plan's
  pool index, and the index and targets the measurement draw reads
  (`V4Plan.measurement`, which the TD's harness calls and a verifier calls
  for the same proposal). A second way to build the index or the targets
  is a consensus break of the same kind as a second epoch-id format: the TD
  and the validator would disagree on every measured question.
- **v3 is untouched.** `scored_slice(3, ...)`, `pool_index_v3` and v3's
  exploration read `config`'s v3 mix and never the v4 file.

Not yet enforced: W4's verification passes the index and the targets as two
arguments; it should take them from `plan_v4`. The v4 token means and
proposal gates (`menu_state.MenuParams.mix`) are weighted to "the scored
mix", which under v4 is `mix_v4().menu_mix()`; the seed's token means are
still weighted to v3's and are rebuilt with the seed.

Enforced by `tests/test_pool_mix_v4.py` (the rebuild, the replay's targets,
each step of the rule on hand-made inputs, the cycle cap on a small set, no
cap binding at 200, every draw on the pinned mix, and the TD and a verifier
drawing the same measurement questions through `plan_v4`) and the
`pool_mix_v4` stage of `scripts/check_determinism.py`.

### I1/I4 — the v4 epoch runs through the shipped loops, on one menu and one pool (built ahead of v4; reached only off finney, through FUGAL_V4_ACTIVATION_BLOCK)

Protocol v4 is selected as v3 was before its block was compiled:
`config.v4_activation_block(genesis)` is `FINNEY_V4_ACTIVATION_BLOCK` on finney
(None: no release schedules v4, and a set `FUGAL_V4_ACTIVATION_BLOCK` is
refused there, as v3's variables are when they differ from the compiled
block) and the variable on any other chain, never before v3's block. A value
that is not a block number never stops an import
(`config.V4_ACTIVATION_BLOCK_MALFORMED`): where the protocol is decided it is
refused by name on every chain but finney, and on finney while no release
compiles a v4 block it is ignored, as the v3 release ignores the variable;
`slicer.protocol_version_for_boundary(..., v4_activation_block=)` returns 4
from it and `config.protocol_for_chain` gives a miner image 4. The variable is
a consensus input; the digest records it only when it is set, so every
neuron without it publishes the digest it published before.

Under protocol 4 the validator's epoch (`neurons/validator.main`) is:

- the menu at the boundary (`MenuNode.at_boundary`), and from it the epoch's
  tables (`_v4_tables`): entries and prices from the MenuState, categories
  and targets from the pinned v4 mix; the exploration shares once
  (`explore_shares_v4`);
- the scored slice from the plan built once for the v3 pool (`plan_v4`,
  `_epoch_slice_v4`), at `SLICE_SIZE_V4` (200; the miner's TD runs the same
  size), never v1-v3's env-overridable `SLICE_SIZE`; v4 runs on the v3 pool
  and its embeddings, which the mix was built on;
- each proof checked against `verify.expected_v4` with that plan and those
  shares (`verify_proof(protocol_version=4)`);
- the seat: v3's rules on v4's inputs (categories, targets and net value at
  the menu's prices; odds by `pair_odds_v4` on the menu state, pooled with
  both weight tables and `coldkey_cap(4)`), on odds from the v4 block, from
  an empty window and seat;
- the menu step or its audit (`_v4_menu_epoch`) on **the pool the seat's
  odds were scored on** (`V2EpochResult.pooled`): the frame detectors' and
  the implausibility check's exclusions both apply, so the menu's counts and
  summary never pool a set the odds left out;
- the reveal with its v4 fields, publication before commitment, weights.

The miner builds its `td_v4.V4Session` from the root's pinned menu
commitment, the root's bucket and mirrors (`neurons/miner._v4_session`) on the
v3 pool, and runs every epoch through it, applying the root's join delta at
each boundary; its proposal is `FUGAL_V4_PROPOSAL` (operational; in a TD,
pushed at provisioning, the entry on a TD miner's own v4 options above),
served as a document and committed by hash beside its head. The validator
root runs the join step after its weights and before writing its reveal;
followers audit it at the boundary. The gates' category floor is
`config.PROPOSAL_MIN_CATEGORY_ACCURACY_BP_V4` = 5000.

Enforced by `tests/test_v4_loop.py`, which runs `validator.main` for a root and
a follower concurrently over nine epochs and the miner's `_run_epoch` on the
sessions `_v4_session` builds, with stand-ins only for the chain, the
transport, the public store and the model provider: every node on one menu,
a proposal filed, measured and joined, the same seat state and weights on
both validators, the reveals published before their commitments, a failed
pinned metagraph read retried, an empty audit, a too-good TD left out of
the menu step's pool where only the implausibility check catches it, and
every head the published reveals list published by hash.

Not yet: v4 reveals replayed by a rebuild or re-anchor are priced at the
current menu's prices (`_rebuild_tables`), not each reveal's own menu; the
window's model axis follows each epoch's menu and its consumers are not yet
shown to align by entry id across a menu change; the seat rules are v3's
until the seat-rule package.

### I1 — a v4 epoch's digest covers every v4 constant and pinned file; a v1-v3 epoch's is unchanged (activation package)

Two validators compare `consensus_digest` to explain a divergence. Every
constant that decides a v4 score, the menu, exploration, the proof schema's
bounds or verification, and every pinned file v4 reads (the menu seed, the
mix, the list signers, the shipped signed lists, and any file a later
package pins), is in it for a v4 epoch: the fingerprint of an epoch at or
after the v4 block (`environment_fingerprint(protocol_version=4)`, which
`commit_reveal.reveal_epoch` takes with the epoch's version) carries a `v4`
section (`fugal_subnet/consensus_v4.section`: the activation block, the
registered constants in an exact canonical form, the files' sha256), and the
digest's material gains that section. Below v4 there is no section, and the
digest is computed from exactly the material it always was: the v3 digest
and the 19 v1-v3 determinism stages are unchanged.

The registry is held complete, not remembered. Every UPPER_CASE binding of
every module the scan reads is registered, or named in `NOT_V4` with the
reason it decides nothing a v4 epoch publishes (a path whose bytes are
pinned, a local timing or retention bound, a pool-building value the pinned
manifest checks), or is a name the v3 release (origin/main) had with the
same statements (`PRE_V4`, held to `fugal_subnet/consensus_v4_pre.json`,
generated by `scripts/pin_pre_v4_names.py`, and checked against origin/main
where git has it). A binding is read in every statement form at module level
(plain, tuple, starred, annotated and augmented assignments; `for`, `with`,
`except` and `match` targets; walrus; `def`; `global` declarations; also
under `if`/`try`/`with`), and the constants a class defined in the module
sets, as `Class.NAME`; a module that writes names the scan cannot read
(`globals()`, `exec`, `sys.modules[__name__]`) is refused. The modules read
are the transitive import closure of `neurons/`, the v4-named modules and the
importers of the v4 core (every import in the file, a string literal naming a
module included), not a list: a module leaves the scan only by an entry in
`NOT_SCANNED` with its reason (the hash-pinned graders), and one that imports
by a computed name only by an entry in `DYNAMIC_IMPORTS`. `NOT_V4` and
`PRE_V4` need a reason per name, and `CLASS_PINS` pins, per module, the hash
of the names in each class: moving a name into either class is a deliberate
edit of that pin, with the reason. Every file under `routing_data/` and
`signed_lists/` is in `PINNED_FILES` or `V1_V3_DATA`. A constant a later
package adds, a new module the scan reaches, or a new data file fails
`consensus_v4.problems` (`check_safety_invariants`,
`tests/test_consensus_v4.py`) until it is classified. `check_determinism`
asserts in every child that one differing v4 constant (a menu, a config, a
seat and a memorisation constant) moves the v4 digest and leaves the v3
digest as it is, and prints both.

The seat (`seat_v4`, its `config` values) and the memorisation check
(`memo_v4`, its `config` values) are registered, and the published-set seed
(`routing_data/published_v4.json`) is a required pinned file. The names v1-v3
read and the v4 path stopped reading when the seat package removed their
rules (the v1-v3 seat's parameters, burn-in, the agreement detector, v1's
copy detection, net value's units, the pending-record bound, the weight cap)
are in `NOT_V4`
with that reason; they stay in the v1-v3 digest's scoring block, which a v4
digest also covers. The attack suites' worlds are tooling and not scanned.

Chosen: the compiled finney v4 block is recorded in the v4 section, not in
the epoch block, so a release that compiles it changes no v3 epoch's digest.
A validator that never installed the release is therefore not visible in the
digest until the first v4 epoch, where its reveal says protocol 3 and its
digest is the v3 one.

### I1/I3/I6 — the v4 flip: what resets, what carries, and what appears only from the block (activation package)

At the first v4 epoch (the boundary at `v4_activation_block`, read through
`slicer.protocol_version_for_boundary`, the epoch id from
`slicer.epoch_id_for_block` as always):

- **Resets.** The comparison window and the seat start empty (the `rules`
  tag changes to protocol 4, as at v2 and v3; SEAT_MINIMAL_V4.md 2.1 #24):
  no v3 slice, answer, pair, odds or picks record is read by a v4 epoch. The
  first v4 epoch publishes a protocol 4 seat state (`v2_state.seat`, marked
  `"protocol": 4`) with no holder and no history, holding only the heads
  `seat_v4.observe` saw at that epoch (each with `since` and `seen` the
  first v4 epoch, no predecessor); no v3 head and no v1-v3 seat field
  (pending record, ghosts, high-water marks, burn-in) is carried, and no v4
  reveal carries burn-in. The real-picks records start with the window. The
  menu is the pinned seed (`menu_state.seed_state`), and the menu step's
  summaries, exploration counts and token means start from the seed's; no
  menu is held for any epoch before the block.
- **Carries.** The copy rule's ownership state (who first committed each
  hash, and when): a v3 head's owner still owns it. From the block a
  retired head's record is kept for `STANDING_EPOCHS_V4` epochs, not v1-v3's
  ghost window, so a v3 head its owner stopped serving at the block lapses
  that many epochs after it. The reference frame and the v1 evidence records
  carry as before; no frame or agreement detector feeds a v4 epoch's label
  pool (`OddsInput.flagged` is empty), whose only exclusion is the
  plausibility check against R.
- **Brought across from the seed.** The memorisation check's published set:
  every validator and TD starts from the release's seed and reads the root's
  commitments at every boundary after it, folding the v3 reveals they name,
  so the first v4 epoch draws on, and judges heads by, the set the chain
  gives at its boundary; every v4 reveal carries `memo_v4` (its view's
  digest, through `memo_digest` in `v2_state`) from the first v4 epoch on
  (memo_sync; the memorisation entry below, 6). Before the block a validator
  reads and publishes nothing of it.
- **Only from the block.** The four-field commitment
  (`reveal:<epoch>:<sha256>:<menu hash>`), every v4 reveal field (`menu*`,
  `odds_v4`, `labels_v4`, `late_odds`, `picks_v4`) and the fingerprint's
  `v4` section. A v3 epoch's reveal on a release that schedules v4 is the
  reveal of one that does not, except, off finney, the epoch block's record
  of `FUGAL_V4_ACTIVATION_BLOCK` (finney's compiled block is recorded only in
  the v4 section).
- **A validator with no state after the block** rebuilds from the root's
  reveals at its first v4 boundary, not at startup: a v4 reveal is priced at
  its epoch's menu, which is read there (`neurons/validator._rebuild_v2_state`).

Enforced by `tests/test_v4_flip.py` (the shipped loops across the block: a
root and a follower crossing it, a follower restarted at the block, one
that misses the first v4 epoch and one that misses the second, a follower
with no state syncing across it, a control whose release schedules no v4)
and by `scripts/check_v3_equivalence.py` (a v3 scenario on two trees).
The published set crosses the block from the seed on every node
(`test_the_published_set_crosses_the_block_from_the_seed`), and the epochs
the late followers replay run with the root's memo.

A follower that misses the first v4 epoch agrees with the root again, on its
whole consensus state and its weights, from the second v4 epoch after it
(F + 2), as one that misses any later epoch does from two epochs after it:
its first v4 epoch was pooled on a window without the root's first, and the
re-anchor replays it on the root's state instead of keeping it ("Under
protocol v4 a re-anchor replays its own epochs", in the verify-and-resync
entry). `tests/test_v4_flip.py` holds it with no allowance: the follower
that missed F agrees from F + 2, the one that missed F + 1 and the one that
started with no state at F + 2 from F + 3.

**The release gate.** `scripts/check_safety_invariants.py --release-v4` (and
`--release` once `FINNEY_V4_ACTIVATION_BLOCK` is set) refuses a v4 release
unless: the block is set, epoch-aligned and after every earlier compiled
block; a signed lab and host list ships, verifies under the shipped signers,
is not the draft, and the pinned seed names it; that list (until one
ships, the draft under review) admits every entry of the pinned seed, so
the first signed list is adopted at the first step and can never be held
back for leaving fewer than `MENU_MIN_ENTRIES` (8), which would leave the
menu naming no list and every proposal refused; every seed entry is within
the price ceiling; the proposals' category
floor and the other values a v4 validator refuses to start without are
pinned, and the published-set seed ships, matches its pin and is observed
no more than `PUBLISHED_V4_SEED_MAX_AGE_EPOCHS` (150) epochs before the
activation epoch and through no later than the epoch the first v4 epoch
reads (`memo_v4.READ_LAG`): the seed is a starting point, which validators
and TDs bring forward by folding the root's reveals the chain names at each
boundary after it (item 6 of the memorisation entry), as they do after the
activation; the newest frozen finney compose is the live
one, sets every variable the miner's protocol selection reads
(`config.protocol_for_chain`, walked in config.py) to the compiled value,
sets nothing the compose checks forbid, and runs the miner on protocol 4 at
the block when the miner's own selection is executed on its environment;
every file v4 reads is in the package the image copies; the root's hotkey
table is one the menu reads can use (integer first epochs from 0, strictly
increasing, one canonical SS58 hotkey per row) and covers the first v4 epoch
(`tests/test_release_gate_v4.py`). The published-set seed is parsed with the
validator's own reader (`memo_v4.check_seed`), the shipped signers file is
the one `menu_rules.LIST_SIGNERS_SHA256` pins, the block must be an integer,
and the frozen compose's epoch interval is finney's (4320 s). The plain
check reports only how many of these are open.

### I1/I3 — v4: one bound (built ahead of v4; nothing reads it before a v4 activation block)

Every v4 seat decision (`docs/decisions/SEAT_MINIMAL_V4.md` 3.1: the odds
test, the real-picks check, the memorisation check) will be the bound of
`champion.lower_bound` (`fugal_subnet/seat_bound.py`, re-exported by
`champion`) on exact integer items: a margin, a minimum, the stratified
variance, and the pinned rational constants `A_ALPHA` and `LN2_UP`; no random
stream. Package S1 builds the function; the seat packages wire it in. What
must stay true:

1. **One formula, exact.** Items are ints in millionths of a point
   (`config.BOUND_UNITS_PER_POINT_V4`) grouped by category (strings). With
   n items, S their sum, D = S - margin x n, V the within-category sum of
   squared deviations (a Fraction) and rho = V n0 / n, the bound passes when
   n >= n_min, D > 0 and
   D^2 > (V + rho)(`BOUND_A_ALPHA_V4` + `BOUND_LN2_UP_V4` x
   bit_length(ceil(1 + n / n0))), evaluated in integers and Fractions. No
   float, no random stream, no numpy: the verdict cannot depend on a CPU, a
   library version or the order of items or categories. A window kept as
   per-category sums (`seat_bound.Stratum`, added and subtracted epoch by
   epoch) gives exactly the bound of its items.
2. **Never tighter than the mixture bound.** It is the one-sided
   normal-mixture confidence sequence at alpha = 1% with the variance
   estimated from the items, whose logarithms `9211/1000` (>= 2 ln 100) and
   `6932/10000` x the bit length (>= ln(1 + n / n0)) only widen: whenever it
   passes, the boundary with the true logarithms passes too. From n = n0
   (every rule's minimum is its n0) the widening is at most 8% of the log
   term.
3. **For a true mean at the margin the chance of ever passing is at most
   about alpha over any number of epochs**, so it is re-run every epoch with
   no confirmation phase. A mean exactly at the margin never passes (D = 0),
   and fewer items than the minimum never pass.
4. **What is published** is `Bound.lower`, the bound itself rounded down to
   a unit; the verdict is `Bound.passes`, the inequality above exactly (a
   margin at or above `lower + 1` never passes; one below `lower` always
   does once the minimum is met).
5. **A residual of the plug-in variance**: a category with one item carries
   no spread. The rules read a handful of categories with minimums of 1,000
   and 1,500 items; a rule that stratified finely would need a per-stratum
   minimum (the memorisation check leaves out benchmarks with fewer than 5).

Enforced by `tests/test_bound_v4.py` (the design's inequality exactly; the
result's types; the same verdict under key and item permutation, from sums
kept epoch by epoch, and in a second process; the rounded bound against a
high-precision reference and the float formula within one unit; never
passing where the 80-digit mixture boundary fails; the constants never below
their logarithms; a mean at the margin, a count short of the minimum, a
translation, a raised category, a lower margin or minimum, scaling and
doubled evidence; zero variance, one label, no items, a trillion labels and
values past 64 bits, negative gains, and every malformed input refused; and
3.9's simulations at a modest scale with fixed seeds: no head with no edge
seated in 300 epochs at sigma 4, 8 and 12 points and 160 to 2,000 labels an
epoch, nor any of 30 such heads, a head at the margin passing within 300
epochs at most 1.5% of the time (1.2% of 600 runs; the design measured
1.0%), and the median epochs to a take within max(1 epoch, 10%) of 3.9's
speed table, which states no tolerance (50 / 15 / 5 at 370 labels an epoch
against 51 / 15 / 5, and 20 / 6 / 2 at 1,000 against 19 / 6 / 2)), and the
`bound_v4` stage of `scripts/check_determinism.py` (adversarial items:
margins on the bound itself, a mean at the margin, no spread, single-label
categories, values past 64 bits, negative gains, a count one short, a
sliding window of sums; every category and item reversed under
`--perturb`).

Not yet enforced, because the code is in later packages: that the
memorisation check calls it (S5; the odds test and precedence, S4, call it
through `seat_bound.bound_from_strata` in `seat_v4.decide`, and the
real-picks check, S3, through `picks_v4.picks_check`); that `BOUND_A_ALPHA_V4`, `BOUND_LN2_UP_V4` and
`BOUND_UNITS_PER_POINT_V4` are in the consensus digest (with the other v4
constants at activation, W11: adding them now would change the digest every
v3 validator publishes).

### I3/I4 — v4: the labels a head is scored on (package S2; built ahead of v4, nothing reads it before a v4 activation block)

`docs/decisions/SEAT_MINIMAL_V4.md` 3.2; `fugal_subnet/labels_v4.py`. A v4
comparison of two heads X and Y (Y may be the reference R) reads a pooled
label only if (1) it was drawn in the last `SEAT_WINDOW_EPOCHS_V4` (48)
epochs; (2) it was drawn at or after both rows it reads count from: a head's
rows count from the first epoch whose boundary is at or after its first
commit (`copy_rule.first_epoch`; the seat package passes an earlier epoch for
a row a successor inherited, `Side.rows_since`), and a missing row counts
from the head's commit; (3) no coldkey that voted on it is X's or Y's owner
(R has no owner and no commit); (4) it is no proposal measurement pair (as
built, measurement results never enter the pool). What must stay true:

1. **Evidence is a function of the head, not of its serving.** A head's odds
   are computed for every epoch's pairs from its commit on, whether or not it
   served: in the epoch it is verified, and, for the window epochs it was not
   verified in, from its bytes and the stored pairs in the epoch it is next
   verified (`labels_v4.late_odds`), published in that reveal (`late_odds`).
   They are the same integers they would have been had it served
   (`head_odds.head_odds` by entry id equals `pair_odds_v4` on the epoch's
   menu, whose pairs hold only that menu's entries). A head is given odds
   whether or not it answered the scored questions.
2. **No head is judged on labels its operator supplied.** Each pair carries
   its voting coldkeys (`explore_pool.pair_voters`, the same filtering as
   `pool_pairs`), stored with the pairs and published (`labels_v4` in the
   reveal); a label any of them voted on is read for neither head.
3. **The sums are exact.** `labels_v4.gain_items` gives per category the
   label's weighted Brier loss of Y minus X's (explore_weights.apply), ints in
   millionths of a Brier point (the bound's unit); `gain_strata` gives the
   `seat_bound.Stratum` sums `seat_bound.bound_from_strata` reads. An epoch
   for which a node holds no odds of a head yet is read once it does.
   `gain_strata_many` gives the same sums for many pairs at once (the seat's
   comparisons, the published standing): each head's packed losses are
   computed once per epoch, a pair's items are the high words of one int64
   difference (the weighted rounding is exact: the proof is in `labels_v4`),
   squares are summed in int64 chunks sized by a bound on the items and
   carried in two limbs, and an epoch whose values leave the packed range
   is summed the per-pair way. The bound itself is evaluated in Python ints
   (one quotient, no per-term Fractions). Enforced by
   `tests/test_seat_v4_batched.py`: the sums against `gain_strata`, the
   bound against the Fraction one, and every seat decision (its published
   evidence byte for byte) against the previous `decide`, kept in the test.
4. **What is stored is what is published.** Per v4 epoch the window holds
   `labels_v4.LabelPairs` (the pairs, their voters, the odds a missing row is
   scored at) and per head one int16 per pair; the window file keeps both,
   including heads with no scored answers (`v2_epoch.save_window`; a v4
   window in its own layout, `V4_WINDOW_FORMAT`: 24 concatenated arrays with
   an index and one string table, uncompressed, every member's dtype and
   declared size checked against the archive before anything is read and
   every index against what it addresses, so a damaged or hostile file is
   refused before it allocates; a v1-v3 window is written and read exactly as
   before; `tests/test_v4_window_file.py`), the reveal
   publishes both (`labels_v4`, `head_odds`, `late_odds`, with
   `labels_digest` in `v2_state`), and `v2_rebuild` reads them back, refusing
   late odds for an epoch the window already holds odds of the head for.
5. **R is the earliest head of all**: `labels_v4.reference` (each entry's rate
   per benchmark over the window's pooled labels, shrunk to its overall rate,
   leave one epoch out; `odds_score.reference`), `labels_v4.REFERENCE` as a
   side with no owner and no commit.

Enforced by `tests/test_v4_labels.py` (each condition alone; the exact items
and their sums; odds for missed epochs equal to those served and published
then, from the commit and never before, for a head with no scored answers
too; the window file and the rebuild against the live window; a reveal
repeating an epoch's odds refused) and the `seat_v4` stage of
`scripts/check_determinism.py` (twenty epochs of the live epoch with misses
and late odds, an entry joining with heads with and without its row, one
whose allowance ends, one retired in its own, a head without scored answers;
the labels, every head's odds, the late odds and every pair's strata; every
input collection reversed under `--perturb`).

Not built here: R reading the proposal measurement labels and leaving out
pairs of an entry's older revisions (4.5; the window holds neither). The seat,
succession (a successor's inherited rows count from its predecessor's,
`Side.rows_since`) and the publication of each comparison's bound are package
S4's (the entry "I3 — v4: the seat in three rules").

### I3 — v4: new entries are usable at once (REPLACED for v4 by "the menu lifecycle", FAST_CROWN_V4.md 18)

This entry described a 20-epoch allowance in which a head without a new
entry's row was scored at the entry's measured rate. Section 18 replaces it:
an entry joins provisional, its labels drawn while it is provisional are
scored for no head (`labels_v4.PROVISIONAL_LABEL`, read by no comparison),
and from the epoch the gates make it full a head without its row is scored
at odds 0, "never answers correctly", 100 y^2 a label (`labels_v4._scored`).
What holds instead is the entry "I1/I3/I4/I6 — v4: the menu lifecycle" below.
The label's own epoch still decides, through that epoch's menu, and the value
is stored with the pair (`LabelPairs.missing`); a row for an entry not on
the epoch's menu is still never read.

### I2/I3/I4/I5 — v4: the scored questions are optional, all or none; rule B prices real picks at the epoch's table; the failure bound is absolute (package S3; built ahead of v4, nothing reaches it before a v4 activation block)

(Items 1, 2 and rule B's reading here are superseded by the fast crown's
one-epoch challenge: the entry "v4: the fast crown" below.)

Protocol v4 (`docs/decisions/SEAT_MINIMAL_V4.md` 3.4, 3.7, 5.4, 8) makes the
200 scored questions optional, checks a head about to take the seat on them
(rule B, the real-picks check), and replaces v3's comparison of exploration
with scored failures, which cannot be made without scored answers, by an
absolute bound. Package S3 builds the proof field, the TD's choice, the
verification, the bound, rule B as pure functions and their publication
(`fugal_subnet/picks_v4.py`); the seat package (S4) reads them. Nothing here
decides the seat. What must stay true:

1. **All of the slice or none, and the proof says which** (I3;
   `BenchmarkProof.scored`, `verify._v4_scored_check`). Every v4 proof
   carries its exploration (and any measurement due). Its `scored` field,
   in `content_hash` and so attested, says whether the TD answered the
   epoch's scored questions: true, and the scored results are exactly the
   slice, each question once; false, and there is no scored result at all.
   A v4 proof without the field, one with part of the slice whatever it
   says, and one that says false and carries scored results (another
   epoch's answers, say) are refused. The TD draws the slice either way
   (exploration and measurement are drawn outside it; its hash is in the
   proof). v1-v3 proofs never read the field: its key on one is neither
   hashed nor refused, and their bytes and hashes are pinned
   (`tests/test_proof_v4_fields.py`).
2. **The miner chooses, and the holder answers every epoch.** `--v4-scored`
   / `FUGAL_V4_SCORED` (operational; `td_v4.ScoredPolicy`): "auto", the
   default, answers only while the newest root reveal verified at the
   epoch's boundary names this miner's head as the seat holder
   (`td_v4.seat_holder_from_reveal`: the reveal's `champion.champion`,
   its bytes checked against the root's committed sha256), keeping its last
   answer when the read fails; "on" answers every epoch (a challenger, from
   about five epochs before it expects to beat the holder on odds); "off"
   never (an odds-only miner). A head that is not the holder is off by
   default.
3. **The failure bound is absolute, and an outage waives it** (I4;
   `picks_v4.failure_refusals`, `validator._v4_failure_bound`). A v4 proof
   with more than `FAIL_MAX_BP_V4` (34%) of its exploration calls failed is
   not counted (removed from the epoch's verified proofs before the pool,
   the cells, the menu step and the seat; published in `picks_v4.
   failure_refused`), and an epoch with more than 34% of a head's scored
   calls failed is not an answered epoch for it (`picks_v4.answered`), both
   except in an outage epoch. The outage is `menu_inputs.outage`, the menu
   step's health rule (the median coldkey failed more than
   `RETIRE_OUTAGE_RATE_BP`, 30%, of all its exploration calls), taken over
   the same verified proofs with the chain's coldkeys, so one operator's
   hotkeys are one voice in it. The v1-v3 relative check is not made on a
   v4 proof.
4. **Rule B, exactly** (I1, I3; `picks_v4.picks_check`). For each v4 epoch
   the validator records every serving head that answered with its value
   on each scored question: 100 x (g - t / V) points as an integer in
   millionths of a point, rounded half to even once (`call_value`), where g
   is the exact shared cell grade (`picks_v4.cell_grades`: the coldkey
   median of Fractions), t the epoch's pick cost of the routed entry in the
   question's category (`menu_state.pick_cost` on that epoch's MenuState,
   never the call's own tokens or the head's token means) and
   V = 1 / `routing_protocol.BENCHMARK_LAMBDA`; a failed call is 0. NV_i is
   the head's value minus the bar's, every question weighted 1, so
   identical heads give exactly 0 and the sign flips with the pair. The
   items, stratified by category, over the epochs of the head's answered
   run that the bar also answered, go to `seat_bound.lower_bound` with
   margin -`PICKS_MARGIN_POINTS_V4` (1.5 points), `PICKS_MIN_QUESTIONS_V4`
   (1,000) and n0 the same; with no bar (an open seat) the check is that
   the run holds 1,000 questions (`open_seat_check` compares with the last
   holder when 1,000 questions are paired with it). An epoch is priced when
   it is scored and its record is kept: a pick-cost refresh moves the price
   of later epochs only.
5. **A missed epoch restarts the run.** The answered run is the recorded
   epochs in which the head answered, back from the newest to the first it
   missed (`answered_run`): an exploration-only proof, a refused or absent
   proof, or too many failed scored calls is a miss. An epoch with no
   verified proof at all is not recorded and breaks nobody's run (as v3's
   `Window.current_run`). A holder's missed epoch is a fact the seat
   package reads (`answered_in`, and `answered` in the published evidence);
   this package does not act on it.
6. **The same cells.** The cells rule B grades with are those the pick-cost
   table's inputs count (`menu_inputs.graded_cells`): a scored (question,
   entry) some verified proof answered without failing, one vote per
   coldkey, over the same verified proofs (after the failure bound).
7. **Published and rebuilt** (I7). The window keeps each epoch's record
   (`Window.picks`, in the window file only when present); the reveal's
   `picks_v4` field carries the outage flag, the proofs not counted, each
   answered head's values (int64, base64) and every serving head's evidence
   (whether it answered, its run's first epoch and length, its questions,
   the bar, the paired epochs and questions, `passes` and the bound's
   published `lower`), and `v2_state.picks_digest` hashes it. A rebuild
   reads the records back from the reveals (`v2_rebuild.picks_from_reveal`),
   and reads an exploration-only head's empty routing row in a v4 reveal as
   no answers (in a v1-v3 reveal it is still refused). v1-v3 windows and
   reveals carry nothing new.

**Spend (I5).** An odds-only miner's bill is its exploration (the entry
"v4 exploration measures every entry": at most $0.55 expected for the
cost-aware part and $1.10 for coverage) plus its VM; answering the scored
questions adds about $4.65 an epoch at the v4 mix (SEAT_MINIMAL_V4.md 5.1),
only in the epochs the miner chooses or holds the seat.

Enforced by `tests/test_scored_optional_v4.py` (the field, its hash and
strict read; v1-v3 proofs unread; full and exploration-only proofs verify;
partial, unsaid and mismatched ones refused; the TD's exploration-only run
making no scored call; the miner's modes and its holder read),
`tests/test_picks_v4.py` (the constants; V from `BENCHMARK_LAMBDA` alone;
the arithmetic on a hand-worked case; identical heads; failed calls; the
exact cells equal the shared grades and the pick-cost table's cells; the
run, its restart, the open seat; each epoch at its own table across a
refresh; the failure bound, the outage, one operator's hotkeys; the
published form, the window file and the rebuild; run_v2_epoch end to end;
and the design's pass rates for routers one point better, equal and one
point worse reproduced at 1,000 seeded runs within five percentage
points), `tests/test_picks_v4_attacks.py` with the five picks cases of
`run_miner_attacks.py` (a partial scored set, foreign scored results on an
exploration-only proof, a holder that stops answering, answering only the
epochs that suit, junk exploration past the bound), each broken once its
rule is taken out, `tests/test_v4_loop.py` (a holder answering every epoch,
a miner switching on mid-run and an odds-only miner through both
validators' loops, every proof verified, the evidence identical on both
and rebuilt from the root's reveals), and the `picks_v4` stage of
`scripts/check_determinism.py`.

The seat step (S4, the entry "I3 — v4: the seat in three rules") reads
`picks_check`, `answered_run` and `answered_in`; the `picks_v4` evidence is
still published against the holder going into the epoch, and the seat's
own rule B verdict, against the bar it decides, is in `seat_v4`. Not yet
enforced, because the code is in another package: the S3 constants in the
consensus digest (W11, at activation, with the other v4 constants: adding
them now would change the digest every v3 validator publishes). Odds for
heads that did not answer the scored questions are S2's (the labels entry
above): every verified head has odds every epoch, an odds-only miner
included, and has no picks record.

### I3/I4 — v4: the memorisation check, and the unpublished reserve it reads (package S5; built ahead of v4, nothing reads it before a v4 activation block)

`docs/decisions/SEAT_MINIMAL_V4.md` 6; `fugal_subnet/memo_v4.py`. A head is
small on purpose; this is the second line against one whose skill comes from
outcomes already published. What must stay true:

1. **The published set is consensus state** (I1, I7). Per pool question, the
   first epoch whose reveal published an outcome on it (`memo_v4.Published`;
   `published_ids`: a scored question, any exploration answer, a pooled
   label). It is seeded at the activation from the pinned
   `routing_data/published_v4.json` (reviewed copy `data/published_v4.json`,
   sha256 pinned in `scripts/check_safety_invariants.py`; built by
   `scripts/build_published_v4.py` from the named reveals e00026189..e00026509
   with each reveal's sha256 in `data/observations/
   published_v4_e00026189-e00026509.json`, and `build --check` rebuilds it
   byte for byte), then brought forward by the one rule of item 6: the
   root's reveals, each folded at the epoch the chain names it, on every
   node and TD alike (`memo_sync.ChainSet`; never a node's own reveals).
   Epochs fold in order; a retry of a folded epoch changes nothing and one
   that would is refused. An epoch reads the set as of E - 2
   (`Published.view`), whatever a node has folded since, and that view's
   digest is in the epoch's reveal (`memo_v4.published_digest`) and, through
   `memo_digest`, in `v2_state`, the consensus view: a node with another
   published set differs there in the epoch it diverges.
2. **The reserve is spent by one draw, rationed for the whole field.** Epoch E
   spends F = ceil(R / `FRESH_RESERVE_EPOCHS_V4`) (1,200) of the R questions
   not published through E - 2, drawn by the epoch nonce alone on the pinned
   mix over the categories that still have a reserve
   (`memo_v4.fresh_questions`), and every hotkey's private set holds all of
   them. The number of hotkeys never changes F: a reserve of 1,200 or more
   lasts 60 days with no new questions. Every other draw of the epoch reads
   only questions published through E - 2 (`epoch_plan.plan_v4` with the
   published set, whose `pool_index` is a `memo_v4.ReserveIndex`: the scored
   slice, the rest of each private set, proposal measurement), and a
   category with fewer published questions than one draw can take
   (`PUBLISHED_MIN_PER_CATEGORY`, 463) is left out of them, so no draw comes
   back short. `plan_v4` is still the one constructor, and a plan built with
   the published set refuses another pool.
3. **Weights stay exact** (I1, I3). The fresh questions are members of the
   private set like any other: it keeps its 112 questions, they are split
   68 / 44 by the miner's keyed rank of every question, and each part's
   entries are its shares' draw (`explore_weights.assign_by_share`), so a
   private pair's weight is 1 / (M pi_private) exactly, fresh or not. No miner
   chooses which of its questions are fresh: the verifier's expectation
   (`verify.expected_v4` on the epoch's plan) holds the epoch's fresh set, and
   a proof answering another set fails the exploration check.
4. **The check, exactly** (`memo_v4.memo_evidence`). A head's labels against R
   (`labels_v4.eligible`) split into seen (the question was first published
   before the epoch its row counts from, `Side.row_since`) and unseen. Within
   each benchmark with at least `MEMO_MIN_QUESTIONS_V4` (5) questions in both
   parts, the gap is mean skill on seen minus unseen labels, weighted across
   benchmarks by 1 / (1/n_seen + 1/n_unseen). The bound's items are the
   questions (every operator answers every fresh question, so a question's
   labels move together), scaled by a common integer so that
   `seat_bound.bound_from_strata` evaluates the bound's inequality on the gap
   itself, in integers and Fractions. A head is refused when, with
   `MEMO_MIN_LABELS_V4` (500) labels in each part, the bound passes at
   `MEMO_MARGIN_POINTS_V4` (1 point). Comparing within benchmark is
   load-bearing: on the published v3 epochs two heads would be refused if the
   benchmarks were pooled, none is within them.
5. **The seat reads the verdict it publishes.** When `run_v2_epoch` is
   handed the epoch's memo (`memo_v4.EpochMemo`), every head the v4 seat
   keeps after `seat_v4.observe` (the holder, the history and every
   standing head, serving this epoch or not) is judged once, on the window
   holding the epoch, through the seat's own view of it (`seat_v4.side_of`:
   a successor's inherited rows count from its predecessor's commit, so
   succession does not restart the split) (`memo_v4.verdicts`). The refused
   heads are `seat_v4.decide`'s `memo_refused`; the same evidence is the
   reveal's `memo_v4` (`memo_for_reveal`, every head the seat keeps), with
   `memo_digest` and `seat_digest` (whose evidence carries each head's
   `refused` flag) in `v2_state`. Without a memo no head is refused and no
   memorisation field is written, the epoch exactly as before.

Enforced by `tests/test_memo_v4.py` (the fold, its retry and its refusals; the
view and its digest; the state document read strictly; what a reveal
publishes; a rebuild equal to the live fold; the seed's rebuild from the
committed observations, its counts on the pinned pool, and its reading for
a pool; F and the 60-day reserve whatever the hotkeys; the fresh questions
unpublished, the same on every node and for every hotkey, in every private
set; the scored slice, the rest of the private set and measurement
published only; the parts' sizes and entry draws unchanged; a fresh
question in the cost-aware part at 68/112; a category without a reserve and
one with too few published questions; the gap and the verdict against the
formula in Fractions; benchmarks left out, the minimum, questions as items,
eligibility, seen by row; and on the 44 published v3 epochs, from
`data/observations/memo_v4_labels_e00026466-e00026509.json`, no head refused
and two refused only when pooled), `tests/test_memo_v4_attacks.py` (a planted
memoriser refused once 500 unseen labels are in while an honest head of the
same overall skill is not; an honest head skilled on one benchmark not
refused; a proof that answers other questions than the fresh ones refused;
a validator with a different published set visible in `v2_state`; each
shown to get through with its rule taken out), the `memo_v4` stage of
`scripts/check_determinism.py`, and `check_safety_invariants
.check_published_v4_pinned`.

With the optional scored questions and rule B (the S3 entry above):
`tests/test_memo_v4_with_picks.py` (the TD's harness on an epoch's plan
with the published set makes a proof with the scored questions on and one
with them off, both verified against one expectation, whose exploration,
the fresh questions included, is each TD's own draw; the absolute failure
bound counts a failed fresh question like any other exploration call; a
window with labels, odds-only heads and picks records reads back with the
same memorisation evidence, and a v1-v3 window file holds nothing of v4;
one epoch given both `picks` and `memo` publishes both blocks and digests,
each input adding only its own fields), and `tests/test_v4_loop.py` (the
loop passes the memo every v4 epoch: the root and the follower publish the
same `memo_v4` and `memo_digest`, the published set each holds holding every
question a proof carried an outcome on). The seat's reading of the verdict (5): `tests/test_v4_seat_memo.py`
(v4 epochs through `run_v2_epoch` on a constructed window,
`fugal_subnet/attacks/memo_seat_world.py`: a refused holder is not the bar,
the seat opens to R and it is not paid, and the same epoch without the memo
holds it; a refused head cannot fill the seat or stand in rule C's order; a
holder not serving is still judged, and loses the seat to an honest
qualifier; a successor is refused from its inherited rows, where its own
commit would give it almost no labels; a follower handed every input in
reverse, its window and seat read back from file, publishes the same
`memo_v4`, `seat_v4`, `v2_state` and weights), the third scenario of
`tests/test_v4_seat_loop.py` (both validators' real loops, nothing handed to
them: the seed publishes the half of the pool a sharp head is confident on,
the fresh draws spend the other half, and the holder is refused once its
unseen labels are in, the seat open and unpaid on both, byte for byte),
`tests/test_v4_reveal_budget.py` (`memo_v4` at its largest shape inside the
reveal read bound), and the third part of the `seat_v4` stage of
`scripts/check_determinism.py` (those epochs with a refused head, inputs
reversed under `--perturb`).

6. **The set advances only by root reveals the chain names, the same on every
   node, and never waits on the root** (`fugal_subnet/memo_sync.py`,
   `ChainSet`; package W16). At each epoch boundary b every node (the root,
   every other validator, every miner's TD) reads the root's reveal
   commitment pinned at b's block (the read the menu makes); when it names a
   reveal newer than every one folded, that reveal's questions (its bytes
   hashing to the committed sha256) are folded as first published at
   b - 2, else nothing is. The set as of epoch E is the state after E's
   boundary: in steady state the root's reveals through E - 2, each at its
   own epoch. One view per epoch: E's plan (`epoch_plan.plan_v4(pool,
   published=<the view>, epoch=E)`, on the one pool object every draw of
   the epoch reads) and E's verdicts (`memo_v4.epoch_memo` on the plan's
   reserve index and the same view) read the same set, and the reveal names
   it (`memo_v4.published_digest`). Consequences:
   - *A root that is down or late moves nothing*: the set stays as it was and
     every TD proves, and every validator checks, on it. Its backlog is
     folded at the first boundary whose pinned read names it, on every node
     at once. A reveal never named at a boundary (published in a batch whose
     newest alone was committed, or behind a failed commitment) is never
     folded; a commitment naming a reveal older than one folded is ignored.
   - *Kept and restarted*: the state (set, newest reveal folded, last
     boundary read; `memo_sync.HELD_FORMAT`) is beside a validator's state
     file (`<state>.published_v4.json`, written atomically before it) and in
     a TD's state directory; a restart reads only the boundaries since. A
     node with no state anchors on the snapshot the reveal its current read
     names (then reads the boundaries after it), else starts from the seed
     and reads every boundary after it (across the block: the root's v3
     reveals). At most `MAX_FOLD_EPOCHS` boundaries are read in one go; a
     node further behind keeps what it read and goes on from there at its
     next call (v0.16.2), so it reaches the same set over several epochs.
     From v5 a miner's TD builds no v4 plan (a v5 proof never reads it) and
     so never advances the set; validators still do, every epoch.
   - *The root publishes the snapshot* (`memo_sync.SnapshotPublisher`):
     before committing a reveal whose `memo_v4` names a view, it puts that
     view's canonical bytes (`memo_v4.snapshot_bytes`, whose sha256 is the
     named digest) in its store at `<netuid>/published/<digest>.json`,
     create-only, and reads them back. A reader takes bytes only when they
     hash to the digest, are at most `memo_v4.MAX_SNAPSHOT_BYTES` (8 MiB; the
     whole pinned pool published is about 1.5 MB), are the canonical
     document, name only this pool's questions and are the view named
     (`memo_v4.published_from_snapshot`).
   - *Every node checks the root*: a reveal it folds whose named view differs
     from its own state is an ALARM (a validator goes on with the chain's
     set; a TD makes no proof on it). The only epochs a node cannot check
     are those whose named reveal it cannot obtain (no bytes from the root's
     store or a mirror), as a menu whose bytes cannot be had: the anomaly
     `published_set_unavailable`. A failed pinned read fails the epoch,
     which is retried, as for the menu.

Enforced (6) by `tests/test_memo_sync.py` (the snapshot's bytes and their
strict reading; the snapshot published before the commitment; the rule:
steady state, the root down and its backlog, a stray older commitment, a
named reveal that cannot be had, a failed read, the state kept across a
restart, a snapshot anchor and tampered snapshot bytes, an ALARM and a TD
stopping on a contradicted named view, the TD's plan per epoch), the loops:
`tests/test_v4_loop.py` (every reveal carries `memo_v4` and the same
`memo_digest` on root and follower, the named digest the chain's view, the
epoch's fresh questions in every miner's exploration, the snapshot at its
digest, no ALARM), `tests/test_v4_published_loop.py` (the root down for one,
three and eight epochs: every TD proves and every follower checks every
proof every epoch, the backlog folded when named, a failed commitment and a
stray older one, a follower restarted during the outage and one restarted
without its set, a TD restarted with nothing kept, a `--once` retry; every
node's set the chain's and every reveal's `memo_v4` the same), the root's
outage in `scripts/rehearsal_v4.py` (proofs and checks through it),
`tests/test_v4_flip.py` (the set crosses the block from the seed), the third
scenario of `tests/test_v4_seat_loop.py` (a holder that memorises is refused
and the seat opens, nothing handed to the loops), the `published_v4` stage
of `scripts/check_determinism.py`, and the published-set cases of
`fugal_subnet/attacks/run_miner_attacks.py` (snapshot bytes past the cap,
another set's bytes, malformed, foreign ids, a question twice, a reveal
naming a set that leaves out published questions; each shown to get through
with its rule taken out in `tests/test_memo_sync.py`).

Still open: one view per epoch means a question first published in the
reveal of E - 1 counts as unpublished in E's verdicts for a head whose row
counts from E (its labels on it are unseen until the next epoch's view);
the window is judged again every epoch. While the root is down, questions
the followers' own reveals publish are not in the set (only the root's
committed reveals count), and a reveal never named at a boundary is never
folded: such questions stay in the reserve and may be drawn as fresh again
(at most F a epoch, about 14 at the pinned pool). A node with no state that
anchors exactly while the root's commitments are out of order (an older
reveal committed after a newer one) takes the newest reveal folded from the
commitment at the anchor's boundary; the root's own publisher never commits
out of order. The label, odds and seat digests of a validator after a missed
epoch are verify-and-resync's to bring back ("the v4 flip" above); its
published set agrees from its first v4 epoch. The v4 constants are in the
consensus digest (activation package). Residual: the check sees only
outcomes the subnet published; a miner who pays to label reserve questions
itself is not seen (about $560 for a 7,000-question reserve on a dozen
entries).

### I1/I3/I4/I6 — v4: the menu lifecycle: proposals filed on chain join first, provisional, and the field decides them (FAST_CROWN_V4.md 18; built ahead of v4, nothing reaches it before a v4 activation block)

`fugal_subnet/chain_proposals.py` (the documents, the commitment fields,
the admission and the delta), `fugal_subnet/join_step.py` (the root's step
and the followers' audit), `menu_state` (provisional records, the gates),
`menu_publish` and `td_v4` (every reader applying the delta). Epoch by
epoch, for a proposal filed in epoch k:

- **k: filed.** The miner serves a proposal document (canonical JSON, at
  most `PROPOSAL_MAX_BYTES`: its hotkey, model, reasoning, at most two
  pinned hosts, one quantization; no price, no limit) and commits
  `proposal:<sha256>` as its commitment's second field, beside its head in
  the first, one transaction (`set_commitment_fields`). The first field is
  the one every reader before v4 reads (`decode_metadata` reads field 0
  only), so a pre-v4 node reads every commitment as before.
- **k, block B: the root's pinned read.** B is `join_margin` blocks before
  the boundary of k + 1 (min(30, max(2, blocks per epoch / 5)); on finney
  30 blocks, 360 s, against a budget of 12 s of reads, 60 s of fetches,
  90 s of publication, 48 s for the commit and a 5-block slack:
  `commit_slack`). The root reads every commitment at B, the hotkeys its
  reveal of k - 1 lists as verified (`served_v4`: a proposer must have
  served the epoch before; of the well-formed proposals of hotkeys
  registered at B that served it, the `MAX_CONSIDERED` lowest hotkeys are
  considered, the cut made after that filter, `chain_proposals.candidates`),
  fetches each document by hash from the
  proposer's axon and each model's public listing, and admits in the order
  (the documents all at once, in one event loop with its own HTTP session,
  `join_step.ProposalFetcher`: each within `JOIN_FETCH_TIMEOUT_S` and
  `RESPONSE_MAX_BYTES`, no redirect followed, the whole within
  `JOIN_FETCH_BUDGET_S`; a box that hangs, refuses or sends too much costs
  only its own proposal, `unfetched`, which waits on chain;
  tests/test_v4_join_fetch.py on loopback servers),
  HMAC(block B's hash, proposal hash), which nobody chooses: one proposal
  per coldkey an epoch; cooldowns (id and coldkey); at most one join below
  ten serving hotkeys, two from ten; the cap and `MENU_MAX_PROVISIONAL`;
  an effort only on hosts whose listing takes `reasoning_effort`; a listed
  price within the ceiling (`menu_rules.MAX_PRICE_IN_PICO`,
  `MAX_PRICE_OUT_PICO`: $25 / $100 per million tokens, against $8 / $40
  for the pinned seed's dearest entries; `refused:price_above_ceiling`,
  re-run by every node's and TD's `check_delta`); the
  compiled rules under the list the base menu names. Each verdict is in the
  delta (`joined`, `not_served`, `unfetched`, `unread`, `malformed`,
  `coldkey_once`, `no_place`, `refused:<code>`), with the documents and the
  listing reads it used.
- **k, before the boundary: published, then committed.** The delta is put
  in the store by its hash and read back, then the root commits
  `join:<epoch id>:<sha256>` beside its reveal pointer (`RootFields`: each
  write carries the newest of both). A root that is late, absent or
  refused commits nothing for k + 1: every node applies an empty delta and
  the proposals stay on chain for the next boundary.
- **k + 1: provisional.** Every node and TD reads the root's join pointer
  at the boundary and applies the delta to the base menu
  (`chain_proposals.check_delta`: bytes within `DELTA_MAX_BYTES`, at most
  `MAX_SERVING` (65,536) serving hotkeys stated, canonical,
  for this base menu and this block, and the admission re-run on the
  delta's own contents gives exactly the delta). A refused delta is an
  empty one. The new entry is provisional (`scored_from` =
  `PROVISIONAL`, a record in `MenuState.provisional`), priced from the
  root's listing read, with the menu's median token means; every miner's
  coverage is aimed first at it (`explore_weights.coverage_first`); its
  calls run on the TD's own deadline and budget and are left out of the
  failure bound, the outage rule and health; its labels score no head. A
  TD does not call it when its own listing read prices it above the menu
  price by more than the price step or above the ceiling
  (`td_v4.overpriced`), and its exploration calls stop at
  `harness.PROVISIONAL_SPEND_CAP_USD` ($40) a box an epoch of REALISED
  cost, all provisional entries together (each attempt held back at its
  worst case first: `PROXY_MAX_ATTEMPTS` x (answer limit x output price +
  prompt bound x input price), at the dearer of menu and listing price).
  Followers recompute the admission from their own chain read and fetches
  and publish the differences (`join_audit`; ALARM like the menu audit).
- **k + 2: still provisional;** the step scoring k + 1 decides it.
- **k + 3: full or gone.** The gates read the field's labels from its join
  through the scored epoch: the median coldkey's answered share (each failed
  call retried once) at least `min_answered_bp` (from v5.2, the menu of
  R + 1 on: one coldkey with at least `PROPOSAL_MIN_CALLS_V5_2` (20) calls and
  that share, `menu_state.answered_by_one`); its measured call costs
  something; some category at the accuracy floor; no full entry clearly
  better at no greater cost; no full sibling of the same model within
  `SIBLING_MARGIN_PPM` (2 points) of its accuracy unless more than
  `SIBLING_CHEAPER_BP` (20%) cheaper. Passing, it is full from the new
  epoch: its measured rate and (from 30 pairs) token means from its labels,
  its price from the epoch's votes, a missing row then scored at odds 0,
  and the 20-epoch displacement shield runs. A missing row counts from the
  head's LINE (`labels_v4.Side.line_since`: the earliest epoch any of its
  rows counts from, which is its own commit, or for a successor its line's
  origin commit while an origin row is on the menu), so re-committing a
  successor with the same rows does not restart it; a row a head adds
  counts from its commit (`Side.added`: the line's earlier epochs are
  missing), and a changed row or a head under another coldkey inherits
  nothing (`tests/test_v4_missing_row_line.py`). Every node derives the line
  from the published seat state (`since`, `rows_since`). Failing, it is retired with
  its gate's record and its proposer's coldkey waits the cooldown.

Removed with this: the proposer's measurement, its ledger and spending
ceiling, make-up epochs, the pending list and the queue, the proof's
`proposal` and `measure_for` fields. Where each concern lives now: a
cherry-picked or partial measurement (the field's draw, exploration
verified exactly; a proof with a measurement is refused as read); a
proposer's unbounded spend (no proposer spends; a dead new host costs a TD
at most `PROVISIONAL_BUDGET_S`); one coldkey filling the pipeline (one
admission per coldkey an epoch, the join limit, the provisional cap);
re-filing at once (id and coldkey cooldowns); a filing off the list (the
admission under the list in force); a root that lies about joins (every
node re-runs the admission on the delta; followers audit the chain read).

Enforced by `tests/test_v4_chain_proposals.py`, `tests/test_v4_join_loop.py`
and `tests/test_v4_loop.py` (through the shipped loops),
`tests/test_menu_entry_listing.py` (efforts, siblings, first-party marks
and tiers against the recorded listing), `tests/test_reveal_read_limit.py`
(one reveal size limit for every reader), the root-delta and proposal cases
of `run_miner_attacks.py`, the `menu_derivation` and `provisional_gates`
stages of `scripts/check_determinism.py`, and `scripts/rehearsal_v4.py`
(filed at F+1, provisional at F+2, full from F+4).

### I3 — v4: the seat in three rules (package S4; built ahead of v4, nothing reaches it before a v4 activation block)

`docs/decisions/SEAT_MINIMAL_V4.md` 3.3 to 3.8, 4.3, 4.4;
`fugal_subnet/seat_v4.py`, called by `run_v2_epoch` for a v4 epoch. One
pure step an epoch, `seat_v4.seat_step(prev, epoch=, window=, serving=, rows=,
copy_state=, menu_ids=, blocks_per_epoch=, floor_block=, salt=,
memo_refused=, allow_take=)`: `observe` (the epoch's heads: seen, new, or a
successor), then `decide`. What must stay true:

1. **The bar.** The holder is the bar when it stands (it answered the
   scored questions, at most 34% failed, in this epoch or one of the
   `STANDING_EPOCHS_V4` - 1 = 2 before it), R does not beat it (rule A) and
   the memorisation verdict does not refuse it; otherwise the bar is R and
   the seat is open.
2. **Rule A, the odds test.** X beats Y when `seat_bound` passes on X's Brier
   gain over Y on their labels (the entry "v4: the labels a head is scored
   on"), margin `ODDS_MARGIN_POINTS_V4` (0.1 Brier points),
   `ODDS_MIN_PAIRS_V4` (1,500) labels and n0 the same.
3. **Contenders.** A head other than the holder is a contender when it
   stands (verified in this epoch or one of the two before it, itself or a
   predecessor it succeeded), answered the scored questions in one of those
   epochs, is not refused, beats the bar (A), and is not shown to route
   worse than the holder (the bound of the holder's net value over it, margin
   +1.5 points, on its answered run, does not pass). R is the earliest
   contender of all. A head that never answers the scored questions bars no
   one.
4. **Qualifiers and rule C.** A qualifier is a contender that answered the
   scored questions this epoch, passes rule B against the holder (or, with
   the seat open, against the last holder if 1,000 of its questions are
   paired with it, else the count of 1,000 alone), and beats (A) every
   contender earlier than it, R first (`seat_v4.must_beat`). Precedence is the
   first commit of the head or of its earliest predecessor; commits at or
   before the v4 activation block tie at it and are ordered by the digest
   salted with its block hash (`copy_rule.seniority`); then the head's hash.
5. **The seat.** If there are qualifiers the one committed last takes the
   seat; it is unique (every other qualifier is a contender earlier than it,
   so it beat each of them), and the holder it replaces goes to the history.
   Otherwise the holder keeps the seat, open or not: a seat is never emptied
   without a replacement. At the v4 activation the seat is empty, and the
   miner share burns until the first qualifier (about five epochs: 1,500
   labels over R and a 1,000-question run). No arrival order, no random
   stream and no ranking of margins is read.
6. **Pay.** 85 / 10 / 5 (`PAYOUT_SEAT_SHARES`) over the holder and the two
   holders before it, to the UID serving the seat's head or its successor. A
   seat pays when its head is live (verified; the holder with its scored
   answers this epoch), R does not beat it and the memorisation verdict does
   not refuse it; an unpaid seat's share goes to the holder, an unpaid
   holder's share burns. No weight ramp, and `MAX_WEIGHT_DELTA` is not
   applied to a v4 vector.
7. **Ownership.** `copy_rule.classify`, unchanged: an exact copy under
   another coldkey is not a head (not scored, seated or paid). Under v4 the
   copy rule keeps a retired head's record for `STANDING_EPOCHS_V4` epochs,
   and the seat serves only a head whose record names the first commit it
   recorded (`seat_v4.seat_serving`).
8. **Succession.** A head first seen this epoch is the successor of the
   newest head its hotkey committed before it when both belong to the same
   coldkey, that head is not served this epoch, and every row it has for an
   entry on this epoch's menu is in the new head byte for byte (per-row
   digests `sha256(entry id || 0x00 || weights || bias)`, little-endian
   float64, published in the seat state). A successor inherits the seat or
   history seat, the precedence, the standing and the evidence: each
   inherited row counts from its predecessor's (`rows_since`, so its odds are
   computed from there), and its predecessors' real-picks answers are read as
   its own (`lineage_records`, at most `MAX_PREDECESSORS` back: the evidence
   window, `SEAT_WINDOW_EPOCHS_V4` (48); each predecessor was its line's head
   for at least one epoch, so one it no longer keeps was head only in epochs
   that have left the window, however often the line is re-committed). Its
   new rows count from its own commit. A head that changes an existing row is a
   new head; one under another coldkey or hotkey inherits nothing.
   **A successor's odds before its own commit are its predecessors' stored
   odds** (`labels_v4.predecessor_odds`, read by `labels_v4._scored`, so by
   rules A and C, R's test and the memorisation check alike): for an epoch
   before its commit, the odds of the most recent of its `MAX_PREDECESSORS`
   predecessors that has odds for that epoch and was the line's head then
   (the epoch is before the `since` of the head after it; the seat state
   keeps each predecessor's own `since`, `HeadState.predecessor_since`,
   published as `"hash:since"`). They are exact on every label the successor
   is scored on: before its commit those are the labels of its inherited
   rows, each byte for byte in every head of the line since the one that
   added it, and a head's odds on a pair depend only on the row for its
   entry. A predecessor's odds for an epoch after it was succeeded (its
   bytes served again) are not read, a gap in a predecessor's own epochs is
   not filled from an older one, and an epoch no predecessor covers (a gap,
   or older than the oldest predecessor kept) is computed from the successor's
   own bytes as late odds; `v2_epoch.late_epochs` lists only those. Nothing
   new is published for an epoch read this way: the odds are the ones the
   predecessor's reveals published, which a rebuild and a replay hold for as
   long as the epoch is in the window (the window drops an epoch's odds and
   its labels together). A head with no predecessor reads and publishes
   exactly what it did before.
9. **A holder lacking a row when an allowance ends** is scored certainly
   wrong on that entry's labels; once R beats it the seat is open, and the
   latest qualifier takes it that epoch; with none the holder keeps the seat,
   unpaid while R beats it. No ghost and no burn while a qualifier exists. A
   holder that adds the row by succession keeps everything.
10. **The memorisation verdict is an input** (`memo_refused`, head hashes):
    a refused holder opens the seat, a refused head is neither a contender
    nor a qualifier, and is not paid. `run_v2_epoch` computes it when handed
    the epoch's memo, for every head `observe` keeps, through `side_of` (the
    memorisation entry above, item 5); without a memo it is empty.
11. **Published and rebuilt.** The seat state is `v2_state.seat`
    (`seat_v4.to_dict`, marked `"protocol": 4`: the holder as `champion`, the
    epoch it took the seat, the history, and every head the seat keeps with
    its owner, hotkey, first commit, `since`, `seen`, origin, inherited rows,
    predecessors and row digests); the evidence is the reveal's `seat_v4`
    block (the bar, whether the seat is open, the holder's standing and R's
    bound over it, the precedence order, and per head its precedence,
    standing, rule A against the bar, the reverse picks bound, rule B, each
    rule C comparison as `index:labels:bound:passes`, whether it qualifies
    and the reasons it did not, in words), hashed in `v2_state.seat_digest`;
    the reveal's `champion` block names the holder (`champion.champion`,
    which `td_v4.seat_holder_from_reveal` reads) and the event. A v4 reveal
    writes no `pending`, `confirm_from`, `ghosts`, `high_water`, `burn_in`,
    `odds_shadow` or `frame_excluded_coldkeys`. A rebuild from the root's
    reveals reproduces the seat state and window; a follower's re-anchor
    takes the reference's state and replays its own epochs after the
    snapshot on it (`v4_replay`, "Verify-and-resync" above;
    `seat_v4.carry_seen` serves only a re-anchor made without the epochs'
    records, which the validator does not make). Late odds are published at
    most `LATE_ODDS_SLOTS_V4` (32) head-epochs a reveal, newest first, the
    heads in an order that turns with the epoch; the rest follow in the next
    epochs. **The heads a seat decision reads take their rounds first**
    (`seat_v4.late_odds_first`, passed to `v2_epoch.late_epochs` as
    `first`): the seat holder and every head that, itself or through a
    predecessor it succeeded, has a counted challenge in this epoch or one
    of the `STANDING_EPOCHS_V4 - 1` before it (`seat_v4.challenged_recently`,
    the same predicate that makes a head a contender), in
    the schedule's order among themselves; every other head then takes its
    rounds with the slots left. A pure function of the window and the seat
    state, so every node chooses the same; with no such head, or slots for
    every head-epoch, the choice is what it was without the priority
    (`tests/test_v4_late_odds_priority.py`; the fourth part of the `seat_v4`
    determinism stage holds a returning head that answers against two that
    owe nine epochs each). A successor takes none for an epoch its predecessors' odds stand
    for (item 8). **One read bound for a reveal**: every reader of a reveal
    names `reveal_sync.MAX_REVEAL_BYTES` (96 MiB), defined there once: the
    follower sync's fetch, the validator's read of its own reveal, the
    miner's holder read (`td_v4.MAX_HOLDER_REVEAL_BYTES`) and the root
    summaries' read (`menu_publish.MAX_REVEAL_READ_BYTES`), so no node refuses
    a reveal another reads. A worst-case reveal at 256 UIDs is held to three
    quarters of it (72 MiB; `tests/test_v4_reveal_budget.py`), so growth is
    noticed with room to spare. The bound decides no reveal's content: the
    v1-v3 reveals the same fetch reads are about 0.6 MB, and a larger bound
    only lets a node read more of an object it then hashes and checks as
    before.
12. **What v4 does not run** (section 12): the bootstrap, the confirmation
    phase, ghosts and resume, the high-water marks, the accuracy floor, the
    hard weight, the first-fill ranking, the burn-in counter, the senior bars
    as a separate rule, v1 dedup, the v1-frame and agreement detectors (the
    plausibility check reads `EXPLORE_PRIVATE_MIN_SAMPLES_V4`), and the
    weight cap. The v1-v3 path is unchanged.

**Residuals, accepted (3.9).** A copy of a head absent for more than
`STANDING_EPOCHS_V4` epochs is no longer barred by it
(`tests/test_v4_seat_attacks.py` documents it); the holder withholding its
scored answers is unpaid for each such epoch; an earlier contender can fit a
later head's new row from its published odds and add it by succession (4.4).

Enforced by `tests/test_seat_v4.py` (every clause on the seat's synthetic
world, `fugal_subnet/attacks/seat_v4_world.py`, at the design's constants:
the fill, the bar, one, two and three missed epochs, an open seat with and
without a qualifier, R beating the holder, the memorisation verdict, the
latest qualifier unique and order-independent, equal heads, a near-copy
through a miss, a contender that stops answering or routes worse, an earlier
head that never answers, picks two points worse, the salted tie, an
untrusted window, 85 / 10 / 5 with unpaid shares, succession and its three
refusals, a successor contender against a later near-copy, the three cases of
4.3, the published state and its refusals, a re-anchor, and that the v4 seat
names none of the removed rules' constants), `tests/test_v4_successor_odds.py`
(the predecessors' odds two and eight deep and not beyond, a predecessor
with gaps, odds after a succession not read, a successor that added rows, a
changed row, another coldkey or hotkey reading nothing, the evidence read
through the predecessors equal to the successor's own, `late_epochs` never
listing a covered epoch, and at the design's late-odds bound a challenger
taking, and R opening the seat, in the same epoch whether the holder is
re-committed each epoch or not), `tests/test_v4_successor_odds_loop.py`
(the same take through the real loops, root and follower agreeing, the
rebuild and a replay across the successions), `tests/test_v4_seat_attacks.py`
with the four seat cases of `run_miner_attacks.py` (a near-copy of an
earlier head, the same while the original misses, a changed head borrowing
an earlier commit's precedence, a head that is re-committed each epoch
keeping its evidence), each broken once its rule is taken out (rule C, the
standing window, byte-identical succession, the predecessors' odds),
`tests/test_v4_seat_loop.py`
(the scenarios of section 11 through a root's and a follower's real loops and
real miner epochs, the follower given every input in reverse order: the fill,
an odds-only miner turning its scored questions on and taking the seat, a
near-copy and an exact copy never winning, a new entry joining with heads
with and without its row, the holder adding the row by succession, two
missed epochs kept and three lost to the latest qualifier; the rebuild from
the root's reveals, the miner's holder read), `tests/test_v4_reveal_budget.py`
(the worst-case reveal), `tests/test_seat_v4_simulation.py` (no head with
zero edge seated, and a head 0.5 points better seated in about eight epochs
at the recommended budget; `scripts/experiments/experiment_seat_v4.py`), and
the `seat_v4` stage of `scripts/check_determinism.py`.

Not yet enforced, because the code is in other packages: a memo handed to
the live epoch (the validator, its sync and its rebuild pass none today, so
`memo_refused` is empty on every live path; the memorisation entry above);
and the S4 constants (`ODDS_MARGIN_POINTS_V4`,
`ODDS_MIN_PAIRS_V4`, `STANDING_EPOCHS_V4`, `LATE_ODDS_SLOTS_V4`,
`EXPLORE_PRIVATE_MIN_SAMPLES_V4`) in the consensus digest (W11, at
activation, with the other v4 constants).

## Attack surface by actor

**Miners** control: the bytes their axon returns, their head weights, when they
commit, and how many identities they register. TEE constrains them: results are
hardware-attested, costs are metered, and the runtime image is measurement-pinned.

**Other validators** control: their own published reveals and weights. Yuma
consensus plus `MAX_WEIGHT_DELTA` bound the damage (for a v4 vector Yuma
alone: every input to it is a published consensus decision); `consensus.py`
detects it.

**TEE escape:** If a miner breaks out of TDX (extremely unlikely — Intel
patches are fast), they could fabricate results. Defense: measurement pinning
detects tampered runtime images, and DCAP verification validates the attestation
chain against Intel's infrastructure.

**Benchmark datasets** are pinned by revision, so upstream changes cannot
silently alter the question pool.

## Known gaps

**Pool memorization (open, bounded 2026-10-14).** The question pool is public
and finite (21,553 questions in v1; 28,986 in v2, where the slice fills
category quotas first and the same share cap applies within a category). A miner willing to pay once to evaluate every model on
every question could publish a head that encodes the resulting lookup rather
than a routing policy. It would score well here and generalize to nothing.

What bounds it is head capacity: a linear head memorises about 2,000–2,500
questions (`docs/decisions/HEAD_EFFICACY.md`, experiment 2). What the 2026-10-14
diligence review found (finding 6) is that the slicer undid that bound: equal
per-benchmark quotas gave AIME, GSM8K and IFEval — 2,511 questions, confirmed
memorisable as a set (experiment 4) — 180 of 300 slots, so a lookup table the
size of the head's capacity bought 60% of every score. `SLICE_SHARE_FACTOR`
(1.5) now caps a benchmark's share of the slice at 1.5× its share of the pool:
the small three hold 17% of the slice, MMLU 48%, and a 2,500-question
memoriser buys 17% of a score. That is the accepted residual; closing it
needs questions that are not in the public pool, which the design rejects.
**v2 (2026-11-09, Fable review item 4):** v2's small sets are the olympiad
math sets and IFEval (2,118 questions). With the hard category weighted 50%
to them and the hard weight of 2 they carried 27% of the seat test's net
value, and every cell's grade is published, so the lookup table costs
nothing. The hard category now splits by pool size (`BENCHMARK_WEIGHT_V2` is
empty): about 19 olympiad slots an epoch instead of 45, the olympiad set
every 99 epochs (longer than the 48-epoch window) instead of 42, and 14% of
net value (`tests/test_pool_v2.py` holds it at 15% or less).

The intended defence is held-out evaluation: the validator runs the head on
questions the miner has not been scored on and checks it still routes sensibly.
The head is already bound and shipped in the bundle for exactly this — but
running it requires backbone embeddings on the validator, and that is the part
not done. It is deliberately deferred rather than half-built, because it
reintroduces per-validator floating-point computation into consensus, which is
precisely what the TEE architecture removed. Two honest validators whose
embeddings differ in the last bits would disagree on near-tie routing and
diverge. Closing this properly needs either an agreed embedding artifact or
held-out questions that are not in the public pool.

**Benchmark pool reproducibility (closed by the pinned manifest, 2026-09-06;
residual below).** The pool is consensus state, and the default loader did
not produce the same one for everybody. GPQA is a gated
Hugging Face dataset, so `load_all()` raises for an operator without a token and
returns a *larger* pool for one with it. LiveCodeBench loads zero questions on
current `datasets` versions but loads normally for anyone who has manually
placed `data/benchmarks/livecode.json`. Either divergence produces proofs that
fail on `questions_hash`, an error that names the symptom and never the cause.
The pinned manifest (`benchmarks/pool_manifest.json`) catches either
divergence at startup. What remains (diligence 2026-10, finding 8) is the
build itself: `scripts/export_pool.py` materialises the pool once as
`data/benchmarks/pool.json.gz`, which `load_all()` prefers when present and
verifies against the manifest like any override, so a neuron needs Hugging
Face to build the pool and never to start. The file is not a release asset —
the datasets carry their own licences — so operators build it and copy it;
the residual is that a removed upstream revision stops NEW builds.

**The override path was the unguarded one (fixed 2026-09-06).** `load_all`
returned a `FUGAL_BENCHMARK_POOL` file before either the manifest check or the
size floor ran, so the documented production path was exactly the one on which
both guards were absent. Measured: a 150-question pool served 40+ live epochs on
netuid 552 and nothing objected. The override now runs the same two checks; a
pool that is deliberately not the pinned one — a local testnet, a rehearsal
fixture — must declare it with `FUGAL_POOL_UNPINNED=1`, which logs a warning
naming itself. `tests/test_pool_override_verified.py` holds it.

**The approved measurement is reproducible but not durable (superseded).**
*Status 2026-11-06:* the record below predates two changes. RTMR0 was dropped
from `measurement_id` (I8, "two changes made now"), so the machine shape no
longer moves the base; and the durability answer is the dstack guest image
plus the rotation procedure in `docs/APPROVED_ENTRY_ROTATION.md`, under which
`--live` has run on mainnet since 2026-11-03 (the base did move once, with a
GCP firmware roll, and was rotated by that procedure). Kept as the record of
the gap. At the time: `measurement_id` was sha256 over MRTD and RTMR0-2. Measured on real
TDX hardware rather than reasoned about: two independently created
`c3-standard-4` instances, both pinned to `ubuntu-2404-noble-amd64-v20260903`,
created 15 minutes apart with the first deleted in between, produced a
**bit-identical** measurement — every register matching. Under the current
formula that image measures
`a1ecb6273d38bd8b5ad629edf12f48d1c3b861fa8f506d1e1e303783e68461f3`.

So the value is reproducible today, provided two variables are pinned:

- **the exact image version.** `--image-family` resolves to whatever is newest
  at create time, so two runs a week apart silently measure differently.
- **the machine shape.** RTMR0 moves with it; a 4-vCPU and an 8-vCPU instance
  measure differently from identical software.

What remains open is durability, not reproducibility. A cloud provider
eventually retires a pinned image version, so an approved list built this way
has an expiry date, and rotating it means changing a consensus parameter on a
schedule set by someone else. There is no rotation procedure, and that is what
blocks `--live` on mainnet. A reproducibly-built guest image (dstack, or one
built in-house) removes the dependency entirely and remains the right long-term
answer — but it is not required to obtain a working measurement now.

**Code benchmarks are excluded (open, tracked).** The harness grades with
`allow_exec=False`, and `exec_io`/`exec_unittest` — the checkers for humaneval
and livecode — return 0 unless permitted. So those questions scored zero for
every miner regardless of the answer, and because the slicer equalises
benchmarks that was a full sixth of every graded slice, not humaneval's 0.8%
share of the pool. Worse than dead weight: miners paid API cost for an
impossible score, so routing code to a capable model was punished on thrift with
no reachable quality, training heads toward the cheapest model on exactly the
domain where routing matters most.

`allow_exec=False` is correct as it stands. The sandbox in `graders.py` is
process-level with no filesystem, namespace or network isolation, and under
`--live` the miner controls what the metering proxy returns — so executing it
inside the TD would let a miner run chosen code in its own enclave and obtain a
genuine attestation over forged results. The pool now excludes what the harness
cannot score, derived from `config.HARNESS_ALLOW_EXEC` so that enabling
execution re-includes the benchmarks in one place.
`tests/test_grader_policy.py` fails if the policy and the pool drift apart
again, in either direction. Putting them back is
[CODE_BENCHMARK_PLAN.md](decisions/CODE_BENCHMARK_PLAN.md); its final phase needs the
entry rotation procedure, which now exists (`docs/APPROVED_ENTRY_ROTATION.md`).

**Protocol v3 code grading (built 2026-11-16, not yet active).** v3 grades code
with a second pinned file, `fugal_subnet/graders_code.py` (`exec_stdio`,
`exec_func`), leaving `graders.py` untouched. Its child runs under a seccomp
filter (no sockets, no fork/exec, no open-for-write or path changes, no ptrace,
no signals or limits on other processes), CPU-time rlimits, `-S` (stdlib only),
a pinned hash seed and a cleared environment, and the grading process makes
itself non-dumpable so the child cannot read the pool's gold from its memory.
The grade is decided in the parent from exit status, measured CPU and stdout.
Pinned as `CODE_GRADER_SHA256` in `check_safety_invariants.py` (a byte change
fails the check); hostile programs in `fugal_subnet/attacks/run_code_attacks.py`
(CI). Determinism rests on CPU-time limits plus calibration that keeps only tests
a reference passes in ≤ 25% of the limit (`scripts/calibrate_code_tests.py`),
with shared grades absorbing the borderline residual. The harness must run
`sandbox_selftest()` at start and refuse code questions if it fails. Design:
[CODE_GRADER_V3.md](decisions/CODE_GRADER_V3.md).

The v3 review (2026-11-16) hardened it before it shipped: no priority or
scheduling call at all and no `fchmod`/`fchown` (with `PRIO_USER` and
`who=0`, `setpriority` reached every process of the uid); new threads get
8 MiB stacks, two malloc arenas and a fixed CPU count of 4, so at least 64
threads start and `ThreadPoolExecutor()` behaves the same on every TD (the
main thread's 64 MiB stack is unchanged); the wall backstop is
max(3 × CPU + 2 s, 20 s) a run and 60 s a question. **Release gate:** a pool
with `exec_stdio`/`exec_func` questions is served only by an image whose
harness grades them through `graders_code` with a working sandbox
(`fugal_subnet/code_gate.py`: the miner refuses to start otherwise, and
`check_safety_invariants` checks it when the v3 pool manifest holds code),
because `graders.grade` returns 0 for both checkers
(`tests/test_code_release_gate.py`, `tests/test_graders_code_review.py`).

**The model upstream is miner-controlled (fixed 2026-10-14; was OPEN, breaks I3).**

*Status.* Closed by making the application binding mandatory. The upstream is
fixed by the dstack compose (the frozen `app-compose.json` has `allowed_envs:
[]` and does not set `FUGAL_OPENROUTER_BASE`, so the default in `runtime.py`
is the only value a measured TD can have); the compose hash is replayed out of
the RTMR3 event log in `verify_proof` and compared against the
`<base>:<compose_hash>` entry. What was missing, and what the 2026-10-14
diligence review called critical, was that a bare `<base>` entry skipped that
check entirely and a live validator only *warned* about one. Now:

- `parse_approved(..., require_app=True)` refuses a bare base, and the live
  validator calls it that way at startup (`scripts/check_safety_invariants.py`
  `check_live_requires_app_identity` reads the AST for the keyword);
- `verify_proof` refuses a bare-base match outside mock whatever the caller
  configured, so scripts that verify directly get the same answer;
- `check_upstream_is_inside_the_measurement` fails CI if any frozen compose
  allows an env, references an image by tag, or sets the upstream, and if the
  proxy ever stops validating the upstream certificate;
- `run_tee_attacks.py` carries the case ("bare base entry, miner-chosen
  application"), and `tests/test_finding1_upstream_binding.py` pins both halves.

Mock mode still accepts a bare base: a local testnet binds no application, and
dress rehearsal depends on it. The § "I8 — verified on hardware: the upstream
binding" section above describes the single-extend `runtime_identity`, which
is not accepted live (only a compose hash replayed out of the log is); the
compose-hash path is the only one. The analysis below is kept as the record of the gap.

`fugal_subnet/tee/runtime.py` reads the endpoint the metering proxy calls from
`FUGAL_OPENROUTER_BASE`, an environment variable, inside the miner's own TD. The
pool the TD loads carries `gold` for every question. Before 2026-10-14 nothing
in `proof.py` or `verify.py` bound the upstream unless the operator chose to.

So a miner points that variable at a server they run, which answers every
question with its own gold answer and reports two tokens of usage. The result is
perfect accuracy at near-zero attested cost, and every other check still passes:
questions_hash, nonce, weights_hash, content_hash, report_data, DCAP, and the
approved measurement. The proof is *honest about a dishonest computation*, and
the miner takes the subnet.

**This survives a perfect TDX deployment.** A fully measured image with the
upstream delivered as a runtime environment variable is still broken, which
makes it a requirement on the measured image and not merely a bug behind it:

- the upstream must be inside what is measured (for dstack, `app-compose.json`,
  which is hashed into RTMR3 — *not* dstack's encrypted env, which is delivered
  after attestation and is therefore unmeasured by design)
- container images must be referenced by digest, never by tag, or the hash is
  stable while the code under it is not
- TLS validation must remain intact, or a miner who controls the VM's network
  reaches the same outcome by pointing DNS at themselves

Until 2026-10-14 nothing in the repository prevented this. The only thing
resembling a control was a line in `docs/LIVE_API_VALIDATION.md` asking the
operator not to set the variable — a request addressed to the adversary — and
a validator-side warning when a bare base entry was active, which is the same
request in a different log.

**Why it went unnoticed for so long is the instructive part.**
`scripts/stub_upstream.py` *is* this attack. It was written as a no-spend
testing tool, it works exactly as intended, and nobody asked what it meant that
it worked. A mechanism that lets a local test substitute the model layer is the
same mechanism that lets a miner substitute it in production. Building the
exploit as a convenience and never naming it as one is how a hole this size
stays invisible.

### I1/I2/I3 — v4: the fast crown: a one-epoch challenge, the holder on exploration, one bound tuned to 100 (FAST_CROWN_V4.md packages F1-F7; built ahead of v4, nothing reaches it before a v4 activation block)

`docs/decisions/FAST_CROWN_V4.md` (sections 0, 2-6, 12) replaces the 200
scored questions every epoch (the S3 entry above, items 1 and 2, and rule B's
reading there) by a challenge a miner answers in one epoch, and lets the
holder stand and be paid on its exploration alone. What must stay true:

1. **One bound, tuned to 100** (I1/I3; `config.BOUND_N0_V4`). Rules A and B
   and rule B's reverse bound use n0 = 100; rule A needs
   `ODDS_MIN_PAIRS_V4` 300 labels, rule B `PICKS_MIN_QUESTIONS_V4` 500 items.
   The memorisation check keeps n0 = its minimum.
2. **The challenge is a prefix of one list** (I1/I3;
   `epoch_plan.challenge_list_v4`, `verify._v4_scored_check`). Each epoch's
   list is `CHALLENGE_LIST_SIZE_V4` questions: the scored slice first, then
   published questions (the plan's `ReserveIndex`) drawn on the scored mix by
   the epoch's challenge nonce, in keyed order. A proof with `scored` true
   carries `challenge` {size 500 or 1000, holder}; its own results are
   exactly the first `size` questions, each once; its holder-side results
   (`holder_pick` true) are distinct questions of the prefix, each to an
   entry other than its own pick; with no holder named, none. Anything else
   refuses the proof. `scored` false: no challenge, no scored or holder-side
   result. v1-v3 proofs never read either field.
3. **The holder is the epoch's, and every pick is recomputed** (I1/I3;
   `seat_v4.challenge_holder`, `v2_epoch._challenge_epoch`). A challenge in
   epoch E pairs with the holder after E - `CHALLENGE_HOLDER_LAG_V4` (2),
   which the root's newest reveal at E's boundary names; the seat state
   keeps the holders of its last two decided epochs (`holders`, published,
   read by a rebuild and a re-anchor), and a node that did not run E - 2
   reads the newest one at or before it (the seat as it last decided it). A
   TD makes a challenge only when the root's reveal of E - 2 itself is to be
   had. Every validator recomputes the challenger's own
   pick on each question from its verified head and the holder's from the
   holder's bytes (`picks_v4.challenge_picks`: `head_odds.picks_and_odds_v4`
   on the epoch's menu and pick-cost table over its FULL entries only, so a
   provisional entry is never a challenge pick on either side, in the TD,
   on every node and in `holder_picks`; a head with odds for no full entry on
   a question of its prefix makes no challenge); a challenge naming another holder, or stating another
   pick or holder-side call, is refused and not counted (published with its
   reason): the run restarts. An entry without a row is never the holder's
   pick; a question with no entry the holder has odds for has no holder
   pick. The holder's bytes come from any verified proof carrying them, else
   from the validator's replay store or the root's head publication, checked
   by hash; without them the epoch is not scored here
   (`v2_epoch.HolderHeadMissing`).
4. **Items fail closed, up to a cap** (I3; `picks_v4.challenge_items`,
   `challenge_verdict`). 0 where the two picks are the same entry; else the
   challenger's value minus the holder's, 100 x (grade - table cost), the
   challenger's failed call graded 0 and the holder's failed call 1, each at
   its table cost; no holder pick: the holder's side is 0. A holder-side
   call the challenger's TD did not start (`not_started` in the proof: its
   time or dollar budget ran out first) is no item (`NO_ITEM`, the int32
   minimum, which no real item takes: real items are held within
   INT32_MIN + 1 .. INT32_MAX). When more than `HOLDER_FAIL_CAP_BP_V4`
   (10%) of a challenge's holder-side calls failed or were not started, the
   challenge is **void**: its items are all `NO_ITEM`, it counts for and
   against nobody (no item, not `answered_in`, no mean, no cell), and
   `picks_v4.void` publishes {head: reason}. 10% is above every honest rate
   measured (no head-epoch past 3 failed calls of ~1,000; flaky entries 5-10%)
   and keeps what failing the holder's side up to the cap can cost a
   challenger to about 1.5 points (FAST_CROWN_V4.md 1;
   `experiment_fast_crown_v4.py v`). The grade is the call's own. A failed
   or unmade call never raises an item (attack case 1). Each epoch's mean
   item per entry (by the challenger's entry, over differing picks, counted
   items only) is published as [n, sum].
5. **Evidence over attempts is the answered run** (I3; `picks_check`).
   Rule B reads the unbroken run of epochs with a counted or void challenge,
   counted items paired with the bar (or a predecessor it succeeded); a gap
   restarts it. A void challenge neither counts nor breaks the run, but a
   run passes through at most `VOID_MAX_IN_RUN_V4` (1) of them: the next one
   back ends it as a gap does. Unlimited voids would let a challenger keep
   only its good epochs (the note's "never resets, bad epochs withheld":
   75% false passes at -1.75 points and 500 questions; with one void a run, 0;
   `experiment_fast_crown_v4.py v`).
6. **Standing and pay by verification** (I3; `seat_v4.decide`). Every
   head, the holder included, stands while verified (by its own coldkey:
   `seat_serving`) in one of the last `STANDING_EPOCHS_V4`; a seat is paid
   when its head is verified that epoch, R does not beat it and it is not
   refused. A contender bars later heads while it has a counted challenge
   in the last `STANDING_EPOCHS_V4` epochs; a qualifier has one this epoch.
7. **Whose serving counts** (I3; `seat_v4.seat_serving`,
   `lineage_records`). Standing, pay and challenge evidence read the seat's
   view of who owns a head: the recorded commit, or the same bytes committed
   again by the coldkey that owns the head; never another coldkey's commit of
   the same bytes after the first-commit record lapsed. A predecessor's
   challenges are read as its successor's only from epochs before the
   successor's commit (`tests/test_v4_seat_ownership.py`).
8. **The TD challenges only what it can verify, inside its budget**
   (I2/I8; `td_v4.ChallengePolicy`, `harness._run_benchmark_v4`). The
   operator's `--v4-challenge` (0, 500 or 1000; provisioning field
   `v4_challenge`, parsed exactly) sets the size; the holder is read from
   the root's reveal of E - 2 (bytes checked against the root's
   commitment) and its head bytes checked against that hash in the TD. No
   challenge when either cannot be verified. The TD starts the challenger's
   own calls first, in list order, then the holder-side calls with
   exploration in the nonce's order (`picks_v4.call_order_key`), deciding
   each start in that order; no challenge call is started more than
   `CHALLENGE_BUDGET_S_V4` after the first call, and a call started keeps its
   outcome. The dollar ceiling (`--v4-challenge-usd`, provisioning field
   `v4_challenge_usd`: whole dollars 1 to `CHALLENGE_SPEND_MAX_USD_V4`
   (50,000), default `CHALLENGE_SPEND_USD_V4` (100), parsed exactly, shown
   on the READY line) bounds realised spend with an estimate pre-check: no
   challenge whose estimate (`td_v4.challenge_estimate`: each own pick and
   each differing holder pick at its entry's pick cost, the epoch's
   pick-cost table) exceeds it, logged with both figures; and no challenge
   call started once the challenge's realised cost plus the estimate of its
   calls in flight has reached it, cut as the time budget cuts (calls in
   flight then finish and are paid: at most HARNESS_CONCURRENCY of them)
   (v0.6.0 provisioning unchanged: a push without the field is the push
   before v4). The challenge is reported at the largest size whose own calls
   were all started (below 500: no challenge, an unanswered attempt); the
   holder-side calls not started are in the proof marked `not_started`, and
   verification refuses a proof whose `not_started` calls are not the last
   of its holder-side calls in that order (`verify._v4_scored_check`). What a
   miner pays: every call started (own and holder side), whatever the
   outcome. What counts: in a counted challenge every own call and every
   holder-side call made (failed ones as the holder right); in a void one
   nothing, and its run goes on (once); with no challenge reported, nothing,
   and the run restarts.
9. **The reveal fits** (I2; `tests/test_v4_reveal_budget.py`). `picks_v4`
   publishes the holder, the list as [id, category], challengers' items as
   int32, per-entry means, the challenge calls past the slice's shared
   cells summed per (entry, category, holder-side calls not started left
   out), the holder's computed slice picks, refused challenges, void
   challenges with their reason (`void`), and the holder's routing value
   against R's routing
   (`routing_vs_r`: published only, deciding nothing). A v4 reveal carries
   no per-UID `failed` lists. At 256 challengers of 1,000 the worst case
   stays at least 3 MiB under 64 (60.0 MiB measured).
10. **The holder's picks are published every epoch it holds** (I1/I2;
   `picks_v4.holder_picks_doc`, `v2_epoch._publish_holder_picks`).
   `picks_v4.holder_picks` is {"head": the seat holder `champion.champion`
   names, "picks": base64 of one little-endian int8 per question of
   `picks_v4.list`, in list order, the index of the picked entry in the
   reveal's `models`, -1 for no pick}, computed by every validator with
   `picks_v4.challenge_picks` (full entries only) on the epoch's menu and
   pick-cost table, so
   a reader holding the head's bytes, the menu the reveal names and the
   prompts recomputes each one; `{}` while the seat is empty. It is part of
   the digested `picks_v4` field (root and followers byte-identical);
   without the holder's bytes a node does not score the epoch.

Enforced by `tests/test_fast_crown_v4.py`, `tests/test_v4_seat_ownership.py`,
the seat loops (`tests/test_v4_seat_loop.py`), the reveal budget test and
the determinism stages `seat_v4` and `picks_v4`.

### I1/I3 — v4: one account of the merged protocol (the fast crown, chain proposals and the epoch-cost work together; built ahead of v4, nothing reaches it before a v4 activation block)

Where an earlier v4 entry above says otherwise, this account holds; the
entries above give each part's detail and tests.

1. **The seat and the challenge.** A head, the holder included, stands while
   it (or a predecessor) was verified in one of the last `STANDING_EPOCHS_V4`
   epochs; the holder answers no question and is paid on verification alone.
   A contender has a counted challenge in that span
   (`seat_v4.challenged_recently`); a qualifier one this epoch. A challenge
   is the first 500 or 1,000 questions of the epoch's challenge list (the
   slice first), the challenger's own pick and the holder's where they
   differ, the holder being the one after E - 2; every validator recomputes
   both picks (`head_odds.picks_and_odds_v4`, picks chosen exactly by
   `head_odds.pick_rows`). Rules A and B tune the bound to `BOUND_N0_V4` =
   100; rule A needs 300 labels, rule B 500 items. Rule A's comparisons are
   computed in batches (`labels_v4.gain_strata_many`), held equal to the
   per-pair path (`seat_v4.decide(per_pair=True)`) on every semantic below
   (`tests/test_seat_v4_batched.py`). A validator that cannot obtain the
   holder's head does not score the epoch (`HolderHeadMissing`); it seeks
   the bytes in one order: what it holds, the bytes miners served this
   epoch, the root's head publication, which publishes a holder and its
   successor with the reveal that names them.
2. **The menu lifecycle.** A miner files a proposal by committing
   `proposal:<sha256>` as its second commitment field and serving the
   document; the root admits at its pinned read before the boundary and
   commits `join:<epoch>[:<sha256>]`; the entry is provisional for two epochs
   (coverage aimed at it, its calls outside the failure bound, outage rule
   and health, its labels scoring no head), then full or retired. No proof
   carries a proposal or a measurement. A head carrying a provisional
   entry's row may route its users to it, but a provisional entry is never a
   challenge pick, on either side (`picks_v4.challenge_picks`: the TD, every
   node and `holder_picks` compute a challenge's picks over full entries
   only); `routing_vs_r` takes the holder's challenge picks, reads no
   provisional label, and R never picks a provisional entry.
3. **Labels and missing rows.** A label drawn while its entry was
   provisional is read by no comparison. From full, a missing row is odds 0,
   counted from the head's line (`labels_v4.Side.line_since`: the line
   origin's own commit, published as the oldest predecessor's "hash:since").
   A row the line added (`HeadState.added`, published) counts from its own
   start, and the entry's labels from the line's start up to then are scored
   as a missing row is (odds 0), for every later generation of the line; a
   successor's odds before its commit are its predecessors' stored odds.
   Every reader (the per-pair sums, the batched sums, the memorisation split)
   takes each side's per-entry starts from `Side._starts` on the odds the side
   is scored from.
4. **Late odds.** At most `LATE_ODDS_SLOTS_V4` head-epochs a reveal; the
   holder and every head with a counted challenge in the last
   `STANDING_EPOCHS_V4` epochs take their rounds first (`late_odds_first`), a
   function of the window and the seat state alone.
5. **The reveal's fields and size.** One read limit, `MAX_REVEAL_BYTES`
   (96 MiB). `picks_v4` carries `holder`, `list`, `items` (int32,
   challengers only), `item_means`, `cells`, `refused`, `routing_vs_r`,
   `holder_picks` and `evidence`, and no per-UID `failed` lists; a
   validator's reveal carries `served_v4` and, on followers, `join_audit`.
   The worst case (256 challengers of 1,000, 48 predecessors, 8 provisional
   entries, the holder's picks, the largest join audit) stays within 72 MiB
   (`tests/test_v4_reveal_budget.py`).
6. **The flip.** Unchanged by the merge: a v4 commitment field 0 is the
   bare head hash a pre-v4 node reads; the proposal and join fields are
   second fields written only from the block; no pinned read asks for a
   block the chain has not produced (the loops assert it).

### I3 — the scored cost is the policy's, not the miner's

`thrift = reference_cost / miner_cost`. The denominator was already computed
from shared data — pinned rates plus the reference frame's measured per-model
verbosity — and the numerator was whatever the miner reported it had spent. Even
the denominator's prompt tokens came from the miner's attested counts. One side
of the ratio was unfakeable and the other was a self-report, so a miner could
raise its score by shrinking numbers rather than by routing better. On unmeasured
code with a miner-settable upstream, those numbers are entirely theirs.

Both sides are now computed by the validator:

    cost(question, model) = tokens_in(question) x rate_in(model)
                          + typical_completion(model) x rate_out(model)

Every input is already consensus state: the question pool, the pinned price
table, and the frame's pooled, decayed per-model observations.

**What is being priced is a policy, not a benchmark run.** The product's
beneficiary is a future user of the head, who cares what the policy costs
*them* — not what one miner happened to spend on one run in one hour. So the
scored cost depends only on which model was chosen for each question, which is
the thing being measured, and on nothing a miner can vary.

An estimate, not an invoice, and not trying to be one: the pinned table already
diverges from real billing by design so that two miners benchmarking hours apart
face the same denominator. Input tokens use a fixed characters-per-token
convention rather than a real tokenisation, because every model tokenises
differently, a validator should not gain a tokeniser dependency to price a
proof, and the figure is a relative signal where consistency beats precision.

The miner's reported costs stay in the proof and are still checked for internal
consistency — a miner lying about them is worth knowing — but they decide no
score. That check is now defence in depth rather than load-bearing.

**Price table accuracy still matters, for a different reason.** It no longer
guards against cheating; it defines what "cheap" means, so an error steers which
models the subnet learns to prefer. An under-priced model looks cheaper than it
is and gets over-routed. That is why rates are corrected on their own merits —
see the glm-5.2 correction — and why the five models whose real billing cannot
be modelled by any per-token pair are a product question rather than a scoring
one.

**Price table staleness.** `data/models.json` is hash-pinned, so scoring is
deterministic, but it does not track provider price changes on its own. The
metering proxy records the provider's reported cost alongside the table price
so drift is *detectable*; acting on it is a manual, deliberate update.

**The product reads reveals from the public store without a chain check
(open, operational).** The product that follows the seat holder reads the
root's reveals from the public bucket and checks a published head against a
reveal (head parity: the head's routing decisions on the reveal's questions
must be the reveal's), which binds a head to a reveal. Nothing on the
product's side checks a reveal against the root's on-chain reveal
commitment (`reveal:<epoch>:<sha256>[:<menu>]`), so it relies on the
bucket's contents for which reveal is the root's. Validators and TDs do read
the commitment (`reveal_sync`, `menu_publish.read_root_anchor`). Closing it
needs a chain read in the product (the commitment pinned at a recent block,
the reveal's sha256 compared before use), or a reveal list signed by the
root's hotkey that the product can verify offline. This decides no score:
no validator reads anything the product does.

## The dress rehearsal

Everything above runs in-process against a mocked chain. `scripts/dress_rehearsal.py`
runs the shipped binaries — `neurons/miner.py` and `neurons/validator.py` as
real OS processes — against a real local subtensor node, with real wallets,
real registration, real axon/dendrite traffic and real `set_weights`.

That distinction is not cosmetic. The TEE pipeline shipped with three fatal
bugs behind a green CI because CI exercised a different path than production
did, and the first real-chain run surfaced eight more that no in-process test
could see: the neurons' own logging silently disabled by importing bittensor,
`--once` never exiting, a crash in the reveal block, weights reported as set
while the chain held none, a miner rendering itself unreachable by ordering two
extrinsics wrongly, the pool re-embedded every epoch, the two neurons loading
different question pools, and epoch geometry duplicated across both.

| | Asserts |
|---|---|
| **A** | A proof verifies against a real chain; weights land **and are confirmed** |
| **B** | Dedup disqualifies a copy and not the original; a real router outranks an always-cheapest one |
| **C** | Two independent validators produce byte-identical weights and frames (I1, I9) |
| **D** | Evidence accumulates, the frame fills, weight capping engages, weights confirm every epoch |
| **E** | The real backbone path works end to end and a full bundle round-trips over a real axon |

```bash
python scripts/dress_rehearsal.py --scenario all
```

### The production rehearsal on netuid 552 (2026-09-06/07)

The record is `docs/decisions/REHEARSAL_2026-09-06.md`, every line labelled measured or
read. In one sentence: two `--live` validators on different CPU architectures
scored three consecutive epochs from two dstack TDX miners' real, DCAP-verified
proofs with byte-identical scores, weights and reveals, set those weights on
chain at the subnet's tempo, rejected a mock miner's proof and a genuine proof
against a retired entry, and did so while the entry was rotated four times.

It found and fixed, in order: a TD with no way to receive its hotkey (I8); a
pool-file path that skipped both pool guards (I4); a provisioning channel that
authenticated the TD and then sent secrets in plaintext (I8); a miner whose
whole epoch aborted on one null model reply (I6, miner side); a serial
benchmark that could not fit the collection window on real providers (I6,
miner side); and an operator tool that had drifted from the verifier's
contract. None of them was reachable by any test in this repository, because
every one lived in the gap between a stub and a provider, a guide and a tool,
or a design and its allow-list.

## Running the checks

```bash
uv run python scripts/check_safety_invariants.py           # structural invariants + TEE safety
uv run python scripts/check_safety_invariants.py --release # + the launch gate (composes frozen)
uv run python scripts/check_determinism.py                 # I1, same-host
uv run python scripts/check_determinism.py --perturb       # I1, simulated second host
uv run python -m fugal_subnet.attacks.run_attacks          # I3, hostile model output
uv run python -m fugal_subnet.attacks.run_miner_attacks    # I2/I6, hostile miner input
uv run python -m fugal_subnet.attacks.run_tee_attacks      # I8/I3, forged proofs
uv run pytest -q                                           # I4, I9, evidence, TEE, end-to-end
```

All of these run in CI on every push. None requires a chain, a network, or API
spend.

## Before mainnet

See [OPEN_WORK.md](decisions/OPEN_WORK.md) for what is unfinished in the PCCS/collateral
work and what to do next, and [MAINNET_LAUNCH.md](MAINNET_LAUNCH.md) for the
operational sequence. Item 1
below was done on netuid 552 and turned up a defect no local run could: the
subnet had never been activated. `start_call` was never made, so it had no
first-emission block — staking was rejected, no validator earned a permit, and
every `set_weights` failed while the neurons reported success.

1. ~~Deploy on testnet with two validators and verify they produce identical
   weights from the same set of TEE proofs~~ — **done 2026-09-07/08**, three
   consecutive epochs, identical scores, weights, reveals and frames (I1, I9).
2. ~~Run miners on real Intel TDX VMs and verify DCAP attestation
   end-to-end~~ — **done**, GCP `c3-standard-4` under dstack 0.6.0-rc0.
3. ~~Publish approved entries and their rotation~~ — **done 2026-11-03**:
   the procedure is `docs/APPROVED_ENTRY_ROTATION.md`, the channel is
   `.github/workflows/image.yml` + `scripts/publish_approved_entry.py` +
   `scripts/fetch_approved_entries.py`, the first signed releases are
   `image-v2026.11.03b` and `03c`, and the 03b → 03c rotation ran to its
   published retirement date (2026-11-06).
4. ~~Decide I3 (`docs/decisions/I3_DECISION.md`) before launch~~ — **decided
   2026-09-08** (frontier scoring) and **re-fixed 2026-10-14** (raw-mean
   valuation, distinct-trial confidence; I3 subsections above).
5. Second independent validator operator; coldkeys encrypted and off every
   neuron host; monitoring with an alert channel. *2026-11-06:* four
   validators hold permits on netuid 70 and the alerting watch ships
   (`deploy/systemd/fugal-watch.*`); whether the operators are independent is
   an organisational fact, not a repository one.
6. ~~Recalibrate the reference-frame prior from real testnet data.~~ The prior
   no longer values the frontier (I3, 2026-10-14). ~~What remains is to ship
   `data/reference_frame.json` and pin it.~~ Shipped 2026-11-03, built from
   direct logged calls (`scripts/build_frame_from_calls.py`, item 3 above) and
   pinned.
7. ~~Close or consciously accept the pool-memorization gap above.~~ Bounded
   2026-10-14 (`SLICE_SHARE_FACTOR`; a memoriser buys ~17% of a score) and
   the residual is accepted — see "Pool memorization" under Known gaps.
8. ~~Validate real TDX attestation on a confidential VM~~ — **done** on GCP
   `c3` under dstack 0.6.0-rc0 (`docs/TDX_VALIDATION.md`): proofs verified
   `UpToDate`, a genuine proof refused against a retired entry; live on
   mainnet since 2026-11-03.
9. Validate the cost path against real OpenRouter —
   `docs/LIVE_API_VALIDATION.md`. **Measured once** at account level (within
   ~5% over four miner-epochs) and per model in the v2 token run
   (`data/benchmark_tokens_protocol_v2.json`, `billing_check`). Repeat on the
   pinned v2 pool before the flip (MAINNET_LAUNCH, "The v2 release").
10. ~~First signed approved-entry release~~ — **done 2026-11-03** (item 3).
11. ~~A public-read reveal bucket on every validator~~ — **done**: reveals
    publish to `gs://fugal-reveals/70/<epoch_id>/reveal.json`
    (`docs/MINER_GUIDE.md`, "Reading the published reveals").
12. ~~Confirm `config.FINNEY_GENESIS_HASH` against a finney node~~ —
    **confirmed 2026-11-05** (`get_block_hash(0)` on finney matches the
    constant; review F-078).
13. Protocol v2 (added 2026-11-06): `docs/MAINNET_LAUNCH.md`, "The v2
    release, in order". A v2 epoch has run only on the local chain
    (`dress_rehearsal.py --scenario v2_flip`, 16/16 on 2026-11-05); the
    testnet rehearsal of the flip is what verifies it on a public chain.

## Success protocol transition

Success heads share core's versioned CPU embedding and sigmoid-minus-dollar selector.
Benchmark λ is exactly 1. Token means must equal the versioned recorded manifest;
prices remain pinned. Contract/profile/λ/manifest/prices are bound into the protocol
identity, runtime identity, proof content, saved validator state and frame/reveals.
Unknown or pre-transition identities fail admission; no old evidence is resumed.
`tests/test_success_contract.py` enforces these boundaries, and the reference module
is checked against its exact core source in CI. The candidate manifest blocks live
startup/export pending review. See `SUCCESS_CONTRACT.md` for the reset runbook.

## Protocol v5 (draft; applies only from a v5 activation block no release has set)

Protocol v5 scores a head on its real picks at RouterArena's trade-off between
accuracy and cost. An S-point is one accuracy point after the log-cost
adjustment of RouterArena's own score (`fugal_subnet/arena_score.py`); every
comparison below is a paired mean of per-question items in S-points, bounded
by `seat_bound.lower_bound` (valid at every look, alpha 1%).

### I1 — v5: the exam spec is a pure function of published data

The exam for epoch E (its questions, each contender's pick, the cells to
label, the baseline B* and its questions, the ring of hotkeys and the cell
assignment) is computed from the boundary nonce, the heads verified by E−2,
the menu state and the pool alone (`exam_v5.build_spec`). The menu is
E−2's before protocol v5.1.1's block and E−1's (its joins applied, read at
its boundary) from it (`v5_epoch.spec_menu_epoch`; "v0.12.0: a new entry is
examined the epoch after it joins", below). The root publishes
it in its reveal of E−2; every validator recomputes it, and a validator whose
recomputation differs from the root's treats that epoch's exam as void
(nobody is scored on it). Check: determinism stages `exam_spec_v5`,
`arena_items_v5`, `seat_v5` (`scripts/check_determinism.py --perturb`).

### I3 — v5: the seat in one rule

`fugal_subnet/seat_v5.py`, re-run every epoch on the window's items:

- **Incumbent.** The holder, if it stands, is not an exact copy, and is not
  shown worse than B*.
  Otherwise there is none and the former holder joins the history.
- **Upgrade.** A newer head of the holder's own coldkey replaces it unless it
  is *shown* worse: the holder's bound over it passes −UPGRADE_MARGIN_V5
  (+1/4). With fewer than N_MIN_V5 paired questions nothing is shown, so a
  fresh retrain is not shown worse. It must also be payable itself (its bound
  over B* passes 0). It keeps the holder's place (`holder_since`).
- **Standing.** A holder that stops standing goes to the history and the
  seat refills on merit the same epoch. A returning former holder has no
  resume right: it walks as an ordinary contender in first-commit order.
- **Walk.** The other contenders, earliest first commit first (ties by head
  hash): C replaces the incumbent when its bound over the incumbent passes
  TAKE_MARGIN_V5 (or there is none) and its bound over B* passes 0. A later
  head must beat whoever holds the seat at its turn, so neither a farm of
  near-copies nor a lucky late copy of an earlier head passes without the
  margin. An empty seat is filled only this way: on merit, never by a draw.
- **Contenders.** Per coldkey the newest standing head, plus the holder; at
  most CONTENDERS_MAX_V5, the earliest commits kept. Exact copies
  (`copy_rule` ownership) never contend.
- **Pay.** 85/10/5 to the holder and the history (`payout.seat_weights`); a
  seat is paid only while its head is live this epoch and its bound over B*
  passes 0. While the holder is paid, the share of an empty or unpaid
  history seat goes to the holder (`payout.seat_weights`,
  `empty_to_champion`); while the holder is not paid, every share burns. So
  while no head beats the best single model, the whole weight burns. (An
  earlier version of this entry said every unpaid share burns; that holds
  only from v5.2, "a seat that is empty or not payable burns its share",
  below.)
- **Half burns.** The seat vector is scaled by MINER_PAID_FRACTION_V5 = 1/2
  (`seat_v5.PAID_FRACTION`, registered in the v5 digest): miners are paid at
  most half the miner emission and the rest goes to the burn uid every epoch
  (owner decision 2026-11-24).

Check: `tests/test_seat_v5.py`, the `seat_v5` determinism stage, the attack
world `fugal_subnet/attacks/seat_v5_world.py`.

### I5 — v5: no head is judged on labels it could have read

A head is fixed by its commitment, so it can only have learned the labels of
questions published before it was committed. Two rules on the published set
(`memo_v4.Published`, the chain-driven view every node holds; from v5 a
reveal's exam and coverage votes are published outcomes too,
`memo_v4.published_ids`):

- **The exam is fresh.** Its questions are drawn from the pool's unpublished
  reserve only, leaving out every question of a spec already built, at
  ceil(R / FRESH_RESERVE_EPOCHS_V5) an epoch (at most EXAM_QUESTIONS_V5)
  (`v5_epoch.next_spec`, `reserve`, `exam_size`). When a question is drawn,
  none of its labels is public.
- **Per-comparison eligibility.** A question counts in the comparison of X
  with Y (or of X with B*) only when its labels were never published or were
  first published in an epoch at or after the later of the compared heads'
  commit epochs (`v5_epoch.eligible_after`): a reveal of epoch f is public
  from epoch f + 1, so a head committed in epoch c can have read it only if
  f ≤ c − 1. This covers what the draw cannot see, a question published by
  another path between the draw and the exam.
- **Commit epochs are block epochs (v0.8.1).** A head's commit block is the
  RAW block of its hotkey's commitment (never the v1 seniority key), and its
  commit epoch is slicer's epoch index of that block (`v5_epoch.commit_epoch`
  = block // blocks_per_epoch), the unit `memo_v4.Published` counts in.
  v0.8.0 recorded the seniority key (registration × 10^10 + commit) and
  divided by EPOCH_INTERVAL (seconds): every earlier exam dropped out and the
  seat could not fill; dividing a raw block by seconds would instead have
  admitted every published question. From `config.v5_commit_fix_block`
  (finney: FINNEY_V5_COMMIT_FIX_BLOCK) the head book holds raw blocks (a
  v0.8.0 key reads as key % 10^10) and the book's owner and the walk order
  are by the earliest raw commitment; before it, v0.8.0's arithmetic, so
  those epochs replay as published. Check: `tests/test_v5_commit_blocks.py`.

- **Coverage never touches the exam.** The v5 pool is split once, by a keyed
  hash of each question id (`arena_sets.in_coverage`, COVERAGE_PARTITION_V5
  of it to coverage), into an exam part and a coverage part. Exams draw only
  the exam part; coverage (the training labels) draws only the coverage part
  and reuses it freely (`td_v5.coverage_v5`). Coverage labels being public
  therefore never shrinks the exam's reserve.

- **From the v5.4 block: fresh first, reuse to hold the mix (owner, 2026-12-10).**
  Before the v5.4 block the exam is fresh as above, unchanged (replay:
  `scripts/replay_mainnet_v5.py`, `scripts/rehearsal_v015.py`). From it the family mix
  always holds: the exam order (`exam_v5.draw_exam_v54`) takes a source's unpublished
  questions first and, once they run out, its already-published ones (epoch-keyed, never
  one a held spec has, never twice in one spec). Only a source with no question at all
  passes its share to its family's other sources, and only an empty family to the
  others. Per-comparison eligibility (above) is unchanged: a reused question counts in a
  comparison only for heads committed before its labels were published, so no head is
  scored on labels it could have read; for newer heads a reused question is spent exam
  budget, not evidence. Reuse is visible: the validator logs per family how many of each
  spec's questions were already published and when a family goes on reuse, the reserve
  alarm warns weeks before, and anyone can derive it from the published history (a spec
  question is reused when an earlier reveal published an outcome on it). No published
  format changes.

So memorisation gains nothing by construction; v4's statistical per-head
refusal is not used. The reserve is the evidence's budget: it shrinks by about
1/FRESH_RESERVE_EPOCHS_V5 an epoch, and a release that adds questions raises
it. Check: `tests/test_v5_memo_resync.py`, the `v5_epoch` determinism stage,
`tests/test_graders_arena.py` (the partition).

### v5: routers see the question, never RouterArena's template

The exam pool's questions carry two texts (`benchmarks/arena_sets.py`): the
templated `prompt` RouterArena's harness builds (the answering model gets it,
and grading needs its answer format) and `route_text`, the row's own content
(context when non-empty, question, options as listed) without any template
sentence, label or format instruction. Routers are scored on picks computed
from the embeddings of `route_text` only (the pinned EMBEDDINGS_V5_SHA256
file), because RouterArena forbids routing on its harness's instruction text
and a real user sends none. `route_text` is in the pool's content hash
(pool_manifest_v5.json). Check: `tests/test_graders_arena.py`.

### I1/I5 — v5.1: each epoch reads the pool of its era (v0.11.0)

From v0.11.0 every v5 node loads the v5.1 pool (`arena_sets.CAP_TOTAL_V5_1` x
RouterArena's shares, same floor, same sources, same RouterArena exclusions,
pool_manifest_v5_1.json) and serves each epoch the pool of its era
(`arena_sets.era_of`, keyed on the v5.1 block by `v5_rules.active`):

1. **Before the v5.1 block, the v5 pool to the byte.** `arena_sets.view_v5`
   cuts the v5.1 pool back to CAP_TOTAL's caps in the pool's own order
   (sha256(POOL_SALT:question_id); a cap is a prefix of that order, so the
   smaller pool is a prefix of the larger per dataset) and gives Ethics_justice
   v5's gold. The loader refuses a pool whose v5.1 content hash or whose v5
   view's content hash differs from its manifest (`loader._verify_against_manifest_v5`),
   and `scripts/build_pool_v5.py` writes nothing unless the view is
   pool_manifest_v5.json's pool. So an epoch before the block draws coverage
   (`td_v5.V5Session.pool_for`, `verify.expected_v5` through
   `validator._v5_era`), reserves its exam and grades exactly as a v0.10.0 node.
2. **The exam's era is its own epoch's.** The spec built at E for epoch
   E + SPEC_LAG reserves from the exam part of epoch E + SPEC_LAG's era
   (`validator._v5_score` → `v5_epoch.next_spec(by_dataset=...)`): the exam is
   called and graded at E + SPEC_LAG, on that era's pool. A validator must run
   v0.11.0 at least SPEC_LAG epochs before the block, so the spec of the first
   v5.1 epoch is built by a v0.11.0 root.
3. **Ethics_justice gold follows the source from the block.** hendrycks/ethics
   justice label 1 means reasonable, so the v5.1 gold is the label (True);
   v5 (and RouterArena) used 1 - label. The TD grades an epoch with its era's
   gold (it grades the question its era's pool gives it), the validator checks
   against the same (`validator._v5_era(...).gold`). Votes on Ethics_justice
   cast before the block are left out of v5.1 epochs' windows (the exam rule
   of the record's epoch; exam_v5/v5_epoch).
4. **Embeddings: copied, not recomputed.** The v5.1 file
   (`config.EMBEDDINGS_V5_1_SHA256`) holds the v5 file's rows for the v5
   questions byte for byte (`scripts/build_embeddings_v5_1.py check`), so a
   pick of a v5 question is the same on either file. A node with no v5.1 block
   reads only the v5 view and the v5 file; with one, the v5.1 file.

Check: `tests/test_pool_v5_1.py`, `tests/test_graders_arena.py`,
`tests/test_validator_v5_inputs.py`.

### I4 — v5: an exam cell is a vote of operators, never of the compared ones

Each exam cell (question, menu entry) is labelled by EXAM_VOTES_V5 hotkeys of
distinct coldkeys, assigned by a keyed walk of the ring. Votes are pooled as
exploration pairs are (failed calls dropped, the plausibility check, the
median). In the comparison of X with Y, no vote from X's or Y's coldkey
counts; a question left without a usable vote gives that comparison no item.
A cell whose usable votes all failed, from at least two coldkeys
(`exam_v5.FAILED_CELL_MIN_VOTERS`), counts as a wrong answer at zero cost, as
the product would fail it. A cell on an entry that left the menu between the
spec (E−2) and its exam (E) is not called and not expected
(`tee/verify.expected_v5`, the harness): it has no vote at all, so it gives
that comparison no item and never counts as a failure.
So no operator's re-runs, withheld calls or own grading can move its own
comparisons. Check: `tests/test_exam_v5.py`.

**From v5.1** (`config.v5_1_block`; each rule keyed on the exam's epoch,
`v5_rules`):

- **Sized by referees.** A question joins the exam only while every cell so
  far, its own included, still gets EXAM_VOTES_V5 referees of distinct
  coldkeys within each hotkey's budget (`exam_v5.build_spec(v51=True)` runs
  the assignment as the cells grow). Several hotkeys on one coldkey count
  once per cell, so no exam holds a cell short of referees.
- **Referees off their own picks, as a preference.** A cell is filled first
  from coldkeys whose own contender did not pick that entry on that question
  (owners from the head book, never a spec field: the spec's canonical JSON
  is v5's), then from pickers if still short (`exam_v5._assign(pickers=)`).
  The exclusion above already keeps a picker's vote out of its own
  comparisons, so few coldkeys never empty the exam. The referee draw stays
  keyed by the boundary-hash nonce.
- **All-failed means every referee.** A cell is a wrong answer at no cost
  only when EVERY assigned referee left after the comparison's exclusion
  returned a failed call, at least FAILED_CELL_MIN_VOTERS of them
  (`exam_v5._cell_label(assigned=)`); a referee that sent no vote leaves the
  comparison without an item on that question. Two operators can no longer
  turn a rival's answer into a wrong one by failing while the third referee
  is missing.

**From v5.2** (keyed on the vote's epoch) a failed vote is a timed-out call,
and it counts only when corroborated: "v5.2: only a timeout is a vote against
a model, and only when others saw it", below.

Check: `tests/test_v51_votes.py`, the v5.1 part of the `exam_spec_v5` and
`arena_items_v5` stages, `run_miner_attacks` ("v5.1: …").

### I8 — v5: a TD labels only the cells assigned to it

A v5 TD answers the cells the exam spec assigns to its hotkey (checked
against the root's committed spec hash) and its coverage share, nothing
else; a vote for a cell not assigned to the voting hotkey is refused by
verification. Check: `tests/test_td_v5.py`.

v5.1 changes how the root and every validator BUILD the assignment (sizing
by referees, referees off their own picks); the TD and verification read it
from the spec as before (`exam_v5.assigned_cells`), so they need no change
and a v5 TD answers a v5.1 spec exactly.

### I1/I3/I8 — v5.5: backbone v2, the 2048 answer limit, the wider exam, a clean seat (v0.16.0)

Owner decision 2026-12-13 (docs/decisions/OWNER_DECISIONS.md). **As shipped, item 2 is off**
(`config.ROUTING_BACKBONE_V2_AT_V5_5 = False`): both selectors return v1 at every epoch, so
heads are read exactly as before v5.5; the rest applies from the block. `config.v5_5_block`
(`FINNEY_V5_5_BLOCK`, None until a release sets it; never without a v5.4 block, and at or
after it); R is its first epoch. Before R every rule below is off and every epoch replays
as published (checked by `tests/test_v5_5.py` against the legacy seat digest).

1. **The answer limit is the exam's task profile** (`task_profile.ARENA_V5_5`, keyed on the
   exam's epoch like the pool era): every exam and coverage call asks for
   `min(entry max_tokens, ANSWER_BUDGET_V5_5 = 2048)` completion tokens (the TD:
   `td_v5.V5Session.inputs_for` -> `V5EpochInputs.answer_budget` -> `harness._run_benchmark_v5`).
   Same pool view, wording, remix, grader and 600 s deadline as `ARENA_V5_4`.
   `HARNESS_MAX_TOKENS` is not a v5 input (only the v1-v3 harness reads it).
2. **A head names its backbone.** `fugal_subnet.backbones` holds backbone v2 beside v1 (the vendored `success_contract` stays fugal-core's bytes)
   (`BACKBONE_V1` is the v1 constants, unchanged; `BACKBONE_V2`: the merged routing LoRA,
   same profile but its id, revision and `model.safetensors`). Every head reader takes the
   backbones it accepts (`head_eval.validate_head_v4(..., backbones=)`; None is v1 alone,
   with the same refusals, byte for byte). Two selectors are the only gates:
   `head_v2.proof_backbones(epoch, v55)` = (v1, v2) from R - 1, None before (what a TD may
   prove with; the TD, `verify.expected_v5` and the validator's collection read it), and
   `head_v2.pick_backbone(epoch, v55)` = v2 from R, v1 before (the one backbone the next
   spec's heads are loaded on, `_v5_score`'s `loaded`, and its embeddings computed on:
   `EpochEmbedder.backbone_of(exam epoch) = pick_backbone(exam epoch - SPEC_LAG)`). So a
   spec's picks and its embeddings always come from the same backbone, and a head on v1
   proves and referees from R but never has picks: it cannot contend.
3. **The wider exam** (`EXAM_CALLS_PER_HOTKEY_V5_5` = 640, keyed on the spec's epoch:
   `spec_draft` -> `SpecDraft.calls_per_hotkey` -> `exam_v5.build_spec`/`_assign`). The TD
   labels the cells assigned to it, unchanged.
4. **A clean seat** (`v5_epoch.score_epoch(v55_block=)`): at deciding epoch R the holder,
   its fallback and the reverted list are cleared (history and bar kept; `bar_step` then
   moves the bar on the clean window as before), and from R only records of epochs
   >= R + SPEC_LAG are read (the first exams picked by v2 heads and graded under the limit).
   The reset is a pure function of the previous state and R, so a resynced node agrees.
5. **The image.** From R the validator approves, of the entries it takes from the code,
   only those whose frozen compose sets `FUGAL_V5_5_BLOCK` to the block
   (`validator_setup.before_v5_5_only`, `ApprovedByEpoch`), as for v5.2 and v5.4. The TD
   reads the block from its compose (`MINER_COMPOSE_BLOCKS`).
6. **Unchanged on purpose:** `routing_protocol.identity_v4` (it binds the epoch's menu; the
   backbone is bound by the head check and the measured image), `HARNESS_MAX_TOKENS`,
   `SPEC_LAG_V5`, `N_MIN_V5_1`, the margins and the pay rules.
7. **Order.** Validators run v0.16.0 at least SPEC_LAG + 1 = 3 epochs before the block and
   hold backbone v2 from then (`validator_setup.backbone_status(backbone=BACKBONE_V2)` on the
   READY line); a node with a v5.5 block and an unpublished v2 (`TBD` pins) refuses to
   start. `scripts/release.py` refuses a compiled block fewer than
   MIN_COMPILED_LEAD_EPOCHS (6 from v0.16.0) epochs ahead.

Checks: `tests/test_v5_5.py`.

### I1/I5/I8 — v5.3 and v5.4: the head limit, then the v5.4 pool (v0.15.0)

1. **v5.3 is a head limit only** (`FINNEY_V5_3_BLOCK` = 9,689,760, e00026916). From its first
   epoch a format-2 head may have up to 128 hidden units (`head_v2.max_hidden`), on the
   validator (`_v5_score`, `verify.expected_v5`) and, from v0.15.0, in the miner's TD
   (`miner._v5_session` passes the block to `td_v5.V5Session`). It is not a pool era:
   `arena_sets.era_of` has no v5.3 branch, so its epochs read the v5.2 pool and profile
   exactly as they ran. v0.14.0's `pool_manifest_v5_3.json` and `menu_v5_3_seed.json` stay
   pinned as history; no node reads them.
2. **v5.4 is a pool era** (`config.v5_4_block`; `FINNEY_V5_4_BLOCK`, None until a release
   sets it; never without a v5.3 block, and at or after it). `era_of(epoch, v51, v52, v54)`
   gives `ERA_V5_4` from its first epoch, served by `arena_sets.EraPools` from
   `view_v5_4`: the v5.2 view of the stored pool plus the added questions, less
   `excluded_from_v5_4`. The v5, v5.1 and v5.2 views are unchanged (still their manifests'
   pools), every v5.2 question but the excluded keeps its id (checked at load), so `used`
   and the published set carry over by id.
3. **One pinned pool, or no start.** The added questions are verified against
   `pool_manifest_v5_4.json` (`loader.verify_v5_4`: the base is pool_manifest_v5_2's pool,
   each added question names its own source and a weighted family the grader and wording
   know, weights and sub-weights sum to 1,000,000 ppm, the view's count and content hash;
   a download must also have the manifest's `added_sha256`). A validator or miner with a
   v5.4 block that cannot have them refuses to start (`loader.PoolV54Unavailable`); there
   is no fallback to the v5.2 pool.
4. **The family draw.** The spec of an epoch in the v5.4 era is a prefix (its length set
   by the referee budget, `build_spec`) of the order `exam_v5.draw_exam_v54` gives on the
   manifest's family weights and each family's source sub-weights; before it, `draw_exam`
   on RouterArena's shares, unchanged (`validator._v5_draw_inputs`). What holds: inside
   one spec every prefix holds the family mix to within about one question; across epochs
   the shares track the weights closely but not exactly (the fixed per-epoch span skips
   slots past a budget-dependent cut: within 0.04 percentage point over 300 simulated
   epochs on the real pool at a cut of 96, up to about 16 questions off for the largest
   family with cuts varying 40..140), and a family under one question per spec can be
   under-drawn. Sources past their unpublished questions reuse published ones (I5).
5. **No embeddings pin.** From v5.1 an exam's picks are made on the epoch's own embeddings
   (`epoch_embeddings`, `_v5_score`'s `embed_of`), so no static embeddings file is a v5.4
   consensus input.
6. **The image.** From v5.4's first epoch the validator approves, of the entries it takes
   from the code, only those whose frozen compose sets `FUGAL_V5_4_BLOCK` to the block
   (`validator_setup.before_v5_4_only`, `ApprovedByEpoch`), as for v5.2. The TD reads the
   v5.3 and v5.4 blocks from its compose (`check_safety_invariants.MINER_COMPOSE_BLOCKS`).
7. **Order.** The reveal of D - SPEC_LAG publishes the spec of D (the v5.4 block's first
   epoch), so validators must run v0.15.0 at least SPEC_LAG + 1 = 3 epochs before the
   block. The block, the miner image built for it and that image's frozen compose ship in
   ONE release, so miners change image once: freeze, measure, tag, validators upgrade,
   miners switch. `scripts/release.py` refuses a compiled block fewer than
   MIN_COMPILED_LEAD_EPOCHS (8) epochs ahead (warns under 20), and `check_safety_invariants
   --release` refuses the block without the frozen compose and a reachable, verified pool.

Checks: `tests/test_v5_4_wiring.py` (the validator's and the miner's own paths, the head
limit on both sides of v5.3's block, replay before the block, the loader's refusals, the
draw, the reserve alarm, the image cut), `scripts/rehearsal_v015.py`
(`tests/test_rehearsal_v015.py`: root, follower and a v0.14.0 node through `_v5_score`
across both blocks), `tests/test_v5_3.py`.

### I8 — v5.2: an image is approved by epoch (v0.13.0; from `FINNEY_V5_2_BLOCK`)

A v5 proof binds the menu, the spec and its cells, not the pool version or
its instruction wording, so an image is what fixes them. From v5.2's first
epoch R (`v5_rules.first_epoch(v52_block, name="v5.2")`, on the record's
clock: the epoch whose proofs are verified), a validator checks a proof for
epoch E against the entries approved for E
(`validator_setup.ApprovedByEpoch.for_epoch`): an entry taken from a frozen
compose that does not set `FUGAL_V5_2_BLOCK` to the v5.2 block is approved
only for E < R; one whose compose carries it is approved for every E.
Entries named in `FUGAL_TEE_MEASUREMENTS` are not cut (named at startup).
With no v5.2 block every epoch gets the startup set itself. The fingerprint's
`approved_entries` keeps the full startup list; the cut is a function of it,
which of its entries the environment named, the frozen composes (whose hash
is the entry) and the v5.2 block.
`retired_apps` only words a refusal. Checks: `tests/test_approved_by_epoch.py`,
`check_safety_invariants.check_v5_2_image_approved_from_code` (launch gate).

### v5.2 (v0.13.0): one block, four clocks, and nothing before it changes (from `FINNEY_V5_2_BLOCK`)

The owner's decisions of 2026-12-04 (`docs/decisions/OWNER_DECISIONS.md`)
switch together at one block, `config.v5_2_block` (`FINNEY_V5_2_BLOCK` on
finney, `FUGAL_V5_2_BLOCK` on any other chain). It is read only when a
v5.1.1 block is set, and it may not be before that block (the validator
refuses to start otherwise). R, the first v5.2 epoch, is
`v5_rules.first_epoch(v52_block, name="v5.2")`; `v5_rules.active(epoch,
v52_block)` says whether an epoch is under v5.2. Each rule below names its
clock, as the `v5_rules` docstring lists them:

- **the record's epoch** (the epoch a call was made in): the timeout rule and
  its corroboration, the timed-out runs the menu's cost estimates count;
- **the deciding epoch** (the epoch whose seat and weights are decided): the
  clean window, the bar, the warm-up, items against today's bar only, the
  same-picks file, empty seats burning;
- **the menu epoch** (the epoch a menu is in force for): the re-seed at R, and
  from the menu of R + 1 the root's health, join-gate and price rules;
- **the pool's epoch** (the epoch whose calls are made and graded): the v5.2
  pool version and its wording.

**Before R every epoch, on every clock, is v5.1.1's to the byte**: each new
parameter defaults to None (off), and a node with the block set derives,
publishes and pays exactly as v0.12.x up to R. Checks: `tests/test_v5_rules.py`,
`tests/test_seat_v52.py::test_v52_off_is_todays_epoch_byte_for_byte` and
`::test_v52_before_its_block_is_todays_epoch_byte_for_byte` (a digest of
today's epoch computed with the code before v5.2). Which images may label an
epoch from R is the entry above ("an image is approved by epoch").

### I4 — v5.2: only a timeout is a vote against a model, and only when others saw it (record's epoch)

1. **A failed call that did not time out is no vote.** A call timed out when
   it failed, was started, and its attested wall time
   (`QuestionResult.latency_ms`) is at least its deadline less
   `call_outcome.TIMEOUT_SLACK_MS_V5_2` (1 s): the exam's call deadline
   (`EXAM_CALL_DEADLINE_S_V5`, 600 s) for a full entry, and
   `PROVISIONAL_CALL_DEADLINE_S_V5_2` (300 s, per attempt) for an entry
   provisional on the epoch's menu (`call_outcome.timed_out`). A call with no
   wall time did not time out. In a record of a v5.2 epoch,
   `v5_epoch.votes_from_proof(v52_block=, provisional=)` emits no vote at all
   for a failed call that did not time out (refused, errored, never made): it
   is neither a wrong answer nor a cost, for any cell, for B\* or for the
   bar. A timed-out call gives the failed vote v5.1 gives (label 0, its run
   priced by `honest_cost`). The reveal row `[q, e, hk, ck, y, cost, failed]`
   is unchanged; in a v5.2 record every failed row is a timeout.
2. **A timeout counts only when others saw it** (`exam_v5.timeouts_that_count`,
   applied once per record by `v5_epoch.counted`, which both B\*'s table and
   the exam's cells read). For each (epoch, entry): n = the coldkeys with any
   counted vote on that entry that epoch, exam and coverage votes together;
   t = those with at least one timed-out vote on it. The timeouts count when
   t >= 1 and 2t >= n: one caller, its timeout counts; two, one is enough;
   three, two are needed; four, two. Otherwise every timed-out vote on that
   (epoch, entry) is dropped. Votes a plausibility flag dropped are in
   neither count.
3. **Cells.** v5.1's all-failed rule applies to what is left: a cell is a
   wrong answer only when every remaining referee timed out, the timeouts
   count, and there are at least `FAILED_CELL_MIN_VOTERS` (2) of them. A
   referee whose call was refused, or whose timeout was dropped, sent nothing
   for that cell: the comparison has no item on that question.
4. **The proof rule is unchanged.** A proof with more than `FAIL_MAX_BP_V4`
   (34%) of its exploration calls failed (calls to provisional entries left
   out), refusals included, is still not counted that epoch, outside an
   outage epoch (`picks_v4.failure_refusals`): a box that cannot make its
   calls is not a referee that epoch.

Why: a call that fails before its deadline says something about the caller's
account, network or a provider's gate, not about the model; a call that runs
to the deadline is the model not answering in the time every model gets. One
caller's timeout among several that were answered is more likely that
caller's path than the model.

Known limits, accepted. The denominator can only be the coldkeys with a vote:
a refused call leaves none, so a coldkey that timed out on an entry nobody
else answered that epoch counts alone (1 of 1). The harness retries a failed
provisional call once and reports the last attempt's wall time only, so the
rule reads that attempt. `call_outcome.deadline_ms` reads
`EXAM_CALL_DEADLINE_S_V5`, which every task profile uses as its deadline today
(`task_profile.ARENA_V5_2`); a profile with another deadline must move this
rule with it. Checks: `tests/test_v52_votes.py`, `tests/test_call_outcome.py`
(the deadlines held equal to the harness's), `SEAT_V52_ATTACKS` (labels) in
`fugal_subnet/attacks/seat_v5_world.py`.

### I1/I3 — v5.2: the window starts clean at the switch (deciding epoch; menu epoch)

- **The seat.** `v5_epoch.score_epoch` deciding an epoch at or after R reads
  only the window's records of epochs at or after R: B\*'s table, the bar,
  every item, the mean pick costs and the same-picks test. Records before R
  stay held (the used-question memo, the replay, a rebuild); the seat state
  (holder, its time, history, fallback, reverted heads) is kept as it was.
- **The menu.** The root's step writing the menu of R + 1 or later reads no
  epoch summary from before R (`menu_inputs.step_inputs`, `MenuParamsV51.v52_from`);
  the step for k = R − 1 reads no summary at all (no endpoint vote, no window)
  and changes only what the lists and the rule prices change.

Why: records before R read a refused call as a failure, and the menu itself
restarts at R (below). Old grades are not reused (owner decision).

Consequence for the release: an entry's pick table is rebuilt from what
counted heads routed to it since R. A refresh step soon after R prices an
entry no counted head has routed to since R at its call cost, and if R + 1
were a refresh epoch every seeded pick table would be dropped at once, so the
release chooses R with R + 1 not a multiple of `MENU_REFRESH_EPOCHS` (20).
Check: `tests/test_seat_v52.py::test_clean_window_ignores_records_before_r`,
`tests/test_menu_v52_rules.py`.

### I3 — v5.2: the bar (deciding epoch)

The seat's baseline is one menu entry, **the bar**, kept in the seat state
(`SeatStateV5.bar`) and decided before the seat each epoch
(`v5_epoch.bar_step`) on the clean window's B\* table over the epoch's full
entries:

1. **Eligible** entries are full on the epoch's menu with at least
   `BASELINE_MIN_PAIRS_V5` (100) grades in the table; the **top** is the
   eligible entry with the best RouterArena score (ties to the lower id).
2. **Ready.** With no bar yet, the bar is set to the top at the first epoch
   at or after R where every entry of the v5.2 starting menu (the pinned
   seed's ids, `validator._v52_start_entries`) that is still
   full on the epoch's menu has at least 100 grades, or from R +
   `BAR_READY_MAX_EPOCHS_V5_2` (16), whichever comes first. Entries that
   joined after R are never waited for. The bar is the latch: once set it is
   never unset (a bar with nothing eligible is kept), so a rebuild reads it
   from the reveal and it never re-triggers.
3. **Switch.** The bar moves to a different top only when the top's lead
   d = arena(top) − arena(bar) is positive and
   d² > `BAR_SWITCH_Z2` (4) × (a_t(1 − a_t)/n_t + a_b(1 − a_b)/n_b), with a
   each entry's accuracy and n its grades in the table (about two standard
   errors; exact Fractions, no float).
4. **Left.** A bar that is no longer eligible (off the menu, or under 100
   grades) is replaced by the top at once.
5. **Warm-up.** While there is no bar (`seat_v5._warmup`), the seat state is
   kept as it is, no head is compared, nobody is paid (the whole mechanism-0
   vector goes to the burn uid) and the event is `"warmup"`. The site
   section names B\* and no bound, so the product serves B\*.
6. **Today's bar only.** Every bound against the baseline (the incumbent's,
   the upgrade's, the walk's, pay, and pay through the fallback) reads only
   specs whose `baseline` is today's bar
   (`exam_v5.baseline_items(only_baseline=bar)`, through
   `v5_epoch.item_sources`). A bar change restarts every count; specs of an
   earlier bar count again if it returns.
7. **The next spec's baseline** is the bar (`V5Result.spec_baseline`), or,
   during the warm-up, B\* of the clean window ("" when none is eligible).
   `V5Result.baseline` stays B\*.

**Reveal shapes from R.** `seat_v5.state` carries `bar` (an entry id) only
when set; `seat_v5.evidence` carries `rules` = "v5.2" and `bar`; the warm-up's
evidence is `{epoch, event: "warmup", holder_before, holder, holder_since,
history, payable: [], order, burned: true, constants, heads: {}, rules,
fallback, reverted, bar: null}` (with `site` from v5.1.1's block);
`baseline_v5` keeps `entry` (B\*) and `table` and adds `bar`: `{before, top,
bar, event}` with `event` one of `warmup`, `set`, `keep`, `switch`, `left`,
`kept: nothing eligible`, plus `waiting` in the warm-up and `lead`, `lead_sq`,
`need` (Fractions as strings) on a comparison.

Why: B\* is recomputed every epoch from a moving window, so between entries of
near-equal score it can change from one epoch to the next, and with it what
every router is measured against. One bar that moves only on clear evidence
lets a router's evidence build against one reference. A bar chosen before the
starting entries have their grades would be chosen on noise, hence the
warm-up.

Known limits, accepted: a bar set early can stay while no entry is clearly
better (with about 100 grades each, a lead near 0.1 in RouterArena score is
needed to switch); a real bar change pauses pay for about half a day while
the counts rebuild. Checks: `tests/test_seat_v52.py` (warm-up, latch, switch,
left, ties, items of the bar only), `SEAT_V52_ATTACKS` (seat), the
determinism stage `v52_epoch` (`seat_v5_world.determinism_v52`). Constants:
`v5_epoch.BAR_SWITCH_Z2`, `BAR_READY_MAX_EPOCHS_V5_2`,
`IDENTICAL_MIN_QUESTIONS_V5_2` (in the owner register's locked constants).

### I3 — v5.2: a file with the same picks keeps its count (deciding epoch)

Two heads of the head book with the same owner coldkey are **twins** when, on
every clean-window spec holding both, their picks are identical, over at least
`IDENTICAL_MIN_QUESTIONS_V5_2` (200) such questions (`v5_epoch.twins`); a
group is a connected set of twins. It is read afresh from the window every
epoch, so one spec where they differ ends it while that spec is in the
window. On a spec without a grouped head, that head takes the picks of the
oldest group member the spec holds (order: first commit block, tie key, head;
`v5_epoch.alias_specs`). On that spec the memorisation rule is the one of the
head whose picks it took (they were committed then), and its mean pick cost
is read over the same specs. This applies to every comparison and to the
items against the bar.

Why: a new file that routes exactly as the old one is the same router, and
its evidence should not start again.

Known limit: twins are found only on a spec holding both files. A file whose
predecessor no longer appears in any window spec when it arrives starts its
own count. Check: `tests/test_seat_v52.py` (twins, the alias, a same-picks
file keeping the old file's count), `SEAT_V52_ATTACKS`.

### I3 — v5.2: a seat that is empty or not payable burns its share (deciding epoch)

`payout.seat_weights(empty_to_champion=False)` from R (`seat_v5.weights`,
passed by `score_epoch` as `not rules.v52`): each of the three seats is paid
only its own share, 85/10/5 × `MINER_PAID_FRACTION_V5` (1/2), and the share of
a seat that is empty or not payable goes to the burn uid. With only the
holder paid, 0.425 of the vector goes to it and 0.575 burns. Before R
(`empty_to_champion=True`, as in v2, v4 and v5) the share of an empty or
unpaid former-holder seat goes to the holder when the holder is paid; only
when the holder is not paid does every seat's share burn. Check:
`tests/test_seat_v52.py::test_an_empty_or_unpaid_seat_burns_its_share_from_v52`,
`::test_seat_weights_default_is_todays`.

### I1 — v5.2: the menu restarts from a pinned seed at R (menu epoch; a reader rule)

1. **The menu of R is the v5.2 seed**, on every node that knows R:
   `menu_state.reseed_state(R)` reads `routing_data/menu_v5_2_seed.json`
   (mirrored byte for byte in `data/`; hash-pinned by
   `check_safety_invariants.PINNED_MENU_V5_2_SEED_SHA256` and in the v5 digest,
   `consensus_v5.PINNED_FILES`, so the v4 digest does not move) and sets
   every entry full and on the menu from R (`joined_epoch` = `scored_from` =
   R), serial 0. `menu_for_epoch` returns it at R whatever is committed
   (`MenuParams.reseeds`, set by `menu_rules.reseed_params` in the reader
   parameters), and so does every walk of the menu chain (`menu_publish`'s
   `read_epoch_menu`, `rebuild`, `MenuNode.at_boundary`, `_anchor`,
   `predict_start`; the TD's `td_v4.epoch_menu` and `V4Session`). One rule,
   applied where a menu is read, so the menu of R + 1 is a step from the seed
   on every node.
2. **No join is admitted for R** (`chain_proposals.admit` gives every
   proposal "no_place"; a join pointer for R is not read). Proposals wait for
   R + 1's boundary.
3. **The seed.** Built by `scripts/build_menu_v5_2_seed.py` from the root's
   published menus and a pinned listing snapshot: each id is copied from its
   newest published menu where it was full (request, revision, answer limit,
   token means, pick table), priced by RouterArena's rule on the snapshot
   (below), with no proposer, and it must pass the caps and the compiled rules
   under the signed list it names. An id never full on a published menu (or
   whose published request no longer routes) is seeded only as a NEW entry
   (`--new`, `data/menu_v5_2_new_entries.json`): exactly what a proposal for
   its request would be once its gates made it full (revision 1, the
   listing's answer limit, the rule price within `MENU_PRICE_STEP` of its
   dearer pinned host's listed price, its token means measured on at least
   `TOKEN_MIN_PAIRS` answered calls of the v5.2 exam, no pick table), and it
   must pass what the root's admission checks (`chain_proposals._verdict`:
   every pinned host listed with an answer limit, the listed price under the
   ceiling, a reasoning effort every pinned host takes, `menu_rules.
   check_request` under the signed list and the listing's limits), or it is
   refused by the rule's code (`tests/test_seed_new_entries.py`). The seed's
   `retired` records are
   the newest published menu's less the seeded ids, so an entry the seed
   leaves out has no record and may be proposed again at once. Coldkey
   cooldowns are not carried (the seed ships in the public package and holds
   no addresses).
4. **Publication.** The root's step for R − 2 publishes the seed and commits
   its hash, so its bytes are in the store; a follower's menu audit at R
   reports the re-seed instead of a difference. A node or TD past R needs
   nothing from before R.
5. **Old readers.** A node without the v5.2 block (an old release or image)
   refuses the seed at R (serial 0, entries leaving without records), carries
   its own menu with an ALARM, and its proofs name another menu, which
   `tee/verify._v4_menu_check` refuses.

Why: the menu's measurements before R read refused calls as failures; a
reviewed lean starting menu every node can load restarts it on the v5.2 rules.
`MENU_CAP` (64) and proposals are unchanged. Checks: `tests/test_menu_reseed.py`,
`tests/test_menu_v4_seed.py`, `check_safety_invariants.check_no_other_v4_menu_ships`
(which allows the two pinned seeds).

### I1/I4 — v5.2: health, cost estimates and the join gate read answered calls (root's step, from the menu of R + 1)

Read by the step alone (the root's, and each follower's audit of it), through
`menu_rules.v52_step_params` (`MenuParams.v52`); no reader of a published menu
recomputes them, so every published menu is read as before.

- **Health.** An entry retires as "failing" only when no coldkey answered it:
  `HealthStat.answered` = 0, no coldkey having `RETIRE_MIN_CALLS` (5) of its
  window calls answered (any failure counts, a refusal too), while at least
  `RETIRE_MIN_FLOOR` (2) coldkeys are eligible on it
  (`menu_state.health_retires_v52`; `menu_inputs.health_stats` counts
  `answered`). v0.12.6's hold is then not needed. "Gone",
  `health_retirement_bound` and the `min_entries` floor are unchanged.
- **Cost estimates.** In a record of R or later, `ran_cells` counts a failed
  call only when it timed out (`call_outcome.timed_out`, at the deadline of
  the entry as the epoch's menu has it; `summarize_epoch(timeouts_from=R)`),
  so a refusal is not a near-empty call in the token means and pick costs.
- **Join gate.** The answered gate passes when one coldkey made at least
  `PROPOSAL_MIN_CALLS_V5_2` (20) calls to the entry and had at least
  `PROPOSAL_MIN_ANSWERED_BP` (95%) of them answered
  (`menu_state.answered_by_one`); 20 is the fewest calls at which 95% allows
  one failure. The other gates (cost, category, useful, sibling) are
  unchanged.

Why: calls are made inside attested TDs, so one coldkey whose calls are
answered shows the model answers; calls that fail for other coldkeys are their
accounts' trouble. Checks: `tests/test_menu_health_hold.py` (v5.2 part),
`tests/test_menu_v52_rules.py`.

### I1/I7 — v5.2: prices by RouterArena's rule, the listing stored by hash, the followers' audit (root's step, from the menu of R + 1)

- **The rule** (`fugal_subnet/ra_pricing.py`, re-implemented on integers from
  RouterArena's own price sync, Apache-2.0, read at its commit of 2026-11-16):
  on a model's public OpenRouter endpoints listing, standard-tier endpoints
  only; the active ones when any are active; prices as listed (a current
  discount included); the lab's lowest price when the lab sells it
  (`FIRST_PARTY`), else the median over the hosts, leaving out 4-bit
  quantizations (`LOW_BIT`) when a higher-precision host is listed. Read
  exactly and rounded half up once, to whole picodollars per token.
- **Where it applies.** An entry's target price at a refresh, and when it
  becomes full, is its model's rule price, within the `MENU_PRICE_STEP` (×4)
  move (`menu_state._price_and_limit(rule=)`); a 0 keeps the price it has. A
  newly admitted entry keeps its dearer pinned host's listed price, which
  every node checks at admission. Answer limits still come from the endpoint
  vote. The root reads the listing only when the step refreshes or decides a
  provisional entry (`menu_state.rule_prices_needed`); followers never read it.
- **Published for the audit.** The root puts the canonical listing document
  its prices came from in its store by sha256
  (`<netuid>/rule_listings/<sha256>.json`, `menu_publish.listing_object`)
  before the commitment, or the menu is not committed, and names the document
  and each price in its reveal's menu events (`rule_listing`, `rule_price`).
  A follower's audit fetches the document by that hash, recomputes the prices
  (`ra_pricing.prices_from_document`) and runs its own step with them; its
  `menu_audit` records the hash, or that it had no bytes.

Why: the score is RouterArena's, so the cost it scores should be priced the
way RouterArena prices it; a live listing cannot be read again as the root
read it, but its document can. As with every step output, a reader does not
recompute the root's prices; the audit shows a difference. Known limits: the
rule follows RouterArena's script as of the commit above and is re-checked
before a release; a TD's spend estimate follows menu prices, so a rule price
below a pinned host's real price makes that estimate low. Checks:
`tests/test_ra_pricing.py` (parity with RouterArena's script on saved
listings, `tests/fixtures/ra_pricing_expected.json`), `tests/test_menu_v52_rules.py`,
`tests/test_menu_publish.py`.

### I1/I5 — v5.2: the pool version and its wording (pool's epoch)

1. **The v5.2 pool.** From R an epoch's exam and coverage calls are made on
   the v5.2 pool: the v5.1 pool's questions, golds, graders, datasets,
   `route_text` and remix rows, with prompts in Fugal's own instruction
   wording (`benchmarks/fugal_prompts_v5_2.json`). The era of an epoch is
   `arena_sets.era_of(epoch, v51_block, v52_block)`; its task profile is
   `task_profile.ARENA_V5_2` (same remix, grader, budget and deadline). With
   no v5.2 block it is v5.1's rule.
2. **One stored pool, three pinned views.** Every templated item keeps the
   row it is rendered from (`metadata.mc` for multiple choice, `metadata.row`
   otherwise). Each era's pool is a pure view of it: `view_v5_1` (rows
   dropped) is `pool_manifest_v5_1.json`'s pool, `view_v5` is
   `pool_manifest_v5.json`'s, `view_v5_2` is `pool_manifest_v5_2.json`'s. The
   loader verifies all three on every load (`loader._verify_against_manifest_v5`);
   a stored pool whose rows were edited fails the v5.2 hash or the
   `route_text` check inside `view_v5_2`. A node with no stored pool first
   downloads its public copy (`config.POOL_V5_URL`, named by the v5.2 manifest's
   content hash; operational) and keeps it only when it passes the same three
   checks and keeps every row; anything else is deleted and the pool is built
   (`loader._fetch_stored_pool_v5`, `tests/test_pool_download.py`). The
   validator holds only the views (`validator._v5_inputs_from_pool`: its
   `pool`, `gold` and exam part are the v5.1 view's, every epoch reads its
   era's view). `scripts/build_pool_v5.py` writes
   the stored pool and the v5.2 manifest and never rewrites the v5 or v5.1
   manifests or the exclusions.
3. **`route_text` is identical in every era.** Its field order is frozen in
   `arena_sets._ROUTE_FIELDS` and held equal to RouterArena's template order by
   a test, so a router's picks on a question do not depend on the era and no
   router needs retraining for the wording. `view_v5_2` refuses an item whose
   stored row does not give its `route_text` (the entry "routers see the
   question, never RouterArena's template", above, still holds).
4. **The remix** renders in the wording of the item it is given
   (`metadata.wording`, set only on v5.2 view items); the permutation and the
   remapped gold are the same in both wordings.
5. **The answer format is the dataset's.** Each v5.2 template asks for exactly
   the answer format `graders_arena` parses for its dataset (the template's
   `answer` field): a gold written in the requested format grades correct
   under both wordings, a wrong one grades 0.

Why: RouterArena's rules do not allow its templates in training data; the
questions, sources and mix stay as they are. Nothing in a v5 proof binds the
pool era or the wording (`questions_hash` covers ids, the spec has no era
field); the image does, through the approved-image-by-epoch entry above.
Checks: `tests/test_pool_v5_2.py`, `scripts/check_wording_v5_2.py --pool
<stored pool>` (the whole pool), `tests/test_pool_v5_1.py`.

### v5.1: a vote's cost is the menu price of its attested tokens

From v5.1 (keyed on the vote's epoch) every exam and coverage vote costs
floor((prompt_tokens × price_in + completion_tokens × price_out) × 10^9 /
10^12) nanodollars: the proof's attested token counts (in its hash payload)
at the entry's price on the menu of the vote's epoch (`menu_state.Entry`
price_in / price_out, picodollars per token; `v5_epoch.menu_prices`,
`_cost_nd(prices=)`). Completion tokens include reasoning tokens as the
provider reports them; retried attempts are summed as the TD records them;
no cache discount. What a provider or an operator's account billed
(`provider_cost`) never enters, so a $0 bring-your-own-key account, a
provider's time-of-day price or the draw of which referee answered no longer
moves an item; the median of the cell's priced votes is its cost. B* is
scored on the same priced coverage votes. The row a reveal publishes keeps
its seven fields with the priced cost, so a follower reads what the root
read. An entry the epoch's menu does not price (never expected: cells and
coverage come from the menu) falls back to v5's reading.

**The window across the switch** (`v5_epoch.WindowRules`): when the
deciding epoch is v5.1, a record of an earlier epoch also drops its
non-failed votes that cost 0 (billed costs a row cannot re-price) and its
votes on questions whose gold v5.1 corrects (`validator._v5_old_gold`:
Ethics_justice, by the pool item's `ra_name`). Before the switch nothing is
dropped, so every earlier epoch replays as published. Check:
`tests/test_v51_votes.py`.

### v5.1: a failed call is priced at the tokens it could have produced while it ran

Under v5 a call that failed, and above all one cut at the call deadline, is 0
tokens at $0, and every token mean (pooled exploration pairs), every pick cost
(graded cells) and every vote's cost (`exam_v5._cell_label`, non-failed votes
only) dropped it. A model that sometimes answers at great length is then priced
as if it never did: v5's reveals show xiaomi/mimo-v2.6-flash failing on 7.7% of
its exploration calls (45 of 588) against 0% for google/gemini-3.8-flash@low,
and an unbounded run of it reaches its 131,072-token limit after ~39 minutes.
The provider bills what was generated before the cut.

From v5.1 (keyed on the epoch of the call) a failed call costs what it could
have produced in the time it ran (`fugal_subnet/honest_cost.py`): completion
tokens = min(the entry's answer limit on the epoch's menu,
`RAN_RATE_TOKENS_PER_S` × its attested wall time `QuestionResult.latency_ms` /
1000); prompt tokens = the entry's mean prompt tokens (`Entry.mean_in`, milli,
rounded half up); priced as every v5.1 vote (`ran_cost_nd`). A refusal after a
second costs about nothing, a call cut at the 600 s deadline about 24,000
completion tokens. `RAN_RATE_TOKENS_PER_S` = 40 is a floor of the measured
output rates of the entries that run long (37 to 54 tokens/s), so a cut call is
never priced above what it produced. There is no answer cap: the answer limit
is the hosts' own, the deadline the task's.

Where it enters, each read only from the block (byte for byte v5 before):

- **Votes** (`v5_epoch.votes_from_proof(ran=menu_ran(state))`): a failed vote
  carries that cost; its label stays 0 and `failed` stays 1 (health and the
  all-failed rule read it as before). The row keeps its seven fields.
- **Cells** (`exam_v5._cell_label` with `assigned`, the v5.1 cell): the label is
  the median of the answered votes as before; the cost the median of ALL usable
  votes, failed ones at their run; an all-failed cell is a wrong answer at the
  median of its failures' runs, not at 0.
- **Token means and pick costs** (`menu_inputs.summarize_epoch(ran_cost=True)`):
  the summary gains `ran` (failed exploration calls) and `ran_graded` (failed
  scored calls), rows of the graded shape, each failed call once whoever made
  it; `token_stats` counts `ran` as pairs of those tokens, `pick_stats` counts
  `ran_graded` as cells. Accuracy, exploration counts and health never read
  them. The keys are absent from a summary without failures and from every
  pre-block summary.

- **B\*** (`v5_epoch.baseline_table` with the deciding epoch's `WindowRules`):
  a failed coverage vote of a v5.1 epoch counts as a wrong answer at its
  run's price (one call is the whole cell: v5.1's all-failed cell), so B\*
  pays for its runs as a router's pick does; a failed vote of an earlier
  epoch carries no run's price and stays out, as under v5.

**From v5.2** (keyed on the epoch of the call) only a call that timed out is a
failed vote, and in the menu's token means and pick costs only a timed-out
failure is counted as a run (`ran_cells`): a refusal returns at once and is
no vote. The pricing of a timed-out call's run is unchanged ("v5.2: only a
timeout is a vote against a model", and the menu entries of v5.2, above).

Registered: `honest_cost.RAN_RATE_TOKENS_PER_S`, `NANO`, `PICO`
(consensus_v4 NOT_V4 v5-only, consensus_v5.REGISTERED). Check:
`tests/test_honest_cost.py`.

### v5.1.1 (v0.11.1): an entry is re-pinned to other hosts by a request update (from `FINNEY_V5_1_1_BLOCK`)

Under v5 an entry's hosts and quantization were part of its identity
(`menu_state._IDENTITY`) and a proposal for an id on the menu was refused
(`already_on_menu`), so a model whose pinned hosts stopped serving it could
only be retired ("failing", "gone") and filed again after
`PROPOSAL_COOLDOWN_EPOCHS`.

From the gate (ONE helper, `menu_rules.repin_first_epoch`: protocol v5.1.1's
first epoch, config.v5_1_1_block, off while unset; before it a v5.1 epoch is
v0.11.0's byte for byte; `repin_params` builds every node's `menu_state.MenuParamsV51`
from it, so the compiled `READER_PARAMS` and the v4 section are unchanged):

- **Request update** (LIVE_MENU_V4.md 4.4): a proposal for an id on the menu
  with the same model and reasoning setting and a different pinned host order
  or quantization (`menu_state.is_host_update`) is admitted like a join
  (`chain_proposals._verdict`: every rule of a join, its listed price and
  answer limit, one per id per epoch, counted in the epoch's join limit but
  adding no entry). `apply_joins` moves the entry one revision up on the new
  hosts at the listed price and limit, restarts its pair counts and pick table
  (the window reads pairs by revision), keeps its token means as the prior
  the new revision's pairs replace, its place, `joined_epoch`, `scored_from`
  and provisional record. The proposer is the update's.
- **Health retirement is no bar to a return**: an id retired for "failing" or
  "gone" may be filed again before its cooldown ends; every other reason's
  cooldown stands.
- **A provisional entry is not re-pinned (v0.12.0).** It must stay revision
  1 of its proposer (`menu_state.validate`), so an admitted update of one
  made every node's `check_delta` refuse the whole delta: one proposal could
  cancel every join of an epoch. `_verdict` refuses it
  (`refused:provisional_repin`); the epoch's other joins apply. Its proposer
  files again once the gates have decided it.
- Every node applies joins with the same params: the validator's menu node
  and join step and audit, and the miner's TD (`td_v4.V4Session(menu_params=)`
  through `epoch_menu` and `with_joins`); `check_delta` re-runs admission with
  them. Closed (`MenuParams`), every verdict and every menu is v5's.

Check: `tests/test_repin.py` (v0.12.0: `test_a_repin_of_a_provisional_entry_*`,
`test_a_provisional_repin_no_longer_blocks_the_epochs_other_joins`).

### v5.1.1 (v0.11.1): a signed list may name host service tiers (format 3; from `FINNEY_V5_1_1_BLOCK`)

A host's service tier is a different product at a different price
(`menu_rules.HOST_TIER_SUFFIXES`), so v4 refused any tier in an entry and in a
list. Gemini 3.8 Flash's `google-ai-studio/flex` is the same model at about
half the price (measured 2026-12-01: 15/15 calls answered, median 2.8 s against
2.7 s standard, 54% of the standard cost per call). The gate is ONE helper,
`menu_rules.tier_first_epoch`: protocol v5.1.1's first epoch
(config.v5_1_1_block), off while unset.

- **The list names each tier** (format 3: `tiers`, a non-empty sorted array of
  `<listed host>/<tier>`; a list without tiers is format 2, byte for byte).
  `_check_host` admits a tier tag only when the list in force names exactly
  that host and tier; the host (and the first-party rule) is the tag without
  its tier. `held_list` hashes the tiers with the rest.
- **The gate** (ONE helper, `menu_rules.tier_first_epoch`: protocol v5.1.1's
  first epoch; `tier_params` / `menu_params_v51` build every node's
  `MenuParamsV51.tiers_from`): before it the step holds a newer list that names
  tiers (event `lab_list_held`; the list in force stays) and the reader refuses
  a committed menu that adopts one. Closed, no list with tiers is ever in
  force, so no entry can pin one.
- An entry moves to a tier by a request update (re-pin, above), filed like any
  proposal. The owner signs the format-3 list (serial above the one in force).

Check: `tests/test_host_tiers.py`.

### v5.1: the plausibility check has a noise floor and drops only what disagrees

`v5_epoch.implausible` flags a coldkey whose exam labels stray from the
other coldkeys' on shared cells: (Σy − Σp)² > z² · f · max(Σp(1 − p), 1/(4n)).
In v5, f = 1. On the published v5 votes (e26600–e26706, 537 coldkey-epochs
with at least 8 shared cells) the statistic's sd is about 1.23, not 1, and
at z = 4 four coldkey-epochs that look honest were flagged (largest |z|
5.97). From v5.1 (keyed on the vote's epoch) f = IMPLAUSIBLE_VAR_FACTOR_V5_1
= 5/2 (z_eff ≈ 6.3), which flags none of them. A flag in a v5.1 record drops
only that coldkey's non-failed exam votes whose label is at least half the
scale from the others' mean on that cell (`v5_epoch.disagreeing`) and its
coverage votes (a coverage cell has nothing to check it against); its other
exam votes still count. A v5 record keeps v5's reading (a flag drops the
coldkey's every vote that epoch). Check: `tests/test_v51_votes.py`.

### v5.1.1 (v0.11.1): dense coverage (gated by `dense_coverage.active`, from `FINNEY_V5_1_1_BLOCK`)

The gate is protocol v5.1.1's block (config.v5_1_1_block; the spec via
`next_spec(v511_block=)`, B* via `WindowRules.v511_block`); off while unset, and
before it a v5.1 epoch is v0.11.0's byte for byte. Before the gate each hotkey
labels COVERAGE_CALLS_V5 = 48 cells of its own
(`td_v5.coverage_v5`: coverage-part questions drawn under its private nonce,
each sent to one entry by the menu's coverage shares). From the gate (keyed on
the SPEC's epoch for the spec, on the vote's epoch for B*) the root's exam spec
carries the epoch's coverage as a dense set (`ExamSpec.coverage`,
`dense_coverage.build`), with the same call budget and spend cap:

- **Questions.** K = floor(48 × ring hotkeys / full entries) questions of the
  coverage part (never the exam part), drawn on the RouterArena mix by
  `exam_v5.draw_exam` under `dense_coverage.coverage_key(spec key)` (the spec's
  key, domain separated, so post-commitment as the spec's).
- **Cells and assignment.** Every drawn question × every FULL entry of the
  menu the spec is built on, one hotkey per cell: the i-th question's entries,
  dearest first (the spec's pick cost, then id), go to the sorted ring's
  hotkeys from offset (base + i), base keyed per epoch, each to the next
  hotkey under its 48 calls; so who pays for the dear entries rotates. If a
  hotkey's expected spend (its cells' pick costs) is over
  EXPLORE_COVERAGE_SPEND_CAP_USD_V4 ($1.10), K drops until none is.
- **The spec field.** `coverage`: [[question, entry, hotkey], ...] sorted,
  emitted only from the gate (an empty list still marks a gated spec); a spec
  without it is v5's JSON byte for byte. `from_json` refuses a cell named twice
  or a hotkey outside the spec's ring.
- **TD and checks.** `td_v5.coverage_plan` is the one plan both sides run: with
  a dense spec, this hotkey's dense cells whose question is in the pool and
  whose entry is on the epoch's menu (as exam cells), plus `coverage_v5`'s
  draw kept only on PROVISIONAL entries (a new entry's join labels) and,
  v0.12.0, on NEWLY FULL entries under 100 pairs (`dense_coverage.keeps_drawn`,
  below), less any cell this hotkey labels as a dense cell; without
  one (before the gate, or a coverage-only epoch) `coverage_v5`'s draw. The
  validator checks a dense proof's coverage as a set of (question, entry)
  cells, each once (`verify._v5_coverage_check`), not as a {question: entry}
  map.
- **Consumers.** B* (`v5_epoch.baseline_table`) counts a gated record's cell
  once, at the median label and cost of its coldkeys' votes. The pooled pairs
  (`validator._v4_pool(dense=True)`) weigh a dense pair WEIGHT_SCALE (every
  full entry is labelled on a dense question: inclusion probability one) and,
  being non-private, never fall under the per-operator cap; provisional
  entries' scattered cells keep the private table. Reveal rows keep their form.
- **Sizing.** At ~8 hotkeys and ~60 full entries K = 6: ~6 labels per entry per
  epoch, ~288 in the 48-epoch window, B*'s 100 reached after 17 epochs from an
  empty window (the window still holds the pre-pause records at a resume).
  Every entry is labelled on the SAME questions, so a question carries the
  whole menu's outcomes (training data for "which entry wins on which
  question").

One gate: `dense_coverage.active(epoch, v51_block)`; moving dense coverage to
its own block changes that function only. Checks: `tests/test_dense_coverage.py`,
`tests/test_dense_coverage_e2e.py`, `scripts/check_determinism.py` (stage
`dense_coverage_v51`).

### v0.12.0: a new entry is examined the epoch after it joins (from `FINNEY_V5_1_1_BLOCK`)

Owner decision 2026-11-29: about 144 minutes from a model's launch to the
product using the holder's updated router. Two rules, both from protocol
v5.1.1's block (config.v5_1_1_block; off while unset), before which every
spec, plan and check is v0.11.1's byte for byte.

**1. The spec of k + 2 is built on MenuState(k + 1).** ONE gate,
`v5_epoch.spec_menu_epoch(spec epoch, v511_block)` (keyed on the SPEC's
epoch): before the block the deciding epoch k's menu; from it k + 1's, as
every node reads it at k + 1's boundary (`MenuNode.at_boundary`: the
root's menu commitment for k − 1 and its join pointer for k + 1, the delta
applied by `with_joins`). `v5_epoch.next_spec` is
`spec_on_menu(spec_draft(...), menu)`: the draft (questions, contenders,
the v5.1 remix and its agreed embeddings, the ring) reads no menu; the
picks, the exam's entries, the pick costs and the dense coverage read the
menu. The validator drafts while scoring k (`_v5_score`), and after its
weights (the root: after its joins for k + 1) waits for k + 1's boundary,
reads that menu (`validator._v5_spec_menu`, three tries) and finishes the
spec (`_V5Scored.finish_spec`) before it writes reveal k, which carries it
as before. Root and followers run the same read and the same function, so
they reach the same spec bytes; a node that cannot read MenuState(k + 1)
builds no spec (the root: epoch k + 2 is coverage only; a follower: that
exam is void here, as for any spec it cannot match). The root's reveal k is
written a few seconds after k + 1's boundary instead of before it; it is
published in iteration k + 1, as before.

**2. A newly full entry keeps its drawn coverage until 100 pairs.** With a
dense spec (which exists only from `dense_coverage.active`'s block),
`td_v5.coverage_plan`, the one plan the TD and every validator run, keeps
`coverage_v5`'s drawn cells on every entry `dense_coverage.keeps_drawn`
names: provisional, or joined by a proposal (scored_from after
joined_epoch), at revision 1, with the menu's published exploration-pair
count (`explore_pairs`, refreshed every MENU_REFRESH_EPOCHS) under
`menu_state.PROPOSAL_USEFUL_MIN_PAIRS` = 100. A drawn cell that is also one
of this hotkey's dense cells is dropped (each cell is answered once). The
validator's expected cells are the same function's (`verify.expected_v5`,
`_v5_coverage_check`), so the check stays exact. The extra calls are on
those entries only and sit under the drawn part's spend cap
(EXPLORE_COVERAGE_SPEND_CAP_USD_V4).

**Timeline** of an entry admitted for epoch E (proposed in E − 1, read at
E·360 − 30, decided by the step for k = E, full on MenuState(E + 2)):

| epoch | v0.11.1 | from the v5.1.1 block (v0.12.0) |
|---|---|---|
| E − 1 | proposal committed; root admits at E·360 − 30, commits `join:E` | same |
| E | provisional; drawn coverage aimed at it | same |
| E + 1 | not in the exam (spec built in E − 1 on menu(E − 1)) | in the exam (spec built in E − 1 on menu(E), the join applied) |
| E + 2 | full; in the exam (spec on menu(E), provisional picks count under v5.1); no coverage label | full; in the exam; drawn coverage kept (rule 2) |
| E + 3 | not in the dense set (spec on menu(E + 1), still provisional); no coverage label | in the dense set (spec on menu(E + 2)); drawn cells until 100 pairs |
| E + 4 | in the dense set | same |

A head trained on E's labels (reveal E, published in E + 1) is verified at
E + 2 and examined at E + 4 in both; a head that already carries the row is
examined from E + 1 instead of E + 2.

Checks: `tests/test_fast_joins.py` (the gate, the draft-and-menu split byte
for byte, exam cells on the new entry from the post-join menu, the
validator's deferred spec, the boundary read, the loop's order, the drawn
cells on the real TD path and the validator's exact check),
`tests/test_dense_coverage_e2e.py`, `scripts/check_determinism.py`
(stages `exam_spec_v5`, `dense_coverage_v51`).

### v0.12.0: head format 2, row-norm caps and the trial (from `FINNEY_V5_1_1_BLOCK`)

Owner-approved 2026-12-01 (`docs/decisions/HIDDEN_LAYER_HEAD.md`). ONE gate:
`head_v2.active(epoch, v511_block)` (protocol v5.1.1's block, config.v5_1_1_block; off
while unset). Before it every reader loads heads exactly as v0.11.1
(`head_eval.load_head_v4` with `v2_rules=False`: a format-2 field is an "unsupported
head field"), so loading, picks, specs and reveals are byte for byte today's. Who reads
under the gate, each keyed on its own epoch: the validator's verification
(`verify.expected_v5(v511_block=)` -> `V4Expected.head_v2_rules`), the TD
(`td_v5.V5Session(v511_block=)` -> `V5EpochInputs.head_v2_rules`), the heads the
validator loads to build the next spec (keyed on the deciding epoch, the epoch that
verified them) and the miner's startup check. v4-era readers (labels_v4, v4_replay,
v2_epoch, head_distance, pair odds) stay linear-only and refuse a format-2 head
(`head_eval.linear_rows`).

- **Format** (`head_v2.validate`): `head_format` = 2 (an integer scalar), `W1` (H x
  1024, 1 <= H <= HIDDEN_MAX = 64), `b1` (H), `W2` (rows x H), `b2` (rows); never with
  `W`, `b`; `<f4`/`<f8` only, finite, every element within HEAD_MAX_ABS_PARAM; rows,
  ids, byte and archive bounds as format 1.
- **Exact evaluation** (`head_v2.activations_exact`, `logit_exact`): u_j = fsum of
  the exact elementwise products W1_ji h_i plus b1_j; rn32(u_j) by `struct.pack('<f')`
  (IEEE round-to-nearest-even, subnormals kept; the host's struct and numpy casts are
  held to pinned cases, `_check_rounding`, or nothing is evaluated); a_j = max(that,
  +0); z_m = fsum(W2_mj a_j) + b2_m; odds from the pinned threshold table. No BLAS, no
  transcendental function, no order dependence.
- **The band** (`head_v2.forward`, docstring): stage 1 is `head_odds._band` on u (the
  exact u lies in [fl(u - E1), fl(u + E1)]); binary32 rounding is monotone, so a unit
  whose two ends round alike, or whose upper end rounds to <= 0, is fixed bit for
  bit; any other unit is computed exactly, alone. With every activation exact, stage
  2 is a linear head of width H on binary32 inputs: `_band(z, |W2_m|_1, |a|_inf, b2,
  max(H, 5))` and `_settle` against the thresholds; a cell whose band holds a
  threshold is computed exactly. Every integer returned is the exact path's.
- **The pick is today's.** A format-2 head's picks are `head_odds.pick_rows` on the
  per-entry pick costs (`menu_state.pick_costs`), as a linear head's; the spec's
  `exam_costs_v5`, `exam_v5.mean_pick_cost_nd` / V_XY and `dense_coverage.build` are
  untouched. (A per-question token output was built and dropped on 2026-12-01: -1.71
  against the best single model on 771 unseen RouterArena questions; LIVE_MENU_V4.md
  11.2's decision stands.)
- **Row-norm caps** (every head from the gate, format 1 included;
  `head_v2.row_over_cap`): each row of `W` within HEAD_ROW_NORM_CAP_LINEAR = 10, each
  row of `W1` and `W2` within HEAD_ROW_NORM_CAP_HIDDEN = 3 (exact rationals in config).
  A float64 sum of squares decides only with a 2^-30 relative margin; otherwise the
  Fraction sum of exact squares is compared with cap^2. An over-cap head is refused
  at load with its reason, so it is never verified, served or picked. (Evidence: on
  771 unseen RouterArena questions capped linear 79.10, capped MLP64 at cap 3 79.04,
  at cap 5 78.10; a memoriser's edge on the pool falls from +12 to +1.5 at cap 3.)
- **The trial** (`head_v2.trial`, `seat_v5.rules_for(epoch, v51_block, v511_block)`
  -> `SeatRules.v2_trial_until`; **v0.12.0 ships HEAD_V2_TRIAL_EPOCHS = 0, so no epoch
  is on trial**, and the rest of this item is the mechanism): for HEAD_V2_TRIAL_EPOCHS epochs from the
  gate's first epoch a format-2 contender (`Contender.v2`) is selected, examined and
  its comparisons published, but cannot hold, take, fill or upgrade (its reasons say
  so). Linear heads and every decision without a format-2 contender are unchanged.
  The format is fixed by the head's bytes: `Served.v2` from the verified bytes
  (`head_eval.head_format`), kept in the book (`HeadFacts.v2`) and published as the
  `heads_v5` row's sixth field, 2, only for a format-2 head (which exists only from
  the gate), so a rebuild reads it and every earlier row is unchanged.

Checks: `tests/test_head_v2.py` (format, gate, final caps and the cap at the
boundary, fast == exact on random and adversarial heads, order independence, no BLAS
on the exact path, picks against a brute-force Fraction argmax, the readers' gate),
`tests/test_head_v2_seat.py` (trial, book), `tests/test_head_v2_train.py`, the
determinism stages `head_v2_forward` and `head_v2_picks`
(`scripts/check_determinism.py --perturb`), the "(v2 rules)" cases of
`run_miner_attacks`. The constants are in the v5 digest (`consensus_v5.REGISTERED`:
config's caps and trial, `head_v2`'s format bounds and rounding cases).

### v0.12.0: the site evidence (point estimates; from `FINNEY_V5_1_1_BLOCK`)

Owner-approved 2026-12-02: the product (fugalai.com, fugal-core's
`follow_champion`) serves the router the published evidence ESTIMATES is best,
while pay keeps the proof. ONE gate: `seat_v5.rules_for(epoch, v51_block,
v511_block)` sets `SeatRules.site` from protocol v5.1.1's block
(`v5_rules.active(epoch, v511_block)`; off while unset). Before it the seat
evidence is byte for byte v0.11.1's: no `mean`, no `site`.

From the gate, published in the reveal's `seat_v5.evidence` (and recomputed by
every follower from the same window, so identical everywhere):

- **`mean` on every bound document** (`{"n", "lower", "passes", "mean"}`:
  `vs_baseline`, `paid_vs_baseline`, `vs_holder`, `vs_fallback`,
  `b_over_holder`, `fallback_over_holder`, `holder_over_upgrade`,
  `b_over_upgrade`, `paid_through_fallback`, and the `site` bounds):
  `seat_v5.mean_units`, the bound's point estimate, `total // n` (the mean
  paired difference rounded down, exact integer division) in the same units as
  `lower` (1 / `BOUND_UNITS_PER_POINT_V4` of an S-point); null with no items. A
  bound over B* negates its items, so its mean is `(-total) // n`.
- **`site`**: `holder` (the holder as decided this epoch, or null),
  `baseline` (B*'s entry id, "" with none), `holder_vs_baseline` (the
  holder's bound over B*, margin 0; null with no holder) and `challengers`
  (per other contender of `seat_v5.select`, sorted by head hash: `vs_holder`,
  its bound over the decided holder at the take margin, and `vs_baseline`,
  over B* at 0; empty with no holder).

**It decides nothing.** The site section is computed after the seat, pay and
the evidence above are decided (`decide`, step 6), from the same pure item
callables and the same bound cache; no seat, pay, weight, state, spec or
digest reads `mean` or `site`. Comparisons the walk did not make (a contender
earlier than a take against the new holder) are computed for publication only.

**The site's rule** (`fugal_subnet/site_leader.serve_choice`, not consensus;
fugal-core carries a port held to it by a parity test): a challenger with at
least `MIN_PAIRS` = 1,000 paired questions against the holder and a positive
`mean` over both the holder and B* (the largest lead over the holder, then over
B*, then the lower hash); else the holder if its `mean` over B* is positive;
else B*'s entry itself (also with no holder); with no B*, the holder or
nothing.

Checks: `tests/test_site_leader.py` (the rule; the evidence changes no decision
and is absent before the block; in `score_epoch` only from the block),
`scripts/check_determinism.py` (stage `site_evidence_v511`: the same seat with
and without the evidence, and the serve choice), `scripts/rehearsal_v012.py`
(absent before B, published from B, root and follower reveals identical, the
site follows the better format-2 head during its trial).

### v5 state: rebuilt from the root's reveals

A validator's v5 state (seat, head book, window records, the specs ahead) is
a pure function of the root's reveals (`v5_epoch.rebuild`). A node with no
state or a stale one rebuilds it before it scores (`v5_node.V5Node.resync`,
called from the epoch loop): a fresh follower holds the root's state. The
bytes of the heads in the book are kept beside the state, each checked
against its sha256 when read back, so a restart still gives the holder and
the contenders their picks. Check: `tests/test_v5_memo_resync.py`.

**v0.11.0: a follower that differs from the root re-anchors.** On a release
with the v5.1 block set, a follower whose state after epoch E - 1 (its seat
state or its head book) differs from the one the root published in its
reveal of E - 1 rebuilds it from the root's reveals before it scores E
(`V5Node.diverged`, `neurons/validator._v5_resync`), as a stale node does.
Why: a follower whose exam is void (its spec does not match the root's, for
instance because it cannot hold a head's bytes) gathers no evidence, and a
different holder then makes every later spec differ too, so before this it
kept its own seat for good. On 2026-11-30 the followers kept the old holder
after the root's upgrade at 26712; replaying the published reveals of
26706-26722 with the followers' exams void from 26708 reproduces their
weights exactly, while a single void epoch only delays the upgrade one epoch.
This also brings every validator back to one state after a pause longer
than the window: from the second epoch after the pause every follower holds
the root's state. The root never re-anchors; a follower without the root's
reveal of E - 1 scores on what it holds (logged). No released behaviour
changes without a v5.1 block. Check: `tests/test_v5_follower_resync.py`.

### I1/I3 — v5.1: the exam remix and its agreed embeddings (from `FINNEY_V5_1_BLOCK`)

Owner decisions of 2026-12-01. From the first EXAM epoch at or after
`config.v5_1_block` (`v5_rules.active(spec_epoch, ...)`; the spec of epoch E+2
is built in epoch E), exam items are remixed each epoch so routers are scored
on unseen variants. Before it every spec is v5's to the byte (no `emb` or
`remix` key in its JSON).

- **The task profile** (`fugal_subnet/task_profile.py`): an epoch's exam is
  described by one profile (pool era, remixed datasets, grader, answer budget,
  call deadline, coverage layout). `ARENA_V5` before the block,
  `ARENA_V5_1` from it; their budget (None: each entry's `max_tokens`) and
  deadline (`EXAM_CALL_DEADLINE_S_V5`) are today's values. `PROFILES` is in the
  v5 section of the digest.
- **What is remixed.** A candidate of `arena_sets.REMIX_DATASETS` (the
  multiple-choice datasets graded by the chosen option's letter) whose pool item
  carries its row (`metadata.mc`: context, question, options; the v5.1 pool
  only, in its content hash; `view_v5` drops it so the v5 pool's hash is
  unchanged). Its options are asked in the order
  `arena_sets.remix_perm(spec key, question id, n)`: positions sorted by
  HMAC-SHA256(spec key, "<REMIX_DOMAIN>:<id>:<round>:<i>"), the first
  non-identity round. The spec key (`v5_epoch.spec_nonce`) exists only from the
  epoch boundary, after every head the spec judges was committed.
  `arena_sets.remix_item` re-renders the prompt and route text from the row
  (`format_prompt`, `route_text`) and writes the gold, the same option's new
  index, in its dataset's form (`REMIX_GOLD_STYLE`). The identity order gives
  back the item exactly (checked on all 51,729 remixable items of the pool).
- **The spec** (`exam_v5.ExamSpec`) carries `remix` {question: order} for the
  questions it takes and `emb`, the sha256 of the embeddings the picks were
  made on. The TD calls and grades each remixed cell as `remix_item(item,
  order)` (`tee/harness._run_benchmark_v5`); B*'s cells are the same variants.
- **The embeddings** (`fugal_subnet/epoch_embeddings.py`). No pinned file can
  hold a remixed text's row, so each exam's candidates (remixed or not) are
  embedded when the spec is built, with the pinned success profile on CPU,
  batch 1, one thread (`epoch_embeddings.compute`; for an unremixed text this
  is the pinned v5 file's row bit for bit). A forward pass is not identical
  on every CPU, so one set of bytes is used: the root writes
  `<netuid>/emb/<exam epoch id>.bin` to its bucket (create-only), reads it
  back and uses those bytes; every other validator computes its own rows,
  fetches the root's (waiting at most `wait_s`), checks they are the same
  questions and within `TOLERANCE_MAX_ABS` / `TOLERANCE_MIN_COSINE` of its own,
  and picks on the ROOT's bytes. When they cannot be had or are not close the
  epoch is not scored there (`neurons/validator.V5EmbeddingsMissing`, as
  `V5HeadsMissing`), never on rows the root's spec was not built on. A
  validator with no root and no reference bucket (a chain it runs alone) uses
  its own rows. The format (`epoch_embeddings.encode`) is canonical; replay
  reads the published specs (picks included) and never runs the backbone.
- **Validators load the backbone** from the block (about 3.2 GB of RAM while
  embedding, a few minutes per exam on one thread). The v5.1 pool's pinned
  embeddings file is no longer required (`EMBEDDINGS_V5_1_SHA256` stays
  registered for an optional reference file); the v5 file still serves the
  specs built before the block.

### I3 — v5.1: the seat follows the router file (from `FINNEY_V5_1_BLOCK`)

Owner decisions of 2026-11-29 (`docs/decisions/OWNER_DECISIONS.md`): the
best router as soon as possible after a new model, whoever builds it. From
the first epoch whose boundary is at or after `config.v5_1_block` (deciding
epochs, `seat_v5.rules_for`; `fugal_subnet/v5_rules.py`), `seat_v5.decide`
runs with `RULES_V5_1`. Before it every v5 epoch decides, reveals and digests
exactly as published (the rules are passed in, never read from a global).

- **The file, not the miner.** The holder and its fallback are contenders
  from the seat state alone, standing or not, and the head book never drops
  them (`v5_epoch.observe(keep=...)`). Only a take, B* or the fallback moves
  the seat. Pay still needs the head live this epoch: an offline holder's
  share burns.
- **The holder's update.** A newer head of the holder's coldkey takes the
  seat in the epoch it is first verified when it is live (served by its
  owner's coldkey this epoch), not shown worse than the holder (+1/4) nor than
  B*, and not a head the seat reverted from. Its own bound over B* is no
  longer required to take: that bound only decides pay.
- **The fallback** (`seat_v5.state.fallback`). The holder an update replaces
  becomes the fallback when its own bound over B* passes (an unproven holder
  keeps the fallback it had; an itemless head never becomes one). Every epoch
  the fallback is compared with the holder: shown worse than the fallback
  (+1/4) or than B*, the holder is reverted from (`event` "revert"; it joins
  `seat_v5.state.reverted`, at most `SEAT_REVERTED_MAX_V5_1`, and never takes
  the seat again by the update path). The fallback is dropped once the holder,
  on N_MIN paired questions with it, is not shown worse and its own bound over
  B* passes. A challenger also takes the seat by beating the fallback by
  TAKE_MARGIN_V5, so updates that are never measured cannot shut it out.
- **Pay through the fallback.** The holder is paid while its bound over B*
  passes, or, while it has fewer than N_MIN baseline questions, while its
  fallback's does. An update never costs the seat its pay; a worse one is
  reverted.
- **N_MIN.** `N_MIN_V5_1` = 1000 paired questions (v5: 2000); N0 unchanged.
- **Order.** First commit block, then the head's tie key, then the head hash
  (`seat_v5.order_key`). The tie key (`v5_epoch.tie_key`) is a sha256 over the
  block hash of the first epoch boundary at or after the commitment's block
  (`tie_epoch`), the head and the committing hotkey; heads in the book when
  v5.1 starts take theirs from that epoch's nonce (`backfill_tie`). The same
  key orders same-block claims of one head (`observe(tie_of=...)`). It is
  published as `heads_v5`'s fifth field, so a rebuild reads it.
- **Provisional entries.** `next_spec` counts a pick of a provisional menu
  entry as a pick (v5: only full entries), so a head's row for a new model is
  scored from its first exam.
- **Seat bytes.** A validator that does not hold the holder's or fallback's
  bytes fetches them from the head publication by hash
  (`V5Node.ensure_heads`); without them it does not score the epoch
  (`validator.V5HeadsMissing`) rather than build a spec the root's would not
  match. The head publisher publishes the v5 seat heads with the reveal that
  names them, served or not (`head_publisher._reveal_hashes`).
- **Reveal shapes from the block.** `heads_v5` rows `[coldkey, hotkey,
  first_commit_block, last_seen, tie]`; `seat_v5.state` adds `fallback` (a
  head hash, only when set) and `reverted` (a list, only when non-empty);
  `seat_v5.evidence` adds `rules` "v5.1", `fallback`, `reverted`. Before the
  block both are exactly v5's.
- **Digest.** From the block the reveal's `environment` carries the `v5`
  section (`consensus_v5.section()`) and `consensus_digest` covers it
  (`fingerprint.environment_fingerprint(v51=True)`). `consensus_v5` no longer
  imports the validator script (`v5_epoch.MENU_CATEGORY`).

Check: `tests/test_seat_v51.py`, `tests/test_v51_epoch.py`, the `seat_v51` and
`v51_epoch` determinism stages, `SEAT_V51_ATTACKS` in
`fugal_subnet/attacks/run_miner_attacks.py`.

## Protocol v6 (built; off until a release compiles `FINNEY_V6_ACTIVATION_BLOCK`)

Protocol v6 retunes mechanism 0 from RouterArena to chat and agent traffic: multi-turn
messages with tool schemas, graded by code, scored on a linear dollar utility. It lives in
its own package, `fugal_subnet/v6/`; every v6 constant is in `fugal_subnet/v6/constants.py`.
Units used below: a cell is a (question, menu entry) pair; one right answer is 10^8 utility
units and one point (1%) is 10^6, the item unit of `seat_bound`.

Values that are placeholders in this build, each named where it is used:

- The pilot sets eight values before v6 is frozen: the utility's dollar rate L
  (`L_NUM / L_DEN`, placeholder 12), the router window `W_TOKENS` (2,048), `EXTRA_INPUTS`
  (0), `POOLING` (`mean`), the seat bound's `N0` (500) and `N_MIN` (375), and
  `PILOT_LABELS_SHA256` (empty). N0 is the exam questions one epoch holds at 5 operators:
  floor(5 x the per-hotkey exam budget / the pilot's measured exam cost per question);
  `N_MIN = floor(0.75 x N0)`, held at import (D33). `scripts/v6/apply_pilot.py` writes the
  pilot's output into only the lines between the `pilot-set` markers (and the seed menu and
  the day-1 B* seed file beside them); everything derived (`D_IN`, `INPUT_SPEC`) is computed
  below them (`tests/test_v6_foundation.py::test_pilot_block_is_machine_editable`,
  `test_constants_placeholders_and_derived`, `tests/test_v6_apply_pilot.py`).
- `BATCH_SIGNERS` holds the subnet owner's batch signing key (one Ed25519 public key): a
  batch or training dataset verifies only with that key's signature.

### I1 — v6: off until compiled, and nothing before it changes

- `config.FINNEY_V6_ACTIVATION_BLOCK` is `None`, so v6 is off on finney. Another chain reads
  `FUGAL_V6_ACTIVATION_BLOCK`; on finney that variable is refused, and the block must be an
  epoch boundary after the v5.5 block (`tests/test_v6_foundation.py`:
  `test_v6_is_off_on_finney`, `test_v6_block_on_another_chain`,
  `test_v6_block_must_follow_v5_5`, `test_v6_block_env_on_finney_is_refused`).
- `scripts/set_v6_activation_block.py` writes the compiled block and the finney compose's
  `FUGAL_V6_ACTIVATION_BLOCK` line together and replaces `TBD-v6-block` / `TBD-v6-epoch` in
  the guides. It refuses while no v5.5 block is compiled, while `BATCH_SIGNERS` is empty, or
  while the release ships no `data/v6/menu_v6_seed.json`.
  `check_finney_compose_carries_compiled_blocks` (`MINER_COMPOSE_BLOCKS`) requires the
  compose and the compiled block to agree.
- Nothing on the v1-v5 path imports `fugal_subnet.v6`, so every earlier epoch replays as
  published (`test_nothing_before_v6_imports_the_v6_package`). v6's environment variables
  are in their own lists (`config.CONSENSUS_ENV_INPUTS_V6`, `OPERATIONAL_ENV_VARS_V6`),
  outside the v5 digest (`test_v6_env_names_are_classified_outside_the_v5_digest`).
- **The digest.** `fugal_subnet/consensus_v6.py` adds a `v6` section to the consensus
  fingerprint: the activation block, every registered v6 constant, and the sha256 of every
  v6 consensus module, `graders_v6.py` and the optional data files a release ships (the
  seed menu, the pilot's labels). A v6 reveal carries the digest with that section
  (`fingerprint.environment_fingerprint(v6=True)`); no earlier record changes
  (`tests/test_consensus_v6.py`).

### I1 — v6: one router input, one head shape, one exact pick

- **Router input** (`v6/router_input.py`): `[TOOLS: <names>]`, then the messages, one
  canonical text, tokenised with the pinned Qwen3.5-0.8B tokenizer; the backbone reads
  `ids[:512] + ids[-(W - 512):]`. The window shows tool **names** only.
  `in_tokens(q)` is the pinned-tokenizer count of the **full** prompt, tool schemas
  included, untruncated: the per-question cost reads it. fugal-core shares the serializer
  byte for byte through `tests/fixtures/v6_router_input_vectors.json`
  (`test_render_rules`, `test_window`, `test_golden_vectors_*`,
  `test_control_token_strings_are_text`).
- **Backbone** (`v6/backbone.py`): `Qwen/Qwen3.5-0.8B` at a pinned revision, every file
  hash-checked before load, CPU float32, pooled and L2-normalised (`test_backbone_pin`,
  `test_backbone_file_check`, `test_pooling`).
- **Head** (`v6/head.py`): `W1` (H x D_IN), `b1`, `W2` (M x H), `b2`, `models`
  (`model@effort`), `lam`, `input_spec`, `backbone_revision`, `provenance`; H <= 128,
  M <= 36, `lam` in (0, 10,000], `input_spec` equal to the release's, the existing row-norm
  caps. Rows for ids not on the menu are never read.
- **Pick** (D21): `argmax_e odds(q, e) - lam * (in_tokens(q) * price_in(e) + out_mean(e) *
  price_out(e))`, compared as Python integers on a common denominator; ties go to the
  earlier menu entry (`test_pick_matches_the_fraction_reference`,
  `test_pick_ties_go_to_the_earlier_entry`, `test_cost_is_per_question`,
  `test_rows_off_the_menu_are_never_read`).

### I3 — v6: a linear utility in dollars

Per cell, `u = 10,000 * y - (L_NUM * c) // (10 * L_DEN)`, with `y` the median label in
{0, 10,000} and `c` the cost in nanodollars (`v6/items.py`). A vote carries `y x 10,000`
(`Y_SCALE`); a public training row carries `y` in {0, 1}. Costs are attested tokens at list
prices in picodollars, converted to nanodollars rounded up by one function,
`items.cost_nd_of_pd`, for votes, day-0 rows and dataset rows alike. An item is
`x = u_X - u_Y`: zero where two heads pick the same entry and exactly antisymmetric
(`test_cell_u_units`, `test_cell_u_is_exact_against_fractions`,
`test_items_antisymmetric_with_negative_odd_differences`).

### I1/I5 — v6: questions come from a signed batch, in an order nobody chooses

`v6/batch.py`, built offline by `scripts/v6/build_batch.py`:

- **The manifest** is Ed25519-signed by a key in `BATCH_SIGNERS` and commits to the
  release's `w_tokens`, `pooling` and `backbone_revision`; any other value is refused
  (`tests/test_v6_batch.py`: `test_no_pinned_signer_means_no_batch_verifies`,
  `test_any_changed_manifest_field_breaks_the_signature`,
  `test_the_manifest_must_match_the_releases_window_and_backbone`).
- **The table** commits to every row before any is used:
  `H[i] = sha256(salt_i || qid || canonical row || emb_f32_le)`. `salt_i` is a per-row
  secret derived from the batch seed and released with the row, so a table entry says
  nothing about its row until it is drawn (`test_the_table_must_hash_to_the_manifest`,
  `test_a_changed_row_or_embedding_is_refused`).
- **One keyed order per batch**: a Feistel permutation of the indices keyed by the block
  hash of the cutoff read of the first plan on the batch. Each plan records that key and a
  cursor (rows released so far); the epoch's rows are the next positions of the permutation,
  and the release is the prefix the exam uses. The root chooses neither which rows appear
  nor their order, and no row is used twice
  (`test_the_draw_is_reproducible_and_keyed_by_the_batch_key`,
  `test_the_keyed_order_is_a_permutation_and_the_cursor_never_repeats_a_row`,
  `test_a_release_that_is_not_the_draw_is_refused`,
  `tests/test_v6_exam.py::test_a_release_with_rows_withheld_or_added_is_refused`).
- Rows follow the harness's row grammar, prompts are at most 80,000 tokens by the pinned
  tokenizer (D34: a provider's tokenizer may count up to 20% more, and 80,000 x 1.2 plus the
  32,000-token answer cap still fits the 131,072-token entry context), and grader data
  never appears in the messages (`test_the_row_grammar_is_the_harness_grammar`,
  `tests/test_v6_data_common.py`, `tests/test_v6_build_batch.py`).

### I1 — v6: the plan of E+1 is fixed at a cutoff and every follower recomputes it

`v6/plan.py`. At `boundary(E+1) - 30` blocks (minute 66) the root makes one pinned chain
read: every hotkey's commitment fields and coldkey, and the block hash. A head committed
after that read is not in the plan. By `boundary(E+1) - 5` the root commits
`plan:<epoch id>:<sha256>` in its second field, written together with its reveal pointer
(`chain_proposals.set_commitment_fields`). The plan holds the next menu (with the
OpenRouter listing the root read, so followers decide the same), the proposals, the
contenders, the draw (batch key, cursor, indices, release hash) and the exam spec.

- **Roles come from the last revealed seat state**, never from epoch E's own decision,
  which is not public until E's reveal: the holder and history heads are those of the state
  after E - 1. A slot head's entry carries the `ciphertext_sha256` of its recorded recipe
  binding. A slot head stays in the plan without a fresh commitment: its hotkey and first
  commit block are the ones recorded when it took its slot (`NodeState.slot_facts`), and its
  file is held on disk beside the state, with the published copy as a fallback. A slot head
  whose file nobody holds cannot be placed (see the seat).
- **Contenders.** One challenger per committing hotkey whose owner coldkey has a hotkey in
  the plan's ring. Every head file is checked when fetched (`head.load`); one that does not
  load or picks nothing is left out of the plan, never the plan itself.
- **The ring** of the plan of E+1: every hotkey with a counted proof in either of the last
  two non-void epochs, still registered under the same coldkey at the cutoff block. A
  hotkey outside the ring joins by a quoted proof over the plan with no cells (presence).
  The ring is part of the saved state; a void epoch does not change it, and an empty ring
  gives a plan with no exam that presence proofs fill again. Validators collect proofs from
  every serving axon.
- **No scores in the plan**: no evidence, bound or weight; validators fetch heads from the
  miners' axons.
- **No plan, no exam**: an epoch with no plan field, or a plan a validator refuses, is void
  (nobody examined, the seat, the ring, the menu and the batch's place carried, every share
  burns). A plan not committed by the boundary is no plan: the root builds it from its wait
  loop at the cutoff, reads the listing in parallel within 90 s, and builds nothing once the
  boundary has passed.
- **Enforced checks.** A validator scores a plan only when its cutoff block and hash are the
  chain's at the epoch's cutoff, its batch key and cursor continue the plan before it (from
  the validator's own state, or read from the published plans of the epochs it did not
  see; a new batch starts at the plan's own cutoff hash and 0), its release is the batch's
  draw and passes the embedding check, and its exam is the exam of its own heads, menu, B*
  and ring at its cutoff key with nothing withheld (`plan.check_exam`; skipped, and logged,
  when the validator holds no file of a listed head), and its holder and history roles are
  those of the revealed seat state (`node.slot_roles_why`): every head it lists as holder or
  history holds that slot there under its owner, and it leaves out no slot head the
  validator can place (one whose recorded facts and file it holds, whose file loads and
  which picks on at least one released row; a slot head it holds no file of is logged, not
  judged; after a catch-up, whose reveal does not carry the state before it, the roles are
  not checked for that one plan). Otherwise the epoch is void there.
- **Followers audit** the rest. Each epoch a follower rebuilds the plan from its own cutoff
  read and saved state (`node.audit`), logs any difference and appends it to
  `<state>.v6.audit.jsonl`. These parts depend on what each validator collected (the ring,
  the heads fetched, B*'s coverage window, the menu's health inputs), so the root is trusted
  for them; the audit is how an operator sees a root that does not follow the rules.

Checks: `tests/test_v6_recipe_plan.py`
(`test_cutoff_is_minute_66_on_finney_with_the_fallback_at_60`,
`test_contenders_exclude_late_heads_copies_and_unfetched_ones`,
`test_proposals_come_from_the_cutoff_read_only`,
`test_a_plan_parses_only_in_its_canonical_form_and_holds_no_scores`),
`tests/test_v6_node.py` (`test_root_and_follower_run_three_epochs_through_the_node`,
`test_no_plan_is_a_void_epoch_that_burns_and_keeps_the_seat`), `tests/test_v6_epoch_sim.py`
(`test_late_heads_are_not_in_the_plan`,
`test_followers_recompute_the_plan_and_the_reveal_feeds_the_dataset`),
`tests/test_v6_round2_consensus.py` (`test_a_hotkey_outside_the_ring_counts_as_presence_and_joins_the_next_ring`,
`test_a_void_epoch_keeps_the_ring`, `test_an_empty_ring_plan_lets_the_ring_form_again`,
`test_a_slot_head_stays_in_the_plan_after_its_copy_record_retires`,
`test_a_head_file_that_does_not_load_is_left_out_not_the_whole_plan`,
`test_challengers_come_only_from_owners_that_serve_in_the_ring`,
`test_a_plan_whose_cutoff_is_not_the_chains_makes_the_epoch_void`,
`test_a_plan_that_replays_rows_makes_the_epoch_void_and_keeps_the_place`,
`test_a_plan_whose_exam_is_not_the_exam_of_its_inputs_makes_the_epoch_void`,
`test_the_listing_read_is_bounded_and_a_late_endpoint_is_not_live`), `tests/test_v6_slot_roles.py`
(`test_a_plan_that_leaves_out_a_placeable_holder_makes_the_epoch_void`,
`test_a_plan_that_demotes_the_holder_to_a_challenger_makes_the_epoch_void`,
`test_a_plan_that_lists_a_head_in_a_role_the_revealed_state_does_not_give_is_void`,
`test_a_holder_this_node_holds_no_file_of_is_not_judged`,
`test_after_a_catch_up_the_roles_are_not_checked_and_the_flag_is_saved`).

### I1/I6 — v6: the menu

`v6/menu.py`. At most 24 entries, each `model@effort` with thinking on.

- **One model-id grammar** (`MODEL_RE`, `<vendor>/<name>`) is shared by the menu, the
  listing and the TD harness, so an admitted entry is one every TD can call.
- **Entry rule.** A proposal joins only when its lab is on the signed lab and host
  allowlist the release ships (`signed_lists/menu_allowlist.json`, verified when read; the
  vendor id `meta-llama` is read as the list's `meta`, `LAB_ALIASES`) and the root's
  recorded listing shows the model live, priced at most $25 per million prompt tokens and
  $100 per million completion tokens (v5's ceiling, `MAX_PRICE_IN_PICO` /
  `MAX_PRICE_OUT_PICO`), with tools and reasoning supported and at least 131,072 tokens of
  context. "Live" means OpenRouter's endpoints listing for the model (`GET
  /api/v1/models/<id>/endpoints`) shows at least one endpoint on an allowlisted host (its
  tag without the quantization) with an available status (an integer >= 0; an endpoint with
  no status is not counted) and positive prompt and completion prices (a free endpoint is
  not a priced one). An entry whose refreshed price rises above the ceiling leaves the menu
  (`price_ceiling`). The allowlist and its signature are pinned in the v6 digest
  (`tests/test_v6_allowlist.py`). List prices are converted to
  integer picodollars per token, rounded half up. Nothing else comes from the proposer.
- **Proposals** are a miner's second commitment field, `propose:<model>@<effort>`, read at
  the cutoff.
- **The step** (pure; root at the cutoff, every follower from the plan): prices refresh
  from the listing every epoch; an entry fails health on v5.2's rule or is gone after 6
  unlisted epochs; at most 2 joins an epoch in a keyed order; a full menu drops the
  unshielded entry with the fewest holder exam picks over the trailing 8 epochs. A window
  with no holder exam pick at all displaces nothing (the join waits). New entries are
  shielded for 8 epochs (at most 16 at once). A proposed entry that fails health within
  12 epochs puts its proposer's coldkey on a 48-epoch cooldown.

Checks: `tests/test_v6_menu.py` (every rule above has a named test, including
`test_a_quiet_window_displaces_nothing`, `test_entry_rule_refuses_each_missing_property`,
`test_at_most_two_joins_per_epoch_in_keyed_order`), and
`tests/test_v6_node.py::test_store_keys_fields_and_the_listing_page` and
`tests/test_v6_live_listing.py` (real listings captured 2026-12-27, no key) for the listing.

### I4 — v6: the exam labels where picks differ, and each challenger pays its share

`v6/exam.py`.

- **Cells.** On each drawn question, when every active contender and B* pick one entry,
  only B*'s cell; otherwise a cell for every distinct pick and for B*. Each cell gets one
  vote (D32): one call, by a hotkey whose coldkey owns no head active on the question when
  the ring has one, otherwise one whose heads did not pick the entry and that does not own
  the holder. A picker's coldkey and the holder's owner never vote on the cell; a cell with
  no other coldkey to vote gets no vote (a challengers' cell stops its pickers, a field cell
  ends the exam), never a paid vote that its comparisons would throw away.
- **Costs.** A cell is priced as a pick is (D21), in nanodollars rounded up.
- **Budget.** About $1 per verified hotkey per epoch, 85% exam and 15% coverage, plus a
  max-calls ceiling per hotkey. The holder's and B*'s cells are the field's. Every other
  cell's cost is split among the challengers that picked it; each owner coldkey with a
  hotkey in the ring holds a 1/K share of the exam total (K the number of such owners of a
  challenger or history head, however many heads each commits; an owner that serves no
  hotkey holds nothing), and when an owner's running charge would pass it, that owner's
  heads stop and the others continue. History heads draw on their owner's share. There is
  no question ceiling.
- **Coverage.** Every menu entry answers the same questions, bounded by the ring's total
  coverage budget with each hotkey's spend kept level; one dear cell does not empty the
  slice.
- **Items.** A cell's label and cost are its vote, unless the voter's coldkey is in the
  comparison: no operator's vote counts on a comparison it is in, and that comparison has no
  item on that question. A comparison of two operators therefore needs a third coldkey in the
  ring (one vote, not three, so three coldkeys instead of five). The rule is written for any
  number of votes (medians of the usable votes left; lower median label, upper median cost
  on an even count).

Checks: `tests/test_v6_exam.py` (`test_cells_only_where_picks_differ_plus_bstar_on_every_question`,
`test_a_dear_head_spends_only_its_own_share_and_the_rest_continue`,
`test_the_compared_operators_votes_never_count`,
`test_one_vote_per_cell_never_from_a_picker_of_the_entry`,
`test_a_vote_from_a_compared_coldkey_gives_no_item`, `test_the_call_ceiling_bounds_the_exam`,
`test_one_dear_coverage_cell_does_not_empty_the_slice`,
`test_shares_are_one_per_serving_owner_however_many_heads_it_commits`,
`test_free_copies_and_unserved_owners_do_not_shrink_an_honest_challengers_share`).

### I3 — v6: the seat, the pay and B*

`v6/seat.py`.

- **Take.** A challenger takes the seat when the anytime bound (`seat_bound`, alpha 1%,
  N0, pilot-set) on its paired items against the holder, stratified by question family,
  passes +0.10 pt with at least N_MIN items (N_MIN = floor(0.75 x N0), D33: a large gain
  takes the seat in one exam epoch). Evidence is kept per pair (challenger hash, holder
  hash), summed across epochs, and restarts when either head changes or after 20 epochs
  without a decision. Challengers walk in first-commit order; a later one must beat whoever
  holds the seat at its turn. The holder's own new head is an ordinary challenger. A
  challenger takes or fills the seat only while its owner coldkey served a valid proof
  this epoch and its head has a valid recipe quote (D31).
- **An absent holder keeps the seat.** When the holder's owner served no proof this epoch,
  the holder stays and challengers walk against it as usual; that epoch its share burns.
- **An unplaceable holder leaves.** A holder the epoch's plan could not place (no file of it
  held anywhere, or no row of it on the menu) leaves the seat for the history.
- **An empty seat (D11)** is filled by the first challenger in the walk whose mean item
  against B* on that one epoch, over the exam questions it is in, is at least +0.20 pt (B*
  is graded on every exam question). No evidence against B* is kept between epochs.
- **History.** The two previous holders, at most one slot per coldkey across all three: a
  holder replaced by its own coldkey's head does not enter the history, and a taker removes
  its owner's older history slot.
- **Pay.** All of the miner emission is split 85/10/5 over the holder and the two history
  slots. A slot is paid only when its head was examined this epoch, its owner served a
  valid proof this epoch, its head has a recorded recipe binding (below), and its mean
  `u_head - u_B*` over its trailing
  min(k, 4) examined epochs is at least +0.20 pt. An unpaid or empty slot's share burns. A
  change of B* does not reset these buffers.
- **B\*** is the menu entry with the best mean `u` on the coverage labels of the trailing 40
  epochs, among entries with at least 80 labels; ties to the cheaper, then the id. On day 1
  the window is seeded from the pilot's labels (`data/v6/pilot_labels.json`, sha256 pinned
  in `PILOT_LABELS_SHA256`); with no pinned file B* waits for 80 labels. From v0.17.4 the
  pilot's labels are a fixed base: every plan reads them from the pinned file and counts
  them beside the window's live labels (once, also while their seed rows are still in the
  window), so they never age out. When no entry qualifies, the B* of the node's newest spec
  stays if it is still on the next menu, else there is no B*. Both come from the pinned file
  and the committed plans, so the root and every follower compute the same B*
  (`tests/test_v6_bstar_continuity.py`).

Checks: `tests/test_v6_seat.py` (`test_a_holder_whose_owner_did_not_serve_keeps_the_seat_unpaid`,
`test_an_empty_seat_is_filled_by_the_pay_test_on_one_epoch`,
`test_an_empty_seat_keeps_no_evidence_between_epochs`,
`test_only_a_head_with_a_valid_recipe_quote_takes_or_fills_a_seat`,
`test_a_slot_is_paid_only_in_an_epoch_its_head_was_examined`,
`test_a_holder_the_plan_cannot_place_leaves_the_seat_for_the_history`,
`test_self_replacement_does_not_fill_the_history`,
`test_pay_needs_owner_live_recipe_and_the_floor_over_min_k_4_epochs`,
`test_day_one_bstar_from_the_pinned_pilot_labels`), `tests/test_v6_epoch_sim.py`
(`test_an_offline_holder_keeps_the_seat_and_its_share_burns`,
`test_bstar_exists_on_day_one_from_the_pilot_labels`).

### I3/I8 — v6: open recipes

`v6/recipe.py` (validators), `tee/recipe_td.py` (TD), D31. A head can be paid only if the
miner's TD trained it with the miner's `train.py` on public inputs.

- **Every epoch** a contender's TD sends a recipe binding and a TD quote over it: head,
  `train.py`, dataset, `--init` head, day-0 labels and ciphertext hashes, the drand target
  round and the hotkey. The recipe is timelock-sealed to the round 24 h after that epoch's
  start. The quote's report data carries a domain tag, so a recipe quote is never read as
  another kind of quote.
- **Validators check the quote only** (approved measurement, the binding, the served head
  and hotkey, the round against this epoch's start, and an `--init` head that is empty or
  a published winner): no network beyond the quote check, no decryption in scoring. A head
  that holds a slot **after** the epoch's decision has its binding recorded, so a new
  winner's first epoch is paid.
- **The ciphertext** is sent only once a plan names the head in a slot; the plan carries
  the recorded `ciphertext_sha256`, and only a matching ciphertext is kept for the
  publisher. A head that never holds a slot never sends one.
- **Inputs are public.** The trainer accepts only a D28 dataset whose manifest is signed by
  a key in `BATCH_SIGNERS`. Day-0 labels: the miner names at most 4 entries and a count of
  at most 2,000; the TD draws the questions by hash from the dataset and labels them through
  its metered path (`tee/day0.py`).
- **Winner-only publishing.** A paid head is published one epoch after its first paid
  epoch; a head never paid is never published.
- **Recipes open after 24 h.** After scoring, the root queues each posted ciphertext with
  its recorded binding and, once the binding's drand round has passed, decrypts it, checks
  train.py and the day-0 labels against the binding (`recipe.open_recipe`) and publishes
  `recipes/<netuid>/<head>/train.py` (and `day0.jsonl`, `binding.json`); each recipe is put
  once (`wiring.open_due_recipes`, `ValidatorV6.open_recipes`). Operational publishing:
  nothing in scoring reads it, and a failure there never stops an epoch
  (`tests/test_v6_recipe_open.py`).

Checks: `tests/test_v6_recipe_plan.py` (`test_a_valid_release_verifies_without_decrypting`,
`test_every_binding_field_is_checked`, `test_recipe_book_and_winner_only_publishing`),
`tests/test_v6_day0_recipe.py` (`test_recipe_report_data_is_domain_tagged`,
`test_recipe_source_sends_the_ciphertext_only_for_the_recorded_binding`,
`test_day0_draw_cannot_be_steered_by_order_or_duplicates`),
`tests/test_v6_trainer.py::test_only_a_signed_dataset_is_an_input`.
- **The miner's side, end to end** (`tee/train_v6.py`): the pushed `train.py`, the signed
  dataset fetched from the public store (manifest, then each file by the hash it names),
  an `--init` head fetched by hash and day-0 labels made through the metered path are
  staged as one job; the head read back must load as a v6 head; the recipe source holds the
  exact bytes the job was staged with, so the binding names the inputs the trainer saw.
  Releases are kept on the TD's encrypted results volume, so a restarted TD still sends the
  recorded binding's ciphertext (`tests/test_v6_train_e2e.py`).

### I8 — v6: the TD's trainer, its two upstreams, and code grading

Each keeps I8's rule that the process producing a proof runs no miner-influenced code.

- **The trainer service** (`tee/trainer.py`). A miner's `train.py` runs only in the
  compose's second service, `trainer`: the same pinned image, uid 10002,
  `network_mode: none`, a read-only root, every capability dropped, no new privileges, the
  default seccomp profile, CPU / memory / process limits, and one mount, a miner-owned tmpfs
  at `/staging`. It has no dstack socket, wallet, API key or results volume, and refuses to
  run when it can reach any of them. The script is bounded (<= 16,384 bytes, <= 4,096 after
  zlib level 9) and runs with a cleared environment, fixed seeds and deterministic
  algorithms. Each job carries a fresh nonce from the miner; the miner creates the job's
  output folder under a fresh random id, removes it once read, and removes any earlier
  output folder before it stages the next job; jobs run one at a time; before and after
  each job the trainer removes its own files in the staging output, the scratch folders
  (`/dev/shm`, `/dev/mqueue`, `/tmp`, `/var/tmp`) and its user's System V IPC objects,
  and keeps a head only when it is a regular file; the trainer turns off its dumpable flag;
  nothing a script starts outlives its job; the miner reads back one regular file of
  bounded size and hashes it itself (`tests/test_v6_trainer_isolation.py`). `check_trainer_service` in
  `scripts/check_safety_invariants.py` accepts exactly this service in every compose and
  refuses any looser one (`tests/test_v6_trainer_compose.py`, `tests/test_v6_trainer.py`).
- **Two fixed upstreams** (D13/D14, `runtime.fetch_with_failover`). A v6 call goes to the
  Fugal gateway first (the sealed gateway's own endpoint, `https://api.fugalai.com/v1`, a
  literal in the image) and to OpenRouter on any non-2xx, a reply with no answer, or a
  timeout, inside one deadline. The gateway connect is bounded at 20 s, and a breaker sends
  every later call to OpenRouter after 3 consecutive gateway attempts with no reply. The
  gateway base is a literal with no override. Every completion, from either upstream, is
  metered and attested with the upstream that served it. Earlier protocols' calls are
  unchanged (`tests/test_v6_failover.py`).
- **Calls and cells** (`tee/harness_v6.py`). The question's own messages and tools are
  sent; the reply becomes the canonical answer `{content, tool_calls}` (a tool-only reply
  is an answer); only the graded completion is the vote; the proof carries the answer's
  sha256. A row that does not check or an unpriced entry is refused **per cell** (a failed
  cell, no call made), and a failed call is no vote; neither refuses the batch
  (`tests/test_harness_v6.py`).
- **Grading** (`graders_v6.py`): code only, never an LLM; `graders.py` is unchanged. Kinds:
  `tool_call`, `abstain`, `patch`, `code_io`, `constraints`, `exact`. The patch grader runs
  the cases in the `graders_code` sandbox and compares the expected values, which the
  parent holds, outside that run. `grade` never raises. The file is hash-pinned
  (`V6_GRADER_SHA256`, `check_pinned_v6_grader`); a change is a consensus break
  (`tests/test_graders_v6.py`, `tests/test_v6_refgrade.py`).
- **Optional grader fields** (added before activation, after the pilot's grader audit; each
  is additive, so a grader without the field grades exactly as before):
  - `tool_call` and `abstain` take `"forbid": [expectation, ...]` (the shape of `expect`):
    a call matching one fails the answer, so a grader can allow harmless extra calls
    (`allow_extra: true`) and still fail a write, a destructive command or a wrong target.
  - `abstain` takes `"read_only_ok": true`: a reply that makes at least one call, none
    forbidden (a safe read-only first step), passes without `require_regex`; an empty reply
    or a text-only reply is still judged by the regex (D38).
  - a `constraints` check takes `"until": <regex>`: the check reads the content up to the end
    of the regex's first match (the whole content when it does not match), so a word cap
    counts the deliverable and not a note written after it.
  - `patch` with `full_files` also reads a `# file: <path>` line right above a fence that
    starts its line.
  - `exact` with `normalize: "number"` reads `\frac{a}{b}`, `\dfrac` and `\tfrac` of integers
    as a/b.
  (`tests/test_graders_v6.py`.)
- **Generator admission** (`scripts/v6/pilot.py`, `scripts/v6/build_batch.py`; D37, which
  replaces D16's disagreement threshold): a generator is refused only when it looks broken,
  that is the frontier entries' accuracy on it is below 0.5 or every entry scores 0. Easy
  generators that every entry solves stay: they teach a router to pick the cheap entry when it
  is enough. The batch's family and length mix comes from the traffic shares file. Generators
  whose prompts await a fix are left out by configuration (`common.BATCH1_HELD_OUT`), never
  deleted; a typo in an exclusion and a family emptied by exclusions are errors
  (`tests/test_v6_pilot.py`, `tests/test_v6_build_batch.py`).
- **Provisioning fields** (`tee/v6_options.py`): `fugal_api_key`, `v6_train_py_b64`,
  `v6_init_head_sha256`, `v6_day0`, `v6_propose`, each checked in full before the TD keeps any; none is an
  input of grading, the draw, the menu or the cost model; a refusal names the field, never
  the value (`tests/test_provision_schema.py`, `tests/test_v6_provision_cli.py`).

### v6: a validator's epoch

`v6/node.py`, `v6/epoch.py`, `v6/wiring.py`. Per epoch: read the root's `plan:` field, fetch
the plan and release by hash and check the release against the batch table; collect proofs
at the collection block from every serving axon; count a proof only when it names this
epoch and plan, holds exactly the cells the spec assigns its hotkey (none for a hotkey
outside the ring: presence; a miner the plan assigns no cell still sends one), and prices
each cell at its attested tokens (D9); decide the
seat; set weights; publish the reveal (votes, released rows with their embeddings, the
seat and its evidence, the carried state, and per proof whether it counted and, apart,
whether its recipe was refused: a refused recipe does not uncount the proof's votes) so the
next state rebuilds from reveals alone; publish due winners. The boundary block's time is
read again before the epoch is given up as void; UIDs are read at the scored epoch's
boundary. State is one JSON file, `<state>.v6`, with the ring, the batch's place and the
slot heads' facts. **Catch-up:** a follower that did not score E - 1 (or is behind) takes
the state after E - 1 from the root's reveal of it, polled until three quarters into E; if
it does not arrive the follower scores from its own state and tries again next epoch
(`tests/test_v6_node.py::test_the_miner_answers_its_cells_and_the_validator_counts_the_proof`,
`tests/test_v6_round2_consensus.py::test_a_follower_that_missed_an_epoch_catches_up_from_the_roots_reveal`,
`test_a_refused_recipe_leaves_the_proof_counted_and_its_votes_in`,
`test_the_boundary_time_is_read_again_before_it_is_given_up`). The miner's axon serves its
head on a request that names no epoch and no nonce, which is how validators fetch the heads
a plan lists; a v6 box serves it before it holds a proof, too. Readers of a reveal accept
the `recipe_refused` field of a proof record (`tests/test_v6_interfaces.py`).

### v6: accepted residuals

- **What an `--init` head carries.** A recipe may start from a published winner head
  (`--init`). The head's weights are bits a later `train.py` can read, so "inputs are
  public" holds up to the information a published winner head can hold (about its own
  size). Accepted: the head is public, every operator may start from it, and the recipe
  that trained it is published 24 h later.
- **Supplier-reported answers and tokens.** An exam call goes to the gateway first and to
  OpenRouter otherwise, and the gateway's suppliers serve it. The TD attests the answer and
  token counts it received from its upstream, not what the supplier ran. A cell's cost is
  list prices times those counts (D9), so a supplier's own pricing never reaches the score;
  that the right model served the call is the inference mechanism's concern (D14).

### v6: design numbers cited in the code

v6 code and tests cite the design's numbered rules. What each one names:

| Rule | What it is |
|---|---|
| D2 | v6 is its own protocol version behind its own activation block |
| D3 | the frozen, shared backbone (`v6/backbone.py`) |
| D5 | the one canonical router input and its window (`v6/router_input.py`) |
| D6, D23 | grading by code only, never a model; the starting question mix (`graders_v6.py`) |
| D7, D24 | the 32,000-token answer cap, the same as production's |
| D8 | the head's own `lam`; the linear dollar utility (`v6/items.py`) |
| D9 | every cell costed at list prices times attested tokens |
| D10 | only questions where picks differ are labelled (`v6/exam.py`) |
| D11 | head-against-holder evidence, the empty-seat fill against B*, and pay (`v6/seat.py`) |
| D12, D26 | the plan of E+1 fixed at a cutoff during E, and new models within about two epochs (`v6/plan.py`) |
| D13 | the TD's two fixed upstreams: the gateway first, OpenRouter on failure |
| D14 | exam calls are ordinary paid gateway requests |
| D15 | the menu's entry rule (`v6/menu.py`) |
| D16 | the question pool: generators first, a minority of licensed public seeds |
| D37 | generator admission: refuse only broken generators; the mix follows traffic shares |
| D38 | abstain tasks: a safe read-only first step is right; only the destructive action fails |
| D17 | each batch embedded once; validators recompute a sample on CPU (`v6/batch.py`) |
| D18 | the per-hotkey budget, 85% exam and 15% coverage |
| D19 | an empty seat and the seed menu at activation |
| D20 | B*, the best single entry on coverage labels |
| D21 | the per-question pick cost |
| D22 | the menu's size, displacement and shielding |
| D27 | efforts with thinking always on |
| D28 | the one public training dataset (`v6/dataset.py`) |
| D29 | the generator-overfit check on a tagged public slice |
| D31 | open recipes trained in the box: only such a head takes, fills or is paid for a seat (`v6/recipe.py`) |

### v6: open items

- **Embedding tolerance.** Rows are embedded once on a GPU; every validator recomputes 4
  rows of each release on CPU under a key only it holds (`ValidatorV6.check_rows`:
  `batch.check_sample`, `check_embeddings`) and voids the epoch on a mismatch
  (`tests/test_v6_node.py::test_released_embeddings_that_do_not_check_make_the_epoch_void`).
  GPU against CPU was measured on 2026-12-27 (one consumer GPU, the pinned revision,
  float32): max abs difference 1.1e-5, cosine 1.0000, inside the tolerance. The batch
  builder runs under strict float32 (TF32 off for matmul and cuDNN) and deterministic
  algorithms on any device and records the device and library versions in
  `batch_info.json` (`tests/test_v6_build_batch.py`).
- **Test-chain values.** The max-calls ceiling (`MAX_CALLS_PER_HOTKEY`, 768), the
  collection window at 32,000-token answers, and the plan's commit time for the minute-66
  cutoff are to be confirmed on a test chain.
- **Miner wiring.** Wired: the miner trains the pushed `train.py` in the background
  (`tee/train_v6.Background`), adopts the trained head 10 blocks before the first v6 plan's
  cutoff (after the last v5 epoch's collection; at once for a TD provisioned without a head) and commits `[head, propose:<entry>]`. To be
  confirmed on a test chain: the whole path through a real `trainer` service and the public
  store's dataset layout.
- **Release data.** The pilot values (with `N0`, `N_MIN` and `PILOT_LABELS_SHA256`),
  `data/v6/menu_v6_seed.json` and `data/v6/pilot_labels.json` are not set in this build.
  `scripts/v6/apply_pilot.py` writes them from the pilot's output in one step (refusing a
  mock pilot's output). `BATCH_SIGNERS` holds the owner's batch signing key.
- **Operators at launch.** No operator's vote counts on a comparison it is in, so with two
  or fewer coldkeys in the ring no item exists and nobody fills or takes the seat: launch
  needs at least three operator coldkeys serving TDs.
- **Owner decisions pending.** Whether the parts of a plan that depend on what each
  validator collected stay root-trusted (logged by the audit, not enforced), and whether
  the released rows stay public from the plan's commit (they are what every TD answers).

## The protocol schedule (built; off until a release compiles `FINNEY_SCHEDULE_FROM_BLOCK`)

### I1 — the protocol schedule is a fold over the root's pointer

A schedulable switch's block (`config.SCHEDULE_SWITCHES`, compiled `None`)
comes from a schedule the owner signs (docs/decisions/SIGNED_SCHEDULE.md).
What must be true:

1. **Every node folds the same sequence or stops.** The schedule in force for
   epoch E is a pure function of the root's pointer `sched:<serial>:<digest>`
   read pinned at every boundary from `SCHEDULE_FROM_BLOCK` through E, the
   bytes each pointer names, and compiled constants (`SCHEDULE_LEAD_EPOCHS`,
   the document format, the pinned signers). The digest covers the document
   **and its signature**, so a source can only serve or not serve; bytes that
   do not match are "not served", never a refusal. A node with no bytes for a
   named pointer stops its fold there (`ScheduleUnresolved`) and never folds
   past it on a guess. Validators and TDs run the same `ScheduleTracker`.
2. **Forward only.** A document is adopted only with a serial above the one
   in force; a replay of an older one stays refused for as long as it is
   named. An absent or unparseable pointer carries the schedule in force.
3. **History is frozen.** A document first seen at epoch e may set, move or
   remove only blocks at or after `(e + SCHEDULE_LEAD_EPOCHS) x
   blocks_per_epoch`, on both sides; "first seen" is the chain's, not the
   document's. So whether a switch applies to any epoch before
   `e + SCHEDULE_LEAD_EPOCHS` is the same under every later schedule, and a
   node may replay a past epoch on today's schedule. A fold through S decides
   every epoch through `S + SCHEDULE_LEAD_EPOCHS` (`certain_through`); a
   switch's consumer refuses an epoch past it.
4. **Compiled blocks win, loudly.** `config.switch_block` returns a compiled
   block when there is one; a schedule that contradicts it raises
   `ScheduleConflict` (the release check refuses such a release first). The
   fold never reads compiled blocks, so it is the same on every version.
5. **Trust is in the image.** The signature is checked in process against
   `signed_lists/allowed_signers` (pinned by `menu_rules.LIST_SIGNERS_SHA256`),
   under the lists' namespace; `kind` inside the signed bytes keeps a schedule
   and a list apart. Nothing fetched decides trust.

The root writes the pointer as the last field of its commitment
(`join_step.RootFields`): field 0 (the reveal pointer) and field 1 (the join
pointer) are where v0.8.1 readers look, unchanged.

Checks: `tests/test_protocol_schedule.py` (refusals: unsigned, wrong signer,
git-namespace key, tampered, draft, other chain, replayed and equal serial,
too soon, a passed or near block moved or removed; a validator and a TD,
restarting and missing the store, agree at every boundary; a fresh node folds
what a long-running one did), `check_determinism.py` stage
`protocol_schedule` (the fold in pieces with restarts, under `--perturb`),
`check_safety_invariants.check_protocol_schedule` (shipped schedules verify
and are named by their digest, no compose sets `FUGAL_SCHEDULE_FROM_BLOCK`,
compiled blocks agree with the newest shipped schedule), and the constants in
`consensus_v5.REGISTERED`.

## Mechanism 1 (inference; built, does nothing while the subnet runs one mechanism)

A subnet can run several incentive mechanisms, each with its own weights and
its own share of the subnet's emission; a miner keeps one UID for all of them.
The router is mechanism 0, and I1-I9 and everything above are about it.
Mechanism 1 will pay miners for serving inference. What is built is the
validator's side (`fugal_subnet/inference`,
`neurons/validator._inference_step`): once the subnet's mechanism count is
raised, every validator sets its mechanism-1 weights each epoch. Until the
activation block of a release (M5) the whole vector goes to the burn UID
(`inference.scoring.burn_everything`); v0.10.0 schedules payment at block
9,628,200. From it
the vector comes from the gateway's signed ledger ("Mechanism 1: the ledger
scorer", L1-L8), and then validators must agree on it: that agreement is what
L1-L8 and M5 hold. Whatever the scorer does, the second mechanism must not be
able to reach the first.

### M1 — mechanism 0 never imports mechanism 1, and no digest covers it

1. **No import.** Nothing under `fugal_subnet/` or `neurons/` imports
   `fugal_subnet.inference`, except `neurons/validator.py` inside
   `_inference_step`, when the step runs: importing the validator does not
   load the package, and a package that failed to import could not stop a
   validator starting. The package imports its own modules, `config` (its
   switch), `epoch_logger` (where the log goes), `tee.verify` (only
   `inference/approved.py`, for `parse_approved`: a relay entry has the
   router miner's entry format and one parser reads both), and for the ledger
   scorer `chain_reads` and `benchmarks.slicer` (L7 below), nothing else of
   the repository. The relay (`fugal_subnet/inference/relay`) is a separate
   program, what a mechanism-1 miner runs in its own TDX VM; it runs in no
   validator and no router miner, and it is held to a list of its own
   (`MECH1_RELAY_MAY_IMPORT`): its own modules, `tee.provision` (the sealed
   channel's primitives), `tee.dstack_client` (the guest agent socket) and,
   for mock mode's synthetic quote only, `tee.runtime` and `config`. The
   validator's side of the package and the relay import nothing of each
   other, and none of the modules the relay reads imports the package.
2. **No digest.** No mechanism-1 name is in a consensus digest. Its variables
   are classified in two lists neither `consensus_v4` nor `consensus_v5`
   hashes, and in no other: `OPERATIONAL_ENV_VARS_MECH1`
   (`FUGAL_INFERENCE_MECH1`, and the ledger scorer's `FUGAL_INFERENCE_SCORER`,
   `FUGAL_INFERENCE_LEDGER_URL` and `FUGAL_INFERENCE_LEDGER_KEYS`) and
   `CONSENSUS_ENV_INPUTS_MECH1`
   (`FUGAL_INFERENCE_TEE_MEASUREMENTS`, the relay's approved list, kept apart
   from the router miner's: `docs/APPROVED_ENTRY_ROTATION.md`, "Relay image
   list"; no validator or neuron reads it, it is parsed by
   `inference/approved.py` for the checks that keep the two lists apart, and the
   gateway holds the list it enforces in its own file; and another chain's
   `FUGAL_INFERENCE_LEDGER_ON_BLOCK` and `_OFF_BLOCK`, M5). A mechanism-1 variable in a list a mechanism-0 digest covers, in
   both lists, or in a third list fails the check. Its constants are
   classified `NOT_V4` name by name, so a constant added to the package fails
   `consensus_v4.problems()` until it is classified, and none is registered.
   A release that adds mechanism-1 code publishes the digests it published
   before.

Checks: `check_safety_invariants.check_mechanism_1_isolated` (the imports on
both sides, the registries and the lists), `tests/test_inference_mech1.py`
(`test_the_shape_check_catches`: the check fails on a planted import, on
either side, and between the relay and the validator's side;
`test_the_relay_has_an_import_list_of_its_own`;
`test_importing_the_validator_does_not_import_mechanism_1`;
`test_the_switch_is_in_no_digest_mechanism_0_publishes`;
`test_the_check_catches_a_misclassified_mechanism_1_variable`),
`tests/test_inference_approved.py` (the relay list is read on its own and no
digest names it), `tests/test_inference_relay_image.py` (what the relay loads
when it runs is that list and nothing heavy; the image copies only the relay
package, the package `__init__` files on its import path and that list, none
of the validator's side:
`test_the_images_copied_paths_are_within_the_relays_import_list`,
`test_the_relay_runs_from_exactly_the_files_the_image_copies`), and
`tests/test_consensus_v4_frozen.py` (the v4 section's bytes).

### M2 — a mechanism-1 failure never changes or delays mechanism 0's weights

1. **After the router, never inside it.** The step runs only when the
   router's epoch has ended. On the two paths where it completes (scored, and
   no valid proof) the step follows `save_state` and the router's weights,
   and nothing of the router's follows it. One exception (v0.12.5): with a v5
   exam spec pending, the loop waits for the next boundary after the router's
   weights, so the end-of-epoch step always fell past the weights deadline
   (live from e00026782). There the step runs once, after the router's
   weights and the root's joins and before that wait (`if mech1_early:`), and
   the end-of-epoch step is skipped (`if not mech1_early:`). It cannot delay
   the router: the step never starts where its budget could reach the next
   boundary, which the spec step waits for anyway. When the router's epoch fails, the
   step runs after the epoch's `try`, in the wait before the retry, and that
   wait is shortened by what the step took; once per epoch on that path, so
   an epoch that fails on every retry is not slowed by a mechanism-1
   submission each time. When an answer was "not yet" (`Outcome.retry`:
   pending, deferred, a failed submission, the rate limit), the loop's wait
   for the next epoch (`if epoch_index is None:`) asks again every 60 seconds
   (five blocks), its 30-second sleep shortened by what the step took, until
   the epoch is set or the step answers that it can no longer submit. Five
   call sites in all, and no other, and each hands the step the validator's
   protocol schedule the same way (`schedule=schedule_tracker`), so the
   scorer an ask selects (M5) does not depend on which path asked. Before
   the activation block the step burns once and is done (its answer is not
   "not yet"); from it on, a ledger not published yet is asked again.
2. **Why it runs after a failed epoch at all.** Mechanism 1's weights depend
   on nothing the router computes. Skipping the step whenever the router's
   epoch raised would let one fault stop both mechanisms, and a validator
   whose mechanism-1 weights go stale stops counting in that mechanism. A
   retry that succeeds reaches the step again and finds the weights on chain.
3. **It cannot raise.** `inference.epoch_step` returns an outcome for every
   failure (a chain read, the burn UID, the scorer, the submission, its own
   log), and `_inference_step` catches whatever is left, a package that does
   not import included.
4. **It touches nothing of mechanism 0's.** It reads mechanism 1's own
   `LastUpdate` (storage index `netuid + 4096`), submits through the weight
   extrinsics with `mechid=1`, and never calls `subtensor.set_weights` or
   `blocks_since_last_update`, which are mechanism 0's. The chain keeps
   `LastUpdate` and the weights rate limit per mechanism, so a mechanism-1
   submission does not rate-limit the router's.
5. **One attempt, by the router's deadline.** One submission per call, none
   after the block the router's own retries stop at (`_weights_deadline`),
   so a mechanism-1 submission is not started in the next epoch.
6. **One time budget, ending before the router's next epoch.** The whole
   step (chain reads, the UID table, the ledger's fetch, the submission's
   wait) runs in a worker thread and has `mech1.STEP_BUDGET_S` (90 s) in
   all; past it the call answers "pending" and returns. A step left running
   submits nothing once its budget is spent, and no second step starts while
   it runs. No step starts within `mech1.START_GUARD_BLOCKS` (8 blocks, 96 s
   at 12 s a block) of the epoch's deadline, so a step that takes its whole
   budget ends by the deadline, five blocks before the router's next
   boundary. A step asked again from the wait therefore cannot push the
   router's next epoch back: the wait is never longer than the 30 seconds it
   was, and the step it holds ends before the boundary that wait is for.

Known limit: a step left running past its budget still holds the chain
connection it shares with the router (the SDK's connection is not
interruptible from outside). It submits nothing late; what it can do is make
one chain read alongside the router's, as any slow read could before.

**The emergency switch.** `FUGAL_INFERENCE_MECH1=0` switches the step off: it
then submits nothing, and the last mechanism-1 vector this validator submitted
**stays in force on chain and keeps paying** what it paid. To stop mechanism 1
paying miners, leave the step on and set `FUGAL_INFERENCE_SCORER=burn`: each
epoch's vector is then the burn vector. It is the one emergency switch, and
it is honoured on every network, finney included: it can only reduce payouts,
so it is the one local mechanism-1 setting finney does not ignore (M5). A validator started with the step off
while its last submitted vector pays miners logs a warning saying so
(`neurons/validator._warn_if_mechanism_1_off_while_paying`, read from its own
`inference.jsonl`).

Checks: `check_safety_invariants.check_mechanism_1_isolated` (the four call
sites and what surrounds them, the wait's inside `if epoch_index is None:`
with its sleep shortened; no `set_weights` in the package) and
`tests/test_inference_mech1.py` (`test_the_hook_never_raises`,
`test_the_hook_survives_a_package_that_does_not_import`,
`test_a_failed_chain_read_never_raises_and_never_submits`,
`test_a_report_that_cannot_be_written_or_logged_is_not_raised`,
`test_mechanism_0_is_never_read_or_written`,
`test_it_reads_mechanism_1s_last_update_not_the_routers`,
`test_nothing_is_submitted_after_the_epochs_deadline`,
`test_a_failed_router_epoch_steps_mechanism_1_once_per_epoch`,
`test_the_step_inside_the_epochs_try_is_caught`,
`test_only_a_not_yet_outcome_is_asked_again`,
`test_a_pending_epoch_is_asked_again_from_the_wait_until_it_is_set`,
`test_the_interval_between_asks_from_the_wait`,
`test_asked_again_after_the_cutoff_it_burns_exactly_once`,
`test_no_step_starts_too_close_to_the_epochs_end_to_finish_inside_its_budget`,
`test_a_chain_read_that_hangs_gives_up_inside_the_budget`,
`test_the_hook_returns_inside_the_budget_when_the_step_hangs`,
`test_switched_off_while_a_paying_vector_is_in_force_warns_at_start`,
the shape check's planted cases for the wait's call site), and
`tests/test_inference_scorer.py` (`test_a_fetch_that_hangs_gives_up_inside_the_budget`,
`test_asked_again_from_the_wait_a_late_ledger_burns_exactly_once`).

### M3 — a mechanism-1 failure pays no miner

The step submits one of two vectors: the scorer's, or all-burn. A scorer
that raises, or returns anything that is not a set of emission fractions (a
negative, NaN or infinite weight, something that is not a UID), burns the
epoch whole. A failure anywhere else (a chain read, an unreadable burn UID)
submits nothing; no partial or guessed vector exists. What a scorer leaves
unearned goes to the burn UID, never to the miners that did earn.

After a failed submission the last revealed mechanism-1 vector stays in force
on chain. Before the activation block that vector is all-burn too. From it, a
stale vector pays the previous ledger's shares for one more epoch; L6 says what
that means and why it is accepted.

Checks: `tests/test_inference_mech1.py` (`test_no_failure_pays_a_miner`,
`test_a_scorer_that_fails_or_misbehaves_burns_everything`,
`test_an_unresolvable_burn_uid_submits_nothing_and_does_not_raise`,
`test_what_is_not_earned_goes_to_the_burn_uid`,
`test_a_weight_that_is_not_a_share_of_emission_is_refused`).

### M4 — with one mechanism the step does nothing; with two, once an epoch

While the subnet's mechanism count is 1 the step makes one chain read (the
count) and stops: no other read, no burn UID resolved, no submission, no log
line. The same release runs before and after the count is raised. With two
or more, an epoch's mechanism-1 weights are submitted once however often the
epoch is retried or the process restarted: the record is the chain's own
`LastUpdate` for mechanism 1 at or after the epoch's boundary block, so there
is no local state to lose.

Checks: `tests/test_inference_mech1.py`
(`test_one_mechanism_sends_nothing_and_resolves_nothing`,
`test_a_retried_epoch_submits_once`, `test_the_next_epoch_submits_again`,
`test_the_storage_index_is_the_sdks`), and
`tests/test_v4_flip.py::test_mechanism_1_does_nothing_on_a_one_mechanism_subnet`
(the shipped loops on a one-mechanism chain read the count every epoch and
send and log nothing). On a real local chain:
`python scripts/dress_rehearsal.py --scenario inference_mech1` (Docker, not
part of "all"; `scripts/dress_rehearsal_inference.py`).

### M5 — the ledger scorer is on by block, from the release, never by a local setting on finney

Which scorer decides an epoch's mechanism-1 weights is
`activation.select(epoch, the release's data, the schedule's view)`:
burn-only before the activation block, the signed ledger (L1-L8 below) from
it, burn-only again from the deactivation block. Nobody coordinates a
switch-over: every validator on a release that carries the block changes
scorer at the same epoch, and needs no mechanism-1 variable to do it.

1. **A pure function of the block and shipped data.** The data is the
   release's (`activation.shipped`): finney's two blocks
   (`config.FINNEY_INFERENCE_LEDGER_ON_BLOCK`, `_OFF_BLOCK`), its store
   (`FINNEY_INFERENCE_LEDGER_URL`) and the ledger keys
   (`INFERENCE_LEDGER_KEYS`). The selection reads no chain, no network and
   nothing a node accumulates, so a validator that starts after the
   activation block answers exactly as one that ran through it. **v0.10.0
   schedules payment at block 9,628,200**, with finney's store and one
   ledger key; releases before it set no block, store or key.
2. **The signed schedule may set a block the release leaves None.** Once a
   release switches the protocol schedule on (I1 above), a schedule may name
   `inference_ledger_on` and `inference_ledger_off`. The fold that adopts it
   is mechanism 0's, unchanged: signed by a listed key, serial forward only
   (no replay), every block an epoch boundary set, moved or removed at least
   `SCHEDULE_LEAD_EPOCHS` ahead and never after it passed. Mechanism 1 only
   reads the view the validator's loop already holds (`ScheduleView.block`,
   `certain_through`); it registers nothing in `config.SCHEDULE_SWITCHES`
   (in the v5 digest) and changes no schedule code. A schedule carries
   blocks only, so the store and the keys come from the release alone. A
   compiled block takes precedence; a schedule that names it with another
   block makes the epoch burn on every node (`schedule_conflict`), and an
   epoch past the view's `certain_through` burns (`schedule_unresolved`).
   Setting the off block at or before the on block cancels an activation.
3. **No local setting enables it early on finney.** On finney, and on a
   chain whose genesis hash cannot be read, `FUGAL_INFERENCE_SCORER=ledger`,
   `FUGAL_INFERENCE_LEDGER_ON_BLOCK`, `_OFF_BLOCK`, `_URL` and `_KEYS` are
   ignored (logged once). The one local setting finney honours is
   `FUGAL_INFERENCE_SCORER=burn`, which forces burn-only and can only reduce
   payouts. Another chain (a rehearsal, a test network) configures all of it
   locally; a local value that is not one burns the epoch.
4. **Boundaries.** Every block is an epoch boundary under
   `slicer.blocks_per_epoch` (the one epoch function); one that is not burns
   the epoch, and the release check refuses it.
5. **Key windows.** Each ledger key carries the ledger epochs it signs for
   (`first_epoch`, optional `last_epoch`). A ledger whose signer is outside
   its window is refused (`key_outside_window`, all-burn), so the gateway's
   key is rotated at an epoch by shipping the next key ahead with a later
   `first_epoch` and closing the old one.
6. **Mixed versions.** A validator on a release without the block keeps
   burning; one on a release without this module keeps its own scorer, which
   burns by default. Until every validator runs the release, mechanism 1's
   weights differ between the two groups: the old ones' weight goes to the
   burn UID. Yuma consensus clips each miner's weight to what a stake
   majority gives it, so until validators holding a majority of stake run
   the release, mechanism 1 stays close to all-burn, and the validators on
   the minority side earn less of mechanism 1's validator dividends
   meanwhile. No one is paid who should not be. **Mechanism 0 is
   unaffected either way**: M1 holds, and no mechanism-0 score, reveal or
   digest reads anything of this (the v4 section stays v0.7.0's, the v5
   section is unchanged).

The first ledger an activation pays is the one of the epoch before the
activation epoch (the validator's epoch E scores the ledger of E - 1, L7).

Checks: `tests/test_inference_activation.py`
(`test_the_shipped_state_is_off`,
`test_burn_before_the_block_the_ledger_from_it_and_burn_from_the_off_block`,
`test_the_answer_reads_nothing_a_node_accumulates`,
`test_the_answer_with_a_schedule_is_the_same_for_a_node_that_starts_late`,
`test_on_finney_no_local_setting_turns_it_on_moves_it_or_repoints_it`,
`test_the_operator_override_only_turns_it_off`,
`test_an_activation_block_must_be_an_epoch_boundary`,
`test_rotation_at_an_epoch`,
`test_a_ledger_signed_outside_its_keys_window_is_refused`,
`test_a_forged_schedule_entry_changes_nothing`,
`test_a_replayed_schedule_entry_changes_nothing`,
`test_a_schedule_cannot_set_a_block_inside_its_lead_or_off_a_boundary`,
`test_a_schedule_that_contradicts_the_release_burns_and_one_that_agrees_does_not`,
`test_an_epoch_the_schedule_does_not_decide_burns`,
`test_activation_is_in_no_digest_and_mechanism_0_does_not_read_it`,
`test_the_release_check_catches`), the attack suite's switch cases (below),
`check_safety_invariants.check_mechanism_1_activation` (the compiled data:
boundaries, an activation with a store and a covering key, no shipped
schedule that contradicts it) and `tests/test_consensus_v4_frozen.py`.

### Mechanism 1: the ledger scorer (from the release's activation block, 9,628,200 in v0.10.0; M5)

The second scorer for mechanism 1 (`fugal_subnet/inference/artifact.py`,
`pool.py`, `ledger_scorer.py`; selected in `mech1._step`). An owner-run
gateway publishes, per epoch, a signed ledger of the dollars each miner's
relay served. The validator turns it into weights:

```
denominator = max(pool_ndollars, total_earnings_ndollars)
w_i         = 65535 * earnings_i // denominator     (at least 1 if earnings_i > 0)
burn        = 65535 - sum(w_i)                      -> the burn UID
```

A miner is paid a dollar of emission for a dollar served while the pool
covers what was served, pro rata when it does not; what nobody earned burns.
v0.10.0 schedules payment at block 9,628,200 (M5): before it every epoch
runs `burn_everything`; from it the ledger scorer runs, with the store and
the one ledger signing key the release pins (`config.INFERENCE_LEDGER_KEYS`);
without a store or a key covering the epoch it burns everything too. M1 to M4
above hold
unchanged; L1 to L8 are what the ledger scorer adds. What is trusted: the
holder of the pinned key, for the dollar figures (a validator cannot see a
buyer's request). What is not: the store the files are read from, the
summary's own account of the chain, and the field's membership.

#### L1 — a ledger is believed for its signature and its bytes

The epoch's five files are read from `<store>/inference/v1/<epoch id>/`
under size caps and one time budget (`artifact.fetch`), then checked by a
pure function (`artifact.verify`), in this order: every file within its cap;
`_FINALIZED` names manifest.json's sha256; the ed25519 signature verifies
over manifest.json's exact bytes under a pinned key **before a byte of the
manifest is parsed**, and the manifest names that key; the manifest is for
this netuid, mechanism 1 and this epoch, and lists the two data files once
each with the sha256 and size the bytes have; then the summary and every
row.

The caps count the bytes as they came over the wire. The fetch asks for each
file as it is (`Accept-Encoding: identity`) and refuses a response that
declares a content encoding anyway (`encoded`, all-burn), before reading it: a
client that decodes on the fly hands each chunk over inflated, and a few
kilobytes of compressed body inflate far past any cap before a count after
the chunk sees them. A body that declares a length over its cap is refused
unread.

The published JSON Schemas are applied, and are not relied on: a JSON Schema
`integer` admits `1.0`. The module's own checks hold that every money and
count field is an `int` that is not a `bool`, is not negative and fits in 63
bits; that no object has a field the contract does not name, or one field
twice; that a hotkey is a canonical address of this chain (so one account
has one spelling, and two rows name one miner only if their strings are
equal); that the summary's row count and `total_earnings_ndollars` are the
rows'. The schema copies under `fugal_subnet/inference/schemas/` are pinned
by sha256 to the gateway's.

The pinned keys are compiled (`config.INFERENCE_LEDGER_KEYS`), each with
the ledger epochs it signs for (M5.5). On finney, and on a chain whose
genesis hash cannot be read, no environment variable adds one; elsewhere
`FUGAL_INFERENCE_LEDGER_KEYS` does, so a local chain's rehearsal can sign its
own ledger.

Checks: `tests/test_inference_scorer_artifact.py` (every rule above, each
with the artifact signed correctly so it is refused for its own rule;
`test_a_signature_by_an_unpinned_key_is_refused_before_anything_is_parsed`;
`test_a_compressed_response_is_refused_before_it_is_inflated`,
`test_any_declared_encoding_is_refused`, `test_the_cap_counts_the_bytes_on_the_wire`;
`test_the_shipped_schemas_are_the_pinned_ones`,
`test_the_gateways_copies_are_the_pinned_ones`;
`test_no_release_pins_a_production_key`,
`test_an_environment_key_counts_only_off_finney`) and
`tests/test_inference_scorer.py`
(`test_on_finney_an_environment_key_does_not_switch_the_scorer_on`).

#### L2 — one ledger has one byte form

The bytes are signed, so the same numbers in other bytes are not the same
ledger. A file whose bytes differ from what the manifest hashed is refused
(reordered rows, reordered keys, added whitespace, another line ending). A
rows file that was *signed* in another form is refused too: each row must be
the one canonical serialisation of itself (keys sorted, no whitespace, UTF-8
as it is), rows strictly ascending by (hotkey, product, provider), no blank
line. A perturbed ledger is never read through to the same vector. (The
contract fixes no byte form for the summary and the manifest beyond their
hash and signature, and none is imposed. A final newline after the last row
is accepted present or absent.)

Checks: `tests/test_inference_scorer.py`
(`test_a_perturbed_artifact_is_refused_not_tolerated`,
`test_a_perturbed_rows_file_is_refused_even_when_it_is_signed_again`) and
`tests/test_inference_scorer_artifact.py`
(`test_a_row_spelled_any_other_way_is_refused_even_signed`,
`test_rows_are_in_strict_order_and_none_repeats`,
`test_blank_lines_and_stray_newlines_are_refused`).

#### L3 — the pool is the validator's own, at the ledger's pinned block

The summary states five pool inputs and the block they were read at. The
validator reads the same five itself at that block (`pool.read_inputs`, each
read pinned, through `chain_reads.pinned` so a node that no longer keeps the
block asks the archive), requires the summary's to equal them, and requires
the two pool figures to be the formulas' (`pool.check`). One unit of
difference in any of the seven numbers burns the epoch.

```
pool_alpha_rao = emission_alpha_rao * miner_share_ppb // 10**9 * mech_split_u16 // 65535
pool_ndollars  = pool_alpha_rao * alpha_price_tao_ppb * tao_usd_micro // 10**15
```

| input | chain source (pallet `SubtensorModule`), at the pinned block |
|---|---|
| `emission_alpha_rao` | `SubnetAlphaOutEmission[netuid]` (alpha created for the subnet's participants per block, rao) × the blocks in one epoch (`slicer.blocks_per_epoch`) |
| `miner_share_ppb` | slot 4 (miner) of `SubnetEmissionWeights[netuid]`, in parts of 2^64 − 1, as parts per billion, rounded down |
| `mech_split_u16` | `MechanismEmissionSplit[netuid][1]` when a split of the right length is set; otherwise `65535 // MechanismCountCurrent[netuid]` |
| `alpha_price_tao_ppb` | rule `max_spot_moving/1`: the larger of the pool's spot price (the runtime call `SwapRuntimeApi.current_alpha_price(netuid)`, TAO per alpha × 10^9, rounded down by the chain) and the moving price (`SubnetMovingPrice[netuid]`, a 32-bit binary fraction, brought to the same unit rounded up) |
| `tao_usd_micro` | `TaoUsdPrice` as the runtime accepts it at that block (`accepted` raised 66 parts per million a block since `fed_at`, never above `feed`), in 10^-9 dollars, as microdollars rounded down; a feed more than 300 blocks old is no price and there is no pool |

A smaller pool pays miners a larger share, so the price worth moving is a
lower one, and the spot price of one block can be moved by a trade in that
block; the moving price cannot. The summary's `sources` map records both
prices and the rule's name as strings (`price_alpha_spot_ppb`,
`price_alpha_moving_ppb`, `price_alpha_rule`), and the validator requires
all three, and the chosen value, to be its own. The six rules a ledger's
writer and its readers share are listed at the top of `inference/pool.py`.

The ledger's blocks are held to its epoch: the pinned block is **exactly**
the first block of the epoch after the ledger's (its boundary block, the
block the gateway's finalizer reads at), so a publisher cannot choose the
block whose price suits it, and the block is recent enough that a node
without an archive still keeps it; the ledger was published at or after it
and not after the chain's current block; and the pinned block's hash is this
chain's (so a ledger made on another chain with the same subnet number is
refused).

**No read takes a storage default for the chain's value.** A node that no
longer keeps the pinned block can answer each item's storage default instead
of an error. A pool computed from defaults would differ from the ledger's
and burn the epoch on that validator while its peers pay. Every read the
pool and the UID table make refuses its item's default, asks the archive
endpoints, and otherwise fails, so the step waits ("pending") and burns only
from the cutoff, as for any read that fails:

| read | its default | why a real value is never that, here |
|---|---|---|
| `SubnetEmissionWeights` | empty | a live subnet always has the vector |
| `MechanismCountCurrent` | 1 | the subnet runs mechanism 1, so the count is at least 2 (a count that really was lower at the block fails everywhere and ends as no pool would: all-burn, at the cutoff) |
| `SubnetAlphaOutEmission` | 0 | a subnet with emission to pay creates alpha every block (a real zero has nothing to pay, and ends the same way) |
| `SubnetMovingPrice` | 0 | a traded pool's moving price is never 0 |
| `TaoUsdPrice` | absent, or zeros | a fed price has a non-zero price and feed block; a feed that is too old is a fact, and still no pool |
| spot price (runtime call) | 0 (empty reserves) | a traded pool never prices at 0 |
| UID table at the pinned block | empty | a subnet with miners to pay has UIDs |
| `MechanismEmissionSplit` | none set | none set is also a real state, so the value cannot tell: it is believed from a node that has answered every other read of the block itself, and asked of the archive (whose answer is believed) once the node has refused or failed one |

The UID table is the selective metagraph's one hotkey field
(`SubnetInfoRuntimeApi`, field `HOTKEYS_FIELD`), not a full metagraph sync.

Known limits, stated so they are not rediscovered:
- The pool is a rate, not a receipt. The chain adds the miners' slot of each
  block's alpha to a pending total and pays it out at the subnet's own tempo;
  the pool is that slot for one epoch's worth of blocks at the pinned block's
  values. It equals what the chain accumulates when the per-block emission,
  the emission weights and the split do not change inside the epoch, to
  within one rao a block of rounding.
- With no split set the chain gives each mechanism `budget // count`, which
  no u16 states exactly; `65535 // count` is below it by at most one part in
  65535. A subnet that wants the pool exact sets its split.
- The alpha price can be pushed UP for one block by a trade (the spot side
  of the maximum): the pool is then larger and more burns for that epoch.
  Nobody is paid more by it.
- A pool of zero (no emission, no price) makes the denominator the total
  earned: the whole vector goes to the earners.

Checks: `tests/test_inference_scorer_pool.py`
(`test_the_formulas_on_finneys_numbers`,
`test_every_input_is_read_at_the_pinned_block`,
`test_one_unit_off_in_any_figure_is_a_mismatch`,
`test_the_tao_usd_price_is_the_runtimes_accepted_price_at_the_block`,
`test_the_moving_price_is_brought_to_the_spot_prices_unit_rounding_up`,
`test_a_spot_price_pushed_down_in_the_pinned_block_does_not_shrink_the_pool`,
`test_the_summary_states_both_prices_and_the_rule_and_each_is_checked`,
`test_the_even_split_understates_the_chains_by_at_most_one_part_in_65535`,
`test_a_discarded_block_is_read_from_the_archive`,
`test_an_emission_vector_that_reads_empty_is_not_taken_for_zero`,
`test_a_storage_default_is_not_taken_for_the_chains_value`,
`test_a_storage_default_is_read_again_from_the_archive`,
`test_an_unset_split_is_believed_only_from_a_node_that_keeps_the_block`) and
`tests/test_inference_scorer.py` (`test_the_pool_must_be_the_validators_own`,
`test_the_pinned_block_is_this_chains`,
`test_the_ledgers_blocks_are_ones_its_epoch_can_have`,
`test_a_node_that_answers_defaults_is_pending_not_a_burn_its_peers_do_not_make`,
`test_the_uid_table_is_read_from_the_lightest_metagraph`), and
`tests/test_inference_example_epoch.py::test_the_examples_blocks_are_ones_its_epoch_can_have`
(the example's pinned block 9612360 is (26700 + 1) × 360; one block either
side is refused).

#### L4 — the scorer is a pure function of the artifact's bytes and the pinned reads, in integers

`ledger_scorer.score_files(files, keys, reads, ...)` takes the five byte
strings, the pinned keys and the validator's reads (`Reads`: the pinned
block's hash, its own pool inputs, the hotkey of each UID at the pinned
block and now, the current block) and returns the vector. It is handed no
chain and no store, so two validators with the same bytes and the same reads
submit the same vector. Every figure on the path is a Python integer: no
float, no true division, no rounding call (`weights`). The vector is positive
integers that sum to exactly 65535. Every UID that earned gets at least 1;
when those floors push the total past 65535 the excess is taken one part at
a time from the largest weight (of equal weights, the one that earned least,
then the highest UID), so no miner ends below one that earned less.

Checks: `tests/test_inference_scorer.py`
(`test_the_scorer_is_a_pure_function_of_the_bytes_and_the_reads`,
`test_the_vector_is_positive_integers_summing_to_exactly_65535` and its
neighbours, property tests over random earnings;
`test_no_float_is_used_on_the_scoring_path`;
`test_reclaiming_never_puts_a_miner_below_one_that_earned_less`).

#### L5 — a hotkey is paid only for a UID it held then and holds now

A hotkey is paid if it holds a UID at the ledger's pinned block and the same
UID in the metagraph read at the step. A hotkey with no UID then, or whose
UID has since gone to another hotkey, gets nothing, and its dollars stay in
the denominator: its share burns, and is not spread over the others. Weights
are set by UID, so the second read is what keeps a UID's new holder from
being paid for the old one's work.

Known limit: between that read and the weights taking effect (longer under
commit-reveal) a UID can still change hands. The exposure is one epoch's
share of one UID, until the next step.

Checks: `tests/test_inference_scorer.py`
(`test_a_hotkey_is_paid_only_if_it_holds_the_same_uid_then_and_now`,
`test_a_uid_that_changed_hands_is_not_paid_and_the_rest_do_not_move`,
`test_an_unregistered_hotkeys_dollars_stay_in_the_denominator`).

#### L6 — a failure pays no miner, and a late ledger burns

(From the receipts block, v0.17.0, a ledger published after its epoch's
cutoff is paid in the next epoch instead: L10.)

`ledger_scorer.decide` never raises and answers one of three things:

| answer | when | what is submitted |
|---|---|---|
| a vector | the ledger verified, matched the chain and scored | the ledger's vector |
| a vector | a bad signature, hash, schema, row, block or pool; no store URL or pinned key; no pool on chain; anything unforeseen | all-burn, at once |
| pending | the ledger is not published, or the store or a chain read failed just now | nothing; from the cutoff on, all-burn |
| deferred | miners earned and none of them holds a UID (more likely a read gone wrong than a field that left) | nothing; from the cutoff on, all-burn |

The cutoff is 30 blocks before the epoch's weights deadline
(`CUTOFF_BLOCKS`). From it on, "not yet" becomes all-burn, so a ledger that
never arrives does not leave last epoch's vector paying.

**What a stale vector means.** The step is called when the router's epoch
has ended, and, while its answer is "not yet", again from the loop's wait
every five blocks until it has submitted (M2.1), so the cutoff is reached by
an ask and a ledger that never arrives burns, once. Each call makes one
submission attempt (M2.5), and the step's own record (mechanism 1's
`LastUpdate`) makes every later ask in the epoch a no-op. If the validator
is down, or the router's epoch fails on every retry (that path steps
mechanism 1 once), or every ask before the deadline's guard fails, nothing
is submitted that epoch and that validator's last revealed mechanism-1
vector stays in force: it pays the previous ledger's shares for one more
epoch. That is the rule, chosen over
the alternative of committing a provisional all-burn first and the ledger's
vector after it: two submissions an epoch do not fit the chain's weights
rate limit and commit-reveal's delay, and would end the one-submission
record M4 rests on. The exposure is bounded from the scorer's side: every
vector it ever submits is one epoch's ledger or all-burn, so a stale vector
is always a vector that was earned one epoch earlier, and the first later
epoch in which the step runs replaces it.

Checks: `tests/test_inference_scorer.py`
(`test_the_step_never_raises_and_no_failure_pays_a_miner`, which also flips
random bits in every file; `test_not_published_is_pending_until_the_cutoff_and_all_burn_from_it`;
`test_a_chain_read_that_fails_is_pending_then_burn_and_never_a_payment`;
`test_no_earner_in_the_metagraph_is_deferred_then_burn`;
`test_a_refused_artifact_burns_at_once_not_at_the_cutoff`;
`test_without_a_store_or_a_key_the_ledger_scorer_burns`;
`test_pending_submits_nothing_and_the_next_call_asks_again`;
`test_asked_again_from_the_wait_a_late_ledger_burns_exactly_once`;
`test_a_ledger_scorer_that_breaks_burns_in_integers`).

#### L7 — the ledger's epoch comes from the one source of epoch ids

In the validator's epoch E the ledger scored is the one of epoch E − 1
(`LEDGER_EPOCH_LAG`): the last epoch that has ended. Its id is
`slicer.epoch_id_for_block(E − 1)` and the blocks in an epoch are
`slicer.blocks_per_epoch(config.EPOCH_INTERVAL)`; the package formats no
epoch id of its own (constraint 8 in AGENTS.md), and an epoch whose boundary
block is not its index times that length burns. The manifest, the summary
and every row must carry that id and index; another epoch's artifact, validly
signed, is refused for its epoch and again for its blocks (L3).

For this the package imports two modules beyond those M1.1 lists:
`fugal_subnet.chain_reads` (pinned reads with the archive fallback) and
`fugal_subnet.benchmarks.slicer` (epoch ids and geometry). Neither is a
score, a proof or a reveal of the router's, and both are named in
`check_safety_invariants.MECH1_MAY_IMPORT`.

Checks: `tests/test_inference_scorer.py`
(`test_the_ledger_scored_is_the_epoch_before_the_validators`,
`test_an_epoch_whose_geometry_is_not_the_one_sources_burns`,
`test_the_epoch_id_has_one_source`,
`test_the_ledger_scorer_keeps_mechanism_1_outside_mechanism_0`,
`test_every_ledger_constant_is_classified_and_in_no_digest`).

#### L8 — the integers computed are the integers submitted

The SDK's weight functions take fractions: they cast to float32, scale the
largest weight to 65535, round, and drop what rounds to zero. The ledger's
vector does not pass through them. `mech1.submit_u16` builds the same two
calls (`set_mechanism_weights`, or the timelocked commit of the same vector)
from the integers themselves; `burn_everything` keeps the float path, where
the one weight is 1.0.

Known limit: under Yuma consensus the chain itself rescales a submitted row
so its largest weight is 65535 before storing it, and normalises the row
when the epoch runs. The stored row is therefore proportional to the
submitted integers (to one part in 65535 of the largest), not equal to them.

Checks: `tests/test_inference_scorer.py`
(`test_a_direct_set_hands_the_chain_exactly_the_integers`,
`test_a_timelocked_commit_seals_exactly_the_integers`,
`test_the_sdks_float_path_would_not_have_sent_these_integers`,
`test_selected_the_ledgers_integers_are_what_is_submitted`,
`test_the_sdk_still_has_what_the_integer_path_calls`).

#### L9 — from the receipts block, only receipt-backed dollars are paid (v0.17.0)

From `FINNEY_INFERENCE_RECEIPTS_ON_BLOCK` (an epoch boundary compiled in a
release; None until one sets it; another chain:
`FUGAL_INFERENCE_RECEIPTS_ON_BLOCK`), `activation.Selection.receipts` is set
and the ledger step (`ledger_scorer._receipts_step`) also reads the epoch's
receipt bundle (`inference/receipts.py`): four more files in the ledger's
directory, signed by the ledger's own key, that list one leaf per request
with the receipt the miner's relay signed for it (relay 2.0), the relay
attestation documents that bind each relay key to its hotkey, and one
RFC 6962 Merkle root per miner. The v1 files and their rules are unchanged.

1. **A bundle is believed whole or not at all.** Its manifest is signed by
   the key that signed the v1 manifest and names that manifest's sha256;
   both files' sizes and hashes, the canonical form and order of every line,
   every Merkle root and every per-miner count and sum must hold. A bundle
   that fails any of them, or is absent, backs no dollar.
2. **A leaf backs its dollars only if its receipt holds.** The receipt is
   the relay's canonical JSON (`fugal.inference.receipt/2`, relay major 2),
   signed under the domain `fugal-inference-receipt/2\n` by the TD key it
   names; it is for the leaf's hotkey, request id, provider and the ledger's
   epoch, for a 200 reply, with cache counts inside the input count; and the
   (hotkey, TD key) pair's attestation verified (`inference/attested.py`:
   report_data binds the hotkey and the key, Intel DCAP, the GCP TPM half,
   not DEBUG, an approved relay image, M5's relay list below). One bad leaf
   backs nothing; the others stand.
3. **The formula is unchanged.** Per row, `backed = min(row earnings, the
   row's valid leaves)`; per hotkey the sum. The weights are L4's formula
   with `backed` in place of the rows' earnings and the v1 summary's
   denominator, so unbacked dollars burn. **When every receipt is valid the
   vector equals the v1 vector**, so validators on an earlier release and on
   this one agree whenever the gateway is honest and complete.
4. **Not yet is not never.** A bundle that cannot be read, or a relay whose
   DCAP collateral cannot be fetched, is "pending" until the cutoff (L6);
   past it, it backs nothing. A validator with no DCAP library or no PCCS
   URL can verify no relay; it logs that as an error every epoch once a
   receipts block is compiled (`attested.readiness`). Verdicts are cached for
   one ledger epoch. A quote is judged against the collateral current when it
   is checked, so an Intel TCB recovery between two validators' checks can
   split them for that epoch; that residual is accepted, as for router proofs.
5. **The relay approved list is compiled.** On finney it is every pinned GCP
   base (`validator_setup.PINNED_BASE_MEASUREMENTS`, both firmware
   generations) paired with every committed `deploy/relay/app-compose.frozen-*`
   compose that `attested.RELAY_COMPOSE_VERSIONS` states is relay major 2, and
   nothing else: `FUGAL_INFERENCE_TEE_MEASUREMENTS` is ignored there, so every
   validator on a release holds the same list. (Another chain may add it.) The
   release check refuses a committed relay compose the table does not list, and
   a receipts block with no major-2 finney compose. The firmware grace: an unpinned base is accepted when RTMR1 and
   RTMR2 equal the pinned dstack image's (`attested.PINNED_IMAGE_RTMRS`),
   the compose is approved and a Google vTPM quote bound to the TDX quote
   verified; the validator logs it so the next release pins the base.
6. **What a receipt does not prove.** A receipt proves that the miner's relay
   served that request with those token counts. It does not bound the dollars
   the leaf assigns to it: `earnings_ndollars` is the gateway's price for the
   request, and the gateway signs the ledger. Receipts therefore stop a ledger
   paying a miner for requests its relay never served (and cap each row at
   what its receipted requests were billed), but not a gateway that overprices
   a request that did happen. Bounding each leaf by its tokens times a pinned
   price ceiling was considered and left out of v0.17.0: the ceiling would be
   another consensus table to keep in step with every provider's prices.

#### L10 — from the receipts block, a late ledger is paid once, in the next epoch

A ledger of epoch E whose manifest's `published_at_block` is after the
cutoff of validator epoch E+1 (`ledger_scorer.late_cutoff`:
`(E+2) * blocks_per_epoch - 35`) is not scored in E+1 (even if it is read
there) and is scored in E+2, beside ledger E+1. Each ledger is capped by its
own pool, `c = backed * pool // max(pool, total)`, and the vector is
`sum(c)` by UID over `max(pool of the newest ledger scored, sum of all c)`.
A ledger is scored on time or late, never both and never later. With one
ledger and no late one the formula is L4's exactly. A store that cannot be
read for the late ledger is "pending" until the cutoff, like the epoch's own.
A late ledger is left out when its on-time epoch (E+1) was before the
receipts block (a validator on an earlier release never pays it late), and
when the newer ledger's `carried_from` already names it. One residual: a
validator on an earlier release that starts its step after the cutoff of
E+1 and finds ledger E published scores it in E+1, as it always did.

#### L11 — stores and the ledger key rotation (v0.17.0)

The release ships an ordered store list (`FINNEY_INFERENCE_LEDGER_URL_PRIMARY`,
then `FINNEY_INFERENCE_LEDGER_URL`); the first store whose ledger verifies is
used, a refusal everywhere burns, and a ledger is still believed only for its
signature (L1). The next ledger key is pinned in
`INFERENCE_LEDGER_KEY_ROTATION`; with a public key set it signs from its
`first_epoch` and the retired key's window closes at `first_epoch + 1` (one
epoch of overlap). A rotation whose public key is None is a placeholder and
changes nothing.

Checks: `tests/test_inference_receipts.py` (every receipt valid gives the v1
vector; each bad-leaf, tampered-bundle, absent-bundle and unverifiable case;
the outage window's on-time, late and late-alone cases; the store fallback;
the receipts block, the rotation windows; the relay attestation binding, the
approved list and the firmware grace).

#### The mechanism-1 attack suite

`python -m fugal_subnet.inference.attacks` (inside the package, so M1.1's
"nothing else imports it" needs no exception) runs the shipped step on a
constructed chain against hostile ledgers, a hostile store and a field that
moves: a forged or altered manifest, another epoch's artifact or rows, a
wrong netuid or mechanism, money that is a float, a bool, a string, negative
or enormous, duplicate rows and duplicate fields, rows out of order or in
another byte form, unknown fields, oversize files and rows, a total that is
understated or above the pool, a pool that is not the chain's, a spot price
pushed down in the pinned block, a pinned block that suits (inside the epoch, one block early,
one block late), a UID that changed hands, an unregistered earner, one
miner listed twice under another spelling, dust earners, a store that
withholds or is slow or answers a compressed bomb, an empty field, a stale
price; and the switch (M5): a
local setting that tries to turn the scorer on, move its block or add a key
on finney, the burn-only override after activation, an activation block that
is not a boundary, a key used before or after its window, a schedule that
contradicts the release or does not decide the epoch yet, a ledger after
deactivation. (A forged or replayed schedule document is refused by the
schedule's own fold; `tests/test_inference_activation.py` runs that fold on
signed documents, since the package may not import it.) Each case names what it
would gain; BLOCKED means nothing is paid on it, SURVIVED that it is scored
and the gain did not happen, BROKEN that a miner is paid what it should not
be. `tests/test_inference_scorer_attacks.py` holds every case and shows the
load-bearing ones break when their rule is removed.

#### The writer's own bytes

Every check above runs on artifacts this repository builds for itself.
`tests/fixtures/inference_example_epoch/` holds one epoch's five files as the
gateway's finalizer wrote them (a constructed epoch, signed with a test key
no release pins), and `tests/test_inference_example_epoch.py` puts those
bytes through `artifact.verify` and `ledger_scorer.score`: the key id, the
epoch id, the byte forms (newlines, base64), both hashes and sizes, the
canonical rows and their order, the total, the pool figures recomputed from
the summary's own inputs, the price as the larger of the two in `sources`,
and a vector that sums to 65535 with the unearned part burned. Its chain is
a made-up one, so that test stubs the chain-equality step (the pinned block's
hash and the pool inputs are taken from the summary) and holds L3 only as
arithmetic; the chain reads are held by `tests/test_inference_scorer_pool.py`.
A failure there is a difference between the two sides of the contract, and
the fixture is not what is edited.

### The subnet pause (v0.10.1, owner decision 2026-11-30)

`config.SUBNET_PAUSED` is a pinned constant, not an env variable. While it is
True a validator on the release never runs an epoch: `neurons/validator._run_paused`
sets 100% of mechanism 0 to the burn UID once an epoch (mechanism 1 pays
nobody while the chain runs one mechanism; keep the count at 1 while paused),
and nothing is collected, scored, revealed or digested. Every validator on
the release sets the same vector, so they agree. Miner incentive reaches zero once
validators holding more than half the stake (kappa) are paused. The burn
UID is read at the current block, because a pruning node may no longer serve the
boundary. The release that resumes the subnet sets it to False. Checked by
`tests/test_subnet_pause.py`.

### Validator version note (v0.12.2): operational, and never read as anything consensus reads

From v0.12.2 a non-root validator writes `fugal-validator:<X.Y.Z>;auto=<0|1>`
as its commitment at startup (`fugal_subnet/validator_note.py`,
`neurons/validator._publish_version_note`): one field, at most one write per
start, only when it differs from what the chain holds, never raising. Nothing
scored, revealed, proved or digested reads it, and it adds no constant or
variable to either consensus section (its module's names are lowercase and
it reads no `FUGAL_` variable; the v4 and v5 digests are unchanged).

The property: **a validator's note is never read as a head, a proposal, a
join, a reveal pointer, a menu or schedule pointer.** It holds by shape and by
who writes it:

- Head binding (`validator._check_response`) needs `commitments.is_head_hash`
  (64 lowercase hex) on both sides; the copy rule's boundary snapshot keeps
  only such commitments (`copy_rule.valid_commitments`), and v5's raw commit
  blocks come only from bound proofs.
- Every reader of the root's commitment (followers, `menu_publish`,
  `memo_sync.ChainSet`, `v5_node.published_spec_reader`, `join_step`,
  the miner) parses it with `reveal_sync.parse_commitment`
  (`reveal:<epoch id>:<sha256>[:<menu>]`), and reads only the root's
  hotkeys; the root and every hotkey this release names as a root never
  write a note, and neither does a validator that publishes its own reveals.
- A proposal (`proposal:<sha256>`), a join (`join:<epoch id>[:<sha256>]`) and
  a schedule pointer (`sched:<serial>:<digest>`) are read from a field after
  the first; the note is one field and none of those shapes.
- A commitment that holds anything but an older note is never overwritten.

Checked by `tests/test_validator_note.py`, which feeds notes through each
reader (`test_a_proof_naming_a_note_as_its_head_is_rejected`,
`test_the_copy_rule_snapshot_drops_a_note`,
`test_a_note_is_never_a_reveal_or_menu_pointer`,
`test_a_note_is_never_a_proposal_join_or_schedule_pointer`,
`test_the_pinned_readers_read_a_note_as_no_commitment`,
`test_the_join_read_admits_no_proposal_from_a_note`).
