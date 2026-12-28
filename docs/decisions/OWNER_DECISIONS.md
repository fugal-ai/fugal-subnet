# Owner decisions (the register)

Every decision the subnet owner has made about how Fugal works, in plain
English, with its date and the reason. **A locked decision is not changed,
weakened or dropped by a contributor, a reviewer or an AI session.** If a
change would touch one, stop and ask the owner first. Changing one takes, in
the same pull request: the row here, the machine-readable line below (when
it names a constant), the register's pin in
`scripts/check_safety_invariants.py` (`OWNER_DECISIONS_SHA256`, with a dated
history line), and the owner's approval.

Why this exists: work on the subnet is done across many sessions, and decided
behaviour was being changed or lost without the owner knowing. Example: v4
could use a holder's update about 144 minutes after a new model launched;
when v5 was designed that path was not carried over, and nobody said so.

The design records beside this file (`docs/decisions/`) explain *why* at
length; the rules as enforced are in `docs/INVARIANTS.md`. This file is the
short list of what the owner has decided.

## Constants CI holds to these decisions

`check_owner_decisions` (scripts/check_safety_invariants.py) reads the block
below and fails the build unless every constant has exactly the value given.
Each line is `module.NAME = value` with a Python literal value. A line that
starts with `PENDING` names a constant a release in progress will add; it is
checked for form only, and becomes a normal line when the constant lands.

```locked-constants
# The v5 seat and pay (decided 2026-11-24, ARENA_V5.md)
fugal_subnet.config.FINNEY_V5_ACTIVATION_BLOCK = 9585720
fugal_subnet.config.TAKE_MARGIN_V5 = "1/4"
fugal_subnet.config.UPGRADE_MARGIN_V5 = "-1/4"
fugal_subnet.config.N_MIN_V5 = 2000
fugal_subnet.config.WINDOW_EPOCHS_V5 = 48
fugal_subnet.config.EXAM_VOTES_V5 = 3
fugal_subnet.config.MINER_PAID_FRACTION_V5 = "1/2"
fugal_subnet.config.PAYOUT_SEAT_SHARES = (0.85, 0.1, 0.05)
# v0.8.1: raw commitment blocks from this block
fugal_subnet.config.FINNEY_V5_COMMIT_FIX_BLOCK = 9587520
# Mechanism 1 (inference) pays from this block (v0.10.0)
fugal_subnet.config.FINNEY_INFERENCE_LEDGER_ON_BLOCK = 9628200
# Protocol v5.1 (decided 2026-11-29; the release in progress adds these)
PENDING fugal_subnet.config.N_MIN_V5_1 = 1000
PENDING fugal_subnet.benchmarks.arena_sets.CAP_TOTAL_V5_1 = 150000
PENDING fugal_subnet.config.FINNEY_V5_1_BLOCK = 0
# Protocol v5.2 (decided 2026-12-04, v0.13.0): the bar, its warm-up, same-picks files
fugal_subnet.v5_epoch.BAR_SWITCH_Z2 = 4
fugal_subnet.v5_epoch.BAR_READY_MAX_EPOCHS_V5_2 = 16
fugal_subnet.v5_epoch.IDENTICAL_MIN_QUESTIONS_V5_2 = 200
# The join gate's answered share (95%) and the menu limit (64), kept by the 2026-12-04 decisions
fugal_subnet.menu_state.PROPOSAL_MIN_ANSWERED_BP = 9500
fugal_subnet.menu_state.MENU_CAP = 64
# Protocol v5.5 (decided 2026-12-13, v0.16.0): RouterArena's answer limit and the wider exam
fugal_subnet.config.ANSWER_BUDGET_V5_5 = 2048
fugal_subnet.config.EXAM_CALLS_PER_HOTKEY_V5_5 = 640
fugal_subnet.config.ROUTING_BACKBONE_V2_AT_V5_5 = False
PENDING fugal_subnet.config.FINNEY_V5_5_BLOCK = 0
# Protocol v6 (decided 2026-12-19 .. 2026-12-27, DESIGN-v6 D1-D34): one vote a cell, the
# 32,000-token answer cap, the 80,000-token prompt cap, menu cap 24, B* over 40 epochs, pay
# 85/10/5 of the whole miner emission, the take margin, v5's price ceiling, the allowlist alias
fugal_subnet.v6.constants.VOTES = 1
fugal_subnet.v6.constants.ANSWER_CAP = 32000
fugal_subnet.v6.constants.PROMPT_MAX_TOKENS = 80000
fugal_subnet.v6.constants.MENU_CAP = 24
fugal_subnet.v6.constants.BSTAR_WINDOW_EPOCHS = 40
fugal_subnet.v6.constants.SEAT_SHARES = (85, 10, 5)
fugal_subnet.v6.constants.TAKE_MARGIN_UNITS = 100000
fugal_subnet.v6.constants.PAY_FLOOR_UNITS = 200000
fugal_subnet.v6.constants.MAX_PRICE_IN_PICO = 25000000
fugal_subnet.v6.constants.MAX_PRICE_OUT_PICO = 100000000
fugal_subnet.v6.constants.LAB_ALIASES = (("meta-llama", "meta"),)
```

## The goal

| Date | Decision | Why | Status |
|---|---|---|---|
| 2026-11-24 | The product is a router that gives the best answers for the lowest price, as RouterArena measures it. Miners are paid on RouterArena's own formula, on their routers' real picks. | v4 paid prediction odds and valued a correct answer about 33x more than RouterArena does; odds did not track routing value. | locked; superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-11-29 | **Speed is the goal:** the best router, as fast as possible after a new model is released. Who builds it does not matter. Target: about 144 minutes from a model's launch to the product using the holder's updated router (about 216 worst case). | The product should use a new model as soon as it helps. | locked |

## The v5 exam and score

| Date | Decision | Why | Status |
|---|---|---|---|
| 2026-11-24 | The exam is built from the same public datasets RouterArena samples, in its mix, with RouterArena's own questions excluded. | Measure what RouterArena measures without training on its test. | locked; superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-11-24 | **No private held-out question set.** Every input stays public and auditable. | The owner runs the root validator; a private set would invite accusations of self-mining. | locked; superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-11-24 | Each exam cell is labelled by 3 miners of distinct coldkeys (`EXAM_VOTES_V5 = 3`), and neither compared operator's votes judge their comparison. | No operator can help its own router or hurt a rival's by re-running calls. | locked; superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-11-25 | The Ethics_justice answer key is corrected (label 1 = reasonable), not dropped, and the fix ships even if RouterArena never changes its copy. We never keep a wrong key to match a leaderboard. | Grading must be right; the leaderboard cost is at most about 0.5 point. | locked (v5.1) |
| 2026-11-25 | Re-run noise (about 6% of questions flip on a re-run) needs no rule of its own: the seat already demands a confidence-bound win over the best single model. | The bound handles noise. | locked; part superseded 2026-12-04 (below) |
| 2026-11-29 | **Cost = menu price x attested tokens.** A vote's cost is the menu's standard per-token price (OpenRouter's list price, as the menu publishes it) times the tokens the sealed hardware attests, not the bill a miner's account reports. | A billed cost depends on account settings (a $0 bill was seen) and on which referee was drawn. | locked (v5.1); part superseded 2026-12-04 (below) |
| 2026-11-29 | Referees stay random (keyed by the boundary block hash), 3 per cell; a referee is used on a cell its own router picked only when no other referee is free. A cell counts as a wrong answer at zero cost only when **every** usable referee failed. | Grades nobody can tilt, with no extra cost. | locked (v5.1); part superseded 2026-12-04 (below); superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-11-29 | The exam is sized by people (distinct coldkeys), so every cell gets its 3 referees. The plausibility check gets a noise floor, and a flag drops only the votes that disagree, not a referee's whole epoch. | Matthew's review: extra hotkeys left cells short; honest referees were flagged by noise. | locked (v5.1) |
| 2026-11-29 | The question pool grows (about 95,000 questions, `CAP_TOTAL_V5_1`), same sources, RouterArena's items still excluded. Questions are not recycled. | Each exam uses unseen questions; a reused question tests memory, not routing. | locked (v5.1) |
| 2026-12-01 | **Exam items are remixed after commitment.** From the v5.1 block, each multiple-choice exam item's options are shuffled (its answer key remapped) with randomness that exists only after the routers it judges were committed. Rewording and new question sources come later. | Routers are scored on variants nobody could prepare for, so the seat rewards routing that generalises. | locked (v5.1); part superseded 2026-12-04 (below) |
| 2026-12-01 | **Exam embeddings are computed live each epoch.** The root validator computes and publishes them; every other validator recomputes them, checks they match within a tolerance, and uses the root's bytes. A validator that cannot verify them does not score that epoch. | Remixed items are new text each epoch; identical bytes on every validator keep consensus exact across CPU types. | locked (v5.1); superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-12-01 | **Task profiles.** The exam's question source, remix, grader, answer budget and call deadline are settings of a swappable task profile; today's values are unchanged (each model's own answer limit, 600 s). There is no global answer cap. | Composability: new task types (e.g. agentic) bring their own settings. | locked (v5.1); part superseded 2026-12-13 (below) |
| 2026-12-01 | **Honest cost for long calls.** A call that times out or runs away counts in the menu's cost means at a realistic cost, not at $0. | A model that sometimes rambles must show its real price to routers. | locked (v5.1) |
| 2026-12-01 | **Dense coverage.** Coverage calls are laid out so every menu model answers the same few questions each epoch, and all grades are published; the per-miner call budget is unchanged. New models keep extra coverage for their join gates. | Complete, comparable training data for every miner at the same cost. | locked (v0.12.0) |
| 2026-12-01 | **Router head format 2 (optional hidden layer).** From the v0.12.0 block a head may carry one hidden layer (≤64 units), evaluated exactly on every validator; linear heads stay valid and the exam decides. No trial: from 2026-12-02 a format-2 head competes for the seat from the block (`HEAD_V2_TRIAL_EPOCHS` = 0). | On held-out pool questions a capped hidden-layer head beat a capped linear one by +4.0 [+2.0, +6.0]; on 771 unseen RouterArena questions it tied it. The trial was dropped once format 2 was verified across CPUs, against fugal-core and in both rehearsals; every current head is refused at the switch, so a trial would only tilt the restart toward linear heads. | locked (v0.12.0) |
| 2026-12-01 | **Row-norm caps on every head** (linear rows ≤ 10, hidden-layer rows ≤ 3), checked exactly; an over-cap head is refused. | A cap limits how finely a head can tell near-identical questions apart: a worst-case memoriser's edge fell from about +12 to +1.5 points, and honest heads did not lose (they gained on the pool). | locked (v0.12.0) |
| 2026-12-01 | Rejected: **per-question token prediction in the pick.** Picks keep each entry's pick cost (LIVE_MENU_V4 §11.2 stands). | Re-tested: +1.10 on pool questions against the live pick table, but −1.71 on 771 unseen RouterArena questions. | locked (v0.12.0); superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-12-04 | **Our own instruction wording** (slight rewording); questions, sources and mix unchanged. | RouterArena's rules do not allow its templates in training data. Each dataset's answer format and the text routers see (`route_text`) are unchanged. Supersedes "Rewording ... come later" of 2026-12-01. | locked (v5.2) |
| 2026-12-04 | **Failed calls:** only timeouts count against a model, and only when at least half the miners who called that model that epoch also timed out. Refused or errored calls count as nothing. | A refused or errored call measures the caller's account, not the model. Supersedes the all-failed sentence of 2026-11-29. A proof with too many failed calls is still not counted (unchanged). | locked (v5.2) |
| 2026-12-04 | **Pricing:** RouterArena's rule; our validator reads the public price list. | Rank routers as RouterArena does: its formula (already) and its pricing rule. Supersedes "OpenRouter's list price, as the menu publishes it" of 2026-11-29. | locked (v5.2); superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-12-04 | Rejected (not doing): held-back, AI-written or code-computed questions; a new router design; reusing old grades; notes to miners or other validators now. | One last, lean update in which each part does one job. | locked; superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-12-13 | **RouterArena's answer limit.** From the v5.5 block every exam and coverage call asks for at most 2,048 completion tokens, reasoning included (`ANSWER_BUDGET_V5_5`, task profile `arena-v5.5`); an entry whose own limit is lower keeps it. | RouterArena grades every model at `max_tokens` 2048; grading at each model's own limit (up to 131,072) favoured long reasoners, so a router that wins one board did not win the other. Supersedes "There is no global answer cap" of 2026-12-01. | locked (v5.5); superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-12-13 | **Routing backbone v2: built, pinned, off.** Qwen3-0.6B with a routing LoRA merged into its weights (`fugal-ai/qwen3-0.6b-routing-v1`, pinned by revision and file hashes) is in the head contract, but v5.5 ships it off (`ROUTING_BACKBONE_V2_AT_V5_5 = False`): heads are read on v1 at every epoch, as before. A later release turns it on with its own block once a head on v2 shows a provable gain on `route_text`. | Measured the same day on `route_text` (the text the exam's picks use), the LoRA head was the best single model alone (+0.02 [-0.15, +0.11]); its RouterArena gain came from templated input the subnet does not use. Switching every head's backbone would cost miners their heads for no measured gain. | locked (v5.5) |
| 2026-12-13 | **A wider exam.** From the v5.5 block each verified hotkey makes up to 640 exam calls an epoch (`EXAM_CALLS_PER_HOTKEY_V5_5`, was 320). | A seat comparison reaches its 1,000 paired questions about twice as soon. Calls are capped at 2,048 tokens, so each costs less than before. | locked (v5.5) |

## The v5 seat and pay

| Date | Decision | Why | Status |
|---|---|---|---|
| 2026-11-24 | A challenger takes the seat when its lower bound over the holder passes **+1/4 point** (`TAKE_MARGIN_V5`). | Small enough to move, large enough not to flip on noise. | locked; superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-11-24 | The holder may update its own router if the new one is not shown worse. | Lets the router improve without a fight. | locked; superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-11-24 | Half of mechanism 0's miner emission burns (`MINER_PAID_FRACTION_V5 = 1/2`). Pay is split 85/10/5 between the holder and the last two holders (`PAYOUT_SEAT_SHARES`). | Owner's emission decision (85/10/5 kept "for now" since 2026-11-19). | locked; from the v5.2 block the 85/10/5 shares go only to payable seats (2026-12-04, Pay); superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-11-24 | The product routes at the head's own price setting (`lam`). | Choosing the trade-off is the router's job. | locked |
| 2026-11-29 | **The seat goes with the router file, not the miner's uptime.** A holder whose miner goes offline keeps the seat but is not paid while offline; only a better router replaces it. Miners are online to referee, not to keep their seat. | Knocking a holder offline must not move the seat; other single-champion subnets judge the file. | locked (v5.1) |
| 2026-11-29 | **The holder's update takes over the moment it is first verified** (it must be served, not shown worse than the holder, and not shown worse than B\*). The previous router is kept as a fallback: the seat reverts if the update is shown worse, the holder is paid through the fallback until the update is proven, and a challenger may also take the seat by beating the fallback. | Restores v4's fast path for new models without letting a junk update keep the seat. | locked (v5.1); part superseded 2026-12-04 (below); superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-11-29 | A win needs 1,000 paired questions instead of 2,000 (`N_MIN_V5_1 = 1000`). | About twice as fast; the bound still demands confidence. Supersedes the 2026-11-25 "no change". | locked (v5.1) |
| 2026-11-29 | No near-copy threshold. | A copy cannot beat the original by the margin, and the original cannot be pushed out by going offline; a threshold would only catch honest miners. | locked (v5.1) |
| 2026-11-29 | The holder's router is published with the reveal that names it, so the product can use it the next epoch. Other verified routers are published after a hold. | The product uses the best router at once. | locked (v5.1) |
| 2026-11-29 | Rejected: "miners submit a file and an API key and validators test it." | Validators would pay every bill, model answers are not deterministic across validators, and it would centralise testing on the owner's root. | locked |
| 2026-12-01 | Rejected: **a paid challenge** (a challenger's own TEE grades extra exam questions to take the seat in one epoch). | Built and measured: at a 99% bound a router 3 points better passed only ~8% of the time at 2,000 questions, and realistic gaps are about 1 point. New models do not need it: the holder's own update takes over when first verified. The build is kept on branch `lane/v012-challenge`. | locked (v0.12.0) |
| 2026-12-01 | Pay unchanged: half of mechanism 0's miner emission burns, the rest is split 85/10/5 (about 21.25 / 2.5 / 1.25% of all miner emission). | Less constant selling while the best router still earns a strong share. | locked; from the v5.2 block the 85/10/5 shares go only to payable seats (2026-12-04, Pay); superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-12-04 | **Warm-up:** no pay until the bar is ready. Old grades are not reused. | The bar is chosen once the starting models have new grades (or after 16 epochs, `BAR_READY_MAX_EPOCHS_V5_2`); grades from before the v5.2 block are not read. | locked (v5.2) |
| 2026-12-04 | **Pay:** only a router that (or whose previous file) beats today's bar; a new file with the same picks keeps its count; a seat that is empty or not payable burns its share (85/10/5 only to payable seats). | Pay the best router, proven against one fixed reference. Supersedes "Burn when the champion does not beat the best single model (B\*)" of 2026-11-24 and the B\* and pay-through-the-fallback clauses of 2026-11-29. Same picks: same coldkey, identical picks over at least 200 shared exam questions (`IDENTICAL_MIN_QUESTIONS_V5_2`). | locked (v5.2) |
| 2026-12-04 | **The bar** changes only when another model is clearly better. | A baseline recomputed every epoch moves what every router is measured against. "Clearly": a lead of about two standard errors (`BAR_SWITCH_Z2 = 4`); a bar that leaves the menu is replaced at once. | locked (v5.2); superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-12-04 | Site router: decide later. | | open |

## The menu and new models

| Date | Decision | Why | Status |
|---|---|---|---|
| 2026-11-17 | Model adds are hands-off: any miner may propose a model on chain; the proposer pays for its measurement; there is no extra proposer reward (the first mover wins through a better router). | No owner, validator or miner upgrade per model. | locked |
| 2026-11-18 | Menu changes are automatic, with one human control: a signed list of allowed labs and hosts. | Keeps out models trained on the public pool, without a manual step per model. | locked |
| 2026-11-19 | The routing base model stays locked and public; miners train only a small head. A bigger locked base is a later swap. | A miner-trained large model could memorise the public pool. | locked |
| 2026-11-29 | Proposals stay open to every miner; the owner's miner may propose major new models as a backstop. In v5.1 a holder can add a row for a new model while it is still provisional, and that row is scored. | Speed after a launch. | locked (v5.1) |
| 2026-12-01 | **Re-hosting by proposal.** A proposal may change the hosts of a model already on the menu (or retired for health within 48 epochs) without delisting it; the model keeps its id. | A model whose hosts disappear should move hosts, not vanish. | locked (v0.12.0) |
| 2026-12-01 | A provider's cheaper service tier (e.g. Google's flex) may be used only when the signed allowlist names that tier for that host. | Cheaper calls, with the owner's signature as the control. | locked (v0.12.0) |
| 2026-12-01 | **New models in about two epochs.** The exam of k+2 is built on the menu of k+1 with its joins applied, and a newly joined model keeps drawn coverage until it has 100 graded pairs. | A holder that adds a new model's row is examined on it the epoch after it joins; the product follows about 144 minutes after a model is listed. | locked (v0.12.0) |
| 2026-12-01 | **Miners propose new models automatically, on by default** (`--no-auto-propose` to turn off): the newest listed model the signed list and the rules would admit, at most one per epoch. | New models should not wait for a human. Churn stays bounded by 1–2 joins an epoch, the gates, the 48-epoch cooldown and the 64-entry cap. | locked (v0.12.0) |
| 2026-12-04 | **Menu protection on now.** A model leaves only when no miner answers it. | Calls are made inside attested TDs, so one miner's answered calls show the model answers. v0.12.6 holds such a model from epoch 26,810; from the v5.2 block it leaves as failing only when no miner has 5 answered calls in the window. | locked (v0.12.6, v5.2); part superseded from the v6 block: a full menu also displaces its least-picked unshielded entry when a model joins (Protocol v6, 2026-12-27) |
| 2026-12-04 | A model joins when at least one miner calls it reliably (95% answered). | Others' refused calls are their accounts' trouble. From the v5.2 block: one coldkey with at least 20 calls to it and 95% of them answered. | locked (v5.2); superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-12-04 | **Lean starting menu** of about 24; limit stays 64; miners may propose more. | The menu restarts at the v5.2 block from a pinned seed of models already measured on published menus; the others come in by proposal after the switch. | locked (v5.2); superseded from the v6 block (Protocol v6, 2026-12-27) |

## Protocol v6: chat and agent routing (decided 2026-12-19 .. 2026-12-27)

The design is `DESIGN-v6.md` (decisions D1-D34) with the discussion in its board (logs 1-53),
kept with the owner's planning notes; the owner approved the final design on 2026-12-27
(board log 51) and decided D32-D34 and the allowlist the same day (logs 52-53). The rules as
enforced are in `docs/INVARIANTS.md`, "Protocol v6". Each row applies from the v6 activation
block; before it v5 runs unchanged.
Where a row replaces an earlier locked decision, that row's status says so.

| Date | Decision | Why | Status |
|---|---|---|---|
| 2026-12-27 | **The goal is our own traffic.** Mechanism 0 produces the head that gives the product's chat and agent requests the best answers per dollar. The exam is a chat and agent mix (tool turns, repo work, multi-turn chat and structured output, standalone code and reasoning), graded by code, replacing RouterArena's datasets (D6, D23). | RouterArena's benchmark questions are not what the product serves; a router tuned to them did not route real requests best. Supersedes the RouterArena goal and exam rows of 2026-11-24. | locked (v6) |
| 2026-12-27 | **Private, hash-committed question batches, published after use, from public generator code** (D16, D17, D29). Each batch's questions are hidden until drawn; the manifest commits to every row; each epoch's rows are drawn by block hash and released and checked against the commitment; used rows stay public; about 15% come from tagged outside sources to watch for generator overfit. | Fugal runs no miner, the commitment and the block-hash draw mean nobody chooses which questions appear, and publishing after use keeps every input auditable. Supersedes "No private held-out question set" (2026-11-24), the reserve row (2026-12-01) and the rejection of code-computed questions (2026-12-04). | locked (v6) |
| 2026-12-27 | **Embeddings are computed once per batch on GPU and pinned** in the manifest (D17); every validator recomputes a keyed sample of 4 rows per epoch on CPU and refuses the epoch on a mismatch. | Questions are long agent transcripts; live CPU embedding of a whole exam would take hours. Supersedes "Exam embeddings are computed live each epoch" (2026-12-01). | locked (v6) |
| 2026-12-27 | **Per-question cost** (D21): a pick costs the question's input tokens times the input price plus the entry's mean completion times the output price; scoring prices are OpenRouter list prices times attested tokens (D9); utility is linear in dollars, `u = y - L x cost` (D8). | A long agent turn costs far more than a short chat; one price per entry cannot route both. Supersedes the 2026-12-01 rejection of per-question tokens in the pick and the 2026-12-04 RouterArena pricing rule. | locked (v6) |
| 2026-12-27 | **Answer cap 32,000 tokens** (D7, D24), the product's own limit; 16,384 only if the test chain shows 32,000 cannot fit the collection window. | Grade answers as users get them; lower cuts off reasoning models. Supersedes RouterArena's 2,048 limit (2026-12-13) on the v6 path. | locked (v6) |
| 2026-12-27 | **Exam prompts at most 80,000 tokens** by the pinned tokenizer, with lengths drawn from a heavy-tailed chat and agent mix (D34). | Leaves about 20% headroom for provider tokenizers under a 131,072-token context with the 32,000 answer cap. | locked (v6) |
| 2026-12-27 | **One vote per exam cell** (D32); the voter is never a coldkey whose head picked the entry nor the holder's owner, and no operator's vote counts on a comparison it is in. | Each call runs in an attested TD against the real model; more distinct questions cut noise more than repeat calls on one. Supersedes the three-referee rows (2026-11-24, 2026-11-29). | locked (v6) |
| 2026-12-27 | **N0 and N_MIN from the pilot** (D33): N0 is the exam questions one epoch holds at 5 operators at the pilot's measured cost per question, N_MIN = 0.75 x N0. | A strong new model can still win in one exam epoch at the real exam size. | locked (v6) |
| 2026-12-27 | **No holder-update shortcut** (D11): the holder's new head is an ordinary challenger; the fallback, revert and upgrade paths are dropped; the take margin is +0.10 point under the anytime bound. | One rule for every head; speed for new models comes from the two-epoch admission path (D12). Supersedes the holder-update rows (2026-11-24, 2026-11-29) and the +1/4 point margin on the v6 path. | locked (v6) |
| 2026-12-27 | **All of mechanism 0's miner emission is paid**, split 85/10/5 between the holder and the two previous holders, one slot per coldkey, each only while its owner served and its head beats B\* by at least 0.20 point over its last 4 epochs; only unpaid shares burn (board log 46). | Pay the best routers in full; a slot that does not beat the best single model is not paid. Supersedes the half-burn rows (2026-11-24, 2026-12-01). | locked (v6) |
| 2026-12-27 | **B\* is recomputed every epoch** as the entry with the best utility on coverage labels over the trailing 40 epochs (at least 80 labels), with no switch margin; the pilot's labels seed it on day one (D20). | The 40-epoch window is the smoothing; a fixed bar goes stale as prices move. Supersedes "The bar changes only when another model is clearly better" (2026-12-04). | locked (v6) |
| 2026-12-27 | **Menu cap 24 with displacement** (D22, D30): a join into a full menu displaces the unshielded entry with the fewest holder exam picks over 8 epochs; new entries are shielded 8 epochs; there is no menu-use floor; joins follow the listing-based entry rule with no measurement gate; the seed menu holds at most 22 entries. | Keeps the menu current at a size the coverage budget can label. Supersedes the 64-entry limit, the 95% join gate and the lean-starting-menu row (2026-12-04) on the v6 path; part supersedes menu protection. | locked (v6) |
| 2026-12-27 | **The signed lab and host allowlist is kept** for v6 menu admission: an entry joins only when its lab is on the signed list (`meta-llama` ids count as `meta`), an endpoint counts as live only on a listed host, and v5's price ceiling ($25 / $100 per million prompt / completion tokens) holds for joins and price refreshes. | The owner's one manual control over which providers can serve the menu, already built and signed. Continues 2026-11-18 and 2026-12-01 (service tiers). | locked (v6) |

## Mechanism 1 (inference)

| Date | Decision | Why | Status |
|---|---|---|---|
| 2026-11-29 | Mechanism 1 shipped switched off in v0.9.0; entry is by invitation at first. | Bring the second mechanism up safely. | locked |
| 2026-12-13 | **A clean seat at v5.5.** At v5.5's first epoch the holder, its fallback and the reverted list are cleared (history and bar kept), and the seat reads only exams from two epochs after it (the first picked by heads on backbone v2 and answered under the 2,048 limit). | Grades at the old limit and picks on the old backbone do not measure the new task; a v1 holder could otherwise keep the seat on the file with no evidence. | locked (v5.5) |
| 2026-11-30 | Mechanism 1 pays from block 9,628,200 (`FINNEY_INFERENCE_LEDGER_ON_BLOCK`, v0.10.0). The emission split between mechanism 0 and mechanism 1 is 50/50 (`[32768, 32767]` of 65535, set on chain by the owner; no code reads a fixed split). | Owner's emission decision. | locked |

## Operations and safety

| Date | Decision | Why | Status |
|---|---|---|---|
| 2026-10-14 | The validator defaults to `--live`; both neurons refuse `--mock` on finney. | Mock accepts unattested proofs. | locked |
| standing | No paid API call without the owner's approval; scripts that can call a model default to `--mock`. | Spend is the owner's call. | locked |
| 2026-11-18 | More TEE hosts: Phala Cloud is approved with a signed allowlist of its devices (planned); Targon is the long-term target once usable. | Open mining to more operators. | locked |
| 2026-11-29 | **This register exists and CI enforces it**, and `CLAUDE.md` / `AGENTS.md` tell every contributor to ask before touching a locked decision. `docs/HOW_IT_WORKS.md` explains the current system and is updated each release. | Decided behaviour must not drift between sessions. | locked |
| 2026-11-30 | **The subnet is paused** (`SUBNET_PAUSED`, v0.10.1): every validator on the release burns the whole miner weight of mechanism 0. | Stop paying miner emission while the next protocol is prepared. | locked |
| 2026-12-01 | **The pause ends at the v5.1 block** (v0.11.0). Before the block a validator runs its epochs in full (specs, seat evidence, reveals) and burns the miner weight; from the block it pays under v5.1. | Miners resume on the remixed exam, never on the old one; the first v5.1 epochs already have their specs. | locked (v5.1) |
| 2026-12-01 | **One release, one switch (v0.12.0).** v0.11.0 (v5.1) and v0.11.1 (v5.1.1) are not shipped separately; v0.12.0 carries both and their blocks are set to the same block. | The owner wants the next version to be the final one, not a sequence of planned follow-ups. | locked (v0.12.0) |
| 2026-12-01 | **No owner-held private question reserve**, except as a last resort. | Keep the exam public and auditable; memorisation is met by the row-norm caps, remixing and the RouterArena monitor. | locked; superseded from the v6 block (Protocol v6, 2026-12-27) |
| 2026-12-04 | **One restart, 6 hours' notice.** If a validator is not upgraded at the switch, proceed (nothing is paid in the first half day anyway). | Miners reinstall once; the other validators upgrade once. | locked (v0.13.0) |
| 2026-12-13 | **v5.5's short lead.** The v5.5 block is set 4 epochs (about 5 hours) after validators can run the release, the minimum the exam's 2-epoch lead allows plus one; `scripts/release.py` refuses a compiled block under 6 epochs (was 8). | Ship RouterArena alignment fast; validators still upgrade at least 3 epochs before the block. | locked (v0.16.0) |

## Superseded (kept so they are not re-decided by accident)

| Date | Decision | Replaced by |
|---|---|---|
| 2026-09-08 | v1 scoring: headroom above the constant-policy frontier (`I3_DECISION.md`). | v2 seat (2026-11), v5 RouterArena score (2026-11-24). |
| 2026-11-19 | v4: challengers judged on prediction odds; $1 per correct answer. | v5 (2026-11-24). |
| 2026-11-25 | A seat win needs 2,000 paired questions. | 1,000 from the v5.1 block (2026-11-29). |
| 2026-11-24 | **Burn when the champion does not beat the best single model (B\*).** A seat that does not beat B\* is not paid; its share burns. | From the v5.2 block: pay only a router that (or whose previous file) beats today's bar; an empty or unpaid seat burns its share (2026-12-04, Pay; The bar). |
| 2026-11-25 | (part of the re-run noise row) "the seat already demands a confidence-bound win over the best single model" | From the v5.2 block the win is over today's bar (2026-12-04, The bar). |
| 2026-11-29 | (part of the cost row) "(OpenRouter's list price, as the menu publishes it)" | From the v5.2 block the menu price is RouterArena's rule (2026-12-04, Pricing). Cost = menu price x attested tokens stands. |
| 2026-11-29 | (part of the referees row) "A cell counts as a wrong answer at zero cost only when **every** usable referee failed." | From the v5.2 block only timeouts count, and only when at least half the miners who called that model that epoch also timed out; refused or errored calls count as nothing (2026-12-04, Failed calls). |
| 2026-11-29 | (part of the holder's update row) "not shown worse than B\*" and "the holder is paid through the fallback until the update is proven" | From the v5.2 block measured against today's bar, and paid only while the router or its previous file beats today's bar; a new file with the same picks keeps its count (2026-12-04, Pay). |
| 2026-12-01 | (part of the task profiles row) "today's values are unchanged (each model's own answer limit, 600 s). There is no global answer cap." | From the v5.5 block every call is capped at 2,048 completion tokens (2026-12-13, RouterArena's answer limit). The 600 s deadline is unchanged. |
| 2026-11-24 .. 2026-12-13 | From the v6 block: the RouterArena goal and exam, no private question set, three referees per cell, live exam embeddings, per-entry pick costs, RouterArena pricing, the 2,048 answer limit, the +1/4 point margin, the holder's update, the half burn, the fixed bar, the 64-entry menu with its join gate (rows above, each marked) | Protocol v6 (2026-12-19 .. 2026-12-27, section "Protocol v6"). v5's rows stay locked for v5's epochs. |
| 2026-12-01 | (part of the remix row) "Rewording and new question sources come later." | Rewording from the v5.2 block: our own instruction wording; questions, sources and mix unchanged (2026-12-04, Our own instruction wording); held-back, AI-written or code-computed questions are not being done (2026-12-04, Rejected). |
