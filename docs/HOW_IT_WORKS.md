# How Fugal works

A plain-English walk through the subnet, from a question to a paycheck. It
describes protocol v5, with the v5.1 changes that apply **from block N
(v0.11.0)** marked as such, and the v5.2 changes that apply **from block
9,653,400 (epoch e00026815, v0.13.0)** in their own sub-sections. Before
that block everything runs as the earlier text describes. Exact rules, and the code and checks behind each,
are in `docs/INVARIANTS.md`; the owner's decisions are in
`docs/decisions/OWNER_DECISIONS.md`. This page is updated with every release.

## 1. What Fugal is for

Fugal builds a **router**: a small program that reads a question and picks
which AI model should answer it, so you get the best answer for the least
money. A trivia question can go to a cheap fast model; a hard math proof to an
expensive reasoning model. Fugal is a Bittensor subnet (netuid 70): miners
compete to build the best router, validators judge them, and the winner powers
the product at fugalai.com.

"Best" is measured the way **RouterArena** (a public router leaderboard)
measures it: accuracy, with a penalty for cost, in one score.

## 2. The players

- **Miners** build routers and do testing work for the subnet.
- **Validators** check the miners' work, score the routers and set the
  on-chain weights that decide pay. Several run today, including the owner's
  root validator, which publishes the official results.
  From v0.12.2 each other validator notes the release it runs in its
  on-chain commitment (`scripts/validator_versions.py` lists them).
- **The owner** runs the root validator and sets the rules (the register in
  `docs/decisions/OWNER_DECISIONS.md`).

## 3. The router file

A router is a small file (a "head") that sits on top of a fixed, public
language model (Qwen3-0.6B). The fixed model turns a question into numbers;
the head turns those numbers into a predicted chance that each model on the
menu answers correctly, then weighs that against each model's price (its own
price setting, `lam`) and picks one. Miners only train the small head, which
keeps routers cheap to share and test, and keeps a miner from memorising the
public questions inside a large model.

From v0.12.0 (at the v5.1.1 block) a head may be one of two shapes: a single
layer, as before, or one small hidden layer (at most 64 units) that can learn
combinations such as "hard and mathematical"; either shape weighs each model's
price the same way. Every validator computes a head exactly, to the same integer on any
computer. Every head's weights are capped in size (so a head cannot simply
memorise answers), and a hidden-layer head competes for the seat from the block,
exactly like a linear one.

When a miner has a new router, it posts the file's fingerprint (its sha256
hash) on the blockchain. From then on nobody can claim that file was theirs
first.

## 4. The menu, and how new models join

The **menu** is the list of model settings a router may pick from, about 60
today (for example `anthropic/claude-fable-5.2@low`, `openai/gpt-6.1-sol@high`).

- **Any miner can propose a model.** It must come from a lab and host on a
  list the owner signs.
- The root admits it at the next epoch boundary. It is **provisional** for
  two epochs: every miner's training calls are aimed at it, and simple checks
  run (does it answer, is it accurate enough somewhere, is it not clearly
  worse than something no more expensive). Then it becomes **full** or is
  retired.
- Prices follow the model's public listing and are refreshed on a schedule.
- From epoch 26,810 (v0.12.6), a model on the menu is not retired for failing
  calls while at least one miner's calls to it are still answered. When some
  miners' calls fail and another's are answered, the trouble is with those
  miners' accounts, not the model. A model whose calls fail for everyone is
  still retired.
- From block N (v0.11.0), routers are tested on provisional models too, so a
  router that adds a new model on day one is scored on it at once.
<!-- lane: cost (re-pin + flex) -->
- From block 9,642,240 (v0.11.1, protocol v5.1.1), a model on the menu can be **re-hosted**. A
  proposal may change which hosts serve an existing entry (for example when
  its old hosts stop serving it), instead of the entry being retired. The
  entry keeps its name; its cost measurements restart for the new hosts.
- From block 9,642,240 (v0.11.1), the owner's signed host list can name a cheaper service tier (for example
  Google's "flex" tier) as an allowed host. Entries move to it by re-hosting.
- Miners propose automatically unless they turn it off (v0.12.0). From v0.12.2
  the miner pins a model to its lab's own host first when the signed list
  allows it, and re-proposes an entry retired because its hosts failed on a
  host that is serving it again. This is the miner's own choice; the root
  judges every proposal under the same rules.

### The menu from block 9,653,400 (v0.13.0, protocol v5.2)

- **A new, lean starting menu.** The menu of the first v5.2 epoch is a
  pinned file shipped with the release (`data/menu_v5_2_seed.json`, about
  two dozen entries), not the menu before it. Every validator and every
  miner's TD uses it for that epoch. Each entry keeps the measurements it had
  on the last published menu (its request, token counts and pick costs); a
  model that was never on a published menu starts with token counts measured
  for the release, on a request built and checked as a proposal's would be. No
  model joins in that first epoch; proposals wait for the next boundary. A
  model the starting menu leaves out has no cooldown: any miner may propose
  it again at once. The menu's limit stays 64 entries.
- **A model leaves only when no miner can call it.** A model is retired for
  failing calls only when no miner (coldkey) had at least 5 of its calls
  answered in the window (the last 12 counted epochs), while at least 2
  miners called it at least 5 times. If one miner's calls are answered, the
  model works, and other miners' failures are their accounts' trouble.
  "Gone" (none of its hosts listed for 6 epochs) is unchanged.
- **A model joins when one miner calls it reliably.** A proposed model's
  "does it answer" check passes when at least one miner made at least 20
  calls to it while it was provisional and at least 95% of them were answered. The
  other checks are unchanged.
- **Prices follow RouterArena's pricing rule.** RouterArena prices a model
  from OpenRouter's public listing: standard tier only, the lab's own lowest
  price when the lab sells the model, otherwise the middle (median) price
  across its hosts, leaving out 4-bit hosts. From the switch the root reads
  the same public listing and prices each model that way, so the cost
  Fugal scores is the cost RouterArena scores. Prices still move only at a
  refresh (every 20 epochs, at most 4x up or down each time); a newly
  proposed model starts at its dearer pinned host's listed price and moves to the
  rule price when it becomes full. The root publishes the exact listing it
  used, and every other validator recomputes the prices from it.
- **Cost estimates count only timeouts.** A failed call that was refused
  returns at once and produced nothing, so it no longer pulls a model's
  token counts and pick cost down. A call that ran to its deadline still
  counts at a realistic cost.

## 5. One epoch, step by step

An epoch is 360 blocks, about 72 minutes. In each one:

1. **The exam is set (two epochs ahead).** The root draws fresh questions
   nobody has seen published, from RouterArena-like public datasets
   (RouterArena's own questions excluded). Validators run every contending
   router on every question to see which model it would pick. Where routers
   disagree, each different pick becomes a **cell** to test, and the best
   single model's pick is tested too. The whole plan (the "spec") is
   published in the root's results.
2. **Referees do the work.** Each cell is given to **3 miners of different
   owners (coldkeys)**, chosen at random by a key that comes from the block
   hash. Each one actually calls the chosen model and grades its answer.
   Miners also make 48 "coverage" calls an epoch that give everyone training
   data, including for new models.
3. **Sealed hardware.** All of that runs inside an Intel TDX confidential VM
   (a "TD") running the exact released image. The grading code is fixed and
   hash-pinned. The TD produces a hardware-signed **proof** of every call and
   grade. A miner cannot fake a grade or an answer.
4. **Validators collect and verify.** About halfway through the epoch,
   validators ask every miner for its proof, check the hardware signature
   (Intel's attestation and the approved image), and turn each proof into
   **votes**: for each cell, was the answer right, and what did it cost.
5. **Votes are pooled.** For each cell the votes are combined by the middle
   value (median). A referee whose grades stray far from the others' is
   flagged. In any comparison between two routers, **neither router's owner's
   votes count**, so nobody can help their own router or hurt a rival's.
6. **Routers are scored head to head.** Two routers are compared only on the
   questions where they picked differently. On each one, the router that got
   it right, or got it equally right for less money, gains points, using
   RouterArena's exchange rate between accuracy and cost.
7. **The seat is decided** (section 6), and the validators set weights on
   chain (commit-reveal, so validators cannot copy each other).
8. **Everything is published.** The root publishes the epoch's full results
   (the reveal): questions, picks, every vote, the seat decision and its
   evidence, to a public bucket. Anyone can re-run the math.

### What changes from block N (v0.11.0)

- **Cost = menu price x attested tokens.** A vote's cost is the model's
  standard per-token price times the tokens the sealed hardware counted,
  not the bill a miner's account reports.
- The exam is sized by people (coldkeys), so every cell gets its 3 referees.
- A referee is used on a cell its own router picked only when nobody else is
  free.
- A cell counts as a wrong answer at zero cost only when every usable
  referee's call failed.
- The plausibility check ignores normal noise, and a flag drops only the
  disagreeing votes, not a referee's whole epoch.
- The question pool grows to about 95,000 questions, and one answer key
  (Ethics_justice, inverted in the source data) is corrected.
<!-- lane: exam (remix + task profile) -->
- **Remixed exam items.** Each multiple-choice exam question is remixed
  after routers are committed: its answer options are shuffled, and the
  correct letter is remapped. The shuffle comes from the same block-hash key
  that draws the questions, so nobody can know it in advance. Routers are
  scored on the remixed version. A router therefore has to recognise what
  kind of question it is, not the exact text it saw before.
- **Task profiles.** The exam's settings (where the questions come from, how
  they are remixed and graded, the answer budget and the call deadline) are
  one named profile. Today's values are unchanged: each model's own answer
  limit and a 600-second deadline. New kinds of tasks can be added later as
  new profiles.
<!-- lane: exam (epoch embeddings) -->
- **Live exam embeddings.** A router reads each question as 1,024 numbers
  (its embedding) from the pinned base model. Remixed questions are new
  every epoch, so their embeddings are computed live. The root computes
  them and publishes them with its results. Every other validator computes
  them too, checks that the two agree within a tiny tolerance, and then uses
  the root's exact numbers, so every validator gets identical picks. A
  validator whose check fails does not score that epoch.
<!-- lane: cost -->
- **Honest cost for slow calls.** A call that runs out of time used to count
  as costing nothing. It now counts at a realistic cost estimated from that
  model's measured speed, so a model that sometimes writes very long answers
  shows its real average price.
<!-- lane: coverage -->
- **Dense coverage (from block 9,642,240, v0.11.1).** Miners' training calls are arranged so that every
  model answers the same few questions each epoch, and every grade is
  published. Same number of calls, but a complete comparison of all models
  on each of those questions.
- **The subnet resumes.** v0.10.1 paused miner pay (100% burned on mechanism
  0). From this release validators score and pay again.

### What changes from block 9,653,400 (v0.13.0, protocol v5.2)

- **A failed call counts against a model only when it timed out.** A
  *timeout* is a call that ran to its deadline (600 seconds, or 300 seconds
  per attempt for a model still provisional) without an answer. A call that
  was refused or errored says something about the caller's account or the
  network, not about the model, so it is no vote at all: not a wrong answer,
  and no cost.
- **A timeout counts only when others saw it too.** In each epoch, for each
  model, Fugal counts the miners (coldkeys) that called it and the ones that
  timed out on it. The timeouts count against the model only when at least
  half of those miners timed out (one of one, one of two, two of three, two
  of four). Otherwise they are left out.
- **An exam cell is a wrong answer** only when every remaining referee timed
  out and those timeouts count. A referee whose call was refused counts as a
  referee that sent nothing.
- **A miner whose calls fail too often is still left out for that epoch.**
  A proof with more than 34% of its coverage calls failed (refusals
  included; calls to provisional models left out) is not counted
  that epoch, unless the epoch is an outage (the median miner failed more
  than 30% of its calls).
- **Grades start clean.** From the switch the seat, B\* and the bar (section
  6) read only grades made from the switch on. The seat's holder and
  history carry over.
- **The questions are asked in our own words.** The same questions, from
  the same sources and in the same mix, are now asked with Fugal's own
  instruction wording instead of RouterArena's. The answer format each
  dataset asks for is unchanged, and the text a router reads (the question
  itself, `route_text`) is exactly the same, so routers need no retraining
  for it.
- **Old miner images stop being verified at the switch.** From the first
  v5.2 epoch a validator accepts proofs only from the v0.13.0 image. That
  image behaves exactly like the old one until the switch, so miners install
  it ahead of time.

### What changes from block 9,720,360 (v0.16.0, protocol v5.5)

- Every model call in the exam asks for at most 2,048 completion tokens, as RouterArena
  grades, so the subnet and RouterArena rank routers on the same answers.
- Routers read questions exactly as before (a second backbone is built but off).
- Exams can be twice as large (640 calls per miner), and the seat starts empty at the block.

### What changes from block 9,818,640 (protocol v6)

Protocol v6 retunes the subnet from RouterArena to chat and agent traffic. Questions are
multi-turn conversations with tools, drawn in an order nobody chooses from signed,
hash-committed batches and used once; answers are graded by code. A router is scored on
a linear dollar utility (a right answer minus L times the dollars spent), the seat moves
on an anytime bound against the holder, and the whole miner emission goes 85/10/5 to the
holder and the two previous holders while they beat the best single model. A paid head
must be trained inside the miner's TD from public data, and its recipe opens 24 hours
later. Details: `docs/INVARIANTS.md`, "Protocol v6"; the miner and validator guides.

## 6. The seat

One router holds **the seat**. It is the subnet's champion and the router the
product serves.

- **To take the seat**, a challenger's statistical lower bound over the
  holder must pass **+1/4 point**: it must be confidently better, not just
  luckier. It also needs a minimum number of paired questions (2,000; from
  block N, **1,000**).
- **To be paid**, the holder must also confidently beat the **best single
  model** on the menu (B\*). If it doesn't, its share burns.
- **An empty seat** fills with the earliest router that beats B\*, on merit,
  never by a draw.
- **Exact copies** of another owner's router get nothing.

From block N (v0.11.0):

- **The seat goes with the router file, not the miner's uptime.** If the
  holder's miner goes offline, the router keeps the seat; it just isn't paid
  while offline. Only a better router replaces it.
- **The holder's update takes over at once.** When the holder's owner posts
  an improved router (for example one that uses a model released that
  morning), it takes the seat the epoch it is first verified, as long as it
  is live and not shown worse than the old one or B\*. The old router is kept
  as a **fallback**: if the update turns out worse, the seat goes back to the
  fallback; until the update is proven, the holder is paid through the
  fallback; and a challenger can take the seat by beating the fallback.
- **The holder's router is published with the results that name it**, so the
  product can switch to it the next epoch. Other verified routers are
  published after a hold.

Together these aim for about 144 minutes from a new model's launch to the
product using the holder's updated router.

From block 9,653,400 (v0.13.0, protocol v5.2):

- **Routers are measured against the bar.** The *bar* is one model on the
  menu, chosen from the grades: the best full model by RouterArena's score
  among those with at least 100 grades since the switch. It takes the place
  of B\* in every seat rule: taking the seat, the holder's update, its
  fallback, and pay. B\* was recomputed every epoch; the bar stays put.
- **The bar changes only when another model is clearly better.** It moves
  to a new top model only when the new one's lead is larger than about two
  standard errors of the two scores. If the bar leaves the menu, or falls
  below 100 grades, it is replaced by the top model at once.
- **Only today's bar counts.** A router's evidence against the bar is read
  only from exams graded against that same bar. When the bar changes, the
  counts start again (and exams against an earlier bar count again if it
  returns).
- **Warm-up after the switch.** Until the bar is first set, nobody is paid
  and the seat does not move: the holder and history are kept, and no
  router is compared. The bar is set as soon as every model of the starting
  menu that is still on the menu has 100 new grades, or 16 epochs (about 19
  hours) after the switch, whichever comes first. It is set once and never
  waits for models that joined later. Old grades are not reused. After
  that, pay resumes for a router once it is proven against the bar.
- **A re-committed file with the same picks keeps its count.** When a miner
  commits a new router file whose picks are identical to its earlier file's
  (same owner coldkey, the same pick on every shared exam question, over at
  least 200 questions), the new file is credited with the old file's exam
  results instead of starting from zero. One exam where they differ ends it
  while that exam is in the window.

## 7. Pay and burn

- The miner emission is split between two mechanisms (50/50, set on chain).
- **Mechanism 0 (routing):** the seat's share is split 85/10/5 between the
  holder and the two previous holders, then scaled by 1/2: half of mechanism
  0's miner emission burns every epoch. So the seat (the holder and its two
  predecessors) receives about a quarter of all miner emission while it is
  paid.
- **Shares that are not paid.** Before block 9,653,400, when a former
  holder's place was empty or not payable, its share went to the holder if
  the holder was paid; when the holder was not paid, the whole seat share
  burned. From the block each place is paid only its own share: an empty or
  unpaid place's share burns. During the warm-up everything burns.
- **Mechanism 1 (inference)**, below.

## 8. Mechanism 1: inference, at a glance

From block 9,628,200 (v0.10.0), a second mechanism pays miners who serve
model traffic for the product through attested relays. The product's gateway
publishes a signed ledger of the dollars each miner served in an epoch;
validators verify it and set mechanism-1 weights from it. Entry is open to
every miner registered on SN70 (since 2026-12-16): a registered hotkey is let
in automatically within about 10 minutes. Details: `docs/INFERENCE_MINING.md`.

## 9. Trust and audit

- **Determinism:** every validator computes byte-identical scores from the
  same inputs (integers and exact fractions, no floating point in decisions).
  Each reveal carries a consensus digest of the rules the validator ran.
- **Public evidence:** every reveal, vote and seat decision is public, so
  anyone can replay the subnet from the published data.
- **No private test set:** all exam questions come from public datasets, so
  nothing the owner controls is hidden.
- **Hash pins:** the graders, question pools, price tables and this owner
  register are hash-pinned in `scripts/check_safety_invariants.py`; CI fails
  if any changes without its pin.

## 10. The product

fugalai.com follows the seat: it reads the root's published results, fetches
the holder's published router file, checks its hash, and serves it. A user's
question is routed by the champion router to the model it picks.

**What the site serves is not who is paid** (from block N, v0.12.0). Pay waits
for proof: a challenger is paid only once its lower bound clears the holder by
the margin on enough questions, which takes hours to a day. The site does not
wait. Each reveal also publishes the point estimate (`mean`) of every
comparison and a `site` section (`docs/INVARIANTS.md`, "the site evidence"),
and the site serves, in order (`fugal_subnet/site_leader.py`):

1. a challenger that is clearly ahead on the published evidence: at least
   1,000 paired questions against the holder, and an estimated lead over both
   the holder and B\*;
2. otherwise the holder;
3. if neither has an estimated lead over B\* (no router is estimated to beat
   the best single model), or there is no holder, B\* itself: every question
   goes to that one model.

The site can serve a router only once its file is published: the holder's
with the results that name it, any other after the publication hold. Until
then it serves the next choice down the list.

From block 9,653,400 (v0.13.0): during the warm-up (section 6) the
published evidence names no comparison, so the site serves the best single
model. Once the bar is set it takes B\*'s place in the rule above: a router
is served when it is estimated to beat the bar, and otherwise the bar's
model itself.

## 11. Where to look next

- Running a miner: `docs/MINER_GUIDE.md`
- Running a validator: `docs/VALIDATOR_GUIDE.md`
- The rules and what enforces each: `docs/INVARIANTS.md`
- Why v5 is designed this way: `docs/decisions/ARENA_V5.md`
- What the owner has decided: `docs/decisions/OWNER_DECISIONS.md`
