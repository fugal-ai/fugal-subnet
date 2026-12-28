"""Protocol v6: one validator epoch, end to end, as a pure function of published inputs.

INPUTS. The epoch's plan (plan.Plan: its menu, its exam spec, its contenders) and released
rows; the epoch's PROOFS, each already verified as a quote of an approved measurement over
its document (the validator's TDX check, as for every protocol); the state carried from the
last epoch (`Carry`: the seat, B*'s coverage window, the recipe book, the publish book); the
UIDs of the serving hotkeys and the burn UID; the time the epoch started (recipe rounds).

A PROOF (`ProofV6`) is one hotkey's TD's attested work for the epoch:

    {"format": "fugal-proof-v6", "epoch", "plan_sha256", "hotkey", "head_sha256",
     "cells": [CellResult records: qid, entry, failed, y (0/1), answer_sha256,
               prompt_tokens, completion_tokens, cost_pd, upstream, latency_ms],
     "results_sha256", "recipe": <recipe release> | null}

It counts (`check_proof`) only when it names this epoch and this plan, its cells are exactly
the cells the spec assigns its hotkey (exam and coverage, each once), and each cell's cost is
its attested tokens at the menu's list prices (D9). A hotkey outside the plan's ring is
assigned no cell: its quoted proof over the plan, with no cells, counts as PRESENCE (how a
hotkey joins the ring of a later plan). A hotkey with a counted proof is VERIFIED; its
coldkey SERVED this epoch.

STEPS.

1. Votes: every counted proof's cells (y as a cell label in {0, Y_SCALE}; cost in
   nanodollars, rounded up from picodollars).
2. Recipes: a contender's TD sends its recipe release (binding and quote; the ciphertext
   once its head holds a slot) with every proof. Each release is verified
   (recipe.verify_release: the quote, the served head and hotkey, the target round against
   THIS epoch's start, and an --init head that is empty or a published winner); a head that
   holds a slot after this epoch's decision has its binding recorded (the first verified),
   and a slot is paid only with a recorded binding, so a new winner's first epoch is paid.
   A ciphertext that matches a recorded binding is kept for the publisher (in the reveal);
   no other ciphertext is ever kept or published.
3. The seat (seat.decide): per-pair items by question family against the holder, items
   against the spec's B* for the pay buffers and an empty seat's fill; the plan's heads are
   the ones placed (a holder the plan could not place leaves the seat).
4. Pay: weights over the slots, 85 / 10 / 5, all of the miner emission, unpaid shares burned.
5. B*'s window: the epoch's coverage labels added.
6. The reveal: the votes, the released rows with their embeddings, the seat and its
   evidence, the weights and the carried state (`reveal_doc`), so the next state rebuilds
   from reveals alone and the public dataset (v6/dataset.py) reads it.

A VOID epoch (no plan, or a plan this validator refuses) examines nobody: the seat is
carried, every share burns.

Exact: integers and Fractions, sorted orders, canonical JSON. Nothing on the v1-v5 path
imports this module.
"""
from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction

import numpy as np

from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import exam as X
from fugal_subnet.v6 import items as I
from fugal_subnet.v6 import menu as M
from fugal_subnet.v6 import recipe as R
from fugal_subnet.v6 import seat as S
from fugal_subnet.v6.batch import Released

PROOF_FORMAT = "fugal-proof-v6"
REVEAL_FORMAT = "fugal-reveal-v6"
PROTOCOL = 6
CELL_KEYS = frozenset({"qid", "entry", "failed", "y", "answer_sha256", "prompt_tokens",
                       "completion_tokens", "cost_pd", "upstream", "latency_ms"})
PROOF_KEYS = frozenset({"format", "epoch", "plan_sha256", "hotkey", "head_sha256", "cells",
                        "results_sha256", "recipe"})
ORIGIN_EXAM = "exam"
ORIGIN_COVERAGE = "coverage"


class ProofRefused(ValueError):
    """A proof that does not count this epoch."""


# --- proofs --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    qid: str
    entry: str
    failed: bool
    y: int                       # the grader's 0 or 1
    answer_sha256: str
    prompt_tokens: int
    completion_tokens: int
    cost_pd: int
    upstream: str
    latency_ms: int

    def record(self) -> dict:
        return {k: getattr(self, k) for k in sorted(CELL_KEYS)}


@dataclass(frozen=True)
class ProofV6:
    epoch: int
    plan_sha256: str
    hotkey: str
    head_sha256: str
    cells: tuple[Cell, ...]
    results_sha256: str
    recipe: R.RecipeRelease | None = None
    coldkey: str = ""            # the hotkey's coldkey at the boundary (the metagraph's)


def results_sha256(cells: Iterable[Cell]) -> str:
    """sha256 over the cells' canonical records, one line each, in order (harness_v6)."""
    h = hashlib.sha256()
    for c in cells:
        h.update(json.dumps(c.record(), sort_keys=True, separators=(",", ":"),
                            ensure_ascii=False).encode("utf-8") + b"\n")
    return h.hexdigest()


def _cell(d) -> Cell:
    if not isinstance(d, dict) or set(d) != CELL_KEYS:
        raise ProofRefused(f"a cell has exactly the keys {sorted(CELL_KEYS)}")
    for k in ("prompt_tokens", "completion_tokens", "cost_pd", "latency_ms"):
        if type(d[k]) is not int or d[k] < 0:
            raise ProofRefused(f"a cell's {k} is a non-negative integer")
    if type(d["failed"]) is not bool or d["y"] not in (0, 1) or type(d["y"]) is not int:
        raise ProofRefused("a cell's failed is a boolean and y is 0 or 1")
    if d["failed"] and d["y"] != 0:
        raise ProofRefused("a failed cell has no label")
    for k in ("qid", "entry", "answer_sha256", "upstream"):
        if not isinstance(d[k], str) or len(d[k]) > 256:
            raise ProofRefused(f"a cell's {k} is a string")
    return Cell(**d)


def parse_proof(doc, *, coldkey: str = "") -> ProofV6:
    """A proof document (module docstring) as a ProofV6; ProofRefused when out of shape."""
    if not isinstance(doc, dict) or set(doc) != PROOF_KEYS or doc["format"] != PROOF_FORMAT:
        raise ProofRefused(f"a v6 proof has exactly the keys {sorted(PROOF_KEYS)}")
    if type(doc["epoch"]) is not int or not isinstance(doc["cells"], list):
        raise ProofRefused("a v6 proof names its epoch and lists its cells")
    cells = tuple(_cell(c) for c in doc["cells"])
    rec = None
    if doc["recipe"] is not None:
        try:
            rec = R.parse_release(doc["recipe"])
        except R.RecipeRefused as e:
            raise ProofRefused(f"the recipe release: {e}") from None
    p = ProofV6(epoch=doc["epoch"], plan_sha256=str(doc["plan_sha256"]),
                hotkey=str(doc["hotkey"]), head_sha256=str(doc["head_sha256"]), cells=cells,
                results_sha256=str(doc["results_sha256"]), recipe=rec, coldkey=str(coldkey))
    if results_sha256(cells) != p.results_sha256:
        raise ProofRefused("results_sha256 is not the cells'")
    return p


def proof_doc(p: ProofV6) -> dict:
    return {"format": PROOF_FORMAT, "epoch": p.epoch, "plan_sha256": p.plan_sha256,
            "hotkey": p.hotkey, "head_sha256": p.head_sha256,
            "cells": [c.record() for c in p.cells], "results_sha256": p.results_sha256,
            "recipe": None if p.recipe is None else p.recipe.doc()}


# A proof's TD quote carries sha256(canonical proof document) || PROOF_TAG as its report_data
# (the tag keeps a proof quote from being read as any other quote the TD makes). On the wire
# (FugalProofSynapse.proof_json) a proof is {"proof": <document>, "quote_b64": <quote>}.
PROOF_TAG = hashlib.sha256(PROOF_FORMAT.encode()).digest()
MAX_PROOF_JSON = 32 * 1024 * 1024


def proof_report_data(doc: Mapping) -> bytes:
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(raw).digest() + PROOF_TAG


def wrap_proof(doc: Mapping, quote: bytes) -> str:
    return json.dumps({"proof": doc, "quote_b64": base64.b64encode(bytes(quote)).decode()},
                      sort_keys=True, separators=(",", ":"))


def unwrap_proof(text: str, verify_quote: R.QuoteCheck, *, coldkey: str) -> ProofV6:
    """A proof from the wire: its quote verifies (verify_quote: signature chain and approved
    measurement) and carries this document's report_data; ProofRefused otherwise."""
    if not isinstance(text, str) or len(text) > MAX_PROOF_JSON:
        raise ProofRefused("not a v6 proof")
    try:
        w = json.loads(text)
        doc, quote = w["proof"], base64.b64decode(w["quote_b64"], validate=True)
    except (ValueError, KeyError, TypeError):
        raise ProofRefused("a v6 proof is {proof, quote_b64}") from None
    try:
        data = verify_quote(quote)
    except Exception as e:  # noqa: BLE001 - any failure of the quote's own check refuses
        raise ProofRefused(f"the quote does not verify ({type(e).__name__})") from None
    if bytes(data)[:64] != proof_report_data(doc):
        raise ProofRefused("the quote is not over this proof")
    return parse_proof(doc, coldkey=coldkey)


def cost_nd(cost_pd: int) -> int:
    """Picodollars to nanodollars, rounded up (items.cost_nd_of_pd)."""
    return I.cost_nd_of_pd(int(cost_pd))


def check_proof(p: ProofV6, spec: X.ExamSpec, menu: M.MenuState, plan_sha256: str) -> None:
    """ProofRefused unless the proof counts for this epoch (module docstring)."""
    if p.epoch != spec.epoch:
        raise ProofRefused(f"the proof is for epoch {p.epoch}, not {spec.epoch}")
    if p.plan_sha256 != plan_sha256:
        raise ProofRefused("the proof is for another plan")
    ck = dict(spec.ring).get(p.hotkey)
    if ck is None:
        # presence: a hotkey outside the ring is assigned nothing
        if p.cells:
            raise ProofRefused("a hotkey outside the epoch's ring is assigned no cell")
        if not p.coldkey:
            raise ProofRefused("a presence proof needs its hotkey's coldkey")
        return
    if p.coldkey and p.coldkey != ck:
        raise ProofRefused("the hotkey's coldkey is not the ring's")
    exam, cov = X.assigned_cells(spec, p.hotkey)
    want = sorted(exam + cov)
    got = sorted((c.qid, c.entry) for c in p.cells)
    if got != want:
        raise ProofRefused(f"the proof's cells are not the {len(want)} the spec assigns it")
    for c in p.cells:
        e = menu.get(c.entry)
        if e is None:
            raise ProofRefused(f"cell entry {c.entry} is not on the menu")
        if c.cost_pd != c.prompt_tokens * e.price_in + c.completion_tokens * e.price_out:
            raise ProofRefused(f"cell {c.qid[:12]}/{c.entry}: the cost is not its attested "
                               "tokens at list prices")


def votes_of(p: ProofV6, spec: X.ExamSpec) -> list[tuple[X.Vote, str]]:
    """(vote, origin) for each of a counted proof's cells (none for a presence proof)."""
    ck = dict(spec.ring).get(p.hotkey)
    if ck is None:
        return []
    exam = set(X.assigned_cells(spec, p.hotkey)[0])
    out = []
    for c in p.cells:
        v = X.Vote(epoch=spec.epoch, qid=c.qid, entry=c.entry, hotkey=p.hotkey, coldkey=ck,
                   y=I.vote_units(c.y, c.cost_pd)[0], cost_nd=I.vote_units(c.y, c.cost_pd)[1],
                   completion_tokens=c.completion_tokens, failed=c.failed)
        out.append((v, ORIGIN_EXAM if (c.qid, c.entry) in exam else ORIGIN_COVERAGE))
    return out


# --- items by family -----------------------------------------------------------------------------


def items_by_family(spec: X.ExamSpec, idx: Mapping, x: str, y: str | None,
                    family_of: Mapping[str, str]) -> dict[str, list[int]]:
    """Head x's items against head y (or against B* when y is None), grouped by the
    question's family: exam.pair_items / exam.bstar_items, keeping each item's question."""
    out: dict[str, list[int]] = {}
    px = spec.picks.get(x, ())
    if y is None:
        if not spec.bstar:
            return out
        py = (spec.bstar,) * len(px)
        excl = frozenset({spec.owner(x)})
    else:
        py = spec.picks.get(y, ())
        excl = frozenset({spec.owner(x), spec.owner(y)})
    for i in range(min(len(px), len(py))):
        q = spec.questions[i][0]
        fam = family_of.get(q, "")
        if px[i] == py[i]:
            out.setdefault(fam, []).append(0)
            continue
        lx = X.cell_label(idx.get((q, px[i]), ()), excl)
        ly = X.cell_label(idx.get((q, py[i]), ()), excl)
        if lx is None or ly is None:
            continue
        out.setdefault(fam, []).append(I.item_of_cells(lx[0], lx[1], ly[0], ly[1]))
    return out


# --- the carried state ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Carry:
    """What one epoch hands the next."""

    seat: S.SeatState = field(default_factory=S.SeatState)
    coverage: S.Coverage = field(default_factory=S.Coverage)
    recipes: R.RecipeBook = field(default_factory=R.RecipeBook)
    published: R.PublishBook = field(default_factory=R.PublishBook)

    def to_dict(self) -> dict:
        return {"seat": S.to_dict(self.seat), "coverage": S.coverage_to_dict(self.coverage),
                "recipes": self.recipes.to_dict(), "published": self.published.to_dict()}

    @classmethod
    def from_dict(cls, d) -> Carry:
        if not isinstance(d, dict) or set(d) != {"seat", "coverage", "recipes", "published"}:
            raise ValueError("a v6 carry is {seat, coverage, recipes, published}")
        return cls(S.from_dict(d["seat"]), S.coverage_from_dict(d["coverage"]),
                   R.RecipeBook.from_dict(d["recipes"]), R.PublishBook.from_dict(d["published"]))


def initial_carry(first_epoch: int, pilot: Mapping[tuple[str, str], tuple[int, int]] | None
                  ) -> Carry:
    """The state before the first v6 epoch: an empty seat and B*'s window seeded with the
    pilot's labels (seat.seeded_coverage; empty with no pinned file)."""
    return Carry(seat=S.SeatState(epoch=int(first_epoch) - 1),
                 coverage=S.seeded_coverage(first_epoch, pilot or {}))


# --- one epoch -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class EpochInputs:
    epoch: int
    plan: object | None                         # plan.Plan, or None: a void epoch
    plan_sha256: str
    rows: Sequence[Released]                    # the plan's released rows (checked)
    proofs: Sequence[ProofV6]                   # quote-verified proofs, coldkeys filled
    uid_of_hotkey: Mapping[str, int]
    burn_uid: int
    epoch_start_unix: int = 0                   # the boundary block's time (recipe rounds)
    verify_quote: R.QuoteCheck | None = None


@dataclass(frozen=True)
class EpochResult:
    epoch: int
    void: bool
    carry: Carry
    weights: dict[int, Fraction]
    decision: S.Decision | None
    votes: tuple[tuple[X.Vote, str], ...]
    refused: dict[str, str]                     # hotkey -> why its proof did not count
    reveal: dict
    due_heads: tuple[str, ...]                  # heads to publish now (winner-only)
    served: tuple[tuple[str, str], ...] = ()    # counted proofs' (hotkey, coldkey), sorted
    recipe_refused: dict = field(default_factory=dict)   # hotkey -> why its recipe was not


def _uid_for(slot: S.Slot, proofs: Sequence[ProofV6], ck_of: Mapping[str, str],
             uid_of: Mapping[str, int], prefer: Mapping[str, str]) -> int | None:
    """The UID a paid slot is paid to: its head's committing hotkey when that hotkey
    served this epoch under the owner's coldkey, else the owner's serving hotkey with the
    lowest UID."""
    served = [p.hotkey for p in proofs if ck_of.get(p.hotkey) == slot.owner
              and p.hotkey in uid_of]
    if not served:
        return None
    hk = prefer.get(slot.head)
    if hk in served:
        return int(uid_of[hk])
    return min(int(uid_of[h]) for h in served)


def score(carry: Carry, inp: EpochInputs) -> EpochResult:
    """One v6 epoch (module docstring)."""
    epoch = int(inp.epoch)
    plan = inp.plan
    if plan is None:
        return _void(carry, inp, "no plan")
    spec: X.ExamSpec = plan.spec
    menu: M.MenuState = plan.menu
    if spec.epoch != epoch:
        return _void(carry, inp, "the plan is of another epoch")
    family_of = {r.qid: str(r.row.get("family", "")) for r in inp.rows}

    counted: list[ProofV6] = []
    refused: dict[str, str] = {}
    seen: set[str] = set()
    for p in sorted(inp.proofs, key=lambda p: p.hotkey):
        if p.hotkey in seen:
            refused[p.hotkey] = "two proofs from one hotkey"
            continue
        seen.add(p.hotkey)
        try:
            check_proof(p, spec, menu, inp.plan_sha256)
        except ProofRefused as e:
            refused[p.hotkey] = str(e)
            continue
        counted.append(p)
    counted = [p for p in counted if p.hotkey not in refused]
    ring = dict(spec.ring)
    ck_of = {p.hotkey: ring.get(p.hotkey) or p.coldkey for p in counted}
    live = frozenset(ck_of.values())
    tagged = [vo for p in counted for vo in votes_of(p, spec)]
    votes = [v for v, _o in tagged]
    idx = X.index_votes(spec, votes)

    # recipes: every contender's release, from a hotkey of the head's owner (step 2)
    book = carry.recipes
    plan_heads = {h.head: h for h in plan.heads}
    winners = frozenset(carry.published.due(epoch))
    verified: dict[str, R.RecipeBinding] = {}
    recipe_refused: dict[str, str] = {}
    for p in counted:
        h = p.head_sha256
        info = plan_heads.get(h)
        if p.recipe is None or info is None or ck_of.get(p.hotkey) != info.owner \
                or h in book.heads() or h in verified:
            continue
        if inp.verify_quote is None:
            recipe_refused[p.hotkey] = "no quote check configured"
            continue
        try:
            verified[h] = R.verify_release(p.recipe, head_sha256=h, hotkey=p.hotkey,
                                           seat_epoch_start_unix=int(inp.epoch_start_unix),
                                           verify_quote=inp.verify_quote,
                                           published_winners=winners)
        except R.RecipeRefused as e:
            recipe_refused[p.hotkey] = str(e)

    examined = frozenset(h for h, ps in spec.picks.items() if ps)
    contenders = [S.Contender(head=h.head, owner=h.owner,
                              first_commit_block=h.first_commit_block, hotkey=h.hotkey)
                  for h in plan.heads]
    ev = S.EpochEvidence(
        epoch=epoch,
        pair=lambda x, y: items_by_family(spec, idx, x, y, family_of),
        vs_bstar=lambda x: items_by_family(spec, idx, x, None, family_of),
        live_owners=live, recipe_ok=book.heads() | frozenset(verified), examined=examined,
        placed=frozenset(plan_heads))
    decision = S.decide(carry.seat, ev, contenders)
    prefer = {h: info.hotkey for h, info in plan_heads.items()}
    w = S.weights(decision, lambda s: _uid_for(s, counted, ck_of, inp.uid_of_hotkey, prefer),
                  burn_uid=inp.burn_uid)
    paid_heads = [s.head for s, ok in zip(decision.state.slots(), decision.paid)
                  if s is not None and ok]
    published = carry.published.record(epoch, paid_heads)
    keep = {s.head for s in decision.state.slots() if s is not None}
    for h in sorted(keep):
        if h in verified:
            book = book.add(epoch, verified[h])
    book = book.keep(keep)
    posted = {}
    for p in counted:
        b = book.get(p.head_sha256)
        if b is not None and p.recipe is not None and p.recipe.ciphertext \
                and p.recipe.binding == b and p.head_sha256 not in posted:
            try:
                R.check_ciphertext(p.recipe.ciphertext, b)
            except R.RecipeRefused:
                continue
            posted[p.head_sha256] = p.recipe.ciphertext
    coverage = S.add_coverage(carry.coverage, epoch, X.coverage_labels(spec, votes))
    new = Carry(seat=decision.state, coverage=coverage, recipes=book, published=published)
    result = EpochResult(epoch=epoch, void=False, carry=new, weights=w, decision=decision,
                         votes=tuple(tagged), refused=refused, reveal={},
                         due_heads=published.due(epoch),
                         served=tuple(sorted(ck_of.items())), recipe_refused=recipe_refused)
    doc = reveal_doc(result, inp, plan)
    doc["recipe_ciphertexts"] = {h: base64.b64encode(c).decode("ascii")
                                 for h, c in sorted(posted.items())}
    return replace(result, reveal=doc)


def _void(carry: Carry, inp: EpochInputs, why: str) -> EpochResult:
    epoch = int(inp.epoch)
    new = replace(carry, seat=S.replace_epoch(carry.seat, epoch))
    w = {int(inp.burn_uid): Fraction(1)}
    result = EpochResult(epoch=epoch, void=True, carry=new, weights=w, decision=None,
                         votes=(), refused={}, reveal={}, due_heads=carry.published.due(epoch))
    doc = reveal_doc(result, inp, None)
    doc["void_reason"] = why
    return replace(result, reveal=doc)


# --- the reveal ----------------------------------------------------------------------------------


def _emb_b64(emb) -> str:
    return base64.b64encode(np.ascontiguousarray(np.asarray(emb, dtype="<f4")).tobytes()
                            ).decode("ascii")


def reveal_doc(res: EpochResult, inp: EpochInputs, plan) -> dict:
    """The epoch's public reveal (published after its hold): everything the next state, the
    public dataset (v6/dataset.py) and fugal-core's follower read."""
    from fugal_subnet.benchmarks.slicer import epoch_id_for_block

    doc = {"format": REVEAL_FORMAT, "protocol_version": PROTOCOL, "epoch": res.epoch,
           "epoch_id": epoch_id_for_block(res.epoch), "void": res.void, "flagged": [],
           "plan_sha256": inp.plan_sha256 if plan is not None else None,
           "L_num": K.L_NUM, "L_den": K.L_DEN, "input_spec": K.INPUT_SPEC,
           "weights": {str(u): f"{f.numerator}/{f.denominator}"
                       for u, f in sorted(res.weights.items())},
           "carry": res.carry.to_dict(), "published_due": list(res.due_heads)}
    if plan is None:
        doc.update({"batch_id": None, "menu": None, "questions": [], "votes": [], "picks": {},
                    "seat": None, "proofs": [], "recipe_ciphertexts": {}})
        return doc
    spec = plan.spec
    doc["batch_id"] = plan.doc["batch_id"]
    doc["menu"] = M.to_dict(plan.menu)
    doc["questions"] = [{"row": dict(r.row), "emb_f32_b64": _emb_b64(r.emb)} for r in inp.rows]
    doc["votes"] = [{"qid": v.qid, "entry": v.entry, "hotkey": v.hotkey, "coldkey": v.coldkey,
                     "y": v.y, "cost_nd": v.cost_nd, "completion_tokens": v.completion_tokens,
                     "failed": v.failed, "origin": o}
                    for v, o in sorted(res.votes, key=lambda t: (t[0].qid, t[0].entry,
                                                                 t[0].hotkey))]
    prompt = {}
    for p in inp.proofs:
        for c in p.cells:
            prompt[(c.qid, c.entry, p.hotkey)] = c.prompt_tokens
    for v in doc["votes"]:
        v["prompt_tokens"] = prompt.get((v["qid"], v["entry"], v["hotkey"]), 0)
    doc["picks"] = {h: list(ps) for h, ps in sorted(spec.picks.items())}
    doc["exam_questions"] = [[q, n] for q, n in spec.questions]
    dec = res.decision
    holder = dec.state.holder if dec else None
    hk = {h.head: h.hotkey for h in plan.heads}

    def slot_doc(s):
        return None if s is None else {"head_sha256": s.head, "coldkey": s.owner,
                                       "hotkey": hk.get(s.head, "")}
    before = spec.holder
    items = []
    if before and spec.bstar:
        for (q, _n), e in zip(spec.questions, spec.picks.get(before, ())):
            items.append({"qid": q, "holder_entry": e, "b_star_entry": spec.bstar})
    doc["seat"] = {"holder": slot_doc(holder),
                   "history": [slot_doc(s) for s in (dec.state.history if dec else ())],
                   "event": dec.event if dec else None, "paid": list(dec.paid) if dec else [],
                   "b_star": spec.bstar, "L_num": K.L_NUM, "L_den": K.L_DEN,
                   "exam_holder": before or None, "items": items,
                   "evidence": dec.evidence if dec else {}}
    doc["proofs"] = [{"hotkey": p.hotkey, "coldkey": p.coldkey, "head_sha256": p.head_sha256,
                      "results_sha256": p.results_sha256,
                      "counted": p.hotkey not in res.refused,
                      "refused": res.refused.get(p.hotkey),
                      "recipe_refused": res.recipe_refused.get(p.hotkey)}
                     for p in sorted(inp.proofs, key=lambda p: p.hotkey)]
    return doc


def carry_from_reveal(doc: Mapping) -> Carry:
    """The state after the reveal's epoch: what a node resumes from (reveals alone)."""
    if not isinstance(doc, Mapping) or doc.get("format") != REVEAL_FORMAT:
        raise ValueError("not a v6 reveal")
    return Carry.from_dict(doc["carry"])


def reveal_bytes(doc: Mapping) -> bytes:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def serving_uids(uid_of_hotkey: Mapping[str, int], hotkeys: Iterable[str]) -> dict[str, int]:
    return {h: int(uid_of_hotkey[h]) for h in hotkeys if h in uid_of_hotkey}


def menu_window_inputs(menu: M.MenuState, vote_window: Iterable[X.Vote],
                       specs: Iterable[X.ExamSpec]) -> tuple[dict, dict, dict]:
    """(holder_picks, health, out_means) for the next plan's menu step, from the trailing
    epochs' votes (HEALTH_WINDOW_EPOCHS) and specs (DISPLACE_WINDOW_EPOCHS)."""
    vs = list(vote_window)
    return (X.holder_pick_counts(specs), M.health_from_votes(vs, menu.ids()),
            M.out_means_from_votes(vs))
