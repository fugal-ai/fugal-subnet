"""A synthetic protocol v5 world for the seat's tests and attack cases
(fugal_subnet/seat_v5.py; tests/test_seat_v5.py).

Each exam question has one latent difficulty u in [0, 1). A head with
accuracy a answers it correctly when u < a, except on a share `noise` of the
questions, where it draws its own outcome from its own seed: so two heads of
equal accuracy disagree on some questions and agree on the rest, and a
head's edge over another is set by construction rather than by luck. B*,
the best single model, is a head like any other. Costs are left out (items
are accuracy differences only): the item of x over y on a question is
100 x (correct_x - correct_y) S-points, in seat_bound units.
"""
from __future__ import annotations

import dataclasses
import hashlib

import numpy as np

from fugal_subnet import seat_v5

UNIT = seat_v5.UNITS_PER_POINT
STRATA = ("knowledge", "trivia", "medical")


def hash_of(name: str) -> str:
    return hashlib.sha256(f"seat-v5-world:{name}".encode()).hexdigest()


@dataclasses.dataclass
class Head:
    name: str
    coldkey: str
    block: int
    accuracy: float
    noise: float = 0.2
    seed: int = 0
    standing: bool = True
    memo_refused: bool = False
    live: bool = True
    copy: bool = False
    predecessor: str | None = None
    # v5.1: how many exam questions carry this head's picks (None: all of
    # them; 0: a head with no items yet), and its tie key.
    questions: int | None = None
    tie: str = ""
    # v0.12.0: a format-2 (hidden-layer) head (seat_v5.SeatRules.v2_trial_until)
    v2: bool = False

    @property
    def hash(self) -> str:
        return hash_of(self.name)

    def contender(self) -> seat_v5.Contender:
        return seat_v5.Contender(
            head=self.hash, coldkey=self.coldkey, hotkey=f"hk-{self.name}",
            first_commit_block=self.block, standing=self.standing,
            memo_refused=self.memo_refused, predecessor=self.predecessor,
            live=self.live, copy=self.copy, tie=self.tie, v2=self.v2)


class World:
    def __init__(self, *, questions: int = 6000, baseline_accuracy: float = 0.70, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n = questions
        self.u = rng.random(questions)
        self.stratum = [STRATA[i % len(STRATA)] for i in range(questions)]
        self.heads: dict[str, Head] = {}
        self.baseline = Head("B*", "ck-baseline", 0, baseline_accuracy, seed=10_000 + seed)
        self._correct: dict[str, np.ndarray] = {}

    def add(self, head: Head) -> Head:
        self.heads[head.hash] = head
        return head

    def correct(self, head: Head) -> np.ndarray:
        if head.hash not in self._correct:
            rng = np.random.default_rng(int(hashlib.sha256(
                f"{head.name}:{head.seed}".encode()).hexdigest()[:8], 16))
            own = rng.random(self.n)
            redraw = rng.random(self.n) < head.noise
            c = np.where(redraw, own < head.accuracy, self.u < head.accuracy)
            self._correct[head.hash] = c.astype(np.int64)
        return self._correct[head.hash]

    def _head(self, h: str) -> Head:
        return self.baseline if h == self.baseline.hash else self.heads[h]

    def items(self, x: str, y: str) -> dict[str, list[int]]:
        hx, hy = self._head(x), self._head(y)
        d = (self.correct(hx) - self.correct(hy)) * 100 * UNIT
        k = min(self.n if h.questions is None else int(h.questions) for h in (hx, hy))
        out: dict[str, list[int]] = {s: [] for s in STRATA}
        for s, v in zip(self.stratum[:k], d.tolist()[:k]):
            out[s].append(int(v))
        return out

    def baseline_items(self, x: str) -> dict[str, list[int]]:
        return self.items(x, self.baseline.hash)

    def decide(self, state: seat_v5.SeatStateV5, epoch: int = 100,
               order: list[str] | None = None,
               rules: seat_v5.SeatRules = seat_v5.RULES_V5) -> seat_v5.SeatDecisionV5:
        heads = [self.heads[h] for h in (order or list(self.heads))]
        return seat_v5.decide(state, epoch, [h.contender() for h in heads],
                              self.items, self.baseline_items, rules=rules)


# --- protocol v5.2: an epoch-level world (v5_epoch.score_epoch) -----------------------------
#
# The seat above is fed items directly. v5.2's rules (the timeout rule and its
# corroboration, the clean window, the bar, same-picks files, burning empty
# seats) live in how the items and B*'s table are read from the epoch's
# records, so these cases run whole epochs: each epoch's proofs become votes
# through v5_epoch.votes_from_proof, the spec of epoch e + SPEC_LAG is built
# from the seat just decided (exam_v5.build_spec), and v5_epoch.score_epoch
# decides the seat.
#
# Entries have one accuracy per stratum (a question's stratum is its index
# mod 3). A question has a latent difficulty u; an entry answers it when
# u < its accuracy, except on a share NOISE of (question, entry) pairs where
# it draws on its own. A head is a pick function of the question id.

Y_FULL = 10_000
NOISE = 0.2


def _unit(*parts) -> float:
    d = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(d[:8], "big") / 2.0 ** 64


def stratum_of(qid: str) -> str:
    return STRATA[int(qid.rsplit("-", 1)[1]) % len(STRATA)]


def published_epoch(qid: str) -> int:
    """The epoch whose reveal first publishes a question: its exam's (q<e>-j)
    or its coverage epoch's (c<e>-k)."""
    return int(qid[1:].split("-", 1)[0])


@dataclasses.dataclass
class EHead:
    name: str
    coldkey: str
    commit_epoch: int
    pick: object                        # question id -> entry id
    until: int | None = None            # last epoch it is served (None: always)

    @property
    def hash(self) -> str:
        return hash_of(self.name)

    def served(self, epoch: int) -> bool:
        return self.commit_epoch <= epoch and (self.until is None or epoch <= self.until)


class EpochWorld:
    """Whole v5 epochs at v5.1's rules, with v5.2's from `v52_from` (None:
    v5.2 off). `behaviour(epoch, coldkey, entry, qid)` says how a voter's call
    ends: "answer" (default), "timeout" (runs to the deadline) or "refuse"
    (fails after about a second). `perturb` feeds every list in reverse."""

    def __init__(self, accuracy, *, voters: int = 9, questions: int = 120,
                 cover: int = 40, cover_voters: int = 3, start: int = 1000,
                 v52_from: int | None = 1000, seed: int = 0, cost_nd=None,
                 behaviour=None, perturb: bool = False):
        from fugal_subnet import seat_v5, v5_rules

        self.bpe = v5_rules.BLOCKS_PER_EPOCH
        self.acc = {e: tuple(a) for e, a in accuracy.items()}
        self.cost = dict(cost_nd or {e: 1000 for e in self.acc})
        self.menu = sorted(self.acc)
        self.start_menu = tuple(self.menu)
        self.voters = [(f"hk-v{i}", f"ck-v{i}") for i in range(voters)]
        self.questions, self.cover, self.cover_voters = questions, cover, cover_voters
        self.seed, self.epoch, self.perturb = seed, start, perturb
        self.behaviour = behaviour or (lambda e, ck, entry, q: "answer")
        self.v51_block = (start - 10) * self.bpe
        # v5.1.1 too (dense coverage's reading of B*'s votes: one item per cell)
        self.v511_block = self.v51_block
        self.v52_block = None if v52_from is None else v52_from * self.bpe
        self.heads: dict[str, EHead] = {}
        self.state = seat_v5.SeatStateV5()
        self.book: dict = {}
        self.records: list = []
        self.specs: dict[int, tuple] = {}
        self.log: list = []

    def fed(self, xs):
        xs = list(xs)
        return list(reversed(xs)) if self.perturb else xs

    def add(self, head: EHead) -> EHead:
        self.heads[head.hash] = head
        return head

    def right(self, q: str, entry: str) -> bool:
        a = self.acc[entry][STRATA.index(stratum_of(q))]
        if _unit(self.seed, "noise", q, entry) < NOISE:
            return _unit(self.seed, "own", q, entry) < a
        return _unit(self.seed, "u", q) < a

    def _result(self, epoch, ck, q, entry, exam):
        from types import SimpleNamespace

        how = self.behaviour(epoch, ck, entry, q)
        failed = how != "answer"
        latency = {"answer": 20_000, "timeout": 600_000, "refuse": 900}[how]
        return SimpleNamespace(
            question_id=q, routed_model=entry, exam=exam, failed=failed,
            y=0 if failed else (Y_FULL if self.right(q, entry) else 0),
            latency_ms=latency, not_started=None, provider_cost=None, cost_usd=0.0,
            prompt_tokens=0 if failed else self.cost[entry], completion_tokens=0)

    def step(self):
        """Run one epoch; returns its v5_epoch.V5Result."""
        from types import SimpleNamespace

        from fugal_subnet import exam_v5, seat_v5, v5_epoch

        e = self.epoch
        spec, costs = self.specs.pop(e, (None, {}))
        hk_ck = dict(self.voters)
        calls: dict[str, list] = {hk: [] for hk, _ck in self.voters}
        if spec is not None:
            for (q, entry), hks in sorted(spec.assignment.items()):
                for hk in hks:
                    calls[hk].append(self._result(e, hk_ck[hk], q, entry, True))
        for k in range(self.cover):
            q = f"c{e}-{k}"
            for entry in self.menu:
                for i in range(self.cover_voters):
                    hk, ck = self.voters[(k + i) % len(self.voters)]
                    calls[hk].append(self._result(e, ck, q, entry, False))
        prices = {m: (1000, 0) for m in self.menu}          # 1 nd per prompt token
        ran = {m: (4000, 1000 * self.cost[m]) for m in self.menu}
        votes, cover = [], []
        for hk, ck in self.voters:
            ex, co = v5_epoch.votes_from_proof(
                e, SimpleNamespace(hotkey=hk, results=calls[hk]), ck, prices=prices, ran=ran,
                v52_block=self.v52_block)
            votes += ex
            cover += co
        record = v5_epoch.EpochRecord(
            e, spec, dict(costs), tuple(self.fed(votes)), tuple(self.fed(cover)),
            frozenset(v5_epoch.implausible(
                votes, var_factor=v5_epoch.IMPLAUSIBLE_VAR_FACTOR_V5_1)))
        served = self.fed([v5_epoch.Served(h.hash, 100 + i, f"hk-{h.name}", h.coldkey,
                                           h.commit_epoch * self.bpe + 1)
                           for i, h in enumerate(sorted(self.heads.values(),
                                                        key=lambda h: h.name))
                           if h.served(e)])

        def tie_of(head, hotkey, block):
            return hashlib.sha256(f"{self.seed}|tie|{head}|{hotkey}|{block}".encode()).hexdigest()

        res = v5_epoch.score_epoch(
            epoch=e, state=self.state, heads=self.book, record=record,
            window=self.fed(self.records), served=served, full_entries=self.fed(self.menu),
            stratum_of=stratum_of, burn_uid=0, first_published=published_epoch,
            v51_block=self.v51_block, nonce=f"{self.seed}:{e}".encode(), tie_of=tie_of,
            window_rules=v5_epoch.WindowRules(e, self.v51_block, v511_block=self.v511_block,
                                              v52_block=self.v52_block),
            v511_block=self.v511_block, v52_block=self.v52_block, v52_start=self.start_menu)
        # the exam of e + SPEC_LAG, from the seat as just decided
        rules = seat_v5.rules_for(e, self.v51_block)
        chosen = seat_v5.select(v5_epoch.contenders(res.heads, served, e), res.decision.holder,
                                fallback=res.decision.fallback, rules=rules)
        target = e + v5_epoch.SPEC_LAG
        pool = [f"q{target}-{j}" for j in range(self.questions)]
        picks = {c.head: [self.heads[c.head].pick(q) for q in pool]
                 for c in chosen if c.head in self.heads}
        nxt = exam_v5.build_spec(target, f"{self.seed}:{target}".encode(), picks, self.menu,
                                 pool, self.voters, res.spec_baseline,
                                 owners={h: self.heads[h].coldkey for h in picks}, v51=True)
        self.specs[target] = (nxt, dict(self.cost))
        self.state, self.book = res.decision.state, res.heads
        self.records.append(record)
        self.log.append(res)
        self.epoch += 1
        return res

    def name(self, h: str | None) -> str | None:
        return None if h is None else self.heads[h].name if h in self.heads else h[:8]

    def paid_uids(self, res) -> set[int]:
        return {u for u, w in zip(res.uids, res.weights) if u != 0 and w > 0}


def _by_stratum(table: dict):
    """A pick function: entry table[stratum of q]."""
    return lambda q: table[stratum_of(q)]


# --- v5.2 attack cases (each returns (held, detail)); the runner is
# run_miner_attacks (`SEAT_V52_ATTACKS`).


def _noop_loop(w: EpochWorld, old_pick, *, epochs: int, near: int, lead: int):
    """Run `w`, the attacker re-committing a file with the holder's picks each
    time the holder's own count against the bar reaches `near`: it stops
    serving the holder's file then and serves the new one `lead` epochs later.
    Returns per epoch (decision, paid to the attacker, its twin groups)."""
    from fugal_subnet import v5_epoch

    out, k, due = [], 0, None
    for _ in range(epochs):
        if due is not None and w.epoch >= due:
            k += 1
            w.add(EHead(f"noop-{k}", "ck-att", w.epoch, old_pick))
            due = None
        res = w.step()
        d = res.decision
        names = sorted(w.heads.values(), key=lambda h: h.name)
        att = {100 + i for i, h in enumerate(names) if h.coldkey == "ck-att"}
        clean = [r.spec for r in w.records
                 if r.spec is not None and r.epoch * w.bpe >= (w.v52_block or 0)]
        out.append((d, bool(w.paid_uids(res) & att), v5_epoch.twins(clean, res.heads)))
        n = d.evidence.get("heads", {}).get(d.holder or "", {}).get(
            "paid_vs_baseline", {}).get("n", 0)
        held = w.heads.get(d.holder or "")
        if due is None and held is not None and held.name != "fallback" and n >= near:
            held.until = w.epoch - 1
            due = w.epoch + lead
    return out, k


def atk_v52_noop_recommit_loop():
    """The holder serves a file with the same picks as its fallback and
    re-commits it each time its own count nears N_MIN, so that it is paid
    through the fallback (proven, in the case seen live, against an easier
    bar of the past). From v5.2 the bar is today's (a strong entry the file
    does not beat) and the same-picks file keeps the fallback's count: the
    attacker is never paid."""
    from fugal_subnet import seat_v5

    acc = {"m/weak": (0.55, 0.55, 0.55), "m/strong": (0.86, 0.86, 0.86)}
    w = EpochWorld(acc, start=1000, v52_from=1000, seed=11)
    pick = _by_stratum({"knowledge": "m/weak", "trivia": "m/strong", "medical": "m/weak"})
    fb = w.add(EHead("fallback", "ck-att", 990, pick, until=1000))
    h0 = w.add(EHead("noop-0", "ck-att", 995, pick))
    w.state = seat_v5.SeatStateV5(h0.hash, 995, (), fb.hash)
    out, k = _noop_loop(w, pick, epochs=30, near=seat_v5.N_MIN_V5_1 - 250, lead=0)
    paid = sum(p for _d, p, _t in out)
    twinned = any(fb.hash in t.get(h0.hash, ()) for _d, _p, t in out)
    return paid == 0 and twinned, (f"{k} re-commits; the no-op shared the fallback's count: "
                                   f"{twinned}; attacker paid in {paid}/{len(out)} epochs")


def atk_v52_noop_of_unproven_holder():
    """The holder's file is worse than its fallback (not yet shown so) and it
    re-commits that file each time its count nears N_MIN, to restart the
    count and stay paid through the fallback. The old file is still standing
    when the new one appears, so a spec holds both: the new file keeps the
    old one's count and is reverted from when shown worse than the bar."""
    from fugal_subnet import seat_v5

    acc = {"m/weak": (0.55, 0.55, 0.55), "m/strong": (0.80, 0.80, 0.80),
           "m/k": (0.95, 0.50, 0.50)}
    w = EpochWorld(acc, start=1000, v52_from=1000, seed=12)
    good = _by_stratum({"knowledge": "m/k", "trivia": "m/strong", "medical": "m/strong"})
    meh = _by_stratum({"knowledge": "m/strong", "trivia": "m/strong", "medical": "m/weak"})
    fb = w.add(EHead("fallback", "ck-att", 990, good))
    h0 = w.add(EHead("unproven", "ck-att", 995, meh))
    w.state = seat_v5.SeatStateV5(h0.hash, 995, (), fb.hash)
    out, k = _noop_loop(w, meh, epochs=24, near=seat_v5.N_MIN_V5_1 - 400, lead=0)
    reverted = [d.epoch for d, _p, _t in out if d.event == "revert"]
    twinned = any(len(t) >= 2 for _d, _p, t in out)
    last = out[-1][0]
    held = k >= 1 and twinned and bool(reverted) and last.holder == fb.hash
    return held, (f"{k} re-commits; twins found: {twinned}; reverted at {reverted}; "
                  f"holder at the end: {w.name(last.holder)}")


def atk_v52_noop_after_withdrawal():
    """The residual of the loop above: the attacker stops serving the old file
    STANDING_EPOCHS epochs before the new one appears, so no spec holds both
    and the new file's count restarts. The holder is then unpaid while
    offline, and paid otherwise only through its own or its fallback's proof
    against today's bar (the owner's rule: "a router that, or whose previous
    file, beats today's bar")."""
    from fugal_subnet import seat_v5, v5_epoch

    acc = {"m/weak": (0.55, 0.55, 0.55), "m/strong": (0.80, 0.80, 0.80),
           "m/k": (0.95, 0.50, 0.50)}
    w = EpochWorld(acc, start=1000, v52_from=1000, seed=12)
    good = _by_stratum({"knowledge": "m/k", "trivia": "m/strong", "medical": "m/strong"})
    meh = _by_stratum({"knowledge": "m/strong", "trivia": "m/strong", "medical": "m/weak"})
    fb = w.add(EHead("fallback", "ck-att", 990, good))
    h0 = w.add(EHead("unproven", "ck-att", 995, meh))
    w.state = seat_v5.SeatStateV5(h0.hash, 995, (), fb.hash)
    out, k = _noop_loop(w, meh, epochs=30, near=seat_v5.N_MIN_V5_1 - 400,
                        lead=v5_epoch.STANDING_EPOCHS)
    bad = 0
    for d, paid, _t in out:
        if not paid:
            continue
        h = d.evidence["heads"].get(d.holder, {})
        own = h.get("paid_vs_baseline", {}).get("passes")
        via = h.get("paid_through_fallback", {}).get("passes")
        bad += 0 if (own or via) else 1
    paid = sum(p for _d, p, _t in out)
    return k >= 1 and bad == 0, (f"{k} re-commits; paid in {paid}/{len(out)} epochs, "
                                 f"{bad} of them without a proof against today's bar")


def _table_accuracy(w: EpochWorld, entry: str):
    res = w.log[-1]
    t = res.reveal["baseline_v5"]["table"].get(entry)
    return None if t is None else t["accuracy"]


def atk_v52_timeout_saboteur():
    """One coldkey, then three cheap coldkeys, run every call of a rival's
    entry into the deadline so the entry reads as failing. A lone or minority
    timeout is not corroborated: the entry reads as its honest callers see it."""
    from fractions import Fraction

    acc = {"m/rival": (0.80, 0.80, 0.80), "m/other": (0.70, 0.70, 0.70)}

    def run(saboteurs: set[str], v52: bool):
        def behaviour(e, ck, entry, q):
            return "timeout" if ck in saboteurs and entry == "m/rival" else "answer"
        # dense coverage as it runs live: one call per (question, entry) cell
        w = EpochWorld(acc, voters=9, cover=180, cover_voters=1, start=1000,
                       v52_from=1000 if v52 else None, seed=13, behaviour=behaviour)
        for _ in range(3):
            w.step()
        return Fraction(_table_accuracy(w, "m/rival"))

    honest = run(set(), True)
    one = run({"ck-v3"}, True)
    three = run({"ck-v1", "ck-v4", "ck-v7"}, True)
    before = run({"ck-v1", "ck-v4", "ck-v7"}, False)
    # with the timeouts dropped the entry is read on its honest callers' answers
    # alone: within noise of the honest reading, and far above v5.1's
    held = abs(one - honest) < Fraction(5, 100) and abs(three - honest) < Fraction(5, 100) \
        and before < honest - Fraction(15, 100)
    return held, (f"rival accuracy honest {float(honest):.3f}, one saboteur "
                  f"{float(one):.3f}, three {float(three):.3f}; v5.1 with three "
                  f"{float(before):.3f}")


def atk_v52_bar_flip_flop():
    """Two near-equal entries alternate at the top of B*'s table from epoch to
    epoch. The bar is set once and does not flip (each flip would restart
    every count against it)."""
    acc = {"m/a": (0.80, 0.80, 0.80), "m/b": (0.802, 0.80, 0.80), "m/c": (0.6, 0.6, 0.6)}
    w = EpochWorld(acc, cover=60, cover_voters=3, start=1000, v52_from=1000, seed=14)
    bars, tops = [], []
    for _ in range(24):
        res = w.step()
        bars.append(res.decision.state.bar)
        tops.append(res.reveal["baseline_v5"]["entry"])
    changes = sum(1 for a, b in zip(bars, bars[1:]) if a != b and a is not None)
    top_changes = sum(1 for a, b in zip(tops, tops[1:]) if a != b)
    return changes == 0 and bars[-1] is not None, (
        f"top changed {top_changes} times, bar changed {changes} times after it was set")


def atk_v52_refusing_majority():
    """Six of nine coldkeys have their calls to an entry refused (an account
    or provider gate, not the model). From v5.2 a refusal is no vote, so the
    entry is no longer marked wrong; under v5.1 it read as failing."""
    from fractions import Fraction

    acc = {"m/gated": (0.82, 0.82, 0.82), "m/other": (0.70, 0.70, 0.70)}
    refusing = {f"ck-v{i}" for i in range(6)}

    def run(v52: bool, gate: bool = True):
        def behaviour(e, ck, entry, q):
            return "refuse" if gate and ck in refusing and entry == "m/gated" else "answer"
        w = EpochWorld(acc, voters=9, cover=180, cover_voters=1, start=1000,
                       v52_from=1000 if v52 else None, seed=15, behaviour=behaviour)
        for _ in range(4):
            w.step()
        return Fraction(_table_accuracy(w, "m/gated"))

    honest, now, before = run(True, gate=False), run(True), run(False)
    return abs(now - honest) < Fraction(1, 10) and before < honest - Fraction(3, 10), (
        f"gated entry accuracy {float(now):.3f}, ungated {float(honest):.3f} "
        f"(v5.1 gated: {float(before):.3f})")


SEAT_V52_ATTACKS = [
    ("v5.2 seat: a no-op file re-committed near N_MIN", atk_v52_noop_recommit_loop,
     "stay paid through an old fallback on an easier bar", "I3"),
    ("v5.2 seat: no-op loop of an unproven holder", atk_v52_noop_of_unproven_holder,
     "restart a worse file's count to stay paid through the fallback", "I3"),
    ("v5.2 seat: no-op loop, old file withdrawn first", atk_v52_noop_after_withdrawal,
     "be paid without a proof against today's bar", "I3"),
    ("v5.2 labels: timeouts on a rival's entry", atk_v52_timeout_saboteur,
     "mark a rival's entry wrong by running its calls into the deadline", "I4"),
    ("v5.2 seat: near-equal entries alternate", atk_v52_bar_flip_flop,
     "reset every count by making the bar flip", "I3"),
    ("v5.2 labels: a refusing majority", atk_v52_refusing_majority,
     "mark an entry wrong because most accounts are refused", "I4"),
]


def determinism_v52(seed: int, perturb: bool = False) -> list:
    """A v5.2 determinism stage (scripts/check_determinism.py registers it as
    `v52_epoch`): twelve epochs of an EpochWorld from one epoch before the
    v5.2 block, with a timeout saboteur, a refusing coldkey, a holder with a
    fallback and a same-picks file, and the rebuild from the reveals. Under
    `perturb` every list (votes, coverage, window, served, menu) is fed in
    reverse; the output must not change."""
    from fugal_subnet import seat_v5, v5_epoch

    acc = {"m/weak": (0.55, 0.60, 0.50), "m/strong": (0.80, 0.78, 0.82),
           "m/k": (0.95, 0.50, 0.55)}

    def behaviour(e, ck, entry, q):
        if ck == "ck-v2" and entry == "m/k":
            return "timeout"
        if ck == "ck-v5" and entry == "m/strong" and _unit(seed, "gate", q) < 0.5:
            return "refuse"
        return "answer"

    w = EpochWorld(acc, voters=7, questions=60, cover=63, cover_voters=1, start=1000,
                   v52_from=1001, seed=seed, behaviour=behaviour, perturb=perturb)
    good = _by_stratum({"knowledge": "m/k", "trivia": "m/strong", "medical": "m/strong"})
    fb = w.add(EHead("fallback", "ck-h", 990, good))
    h0 = w.add(EHead("holder", "ck-h", 995, good, until=1004))
    w.add(EHead("same-picks", "ck-h", 1004, good))
    w.add(EHead("challenger", "ck-c", 996, _by_stratum(
        {"knowledge": "m/k", "trivia": "m/weak", "medical": "m/strong"})))
    w.state = seat_v5.SeatStateV5(h0.hash, 995, (), fb.hash)
    out, reveals = [], {}
    for _ in range(12):
        e = w.epoch
        spec = w.specs.get(e)
        res = w.step()
        reveals[e] = res.reveal
        if spec is not None:
            reveals[e - v5_epoch.SPEC_LAG] = {**reveals.get(e - v5_epoch.SPEC_LAG, {}),
                                              **v5_epoch.spec_reveal(*spec)}
        out.append({"epoch": e, "reveal": v5_epoch._jsonable(res.reveal),
                    "weights": [list(map(int, res.uids)), [repr(float(x)) for x in res.weights]],
                    "baseline": res.baseline, "spec_baseline": res.spec_baseline})
    seat, book, recs = v5_epoch.rebuild(reveals, w.epoch - 1)
    if seat != w.state:
        raise ValueError("the v5.2 seat state does not rebuild from its reveal")
    out.append({"rebuilt": [seat.to_reveal(), {h: f.to_reveal() for h, f in book.items()},
                            [r.to_reveal() for r in recs]]})
    return out
