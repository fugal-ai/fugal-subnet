"""A fake v6 world for the tests: a menu, a batch of rows, operators with TDs that answer
their assigned cells from a hidden truth table, heads that route by question family, and the
root's plan at every cutoff. $0: no model, no chain, no network. Pure functions of seeds."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from fugal_subnet.v6 import batch as B
from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import epoch as EP
from fugal_subnet.v6 import menu as M
from fugal_subnet.v6 import plan as P
from fugal_subnet.v6 import recipe as R
from fugal_subnet.v6 import seat as S

FAMILIES = ("tool", "chat")
TOKENS = 200
BPE = 360                     # finney's blocks per epoch


def listed(model, price_in, price_out, live=True):
    return M.Listing(model=model, live=live, price_in=price_in, price_out=price_out,
                     context_length=200_000, tools=True, reasoning=True)


def _u01(*parts) -> float:
    h = hashlib.sha256("\x00".join(parts).encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


@dataclass
class World:
    """`truth[entry][family]`: P(right). Rows alternate families. Operators: (hotkey,
    coldkey); `heads`: head -> (owner coldkey, hotkey, commit block, {family: entry})."""

    truth: dict
    listing: dict
    menu: M.MenuState
    operators: list
    heads: dict = field(default_factory=dict)
    proposals: dict = field(default_factory=dict)      # hotkey -> (entry, block)
    n_rows: int = 200_000
    batch_key: str = ""
    cursor: int = 0
    carry: EP.Carry = None
    revealed: EP.Carry = None                           # the carry before the last epoch
    releases: dict = field(default_factory=dict)        # ciphertext sha -> fake release
    plans: dict = field(default_factory=dict)
    results: dict = field(default_factory=dict)
    specs: list = field(default_factory=list)
    vote_window: list = field(default_factory=list)
    drop: set = field(default_factory=set)              # coldkeys that serve no proof
    recipe_for: set = field(default_factory=set)        # heads whose TD sends a release
    late: dict = field(default_factory=dict)            # head -> block committed (after cutoff)

    # --- rows -------------------------------------------------------------------------------
    def row(self, i: int) -> B.Released:
        fam = FAMILIES[i % len(FAMILIES)]
        qid = hashlib.sha256(f"q{i}".encode()).hexdigest()
        emb = np.zeros(K.EMB_DIM, dtype=np.float32)
        emb[FAMILIES.index(fam)] = 1.0
        row = {"qid": qid, "family": fam, "source": "generated",
               "messages": [{"role": "user", "content": f"question {i}"}], "tools": [],
               "grader": {"kind": "exact", "answer": "x", "normalize": "text"},
               "in_tokens": TOKENS}
        return B.Released(index=i, row=row, emb=emb, salt=B.row_salt(b"sim", i))

    def rows_of(self, idx):
        return [self.row(i) for i in idx]

    # --- the cutoff read ------------------------------------------------------------------
    def read(self, epoch: int) -> P.CutoffRead:
        block = P.cutoff_block(epoch, BPE)
        bh = hashlib.sha256(f"block{block}".encode()).hexdigest()
        commits = []
        for hk, ck in self.operators:
            head, hblock = "", 0
            for h, (own, hhk, cb, _pol) in self.heads.items():
                if hhk == hk and cb <= block and (not head or cb > hblock):
                    head, hblock = h, cb
            prop = self.proposals.get(hk)
            second = ""
            if prop is not None and prop[1] <= block:
                second = P.propose_field(prop[0])
                hblock = max(hblock, prop[1])
            if head or second:
                commits.append(P.Commit(hotkey=hk, coldkey=ck, block=hblock or 1, head=head,
                                        second=second))
        return P.CutoffRead(epoch=epoch, block=block, block_hash=bh, commits=tuple(commits))

    def picks(self, head, rows, menu):
        pol = self.heads[head][3]
        ids = set(menu.ids())
        out = []
        for r in rows:
            e = pol.get(r.row["family"])
            out.append(e if e in ids else (pol.get("*") if pol.get("*") in ids else None))
        return out

    def ring(self):
        return tuple(sorted((hk, ck) for hk, ck in self.operators if ck not in self.drop))

    # --- one epoch ------------------------------------------------------------------------
    def plan_for(self, epoch: int) -> P.Built:
        read = self.read(epoch)
        if self.revealed is None:
            self.revealed = self.carry
        seat = self.revealed.seat
        heads = P.contenders(
            read, seat,
            owner_of=lambda h: (self.heads[h][0], self.heads[h][1]) if h in self.heads else None,
            first_block_of=lambda h: self.heads[h][2] if h in self.heads else None,
            is_copy=lambda ck, h, hk: h in self.heads and self.heads[h][0] != ck,
            have=lambda h: h in self.heads, recipes=self.revealed.recipes)
        hp, health, outs = EP.menu_window_inputs(self.menu, self.vote_window,
                                                 self.specs[-K.DISPLACE_WINDOW_EPOCHS:])
        inp = P.PlanInputs(menu=self.menu, listing=self.listing, holder_picks=hp,
                           health=health, out_means={}, seat=seat,
                           coverage=self.carry.coverage, ring=self.ring(), batch_id="sim",
                           recipes=self.revealed.recipes,
                           batch_count=self.n_rows, batch_key=self.batch_key,
                           cursor=self.cursor)
        return P.build(read, inp, heads, self.rows_of, self.picks), inp, read, heads

    def answer(self, qid, entry, fam):
        # one uniform per question: an entry better on a family is right wherever a worse
        # one is (labels coupled across entries, as real difficulty is)
        p = self.truth[entry.split("@")[0]][fam]
        return 1 if _u01("y", qid) < p else 0

    def proofs(self, built: P.Built, epoch: int):
        spec, menu = built.spec, built.menu
        fam = {r.qid: r.row["family"] for r in self.rows_of(built.doc["drawn"])}
        out = []
        hints = {h[0]: h[5] for h in built.doc["heads"]}
        for hk, ck in spec.ring:
            if ck in self.drop:
                continue
            exam, cov = EP.X.assigned_cells(spec, hk)
            cells = []
            for q, e in sorted(exam + cov):
                ent = menu.get(e)
                y = self.answer(q, e, fam[q])
                pt, ct = TOKENS, ent.out_mean // 1000
                cells.append(EP.Cell(qid=q, entry=e, failed=False, y=y,
                                     answer_sha256="0" * 64, prompt_tokens=pt,
                                     completion_tokens=ct,
                                     cost_pd=pt * ent.price_in + ct * ent.price_out,
                                     upstream="gateway", latency_ms=1))
            served = next((h for h, v in self.heads.items() if v[1] == hk), "0" * 64)
            rec = None
            if served in self.recipe_for and served in hints:
                if hints[served] and hints[served] in self.releases:
                    rec = self.releases[hints[served]]           # the recorded one, with its ct
                else:
                    full = fake_release(served, hk, epoch)
                    self.releases[full.binding.ciphertext_sha256] = full
                    rec = R.RecipeRelease(full.binding, full.quote)   # no ciphertext yet
            out.append(EP.ProofV6(epoch=epoch, plan_sha256=built.plan_hash(), hotkey=hk,
                                  head_sha256=served, cells=tuple(cells),
                                  results_sha256=EP.results_sha256(cells), recipe=rec,
                                  coldkey=ck))
        return out

    def step(self, epoch: int) -> EP.EpochResult:
        built, _inp, _read, _heads = self.plan_for(epoch)
        self.plans[epoch] = built
        self.menu = built.menu
        rows = self.rows_of(built.doc["drawn"])
        self.batch_key, self.cursor = P.next_place(P.parse(built.plan_bytes()))
        proofs = self.proofs(built, epoch)
        plan = P.parse(built.plan_bytes())
        uid = {hk: i + 1 for i, (hk, _ck) in enumerate(sorted(self.operators))}
        res = EP.score(self.carry, EP.EpochInputs(
            epoch=epoch, plan=plan, plan_sha256=built.plan_hash(), rows=rows, proofs=proofs,
            uid_of_hotkey=uid, burn_uid=0, epoch_start_unix=epoch_start(epoch),
            verify_quote=fake_quote_check))
        self.revealed = self.carry
        self.carry = res.carry
        self.results[epoch] = res
        self.specs.append(built.spec)
        self.vote_window = (self.vote_window + [v for v, _o in res.votes])[-50_000:]
        return res


def epoch_start(epoch: int) -> int:
    return 1_800_000_000 + epoch * 72 * 60


def fake_release(head: str, hotkey: str, epoch: int) -> R.RecipeRelease:
    ct = b"ciphertext:" + head.encode() + b":" + str(epoch).encode()
    b = R.RecipeBinding(head_sha256=head, train_py_sha256="1" * 64, matrix_sha256="2" * 64,
                        init_head_sha256="", day0_sha256="",
                        ciphertext_sha256=hashlib.sha256(ct).hexdigest(),
                        target_round=R.target_round(epoch_start(epoch)), hotkey=hotkey)
    return R.RecipeRelease(b, quote=b"QUOTE" + R.report_data(b), ciphertext=ct)


def fake_quote_check(quote: bytes) -> bytes:
    if not quote.startswith(b"QUOTE"):
        raise ValueError("not a quote")
    return quote[5:]


def head_hash(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def seed_menu(listing, rows, epoch=0):
    return M.seed_state(epoch, rows, listing)


def pilot_labels(world: World, entries, n=120):
    out = {}
    for i in range(n):
        r = world.row(10_000_000 + i)
        for e in entries:
            ent = world.menu.get(e)
            y = world.answer(r.qid, e, r.row["family"]) * K.Y_SCALE
            c = -(-(TOKENS * ent.price_in + (ent.out_mean // 1000) * ent.price_out) // 1000)
            out[(r.qid, e)] = (y, c)
    return out


__all__ = ["World", "listed", "head_hash", "seed_menu", "pilot_labels", "S"]
