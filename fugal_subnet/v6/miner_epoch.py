"""Protocol v6, the miner's side of one epoch (inside the TD): read the plan, answer the cells
it assigns this hotkey, and hand back one quoted proof.

    1. The root's `plan:<E>` field names the plan; the plan and its release are fetched by
       hash and the release is checked against the signed batch's table (plan.check_release):
       the TD answers only questions the batch committed to.
    2. The hotkey's cells: exam.assigned_cells(spec, hotkey), exam and coverage.
    3. The calls: `run_cells` (tee/harness_v6.run_cells: messages and tools in, the canonical
       answer graded by code, attested tokens priced at the menu's list prices) on
       (question row, entry) pairs, in the order given.
    4. The recipe: when the plan names this TD's served head as a contender, the TD's recipe
       release rides in the proof (`recipe(epoch_start_unix, recorded)`: the binding and quote
       sealed to this epoch's round; with the ciphertext the plan names as recorded for a
       slot head, `recorded`, that recorded release with its ciphertext instead). A head
       that never holds a slot never sends a ciphertext.
    5. The proof document (epoch.proof_doc), quoted over epoch.proof_report_data, wrapped for
       the wire (epoch.wrap_proof).

Everything that calls a model or the TD is passed in, so this runs unchanged in the tests.
Nothing on the v1-v5 path imports this module.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from fugal_subnet.v6 import batch as B
from fugal_subnet.v6 import epoch as EP
from fugal_subnet.v6 import exam as X
from fugal_subnet.v6 import plan as P
from fugal_subnet.v6 import recipe as R


def cells_for(plan: P.Plan, rows: Sequence[B.Released], hotkey: str
              ) -> list[tuple[Mapping, str]]:
    """(question row, entry) for every cell the plan assigns `hotkey`, sorted by cell."""
    by_qid = {r.qid: r.row for r in rows}
    exam, cov = X.assigned_cells(plan.spec, hotkey)
    return [(by_qid[q], e) for q, e in sorted(exam + cov)]


def prices_of(plan: P.Plan) -> dict[str, tuple[int, int]]:
    """{entry: (price_in, price_out)} in picodollars per token: what a cell is costed at."""
    return {e.id: (e.price_in, e.price_out) for e in plan.menu.entries}


def run(*, epoch: int, hotkey: str, plan_bytes: bytes, plan_sha256: str, release: bytes,
        table: B.Table, head_sha256: str,
        run_cells: Callable[[list, int, dict], Sequence],
        attest: Callable[[bytes], bytes],
        recipe: Callable[[int, str], R.RecipeRelease | None] | None = None,
        epoch_start_unix: int = 0) -> str:
    """One epoch's proof on the wire (module docstring). `run_cells(items, epoch, prices)`
    returns one result per item with the CellResult record fields; `attest(report_data)`
    returns the TD quote."""
    plan = P.parse(plan_bytes, plan_sha256=plan_sha256)
    if plan.epoch != int(epoch):
        raise P.PlanRefused(f"the plan is of epoch {plan.epoch}, not {epoch}")
    rows = P.check_release(plan, release, table)
    items = cells_for(plan, rows, hotkey)
    results = list(run_cells(items, int(epoch), prices_of(plan))) if items else []
    if len(results) != len(items):
        raise ValueError("one result per cell is required")
    cells = tuple(EP._cell(dict(r.record() if hasattr(r, "record") else r)) for r in results)
    rel = None
    info = {h.head: h for h in plan.heads}.get(head_sha256)
    if recipe is not None and info is not None:
        rel = recipe(int(epoch_start_unix), info.recipe)
    proof = EP.ProofV6(epoch=int(epoch), plan_sha256=plan_sha256, hotkey=hotkey,
                       head_sha256=head_sha256, cells=cells,
                       results_sha256=EP.results_sha256(cells), recipe=rel)
    doc = EP.proof_doc(proof)
    return EP.wrap_proof(doc, attest(EP.proof_report_data(doc)))


def harness_epoch_cells(openrouter_key: str, gateway_key: str):
    """`run_cells` over tee/harness_v6.run_epoch_cells: each epoch's cells on a metered,
    failover proxy of their own, priced on that epoch's menu (an entry admitted this epoch
    included) and torn down after. Imported at use, so this module loads where the TD side is
    not installed."""
    def call(items, epoch, prices):
        from fugal_subnet.tee import harness_v6
        table = {e: harness_v6.Price(pi, po) for e, (pi, po) in prices.items()}
        return harness_v6.run_epoch_cells([(dict(q), e) for q, e in items], epoch, table,
                                          openrouter_key=openrouter_key,
                                          gateway_key=gateway_key)
    return call


def harness_run_cells(proxy):
    """`run_cells` over tee/harness_v6 (the TD's metered, failover proxy). Imported here, at
    use, so this module loads where the TD side is not installed."""
    from fugal_subnet.tee import harness_v6

    def call(items, epoch, prices):
        table = {e: harness_v6.Price(pi, po) for e, (pi, po) in prices.items()}
        return harness_v6.run_cells(proxy, [(dict(q), e) for q, e in items], epoch, table)
    return call
