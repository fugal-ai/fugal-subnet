"""What the product serves each epoch: the site follows the leader early.

Pay keeps the strict proof (seat_v5: a 99% lower bound on at least N_MIN
paired questions, a margin over the holder, and beating B*, the best single
menu entry). Proving a better head that way takes hours to a day. The product
(fugal-core's follow_champion, reading the root's published reveals) does not
have to wait for the proof: it serves whatever the published evidence
estimates is best. This module is that rule, so the subnet and the product
read it the same way (fugal-core carries a port, held equal by a parity test
on fixtures generated from this function).

The rule reads the reveal's seat section (`v5_epoch.SEAT_KEY`), whose
evidence carries a `site` section from protocol v5.1.1's block (seat_v5,
`SeatRules.site`):

    holder               the seat holder as decided this epoch, or null
    baseline             B*'s menu entry id ("" when there is none)
    holder_vs_baseline   the holder's bound over B* (null with no holder)
    challengers          per other contender head: "vs_holder" (its bound
                         over the holder) and "vs_baseline" (over B*)

and each bound document is {"n", "lower", "passes", "mean"}: `n` paired
questions, `mean` the point estimate of the paired difference, in the same
integer units as `lower` (1 / config.BOUND_UNITS_PER_POINT_V4 of an S-point,
rounded down; null with no items). The rule uses point estimates, never the
bound: it is what is estimated best, not what is proved.

THE RULE, in order:

  1. a challenger with at least `min_pairs` paired questions against the
     holder, a positive estimated lead over the holder (vs_holder mean > 0)
     and a positive estimated lead over B* (vs_baseline mean > 0). If several
     qualify, the largest lead over the holder, then the largest over B*,
     then the lower head hash.
  2. otherwise the holder, when its estimated lead over B* is positive.
  3. otherwise (no router is estimated to beat the best single model,
     including when there is no holder) B* itself: every request goes to
     B*'s menu entry.

With no B* (an empty window) step 3 has nothing to serve: the holder if
there is one, else None (keep serving what is served).

Nothing here is consensus: no score, seat, pay, weight or digest reads it.
"""
from __future__ import annotations

from collections.abc import Mapping

# The owner's minimum paired questions for a challenger the site may follow.
MIN_PAIRS = 1000


def _bound(doc, where: str) -> tuple[int, int | None] | None:
    """(n, mean) of a published bound document, or None for a null one."""
    if doc is None:
        return None
    if not isinstance(doc, Mapping):
        raise ValueError(f"{where}: a bound must be an object or null")
    n, mean = doc.get("n"), doc.get("mean")
    if type(n) is not int or n < 0:
        raise ValueError(f"{where}: n must be a non-negative int")
    if mean is not None and type(mean) is not int:
        raise ValueError(f"{where}: mean must be an int or null")
    return n, mean


def _ahead(b: tuple[int, int | None] | None) -> bool:
    return b is not None and b[1] is not None and b[1] > 0


def serve_choice(reveal_seat_section: Mapping, min_pairs: int = MIN_PAIRS
                 ) -> tuple[str, str] | None:
    """What the site serves after the epoch of this reveal: ("head", sha256)
    or ("entry", B*'s entry id), by the rule in the module docstring.

    `reveal_seat_section` is the reveal's seat section, reveal["seat_v5"]
    ({"state": ..., "evidence": ...}). Returns None for a reveal without the
    site section (before protocol v5.1.1's block: the caller keeps its
    earlier behaviour, following the holder), or with neither a holder nor a
    B*. Raises ValueError on a malformed section."""
    if type(min_pairs) is not int or min_pairs < 0:
        raise ValueError("min_pairs must be a non-negative int")
    if not isinstance(reveal_seat_section, Mapping):
        raise ValueError("the seat section must be an object")
    evidence = reveal_seat_section.get("evidence")
    if not isinstance(evidence, Mapping) or "site" not in evidence:
        return None
    site = evidence["site"]
    if not isinstance(site, Mapping):
        raise ValueError("site must be an object")
    holder, baseline = site.get("holder"), site.get("baseline")
    if holder is not None and type(holder) is not str:
        raise ValueError("site.holder must be a head hash or null")
    if baseline is not None and type(baseline) is not str:
        raise ValueError("site.baseline must be an entry id or null")
    challengers = site.get("challengers") or {}
    if not isinstance(challengers, Mapping):
        raise ValueError("site.challengers must be an object")

    if holder is not None:
        best: tuple | None = None
        for head, c in challengers.items():
            if type(head) is not str or not isinstance(c, Mapping):
                raise ValueError("site.challengers must map head hashes to objects")
            vh = _bound(c.get("vs_holder"), f"challenger {head[:16]} vs_holder")
            vb = _bound(c.get("vs_baseline"), f"challenger {head[:16]} vs_baseline")
            if vh is None or vh[0] < min_pairs or not _ahead(vh) or not _ahead(vb):
                continue
            key = (-vh[1], -vb[1], head)
            if best is None or key < best:
                best = key
        if best is not None:
            return ("head", best[2])
        if _ahead(_bound(site.get("holder_vs_baseline"), "holder_vs_baseline")):
            return ("head", holder)
    if baseline:
        return ("entry", baseline)
    return ("head", holder) if holder is not None else None
