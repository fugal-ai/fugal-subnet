"""B* from 0.17.4: the pinned pilot labels stay in B*'s count as a fixed base (read from the
file on every plan, so a state whose window already dropped them still has them), and when no
entry qualifies the previous plan's B* stays while it is on the menu."""
from __future__ import annotations

import hashlib
import json
import os

from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import node as N
from fugal_subnet.v6 import seat as S
from tests import v6_sim as sim
from tests.test_v6_epoch_sim import B_, H1, A, make_world
from tests.test_v6_node import IO, _patch_release_check

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def lab(y, c):
    return (y * K.Y_SCALE, c)


def labels(entry_rates, n, prefix="q", cost=100):
    """{(qid, entry): label}: entry right on `rate` of n questions (rate in [0, 1])."""
    out = {}
    for x, rate in entry_rates.items():
        right = int(n * rate)
        for i in range(n):
            out[(f"{prefix}{i}", x)] = lab(1 if i < right else 0, cost)
    return out


def test_no_entry_qualifies_keeps_the_previous_bstar():
    cov = S.add_coverage(S.Coverage(), 5, labels({"a@high": 1, "b@high": 0.5}, 3))
    menu = ["a@high", "b@high"]
    assert S.bstar(cov, menu, 5) == ""                                  # as before
    assert S.bstar(cov, menu, 5, previous="b@high") == "b@high"         # kept
    assert S.bstar(S.Coverage(), menu, 5, previous="b@high") == "b@high"


def test_a_previous_bstar_off_the_menu_gives_none():
    cov = S.add_coverage(S.Coverage(), 5, labels({"a@high": 1}, 3))
    assert S.bstar(cov, ["a@high"], 5, previous="b@high") == ""
    assert S.bstar(cov, ["a@high"], 5, previous="") == ""               # the first plan


def test_a_qualifying_entry_beats_the_previous_bstar():
    cov = S.add_coverage(S.Coverage(), 5,
                         labels({"a@high": 1, "b@high": 0.5}, K.BSTAR_MIN_LABELS))
    assert S.bstar(cov, ["a@high", "b@high"], 5, previous="b@high") == "a@high"


def _pilot(rates, n=K.BSTAR_MIN_LABELS + 20):
    return labels(rates, n, prefix="p")


def test_the_pilot_base_never_leaves_the_window():
    first = 100
    base = S.seeded_coverage(first, _pilot({"a@high": 0.9, "b@high": 0.6}))
    cov = base
    for e in range(first, first + 3 * K.BSTAR_WINDOW_EPOCHS):
        cov = S.add_coverage(cov, e, labels({"a@high": 1, "b@high": 0}, 1, prefix=f"e{e}-"))
    assert first - 1 not in cov.epochs()                               # the window dropped it
    menu = ["a@high", "b@high"]
    last = first + 3 * K.BSTAR_WINDOW_EPOCHS - 1
    assert S.bstar(cov, menu, last) == ""                              # 0.17.3: none
    assert S.bstar(cov, menu, last, base=base) == "a@high"             # 0.17.4: the pilot base


def test_the_pilot_rows_still_in_the_window_are_not_counted_twice():
    first = 100
    half = K.BSTAR_MIN_LABELS // 2 + 1                                 # 41 labels: twice is 82
    base = S.seeded_coverage(first, labels({"a@high": 1}, half, prefix="p"))
    assert S.bstar(base, ["a@high"], first) == ""
    assert S.bstar(base, ["a@high"], first, base=base) == ""           # 41, not 82
    # a full pilot: the same answer as the 0.17.3 rule while its rows are in the window
    full = S.seeded_coverage(first, _pilot({"a@high": 0.7, "b@high": 0.8}))
    cov = S.add_coverage(full, first, labels({"a@high": 1, "b@high": 0}, 30, prefix="x"))
    for e in (first, first + 10, first + K.BSTAR_WINDOW_EPOCHS - 2):
        assert S.bstar(cov, ["a@high", "b@high"], e) == S.bstar(
            cov, ["a@high", "b@high"], e, base=full)


def test_todays_state_pruned_pilot_few_live_labels_no_previous_gives_the_pilot_best():
    """val1 on 2026-12-31: the pilot's rows (epoch first - 1) aged out at about first + 39,
    the window holds ~5 live labels per entry, and the last plans had no B*."""
    first = 27274
    pilot = _pilot({"a@high": 0.8, "b@high": 0.7, "c@high": 0.9}, n=200)
    base = S.seeded_coverage(first, pilot)
    cov = S.Coverage()
    for e in (27308, 27309, 27310):
        cov = S.add_coverage(cov, e, labels(
            {"a@high": 1, "b@high": 1, "c@high": 0, "d@high": 1}, 2, prefix=f"e{e}-"))
    menu = ["a@high", "b@high", "c@high", "d@high"]
    assert S.bstar(cov, menu, 27348, previous="") == ""                # what 0.17.3 does
    assert S.bstar(cov, menu, 27348, base=base, previous="") == "c@high"
    # the live labels count on top of the base: 180/200 right plus 0/6 still leads
    assert S.bstar(cov, ["a@high", "b@high", "d@high"], 27348, base=base) == "a@high"


def test_the_pinned_pilot_file_is_the_base():
    base = N.bstar_base(27274, REPO)
    with open(os.path.join(REPO, K.PILOT_LABELS_FILE), "rb") as f:
        raw = f.read()
    assert hashlib.sha256(raw).hexdigest() == K.PILOT_LABELS_SHA256
    assert base.epochs() == (27273,)
    n = {x: c for _e, x, c, _u, _s in base.rows}
    assert n and all(c >= K.BSTAR_MIN_LABELS for c in n.values())
    assert len(json.loads(raw)["labels"]) == sum(n.values())


def test_previous_bstar_is_the_newest_spec_of_the_state():
    w = make_world()
    st = N.first_state(1, w.menu, None)
    assert N.previous_bstar(st) == ""


def test_root_and_follower_agree_on_bstar_from_the_base_with_the_pilot_pruned(monkeypatch):
    """Two validators whose carries no longer hold the pilot (pruned) compute the same plan,
    and its B* comes from the base; the next plans carry the previous B*."""
    _patch_release_check(monkeypatch)
    w = make_world()
    w.heads[H1] = ("ck1", "hk1", 10, {"tool": B_, "chat": A})
    w.recipe_for.add(H1)
    io = IO(w)
    ring = w.ring()
    base = S.seeded_coverage(1, sim.pilot_labels(w, [A, B_]))
    root = N.first_state(1, w.menu, None)                              # window empty
    follower = N.NodeState.from_json(root.to_json())
    # 0.17.3: no B* at all
    assert N.cutoff(N.NodeState.from_json(root.to_json()), io, 1, ring, batch_id="sim",
                    batch_count=w.n_rows).spec.bstar == ""
    io = IO(w)
    built = N.cutoff(root, io, 1, ring, batch_id="sim", batch_count=w.n_rows, bstar_base=base)
    assert built.spec.bstar in (A, B_)
    assert N.audit(follower, io, 1, ring, batch_count=w.n_rows, bstar_base=base) == []
    for epoch in (1, 2):
        root, res = N.run_epoch(root, io, epoch)
        follower, fres = N.run_epoch(follower, io, epoch)
        assert res.reveal == fres.reveal
        assert N.previous_bstar(root) == N.previous_bstar(follower) == built.spec.bstar
        built = N.cutoff(root, io, epoch + 1, ring, batch_id="sim", batch_count=w.n_rows,
                         bstar_base=base)
        assert built.spec.bstar
        assert N.audit(follower, io, epoch + 1, ring, batch_count=w.n_rows,
                       bstar_base=base) == []
