"""v0.11.0: a follower whose state differs from the root's published state
re-anchors on the root's reveals (V5Node.diverged, validator._v5_resync).

The 2026-11-30 split: the root saw its holder's own successor pass the upgrade
rule; the followers' exams were void (their specs did not match the root's,
e.g. they could not hold the successor's bytes), so they gathered no evidence,
kept the old holder, and nothing re-anchored them. Replaying the published
reveals of 26706-26722 with the followers' exams void from 26708 gives exactly
the weights they set ({0: .5, 168: .5} from 26712 while the root paid uid 60).
"""
from __future__ import annotations

import json

import neurons.validator as validator
from fugal_subnet import v5_epoch, v5_node
from fugal_subnet.benchmarks.slicer import epoch_id_for_block
from tests.test_v5_epoch import ENTRIES, NOTHING, Book, make_record, run, small_bounds, stratum  # noqa: F401 - small_bounds: the module's autouse fixture

V51_BLOCK = 10**9   # any set block: the re-anchor applies to a v0.11.0 node with one


def _write(reference_dir, reveals):
    for e, doc in reveals.items():
        d = reference_dir / epoch_id_for_block(e)
        d.mkdir(parents=True, exist_ok=True)
        (d / "reveal.json").write_text(json.dumps(doc), encoding="utf-8")


def _split(tmp_path):
    """The root upgrades a -> a2 at its third epoch with a2; a follower whose
    exams are void from a2's first exam keeps a. Returns (book, root, follower
    nodes, root reveals, last epoch)."""
    book = Book()
    book.add("a", "ck-a", 1, 10, "m/good")
    _, r_state, r_heads, r_recs, reveals = run(book, [["a"]] * 2)
    book.add("a2", "ck-a", 4, 40, "m/best")
    res, r_state, r_heads, r_recs, more = run(book, [["a", "a2"]] * 3, start=102,
                                               state=r_state, heads=r_heads, records=r_recs)
    reveals.update(more)
    assert r_state.holder == "a2"
    # the follower: same first two epochs, then every exam void
    fres, f_state, f_heads, f_recs, _ = run(book, [["a"]] * 2)
    fres, f_state, f_heads, f_recs, _ = run(book, [["a", "a2"]] * 3, start=102, state=f_state,
                                            heads=f_heads, records=f_recs,
                                            void="the root's spec differs from this validator's")
    assert f_state.holder == "a"
    root = v5_node.V5Node(str(tmp_path / "root.v5"), root=True)
    root.commit(104, res, r_recs[-1], None, {})
    follower = v5_node.V5Node(str(tmp_path / "follower.v5"), root=False)
    follower.commit(104, fres, f_recs[-1], None, {})
    return book, root, follower, reveals


def test_the_split_is_detected_and_the_follower_re_anchors(tmp_path):
    _book, root, follower, reveals = _split(tmp_path)
    ref = tmp_path / "reference"
    _write(ref, reveals)
    assert follower.diverged(105, reveals[104]) is True
    assert root.diverged(105, reveals[104]) is False          # the root never re-anchors
    assert validator._v5_resync(follower, epoch_index=105, first_epoch=100,
                                reference_dir=str(ref), v51_block=V51_BLOCK) is True
    assert follower.seat == root.seat and follower.heads == root.heads
    assert follower.diverged(105, reveals[104]) is False


def test_without_a_v51_block_the_follower_keeps_its_state(tmp_path):
    # Released behaviour (no v5.1 block compiled): unchanged, no re-anchor.
    _book, _root, follower, reveals = _split(tmp_path)
    ref = tmp_path / "reference"
    _write(ref, reveals)
    assert validator._v5_resync(follower, epoch_index=105, first_epoch=100,
                                reference_dir=str(ref), v51_block=None) is False
    assert follower.seat.holder == "a"


def test_a_follower_without_the_roots_reveal_scores_on_its_state(tmp_path):
    _book, _root, follower, _reveals = _split(tmp_path)
    assert validator._v5_resync(follower, epoch_index=105, first_epoch=100,
                                reference_dir=str(tmp_path / "empty"),
                                v51_block=V51_BLOCK) is False
    assert follower.seat.holder == "a"


def test_split_pause_warm_up_and_block_end_with_one_state(tmp_path):
    """The split, then a pause longer than the window (no reveals), then the
    warm-up (every validator runs its epochs again) and the v5.1 block: after
    the first warm-up epoch every validator holds the root's state, and from
    then on they set the same weights."""
    book, root, follower, reveals = _split(tmp_path)
    ref = tmp_path / "reference"
    _write(ref, reveals)
    gap = v5_epoch.WINDOW_EPOCHS + 12
    warm = 104 + gap                     # the first epoch after the pause
    states = {}
    for e in range(warm, warm + 4):
        for name, node in (("root", root), ("follower", follower)):
            if name == "follower":
                validator._v5_resync(node, epoch_index=e, first_epoch=100,
                                     reference_dir=str(ref), v51_block=V51_BLOCK)
            else:
                validator._v5_resync(node, epoch_index=e, first_epoch=100,
                                     reference_dir=None, v51_block=V51_BLOCK)
            names = ["a", "a2"]
            rec = v5_epoch.EpochRecord(e, None, {}, (), ())   # no spec yet after the pause
            res = v5_epoch.score_epoch(epoch=e, state=node.seat, heads=node.heads, record=rec,
                                       window=node.records, served=book.served(names),
                                       full_entries=ENTRIES, stratum_of=stratum, burn_uid=0,
                                       first_published=NOTHING)
            node.commit(e, res, rec, None, {})
            states[(name, e)] = (node.seat, dict(zip(res.uids, res.weights)))
            if name == "root":
                _write(ref, {e: dict(res.reveal)})
    # the first warm-up epoch: the follower was stale with no root reveal of
    # the epoch before, so it scored on its own state; from the next epoch it
    # holds the root's state and sets the same weights
    for e in range(warm + 1, warm + 4):
        assert states[("follower", e)] == states[("root", e)]
    assert follower.seat.holder == root.seat.holder == "a2"


def test_one_void_epoch_heals_without_a_re_anchor():
    # A single void epoch only delays the upgrade by one epoch (the replay of
    # the published reveals with 26710 void upgrades at 26713): the lock-in
    # needs the follower's exams to stay void.
    book = Book()
    book.add("a", "ck-a", 1, 10, "m/good")
    _, state, heads, records, _ = run(book, [["a"]] * 2)
    book.add("a2", "ck-a", 4, 40, "m/best")
    rec, _spec = make_record(102, book, ["a", "a2"], void="spec mismatch")
    res = v5_epoch.score_epoch(epoch=102, state=state, heads=heads, record=rec, window=records,
                               served=book.served(["a", "a2"]), full_entries=ENTRIES,
                               stratum_of=stratum, burn_uid=0, first_published=NOTHING)
    records.append(rec)
    _, state, *_ = run(book, [["a", "a2"]] * 4, start=103, state=res.decision.state,
                       heads=res.heads, records=records)
    assert state.holder == "a2"
