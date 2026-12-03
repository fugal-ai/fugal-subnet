"""Protocol v5.1 in the epoch (fugal_subnet/v5_epoch.py, v5_node.py,
head_publisher.py): the tie key, the head book keeping the seat's heads, the
v5.1 reveal fields, provisional picks in the exam, and fetching a seat head
this node does not hold."""
from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from fugal_subnet import exam_v5, head_publisher, seat_v5, v5_epoch, v5_node, v5_rules

BPE = v5_rules.BLOCKS_PER_EPOCH
H = {n: hashlib.sha256(n.encode()).hexdigest() for n in ("a", "b", "c", "x")}


def facts(name, ck, block, seen, tie=None):
    return v5_epoch.HeadFacts(H[name], ck, f"hk-{name}", block, seen, tie)


# --- the tie key -----------------------------------------------------------------------------

def test_the_tie_epoch_is_the_first_boundary_at_or_after_the_commitment():
    assert v5_epoch.tie_epoch(100 * BPE) == 100
    assert v5_epoch.tie_epoch(100 * BPE + 1) == 101
    assert v5_epoch.tie_epoch(101 * BPE - 1) == 101


def test_the_tie_key_depends_on_the_boundary_hash_head_and_hotkey():
    k = v5_epoch.tie_key("0x" + "ab" * 32, H["a"], "hk")
    assert k == v5_epoch.tie_key("ab" * 32, H["a"], "hk")           # 0x is not part of it
    assert k != v5_epoch.tie_key("cd" * 32, H["a"], "hk")
    assert k != v5_epoch.tie_key("ab" * 32, H["b"], "hk")
    assert k != v5_epoch.tie_key("ab" * 32, H["a"], "hk2")
    assert len(k) == 64 and int(k, 16) >= 0
    assert v5_epoch.backfill_tie(b"n", H["a"], "hk") != v5_epoch.backfill_tie(b"m", H["a"], "hk")


def test_a_published_head_row_has_four_fields_before_v51_and_five_from_it():
    f4 = facts("a", "ck-a", 10, 5)
    f5 = facts("a", "ck-a", 10, 5, "e" * 64)
    assert f4.to_reveal() == ["ck-a", "hk-a", 10, 5]
    assert f5.to_reveal() == ["ck-a", "hk-a", 10, 5, "e" * 64]
    back = v5_epoch.heads_from_reveal({H["a"]: f5.to_reveal(), H["b"]: ["ck-b", "hk-b", 1, 2]})
    assert back[H["a"]] == f5 and back[H["b"]].tie is None
    for bad in (["ck", "hk", 1], ["ck", "hk", 1, 2, "nothex"], ["ck", "hk", 1, 2, "E" * 64]):
        with pytest.raises(ValueError):
            v5_epoch.heads_from_reveal({H["a"]: bad})


def test_same_block_claims_of_one_head_go_to_the_lowest_tie_key():
    served = [v5_epoch.Served(H["x"], 1, "hk-1", "ck-1", 50),
              v5_epoch.Served(H["x"], 2, "hk-2", "ck-2", 50)]
    keys = {"hk-1": "f" * 64, "hk-2": "0" * 64}
    book = v5_epoch.observe({}, served, 100, tie_of=lambda h, hk, b: keys[hk])
    assert book[H["x"]].coldkey == "ck-2" and book[H["x"]].tie == "0" * 64
    # v5 (no tie_of): the claims are taken in hotkey order
    assert v5_epoch.observe({}, served, 100)[H["x"]].coldkey == "ck-1"


def test_an_earlier_claim_takes_ownership_with_its_own_tie_key():
    book = {H["x"]: facts("x", "ck-late", 60, 99, "1" * 64)}
    served = [v5_epoch.Served(H["x"], 3, "hk-early", "ck-early", 40)]
    out = v5_epoch.observe(book, served, 100, tie_of=lambda h, hk, b: "2" * 64)
    assert out[H["x"]].coldkey == "ck-early" and out[H["x"]].tie == "2" * 64


def test_the_book_keeps_the_seat_heads_past_the_window():
    old = 100 - v5_epoch.WINDOW_EPOCHS - 5
    book = {H["a"]: facts("a", "ck-a", 10, old), H["b"]: facts("b", "ck-b", 11, old)}
    assert v5_epoch.observe(book, [], 100) == {}
    kept = v5_epoch.observe(book, [], 100, keep=[H["a"]])
    assert set(kept) == {H["a"]}


# --- score_epoch under v5.1 ------------------------------------------------------------------

def _record(epoch):
    return v5_epoch.EpochRecord(epoch, None, {}, (), ())


def test_score_epoch_under_v51_needs_the_tie_reader_and_backfills_the_book():
    e = 100
    book = {H["a"]: facts("a", "ck-a", 10, 99)}
    kw = dict(epoch=e, state=seat_v5.SeatStateV5(), heads=book, record=_record(e), window=[],
              served=[], full_entries=["m/x"], stratum_of=lambda q: "s", burn_uid=0,
              first_published=lambda q: None)
    with pytest.raises(ValueError, match="tie"):
        v5_epoch.score_epoch(**kw, v51_block=e * BPE)
    res = v5_epoch.score_epoch(**kw, v51_block=e * BPE, nonce=b"nonce",
                               tie_of=lambda h, hk, b: "9" * 64)
    row = res.reveal[v5_epoch.HEADS_KEY][H["a"]]
    assert row[4] == v5_epoch.backfill_tie(b"nonce", H["a"], "hk-a")
    # before the block: v5's four-field rows, no tie read
    res5 = v5_epoch.score_epoch(**kw, v51_block=(e + 1) * BPE)
    assert len(res5.reveal[v5_epoch.HEADS_KEY][H["a"]]) == 4


def test_an_offline_holder_stays_in_the_book_and_the_seat_under_v51():
    e = 200
    gone = e - v5_epoch.WINDOW_EPOCHS - 3
    book = {H["a"]: facts("a", "ck-a", 10, gone, "3" * 64)}
    state = seat_v5.SeatStateV5(H["a"], 150, ())
    res = v5_epoch.score_epoch(epoch=e, state=state, heads=book, record=_record(e), window=[],
                               served=[], full_entries=["m/x"], stratum_of=lambda q: "s",
                               burn_uid=0, first_published=lambda q: None,
                               v51_block=e * BPE, nonce=b"n", tie_of=lambda h, hk, b: "0" * 64)
    assert H["a"] in res.heads and res.decision.holder == H["a"]
    assert res.decision.payable == ()


# --- the exam under v5.1 ---------------------------------------------------------------------

def test_a_pick_of_a_provisional_entry_counts_in_the_v51_exam(monkeypatch):
    e = 300
    menu = SimpleNamespace(entries=[SimpleNamespace(id="m/full", provisional=False),
                                    SimpleNamespace(id="m/new", provisional=True)])
    monkeypatch.setattr(exam_v5, "exam_picks", lambda head, st, hidden: ("m/new",) * len(hidden))
    from fugal_subnet import menu_state
    monkeypatch.setattr(menu_state, "pick_costs", lambda st: {"m/full": 0, "m/new": 0})
    monkeypatch.setattr(menu_state, "is_full", lambda en: not en.provisional)
    heads = {H["a"]: facts("a", "ck-a", 10, e, "4" * 64)}
    served = [v5_epoch.Served(H["a"], 1, "hk-a", "ck-a", 10)]
    ring = [v5_epoch.Served(H["a"], i, f"hk-v{i}", f"ck-v{i}", 10) for i in range(2, 6)]
    decision = seat_v5.SeatDecisionV5(e, "empty", None, None, (), ())

    def build(v51_block):
        spec, _c = v5_epoch.next_spec(
            epoch=e, nonce=b"n", decision=decision, heads=heads, served=served + ring,
            loaded={H["a"]: object()}, state_menu=menu, hidden_of=lambda qs: list(qs),
            by_dataset={"d": [f"q{i}" for i in range(600)]}, weights_ppm={"d": 1_000_000},
            baseline="m/full", first_published=lambda q: None, v51_block=v51_block)
        return spec
    assert set(build(None).picks[H["a"]]) == {""}               # v5: not a pick
    assert set(build(e * BPE).picks[H["a"]]) == {"m/new"}       # v5.1: a pick


# --- seat heads this node does not hold ------------------------------------------------------

def test_a_missing_seat_head_is_fetched_by_hash_or_reported(tmp_path):
    node = v5_node.V5Node(str(tmp_path / "v5"), root=False)
    good = b"head-bytes"
    h = hashlib.sha256(good).hexdigest()
    other = hashlib.sha256(b"other").hexdigest()
    pub = {h: good, other: b"tampered"}
    assert node.ensure_heads([h, other], pub.get) == [other]
    assert node.head_bytes[h] == good and (tmp_path / "v5.heads" / f"{h}.npz").exists()

    def broken(_h):
        raise OSError("store down")
    fresh = v5_node.V5Node(None, root=False)
    assert fresh.ensure_heads([h], broken) == [h]
    assert fresh.ensure_heads([h], None) == [h]
    assert node.ensure_heads([h], broken) == []                 # held: nothing fetched


def test_the_publisher_lists_v5_seat_heads_first_whether_or_not_they_served():
    holder, fallback, former, served = (H["a"], H["b"], H["c"], H["x"])
    reveal = {"head_hashes": {"7": served},
              "seat_v5": {"state": {"holder": holder, "holder_since": 1, "fallback": fallback,
                                    "history": [former]}}}
    assert head_publisher._reveal_hashes(reveal) == [holder, fallback, former, served]
    assert head_publisher._seat_hashes(reveal) == {holder, fallback, former}
    # a v2 reveal is read as before
    assert head_publisher._reveal_hashes({"head_hashes": {"1": served}}) == [served]


# --- the v5 section of the digest ------------------------------------------------------------

def test_the_v5_section_is_in_the_record_and_digest_only_from_v51():
    from fugal_subnet import consensus_v5, fingerprint

    fp5 = fingerprint.environment_fingerprint(protocol_version=5)
    fp51 = fingerprint.environment_fingerprint(protocol_version=5, v51=True)
    assert "v5" not in fp5 and fp51["v5"] == consensus_v5.section()
    assert fingerprint.consensus_digest(fp5) != fingerprint.consensus_digest(fp51)
    assert fingerprint.consensus_digest(fp5) == fingerprint.consensus_digest(
        {k: v for k, v in fp51.items() if k != "v5"})
    assert consensus_v5.problems() == []
    assert "neurons.validator" not in consensus_v5.REGISTERED
    c = consensus_v5.constants()
    assert c["fugal_subnet.seat_v5:N_MIN_V5_1"] == 1000
    assert "fugal_subnet.exam_v5:FAILED_CELL_MIN_VOTERS" in c
