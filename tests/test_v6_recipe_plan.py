"""Protocol v6: the recipe quote checks (no decryption in scoring), winner-only publishing,
the plan's commitment fields, its cutoff timing, its canonical form and the exclusion of
heads committed after the cutoff."""
from __future__ import annotations

import base64
import hashlib
import json

import pytest

from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import exam as X
from fugal_subnet.v6 import plan as P
from fugal_subnet.v6 import recipe as R
from fugal_subnet.v6 import seat as S
from tests import v6_sim as sim

HEAD = "a" * 64
HK = "5Fhotkey"
T0 = 1_800_000_000


def binding(**kw):
    ct = kw.pop("ct", b"cipher")
    d = dict(head_sha256=HEAD, train_py_sha256="1" * 64, matrix_sha256="2" * 64,
             init_head_sha256="", day0_sha256="3" * 64,
             ciphertext_sha256=hashlib.sha256(ct).hexdigest(),
             target_round=R.target_round(T0), hotkey=HK)
    d.update(kw)
    return R.RecipeBinding(**d)


def release(b=None, quote=None, ct=b"cipher"):
    b = b or binding(ct=ct)
    return R.RecipeRelease(b, quote=quote if quote is not None else b"QUOTE" + R.report_data(b),
                           ciphertext=ct)


def check(**kw):
    rel = kw.pop("rel", None) or release()
    args = dict(head_sha256=HEAD, hotkey=HK, seat_epoch_start_unix=T0,
                verify_quote=sim.fake_quote_check)
    args.update(kw)
    return R.verify_release(rel, **args)


def test_a_valid_release_verifies_without_decrypting():
    assert check() == binding()
    # the document form round-trips
    rel = release()
    assert R.parse_release(json.loads(json.dumps(rel.doc()))) == rel


@pytest.mark.parametrize("bad", ["head", "hotkey", "round_early", "round_late", "ciphertext",
                                 "report", "quote_fails", "tag"])
def test_every_binding_field_is_checked(bad):
    if bad == "head":
        kw = {"head_sha256": "b" * 64}
    elif bad == "hotkey":
        kw = {"hotkey": "other"}
    elif bad == "round_early":
        kw = {"rel": release(binding(target_round=R.target_round(T0) - 1))}
    elif bad == "round_late":
        kw = {"rel": release(binding(target_round=R.target_round(T0) + 1 + K.RECIPE_ROUND_SLACK_S
                                     // K.DRAND_PERIOD_S))}
    elif bad == "ciphertext":
        b = binding()
        kw = {"rel": R.RecipeRelease(b, b"QUOTE" + R.report_data(b), b"other bytes")}
    elif bad == "report":
        b = binding()
        kw = {"rel": R.RecipeRelease(b, b"QUOTE" + R.report_data(binding(matrix_sha256="9" * 64)),
                                     b"cipher")}
    elif bad == "quote_fails":
        kw = {"rel": release(quote=b"NOTAQUOTE")}
    else:
        b = binding()
        kw = {"rel": R.RecipeRelease(b, b"QUOTE" + R.binding_digest(b) + b"\x00" * 32, b"cipher")}
    with pytest.raises(R.RecipeRefused):
        check(**kw)


def test_binding_shape_is_strict():
    doc = binding().doc()
    with pytest.raises(R.RecipeRefused):
        R.parse_binding({**doc, "extra": 1})
    with pytest.raises(R.RecipeRefused):
        R.parse_binding({**doc, "target_round": 1.0})
    with pytest.raises(R.RecipeRefused):
        R.parse_binding({**doc, "head_sha256": "A" * 64})


def test_the_publisher_opens_only_the_bound_recipe():
    train = b"print('train')"
    plain = json.dumps({"format": R.PLAIN_FORMAT,
                        "train_py_b64": base64.b64encode(train).decode(),
                        "day0_b64": None}).encode()
    b = binding(train_py_sha256=hashlib.sha256(train).hexdigest(), day0_sha256="")
    assert R.open_recipe(b"cipher", b, lambda c: plain) == (train, None)
    with pytest.raises(R.RecipeRefused):
        R.open_recipe(b"cipher", b, lambda c: None)           # the round has not passed
    with pytest.raises(R.RecipeRefused):
        R.open_recipe(b"other", b, lambda c: plain)
    with pytest.raises(R.RecipeRefused):
        R.open_recipe(b"cipher", binding(), lambda c: plain)  # train.py hash differs


def test_recipe_book_and_winner_only_publishing():
    book = R.RecipeBook().add(3, binding())
    assert book.heads() == {HEAD}
    assert R.RecipeBook.from_dict(book.to_dict()) == book
    assert book.keep([]).heads() == frozenset()
    pub = R.PublishBook().record(5, [HEAD]).record(6, [HEAD, "c" * 64])
    assert pub.first_paid == ((HEAD, 5), ("c" * 64, 6))
    assert pub.due(5) == () and pub.due(6) == (HEAD,)
    assert set(pub.due(7)) == {HEAD, "c" * 64}
    assert R.PublishBook.from_dict(pub.to_dict()) == pub


def test_the_quote_verifier_holds_the_approved_image_and_application(monkeypatch):
    from fugal_subnet.tee import attestation
    rd = R.report_data(binding())
    app = "c" * 64

    class Q:
        rtmr3 = "r3"
    monkeypatch.setattr(attestation, "parse_quote", lambda q: Q())
    monkeypatch.setattr(attestation, "td_is_debug", lambda q: False)
    monkeypatch.setattr(attestation, "measurement_id", lambda q: "m-ok")
    monkeypatch.setattr(attestation, "extract_report_data", lambda q: rd)
    monkeypatch.setattr(attestation, "replay_event_log",
                        lambda log, imr: ("r3", {"compose-hash": bytes.fromhex(app)}))
    sig = []

    def unwrap(blob):
        return blob, [{"event": "x"}]
    v = R.quote_verifier({"m-ok": {app}}, verify_signature=lambda q: sig.append(q), unwrap=unwrap)
    assert check(rel=release(quote=b"raw"), verify_quote=v) == binding()
    assert sig == [b"raw"]
    for table in ({"m-other": {app}}, {"m-ok": set()}, {"m-ok": {"d" * 64}}):
        bad = R.quote_verifier(table, verify_signature=lambda q: None, unwrap=unwrap)
        with pytest.raises(R.RecipeRefused):
            check(rel=release(quote=b"raw"), verify_quote=bad)
    no_log = R.quote_verifier({"m-ok": {app}}, verify_signature=lambda q: None,
                              unwrap=lambda b: (b, None))
    with pytest.raises(R.RecipeRefused):
        check(rel=release(quote=b"raw"), verify_quote=no_log)


# --- the plan --------------------------------------------------------------------------------------


def test_cutoff_is_minute_66_on_finney_with_the_fallback_at_60():
    assert P.cutoff_blocks(360) == 30 and P.cutoff_blocks(360, fallback=True) == 60
    assert P.cutoff_block(10, 360) == 3600 - 30
    assert P.commit_blocks(360) == 5
    assert P.cutoff_blocks(20) > P.commit_blocks(20) >= 1       # a short local epoch


def test_plan_and_proposal_fields():
    f = P.plan_field(12, "f" * 64)
    assert f == "plan:e00000012:" + "f" * 64 and len(f) <= 128
    assert P.parse_plan_field(f, 12) == "f" * 64
    assert P.parse_plan_field(f, 13) is None
    assert P.parse_plan_field("plan:e00000012:" + "F" * 64, 12) is None
    assert P.parse_propose_field(P.propose_field("lab/m@enabled")) == ("lab/m", "enabled")
    assert P.parse_propose_field("propose:lab/m@disabled") is None
    assert P.parse_propose_field("proposal:" + "a" * 64) is None


def _read(commits, block=1000):
    return P.CutoffRead(epoch=3, block=block, block_hash="ab" * 32, commits=tuple(commits))


def test_contenders_exclude_late_heads_copies_and_unfetched_ones():
    h = {n: hashlib.sha256(n.encode()).hexdigest() for n in ("A", "B", "C", "D", "E", "F")}
    owners = {h["A"]: ("ckA", "hkA"), h["B"]: ("ckB", "hkB"), h["C"]: ("ckX", "hkX"),
              h["D"]: ("ckD", "hkD"), h["E"]: ("ckE", "hkE"), h["F"]: ("ckF", "hkF")}
    read = _read([
        P.Commit("hkA", "ckA", 900, h["A"]),
        P.Commit("hkB", "ckB", 1001, h["B"]),                 # after the cutoff block
        P.Commit("hkC", "ckC", 800, h["C"]),                  # a copy of ckX's head
        P.Commit("hkD", "ckD", 700, h["D"]),                  # the root could not fetch it
        P.Commit("hkF", "ckF", 600, h["F"]),                  # the holder's own head
    ])
    seat = S.SeatState(epoch=2, holder=S.Slot(h["F"], "ckF"), holder_since=1,
                       history=(S.Slot(h["E"], "ckE"),))
    got = P.contenders(read, seat, owner_of=lambda x: owners.get(x),
                       first_block_of=lambda x: 1 if x in owners else None,
                       is_copy=lambda ck, x, hk: owners[x][0] != ck,
                       have=lambda x: x != h["D"])
    roles = {c.head: c.role for c in got}
    assert roles == {h["A"]: X.ROLE_CHALLENGER, h["F"]: X.ROLE_HOLDER, h["E"]: X.ROLE_HISTORY}


def test_proposals_come_from_the_cutoff_read_only():
    read = _read([P.Commit("hk1", "ck1", 999, "", P.propose_field("lab/a@high")),
                  P.Commit("hk2", "ck2", 1001, "", P.propose_field("lab/b@high")),
                  P.Commit("hk3", "ck3", 10, "", "garbage")])
    assert [(p.model, p.effort, p.coldkey) for p in P.proposals(read)] == [
        ("lab/a", "high", "ck1")]


def test_a_plan_parses_only_in_its_canonical_form_and_holds_no_scores():
    from tests.test_v6_epoch_sim import B_, H1, A, make_world
    w = make_world()
    w.heads[H1] = ("ck1", "hk1", 10, {"tool": B_, "chat": A})
    built, *_ = w.plan_for(1)
    raw = built.plan_bytes()
    plan = P.parse(raw, plan_sha256=built.plan_hash())
    assert plan.epoch == 1 and plan.spec.bstar == B_
    assert set(built.doc) == set(P.PLAN_KEYS)
    text = raw.decode()
    for word in ("weight", "bound", "evidence", "W1", "W2"):
        assert word not in text
    with pytest.raises(P.PlanRefused):
        P.parse(raw, plan_sha256="0" * 64)
    with pytest.raises(P.PlanRefused):
        P.parse(json.dumps(built.doc, indent=1).encode())
    with pytest.raises(P.PlanRefused):
        P.parse(raw.replace(b'"needed":', b'"needed":1.0,"x":'))
