"""Head format 2 (v0.12.0; fugal_subnet/head_v2.py, from protocol v5.1.1's block).

An optional hidden layer evaluated exactly (binary32 rounding of each unit,
fsum, the pinned threshold table), picks on the per-entry pick costs as
today, row-norm caps on every head, and the gate: before the block, loading
is today's byte for byte. The fast path (float64 matrix
products inside a proven band) must give the exact path's integers on
random and adversarial heads, in any row or question order.
No network, no spend, no backbone.
"""
from __future__ import annotations

import io
import struct
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from fugal_subnet import head_eval, head_odds, head_v2
from fugal_subnet import menu_state as ms
from fugal_subnet.head_odds import ODDS_SCALE, picks_and_odds_v4
from fugal_subnet.head_v2 import Mlp
from fugal_subnet.vendor import success_contract as contract
from tests import menu_fixtures as mf

DIM = 1024
SETTINGS = settings(max_examples=30, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
MENU = mf.state(epoch=101)
IDS = list(MENU.ids())


def _hidden(n, seed=1):
    h = np.random.RandomState(seed).randn(n, DIM).astype(np.float32)
    return h / np.linalg.norm(h, axis=1, keepdims=True)


def _rows(rng, n, width, norm):
    a = rng.standard_normal((n, width))
    return a / np.linalg.norm(a, axis=1, keepdims=True) * norm


def _v2_arrays(models, *, H=16, seed=0, norm=2.9, dtype=np.float32):
    rng = np.random.default_rng(seed)
    n = len(models)
    z = dict(W1=_rows(rng, H, DIM, norm).astype(dtype), b1=(rng.standard_normal(H) * .1).astype(dtype),
             W2=_rows(rng, n, H, norm).astype(dtype), b2=rng.standard_normal(n).astype(dtype),
             head_format=np.asarray(2), models=np.asarray(list(models)),
             contract=np.asarray(contract.CONTRACT), profile_id=np.asarray(contract.PROFILE_ID),
             backbone_revision=np.asarray(contract.REVISION), provenance=np.asarray("test"),
             lam=np.asarray(1.0))
    return z


def _bytes(z) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **z)
    return buf.getvalue()


def _linear(models, norm=1.0, seed=0):
    rng = np.random.default_rng(seed)
    n = len(models)
    return dict(W=_rows(rng, n, DIM, norm).astype(np.float32),
                b=rng.standard_normal(n).astype(np.float32), models=np.asarray(list(models)),
                contract=np.asarray(contract.CONTRACT), profile_id=np.asarray(contract.PROFILE_ID),
                backbone_revision=np.asarray(contract.REVISION), provenance=np.asarray("test"),
                lam=np.asarray(1.0))


# --- binary32 rounding -------------------------------------------------------------------


def test_binary32_rounding_is_ieee_nearest_even():
    head_v2._check_rounding()
    for x, want in head_v2._ROUNDING_CASES:
        assert head_v2.round_f32(x) == want
        assert struct.unpack("<f", struct.pack("<f", x))[0] == want


# --- the gate and the format ------------------------------------------------------------


def test_before_the_block_a_format_2_head_is_refused_as_today():
    raw = _bytes(_v2_arrays(IDS))
    with pytest.raises(ValueError, match="unsupported head fields"):
        head_eval.load_head_v4(raw)
    assert head_eval.v4_head_verdict(raw, MENU) is not None
    head = head_eval.load_head_v4(raw, v2_rules=True)
    assert head.W is None and head.b is None and head.mlp.hidden == 16
    assert head_eval.head_format(raw) == 2 and head_eval.v4_head_verdict(raw, MENU, v2_rules=True) is None


def test_a_linear_head_loads_the_same_with_or_without_the_rules_under_the_cap():
    raw = _bytes(_linear(IDS, norm=1.0))
    a, b = head_eval.load_head_v4(raw), head_eval.load_head_v4(raw, v2_rules=True)
    assert np.array_equal(a.W, b.W) and a.mlp is None and b.mlp is None
    assert head_eval.head_format(raw) == 1


@pytest.mark.parametrize("mutate,why", [
    (lambda z: z.update(W=np.zeros((3, DIM), np.float32), b=np.zeros(3, np.float32)), "never both"),
    (lambda z: z.update(T2=np.zeros((3, 16), np.float32), t2=np.zeros(3, np.float32)),
     "unsupported head fields"),                       # the token output was dropped
    (lambda z: z.update(head_format=np.asarray(3)), "head_format"),
    (lambda z: z.update(head_format=np.asarray(2.0)), "head_format"),
    (lambda z: z.update(W1=np.zeros((0, DIM), np.float32), b1=np.zeros(0, np.float32)), "W1 must"),
    (lambda z: z.update(W1=np.zeros((65, DIM), np.float32)), "W1 must"),
    (lambda z: z.update(W1=z["W1"][:, :512]), "W1 must"),
    (lambda z: z.update(b1=np.zeros(15, np.float32)), "b1 must have shape"),
    (lambda z: z.update(W2=z["W2"][:, :4]), "W2 must have shape"),
    (lambda z: z.update(W2=z["W2"].astype(np.float16)), "little-endian"),
    (lambda z: z.update(b2=np.full(3, 2e6, np.float32)), "larger than"),
    (lambda z: z.update(b1=np.full(16, np.nan, np.float32)), "not finite"),
    (lambda z: z.update(extra=np.zeros(1)), "unsupported head fields"),
    (lambda z: z.pop("lam"), "unsupported head fields"),
])
def test_a_malformed_format_2_head_is_refused(mutate, why):
    z = _v2_arrays(IDS)
    mutate(z)
    with pytest.raises(ValueError, match=why):
        head_eval.load_head_v4(_bytes(z), v2_rules=True)


def test_float64_format_2_heads_load():
    h = head_eval.load_head_v4(_bytes(_v2_arrays(IDS, dtype=np.float64)), v2_rules=True)
    assert h.mlp.W1.dtype == np.float64


# --- the caps ---------------------------------------------------------------------------


def test_the_linear_cap_applies_from_the_block_only():
    raw = _bytes(_linear(IDS, norm=float(head_v2.ROW_NORM_CAP_LINEAR) * 1.01))
    head_eval.load_head_v4(raw)                                  # before the block: today's
    with pytest.raises(ValueError, match="L2 norm above the cap"):
        head_eval.load_head_v4(raw, v2_rules=True)


def test_the_final_caps():
    assert head_v2.ROW_NORM_CAP_LINEAR == 10 and head_v2.ROW_NORM_CAP_HIDDEN == 3


@pytest.mark.parametrize("key", ["W1", "W2"])
def test_the_hidden_cap_applies_to_every_layer(key):
    z = _v2_arrays(IDS)
    a = z[key].astype(np.float64)
    a[1] *= float(head_v2.ROW_NORM_CAP_HIDDEN) * 1.001 / np.linalg.norm(a[1])
    z[key] = a.astype(np.float32)
    with pytest.raises(ValueError, match=f"{key} row 1"):
        head_eval.load_head_v4(_bytes(z), v2_rules=True)


def test_the_cap_is_exact_at_the_boundary():
    cap = head_v2.ROW_NORM_CAP_HIDDEN
    row = np.zeros((1, 64))
    row[0, 0] = float(cap)
    assert head_v2.row_over_cap(row, cap) is None                # exactly at the cap
    row[0, 1] = 2.0 ** -60                                       # cap^2 + 2^-120: a float sum
    assert float(cap) ** 2 + 2.0 ** -120 == float(cap) ** 2      # cannot see it ...
    assert head_v2.row_over_cap(row, cap) == 0                   # ... the exact check does


# --- the exact forward pass and the fast one ---------------------------------------------


def _mlp(seed, H, n, *, w1=3.0, w2=3.0, loud=1.0):
    rng = np.random.default_rng(seed)
    return Mlp(W1=(_rows(rng, H, DIM, w1) * loud).astype(np.float32),
               b1=(rng.standard_normal(H) * .1 * loud).astype(np.float32),
               W2=(_rows(rng, n, H, w2) * loud).astype(np.float32),
               b2=rng.standard_normal(n).astype(np.float32))


@given(seed=st.integers(0, 2 ** 31), H=st.integers(1, 64), n=st.integers(1, 9),
       loud=st.sampled_from([1e-3, 1.0, 50.0, 3000.0]))
@SETTINGS
def test_the_fast_path_is_the_exact_path(seed, H, n, loud):
    mlp = _mlp(seed, H, n, loud=loud)
    hid = _hidden(12, seed % 1000)
    assert np.array_equal(head_v2.forward(mlp, hid, range(n)),
                          head_v2.forward_exact(mlp, hid, range(n)))


def test_adversarial_values_on_every_decision_go_exact_and_agree():
    """Hidden units on a binary32 rounding tie and at zero (ReLU), logits on
    thresholds: the fast path must notice and agree with the exact one."""
    hid = np.zeros((4, DIM), np.float32)
    hid[:, 0] = 1.0
    hid[1, 1] = 2.0 ** -30
    hid[2, 2] = -(2.0 ** -40)
    W1 = np.zeros((4, DIM), np.float64)
    W1[:, 0] = [1.0, 1.0, 0.0, 1e-30]
    W1[1, 1] = 1.0
    W1[2, 2] = 1.0
    b1 = np.array([2.0 ** -24, 3 * 2.0 ** -24, 0.0, -1e-30])     # ties, an exact zero, a sign
    t = head_odds.thresholds()
    W2 = np.zeros((3, 4))
    W2[0, 0] = 0.0
    W2[1, 3] = 1.0
    W2[2, 1] = 0.5
    b2 = np.array([t[6000], t[5000], t[4000]])            # logits exactly on thresholds
    mlp = Mlp(W1, b1, W2, b2)
    fast = head_v2.forward(mlp, hid, range(3))
    exact = head_v2.forward_exact(mlp, hid, range(3))
    assert np.array_equal(fast, exact)
    a = head_v2.activations_exact(mlp, hid[0].astype(np.float64))
    assert a[0] == 1.0 and a[2] == 0.0 and a[3] == 0.0           # tie to even; ReLU
    assert head_v2.activations_exact(mlp, hid[1].astype(np.float64))[1] == 1.0 + 2.0 ** -22
    assert exact[0, 0] == 6001


@given(seed=st.integers(0, 2 ** 31))
@SETTINGS
def test_the_result_does_not_depend_on_row_or_question_order(seed):
    mlp = _mlp(seed, 24, 6)
    hid = _hidden(10, seed % 997)
    o = head_v2.forward(mlp, hid, range(6))
    rev = Mlp(mlp.W1[::-1].copy(), mlp.b1[::-1].copy(), mlp.W2[:, ::-1].copy(),
              mlp.b2)                                             # hidden units permuted
    o2 = head_v2.forward(rev, hid[::-1], list(range(6))[::-1])
    assert np.array_equal(o, o2[::-1, ::-1])


def test_the_exact_path_reads_no_blas(monkeypatch):
    mlp = _mlp(3, 8, 3)
    hid = _hidden(3)
    want = head_v2.forward_exact(mlp, hid, range(3))

    def boom(*a, **k):
        raise AssertionError("BLAS on the exact path")
    monkeypatch.setattr(np, "dot", boom)
    monkeypatch.setattr(np, "matmul", boom)
    assert np.array_equal(want, head_v2.forward_exact(mlp, hid, range(3)))


# --- picks ------------------------------------------------------------------------------


def _brute_picks(head, state, hid, lam):
    """argmax of odds / ODDS_SCALE - lam x pick cost(e) in Fractions, ties to
    the earlier entry, from the exact path alone."""
    mlp, ids = head.mlp, state.ids()
    rows = head_odds.menu_rows(head.models, ids)
    costs = ms.pick_costs(state)
    out = []
    for q in range(len(hid)):
        a = head_v2.activations_exact(mlp, hid[q].astype(np.float64))
        best, best_u = None, None
        for j, e in enumerate(state.entries):
            if rows[j] is None:
                continue
            o = head_odds.odds_of_logit(head_v2.logit_exact(mlp, rows[j], a))
            u = Fraction(o, ODDS_SCALE) - lam * costs[e.id]
            if best_u is None or u > best_u:
                best, best_u = e.id, u
        out.append(best)
    return tuple(out)


@pytest.mark.parametrize("lam", [Fraction(1), Fraction(2000)])
def test_picks_are_the_exact_argmax_on_the_per_entry_costs(lam):
    head = head_eval.load_head_v4(_bytes(_v2_arrays(IDS, seed=5)), v2_rules=True)
    hid = _hidden(40, 9)
    got = picks_and_odds_v4(head, MENU, hid, lam=lam)
    assert got.picks == _brute_picks(head, MENU, hid, lam)


def test_equal_utilities_go_to_the_earlier_entry():
    free = mf.state(epoch=101)
    import dataclasses
    free = dataclasses.replace(free, entries=tuple(
        dataclasses.replace(e, price_in=0, price_out=0) for e in free.entries))
    z = _v2_arrays(IDS, seed=2)
    z["W2"] = np.zeros_like(z["W2"])
    z["b2"] = np.zeros(3, np.float32)
    head = head_eval.load_head_v4(_bytes(z), v2_rules=True)
    assert set(picks_and_odds_v4(head, free, _hidden(5)).picks) == {IDS[0]}


def test_v4_era_pair_odds_refuse_a_format_2_head():
    head = head_eval.load_head_v4(_bytes(_v2_arrays(IDS)), v2_rules=True)
    with pytest.raises(ValueError, match="no linear rows"):
        head_odds.pair_odds_v4(head, MENU, _hidden(2), IDS[:2])
    with pytest.raises(ValueError, match="no linear rows"):
        head_odds.pair_odds_v4_many([head], MENU, _hidden(2), IDS[:2])


# --- the gate and the trial ---------------------------------------------------------------


def test_the_gate_and_the_trial_follow_the_v511_block(monkeypatch):
    """The mechanism, at a 40-epoch trial; v0.12.0 ships 0 (no trial)."""
    from fugal_subnet import v5_rules
    assert head_v2.TRIAL_EPOCHS == 0
    monkeypatch.setattr(head_v2, "TRIAL_EPOCHS", 40)
    bpe = v5_rules.BLOCKS_PER_EPOCH
    block = 30000 * bpe
    assert not head_v2.active(10 ** 6, None) and not head_v2.trial(10 ** 6, None)
    assert not head_v2.active(29999, block) and head_v2.active(30000, block)
    assert head_v2.trial(30000, block) and head_v2.trial(30000 + head_v2.TRIAL_EPOCHS - 1, block)
    assert not head_v2.trial(30000 + head_v2.TRIAL_EPOCHS, block)
    assert not head_v2.trial(29999, block)
    assert head_v2.trial_end(block) == 30040


def test_the_writers_produce_heads_that_load():
    rng = np.random.default_rng(0)
    z = head_v2.make_head_v2(_rows(rng, 8, DIM, 2.0), np.zeros(8), _rows(rng, 3, 8, 2.0),
                             np.zeros(3), IDS, "prov", 1.0)
    assert head_eval.head_format(_bytes(z)) == 2 and z["W1"].dtype == np.float32
    zl = head_v2.make_head_linear(_rows(rng, 3, DIM, 2.0), np.zeros(3), IDS, "prov", 1.0)
    assert head_eval.head_format(_bytes(zl)) == 1
    with pytest.raises(ValueError, match="cap"):
        head_v2.make_head_linear(_rows(rng, 3, DIM, 50.0), np.zeros(3), IDS, "prov", 1.0)


# --- the gate on every reader --------------------------------------------------------------


def test_verification_reads_the_head_under_the_rules_of_its_epoch():
    from fugal_subnet import v5_rules
    from fugal_subnet.tee import verify

    raw = _bytes(_v2_arrays(IDS))
    before = verify.expected_v5(MENU, epoch=MENU.epoch, nonce=b"n" * 32, pool=[], hotkey="hk",
                                v511_block=(MENU.epoch + 1) * v5_rules.BLOCKS_PER_EPOCH)
    after = verify.expected_v5(MENU, epoch=MENU.epoch, nonce=b"n" * 32, pool=[], hotkey="hk",
                               v511_block=MENU.epoch * v5_rules.BLOCKS_PER_EPOCH)
    assert not before.v4.head_v2_rules and after.v4.head_v2_rules
    assert verify._v4_head_check(raw, before.v4) is not None
    assert verify._v4_head_check(raw, after.v4) is None
    over = _bytes(_linear(IDS, norm=float(head_v2.ROW_NORM_CAP_LINEAR) * 2))
    assert verify._v4_head_check(over, before.v4) is None          # today's acceptance
    assert "cap" in verify._v4_head_check(over, after.v4)


def test_the_td_reads_the_head_under_the_same_rules():
    from fugal_subnet.tee import td_v5

    assert td_v5.V5EpochInputs(epoch=1, v4=None, exam=None).head_v2_rules is False


def test_v53_hidden_max_128_gate_and_exact_parity():
    from fugal_subnet import v5_rules
    from fugal_subnet.tee import verify

    rng = np.random.default_rng(128)
    z128 = head_v2.make_head_v2(
        _rows(rng, 128, DIM, 2.0), np.zeros(128, dtype=np.float32),
        _rows(rng, len(IDS), 128, 2.0), np.zeros(len(IDS), dtype=np.float32),
        IDS, "v53-128", 1.0, hidden_max=head_v2.HIDDEN_MAX_V5_3)
    raw128 = _bytes(z128)
    # Pre-v5.3 rejects H=128; from v5.3 block accepts H=128 and rejects H=129.
    b_ep = MENU.epoch * v5_rules.BLOCKS_PER_EPOCH
    before = verify.expected_v5(MENU, epoch=MENU.epoch, nonce=b"n" * 32, pool=[], hotkey="hk",
                                v511_block=b_ep, v53_block=(MENU.epoch + 1) * v5_rules.BLOCKS_PER_EPOCH)
    after = verify.expected_v5(MENU, epoch=MENU.epoch, nonce=b"n" * 32, pool=[], hotkey="hk",
                               v511_block=b_ep, v53_block=b_ep)
    assert before.v4.head_v2_hidden_max == 64
    assert after.v4.head_v2_hidden_max == 128
    assert verify._v4_head_check(raw128, before.v4) is not None
    assert verify._v4_head_check(raw128, after.v4) is None
    with pytest.raises(ValueError, match="128"):
        head_v2.make_head_v2(
            _rows(rng, 129, DIM, 2.0), np.zeros(129, dtype=np.float32),
            _rows(rng, len(IDS), 129, 2.0), np.zeros(len(IDS), dtype=np.float32),
            IDS, "v53-129", 1.0, hidden_max=head_v2.HIDDEN_MAX_V5_3)
    # Exact vs fast-path parity at H=128.
    art = head_eval.load_head_v4(raw128, v2_rules=True, hidden_max=head_v2.HIDDEN_MAX_V5_3)
    H = _rows(rng, 12, DIM, 1.0).astype(np.float32)
    np.testing.assert_array_equal(
        head_v2.forward(art.mlp, H, [0, 1, 2]),
        head_v2.forward_exact(art.mlp, H, [0, 1, 2]),
    )
