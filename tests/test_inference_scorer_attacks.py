"""The mechanism-1 attack suite (fugal_subnet/inference/attacks.py), each
case held, and the load-bearing ones shown to break once the rule that holds
them is taken out: the rule, not the shape of the case, is what holds."""
from __future__ import annotations

import pytest

from fugal_subnet.inference import artifact, ledger_scorer, pool
from fugal_subnet.inference import attacks as suite

# What each case must come to. BLOCKED: nothing is paid on it. SURVIVED: it is
# scored (or waited on) and the attack's aim did not happen.
SURVIVED = {"total_above_pool", "hotkey_never_registered", "dust_earners", "store_is_slow",
            "no_earner_registered", "price_pushed_down_in_the_pinned_block"}
NAMES = [name for name, _build, _gain in suite.CASES]


@pytest.mark.parametrize("name", NAMES)
def test_the_case_holds(name):
    result = suite.run_case(name)
    assert result["verdict"] == ("SURVIVED" if name in SURVIVED else "BLOCKED"), result
    assert result["gain"] and result["detail"]


def test_the_suite_covers_the_named_surfaces():
    """The cases the package's brief names, each present under some name."""
    assert len(NAMES) == len(set(NAMES)) >= 30
    for needle in ("forged_manifest", "replayed_epoch", "wrong_netuid", "money_is_a_float",
                   "money_is_negative", "money_is_a_bool", "duplicate_rows", "oversize_rows_file",
                   "total_above_pool", "uid_changed_hands", "hotkey_case_changed",
                   "hotkey_with_whitespace", "price_pushed_down_in_the_pinned_block",
                   "ledger_takes_the_pushed_down_price", "pinned_one_block_early",
                   "pinned_one_block_late", "compressed_bomb"):
        assert needle in NAMES


def test_the_suite_runs_clean_as_a_program(capsys):
    assert suite.main() == 0
    out = capsys.readouterr().out
    assert f"{len(NAMES)} cases" in out and "0 BROKEN" in out


def test_a_case_that_raises_is_a_finding_not_a_pass(monkeypatch):
    monkeypatch.setattr(suite, "publish", lambda *a, **k: 1 / 0)
    assert suite.run_case("forged_manifest")["verdict"] == "BROKEN"
    monkeypatch.undo()
    monkeypatch.setattr(ledger_scorer, "decide", lambda *a, **k: 1 / 0)
    assert suite.run_case("duplicate_rows")["verdict"] == "BROKEN"


# ── the rule is what holds ──────────────────────────────────────────────────

def test_without_the_signature_check_a_forged_manifest_pays(monkeypatch):
    monkeypatch.setattr(artifact, "_signer", lambda manifest, signature, keys: suite.TEST_KEY_ID)
    assert suite.run_case("forged_manifest")["verdict"] == "BROKEN"
    assert suite.run_case("manifest_changed_after_signing")["verdict"] == "BROKEN"


def test_a_replayed_epoch_is_held_twice(monkeypatch):
    """By the epoch written in every file, and again by its blocks: an
    earlier epoch's pinned block is before this ledger epoch's end."""
    monkeypatch.setattr(artifact, "_identity", lambda *a, **k: None)
    result = suite.run_case("replayed_epoch")
    assert result["verdict"] == "BROKEN" and "wrong_block" in result["detail"]   # still all-burn
    monkeypatch.setattr(ledger_scorer, "check_blocks", lambda *a, **k: None)
    result = suite.run_case("replayed_epoch")
    assert result["verdict"] == "BROKEN" and "paid" in result["detail"]


def test_without_the_block_window_a_chosen_block_pays(monkeypatch):
    monkeypatch.setattr(ledger_scorer, "check_blocks", lambda *a, **k: None)
    assert "paid" in suite.run_case("pinned_before_the_epoch_ended")["detail"]
    assert "paid" in suite.run_case("pinned_one_block_early")["detail"]
    assert "paid" in suite.run_case("pinned_one_block_late")["detail"]
    assert "paid" in suite.run_case("published_in_the_future")["detail"]


def test_without_the_pool_check_an_understated_pool_pays(monkeypatch):
    monkeypatch.setattr(pool, "check", lambda summary, own: None)
    assert "paid" in suite.run_case("pool_understated")["detail"]
    assert "paid" in suite.run_case("pool_inputs_right_total_wrong")["detail"]


def test_without_the_price_rule_a_pushed_down_spot_price_shrinks_the_pool(monkeypatch):
    """With the spot price alone as the price, one trade in the pinned block
    makes the pool a hundredth and every earner's share larger."""
    monkeypatch.setattr(pool.AlphaPrice, "chosen", property(lambda self: self.spot_ppb))
    result = suite.run_case("price_pushed_down_in_the_pinned_block")
    assert result["verdict"] == "BROKEN" and "moved with the spot price" in result["detail"]


def test_without_the_second_uid_read_a_departed_miners_uid_is_paid(monkeypatch):
    def pinned_only(hotkeys_pinned, hotkeys_now):
        return {hotkey: uid for uid, hotkey in enumerate(hotkeys_pinned)}

    monkeypatch.setattr(ledger_scorer, "uid_table", pinned_only)
    result = suite.run_case("uid_changed_hands")
    assert result["verdict"] == "BROKEN" and "new holder is paid" in result["detail"]


def test_without_the_cutoff_a_withheld_ledger_never_burns(monkeypatch):
    cutoff = suite.World().cutoff
    monkeypatch.setattr(suite.World, "cutoff", property(lambda self: cutoff))
    monkeypatch.setattr(ledger_scorer, "CUTOFF_BLOCKS", -10**9)
    result = suite.run_case("store_withholds")
    assert result["verdict"] == "BROKEN" and "pending" in result["detail"]


def test_without_the_freshness_bound_an_old_price_values_the_pool(monkeypatch):
    monkeypatch.setattr(pool, "TAO_USD_MAX_AGE_BLOCKS", 10**9)
    assert "paid" in suite.run_case("stale_tao_usd_price")["detail"]


def test_without_the_encoding_refusal_a_compressed_body_is_not_what_was_signed(monkeypatch):
    """Take the refusal out and the fetch reads the bytes on the wire (the
    gzip), which are not the signed file: still nothing paid, but refused
    for the wrong rule. The encoding is what refuses it first."""
    import httpx

    real = httpx.Headers.get

    def no_encoding(self, key, default=None):
        return default if str(key).lower() == "content-encoding" else real(self, key, default)

    monkeypatch.setattr(httpx.Headers, "get", no_encoding)
    result = suite.run_case("compressed_bomb")
    assert result["verdict"] == "BROKEN" and "burned for" in result["detail"]
