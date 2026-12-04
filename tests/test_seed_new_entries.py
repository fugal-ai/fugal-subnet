"""v5.2 seed: entries with no published history (scripts/build_menu_v5_2_seed.py `--new`) and
the script that measures them (scripts/experiments/measure_new_entries.py, dry run only).

A new entry is what a proposal for its request would be once its gates made it full: the
listing's answer limit, the rule price within the price step of its dearer pinned host's
listed price, the measured token means, revision 1, no pick table. It must pass what the
root's admission checks (chain_proposals._verdict), or it is refused by the rule's code.
No network, no key, no spend."""
from __future__ import annotations

import dataclasses
import importlib.util
import io
import json
import sys
import urllib.error
from contextlib import redirect_stdout
from fractions import Fraction
from pathlib import Path

import pytest

from fugal_subnet import menu_rules as mr
from fugal_subnet import menu_state as ms
from tests import menu_fixtures as fx

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data" / "observations" / "openrouter_endpoints_2026-12-04T1850Z.json"
NEW_ID = "lab-c/model-new@low"


def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                 # its dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def b():
    return _load("scripts/build_menu_v5_2_seed.py", "build_menu_v5_2_seed")


@pytest.fixture(autouse=True)
def _small(monkeypatch):
    fx.allow_small_menus(monkeypatch)


class _Lists:
    def get(self, kind, ref):
        return fx.ALLOW if (ref.serial, ref.sha256) == (fx.ALLOW.serial, fx.ALLOW.sha256) else None


def _ep(tag, quant, prompt="0.000001", completion="0.000004", limit=65536, effort=True,
        status=0, provider=None):
    return {"tag": tag, "provider_name": provider or tag.split("/")[0],
            "pricing": {"prompt": prompt, "completion": completion},
            "max_completion_tokens": limit, "quantization": quant, "status": status,
            "supported_parameters": ["max_tokens", "reasoning"]
            + (["reasoning_effort"] if effort else [])}


def _page(model, *eps) -> bytes:
    return json.dumps({"data": {"id": model, "endpoints": list(eps)}}).encode()


PAGES = {
    "lab-c/model-new": _page("lab-c/model-new",
                             _ep("host-a/fp8", "fp8", limit=65536),
                             _ep("host-b/fp8", "fp8", "0.000002", "0.000005", limit=32768),
                             _ep("host-x/fp8", "fp8"),                    # not on the list
                             _ep("host-a", "unknown"),                    # third party, no quant
                             _ep("host-c/fp4", "fp4", effort=False),
                             _ep("host-e/fp8", "fp8", limit=0)),          # states no limit
    "lab-z/blocked": _page("lab-z/blocked", _ep("host-a/fp8", "fp8")),
    "lab-a/model-one": _page("lab-a/model-one", _ep("host-a/fp8", "fp8"), _ep("host-b/fp8", "fp8")),
    "lab-b/model-two": _page("lab-b/model-two", _ep("host-c", "unknown", provider="H")),
}


def item(model="lab-c/model-new", effort="low", hosts=("host-a/fp8", "host-b/fp8"), quant="fp8",
         **over):
    out = {"id": f"{model}@{effort}" if effort else model, "model": model,
           "reasoning": {"effort": effort} if effort else {"enabled": True},
           "provider": {"order": list(hosts), "allow_fallbacks": False}, "quantization": quant,
           "mean_in": 412_345, "mean_out": 987_654, "token_pairs": 40}
    out.update(over)
    return out


def menus():
    old = fx.state(epoch=90, retired=(ms.Retired(NEW_ID, 80, ms.REASON_GATE_ANSWERED, 128),))
    return [old]


def build(b, new, ids=("lab-a/model-one@high",), pages=PAGES, **kw):
    return b.build(list(ids), menus(), dict(pages), lists=_Lists(), new=new, **kw)


# --- what a new entry becomes ----------------------------------------------------------------


def test_a_new_entry_is_what_a_proposal_made_full_would_be(b):
    seed, refused, notes = build(b, [item()], epoch=100)
    assert refused == []
    e = seed.entry(NEW_ID)
    # The listing's answer limit (the smaller pinned host's), revision 1, measured means.
    assert (e.rev, e.max_tokens, e.provider_order, e.quantization) == (
        1, 32768, ("host-a/fp8", "host-b/fp8"), "fp8")
    assert (e.mean_in, e.mean_out, e.token_pairs) == (412_345, 987_654, 40)
    # The rule: no lab host, so the median of the hosts at 8 bits or more of the page.
    assert (e.price_in, e.price_out) == (1_000_000, 4_000_000)
    # A seed entry: full from 0 (reseed_state makes it R), nothing measured, no pick table.
    assert (e.joined_epoch, e.scored_from, e.measured_rate, e.proposer, e.explore_pairs,
            e.pick) == (0, 0, ms.measured_rate(0, 0), "", 0, None)
    # Its record in the newest menu leaves with the seed, and the builder says so.
    assert NEW_ID not in {r.id for r in seed.retired}
    assert any(NEW_ID in n and "dropped by the seed" in n for n in notes)
    assert ms.check_caps(seed, ms.READER_PARAMS) is None and ms.check_rules(seed, fx.ALLOW) is None
    # The same inputs give the same bytes.
    again = build(b, [item()], epoch=100)[0]
    assert ms.canonical_json(again) == ms.canonical_json(seed)


def test_reasoning_enabled_is_an_id_without_effort(b):
    seed, refused, _ = build(b, [item(effort=None)])
    assert refused == [] and seed.entry("lab-c/model-new").reasoning == ("enabled", True)


def test_the_rule_price_moves_no_further_than_the_price_step_from_the_listed_price(b):
    pages = dict(PAGES, **{"lab-c/model-new": _page(
        "lab-c/model-new", _ep("host-a/fp8", "fp8", "0.000004", "0.000008"),
        _ep("host-y/fp8", "fp8", "0.0000001", "0.0000002"),
        _ep("host-w/fp8", "fp8", "0.0000001", "0.0000002"))})
    seed, refused, notes = build(b, [item(hosts=("host-a/fp8",))], pages=pages)
    assert refused == []
    e = seed.entry(NEW_ID)
    assert (e.price_in, e.price_out) == (1_000_000, 2_000_000)      # listed / MENU_PRICE_STEP
    assert any("within the price step" in n for n in notes)


def test_a_rule_price_above_the_ceiling_leaves_the_listed_price(b):
    pages = dict(PAGES, **{"lab-c/model-new": _page(
        "lab-c/model-new", _ep("host-a/fp8", "fp8", "0.00002", "0.00008"),
        _ep("host-y/fp8", "fp8", "0.00009", "0.0002"),
        _ep("host-w/fp8", "fp8", "0.00009", "0.0002"))})
    seed, refused, notes = build(b, [item(hosts=("host-a/fp8",))], pages=pages)
    assert refused == []
    assert (seed.entry(NEW_ID).price_in, seed.entry(NEW_ID).price_out) == (20_000_000, 80_000_000)
    assert mr.check_price(20_000_000, 80_000_000) is None
    assert any("above the ceiling" in n for n in notes)


# --- refused by name, with the rule's code -----------------------------------------------------


@pytest.mark.parametrize("given, code", [
    (item(model="lab-z/blocked", hosts=("host-a/fp8",)), "lab_not_allowed"),
    (item(hosts=("host-x/fp8",)), "host_not_allowed"),
    (item(hosts=("host-a",), quant="unknown"), "unknown_quantization"),
    (item(hosts=("host-c/fp4",), quant="fp4"), "effort_unsupported"),
    (item(hosts=("host-d/fp8",)), "not_listed"),                  # on the list, not on the page
    (item(hosts=("host-e/fp8",)), "not_listed"),                  # listed with no answer limit
    (item(model="lab-c/unlisted"), "not_listed"),                 # no page in the snapshot
    (item(hosts=("host-a/fp8", "host-x/fp8")), "host_not_allowed"),
    (item(reasoning=None, id="lab-c/model-new"), "reasoning_not_allowed"),
    (item(token_pairs=ms.TOKEN_MIN_PAIRS - 1), "token_pairs"),
    (item(mean_out=32768 * ms.MILLI + 1), "token_means"),
    (item(id="lab-c/model-new@high"), "malformed"),
    (item(extra=1), "malformed"),
    (item(mean_in=1.5), "malformed"),
    (item(provider={"order": ["host-a/fp8"], "allow_fallbacks": True}), "malformed"),
])
def test_a_new_entry_that_breaks_a_rule_is_refused_by_name(b, given, code):
    seed, refused, _ = build(b, [given])
    name = given["id"]
    assert len(refused) == 1 and refused[0].startswith(f"{name}: {code}"), refused
    assert name not in seed.ids()


def test_a_listed_price_above_the_ceiling_is_refused(b):
    pages = dict(PAGES, **{"lab-c/model-new": _page(
        "lab-c/model-new", _ep("host-a/fp8", "fp8", "0.00003", "0.00008"))})
    _seed, refused, _ = build(b, [item(hosts=("host-a/fp8",))], pages=pages)
    assert refused[0].startswith(f"{NEW_ID}: price_above_ceiling")


def test_an_id_given_twice_is_refused(b):
    _seed, refused, _ = build(b, [item(), item()])
    assert refused == [f"{NEW_ID}: given twice (as an id to copy or as a new entry)"]
    copied = item(model="lab-a/model-one", effort="high")
    _seed, refused, _ = build(b, [copied])
    assert refused == ["lab-a/model-one@high: given twice (as an id to copy or as a new entry)"]


def test_a_new_entry_replaces_an_old_published_one_of_its_id(b):
    """An id once full on a published menu (and retired since) comes back on a fresh request:
    the new entry, not the published one, and the builder says which it replaced."""
    old = fx.state(epoch=80)
    gone = dataclasses.replace(ms.carry(old), serial=old.serial + 1, entries=old.entries[:-1],
                               retired=(ms.Retired("lab-b/model-two", 81, ms.REASON_GONE, 129),))
    pages = dict(PAGES, **{"lab-b/model-two": _page(
        "lab-b/model-two", _ep("host-a/fp8", "fp8"))})
    new = item(model="lab-b/model-two", effort=None, hosts=("host-a/fp8",))
    seed, refused, notes = b.build(["lab-a/model-one@high"], [old, gone], pages, lists=_Lists(),
                                   new=[new])
    assert refused == []
    e = seed.entry("lab-b/model-two")
    assert (e.rev, e.provider_order, e.mean_in) == (1, ("host-a/fp8",), 412_345)
    assert any("replaces its published entry of e80" in n for n in notes)


def test_the_seed_still_must_pass_the_caps_with_new_entries(b, monkeypatch):
    monkeypatch.setattr(ms, "READER_PARAMS", dataclasses.replace(ms.READER_PARAMS, menu_cap=1))
    with pytest.raises(SystemExit, match="compiled caps"):
        build(b, [item()])


# --- the command line -----------------------------------------------------------------------


def _cli_inputs(b, tmp_path):
    rv = tmp_path / "reveals"
    rv.mkdir()
    for i, st in enumerate(menus()):
        (rv / f"{i}.json").write_text(json.dumps({"menu_next": ms.canonical_json(st).decode()}))
    pages = tmp_path / "pages"
    pages.mkdir()
    for model, raw in PAGES.items():
        (pages / f"{model.replace('/', '__')}.json").write_bytes(raw)
    snap = tmp_path / "listing.json"
    snap.write_text(b.snapshot(str(pages), list(PAGES), "T"))
    ids = tmp_path / "ids.txt"
    ids.write_text("lab-a/model-one@high\n")
    return rv, snap, ids


def test_the_command_reads_the_default_new_entries_file_when_it_exists(b, tmp_path, monkeypatch):
    rv, snap, ids = _cli_inputs(b, tmp_path)
    monkeypatch.setattr(b, "OUT_DATA", tmp_path / "a.json")
    monkeypatch.setattr(b, "OUT_PACKAGE", tmp_path / "b.json")
    monkeypatch.setattr(b, "DEFAULT_NEW", tmp_path / "new.json")
    monkeypatch.setattr(b.mp, "ListBook", lambda *_a, **_k: _Lists())
    args = ["build", "--menus", str(rv), "--listing", str(snap), "--ids", str(ids)]
    with redirect_stdout(io.StringIO()):
        assert b.main(args) == 0
    without = (tmp_path / "a.json").read_bytes()
    assert ms.from_json(without).ids() == ("lab-a/model-one@high",)
    (tmp_path / "new.json").write_text(json.dumps([item()]))
    out = io.StringIO()
    with redirect_stdout(out):
        assert b.main(args) == 0
    seed = ms.from_json((tmp_path / "a.json").read_bytes())
    assert seed.ids() == ("lab-a/model-one@high", NEW_ID)
    assert (tmp_path / "b.json").read_bytes() == (tmp_path / "a.json").read_bytes()
    assert "new entries from" in out.getvalue()
    with redirect_stdout(io.StringIO()):
        assert b.main(args + ["--check"]) == 0
        assert b.main(args + ["--new", "none", "--check"]) == 1      # differs without them
        assert b.main(args + ["--new", "none"]) == 0
    assert (tmp_path / "a.json").read_bytes() == without


# --- which lab and host list the seed names -----------------------------------------------------


class _ListsWithNewer(_Lists):
    """The lists a release holds when it ships a newer list than the newest menu names."""

    def __init__(self, newer):
        self.newer = newer

    def newest(self, kind):
        return self.newer


def test_the_seed_names_a_newer_shipped_list_and_refuses_an_older_one(b):
    newer = fx.allowlist(fx.ALLOW.serial + 1, hosts=fx.HOSTS + ("host-f",))
    seed, refused, notes = b.build(["lab-a/model-one@high"], menus(), dict(PAGES),
                                   lists=_ListsWithNewer(newer), new=[item()])
    assert refused == [] and (seed.labs.serial, seed.labs.sha256) == (newer.serial, newer.sha256)
    assert ms.check_rules(seed, newer) is None
    assert any("newer than the newest menu's" in n for n in notes)
    # The same list given directly (a dry run under a draft) names it too.
    again = b.build(["lab-a/model-one@high"], menus(), dict(PAGES), new=[item()], allow=newer)[0]
    assert ms.canonical_json(again) == ms.canonical_json(seed)
    older = fx.allowlist(fx.ALLOW.serial - 1)
    with pytest.raises(SystemExit, match="or a newer one"):
        b.build(["lab-a/model-one@high"], menus(), dict(PAGES), allow=older)
    # A newer list that is not newer than the menu's own is not taken over it.
    seed = b.build(["lab-a/model-one@high"], menus(), dict(PAGES),
                   lists=_ListsWithNewer(fx.ALLOW))[0]
    assert (seed.labs.serial, seed.labs.sha256) == (fx.ALLOW.serial, fx.ALLOW.sha256)


def _draft_list(tmp_path, extra_host: str) -> Path:
    """The shipped list's content one serial up with one more host, unsigned."""
    s = mr.shipped_list(mr.KIND_MENU_ALLOWLIST)
    raw = mr.canonical_list_bytes(mr.KIND_MENU_ALLOWLIST, s.serial + 1, labs=s.labs,
                                  hosts=s.hosts | {extra_host}, first_party=s.first_party,
                                  tiers=s.tiers)
    path = tmp_path / "draft.json"
    path.write_bytes(raw)
    return path


def test_a_draft_list_is_a_dry_run_only(b, tmp_path, monkeypatch):
    rv, snap, ids = _cli_inputs(b, tmp_path)
    draft = _draft_list(tmp_path, "host-z")
    got = b.shipped_or_draft(str(draft))
    assert got.signer == b.DRAFT_SIGNER and got.serial >= 2
    zero = tmp_path / "zero.json"
    zero.write_bytes(mr.canonical_list_bytes(mr.KIND_MENU_ALLOWLIST, 0, labs=got.labs,
                                             hosts=got.hosts, first_party=got.first_party))
    with pytest.raises(SystemExit, match="serial 0"):
        b.shipped_or_draft(str(zero))
    # The command under a draft (the fixtures' list, one serial up) builds and writes nothing.
    fixture_draft = tmp_path / "fixture-draft.json"
    fixture_draft.write_bytes(mr.canonical_list_bytes(
        mr.KIND_MENU_ALLOWLIST, fx.ALLOW.serial + 1, labs=fx.LABS, hosts=fx.HOSTS,
        first_party=fx.FIRST_PARTY))
    monkeypatch.setattr(b, "OUT_DATA", tmp_path / "a.json")
    monkeypatch.setattr(b, "OUT_PACKAGE", tmp_path / "b.json")
    out = io.StringIO()
    with redirect_stdout(out):
        assert b.main(["build", "--menus", str(rv), "--listing", str(snap), "--ids", str(ids),
                       "--new", "none", "--list", str(fixture_draft)]) == 0
    assert f"serial {fx.ALLOW.serial + 1}" in out.getvalue() and "UNSIGNED DRAFT" in out.getvalue()
    assert not (tmp_path / "a.json").exists() and not (tmp_path / "b.json").exists()


# --- the measuring script (dry run; nothing is called) -----------------------------------------


@pytest.fixture
def m():
    return _load("scripts/experiments/measure_new_entries.py", "measure_new_entries")


def test_candidate_settings_parse(m):
    assert m.parse_candidate("lab/x@low") == ("lab/x", ("effort", "low"))
    assert m.parse_candidate("lab/x") == ("lab/x", ("enabled", True))
    assert m.parse_candidate("lab/x@auto") == ("lab/x", None)


def test_the_dry_run_builds_requests_the_builder_takes_and_calls_nothing(m, tmp_path, monkeypatch):
    """On the 2026-12-04T18:50Z snapshot, the shipped signed list and seed: a request auto_propose builds passes the
    seed builder's own check; a model no allowed host serves gets no request. The key is
    never opened."""
    monkeypatch.setattr(m, "KEY_PATH", str(tmp_path / "no-key"))

    def no_network(*_a, **_k):
        raise AssertionError("the dry run called out")
    monkeypatch.setattr("urllib.request.urlopen", no_network)
    out = io.StringIO()
    with redirect_stdout(out):
        assert m.main(["--candidates", "qwen/qwen4-35b-a3b@low,xiaomi/mimo-v2.6-flash-mopd",
                       "--listing", str(SNAPSHOT), "--pool", str(tmp_path / "no-pool.json.gz")]) == 0
    text = out.getvalue()
    assert "qwen/qwen4-35b-a3b@low: ADMISSIBLE" in text
    assert '"order": ["alibaba"]' in text and "seed builder's check: passes" in text
    assert "xiaomi/mimo-v2.6-flash-mopd: NO REQUEST" in text
    assert "host_not_allowed: host 'featherless' is not on the signed list" in text


def test_the_dry_run_under_a_draft_list_takes_its_hosts(m, tmp_path, monkeypatch):
    """`--list`: requests are built under an unsigned draft (here the shipped list plus
    `featherless`), so a model only that host serves gets one; the default is unchanged."""
    monkeypatch.setattr(m, "KEY_PATH", str(tmp_path / "no-key"))

    def no_network(*_a, **_k):
        raise AssertionError("the dry run called out")
    monkeypatch.setattr("urllib.request.urlopen", no_network)
    draft = _draft_list(tmp_path, "featherless")
    args = ["--candidates", "xiaomi/mimo-v2.6-flash-mopd", "--listing", str(SNAPSHOT),
            "--pool", str(tmp_path / "no-pool.json.gz")]
    out = io.StringIO()
    with redirect_stdout(out):
        assert m.main(args + ["--list", str(draft)]) == 0
    text = out.getvalue()
    assert "UNSIGNED DRAFT" in text and "xiaomi/mimo-v2.6-flash-mopd: ADMISSIBLE" in text
    assert '"order": ["featherless/fp8"]' in text
    out = io.StringIO()
    with redirect_stdout(out):
        assert m.main(args) == 0
    assert "xiaomi/mimo-v2.6-flash-mopd: NO REQUEST" in out.getvalue()


def test_the_spend_cap_holds_reservations_and_costs(m):
    budget = m.Budget(Fraction(1))
    assert budget.reserve(Fraction(6, 10))
    budget.settle(Fraction(6, 10), Fraction(1, 10))
    assert budget.spent == Fraction(1, 10) and budget.reserved == 0
    assert not budget.reserve(Fraction(95, 100))         # nothing in flight: refused at once
    assert budget.reserve(Fraction(9, 10))


def test_a_failed_call_reports_its_status_only(m, monkeypatch):
    def refuse(*_a, **_k):
        raise urllib.error.HTTPError("u", 401, "Unauthorized key sk-or-SECRET", {},
                                     io.BytesIO(b'{"error": "key sk-or-SECRET"}'))
    monkeypatch.setattr("urllib.request.urlopen", refuse)
    reply, usage, err = m.call("sk-or-SECRET", {"model": "lab/x", "max_tokens": 1,
                                                "provider": {"order": ["h"]}}, "q")
    assert (reply, usage, err) == (None, {}, "HTTP 401")
