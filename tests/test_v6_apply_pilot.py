"""scripts/v6/apply_pilot.py: the pilot's output written into the release in one command (the
pilot-set block of constants.py, the seed menu, the day-1 B* seed), refusing mock output
unless --test, and the new constants imported before anything is written. $0, no network."""
from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
from pathlib import Path

import pytest

from fugal_subnet.v6 import seat as S
from scripts.v6 import apply_pilot as A

ROOT = Path(__file__).resolve().parents[1]


def _repo(tmp_path) -> Path:
    repo = tmp_path / "repo"
    (repo / "fugal_subnet" / "v6").mkdir(parents=True)
    shutil.copy(ROOT / A.CONSTANTS, repo / A.CONSTANTS)
    return repo


def _menu(n=20):
    rows = [{"id": "anthropic/claude-fable-5.2@medium", "out_mean": 420_000, "source": "pilot"},
            {"id": "anthropic/claude-opus-5.5@high", "out_mean": 268_000, "source": "listing"}]
    rows += [{"id": f"lab/m{i:02d}@low", "out_mean": 100_000 + i, "source": "listing"}
             for i in range(n - 2)]
    return rows


def _pilot(tmp_path, *, mode="live", n=20, **const) -> Path:
    labels = {"format": S.PILOT_FORMAT,
              "labels": sorted([["q1", "anthropic/claude-fable-5.2@medium", 10_000, 900],
                                ["q1", "lab/m00@low", 0, 12],
                                ["q2", "anthropic/claude-fable-5.2@medium", 0, 800],
                                ["q2", "lab/m00@low", 10_000, 11]])}
    raw = json.dumps(labels, sort_keys=True, separators=(",", ":")).encode()
    lp = tmp_path / "p.json.seed_labels.json"
    lp.write_bytes(raw)
    c = {"L_NUM": 335, "L_DEN": 100, "W_TOKENS": 1024, "EXTRA_INPUTS": 0, "POOLING": "mean",
         "N0": 194, "N_MIN": 145} | const
    res = {"format": "fugal-v6-pilot-1", "mode": mode,
           "approval_ref": "owner, 2026-12-27" if mode == "live" else None,
           "constants": c, "seed_menu": _menu(n), "seed_menu_warnings": [],
           "seed_labels": {"path": str(lp), "sha256": hashlib.sha256(raw).hexdigest()}}
    p = tmp_path / "p.json"
    p.write_text(json.dumps(res))
    return p


def _apply(*a, **k):
    out = io.StringIO()
    got = A.apply(*a, out=out, **k)
    return got, out.getvalue()


def test_writes_the_block_the_seed_menu_and_the_labels(tmp_path):
    repo, pilot = _repo(tmp_path), _pilot(tmp_path)
    got, text = _apply(pilot, repo=repo)
    assert got["written"] and "+N0 = 194" in text and "+N_MIN = 145" in text and "+L_NUM = 335" in text
    src = (repo / A.CONSTANTS).read_text()
    block = re.search(r"pilot-set: BEGIN[^\n]*\n(.*?)# --- pilot-set: END", src, re.S).group(1)
    sha = json.loads(pilot.read_text())["seed_labels"]["sha256"]
    assert block == ("L_NUM = 335\nL_DEN = 100\nW_TOKENS = 1024\nEXTRA_INPUTS = 0\n"
                     'POOLING = "mean"\nN0 = 194\nN_MIN = 145\n'
                     f'PILOT_LABELS_SHA256 = "{sha}"\n')
    mod = A.load_constants_from(repo / A.CONSTANTS)
    assert (mod.N0, mod.N_MIN, mod.PILOT_LABELS_SHA256, mod.INPUT_SPEC) == \
        (194, 145, sha, "v6:W=1024:pool=mean:extra=0")
    # everything outside the block is unchanged
    old = (ROOT / A.CONSTANTS).read_text()
    strip = re.compile(r"(pilot-set: BEGIN[^\n]*\n).*?(# --- pilot-set: END)", re.S)
    assert strip.sub(r"\1\2", src) == strip.sub(r"\1\2", old)
    menu = json.loads((repo / A.SEED_MENU).read_text())
    assert set(menu) == {"entries"} and len(menu["entries"]) == 20
    assert all(set(e) == {"id", "out_mean"} for e in menu["entries"])
    assert [e["id"] for e in menu["entries"]] == sorted(e["id"] for e in menu["entries"])
    labels = (repo / A.PILOT_LABELS).read_bytes()
    assert hashlib.sha256(labels).hexdigest() == sha
    assert S.parse_pilot_labels(labels, sha256=sha)
    # a second run changes nothing
    again, text2 = _apply(pilot, repo=repo)
    assert not again["changed"] and "nothing to change" in text2


def test_a_mock_pilot_is_refused_unless_test(tmp_path):
    repo, pilot = _repo(tmp_path), _pilot(tmp_path, mode="mock")
    before = (repo / A.CONSTANTS).read_text()
    with pytest.raises(SystemExit, match="MOCK"):
        _apply(pilot, repo=repo)
    assert (repo / A.CONSTANTS).read_text() == before and not (repo / A.SEED_MENU).exists()
    got, text = _apply(pilot, repo=repo, test=True)
    assert got["written"] and "MOCK numbers" in text


def test_dry_run_writes_nothing(tmp_path):
    repo, pilot = _repo(tmp_path), _pilot(tmp_path)
    before = (repo / A.CONSTANTS).read_text()
    got, text = _apply(pilot, repo=repo, dry_run=True)
    assert got["changed"] and not got["written"] and "+N_MIN = 145" in text
    assert (repo / A.CONSTANTS).read_text() == before
    assert not (repo / A.SEED_MENU).exists() and not (repo / A.PILOT_LABELS).exists()


@pytest.mark.parametrize("const,why", [
    ({"N_MIN": 146}, "do not import"),                  # not floor(0.75 N0)
    ({"W_TOKENS": 3000}, "do not import"),              # not a window the pilot compares
    ({"POOLING": "max"}, "do not import"),
    ({"N0": 1.5}, "integer"),
])
def test_values_the_constants_refuse_are_refused_before_writing(tmp_path, const, why):
    repo, pilot = _repo(tmp_path), _pilot(tmp_path, **const)
    before = (repo / A.CONSTANTS).read_text()
    with pytest.raises(SystemExit, match=why):
        _apply(pilot, repo=repo)
    assert (repo / A.CONSTANTS).read_text() == before


def test_seed_menu_size_and_labels_hash_are_checked(tmp_path):
    repo = _repo(tmp_path)
    with pytest.raises(SystemExit, match="18-22"):
        _apply(_pilot(tmp_path, n=10), repo=repo)
    assert _apply(_pilot(tmp_path, mode="mock", n=10), repo=repo, test=True)[0]["written"]
    with pytest.raises(SystemExit, match="at most 22"):
        _apply(_pilot(tmp_path, n=23), repo=repo, test=True)
    pilot = _pilot(tmp_path)
    Path(json.loads(pilot.read_text())["seed_labels"]["path"]).write_bytes(b"{}")
    with pytest.raises(SystemExit, match="hashes to"):
        _apply(pilot, repo=repo)


def test_a_labelled_entry_missing_from_the_menu_is_warned(tmp_path):
    repo = _repo(tmp_path)
    pilot = _pilot(tmp_path)
    res = json.loads(pilot.read_text())
    res["seed_menu"] = [r for r in res["seed_menu"] if r["id"] != "lab/m00@low"] + \
        [{"id": "lab/extra@low", "out_mean": 1}]
    pilot.write_text(json.dumps(res))
    got, text = _apply(pilot, repo=repo)
    assert any("lab/m00@low" in w for w in got["warnings"]) and "WARNING" in text


def test_a_live_output_needs_its_approval_reference(tmp_path):
    repo, pilot = _repo(tmp_path), _pilot(tmp_path)
    res = json.loads(pilot.read_text())
    res["approval_ref"] = None
    pilot.write_text(json.dumps(res))
    with pytest.raises(SystemExit, match="approval"):
        _apply(pilot, repo=repo)
