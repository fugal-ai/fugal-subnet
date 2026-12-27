#!/usr/bin/env python3
"""Write a pilot's output into the release: one command, no hand edit.

    python scripts/v6/apply_pilot.py --pilot pilot-results.json            # writes, prints the diff
    python scripts/v6/apply_pilot.py --pilot pilot-results.json --dry-run  # prints the diff only

From the results JSON of `scripts/v6/pilot.py` (its `constants` block, `seed_menu` and
`seed_labels`) it writes three things, and nothing else:

1. `fugal_subnet/v6/constants.py`, only the lines between the `pilot-set` markers: L_NUM,
   L_DEN, W_TOKENS, EXTRA_INPUTS, POOLING, N0, N_MIN (D33) and PILOT_LABELS_SHA256;
2. `data/v6/menu_v6_seed.json`, the seed menu (D19): {"entries": [{id, out_mean}]}, sorted
   by id, out_mean in milli-tokens (menu.seed_state's format);
3. `data/v6/pilot_labels.json`, the day-1 B* seed: the pilot's seed-labels file byte for
   byte, whose sha256 is the PILOT_LABELS_SHA256 it pins.

It refuses a mock pilot's output unless --test (a mock run's numbers show the pipeline works,
not what v6 should use), a seed menu outside 18-22 entries unless --test, a seed-labels file
that does not hash to the sha256 the pilot recorded, and any value the constants module would
refuse at import. The new constants.py is imported from its own file before anything is
written. $0: no network, no model calls.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CONSTANTS = Path("fugal_subnet/v6/constants.py")
SEED_MENU = Path("data/v6/menu_v6_seed.json")
PILOT_LABELS = Path("data/v6/pilot_labels.json")
BLOCK_RE = re.compile(r"(# --- pilot-set: BEGIN[^\n]*\n)(.*?)(# --- pilot-set: END ---)", re.S)
MENU_MIN, MENU_MAX = 18, 22
INT_NAMES = ("L_NUM", "L_DEN", "W_TOKENS", "EXTRA_INPUTS", "N0", "N_MIN")
STR_NAMES = ("POOLING", "PILOT_LABELS_SHA256")


class Refused(SystemExit):
    pass


def _refuse(why: str):
    raise Refused(f"apply_pilot: refused: {why}")


def load_constants_from(path: Path):
    """The constants module from `path` (it imports only the standard library), running its
    import-time check. Compiled from the source text every time, never from a cached .pyc: a
    rewrite of the same size in the same second would otherwise load the old bytecode."""
    path = Path(path)
    spec = importlib.util.spec_from_loader("_v6_constants_candidate", loader=None)
    mod = importlib.util.module_from_spec(spec)
    mod.__file__ = str(path)
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), mod.__dict__)
    return mod


def block_values(res: dict, labels_sha: str) -> dict:
    """The pilot-set values from the results JSON, in PILOT_SET order."""
    c = res.get("constants")
    if not isinstance(c, dict):
        _refuse("the pilot output has no `constants` block (an older pilot.py?)")
    out = {}
    for k in INT_NAMES:
        v = c.get(k)
        if isinstance(v, bool) or not isinstance(v, int):
            _refuse(f"{k} must be an integer, got {v!r}")
        out[k] = v
    if not isinstance(c.get("POOLING"), str):
        _refuse(f"POOLING must be a string, got {c.get('POOLING')!r}")
    out["POOLING"] = c["POOLING"]
    out["PILOT_LABELS_SHA256"] = labels_sha
    return out


def render_block(names, values: dict) -> str:
    lines = []
    for k in names:
        v = values[k]
        lines.append(f"{k} = {json.dumps(v)}" if isinstance(v, str) else f"{k} = {int(v)}")
    return "\n".join(lines) + "\n"


def new_constants_text(src: str, values: dict, names) -> str:
    m = BLOCK_RE.search(src)
    if not m:
        _refuse(f"{CONSTANTS}: the pilot-set markers are missing")
    have = [ln.split("=", 1)[0].strip() for ln in m.group(2).splitlines() if ln.strip()]
    if have != list(names):
        _refuse(f"{CONSTANTS}: the pilot-set block holds {have}, expected {list(names)}")
    return src[:m.start(2)] + render_block(names, values) + src[m.end(2):]


def seed_menu_doc(res: dict, *, test: bool) -> bytes:
    from fugal_subnet.v6 import menu as M6
    rows = res.get("seed_menu")
    if not isinstance(rows, list) or not rows:
        _refuse("the pilot output has no seed menu")
    entries = []
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("id"), str):
            _refuse(f"a seed menu row is {{id, out_mean, ...}}, got {r!r}")
        try:
            M6.split_id(r["id"])
        except ValueError as e:
            _refuse(f"seed entry {r['id']!r}: {e}")
        om = r.get("out_mean")
        if isinstance(om, bool) or not isinstance(om, int) or om <= 0:
            _refuse(f"seed entry {r['id']}: out_mean is a positive integer (milli-tokens), got {om!r}")
        entries.append({"id": r["id"], "out_mean": om})
    ids = [e["id"] for e in entries]
    if len(set(ids)) != len(ids):
        _refuse("an entry appears twice in the seed menu")
    if len(entries) > MENU_MAX:
        _refuse(f"the seed menu holds {len(entries)} entries; at most {MENU_MAX}")
    if len(entries) < MENU_MIN and not test:
        _refuse(f"the seed menu holds {len(entries)} entries; the release wants "
                f"{MENU_MIN}-{MENU_MAX} (rerun the pilot's analysis with --listing)")
    entries.sort(key=lambda e: e["id"])
    return (json.dumps({"entries": entries}, indent=1, sort_keys=True) + "\n").encode("ascii")


def seed_labels_bytes(res: dict, pilot_path: Path, override: str | None
                      ) -> tuple[bytes, str, list[str]]:
    from fugal_subnet.v6 import seat as S
    rec = res.get("seed_labels")
    if not isinstance(rec, dict) or not isinstance(rec.get("sha256"), str):
        _refuse("the pilot output records no seed labels (run pilot.py with --seed-labels-out)")
    path = Path(override or rec.get("path") or "")
    if not path.is_absolute() and not path.exists():
        path = pilot_path.parent / path
    if not path.is_file():
        _refuse(f"the seed labels file {path} is not there")
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != rec["sha256"]:
        _refuse(f"{path} hashes to {sha[:16]}..., the pilot recorded {rec['sha256'][:16]}...")
    labels = S.parse_pilot_labels(raw, sha256=sha)
    labelled = sorted({e for _q, e in labels})
    return raw, sha, labelled


def diff(path: Path, old: str, new: str) -> str:
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                        f"a/{path}", f"b/{path}"))


def apply(pilot: str, *, repo: str | Path = ROOT, seed_labels: str | None = None,
          test: bool = False, dry_run: bool = False, out=sys.stdout) -> dict:
    repo = Path(repo)
    pilot_path = Path(pilot)
    res = json.loads(pilot_path.read_text())
    mode = res.get("mode")
    if mode not in ("mock", "live"):
        _refuse(f"not a pilot output (mode {mode!r})")
    if mode == "mock" and not test:
        _refuse("this is a MOCK pilot's output (simulated answers); only --test applies it")
    if mode == "live" and not res.get("approval_ref"):
        _refuse("a live pilot output without its approval reference")
    raw_labels, sha, labelled = seed_labels_bytes(res, pilot_path, seed_labels)
    menu_bytes = seed_menu_doc(res, test=test)
    menu_ids = {e["id"] for e in json.loads(menu_bytes)["entries"]}
    missing = [e for e in labelled if e not in menu_ids]
    warnings = list(res.get("seed_menu_warnings") or [])
    if missing:
        warnings.append(f"pilot-labelled entries not on the seed menu (their labels cannot seed "
                        f"B*): {missing}")

    cpath = repo / CONSTANTS
    old_src = cpath.read_text()
    current = load_constants_from(cpath)
    names = tuple(current.PILOT_SET)
    values = block_values(res, sha)
    if set(values) != set(names):
        _refuse(f"the pilot sets {sorted(values)}, constants.py's PILOT_SET is {sorted(names)}")
    new_src = new_constants_text(old_src, values, names)

    # the new constants must import (their own checks: choices, N_MIN = floor(0.75 N0), ...)
    with tempfile.TemporaryDirectory() as tmp:
        probe = Path(tmp) / "constants_candidate.py"
        probe.write_text(new_src)
        try:
            load_constants_from(probe)
        except ValueError as e:
            _refuse(f"the new constants do not import: {e}")

    changes = []
    d = diff(CONSTANTS, old_src, new_src)
    if d:
        changes.append(d)
    for rel, data in ((SEED_MENU, menu_bytes), (PILOT_LABELS, raw_labels)):
        p = repo / rel
        old = p.read_bytes() if p.exists() else None
        if old != data:
            if rel == SEED_MENU:
                changes.append(diff(rel, (old or b"").decode("utf-8", "replace"), data.decode("ascii")))
            else:
                changes.append(f"--- a/{rel}\n+++ b/{rel}\n"
                               f"  {'new file' if old is None else 'replaced'}: {len(data)} bytes, "
                               f"sha256 {hashlib.sha256(data).hexdigest()}\n")
    print("".join(changes) if changes else "apply_pilot: nothing to change (already applied)",
          file=out)
    for w in warnings:
        print(f"apply_pilot: WARNING: {w}", file=out)
    if not dry_run and changes:
        cpath.write_text(new_src)
        for rel, data in ((SEED_MENU, menu_bytes), (PILOT_LABELS, raw_labels)):
            (repo / rel).parent.mkdir(parents=True, exist_ok=True)
            (repo / rel).write_bytes(data)
    summary = {"mode": mode, "written": bool(changes) and not dry_run, "changed": bool(changes),
               "constants": values, "seed_menu_entries": len(menu_ids),
               "pilot_labels_sha256": sha, "warnings": warnings}
    print(json.dumps(summary, indent=2, sort_keys=True), file=out)
    if mode == "mock":
        print("apply_pilot: --test: these are MOCK numbers; never ship them", file=out)
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pilot", required=True, help="pilot.py's results JSON (--out)")
    p.add_argument("--seed-labels", help="the seed labels file (default: the path the pilot recorded)")
    p.add_argument("--repo", default=str(ROOT), help="the fugal-subnet tree to write into")
    p.add_argument("--test", action="store_true",
                   help="allow a mock pilot's output and a short seed menu (rehearsals only)")
    p.add_argument("--dry-run", action="store_true", help="print the diff; write nothing")
    args = p.parse_args(argv)
    apply(args.pilot, repo=args.repo, seed_labels=args.seed_labels, test=args.test,
          dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
