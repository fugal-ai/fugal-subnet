"""Set finney's protocol v6 activation block everywhere it is written, and nowhere else
(scripts/set_v5_5_block.py's procedure for v6).

    uv run python scripts/set_v6_activation_block.py 9800000     # set it
    uv run python scripts/set_v6_activation_block.py --check     # show where it is

The block is written in exactly these places:

- fugal_subnet/config.py: `FINNEY_V6_ACTIVATION_BLOCK` (what validators read);
- deploy/dstack/docker-compose.yaml: `FUGAL_V6_ACTIVATION_BLOCK` (what the miner's
  compose carries; check_safety_invariants requires the two to be equal,
  MINER_COMPOSE_BLOCKS). The line is added under FUGAL_V5_5_BLOCK the first time;
- the release notes and guides in DOCS: before the first set they say
  `TBD-v6-block` and `TBD-v6-epoch` where the block and its epoch go.

The block must be an epoch boundary at finney's 360-block tempo and after the compiled
v5 to v5.5 blocks; it is refused while no v5.5 block is set, while no batch signer is
pinned (v6 constants.BATCH_SIGNERS: no question batch verifies without one), and while the
release ships no seed menu (data/v6/menu_v6_seed.json, D19). The frozen app-compose files
are NOT written here: they come from `dstack-cloud prepare` on the live compose after the
image is built. Run the safety check afterwards.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "fugal_subnet" / "config.py"
COMPOSE = ROOT / "deploy" / "dstack" / "docker-compose.yaml"
DOCS = (
    ROOT / "CHANGELOG.md",
    ROOT / "docs" / "MINER_GUIDE.md",
    ROOT / "docs" / "VALIDATOR_GUIDE.md",
    ROOT / "docs" / "HOW_IT_WORKS.md",
)
FINNEY_BLOCKS_PER_EPOCH = 360
EARLIER = ("FINNEY_V5_ACTIVATION_BLOCK", "FINNEY_V5_COMMIT_FIX_BLOCK", "FINNEY_V5_1_BLOCK",
           "FINNEY_V5_1_1_BLOCK", "FINNEY_V5_2_BLOCK", "FINNEY_V5_3_BLOCK", "FINNEY_V5_4_BLOCK",
           "FINNEY_V5_5_BLOCK")
BLOCK_MARK, EPOCH_MARK = "TBD-v6-block", "TBD-v6-epoch"
NAME, VARIABLE = "FINNEY_V6_ACTIVATION_BLOCK", "FUGAL_V6_ACTIVATION_BLOCK"
SEED_MENU = ROOT / "data" / "v6" / "menu_v6_seed.json"
_CONFIG_LINE = re.compile(r"^FINNEY_V6_ACTIVATION_BLOCK: int \| None = (None|\d+)$", re.M)
_COMPOSE_LINE = re.compile(r"^(\s*- FUGAL_V6_ACTIVATION_BLOCK=)(\d+)$", re.M)
_COMPOSE_V511 = re.compile(r"^(\s*)- FUGAL_V5_5_BLOCK=\d+$", re.M)


def _compiled(name: str, text: str) -> int | None:
    m = re.search(rf"^{name}(?:: [^=]+)? = (None|\d+)$", text, re.M)
    if not m or m.group(1) == "None":
        return None
    return int(m.group(1))


def _compose_block(text: str) -> int | None:
    m = _COMPOSE_LINE.search(text)
    return int(m.group(2)) if m else None


def check() -> int:
    text = CONFIG.read_text(encoding="utf-8")
    block = _compiled(NAME, text)
    compose = _compose_block(COMPOSE.read_text(encoding="utf-8"))
    print(f"config.py               {NAME} = {block}")
    print(f"docker-compose.yaml     {VARIABLE}  = {compose}")
    for path in DOCS:
        doc = path.read_text(encoding="utf-8")
        marks = f"{BLOCK_MARK} x{doc.count(BLOCK_MARK)}, {EPOCH_MARK} x{doc.count(EPOCH_MARK)}"
        if block is not None:
            marks += f", {block:,} x{doc.count(f'{block:,}')}"
        print(f"{path.relative_to(ROOT)!s:<24}{marks}")
    if block is not None:
        print(f"epoch e{block // FINNEY_BLOCKS_PER_EPOCH:08d}; boundary: "
              f"{block % FINNEY_BLOCKS_PER_EPOCH == 0}")
    if block != compose:
        print("DISAGREE: the compiled block and the finney compose differ")
        return 1
    return 0


def set_block(new: int) -> None:
    text = CONFIG.read_text(encoding="utf-8")
    if new <= 0 or new % FINNEY_BLOCKS_PER_EPOCH:
        raise SystemExit(f"{new} is not an epoch boundary (a multiple of {FINNEY_BLOCKS_PER_EPOCH})")
    for name in EARLIER:
        earlier = _compiled(name, text)
        if earlier is not None and new <= earlier:
            raise SystemExit(f"{new} is not after {name}={earlier}")
    if _compiled("FINNEY_V5_5_BLOCK", text) is None:
        raise SystemExit("no v5.5 block is compiled: v6 applies only after v5.5")
    sys.path.insert(0, str(ROOT))
    from fugal_subnet.v6 import constants as K
    if not K.BATCH_SIGNERS:
        raise SystemExit("no batch signer is pinned (v6 constants.BATCH_SIGNERS): no question "
                         "batch would verify, so every v6 epoch would be void")
    if not SEED_MENU.is_file():
        raise SystemExit(f"the release ships no seed menu ({SEED_MENU.relative_to(ROOT)}, D19)")
    if not _CONFIG_LINE.search(text):
        raise SystemExit(f"config.py has no `{NAME}: int | None = ...` line")
    compose_text = COMPOSE.read_text(encoding="utf-8")
    if _COMPOSE_LINE.search(compose_text):
        compose_text = _COMPOSE_LINE.sub(lambda m: f"{m.group(1)}{new}", compose_text)
    else:
        m = _COMPOSE_V511.search(compose_text)
        if not m:
            raise SystemExit("deploy/dstack/docker-compose.yaml has no FUGAL_V5_5_BLOCK line "
                             f"to put {VARIABLE} under")
        compose_text = (compose_text[:m.end()] + f"\n{m.group(1)}- {VARIABLE}={new}"
                        + compose_text[m.end():])
    old = _compiled(NAME, text)
    CONFIG.write_text(_CONFIG_LINE.sub(f"{NAME}: int | None = {new}", text),
                      encoding="utf-8")
    COMPOSE.write_text(compose_text, encoding="utf-8")
    print(f"config.py and docker-compose.yaml: {old} -> {new}")
    epoch = new // FINNEY_BLOCKS_PER_EPOCH
    for path in DOCS:
        doc = path.read_text(encoding="utf-8")
        n = doc.count(BLOCK_MARK) + doc.count(EPOCH_MARK)
        doc = doc.replace(BLOCK_MARK, f"{new:,}").replace(EPOCH_MARK, f"e{epoch:08d}")
        if old is not None and old != new:
            n += doc.count(f"{old:,}") + doc.count(f"e{old // FINNEY_BLOCKS_PER_EPOCH:08d}")
            doc = doc.replace(f"{old:,}", f"{new:,}").replace(
                f"e{old // FINNEY_BLOCKS_PER_EPOCH:08d}", f"e{epoch:08d}")
        path.write_text(doc, encoding="utf-8")
        print(f"{path.relative_to(ROOT)}: {n} replacement(s)")
    print("Next: uv run python scripts/check_safety_invariants.py --release, then build the "
          "image (the TD reads this block from its compose) and freeze it.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("block", nargs="?", type=int)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check or args.block is None:
        return check()
    set_block(args.block)
    return check()


if __name__ == "__main__":
    sys.exit(main())
