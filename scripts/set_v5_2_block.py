"""Set finney's protocol v5.2 block (v0.13.0) everywhere it is written, and
nowhere else.

    uv run python scripts/set_v5_2_block.py 9680040     # set it
    uv run python scripts/set_v5_2_block.py --check     # show where it is, check they agree

The block is written in exactly these places:

- fugal_subnet/config.py: `FINNEY_V5_2_BLOCK` (what validators read);
- deploy/dstack/docker-compose.yaml: `FUGAL_V5_2_BLOCK` (what the miner's
  compose carries: the TD runs the v5.2 pool version and the re-seeded
  starting menu from this block, and check_safety_invariants requires the two
  to be equal, MINER_COMPOSE_BLOCKS). The line is added under
  FUGAL_V5_1_1_BLOCK the first time;
- the release notes and guides in DOCS: before the first set they say
  `TBD-v52-block` and `TBD-v52-epoch` where the block and its epoch go.

The block must be an epoch boundary at finney's 360-block tempo and after the
compiled v5, v5 commit-fix, v5.1 and v5.1.1 blocks; it is refused while no
v5.1.1 block is set (v5.2 applies only on top of it). The frozen app-compose
files are NOT written here: they come from `dstack-cloud prepare` on the live
compose after the image is built, so a new block after the build means a new
image and a new freeze. Run the safety check afterwards.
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
# menu_state.MENU_REFRESH_EPOCHS (a test holds them equal; this script reads no package).
MENU_REFRESH_EPOCHS = 20
EARLIER = ("FINNEY_V5_ACTIVATION_BLOCK", "FINNEY_V5_COMMIT_FIX_BLOCK", "FINNEY_V5_1_BLOCK",
           "FINNEY_V5_1_1_BLOCK")
BLOCK_MARK, EPOCH_MARK = "TBD-v52-block", "TBD-v52-epoch"
_CONFIG_LINE = re.compile(r"^FINNEY_V5_2_BLOCK: int \| None = (None|\d+)$", re.M)
_COMPOSE_LINE = re.compile(r"^(\s*- FUGAL_V5_2_BLOCK=)(\d+)$", re.M)
_COMPOSE_V511 = re.compile(r"^(\s*)- FUGAL_V5_1_1_BLOCK=\d+$", re.M)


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
    block = _compiled("FINNEY_V5_2_BLOCK", text)
    compose = _compose_block(COMPOSE.read_text(encoding="utf-8"))
    print(f"config.py               FINNEY_V5_2_BLOCK = {block}")
    print(f"docker-compose.yaml     FUGAL_V5_2_BLOCK  = {compose}")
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
    first = new // FINNEY_BLOCKS_PER_EPOCH
    if (first + 1) % MENU_REFRESH_EPOCHS == 0:
        raise SystemExit(
            f"{new} makes v5.2's first epoch R = {first}, and R + 1 = {first + 1} is a menu "
            f"refresh epoch (a multiple of {MENU_REFRESH_EPOCHS}): the step writing the menu "
            "of R + 1 reads no epoch summary from before R, so that refresh would drop every "
            "seed entry's pick table at once. Choose a block one epoch earlier or later.")
    for name in EARLIER:
        earlier = _compiled(name, text)
        if earlier is not None and new <= earlier:
            raise SystemExit(f"{new} is not after {name}={earlier}")
    if _compiled("FINNEY_V5_1_1_BLOCK", text) is None:
        raise SystemExit("set the v5.1.1 block first (scripts/set_v5_1_1_block.py): v5.2 "
                         "applies only on top of v5.1.1")
    if not _CONFIG_LINE.search(text):
        raise SystemExit("config.py has no `FINNEY_V5_2_BLOCK: int | None = ...` line")
    compose_text = COMPOSE.read_text(encoding="utf-8")
    if _COMPOSE_LINE.search(compose_text):
        compose_text = _COMPOSE_LINE.sub(lambda m: f"{m.group(1)}{new}", compose_text)
    else:
        m = _COMPOSE_V511.search(compose_text)
        if not m:
            raise SystemExit("deploy/dstack/docker-compose.yaml has no FUGAL_V5_1_1_BLOCK line "
                             "to put FUGAL_V5_2_BLOCK under")
        compose_text = (compose_text[:m.end()] + f"\n{m.group(1)}- FUGAL_V5_2_BLOCK={new}"
                        + compose_text[m.end():])
    old = _compiled("FINNEY_V5_2_BLOCK", text)
    CONFIG.write_text(_CONFIG_LINE.sub(f"FINNEY_V5_2_BLOCK: int | None = {new}", text),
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
    print("Next: uv run python scripts/check_safety_invariants.py --release-v5, then build the "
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
