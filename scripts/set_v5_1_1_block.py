"""Set finney's protocol v5.1.1 block (v0.11.1) everywhere it is written, and
nowhere else.

    uv run python scripts/set_v5_1_1_block.py 9660240     # set it
    uv run python scripts/set_v5_1_1_block.py --check     # show where it is

The block is written in exactly these places:

- fugal_subnet/config.py: `FINNEY_V5_1_1_BLOCK` (what validators AND the miner's
  TD read: the TD runs the image built from this source, so the block must be
  set BEFORE the image is built; a new block after the build means a new image
  and a new freeze);
- the release notes and guides in DOCS: before the first set they say
  `TBD-v511-block` and `TBD-v511-epoch` where the block and its epoch go.

The block must be an epoch boundary at finney's 360-block tempo and after the
compiled v5 and v5 commit-fix blocks, and at or after the v5.1 block (v0.12.0
sets both to the same block: one switch).
Run the safety check afterwards.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "fugal_subnet" / "config.py"
DOCS = (
    ROOT / "CHANGELOG.md",
    ROOT / "docs" / "MINER_GUIDE.md",
    ROOT / "docs" / "VALIDATOR_GUIDE.md",
    ROOT / "docs" / "HOW_IT_WORKS.md",
)
FINNEY_BLOCKS_PER_EPOCH = 360
EARLIER = ("FINNEY_V5_ACTIVATION_BLOCK", "FINNEY_V5_COMMIT_FIX_BLOCK", "FINNEY_V5_1_BLOCK")
BLOCK_MARK, EPOCH_MARK = "TBD-v511-block", "TBD-v511-epoch"
_CONFIG_LINE = re.compile(r"^FINNEY_V5_1_1_BLOCK: int \| None = (None|\d+)$", re.M)


def _compiled(name: str, text: str) -> int | None:
    m = re.search(rf"^{name}(?:: [^=]+)? = (None|\d+)$", text, re.M)
    if not m or m.group(1) == "None":
        return None
    return int(m.group(1))


def check() -> int:
    text = CONFIG.read_text(encoding="utf-8")
    block = _compiled("FINNEY_V5_1_1_BLOCK", text)
    print(f"config.py               FINNEY_V5_1_1_BLOCK = {block}")
    for path in DOCS:
        doc = path.read_text(encoding="utf-8")
        marks = f"{BLOCK_MARK} x{doc.count(BLOCK_MARK)}, {EPOCH_MARK} x{doc.count(EPOCH_MARK)}"
        if block is not None:
            marks += f", {block:,} x{doc.count(f'{block:,}')}"
        print(f"{path.relative_to(ROOT)!s:<24}{marks}")
    if block is not None:
        print(f"epoch e{block // FINNEY_BLOCKS_PER_EPOCH:08d}; boundary: "
              f"{block % FINNEY_BLOCKS_PER_EPOCH == 0}")
    return 0


def set_block(new: int) -> None:
    text = CONFIG.read_text(encoding="utf-8")
    if new <= 0 or new % FINNEY_BLOCKS_PER_EPOCH:
        raise SystemExit(f"{new} is not an epoch boundary (a multiple of {FINNEY_BLOCKS_PER_EPOCH})")
    for name in EARLIER:
        earlier = _compiled(name, text)
        # v0.12.0 ships v5.1 and v5.1.1 as ONE switch: v5.1.1 may equal the v5.1 block.
        same_ok = name == "FINNEY_V5_1_BLOCK"
        if earlier is not None and (new < earlier if same_ok else new <= earlier):
            raise SystemExit(f"{new} is not {'at or ' if same_ok else ''}after {name}={earlier}")
    if _compiled("FINNEY_V5_1_BLOCK", text) is None:
        raise SystemExit("set the v5.1 block first (scripts/set_v5_1_block.py): v5.1.1 "
                         "applies only on top of v5.1")
    if not _CONFIG_LINE.search(text):
        raise SystemExit("config.py has no `FINNEY_V5_1_1_BLOCK: int | None = ...` line")
    old = _compiled("FINNEY_V5_1_1_BLOCK", text)
    CONFIG.write_text(_CONFIG_LINE.sub(f"FINNEY_V5_1_1_BLOCK: int | None = {new}", text),
                      encoding="utf-8")
    print(f"config.py: {old} -> {new}")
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
          "image (the TD reads this block from the image).")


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
