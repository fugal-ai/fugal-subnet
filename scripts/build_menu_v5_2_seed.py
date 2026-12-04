#!/usr/bin/env python3
"""Build the v5.2 menu seed (data/menu_v5_2_seed.json), the menu of the first
v5.2 epoch (menu_state.reseed_state).

    python scripts/build_menu_v5_2_seed.py build --menus REVEALS_DIR \\
        --listing data/observations/openrouter_endpoints_2026-12-04.json [--epoch R] [--check]

writes the reviewed copy, data/menu_v5_2_seed.json, and the copy the package
ships, fugal_subnet/routing_data/menu_v5_2_seed.json (`--check` compares
instead of writing). Nothing here touches the network; the same inputs give
the same bytes.

INPUTS
- The entry ids: SEED_IDS below (or `--ids FILE`, one id a line). Re-running
  with a new list is the whole of freezing it.
- `--menus DIR`: the newest published menus, as public root reveals
  (`<netuid>/<epoch id>/reveal.json`, saved under any name ending in .json;
  their `menu_next` is read) or as menu documents.
- `--listing FILE`: a saved OpenRouter listing (format
  openrouter-endpoints-snapshot-v1, as scripts/build_menu_v4_seed.py's), made
  with `snapshot`:

    for m in $(cat models.txt); do
      curl -A listing-snapshot/1.0 -o "pages/${m/\\//__}.json" \\
        "https://openrouter.ai/api/v1/models/$m/endpoints"; done
    python scripts/build_menu_v5_2_seed.py snapshot pages --models models.txt \\
        --fetched-utc 2026-12-04T17:07:10Z --out data/observations/openrouter_endpoints_<date>.json

RULES
- Each id is copied from its newest published menu on which it is a full
  entry: request (model, reasoning, pinned hosts, quantization), revision,
  answer limit, token means and their pair count, pick-cost table. An id
  that is on no published menu as a full entry is refused, and the builder
  says so (it may come back by proposal after the switch).
- Price: the model's price by RouterArena's rule (fugal_subnet.ra_pricing)
  on the saved listing. A model the listing has no price for is refused.
- Seed fields: proposer "" (a seed entry), measured_rate one half, no
  exploration pairs (the window restarts at R), joined_epoch = scored_from = 0
  (reseed_state sets both to R), epoch 0, serial 0, nothing provisional.
- `retired`: the newest menu's records, less the seeded ids. An entry the
  newest menu holds and the seed does not leaves with no record, so it may be
  proposed back at once.
- The proposers' coldkey cooldowns are NOT carried: they are addresses, and
  the seed ships in the public package. `--epoch R` reports how many of the
  newest menu's would still refuse a join after R (none, at a switch more
  than PROPOSAL_COOLDOWN_EPOCHS after the last failed gate).
- Lists: the lab and host list and the device list the newest menu names.
  The seed must pass menu_state.check_caps and check_rules under that list
  (the signed list the release ships), or nothing is written.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fugal_subnet import menu_publish as mp  # noqa: E402
from fugal_subnet import menu_rules as mr  # noqa: E402
from fugal_subnet import menu_state as ms  # noqa: E402
from fugal_subnet import ra_pricing  # noqa: E402

OUT_DATA = ROOT / "data" / "menu_v5_2_seed.json"
OUT_PACKAGE = ROOT / "fugal_subnet" / "routing_data" / "menu_v5_2_seed.json"
LISTING_FORMAT = "openrouter-endpoints-snapshot-v1"
LISTING_SOURCE = "https://openrouter.ai/api/v1/models/{model}/endpoints"
DEFAULT_LISTING = ROOT / "data" / "observations" / "openrouter_endpoints_2026-12-04.json"

# The seed's entry ids (DRAFT, 2026-12-04; frozen at the go-live checklist).
SEED_IDS = (
    "openai/gpt-6-luna@low",
    "openai/gpt-6-luna@high",
    "openai/gpt-oss-120b@low",
    "deepseek/deepseek-v4-flash@low",
    "deepseek/deepseek-v4-flash@medium",
    "meta/muse-ember@low",
    "meta/muse-ember@high",
    "xiaomi/mimo-v2.6-pro",
    "deepseek/deepseek-v4.1-flash-1017@low",
    "deepseek/deepseek-v4.1-flash-1017@max",
    "openai/gpt-6.1-terra@low",
    "google/gemini-3.8-flash@low",
    "openai/gpt-6.1-sol@low",
    "openai/gpt-6.1-sol@medium",
    "openai/gpt-6.1-sol@high",
    "openai/gpt-6.2-sol@low",
    "openai/gpt-6.2-sol@medium",
    "google/gemini-4-argon@low",
    "qwen/qwen4-max@low",
    "anthropic/claude-sonnet-5.5@high",
    "anthropic/claude-opus-5.5@high",
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- snapshot: saved listing pages -> one file ------------------------------------------


def snapshot(pages_dir: str, models: list[str], fetched_utc: str) -> str:
    """The listing file's text: every saved page, as served, with its sha256
    (the format of scripts/build_menu_v4_seed.py's `snapshot`)."""
    rows = []
    for model in sorted(set(models)):
        path = os.path.join(pages_dir, model.replace("/", "__") + ".json")
        raw = open(path, "rb").read()
        text = raw.decode("utf-8")
        if json.loads(text)["data"]["id"] != model:
            raise SystemExit(f"{path} is not the page of {model}")
        rows.append(json.dumps({"model": model, "sha256": _sha256(raw), "raw": text},
                               sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    head = {"format": LISTING_FORMAT, "source": LISTING_SOURCE, "fetched_utc": fetched_utc}
    out = ["{"]
    for k in sorted(head):
        out.append(f"{json.dumps(k)}:{json.dumps(head[k])},")
    out += ['"pages":[', ",\n".join(rows), "]", "}"]
    return "\n".join(out) + "\n"


def read_listing(path: str) -> dict[str, bytes]:
    """{model: its page's bytes} of a listing file, each checked against its sha256."""
    doc = json.load(open(path, encoding="utf-8"))
    if doc.get("format") != LISTING_FORMAT:
        raise SystemExit(f"{path} is not a {LISTING_FORMAT} file")
    out = {}
    for page in doc["pages"]:
        raw = page["raw"].encode("utf-8")
        if _sha256(raw) != page["sha256"] or page["model"] in out:
            raise SystemExit(f"{path}: the page of {page['model']} is altered or repeated")
        out[page["model"]] = raw
    return out


# --- the published menus ------------------------------------------------------------------


def read_menus(menus_dir: str) -> list[ms.MenuState]:
    """Every published menu under `menus_dir`, oldest first: a reveal's
    `menu_next`, or a menu document itself, each checked as canonical."""
    out = {}
    for path in sorted(glob.glob(os.path.join(menus_dir, "**", "*.json"), recursive=True)):
        try:
            doc = json.load(open(path, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        raw = None
        if isinstance(doc, dict) and isinstance(doc.get("menu_next"), str):
            raw = doc["menu_next"].encode("ascii")
        elif isinstance(doc, dict) and "entries" in doc:
            raw = open(path, "rb").read().strip()
        if raw is None:
            continue
        state = ms.from_json(raw)
        out[ms.menu_hash(state)] = state
    if not out:
        raise SystemExit(f"no published menu under {menus_dir}")
    return sorted(out.values(), key=lambda s: (s.epoch, s.serial))


def newest_entries(menus: list[ms.MenuState]) -> dict[str, tuple[int, ms.Entry]]:
    """{id: (menu epoch, entry)} of each id's newest published full entry."""
    out = {}
    for state in menus:
        for e in state.entries:
            if not e.provisional:
                out[e.id] = (state.epoch, e)
    return out


# --- build -------------------------------------------------------------------------------


def build(ids: list[str], menus: list[ms.MenuState], pages: dict[str, bytes], *,
          epoch: int | None = None, lists: mp.ListBook | None = None
          ) -> tuple[ms.MenuState, list[str], list[str]]:
    """(the seed, the ids refused with why, notes). Raises SystemExit when
    the seed would not pass the caps or the rules."""
    found = newest_entries(menus)
    newest = menus[-1]
    entries, refused, notes = [], [], []
    for eid in ids:
        if eid not in found:
            refused.append(f"{eid}: on no published menu as a full entry")
            continue
        at, e = found[eid]
        page = pages.get(e.model)
        price = None
        if page is not None:
            price = ra_pricing.rule_price(e.model, ra_pricing.endpoints_of_page(page, e.model))
        if price is None:
            refused.append(f"{eid}: the listing has no standard-tier price for {e.model}")
            continue
        entries.append(ms.Entry(
            id=e.id, rev=e.rev, model=e.model, reasoning=e.reasoning, max_tokens=e.max_tokens,
            provider_order=e.provider_order, quantization=e.quantization,
            price_in=price.price_in, price_out=price.price_out, mean_in=e.mean_in,
            mean_out=e.mean_out, token_pairs=e.token_pairs, joined_epoch=0, scored_from=0,
            measured_rate=ms.measured_rate(0, 0), proposer="", explore_pairs=0, pick=e.pick))
        notes.append(f"{eid}: from the menu of e{at}, {price.basis}"
                     + (f" ({price.provider})" if price.provider else f" of {price.hosts}")
                     + f", {price.price_in}/{price.price_out} pico per token"
                     + f" (was {e.price_in}/{e.price_out})")
    seeded = {e.id for e in entries}
    retired = tuple(r for r in newest.retired if r.id not in seeded)
    if epoch is not None:
        running = [c for c in newest.coldkey_cooldowns if c.until > int(epoch) + 1]
        notes.append(f"coldkey cooldowns of the newest menu (e{newest.epoch}) not carried: "
                     f"{len(newest.coldkey_cooldowns)}, of which {len(running)} would still "
                     f"refuse a join after e{epoch}")
    seed = ms.MenuState(epoch=0, serial=0, entries=tuple(sorted(entries, key=lambda e: e.id)),
                        retired=retired, labs=newest.labs, devices=newest.devices)
    ms.validate(seed)
    why = ms.check_caps(seed, ms.READER_PARAMS)
    if why is not None:
        raise SystemExit(f"the seed fails the compiled caps: {why}")
    lists = lists if lists is not None else mp.ListBook(None)
    allow = lists.get(mr.KIND_MENU_ALLOWLIST, seed.labs)
    if allow is None:
        raise SystemExit(f"the signed lab and host list serial {seed.labs.serial} "
                         f"({seed.labs.sha256[:16]}) the newest menu names is not shipped")
    refusal = ms.check_rules(seed, allow)
    if refusal is not None:
        raise SystemExit(f"the seed fails the compiled rules: {refusal}")
    return seed, refused, notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--menus", required=True)
    b.add_argument("--listing", default=str(DEFAULT_LISTING))
    b.add_argument("--ids", default=None, help="one entry id a line (default: SEED_IDS)")
    b.add_argument("--epoch", type=int, default=None, help="the first v5.2 epoch R, if known")
    b.add_argument("--check", action="store_true", help="compare with both copies; write nothing")
    sn = sub.add_parser("snapshot")
    sn.add_argument("pages_dir")
    sn.add_argument("--models", required=True, help="one model a line")
    sn.add_argument("--fetched-utc", required=True)
    sn.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "snapshot":
        models = [m.strip() for m in open(args.models, encoding="utf-8") if m.strip()]
        Path(args.out).write_text(snapshot(args.pages_dir, models, args.fetched_utc),
                                  encoding="utf-8")
        return 0

    ids = (list(SEED_IDS) if args.ids is None else
           [x.strip() for x in open(args.ids, encoding="utf-8") if x.strip()])
    seed, refused, notes = build(ids, read_menus(args.menus), read_listing(args.listing),
                                 epoch=args.epoch)
    raw = ms.canonical_json(seed)
    for line in notes:
        print(line)
    for line in refused:
        print(f"REFUSED {line}")
    print(f"seed: {len(seed.entries)} entries, {len(seed.retired)} retired records, "
          f"{len(raw)} bytes, sha256 {_sha256(raw)}")
    if args.check:
        bad = [str(p) for p in (OUT_DATA, OUT_PACKAGE) if not p.exists() or p.read_bytes() != raw]
        if bad:
            print(f"differs from {', '.join(bad)}")
            return 1
        return 0
    for path in (OUT_DATA, OUT_PACKAGE):
        path.write_bytes(raw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
