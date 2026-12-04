#!/usr/bin/env python3
"""Build the v5.2 menu seed (data/menu_v5_2_seed.json), the menu of the first
v5.2 epoch (menu_state.reseed_state).

    python scripts/build_menu_v5_2_seed.py build --menus REVEALS_DIR \\
        [--listing SNAPSHOT] [--new NEW_ENTRIES.json] [--epoch R] [--check] [--list DRAFT]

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

- `--new FILE` (default: data/menu_v5_2_new_entries.json when it exists):
  entries with no published history, a JSON list (format below), written by
  scripts/experiments/measure_new_entries.py from measured calls.

RULES
- Each id is copied from its newest published menu on which it is a full
  entry: request (model, reasoning, pinned hosts, quantization), revision,
  answer limit, token means and their pair count, pick-cost table. An id
  that is on no published menu as a full entry is refused, and the builder
  says so (it may come back by proposal after the switch), unless it is a
  new entry.
- A new entry is what a proposal for its request would be once its gates
  made it full (chain_proposals.new_entries, menu_state._made_full): revision
  1; the answer limit of its pinned hosts on the listing
  (menu_rules.answer_limit); priced by the rule, moved no further than the
  price step from its dearer pinned host's listed price (and at that listed
  price if the rule's is above the ceiling); the token means as measured,
  which must rest on at least TOKEN_MIN_PAIRS answered calls; no pick table,
  no exploration pairs. It must pass what the root's admission checks
  (chain_proposals._verdict): every pinned host listed with an answer limit,
  the listed price under the ceiling, a reasoning effort taken by every
  pinned host, and menu_rules.check_request under the signed list the seed
  names, with the listing's answer limits. Anything else is refused by
  name with the rule's code. Cooldowns are not read (the seed drops the
  seeded ids' records); a running one is reported.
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
- Lists: the lab and host list the release ships (verified; it may be newer
  than the one the newest menu names, never older: then the seed names the
  shipped one, which every node and TD of the release holds) and the device
  list the newest menu names. The seed must pass menu_state.check_caps and
  check_rules under that list, or nothing is written.
- `--list FILE`: a dry run under an unsigned draft list (parsed, not
  verified), e.g. before the owner signs the next serial. The seed names the
  draft and nothing is written.

NEW ENTRIES FILE: a JSON list of objects with exactly these keys (and an
optional "measured" object, provenance the builder does not read):
    {"id": "lab/model@low", "model": "lab/model", "reasoning": {"effort": "low"},
     "provider": {"order": ["host/fp8"], "allow_fallbacks": false},
     "quantization": "fp8", "mean_in": 401234, "mean_out": 912345, "token_pairs": 40}
`reasoning` is {"effort": E} or {"enabled": true} (null is refused by the
rules); `mean_in`/`mean_out` are the menu's units, milli-tokens a call (the
mean attested prompt and completion tokens of the answered calls x 1000,
rounded half up); `token_pairs` is how many answered calls they come from.
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fugal_subnet import chain_proposals as cp  # noqa: E402
from fugal_subnet import menu_publish as mp  # noqa: E402
from fugal_subnet import menu_rules as mr  # noqa: E402
from fugal_subnet import menu_state as ms  # noqa: E402
from fugal_subnet import ra_pricing  # noqa: E402

OUT_DATA = ROOT / "data" / "menu_v5_2_seed.json"
OUT_PACKAGE = ROOT / "fugal_subnet" / "routing_data" / "menu_v5_2_seed.json"
LISTING_FORMAT = "openrouter-endpoints-snapshot-v1"
LISTING_SOURCE = "https://openrouter.ai/api/v1/models/{model}/endpoints"
# The listing snapshot the seed is priced from (2026-12-04T18:50:54Z: the 27 models of the
# first snapshot and the new-entry candidates of scripts/experiments/measure_new_entries.py).
DEFAULT_LISTING = ROOT / "data" / "observations" / "openrouter_endpoints_2026-12-04T1850Z.json"
DEFAULT_NEW = ROOT / "data" / "menu_v5_2_new_entries.json"
NEW_KEYS = frozenset({"id", "model", "reasoning", "provider", "quantization", "mean_in",
                      "mean_out", "token_pairs"})
NEW_OPTIONAL = frozenset({"measured"})

# The seed's entry ids copied from published menus (DRAFT, 2026-12-04; frozen at the
# go-live checklist). Entries with no published history come from `--new`.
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
    "z-ai/glm-5.4@medium",
    "minimax/minimax-m4@medium",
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


def read_new(path: str) -> list:
    """The new entries file: a JSON list (each item is checked by `new_entry`)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, list):
        raise SystemExit(f"{path}: the new entries file is a JSON list")
    return doc


def _new_request(item) -> tuple[cp.ProposalDoc, dict]:
    """(the request as a proposal document, the measured fields) of one new
    entry item; ValueError naming what is malformed."""
    if not isinstance(item, dict):
        raise ValueError("a new entry is a JSON object")
    keys = set(item)
    if not NEW_KEYS <= keys or keys - NEW_KEYS - NEW_OPTIONAL:
        raise ValueError(f"a new entry has exactly the keys {sorted(NEW_KEYS)} "
                         f"(and maybe {sorted(NEW_OPTIONAL)}), not {sorted(keys)}")
    provider = item["provider"]
    if (not isinstance(provider, dict) or set(provider) != {"order", "allow_fallbacks"}
            or provider["allow_fallbacks"] is not False or not isinstance(provider["order"], list)
            or not provider["order"] or not all(isinstance(h, str) for h in provider["order"])):
        raise ValueError("`provider` is {order: [hosts], allow_fallbacks: false}")
    r = item["reasoning"]
    if r is not None and (not isinstance(r, dict) or len(r) != 1):
        raise ValueError("`reasoning` is one field ({effort: E} or {enabled: true}) or null")
    if not isinstance(item["model"], str) or not isinstance(item["quantization"], str):
        raise ValueError("`model` and `quantization` are strings")
    for k in ("mean_in", "mean_out", "token_pairs"):
        v = item[k]
        if type(v) is not int or not 0 < v <= ms.MAX_INT:
            raise ValueError(f"`{k}` is a positive integer, not {v!r}")
    doc = cp.ProposalDoc(proposer="", model=item["model"],
                         reasoning=None if r is None else next(iter(r.items())),
                         provider_order=tuple(provider["order"]),
                         quantization=item["quantization"])
    if item["id"] != doc.id:
        raise ValueError(f"id {item['id']!r} is not {doc.id!r}, the id of its model and reasoning")
    return doc, {k: item[k] for k in ("mean_in", "mean_out", "token_pairs")}


def new_entry(item, pages: dict[str, bytes], allow: mr.MenuAllowlist
              ) -> tuple[ms.Entry | None, str]:
    """(the seed entry of one new entry item, a note) or (None, why it is
    refused): the module docstring's RULES for a new entry."""
    try:
        doc, measured = _new_request(item)
    except ValueError as e:
        return None, f"malformed: {e}"
    page = pages.get(doc.model)
    if page is None:
        return None, f"not_listed: the listing has no page for {doc.model}"
    try:
        listing = cp.listing_from_page(doc.model, page, doc.provider_order)
    except ValueError as e:
        return None, f"not_listed: {e}"
    try:
        listed_in, listed_out, max_tokens = cp.priced(doc, listing)
    except ValueError as e:
        return None, f"not_listed: {e} (every pinned host must be listed with an answer limit)"
    refusal = mr.check_price(listed_in, listed_out)
    if refusal is not None:
        return None, f"{refusal.code}: listed {refusal.detail}"
    if (doc.reasoning is not None and doc.reasoning[0] == "effort"
            and not all(h.efforts for h in listing if h.host in doc.provider_order)):
        return None, ("effort_unsupported: a pinned host does not list reasoning_effort "
                      f"({[h.host for h in listing if not h.efforts]})")
    refusal = mr.check_request(doc.request_dict(max_tokens), allow,
                               host_limits={h.host: h.limit for h in listing})
    if refusal is not None:
        return None, str(refusal)
    rule = ra_pricing.rule_price(doc.model, ra_pricing.endpoints_of_page(page, doc.model))
    if rule is None:
        return None, f"no_rule_price: the listing has no standard-tier price for {doc.model}"
    price_in = ms.price_step(rule.price_in or listed_in, listed_in)
    price_out = ms.price_step(rule.price_out or listed_out, listed_out)
    priced = f"rule {rule.price_in}/{rule.price_out} ({rule.basis})"
    if (price_in, price_out) != (rule.price_in, rule.price_out):
        priced += f", moved within the price step of the listed {listed_in}/{listed_out}"
    if mr.check_price(price_in, price_out) is not None:
        price_in, price_out = listed_in, listed_out
        priced += ", above the ceiling: the listed price"
    pairs = measured["token_pairs"]
    if pairs < ms.TOKEN_MIN_PAIRS:
        return None, (f"token_pairs: the token means rest on {pairs} answered calls, fewer than "
                      f"the {ms.TOKEN_MIN_PAIRS} a full entry's means need")
    if measured["mean_out"] > ms.MILLI * max_tokens:
        return None, (f"token_means: mean_out {measured['mean_out']} milli-tokens is above the "
                      f"answer limit of {max_tokens} tokens")
    req = doc.request(max_tokens)
    e = ms.Entry(id=req.id, rev=1, model=req.model, reasoning=req.reasoning,
                 max_tokens=max_tokens, provider_order=req.provider_order,
                 quantization=req.quantization, price_in=price_in, price_out=price_out,
                 mean_in=measured["mean_in"], mean_out=measured["mean_out"], token_pairs=pairs,
                 joined_epoch=0, scored_from=0, measured_rate=ms.measured_rate(0, 0),
                 proposer="", explore_pairs=0, pick=None)
    if ms.entry_cost(e) <= 0:
        return None, "no_cost: its price and token means make a call cost nothing"
    return e, (f"new entry on {list(req.provider_order)} ({req.quantization}), answer limit "
               f"{max_tokens}, {priced}: {price_in}/{price_out} pico per token, token means "
               f"{e.mean_in}/{e.mean_out} over {pairs} calls")


DRAFT_SIGNER = "UNSIGNED-DRAFT"


def shipped_or_draft(path: str | None) -> mr.MenuAllowlist:
    """The lab and host list a build runs under: the signed list this release
    ships, verified (`menu_rules.shipped_list`), or with `path` an unsigned
    draft, parsed only and marked with the signer DRAFT_SIGNER so the rules
    run under it in a dry run. A draft never makes a written seed (main)."""
    if path is None:
        try:
            return mr.shipped_list(mr.KIND_MENU_ALLOWLIST)
        except (OSError, mr.ListRefused) as e:
            raise SystemExit(f"the release's signed lab and host list does not verify: {e}") \
                from None
    try:
        draft = mr.parse_unsigned_list(Path(path).read_bytes(), mr.KIND_MENU_ALLOWLIST)
    except (OSError, mr.ListRefused) as e:
        raise SystemExit(f"{path}: {e}") from None
    if draft.serial <= mr.DRAFT_SERIAL:
        raise SystemExit(f"{path}: serial {draft.serial}; give the serial it will be signed with")
    return dataclasses.replace(draft, signer=DRAFT_SIGNER)


def build(ids: list[str], menus: list[ms.MenuState], pages: dict[str, bytes], *,
          epoch: int | None = None, lists: mp.ListBook | None = None, new=(),
          allow: mr.MenuAllowlist | None = None
          ) -> tuple[ms.MenuState, list[str], list[str]]:
    """(the seed, the ids refused with why, notes). `new`: the new entries
    file's items. `allow`: the lab and host list the seed is checked under
    and names (main's `--list` draft); it may be newer than the list the
    newest menu names, never older. Without it, from `lists` (default: the
    lists the release ships): the newest held list when its serial is above
    the newest menu's, else the list the newest menu names. Raises SystemExit
    when the seed would not pass the caps or the rules."""
    found = newest_entries(menus)
    newest = menus[-1]
    if allow is None:
        lists = lists if lists is not None else mp.ListBook(None)
        held = getattr(lists, "newest", None)
        newer = held(mr.KIND_MENU_ALLOWLIST) if held is not None else None
        if newer is not None and newer.serial > newest.labs.serial:
            allow = newer
        else:
            allow = lists.get(mr.KIND_MENU_ALLOWLIST, newest.labs)
        if allow is None:
            raise SystemExit(f"the signed lab and host list serial {newest.labs.serial} "
                             f"({newest.labs.sha256[:16]}) the newest menu names is not shipped")
    if allow.serial < newest.labs.serial or (
            allow.serial == newest.labs.serial and allow.sha256 != newest.labs.sha256):
        raise SystemExit(f"the lab and host list given (serial {allow.serial}, "
                         f"{allow.sha256[:16]}) is not the one the newest menu names (serial "
                         f"{newest.labs.serial}, {newest.labs.sha256[:16]}) or a newer one")
    entries, refused, notes = [], [], []
    taken = set(ids)
    for i, item in enumerate(new):
        name = item.get("id") if isinstance(item, dict) and isinstance(item.get("id"), str) \
            else f"new entry {i}"
        if name in taken:
            refused.append(f"{name}: given twice (as an id to copy or as a new entry)")
            continue
        taken.add(name)
        e, why = new_entry(item, pages, allow)
        if e is None:
            refused.append(f"{name}: {why}")
            continue
        entries.append(e)
        notes.append(f"{e.id}: {why}"
                     + (f" (replaces its published entry of e{found[e.id][0]})"
                        if e.id in found else ""))
        for r in newest.retired:
            if r.id == e.id and (epoch is None or r.cooldown_until > int(epoch)):
                notes.append(f"{e.id}: the newest menu's record ({r.reason}, cooldown until "
                             f"e{r.cooldown_until}) is dropped by the seed")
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
    if allow.serial > newest.labs.serial:
        notes.append(f"the seed names the lab and host list serial {allow.serial} "
                     f"({allow.sha256[:16]}), newer than the newest menu's (serial "
                     f"{newest.labs.serial})")
    seed = ms.MenuState(epoch=0, serial=0, entries=tuple(sorted(entries, key=lambda e: e.id)),
                        retired=retired, labs=ms.AllowlistRef(allow.serial, allow.sha256),
                        devices=newest.devices)
    ms.validate(seed)
    why = ms.check_caps(seed, ms.READER_PARAMS)
    if why is not None:
        raise SystemExit(f"the seed fails the compiled caps: {why}")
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
    b.add_argument("--new", default=None,
                   help="new entries, a JSON list (default: data/menu_v5_2_new_entries.json "
                        "when it exists; 'none' for no new entries)")
    b.add_argument("--epoch", type=int, default=None, help="the first v5.2 epoch R, if known")
    b.add_argument("--check", action="store_true", help="compare with both copies; write nothing")
    b.add_argument("--list", default=None, metavar="FILE",
                   help="DRY RUN under an unsigned draft lab and host list (parsed, not "
                        "verified): the seed names it, and nothing is written (default: the "
                        "signed list the release ships, verified)")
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
    new_path = (str(DEFAULT_NEW) if args.new is None and DEFAULT_NEW.exists() else
                None if args.new in (None, "none") else args.new)
    new = read_new(new_path) if new_path else []
    allow = shipped_or_draft(args.list) if args.list else None
    seed, refused, notes = build(ids, read_menus(args.menus), read_listing(args.listing),
                                 epoch=args.epoch, new=new, allow=allow)
    raw = ms.canonical_json(seed)
    for line in notes:
        print(line)
    for line in refused:
        print(f"REFUSED {line}")
    if new_path:
        print(f"new entries from {new_path}: {len(new)}")
    print(f"lab and host list the seed names: serial {seed.labs.serial}, sha256 "
          f"{seed.labs.sha256}" + (f" (UNSIGNED DRAFT {args.list})" if args.list else ""))
    print(f"seed: {len(seed.entries)} entries, {len(seed.retired)} retired records, "
          f"{len(raw)} bytes, sha256 {_sha256(raw)}")
    if args.list:
        print("dry run under a draft list: nothing written (a shipped seed names a signed list)")
        return 0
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
