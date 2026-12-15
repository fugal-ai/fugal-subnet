"""When mechanism 1 pays: the ledger scorer is on by block, never by setting.

Which scorer decides an epoch's mechanism-1 weights is a pure function of the
epoch and of data every validator holds alike (`select`):

    before the activation block       burn-only (everything to the burn UID)
    from it                           the signed ledger (ledger_scorer)
    from the deactivation block       burn-only again

The data is what the release ships (`shipped`): the two blocks, the ledger
store's URL and the ledger signing keys, each key with the ledger epochs it
may sign for. A signed protocol schedule (protocol_schedule, once a release
switches it on) may set either block when the release leaves it None, under
the names SCHEDULE_ON and SCHEDULE_OFF; a block the release compiles takes
precedence, and a schedule that names it with another block makes the epoch
burn. A schedule carries blocks only, so the URL and the keys come from the
release alone. A validator therefore needs no mechanism-1 variable at all:
it installs the release, and the scorer turns on for every validator on that
release at the same epoch.

On finney no local setting can turn the ledger scorer on, move a block, or
point it at another store or key: those variables are ignored there (and
when the chain's genesis hash cannot be read). The one local setting finney
honours is the safety valve `FUGAL_INFERENCE_SCORER=burn`, which forces
burn-only and can only reduce payouts. Another chain (a local rehearsal, a
test network) configures everything locally: `FUGAL_INFERENCE_LEDGER_ON_BLOCK`,
`_OFF_BLOCK`, `_URL`, `_KEYS`, or `FUGAL_INFERENCE_SCORER=ledger` for "on from
block 0".

Rules that keep validators in agreement:

- every block is an epoch boundary under `slicer.blocks_per_epoch` (one that
  is not burns the epoch, and the release check refuses it);
- the answer for an epoch reads nothing a node accumulates: a validator that
  starts after the activation block answers exactly as one that ran through
  it (the schedule's fold is recomputed from its start by every node);
- a schedule that does not decide the epoch yet (past its `certain_through`)
  burns the epoch rather than guess;
- a validator on a release without this module keeps its own scorer, which
  is burn-only by default. Mechanism 0 reads none of this.

Nothing here reads the chain or the network: `select` is handed the genesis
hash's verdict (`shipped`), the epoch and the schedule's view.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

# The names a signed protocol schedule may give mechanism 1's two blocks.
# They are not in config.SCHEDULE_SWITCHES: that table is in a digest
# mechanism 0 publishes, and mechanism 1 reads the schedule's view itself.
SCHEDULE_ON = "inference_ledger_on"
SCHEDULE_OFF = "inference_ledger_off"

BURN = "burn"
LEDGER = "ledger"

# Why an epoch is burn-only, or that it is not.
ACTIVE = "active"
OVERRIDE = "operator_override"
NOT_SCHEDULED = "not_scheduled"
BEFORE_ACTIVATION = "before_activation"
DEACTIVATED = "deactivated"
NOT_BOUNDARY = "not_boundary"
SCHEDULE_CONFLICT = "schedule_conflict"
SCHEDULE_UNRESOLVED = "schedule_unresolved"
EPOCH_MISMATCH = "epoch_mismatch"
REFUSED = "refused_value"

_KEY_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_DIGITS = re.compile(r"[0-9]{1,16}")


# ── the keys ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class LedgerKey:
    """An ed25519 ledger signing key and the ledger epochs it signs for:
    `first_epoch` through `last_epoch` (None: no end)."""

    key_id: str
    public_key: bytes
    first_epoch: int = 0
    last_epoch: int | None = None

    def accepts(self, ledger_epoch: int) -> bool:
        return self.first_epoch <= int(ledger_epoch) and (
            self.last_epoch is None or int(ledger_epoch) <= self.last_epoch)


def _epoch(value, what: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{what} is not an epoch index (a non-negative int)")
    return value


def _key(key_id, public_key, first_epoch, last_epoch) -> LedgerKey:
    if not isinstance(key_id, str) or not _KEY_ID.fullmatch(key_id):
        raise ValueError(f"ledger key id {key_id!r} is not 1-64 of [A-Za-z0-9._-]")
    text = str(public_key).strip().lower() if isinstance(public_key, str) else None
    if text is None or not _HEX64.fullmatch(text):
        raise ValueError(f"ledger key {key_id!r} is not 64 hex characters")
    first = _epoch(first_epoch, f"ledger key {key_id!r} first_epoch")
    last = None if last_epoch is None else _epoch(last_epoch, f"ledger key {key_id!r} last_epoch")
    if last is not None and last < first:
        raise ValueError(f"ledger key {key_id!r} closes (epoch {last}) before it opens ({first})")
    return LedgerKey(key_id, bytes.fromhex(text), first, last)


def compiled_keys(table: Mapping) -> tuple[LedgerKey, ...]:
    """config.INFERENCE_LEDGER_KEYS as keys, sorted by id. Raises ValueError
    on anything that is not exactly the documented form."""
    if not isinstance(table, Mapping):
        raise ValueError("INFERENCE_LEDGER_KEYS is not a mapping of key id to window")
    out = []
    for key_id, spec in sorted(table.items()):
        if not isinstance(spec, Mapping) or set(spec) - {"public_key", "first_epoch", "last_epoch"} \
                or not {"public_key", "first_epoch"} <= set(spec):
            raise ValueError(f"ledger key {key_id!r} is not {{public_key, first_epoch[, "
                             "last_epoch]}}")
        out.append(_key(key_id, spec["public_key"], spec["first_epoch"], spec.get("last_epoch")))
    return tuple(out)


def rotated_keys(keys: tuple[LedgerKey, ...], rotation) -> tuple[LedgerKey, ...]:
    """`keys` after the release's pinned rotation (config.INFERENCE_LEDGER_KEY_ROTATION):
    the new key signs ledger epochs from `first_epoch`, the retired one through
    `first_epoch + 1` (one epoch of overlap) and no later. A rotation whose
    public key is still None is a placeholder and changes nothing. Raises
    ValueError on anything that is not exactly the documented form."""
    if rotation is None:
        return keys
    if not isinstance(rotation, Mapping) or set(rotation) != {"retire", "key_id", "public_key",
                                                              "first_epoch"}:
        raise ValueError("INFERENCE_LEDGER_KEY_ROTATION is not {retire, key_id, public_key, "
                         "first_epoch}")
    if rotation["public_key"] is None:
        return keys
    first = _epoch(rotation["first_epoch"], "the ledger key rotation's first_epoch")
    held = {k.key_id: k for k in keys}
    retire = held.get(rotation["retire"])
    if retire is None:
        raise ValueError(f"the ledger key rotation retires {rotation['retire']!r}, which is "
                         "not pinned")
    if rotation["key_id"] in held:
        raise ValueError(f"the ledger key rotation's new key id {rotation['key_id']!r} is "
                         "already pinned")
    new = _key(rotation["key_id"], rotation["public_key"], first, None)
    last = first + 1 if retire.last_epoch is None else min(retire.last_epoch, first + 1)
    if last < retire.first_epoch:
        raise ValueError("the ledger key rotation closes the retired key before it opens")
    held[retire.key_id] = LedgerKey(retire.key_id, retire.public_key, retire.first_epoch, last)
    held[new.key_id] = new
    return tuple(held[k] for k in sorted(held))


def environment_keys(text: str) -> tuple[LedgerKey, ...]:
    """`key_id=<64 hex>[:<first>[:<last>]][,...]` (another chain's rehearsal
    keys). Raises ValueError on anything else: a key that is not exactly a
    key pins nothing."""
    out: dict[str, LedgerKey] = {}
    for part in (p.strip() for p in str(text or "").split(",")):
        if not part:
            continue
        key_id, sep, rest = part.partition("=")
        fields = rest.strip().split(":")
        if not sep or len(fields) > 3 or any(not _DIGITS.fullmatch(f) for f in fields[1:]):
            raise ValueError("a ledger key is written key_id=<64 hex>[:<first epoch>"
                             "[:<last epoch>]]")
        if key_id.strip() in out:
            raise ValueError(f"ledger key {key_id.strip()!r} is listed twice")
        window = [int(f) for f in fields[1:]] + [0, None][len(fields) - 1:]
        out[key_id.strip()] = _key(key_id.strip(), fields[0], window[0], window[1])
    return tuple(out[k] for k in sorted(out))


# ── what the release ships, for this chain ──────────────────────────────────

@dataclass(frozen=True)
class Shipped:
    """The activation data this validator runs with on one chain."""

    finney: bool
    on_block: int | None
    off_block: int | None
    base_url: str
    keys: tuple[LedgerKey, ...]
    forced_off: bool = False
    refused: tuple[str, ...] = ()     # a value that is not one: the epoch burns
    ignored: tuple[str, ...] = ()     # local values finney does not read
    receipts_on_block: int | None = None
    base_urls: tuple[str, ...] = ()   # every store, in the order tried (base_url last)


def is_finney(genesis_hash: str | None, finney_genesis: str) -> bool:
    """Finney, or a chain whose genesis could not be read (the strict answer)."""
    return genesis_hash is None or str(genesis_hash).lower() == str(finney_genesis).lower()


def _block_value(value, what: str, refused: list) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        refused.append(f"{what}={value!r} is not a block number")
        return None
    return value


def _block_text(text: str, what: str, refused: list) -> int | None:
    text = str(text or "").strip()
    if not text:
        return None
    if not _DIGITS.fullmatch(text):
        refused.append(f"{what}={text!r} is not a block number (digits only)")
        return None
    return int(text)


def shipped(genesis_hash: str | None, cfg=None) -> Shipped:
    """The release's activation data on the chain with this genesis hash, and
    on another chain the local configuration. Pure in `cfg` (default:
    fugal_subnet.config)."""
    if cfg is None:
        from fugal_subnet import config as cfg
    finney = is_finney(genesis_hash, cfg.FINNEY_GENESIS_HASH)
    refused: list[str] = []
    ignored: list[str] = []
    # config normalises the variable (stripped, lower case); any other value
    # than the two below is unset.
    scorer = getattr(cfg, "INFERENCE_SCORER", "")
    try:
        keys = list(compiled_keys(cfg.INFERENCE_LEDGER_KEYS))
    except ValueError as e:
        refused.append(f"INFERENCE_LEDGER_KEYS: {e}")
        keys = []
    try:
        keys = list(rotated_keys(tuple(keys), getattr(cfg, "INFERENCE_LEDGER_KEY_ROTATION", None)))
    except ValueError as e:
        refused.append(f"INFERENCE_LEDGER_KEYS: {e}")
    receipts_env = str(getattr(cfg, "INFERENCE_RECEIPTS_ON_BLOCK_ENV", "") or "").strip()
    primary_url = str(getattr(cfg, "FINNEY_INFERENCE_LEDGER_URL_PRIMARY", "") or "").strip()
    url_env = str(getattr(cfg, "INFERENCE_LEDGER_URL", "") or "").strip()
    keys_env = str(getattr(cfg, "INFERENCE_LEDGER_KEYS_ENV", "") or "").strip()
    on_env = str(getattr(cfg, "INFERENCE_LEDGER_ON_BLOCK_ENV", "") or "").strip()
    off_env = str(getattr(cfg, "INFERENCE_LEDGER_OFF_BLOCK_ENV", "") or "").strip()
    compiled_url = str(cfg.FINNEY_INFERENCE_LEDGER_URL or "").strip()
    if finney:
        on = _block_value(cfg.FINNEY_INFERENCE_LEDGER_ON_BLOCK,
                          "FINNEY_INFERENCE_LEDGER_ON_BLOCK", refused)
        off = _block_value(cfg.FINNEY_INFERENCE_LEDGER_OFF_BLOCK,
                           "FINNEY_INFERENCE_LEDGER_OFF_BLOCK", refused)
        url = compiled_url
        receipts_on = _block_value(getattr(cfg, "FINNEY_INFERENCE_RECEIPTS_ON_BLOCK", None),
                                   "FINNEY_INFERENCE_RECEIPTS_ON_BLOCK", refused)
        urls = tuple(dict.fromkeys(u for u in (primary_url, url) if u))
        if receipts_env:
            ignored.append("FUGAL_INFERENCE_RECEIPTS_ON_BLOCK")
        if scorer == LEDGER:
            ignored.append("FUGAL_INFERENCE_SCORER=ledger")
        for name, value in (("FUGAL_INFERENCE_LEDGER_URL", url_env if url_env != url else ""),
                            ("FUGAL_INFERENCE_LEDGER_KEYS", keys_env),
                            ("FUGAL_INFERENCE_LEDGER_ON_BLOCK", on_env),
                            ("FUGAL_INFERENCE_LEDGER_OFF_BLOCK", off_env)):
            if value:
                ignored.append(name)
    else:
        on = _block_text(on_env, "FUGAL_INFERENCE_LEDGER_ON_BLOCK", refused)
        off = _block_text(off_env, "FUGAL_INFERENCE_LEDGER_OFF_BLOCK", refused)
        if on is None and scorer == LEDGER and not on_env:
            on = 0
        url = url_env or compiled_url
        receipts_on = _block_text(receipts_env, "FUGAL_INFERENCE_RECEIPTS_ON_BLOCK", refused)
        urls = (url,) if url_env else tuple(dict.fromkeys(u for u in (primary_url, url) if u))
        try:
            held = {k.key_id for k in keys}
            keys += [k for k in environment_keys(keys_env) if k.key_id not in held]
        except ValueError as e:
            refused.append(f"FUGAL_INFERENCE_LEDGER_KEYS: {e}")
    return Shipped(finney=finney, on_block=on, off_block=off, base_url=url,
                   keys=tuple(sorted(keys, key=lambda k: k.key_id)),
                   forced_off=scorer == BURN, refused=tuple(refused), ignored=tuple(ignored),
                   receipts_on_block=receipts_on, base_urls=urls)


# ── the epoch's scorer ──────────────────────────────────────────────────────

@dataclass(frozen=True)
class Selection:
    """The scorer for one epoch, and with the ledger scorer what it may
    believe: the store and the keys, each within its window."""

    scorer: str
    reason: str
    detail: str
    on_block: int | None = None
    off_block: int | None = None
    base_url: str = ""
    keys: tuple[LedgerKey, ...] = ()
    receipts: bool = False            # pay only receipt-backed dollars (and the outage window)
    base_urls: tuple[str, ...] = ()
    receipts_on_block: int | None = None

    @property
    def ledger(self) -> bool:
        return self.scorer == LEDGER

    def key_bytes(self) -> dict[str, bytes]:
        """Every key the ledger may be verified against. Whether the one
        that signed may sign for the ledger's epoch is `accepts`."""
        return {k.key_id: k.public_key for k in self.keys}

    def accepts(self, key_id: str, ledger_epoch: int) -> bool:
        return any(k.key_id == key_id and k.accepts(ledger_epoch) for k in self.keys)


def _burn(reason: str, detail: str, on=None, off=None) -> Selection:
    return Selection(BURN, reason, detail, on_block=on, off_block=off)


def _blocks(data: Shipped, view, epoch_index: int):
    """(on, off, None) after the schedule's view, or (None, None, Selection)
    when the schedule does not decide this epoch or contradicts the release."""
    if view is None:
        return data.on_block, data.off_block, None
    certain = int(view.certain_through)
    if int(epoch_index) > certain:
        return None, None, _burn(SCHEDULE_UNRESOLVED, f"the protocol schedule held decides epochs "
                                                      f"through {certain}, not {epoch_index}")
    out = []
    for name, value in ((SCHEDULE_ON, data.on_block), (SCHEDULE_OFF, data.off_block)):
        scheduled = view.block(name)
        if scheduled is not None and type(scheduled) is not int:
            return None, None, _burn(REFUSED, f"the schedule's {name} is not a block")
        if value is not None and scheduled is not None and scheduled != value:
            return None, None, _burn(SCHEDULE_CONFLICT, f"this release compiles {name} at block "
                                                        f"{value}, the schedule in force says "
                                                        f"{scheduled}")
        out.append(value if value is not None else scheduled)
    return out[0], out[1], None


def select(*, epoch_index: int, boundary_block: int, blocks_per_epoch: int, data: Shipped,
           view=None) -> Selection:
    """The scorer for the validator's epoch `epoch_index`. Pure: the epoch,
    the shipped data and the schedule's view (`protocol_schedule.ScheduleView`,
    or None while the schedule is off; only `block(name)` and
    `certain_through` are read) decide it."""
    bpe = int(blocks_per_epoch)
    if bpe <= 0 or int(boundary_block) != int(epoch_index) * bpe:
        return _burn(EPOCH_MISMATCH, f"boundary block {boundary_block} is not epoch "
                                     f"{epoch_index} x {bpe} blocks")
    if data.forced_off:
        return _burn(OVERRIDE, "FUGAL_INFERENCE_SCORER=burn: this validator forces burn-only")
    if data.refused:
        return _burn(REFUSED, "; ".join(data.refused))
    on, off, refusal = _blocks(data, view, epoch_index)
    if refusal is not None:
        return refusal
    for name, block in (("activation", on), ("deactivation", off),
                        ("receipts", data.receipts_on_block)):
        if block is not None and block % bpe:
            return _burn(NOT_BOUNDARY, f"the {name} block {block} is not an epoch boundary "
                                       f"({bpe} blocks an epoch)", on, off)
    boundary = int(boundary_block)
    if on is None:
        return _burn(NOT_SCHEDULED, "no activation block", on, off)
    if boundary < on:
        return _burn(BEFORE_ACTIVATION, f"the ledger scorer is on from block {on}", on, off)
    if off is not None and boundary >= off:
        return _burn(DEACTIVATED, f"the ledger scorer is off from block {off}", on, off)
    receipts = data.receipts_on_block is not None and boundary >= data.receipts_on_block
    return Selection(LEDGER, ACTIVE, f"the ledger scorer is on from block {on}"
                     + (f" until block {off}" if off is not None else "")
                     + ("; receipts checked" if receipts else ""),
                     on_block=on, off_block=off, base_url=data.base_url, keys=data.keys,
                     receipts=receipts, base_urls=data.base_urls or (data.base_url,),
                     receipts_on_block=data.receipts_on_block)
