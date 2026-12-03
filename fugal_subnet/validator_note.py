"""v0.12.2: a validator's version note in its on-chain commitment (operational).

Each non-root validator, at startup, writes the version it runs and whether
it runs from an auto-updater release directory into the same Commitments
field miners commit their head to, so anyone can see which validators run
which release (scripts/validator_versions.py):

    fugal-validator:0.12.2;auto=1

Nothing scored reads it, and nothing consensus reads can take it for
anything else (docs/INVARIANTS.md, "Validator version note"). It is one
field, so the readers of a second field (a miner's proposal pointer, the
root's join and schedule pointers) see no second field; and its one field is
none of the shapes a reader accepts:

- a head commitment is 64 lowercase hex (commitments.is_head_hash; the copy
  rule's snapshot keeps only those, copy_rule.valid_commitments);
- a reveal pointer is `reveal:<epoch id>:<sha256>[:<menu hash>]`
  (reveal_sync.parse_commitment, which every root reader uses, and which
  reads only the root's hotkey in any case);
- a proposal is `proposal:<sha256>`, a join `join:<epoch id>[:<sha256>]` and
  a schedule pointer `sched:<serial>:<digest>`, each in a field after the
  first.

THE ROOT NEVER WRITES ONE: its commitment is its reveal pointer (and join and
schedule pointers), which every node reads pinned at each boundary. A
validator is skipped when it is the root by its configuration, when its
hotkey is any root hotkey this release names for any epoch, and when it
publishes its own reveals (its commitment is then its own reveal pointer,
which `publish_due_reveals` rewrites every epoch). A validator whose
commitment holds anything but an older note is left as it is: the note never
replaces a head, a pointer or anything else it does not recognise.

At most one write per start, only when the note differs from what the chain
holds, never in --check or mock mode, and never raises: a failure is logged
and the validator starts as it would have.

The module-level names here are lowercase on purpose: consensus_v4's
registry classifies every UPPER_CASE constant of a module the neurons
import, and none of these is a consensus constant (nothing here is read by
a score, a reveal or a proof).
"""
from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable
from pathlib import Path

logger = logging.getLogger(__name__)

note_prefix = "fugal-validator:"
# The whole note, and nothing else: a version X.Y.Z and the auto flag.
_note = re.compile(r"fugal-validator:((?:0|[1-9][0-9]{0,5})\.(?:0|[1-9][0-9]{0,5})\."
                   r"(?:0|[1-9][0-9]{0,5}));auto=([01])")
# The auto-updater's release directories (deploy/autoupdate/fugal_autoupdate.py:
# MANAGED_DIR_RE, Config.install_root, DROPIN_NAME, Config.dropin_dir's parent).
_release_dir = re.compile(r"fugal-subnet-(?:0|[1-9][0-9]{0,5})\.(?:0|[1-9][0-9]{0,5})\."
                          r"(?:0|[1-9][0-9]{0,5})")
default_release_root = "/opt/fugal-releases"
dropin_name = "50-fugal-autoupdate.conf"
systemd_dir = "/etc/systemd/system"


def note_text(version: str, auto: bool) -> str:
    """The note for `version` (X.Y.Z): `fugal-validator:<version>;auto=<0|1>`.
    ValueError for a version that is not X.Y.Z."""
    text = f"{note_prefix}{version};auto={1 if auto else 0}"
    if parse_note(text) is None:
        raise ValueError(f"not a release version: {version!r}")
    return text


def parse_note(data) -> tuple[str, bool] | None:
    """(version, auto) of a version note, or None for anything else."""
    if not isinstance(data, str):
        return None
    m = _note.fullmatch(data)
    return (m.group(1), m.group(2) == "1") if m else None


def code_root() -> Path:
    """The checkout this process runs from (the directory holding fugal_subnet/)."""
    return Path(__file__).resolve().parent.parent


def auto_updated(roots: Iterable[Path] | None = None, *, release_root: str = default_release_root,
                 systemd: str = systemd_dir) -> bool:
    """Whether this process runs from an auto-updater release directory.

    True when one of `roots` (default: the code's checkout and the working
    directory) is named `fugal-subnet-X.Y.Z` and either sits in the
    updater's default install root, or a `50-fugal-autoupdate.conf` drop-in
    under `systemd`/*.service.d/ names it as its WorkingDirectory (an
    updater configured with another install root). Read from the layout
    every updater release writes, so an updater installed before this
    release is recognised too. Never raises."""
    try:
        if roots is None:
            roots = (code_root(), Path(os.getcwd()))
        candidates = []
        for r in roots:
            try:
                p = Path(r).resolve()
            except OSError:
                continue
            if _release_dir.fullmatch(p.name):
                candidates.append(p)
        if not candidates:
            return False
        if any(str(p.parent) == str(Path(release_root)) for p in candidates):
            return True
        names = {f"WorkingDirectory={p}" for p in candidates}
        for dropin in sorted(Path(systemd).glob(f"*.service.d/{dropin_name}")):
            try:
                lines = dropin.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            if any(line.strip() in names for line in lines):
                return True
    except Exception as e:  # noqa: BLE001 - a guess at the layout never stops a start
        logger.debug("auto-update detection failed: %s", e)
    return False


def skip_reason(hotkey: str, *, root: bool, root_hotkeys: Iterable[str],
                publishes_reveals: bool, live: bool, check: bool) -> str | None:
    """Why this validator writes no note, or None when it writes one."""
    if check:
        return "--check writes nothing"
    if not live:
        return "mock mode writes nothing on chain"
    if root:
        return "this is the root: its commitment is its reveal pointer"
    if hotkey in {str(h) for h in root_hotkeys if h}:
        return "this hotkey is a root hotkey of this release: its commitment is the root's"
    if publishes_reveals:
        return ("this validator publishes its own reveals (FUGAL_REVEAL_BUCKET): its "
                "commitment is its reveal pointer")
    return None


def publish(subtensor, wallet, netuid: int, note: str) -> tuple[bool, str]:
    """Write `note` as this hotkey's commitment unless the chain already holds
    it, or holds something that is not a version note. At most one write.
    (written, what happened), for the log. Never raises."""
    from fugal_subnet.commitments import get_commitments_with_blocks

    hotkey = wallet.hotkey.ss58_address
    try:
        current, _block = get_commitments_with_blocks(subtensor, netuid).get(hotkey, ("", 0))
    except Exception as e:  # noqa: BLE001 - reported; never stops the validator
        return False, f"version note not written: the commitment could not be read ({e})"
    if current == note:
        return False, f"version note {note} already on chain"
    if current and parse_note(current) is None:
        return False, ("version note not written: this hotkey's commitment holds something "
                       f"else ({str(current)[:24]}...), which the note never replaces")
    try:
        ok, msg = subtensor.set_commitment(wallet, netuid, note)
    except Exception as e:  # noqa: BLE001 - reported; never stops the validator
        return False, f"version note not written: {type(e).__name__}: {str(e)[:160]}"
    if ok:
        return True, f"version note {note} written on chain"
    return False, f"version note not written (the chain refused it: {str(msg)[:160]})"
