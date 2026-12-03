"""The approved-image list for inference relays, kept apart from the router miner's.

A relay is a sealed TDX VM like the router miner's TD and is identified the
same way: `<base>:<compose_hash>`, the base measurement of the dstack image it
booted and the sha256 of the raw bytes of its frozen app-compose.json. The
router miner's entries are FUGAL_TEE_MEASUREMENTS (plus the frozen composes a
validator approves from the code, validator_setup). If the relay shared that
list, a relay image would verify as a router miner and a router miner image as
a relay. So the relay has its own list, FUGAL_INFERENCE_TEE_MEASUREMENTS,
published as signed `inference-image-v*` tags (docs/APPROVED_ENTRY_ROTATION.md,
"Relay image list"), and this module reads it:

- from its own variable only. Unset or empty approves nothing; the router
  miner's list is never a fallback.
- with `parse_approved(require_app=True)`, as the live validator reads the
  miner's list: every entry is `<base>:<compose_hash>` in 64 hex each. A bare
  base would approve any application on the image.
- refusing an entry whose compose hash is a router miner's: a frozen compose
  committed under deploy/dstack/, or the compose half of a
  FUGAL_TEE_MEASUREMENTS entry. The base is shared by design (both images boot
  the same dstack release); the compose hash is what tells them apart, so one
  compose hash is never on both lists. The miner's list is read here only to
  refuse it.

Nothing on the router's path imports this module.
"""
from __future__ import annotations

import glob
import hashlib
import os

from fugal_subnet.tee.verify import parse_approved


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def miner_compose_hashes(root: str | None = None, miner_entries: str | None = None) -> frozenset[str]:
    """The compose hashes that belong to the router miner: every frozen compose
    committed under deploy/dstack/ (both networks, superseded ones included)
    and the compose half of every entry in `miner_entries` (default: the
    FUGAL_TEE_MEASUREMENTS variable). Used only to refuse them."""
    root = root or _repo_root()
    out: set[str] = set()
    for path in sorted(glob.glob(os.path.join(root, "deploy", "dstack", "app-compose.frozen-*.json"))):
        with open(path, "rb") as f:
            out.add(hashlib.sha256(f.read()).hexdigest())
    if miner_entries is None:
        miner_entries = os.environ.get("FUGAL_TEE_MEASUREMENTS", "")
    for raw in str(miner_entries).split(","):
        _base, sep, app = raw.strip().partition(":")
        if sep and app.strip():
            out.add(app.strip().lower())
    return frozenset(out)


def load_relay_entries(value: str | None = None, *, root: str | None = None,
                       miner_entries: str | None = None) -> dict[str, set[str]]:
    """{base: {compose_hash, ...}} from the relay list and nothing else.

    `value` is the list as written in the environment (comma-separated);
    default FUGAL_INFERENCE_TEE_MEASUREMENTS. Unset or empty returns {}, which
    approves nothing. Raises ValueError for a bare base or a malformed entry
    (parse_approved's messages) and for an entry whose compose hash is a
    router miner's (`root` and `miner_entries` as in miner_compose_hashes)."""
    if value is None:
        value = os.environ.get("FUGAL_INFERENCE_TEE_MEASUREMENTS", "")
    entries = [e.strip() for e in str(value).split(",") if e.strip()]
    parsed = parse_approved(entries, require_app=True)
    if not parsed:
        return {}
    shared = sorted({app for apps in parsed.values() for app in apps}
                    & miner_compose_hashes(root, miner_entries))
    if shared:
        raise ValueError(
            f"FUGAL_INFERENCE_TEE_MEASUREMENTS names {shared[0]}, which is a router miner's "
            "compose hash (a frozen compose under deploy/dstack/ or an entry of "
            "FUGAL_TEE_MEASUREMENTS). One image cannot be on both approved lists; relay "
            "entries come from inference-image-v* tags (docs/APPROVED_ENTRY_ROTATION.md).")
    return parsed


def relay_approved(entries: dict[str, set[str]], base: str, compose_hash: str) -> bool:
    """True only when `compose_hash` is approved for `base` in `entries`
    (load_relay_entries' result). An empty list approves nothing, and a base
    is never enough on its own."""
    if not base or not compose_hash:
        return False
    return compose_hash.strip().lower() in entries.get(base.strip().lower(), set())
