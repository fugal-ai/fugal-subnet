"""Validator upgrades are "update + restart": what used to be manual per release.

Operational, not consensus: nothing here enters the consensus digest or any
score. It decides which miner images this validator accepts (the same set
every validator on the same release computes from the same checkout), where it
reads the chain, and fetches a hash-pinned file. Every release before this one
asked each operator to paste an approved entry, fetch the embeddings file and
set an archive endpoint by hand, and third-party validators got one of the
three wrong on every release (memory: validator upgrade friction, 2026-11-17).

1. Approved entries come from the code. An entry is `<base>:<compose hash>`,
   and the compose hash is sha256 of a frozen app-compose committed in this
   checkout (deploy/dstack/app-compose.frozen-<tag>-<network>.json). The frozen
   compose lands on `main` after the image is built (a compose cannot carry its
   own hash), so a validator that updates its checkout carries the entry for
   every released image. The base measurements are pinned below: they move
   only when the cloud's TD firmware does, which has happened once. A compose
   listed in SUPERSEDED is never approved from the code. FUGAL_TEE_MEASUREMENTS
   still adds entries (union); FUGAL_APPROVED_FROM_CODE=0 uses it alone.

   Trust: the same as the code. A frozen compose reaches `main` through a
   reviewed PR, like every line the validator runs; nothing is fetched.

   By epoch (v0.13.0, protocol v5.2): once a v5.2 block is set, an entry the
   code approves whose frozen compose does not set FUGAL_V5_2_BLOCK to that
   block is approved only for epochs before v5.2's first epoch
   (`ApprovedByEpoch`). A compose that carries the block is approved for every
   epoch, so miners can move to it before the switch. Entries the operator
   names in FUGAL_TEE_MEASUREMENTS are not cut. With no v5.2 block every
   epoch gets the startup set itself.

   Protocol v6: the v6 runner scores only v6 epochs, so it keeps only the
   code's entries whose frozen compose sets FUGAL_V6_ACTIVATION_BLOCK to the
   v6 block and runs the trainer service (`before_v6_only`).

2. The pinned embeddings file is fetched at startup when it is missing or
   wrong, and verified against the pin before it replaces anything.

3. On finney, an unset archive / fallback endpoint defaults to the public
   OpenTensor ones, so a restart mid-epoch can still read the boundary block.

4. One READY line at the end of startup names every item, or NOT READY with
   the one command that fixes each missing item.
"""
from __future__ import annotations

import glob
import hashlib
import logging
import os
import re

logger = logging.getLogger("fugal.validator")

# The TD base measurement (MRTD + RTMR1 + RTMR2 of the dstack image miners boot).
# Measured on GCP TDX: 2026-11-03, unchanged on the v3 testnet TD 2026-11-17.
# Changes only with the cloud's TD firmware; a new one is added here in a
# release (keep the old one until no miner runs on it).
# 2026-12-13: GCP rolled its TDX firmware again. A TD restarted that day
# (fugal-miner-v54b, image-v2026.12.11, compose 560a48c1...) measured 19420d69...;
# RTMR1 (86501f99...) and RTMR2 (59cdc7d5...), the kernel and image, are the
# 2026-11 values byte for byte; only MRTD and RTMR0 (the firmware) moved. Both
# bases are approved across the rotation (docs/APPROVED_ENTRY_ROTATION.md).
PINNED_BASE_MEASUREMENTS: dict[str, tuple[str, ...]] = {
    "finney": ("f4be9383e31c6cc87707b2b01ace9114ed958435b524425677e63d65065aa427",
               "19420d69ab3736d24d2c1009d12b6855bc591e24fc48f1be985389fcac05f10e"),
    "test": ("f4be9383e31c6cc87707b2b01ace9114ed958435b524425677e63d65065aa427",
             "19420d69ab3736d24d2c1009d12b6855bc591e24fc48f1be985389fcac05f10e"),
}

# Frozen composes committed in the repo that must never be approved from the
# code: compose hash -> why. The 2026-11-17 pair froze image fc6015e8 without
# FUGAL_V3_ACTIVATION_BLOCK, so a miner on it would have served v2 after the v3
# flip; image-v2026.11.17b (the 2026-11-17b composes) replaced them.
SUPERSEDED_COMPOSES: dict[str, str] = {
    "8c260604f11564869dd9121a189303abc12039a5ebbce98d163e26c77d0ee7ec":
        "2026-11-17 finney compose: no FUGAL_V3_ACTIVATION_BLOCK (use 2026-11-17b)",
    "95700330f06d05a30b49e4c621edacef6467d80d7f2162bda92cbdb89acb192d":
        "2026-11-17 test compose: superseded by 2026-11-17b with the finney twin",
    # Retired protocols: their images cannot produce a valid proof for the
    # protocol in force (v3 from finney block 9,527,760), so approving them adds
    # nothing; leaving them out keeps the approved set to images that can score.
    "9ab870cfe60d0c61f5764966a177d9146276979e65df0dbaa8370dcd3a75f166":
        "2026-11-03c finney compose: protocol v1 image, retired",
    "c9b5c43b57d540d0e8a321efb673b6c42d1effd011dd716934f5df2a6ff0dad8":
        "2026-11-03c test compose: protocol v1 image, retired",
    "5408259ffb5e1971f7552fdef7011415737651eb5aa737996b222dd638c7e796":
        "2026-11-10b finney compose: protocol v2 image, retired at the v3 flip",
    "ba6eb6f254dd6b4ef7f3f9860af1aeba00061b96f4a4d7260700f041eab5d458":
        "2026-11-10b test compose: protocol v2 image, retired at the v3 flip",
}

FINNEY_DEFAULT_ARCHIVE = "wss://archive.chain.opentensor.ai:443"


def finney_default_archives() -> list[str]:
    """Finney's default archive endpoints, tried in order: OpenTensor's, then an
    independent public one (2026-12-11: OpenTensor's archive fell hours behind the
    chain and every miner's pinned reads failed). chain_reads skips one whose head
    has not reached the block read. Operational: nothing scored reads it."""
    return [FINNEY_DEFAULT_ARCHIVE, "wss://bittensor-finney.api.onfinality.io/public-ws"]
FINNEY_DEFAULT_FALLBACK = "wss://entrypoint-finney.opentensor.ai:443"

_FROZEN = re.compile(r"app-compose\.frozen-(?P<tag>.+)-(?P<net>finney|test)\.json$")


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def network_name(network: str | None) -> str | None:
    """'finney' or 'test' for the two public networks, else None (a local chain
    or an endpoint URL: no frozen composes apply, the env decides)."""
    n = (network or "").strip().lower()
    return n if n in ("finney", "test") else None


def _frozen_composes(net: str, root: str) -> list[tuple[str, str, bytes]]:
    """[(compose hash, file name, raw bytes)] of `net`'s frozen composes in the
    checkout, oldest tag first (superseded ones included)."""
    out = []
    paths = sorted(glob.glob(os.path.join(root, "deploy", "dstack", f"app-compose.frozen-*-{net}.json")))
    for path in paths:
        name = os.path.basename(path)
        if not _FROZEN.search(name):
            continue
        with open(path, "rb") as f:
            raw = f.read()
        out.append((hashlib.sha256(raw).hexdigest(), name, raw))
    return out


def frozen_compose_entries(network: str | None, root: str | None = None
                           ) -> list[tuple[str, str]]:
    """[(entry, frozen file name)] approved from the code for `network`, oldest
    tag first: every non-superseded frozen compose of that network, paired with
    every pinned base."""
    net = network_name(network)
    if net is None:
        return []
    root = root or _repo_root()
    out: list[tuple[str, str]] = []
    for compose_hash, name, _raw in _frozen_composes(net, root):
        if compose_hash in SUPERSEDED_COMPOSES:
            continue
        for base in PINNED_BASE_MEASUREMENTS.get(net, ()):
            out.append((f"{base}:{compose_hash}", name))
    return out


_COMPOSE_ENV = re.compile(r"^\s*-?\s*([A-Z][A-Z0-9_]*)\s*[=:]\s*\"?([^\"\s#]*)", re.M)


def compose_environment(compose_text: str) -> dict[str, str]:
    """The `environment:` entries of a compose (list or mapping form). The one
    parser: scripts/check_safety_invariants.py reads composes with it too."""
    lines, inside, indent = [], False, None
    for line in compose_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("environment:"):
            inside, indent = True, len(line) - len(line.lstrip())
            continue
        if inside:
            if stripped and not stripped.startswith("#") and len(line) - len(line.lstrip()) <= indent:
                inside = False
            elif stripped and not stripped.startswith("#"):
                lines.append(line)
    return dict(_COMPOSE_ENV.findall("\n".join(lines)))


def frozen_compose_environment(raw: bytes) -> dict[str, str]:
    """The environment a frozen app-compose's embedded compose sets ({} when the
    bytes are not an app-compose)."""
    import json

    try:
        compose = json.loads(raw).get("docker_compose_file", "")
    except (ValueError, AttributeError):
        return {}
    return compose_environment(compose) if isinstance(compose, str) else {}


# v0.13.0: the variable that marks a frozen compose as built for protocol v5.2.
V5_2_COMPOSE_VARIABLE = "FUGAL_V5_2_BLOCK"


def before_v5_2_only(code_entries, v52_block: int | None, root: str | None = None
                     ) -> dict[str, str]:
    """{entry: frozen file name} of the entries the code approved
    (`code_entries`: (entry, name) pairs, as resolve_approved reports them)
    that are approved only for epochs before protocol v5.2's first epoch:
    those whose frozen compose does not set FUGAL_V5_2_BLOCK to `v52_block`.
    A compose hash no frozen compose in the checkout has is cut too: nothing
    shows it carries the block. {} when `v52_block` is None."""
    if v52_block is None:
        return {}
    marks = _v5_2_marks(v52_block, root)
    return {entry: name for entry, name in code_entries
            if not marks.get(_compose_half(entry), ("", False))[1]}


def env_entries_without_v5_2(entries, code_entries, v52_block: int | None,
                             root: str | None = None) -> dict[str, str]:
    """{entry: frozen file name} of the entries the operator named (in
    `entries`, not in `code_entries`) whose compose is a frozen compose in this
    checkout that does not set FUGAL_V5_2_BLOCK to `v52_block`. They stay
    approved for every epoch (the environment is the operator's); the
    validator names them at startup so the operator can drop them."""
    if v52_block is None:
        return {}
    marks = _v5_2_marks(v52_block, root)
    from_code = {e for e, _ in code_entries}
    out = {}
    for entry in entries:
        name, carries = marks.get(_compose_half(entry), ("", True))
        if entry not in from_code and not carries:
            out[entry] = name
    return out


def _compose_half(entry: str) -> str:
    return entry.split(":", 1)[1].lower() if ":" in entry else ""


def _v5_2_marks(v52_block: int, root: str | None,
                variable: str = V5_2_COMPOSE_VARIABLE) -> dict[str, tuple[str, bool]]:
    """{compose hash: (file name, whether it sets `variable` (FUGAL_V5_2_BLOCK) to
    the block)} over both public networks' frozen composes in the checkout."""
    root = root or _repo_root()
    out = {}
    for net in ("finney", "test"):
        for compose_hash, name, raw in _frozen_composes(net, root):
            env = frozen_compose_environment(raw)
            out.setdefault(compose_hash,
                           (name, env.get(variable) == str(int(v52_block))))
    return out


# v0.15.0: the variable that marks a frozen compose as built for protocol v5.4. An image
# from before it cannot answer from the v5.4 pool, so from v5.4's first epoch only entries
# whose compose carries the v5.4 block are approved (the same cut as v5.2's).
V5_4_COMPOSE_VARIABLE = "FUGAL_V5_4_BLOCK"


def before_v5_4_only(code_entries, v54_block: int | None, root: str | None = None
                     ) -> dict[str, str]:
    """before_v5_2_only for protocol v5.4: {entry: frozen file name} of the code's
    entries whose frozen compose does not set FUGAL_V5_4_BLOCK to `v54_block`. {} when
    `v54_block` is None."""
    if v54_block is None:
        return {}
    marks = _v5_2_marks(v54_block, root, V5_4_COMPOSE_VARIABLE)
    return {entry: name for entry, name in code_entries
            if not marks.get(_compose_half(entry), ("", False))[1]}


# v0.16.0: the variable that marks a frozen compose as built for protocol v5.5. An image from
# before it calls without the 2048 answer budget and refuses a head on backbone v2, so from
# v5.5's first epoch only entries whose compose carries the v5.5 block are approved.
V5_5_COMPOSE_VARIABLE = "FUGAL_V5_5_BLOCK"


def before_v5_5_only(code_entries, v55_block: int | None, root: str | None = None
                     ) -> dict[str, str]:
    """before_v5_2_only for protocol v5.5: {entry: frozen file name} of the code's entries
    whose frozen compose does not set FUGAL_V5_5_BLOCK to `v55_block`. {} when `v55_block`
    is None."""
    if v55_block is None:
        return {}
    marks = _v5_2_marks(v55_block, root, V5_5_COMPOSE_VARIABLE)
    return {entry: name for entry, name in code_entries
            if not marks.get(_compose_half(entry), ("", False))[1]}


# Protocol v6: the variable that marks a frozen compose as built for v6, and the service a v6
# compose runs beside the miner (in-box training, D31). An image from before v6 cannot answer a
# v6 plan or train in a sealed trainer, so the v6 runner, which scores only v6 epochs, accepts
# from the code only the entries whose compose sets FUGAL_V6_ACTIVATION_BLOCK to the v6 block
# and runs the trainer service.
V6_COMPOSE_VARIABLE = "FUGAL_V6_ACTIVATION_BLOCK"
V6_TRAINER_SERVICE = "trainer"

_TOP_KEY = re.compile(r"^(?P<key>[A-Za-z0-9_.-]+)\s*:")


def compose_services(compose_text: str) -> set[str]:
    """The service names under a compose's top-level `services:` key (no YAML library: the
    validator's runtime does not ship one). A key is a service when it sits at the first
    indentation level inside `services:`."""
    out: set[str] = set()
    inside, indent = False, None
    for line in compose_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        depth = len(line) - len(line.lstrip())
        if depth == 0:
            inside = stripped.split("#", 1)[0].rstrip() == "services:"
            indent = None
            continue
        if not inside:
            continue
        if indent is None:
            indent = depth
        if depth == indent:
            m = _TOP_KEY.match(stripped)
            if m:
                out.add(m.group("key"))
    return out


def _v6_marks(v6_block: int, root: str | None) -> dict[str, tuple[str, bool]]:
    """{compose hash: (file name, whether it sets FUGAL_V6_ACTIVATION_BLOCK to the block and
    runs the trainer service)} over both public networks' frozen composes in the checkout."""
    import json

    root = root or _repo_root()
    out = {}
    for net in ("finney", "test"):
        for compose_hash, name, raw in _frozen_composes(net, root):
            env = frozen_compose_environment(raw)
            try:
                text = json.loads(raw).get("docker_compose_file", "")
            except (ValueError, AttributeError):
                text = ""
            carries = (env.get(V6_COMPOSE_VARIABLE) == str(int(v6_block))
                       and isinstance(text, str) and V6_TRAINER_SERVICE in compose_services(text))
            out.setdefault(compose_hash, (name, carries))
    return out


def before_v6_only(code_entries, v6_block: int | None, root: str | None = None
                   ) -> dict[str, str]:
    """before_v5_2_only for protocol v6: {entry: frozen file name} of the code's entries whose
    frozen compose does not both set FUGAL_V6_ACTIVATION_BLOCK to `v6_block` and run the
    trainer service. A compose hash no frozen compose in the checkout has is cut too. {} when
    `v6_block` is None."""
    if v6_block is None:
        return {}
    marks = _v6_marks(v6_block, root)
    return {entry: name for entry, name in code_entries
            if not marks.get(_compose_half(entry), ("", False))[1]}


def v6_approved(entries, code_entries, v6_block: int | None, root: str | None = None
                ) -> list[str]:
    """The entries the v6 runner checks proofs against: `entries` (the startup set, in order)
    without before_v6_only's. Entries the operator names in FUGAL_TEE_MEASUREMENTS are not
    cut (the environment is the operator's)."""
    cut = before_v6_only(code_entries, v6_block, root)
    return [e for e in entries if e not in cut]


class ApprovedByEpoch:
    """The approved entries each epoch's proofs are checked against.

    `entries` is the startup set (every entry, as the READY line counts and the
    fingerprint records it). `before_v5_2` (before_v5_2_only) are approved
    only for epochs before v5.2's first epoch (v5_rules.first_epoch); from it
    on they are left out. With no v5.2 block, or nothing to cut, every epoch
    gets `entries` itself, the set the validator has always used."""

    def __init__(self, entries, before_v5_2: dict[str, str] | None = None,
                 v52_block: int | None = None, before_v5_4: dict[str, str] | None = None,
                 v54_block: int | None = None, before_v5_5: dict[str, str] | None = None,
                 v55_block: int | None = None):
        self.entries = set(entries)
        self.before_v5_2 = ({e: n for e, n in (before_v5_2 or {}).items() if e in self.entries}
                            if v52_block is not None else {})
        self.v52_block = v52_block
        self._from_v52 = self.entries - set(self.before_v5_2)
        # v0.15.0: the same cut at v5.4's first epoch (before_v5_4_only).
        self.before_v5_4 = ({e: n for e, n in (before_v5_4 or {}).items() if e in self.entries}
                            if v54_block is not None else {})
        self.v54_block = v54_block
        # v0.16.0: the same cut at v5.5's first epoch (before_v5_5_only).
        self.before_v5_5 = ({e: n for e, n in (before_v5_5 or {}).items() if e in self.entries}
                            if v55_block is not None else {})
        self.v55_block = v55_block

    def _cut_v55(self, epoch: int) -> bool:
        from fugal_subnet import v5_rules

        return bool(self.before_v5_5) and v5_rules.active(epoch, self.v55_block, name="v5.5")

    def _cut_v54(self, epoch: int) -> bool:
        from fugal_subnet import v5_rules

        return bool(self.before_v5_4) and v5_rules.active(epoch, self.v54_block, name="v5.4")

    @property
    def first_epoch(self) -> int | None:
        from fugal_subnet import v5_rules

        return v5_rules.first_epoch(self.v52_block, name="v5.2")

    def _cut(self, epoch: int) -> bool:
        from fugal_subnet import v5_rules

        return bool(self.before_v5_2) and v5_rules.active(epoch, self.v52_block, name="v5.2")

    def for_epoch(self, epoch: int) -> set[str]:
        out = self._from_v52 if self._cut(epoch) else self.entries
        if self._cut_v54(epoch):
            out = out - set(self.before_v5_4)
        if self._cut_v55(epoch):
            out = out - set(self.before_v5_5)
        return out

    def retired_apps(self, epoch: int) -> dict[str, str]:
        """{compose hash: why} of the entries left out for `epoch`, for the
        refusal's wording (tee/verify.verify_proof `retired_apps`)."""
        out = {}
        if self._cut_v55(epoch):
            from fugal_subnet import v5_rules
            first55 = v5_rules.first_epoch(self.v55_block, name="v5.5")
            for entry, name in self.before_v5_5.items():
                out[entry.split(":", 1)[1].lower()] = (
                    f"{name} is approved only for epochs before protocol v5.5's first epoch "
                    f"e{first55:08d} (its compose does not set "
                    f"{V5_5_COMPOSE_VARIABLE}={self.v55_block}); the miner must run the "
                    "v5.5 image")
        if self._cut_v54(epoch):
            from fugal_subnet import v5_rules
            first = v5_rules.first_epoch(self.v54_block, name="v5.4")
            for entry, name in self.before_v5_4.items():
                out[entry.split(":", 1)[1].lower()] = (
                    f"{name} is approved only for epochs before protocol v5.4's first epoch "
                    f"e{first:08d} (its compose does not set "
                    f"{V5_4_COMPOSE_VARIABLE}={self.v54_block}); the miner must run the "
                    "v5.4 image")
        if not self._cut(epoch):
            return out
        for entry, name in self.before_v5_2.items():
            out[entry.split(":", 1)[1].lower()] = (
                f"{name} is approved only for epochs before protocol v5.2's first epoch "
                f"e{self.first_epoch:08d} (its compose does not set "
                f"{V5_2_COMPOSE_VARIABLE}={self.v52_block}); the miner must run the "
                "v5.2 image")
        return out

    def count_from_v5_2(self) -> int | None:
        """How many entries are approved from v5.2's first epoch on, or None
        with no v5.2 block."""
        return None if self.v52_block is None else len(self._from_v52)


def from_code_enabled() -> bool:
    return os.getenv("FUGAL_APPROVED_FROM_CODE", "1").strip().lower() not in ("0", "false", "no")


def resolve_approved(env_entries: list[str], network: str | None, *, root: str | None = None,
                     from_code: bool | None = None) -> tuple[list[str], list[tuple[str, str]]]:
    """(entries, added_from_code): the env's entries, then every entry the code
    approves that the env did not already name. Order is stable (env first,
    then code by tag), so two validators on the same release log the same list."""
    if from_code is None:
        from_code = from_code_enabled()
    entries = [e for e in env_entries if e]
    if not from_code:
        return entries, []
    seen = set(entries)
    added = []
    for entry, name in frozen_compose_entries(network, root):
        if entry not in seen:
            seen.add(entry)
            entries.append(entry)
            added.append((entry, name))
    return entries, added


def default_endpoints(network: str | None, archive: list[str], fallback: list[str]
                      ) -> tuple[list[str], list[str], bool]:
    """On finney, unset archive / fallback endpoints default to the public ones."""
    if network_name(network) != "finney":
        return archive, fallback, False
    changed = False
    if not archive:
        archive, changed = finney_default_archives(), True
    if not fallback:
        fallback, changed = [FINNEY_DEFAULT_FALLBACK], True
    return archive, fallback, changed


def prepare(network: str | None) -> dict:
    """Apply 1 and 3 to the running config (in place: the validator and the
    fingerprint read these lists) and log what changed. Returns a summary for
    the READY line, and "added": the (entry, name) pairs the code approved
    (before_v5_2_only reads them)."""
    from fugal_subnet import config

    entries, added = resolve_approved(list(config.TEE_APPROVED_MEASUREMENTS), network)
    config.TEE_APPROVED_MEASUREMENTS[:] = entries
    if added:
        logger.info("Approved from this release's frozen composes: %s",
                    "; ".join(f"{name} ({e.split(':', 1)[1][:12]}…)" for e, name in added))
    elif not from_code_enabled():
        logger.info("FUGAL_APPROVED_FROM_CODE=0: approved entries come from "
                    "FUGAL_TEE_MEASUREMENTS only")
    archive, fallback, changed = default_endpoints(
        network, list(config.ARCHIVE_ENDPOINTS), list(config.FALLBACK_ENDPOINTS))
    if changed:
        config.ARCHIVE_ENDPOINTS[:] = archive
        config.FALLBACK_ENDPOINTS[:] = fallback
        logger.info("Chain endpoints: archive %s, fallback %s (finney defaults; set "
                    "FUGAL_ARCHIVE_ENDPOINTS / FUGAL_FALLBACK_ENDPOINTS to override)",
                    ", ".join(archive), ", ".join(fallback))
    newest = (frozen_compose_entries(network) or [("", "")])[-1][1]
    return {"entries": len(entries), "newest": newest,
            "archive": bool(config.ARCHIVE_ENDPOINTS), "added": added}


def network_for_genesis(genesis: str | None, network: str | None) -> str | None:
    """Which public network's composes apply, from the chain itself: finney's
    genesis hash means finney whatever `--network` says (a validator on its own
    finney node passes a ws:// URL; v0.6.0 review, finding 3). Otherwise the
    `--network` name, if it is one of the two public networks."""
    from fugal_subnet import config

    if genesis is not None and str(genesis).lower() == config.FINNEY_GENESIS_HASH.lower():
        return "finney"
    return network_name(network)


def apply_for_chain(genesis: str | None, network: str | None) -> dict:
    """After the chain is connected: add the entries and finney endpoints that
    `prepare` could not know from a `--network` URL. In place, like `prepare`.
    Returns {"added", "newest", "endpoints_changed"}."""
    from fugal_subnet import config

    net = network_for_genesis(genesis, network)
    added: list[tuple[str, str]] = []
    if net is not None and network_name(network) != net:
        entries, added = resolve_approved(list(config.TEE_APPROVED_MEASUREMENTS), net)
        config.TEE_APPROVED_MEASUREMENTS[:] = entries
        if added:
            logger.info("Approved from this release's frozen composes (%s, from the chain's "
                        "genesis): %s", net,
                        "; ".join(f"{name} ({e.split(':', 1)[1][:12]}…)" for e, name in added))
    changed = False
    if net == "finney" and network_name(network) != "finney":
        archive, fallback, changed = default_endpoints(
            "finney", list(config.ARCHIVE_ENDPOINTS), list(config.FALLBACK_ENDPOINTS))
        if changed:
            config.ARCHIVE_ENDPOINTS[:] = archive
            config.FALLBACK_ENDPOINTS[:] = fallback
            logger.info("Chain endpoints: archive %s, fallback %s (finney defaults, from the "
                        "chain's genesis)", ", ".join(archive), ", ".join(fallback))
    newest = (frozen_compose_entries(net) or [("", "")])[-1][1]
    return {"added": added, "newest": newest, "endpoints_changed": changed}


def ensure_embeddings(path: str, pin: str | None, url: str | None, *, fetch=None) -> str:
    """Make `path` the pinned embeddings file, downloading it if missing or
    wrong. Returns a note for the log. Raises only when a needed download fails
    (the caller's existing refusal then names the problem)."""
    if not pin:
        return "embeddings: no pin applies (unpinned pool), using the file as is"
    if os.path.exists(path):
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() == pin:
            return f"embeddings: {path} matches the pin"
    if not url:
        raise ValueError(f"{path} is missing or does not match the pin, and no EMBEDDINGS_URL "
                         "is set to fetch it from")
    from fugal_subnet.embeddings_file import fetch as _fetch

    (fetch or _fetch)(url, pin, path)
    return f"embeddings: fetched {path} from {url} (sha256 matches the pin)"


def backbone_status(model_name: str | None = None, backbone=None) -> str:
    """'ok' when the pinned routing backbone (Qwen3-0.6B at success_contract.REVISION) can be
    had here and its files are the pinned ones (success_contract.check_backbone), else
    'failed:<why>'. From the v5.1 block a validator embeds each exam with it
    (fugal_subnet.epoch_embeddings), and the warm-up builds the first v5.1 exams two epochs
    before the block, so a validator with a v5.1 block set needs it at startup. Resolving
    the default model id downloads it at the pinned revision (Hugging Face); FUGAL_BACKBONE
    may name a local copy, which must hold the pinned files."""
    try:
        from fugal_subnet import config
        from fugal_subnet.vendor import success_contract as contract
        if backbone is not None and backbone.version != 1:
            # v5.5: backbone v2 (FUGAL_BACKBONE_V2, else its hub snapshot), checked by hash.
            from fugal_subnet import backbones
            from fugal_subnet.backbone import resolve_backbone_dir
            backbones.check_backbone(resolve_backbone_dir(backbone=backbone), backbone.files)
            return "ok"
        name = model_name or config.BACKBONE_MODEL
        if name == contract.MODEL_ID:
            from huggingface_hub import snapshot_download
            name = snapshot_download(contract.MODEL_ID, revision=contract.REVISION)
        contract.check_backbone(name)
        return "ok"
    except Exception as e:  # noqa: BLE001 - every failure is a startup finding, reported
        return f"failed:{type(e).__name__}: {str(e)[:200]}"


def ready_line(*, entries: int, newest: str, v3: str, archive: bool, collateral: bool | None,
               role: str, v4: str | None = None, v4_missing=(), v4_due: bool = False,
               backbone: str | None = None, v52_entries: tuple[int, int] | None = None
               ) -> tuple[bool, str]:
    """(ready, line). `v3` is 'ok:<pool size>', 'not scheduled', or 'failed:<why>'.

    `v52_entries` (v0.13.0, a v5.2 block set): (v5.2's first epoch, how many
    entries are approved from it, ApprovedByEpoch.count_from_v5_2). None: not
    stated. None of them from that epoch on is NOT READY: from it, every proof
    would be refused.

    `backbone` (v0.11.0, a v5.1 block set): `backbone_status()`'s 'ok' or 'failed:<why>';
    None when no v5.1 block is set (not checked). A failure is NOT READY: the warm-up's
    first v5.1 exams need the backbone two epochs before the block.

    `v4` describes protocol v4's inputs when a v4 block applies (None: not
    scheduled), `v4_missing` what it lacks. Missing v4 inputs make the line
    NOT READY only once v4 is due (`v4_due`); before the block the validator
    is ready for v3 and the line ends with what v4 still lacks."""
    missing = []
    if entries < 1:
        missing.append("no approved entries: update the checkout to the current release "
                       "(git pull), or set FUGAL_TEE_MEASUREMENTS")
    elif v52_entries is not None and v52_entries[1] < 1:
        missing.append(f"no approved entry from v5.2's first epoch e{v52_entries[0]:08d}: no "
                       f"frozen compose in this checkout sets {V5_2_COMPOSE_VARIABLE}; update "
                       "the checkout to the release that ships the v5.2 image's composes "
                       "(git pull), or set FUGAL_TEE_MEASUREMENTS")
    if v3.startswith("failed"):
        missing.append(f"v3 inputs {v3[7:] or 'failed'}: run `.venv/bin/python -m "
                       "fugal_subnet.embeddings_file fetch`")
    if not archive:
        missing.append("no archive endpoint: set FUGAL_ARCHIVE_ENDPOINTS="
                       + ",".join(finney_default_archives()))
    if collateral is False:
        missing.append("DCAP collateral endpoint did not answer: check FUGAL_PCCS_URL "
                       "(default https://pccs.phala.network)")
    if backbone is not None and backbone != "ok":
        missing.append(f"v5.1 backbone {backbone[7:] or 'failed'}: from the v5.1 block this "
                       "validator embeds each exam with the pinned Qwen3-0.6B on CPU; let it "
                       "download (Hugging Face, ~1.5 GB) or set FUGAL_BACKBONE to a local copy "
                       "of the pinned files")
    v4_missing = list(v4_missing or ())
    if v4 is not None and v4_missing and v4_due:
        missing.append("v4 MISSING: " + "; ".join(v4_missing))
    if missing:
        return False, "NOT READY: " + "; ".join(missing)
    v3_part = (f"v3 inputs ok (pool {v3[3:]}, embeddings ok)" if v3.startswith("ok:")
               else f"v3 {v3}")
    newest_part = f" (newest {newest})" if newest else ""
    if v52_entries is not None:
        newest_part += f", {v52_entries[1]} of them from v5.2's first epoch e{v52_entries[0]:08d}"
    coll = "collateral ok" if collateral else "collateral not checked (mock)"
    if v4 is None:
        v4_part = ", v4 not scheduled"
    elif v4_missing:
        v4_part = (f", v4 MISSING from {v4.split(',')[0]} (runs v3 until then, stops there): "
                   + "; ".join(v4_missing))
    else:
        v4_part = f", v4 ok ({v4})"
    v51_part = ", v5.1 backbone ok" if backbone == "ok" else ""
    return True, (f"READY: approved entries {entries}{newest_part}, {v3_part}, archive ok, "
                  f"{coll}, role {role}{v4_part}{v51_part}")
