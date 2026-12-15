"""Does a relay's attestation bind this TD key to this hotkey, on an approved relay image?

The validator's half of relay attestation, for the receipt check (`receipts`). A relay
answers `GET /attestation/info?nonce=...` with a document (schema
`fugal.inference.attestation/1`) whose quote's report_data is

    SHA-512("fugal-inference/1" || hotkey public key || TD public key || sha256(TLS SPKI) || nonce)

The gateway keeps the document it accepted and publishes it with the epoch's receipts
(`relays.jsonl`). `verify` holds it, in this order, to:

1. the document's own fields: its hotkey and TD key are the ones asked about, its relay
   version has major 2, and report_data is the one the fields above give;
2. the quote: Intel DCAP, the GCP TPM half chained to Google's pinned root and bound to the
   TDX quote (`tee.verify.unwrap_attestation`), not a DEBUG TD, and report_data inside the
   quote equal to the document's;
3. the image: the measured base and the compose hash replayed from the event log are on the
   relay approved list (`approved_entries`), or the firmware grace (below) applies.

Freshness is not asked: the nonce was the gateway's. What a validator needs is that this key
was made inside an approved relay image for this hotkey, and the quote says that whenever it
was made.

**Relay approved list.** Every pinned GCP base (`validator_setup.PINNED_BASE_MEASUREMENTS`,
both firmware generations) paired with every committed relay compose
(`deploy/relay/app-compose.frozen-*-<network>.json`), plus the validator's
`FUGAL_INFERENCE_TEE_MEASUREMENTS` (signed `inference-image-v*` tags, `approved.py`), and
never the router miner's list.

**Firmware grace.** A base that is not pinned is still accepted when the quote's RTMR1 and
RTMR2 (the dstack kernel and image) are a pinned image's, the compose hash is approved, and
the attestation carries a Google vTPM quote that verified and is bound to the TDX quote: only
the cloud's TD firmware registers (MRTD, RTMR0) moved. The verdict says so, and the validator
logs it, so the next release pins the new base.

A collateral fetch that fails is not the relay's fault: the verdict is "unverifiable", which
the scorer treats as "ask again" until its cutoff and then as backing nothing.
"""
from __future__ import annotations

import glob
import hashlib
import logging
import os
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass

logger = logging.getLogger(__name__)

DOMAIN = b"fugal-inference/1"
SCHEMA_ATTESTATION = "fugal.inference.attestation/1"
RELAY_MAJOR = 2

# The dstack image every approved TD boots (RTMR1: kernel; RTMR2: cmdline and
# initrd), measured on GCP TDX in 2026-09, 2026-11-03 and again after the
# 2026-12-13 firmware roll, byte for byte the same each time (only MRTD and
# RTMR0, the cloud's firmware, moved). The firmware grace accepts an unpinned
# base only with these two registers.
PINNED_IMAGE_RTMRS: frozenset[tuple[str, str]] = frozenset({(
    "86501f9903d2f551221d915e4dd95d83b6a24091bd9270047913299263749d79"
    "780142fc0bf54d43be2499b2b071c394",
    "59cdc7d521897c277ffaba18c17b55b08b8837d996dc806d4139bd80623120ec"
    "e6910f4e5060d5b41690b9196ea97f02",
)})

_HEX64 = re.compile(r"[0-9a-f]{64}")
_FROZEN = re.compile(r"app-compose\.frozen-(?P<tag>.+)-(?P<net>finney|test)\.json$")
_VERSION = re.compile(r"([0-9]{1,4})\.([0-9]{1,4})\.([0-9]{1,4})")
# How long a positive verdict is reused in this process (collateral validity
# is far longer). A verdict is a function of the document's bytes and the
# approved list; the cache only saves the DCAP call.
CACHE_TTL_S = 6 * 3600
_CACHE: dict[str, tuple[float, Verdict]] = {}


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str
    unverifiable: bool = False
    grace_base: str = ""          # the unpinned base the firmware grace accepted


@dataclass(frozen=True)
class Approved:
    """The relay approved list: {base: {compose hash}}, and the composes
    approved on any base (what the firmware grace may pair with a new base)."""

    entries: Mapping[str, frozenset[str]]
    composes: frozenset[str]

    def approves(self, base: str, compose: str) -> bool:
        return compose in self.entries.get(base, frozenset())


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def relay_compose_hashes(network: str, root: str | None = None) -> list[tuple[str, str]]:
    """[(compose hash, file name)] of the committed relay composes for
    `network` ("finney" or "test"), oldest tag first."""
    root = root or _repo_root()
    out = []
    for path in sorted(glob.glob(os.path.join(root, "deploy", "relay",
                                              f"app-compose.frozen-*-{network}.json"))):
        if not _FROZEN.search(os.path.basename(path)):
            continue
        with open(path, "rb") as f:
            out.append((hashlib.sha256(f.read()).hexdigest(), os.path.basename(path)))
    return out


def approved_entries(network: str | None, env_value: str | None = None,
                     root: str | None = None) -> Approved:
    """The relay approved list a validator on `network` holds (see the module
    docstring). `env_value` defaults to FUGAL_INFERENCE_TEE_MEASUREMENTS."""
    from fugal_subnet.inference import approved
    from fugal_subnet.validator_setup import PINNED_BASE_MEASUREMENTS

    entries: dict[str, set[str]] = {}
    if network in ("finney", "test"):
        for compose, _name in relay_compose_hashes(network, root):
            for base in PINNED_BASE_MEASUREMENTS.get(network, ()):
                entries.setdefault(base, set()).add(compose)
    try:
        for base, apps in approved.load_relay_entries(env_value, root=root).items():
            entries.setdefault(base, set()).update(apps)
    except ValueError as e:
        logger.error("FUGAL_INFERENCE_TEE_MEASUREMENTS refused (%s); the relay list is the "
                     "release's alone", e)
    frozen = {b: frozenset(a) for b, a in entries.items()}
    return Approved(entries=frozen, composes=frozenset(c for a in frozen.values() for c in a))


def report_data(hotkey_pubkey: bytes, td_pubkey: bytes, tls_spki_sha256: bytes,
                nonce: bytes) -> bytes:
    """The relay protocol's report_data (the relay's `contract.report_data`;
    the validator's side does not import the relay)."""
    return hashlib.sha512(DOMAIN + hotkey_pubkey + td_pubkey + tls_spki_sha256 + nonce).digest()


def _hex_field(doc: Mapping, key: str, lo: int, hi: int) -> bytes:
    value = doc.get(key)
    if type(value) is not str or not re.fullmatch(r"(?:[0-9a-f]{2})+", value) \
            or not lo <= len(value) // 2 <= hi:
        raise ValueError(f"attestation_info.{key} is not {lo}..{hi} bytes of lowercase hex")
    return bytes.fromhex(value)


def _binding(doc: Mapping, hotkey: str, td_pubkey: str) -> bytes:
    """The report_data the document's own fields give, after its fields are
    the ones asked about. Raises ValueError."""
    from fugal_subnet.inference import artifact

    if not isinstance(doc, Mapping) or doc.get("schema") != SCHEMA_ATTESTATION:
        raise ValueError(f"the document is not {SCHEMA_ATTESTATION}")
    if doc.get("hotkey") != hotkey:
        raise ValueError("the document is for another hotkey")
    if doc.get("td_pubkey") != td_pubkey or not _HEX64.fullmatch(td_pubkey):
        raise ValueError("the document is for another TD key")
    version = _VERSION.fullmatch(str(doc.get("relay_version", "")))
    if version is None or int(version.group(1)) != RELAY_MAJOR:
        raise ValueError(f"the relay is not version {RELAY_MAJOR}.x")
    account = artifact.account_of(hotkey)
    if account is None:
        raise ValueError("the hotkey is not an address of this chain")
    expected = report_data(account, bytes.fromhex(td_pubkey),
                           _hex_field(doc, "tls_spki_sha256", 32, 32),
                           _hex_field(doc, "nonce", 16, 64))
    if _hex_field(doc, "report_data", 64, 64) != expected:
        raise ValueError("report_data is not the one the document's fields give")
    return expected


def verify(doc: Mapping, tpm_intermediates, *, hotkey: str, td_pubkey: str,
           approved: Approved, allow_mock: bool = False, collateral_budget=None,
           check_dcap=None) -> Verdict:
    """The verdict on one relay key (module docstring). Never raises.
    `check_dcap(quote_bytes) -> bool` defaults to `tee.attestation.verify_dcap`
    with `collateral_budget`; tests hand in their own."""
    try:
        expected = _binding(doc, hotkey, td_pubkey)
    except ValueError as e:
        return Verdict(False, str(e))
    attestation = doc.get("attestation")
    if not isinstance(attestation, Mapping):
        return Verdict(False, "the document has no attestation")
    if attestation.get("kind") == "mock":
        return Verdict(True, "mock attestation (not on finney)") if allow_mock \
            else Verdict(False, "a mock attestation is not evidence on this chain")
    if attestation.get("kind") != "tdx" or set(attestation) != {"kind", "quote"}:
        return Verdict(False, "the attestation is not a TDX attestation")
    try:
        blob = _hex_field(attestation, "quote", 64, 4 * 1024 * 1024)
    except ValueError as e:
        return Verdict(False, str(e))
    cache_key = hashlib.sha256(b"%s|%s|%s|" % (hotkey.encode(), td_pubkey.encode(), blob)
                               + repr(sorted((b, sorted(a)) for b, a in
                                             approved.entries.items())).encode()).hexdigest()
    cached = _CACHE.get(cache_key)
    if cached is not None and time.monotonic() - cached[0] < CACHE_TTL_S and check_dcap is None:
        return cached[1]
    verdict = _verify_quote(blob, list(tpm_intermediates or ()), expected, approved,
                            collateral_budget, check_dcap)
    if verdict.ok and check_dcap is None:
        _CACHE[cache_key] = (time.monotonic(), verdict)
    return verdict


def _verify_quote(blob: bytes, intermediates: list, expected: bytes, approved: Approved,
                  collateral_budget, check_dcap) -> Verdict:
    from fugal_subnet.tee.attestation import (
        CollateralUnavailable,
        measurement_id,
        parse_quote,
        replay_event_log,
        td_is_debug,
        verify_dcap,
    )
    from fugal_subnet.tee.verify import unwrap_attestation

    try:
        quote_bytes, event_log = unwrap_attestation(blob, extra_certs=intermediates)
        quote = parse_quote(quote_bytes)
    except Exception as e:  # noqa: BLE001 - relay-controlled bytes
        return Verdict(False, f"the attestation does not verify: {type(e).__name__}: {e}")
    tpm_bound = quote_bytes is not blob      # unwrap_attestation verified a TPM half
    if bytes.fromhex(quote.report_data) != expected:
        return Verdict(False, "the quote is not over the document's report_data")
    if td_is_debug(quote):
        return Verdict(False, "the TD runs with the DEBUG attribute")
    try:
        ok = check_dcap(quote_bytes) if check_dcap is not None \
            else verify_dcap(quote_bytes, budget=collateral_budget)
    except CollateralUnavailable as e:
        return Verdict(False, f"DCAP collateral unavailable: {e}", unverifiable=True)
    except ImportError:
        return Verdict(False, "dcap-qvl is not installed: install the tee extra",
                       unverifiable=True)
    except Exception as e:  # noqa: BLE001 - relay-controlled bytes
        return Verdict(False, f"DCAP verification failed: {type(e).__name__}")
    if not ok:
        return Verdict(False, "DCAP verification failed")
    if not event_log:
        return Verdict(False, "no event log, so the application cannot be checked")
    try:
        replayed, events = replay_event_log(event_log, imr=3)
    except ValueError as e:
        return Verdict(False, f"malformed event log: {e}")
    if replayed != quote.rtmr3:
        return Verdict(False, "the event log does not replay to RTMR3")
    compose = events.get("compose-hash", b"").hex()
    base = measurement_id(quote)
    if approved.approves(base, compose):
        return Verdict(True, "approved relay image")
    if compose in approved.composes and tpm_bound \
            and (quote.rtmr1, quote.rtmr2) in PINNED_IMAGE_RTMRS:
        return Verdict(True, "approved relay image on new cloud firmware (firmware grace)",
                       grace_base=base)
    return Verdict(False, f"unapproved relay image: base {base[:16]}..., compose "
                          f"{compose[:16] or '(none)'}...")
