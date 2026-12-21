"""TDX quote v5: a real one from a GCP TDX VM, and the layout's refusals.

The real quote (tests/fixtures/tdx_quote_v5_2026-12-20.json: the bare quote and its RTMR3
event log, no TPM half) is checked against facts that do not come from this parser: its
RTMR3 must equal the replay of its own event log, the compose hash in that log is the VM's,
the measurement is the base measured on that VM at deploy, and report_data is the binding
the VM's answer claimed. Read at v4 offsets, none of them would hold.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from fugal_subnet.tee.attestation import (
    extract_report_data,
    measurement_id,
    parse_quote,
    replay_event_log,
    td_is_debug,
)
from fugal_subnet.tee.runtime import _mock_quote
from fugal_subnet.tee.verify import unwrap_attestation

FIXTURE = Path(__file__).parent / "fixtures" / "tdx_quote_v5_2026-12-20.json"
BASE = "19420d69ab3736d24d2c1009d12b6855bc591e24fc48f1be985389fcac05f10e"
COMPOSE = "a4264d9051e413ffa6aca8d2c31f527cfc4fae0985465223b575812b551dd018"


@pytest.fixture(scope="module")
def real():
    doc = json.loads(FIXTURE.read_text())
    return doc, bytes.fromhex(doc["quote"]), doc["event_log"]


def test_a_bare_v5_quote_passes_through_the_unwrap(real):
    _, q, _ = real
    assert unwrap_attestation(q) == (q, None)


def test_the_real_quote_is_v5_with_a_td_report_1_5(real):
    _, q, _ = real
    assert struct.unpack_from("<HHI", q, 0) == (5, 2, 0x81)  # version, ECDSA-256, TDX
    assert struct.unpack_from("<HI", q, 48) == (3, 648)
    assert parse_quote(q).version == 5


def test_the_real_quote_parses_to_the_relays_measured_identity(real):
    doc, q, events = real
    quote = parse_quote(q)
    assert measurement_id(quote) == BASE
    assert not td_is_debug(quote)
    replayed, seen = replay_event_log(events, imr=3)
    assert replayed == quote.rtmr3
    assert seen["compose-hash"].hex() == COMPOSE
    assert extract_report_data(q).hex() == quote.report_data == doc["report_data"]


def test_v4_offsets_would_misread_the_real_quote(real):
    """Why v5 needs its own layout: at v4 offsets RTMR3 and report_data are shifted."""
    doc, q, events = real
    replayed, _ = replay_event_log(events, imr=3)
    assert q[520:568].hex() != replayed
    assert q[568:632].hex() != doc["report_data"]


def _v5(v4: bytes, body_type: int = 3, tail: bytes = b"\x00" * 64,
        size: int | None = None) -> bytes:
    """A v5 quote holding the same TD report as the v4 quote ``v4``."""
    body = v4[48:632] + (tail if body_type == 3 else b"")
    size = len(body) if size is None else size
    header = bytearray(v4[:48])
    struct.pack_into("<H", header, 0, 5)
    return bytes(header) + struct.pack("<HI", body_type, size) + body + v4[632:]


@pytest.mark.parametrize("body_type", [2, 3])
def test_a_v5_quote_reads_the_same_fields_as_its_v4_twin(body_type):
    v4 = bytearray(_mock_quote(b"r" * 64))
    v4[184:232] = b"m" * 48   # mrtd
    v4[424:472] = b"1" * 48   # rtmr1
    v4[520:568] = b"3" * 48   # rtmr3
    v4 = bytes(v4)
    v5 = _v5(v4, body_type)
    a, b = parse_quote(v4), parse_quote(v5)
    assert b.version == 5
    assert {k: v for k, v in vars(a).items() if k not in ("version", "raw")} == {
        k: v for k, v in vars(b).items() if k not in ("version", "raw")}
    assert extract_report_data(v5) == extract_report_data(v4) == b"r" * 64
    assert measurement_id(a) == measurement_id(b)


@pytest.mark.parametrize("body_type,size", [
    (1, 384),   # an SGX enclave report: not a TD
    (2, 648),   # a size that is not its type's
    (3, 584),
    (4, 648),   # a type the layout does not know
    (0, 0),     # a v4 body labelled version 5 (zeros where the descriptor would be)
])
def test_a_v5_body_that_is_not_a_known_td_report_is_refused(body_type, size):
    v5 = _v5(_mock_quote(b"x" * 64), 3, size=size)
    q = bytearray(v5)
    struct.pack_into("<H", q, 48, body_type)
    with pytest.raises(ValueError, match="v5 body is type"):
        parse_quote(bytes(q))
    with pytest.raises(ValueError, match="v5 body is type"):
        extract_report_data(bytes(q))


def test_a_v4_quote_relabelled_as_v5_is_refused():
    q = bytearray(_mock_quote(b"x" * 64))
    struct.pack_into("<H", q, 0, 5)
    with pytest.raises(ValueError, match="v5 body is type 0 of 0 bytes"):
        parse_quote(bytes(q))


@pytest.mark.parametrize("body_type", [2, 3])
def test_a_v5_quote_that_ends_inside_its_body_is_refused(body_type):
    v5 = _v5(_mock_quote(b"x" * 64), body_type)
    end = 54 + (584 if body_type == 2 else 648)
    parse_quote(v5[:end])
    with pytest.raises(ValueError, match="expected at least"):
        parse_quote(v5[:end - 1])
    with pytest.raises(ValueError, match="expected at least"):
        extract_report_data(v5[:end - 1])


def test_a_td_report_1_5_that_binds_a_service_td_is_refused():
    """MRSERVICETD (body [600:648]) is outside measurement_id; no approved image binds a
    service TD, so a non-zero value is refused rather than ignored."""
    v4 = _mock_quote(b"x" * 64)
    tail = b"\x00" * 16 + b"\x00" * 47 + b"\x01"
    with pytest.raises(ValueError, match="MRSERVICETD is not zero"):
        parse_quote(_v5(v4, 3, tail=tail))
    with pytest.raises(ValueError, match="MRSERVICETD is not zero"):
        extract_report_data(_v5(v4, 3, tail=tail))
    # TEE_TCB_SVN2 (body [584:600]) is a version number, not a binding: any value parses.
    parse_quote(_v5(v4, 3, tail=b"\x10\x01\x0a" + b"\x00" * 61))


def test_the_real_quotes_service_td_field_is_zero(real):
    _, q, _ = real
    assert q[54 + 600:54 + 648] == bytes(48)


def test_a_v5_quote_must_still_be_tdx():
    q = bytearray(_v5(_mock_quote(b"x" * 64)))
    struct.pack_into("<I", q, 4, 0)
    with pytest.raises(ValueError, match="not TDX"):
        parse_quote(bytes(q))
