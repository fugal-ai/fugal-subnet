"""Tests for TEE infrastructure: proof model, attestation, verification."""
from __future__ import annotations

import hashlib
import time

import pytest

from fugal_subnet.tee.attestation import (
    extract_report_data,
    parse_quote,
)
from fugal_subnet.tee.proof import BenchmarkProof, QuestionResult
from fugal_subnet.tee.runtime import MeteringProxy, TEERuntime, _mock_quote
from fugal_subnet.tee.verify import compute_questions_hash, verify_proof


def _make_results(n=5, accuracy=0.8):
    results = []
    for i in range(n):
        results.append(QuestionResult(
            question_id=f"q{i}",
            routed_model="model-a" if i % 2 == 0 else "model-b",
            correct=i < int(n * accuracy),
            cost_usd=0.001,
            response_hash=hashlib.sha256(f"resp{i}".encode()).hexdigest(),
        ))
    return results


def _make_proof(
    results=None,
    nonce="abc123",
    epoch_id="epoch_1",
    source_hash="approved_measurement_1",
    total_cost_usd=None,
    per_model_costs=None,
    hotkey="5TestMinerHotkeyAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
) -> BenchmarkProof:
    """Build an internally consistent, correctly attested proof.

    Overrides are applied BEFORE attestation, so a proof built here is always
    self-consistent — a test that wants to model tampering must mutate the
    returned object, which is exactly what report_data binding then catches.
    """
    if results is None:
        results = _make_results()
    per_model = {}
    for r in results:
        per_model[r.routed_model] = per_model.get(r.routed_model, 0.0) + r.cost_usd
    total = sum(r.cost_usd for r in results)
    proof = BenchmarkProof(
        hotkey=hotkey,
        epoch_id=epoch_id,
        nonce=nonce,
        questions_hash=compute_questions_hash([r.question_id for r in results]),
        weights_hash="deadbeef" * 8,
        source_hash=source_hash,
        results=results,
        total_cost_usd=total if total_cost_usd is None else total_cost_usd,
        per_model_costs=per_model if per_model_costs is None else per_model_costs,
        attestation_quote=b"",
        timestamp=time.time(),
    )
    runtime = TEERuntime(mock=True)
    content_hash_bytes = bytes.fromhex(proof.content_hash())
    proof.attestation_quote = runtime.generate_attestation(content_hash_bytes)
    return proof


def test_proof_construction():
    proof = _make_proof()
    assert proof.n_total == 5
    assert proof.n_correct == 4
    assert proof.accuracy == 0.8


def test_proof_content_hash_deterministic():
    results = _make_results()
    ts = 1000000.0
    p1 = _make_proof(results)
    p1.timestamp = ts
    p2 = _make_proof(results)
    p2.timestamp = ts
    assert p1.content_hash() == p2.content_hash()


def test_proof_serialization_roundtrip():
    proof = _make_proof()
    d = proof.to_dict()
    restored = BenchmarkProof.from_dict(d)
    assert restored.epoch_id == proof.epoch_id
    assert restored.nonce == proof.nonce
    assert restored.n_total == proof.n_total
    assert restored.n_correct == proof.n_correct
    assert abs(restored.total_cost_usd - proof.total_cost_usd) < 1e-10
    assert restored.attestation_quote == proof.attestation_quote
    assert restored.content_hash() == proof.content_hash()


def test_mock_quote_structure():
    data = b"test_report_data_32bytes_padding!"
    quote = _mock_quote(data)
    assert len(quote) >= 632
    parsed = parse_quote(quote)
    assert parsed.version == 4
    assert parsed.tee_type == 0x81
    rd = extract_report_data(quote)
    assert rd[:len(data)] == data


def test_parse_quote_too_short():
    try:
        parse_quote(b"short")
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "bytes" in str(e)


def test_extract_report_data():
    report_data = b"A" * 64
    quote = _mock_quote(report_data)
    extracted = extract_report_data(quote)
    assert extracted == report_data


def test_verify_proof_mock_valid():
    proof = _make_proof()
    gold = {f"q{i}": {"question_id": f"q{i}"} for i in range(5)}
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash=proof.questions_hash,
        expected_nonce=proof.nonce,
        gold_answers=gold,
        mock=True,
    )
    assert result.valid, result.reason


def test_verify_proof_wrong_nonce():
    proof = _make_proof(nonce="correct_nonce")
    gold = {f"q{i}": {"question_id": f"q{i}"} for i in range(5)}
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash=proof.questions_hash,
        expected_nonce="wrong_nonce",
        gold_answers=gold,
        mock=True,
    )
    assert not result.valid
    assert "Nonce mismatch" in result.reason


def test_verify_proof_wrong_questions():
    proof = _make_proof()
    gold = {f"q{i}": {"question_id": f"q{i}"} for i in range(5)}
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash="wrong_hash",
        expected_nonce=proof.nonce,
        gold_answers=gold,
        mock=True,
    )
    assert not result.valid
    assert "Questions hash mismatch" in result.reason


def test_verify_proof_mock_skips_hardware_trust_checks():
    """Mock skips DCAP and approved-image matching — there is no real hardware.

    Everything else still applies: mock is not a bypass, it is the absence of a
    machine to attest. source_hash is set before attestation here, so the proof
    is internally consistent; it is simply not an approved image.
    """
    proof = _make_proof(source_hash="an_unapproved_image")
    gold = {f"q{i}": {"question_id": f"q{i}"} for i in range(5)}
    result = verify_proof(
        proof,
        approved_measurements={"some_other_measurement"},
        expected_questions_hash=proof.questions_hash,
        expected_nonce=proof.nonce,
        gold_answers=gold,
        mock=True,
    )
    assert result.valid, result.reason


def test_post_attestation_tamper_caught_even_in_mock():
    """Editing any attested field after the fact breaks the report_data binding.

    This is enforced in mock too: the structural hash chain costs nothing to
    check and is what makes a local testnet a meaningful rehearsal.
    """
    proof = _make_proof()
    proof.source_hash = "swapped_after_attestation"
    gold = {f"q{i}": {"question_id": f"q{i}"} for i in range(5)}
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash=proof.questions_hash,
        expected_nonce=proof.nonce,
        gold_answers=gold,
        mock=True,
    )
    assert not result.valid
    assert "report_data mismatch" in result.reason


def test_verify_proof_nonmock_rejects_a_synthetic_quote():
    """A mock quote must never verify under --live, whatever the environment.

    This used to assert `pytest.raises(ImportError)`, which tested whether
    dcap-qvl happened to be installed rather than what the code does. It passed
    in CI because the extra was absent and failed on any machine that had it —
    an assertion about the environment wearing the name of an assertion about
    the code.
    """
    # A LOCALLY SOUND proof (priced model, gold, a head bound to the shipped
    # manifest), so that every free check passes and the hardware check is the
    # one that decides. Since 2026-11-02 the local checks run first; with the
    # old factory's unpriced model the rejection would name the head instead.
    from tests.test_unverifiable import GOLD, _proof
    proof = _proof()
    try:
        result = verify_proof(
            proof,
            approved_measurements={"some_other_measurement"},
            expected_questions_hash=proof.questions_hash,
            expected_nonce=proof.nonce,
            gold_answers=GOLD,
            # Required outside mock: a proof not bound to a miner can be
            # relayed. These tests are about hardware checks, so they supply
            # the hotkey their factory used and let the real subject fail.
            expected_hotkey=proof.hotkey,
            head_bytes=proof.head_bytes_for_test,
            mock=False,
        )
    except ImportError:
        # dcap-qvl absent: verification is impossible, so nothing is accepted.
        # Fail-closed is the correct outcome and is what we are asserting.
        return
    assert not result.valid
    assert "DCAP" in result.reason


def test_verify_proof_cost_inconsistency_is_rejected():
    """An internally inconsistent cost report is a rejection, not a warning.

    Understating total_cost_usd raises a miner's thrift score, so treating the
    inconsistency as advisory paid the attacker. Under real attestation every
    figure comes from the same metered image, so this can never legitimately
    fail — if it does, the proof is not what it claims to be.
    """
    results = _make_results()
    proof = _make_proof(results=results, total_cost_usd=0.0001)
    gold = {f"q{i}": {"question_id": f"q{i}"} for i in range(5)}
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash=proof.questions_hash,
        expected_nonce=proof.nonce,
        gold_answers=gold,
        mock=True,
    )
    assert not result.valid
    assert "Cost inconsistency" in result.reason


def test_compute_questions_hash_deterministic():
    ids = ["q3", "q1", "q2"]
    h1 = compute_questions_hash(ids)
    h2 = compute_questions_hash(["q2", "q3", "q1"])
    assert h1 == h2  # Order-independent (sorted internally)


def test_tee_runtime_mock_attestation():
    runtime = TEERuntime(mock=True)
    data = hashlib.sha256(b"test").digest()
    quote = runtime.generate_attestation(data)
    assert len(quote) >= 632
    extracted = extract_report_data(quote)
    assert extracted[:32] == data


def test_metering_proxy_lifecycle():
    proxy = MeteringProxy(port=18299)
    proxy.start()
    assert proxy._server is not None
    assert proxy.total_cost == 0.0
    assert proxy.per_model_costs == {}
    proxy.stop()
    assert proxy._server is None


# --- TEE Attack Tests ---

def test_attack_tampered_proof_after_attestation():
    """A miner that modifies proof fields after attestation should be detected.

    The content_hash in the report_data won't match the tampered proof.
    """
    proof = _make_proof()
    pre_tamper_hash = proof.content_hash()

    # Tamper with a result after attestation was generated
    proof.results[0].correct = not proof.results[0].correct
    post_tamper_hash = proof.content_hash()

    # The content hash must change after tampering
    assert pre_tamper_hash != post_tamper_hash

    # The report_data in the quote was bound to the pre-tamper hash
    report_data = extract_report_data(proof.attestation_quote)
    post_tamper_expected = bytes.fromhex(post_tamper_hash).ljust(64, b"\x00")[:64]

    # report_data should NOT match the tampered proof's content hash
    assert report_data != post_tamper_expected


def test_attack_replayed_old_proof():
    """A miner replaying a proof from a previous epoch (wrong nonce)."""
    proof = _make_proof(nonce="old_epoch_nonce")
    gold = {f"q{i}": {"question_id": f"q{i}"} for i in range(5)}
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash=proof.questions_hash,
        expected_nonce="current_epoch_nonce",
        gold_answers=gold,
        mock=True,
    )
    assert not result.valid
    assert "Nonce mismatch" in result.reason


def test_attack_wrong_question_set():
    """A miner answering a different set of questions than requested."""
    proof = _make_proof()
    gold = {f"q{i}": {"question_id": f"q{i}"} for i in range(5)}
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash="completely_different_hash",
        expected_nonce=proof.nonce,
        gold_answers=gold,
        mock=True,
    )
    assert not result.valid
    assert "Questions hash mismatch" in result.reason


@pytest.mark.parametrize("quote", [
    b"",                                  # empty
    b"\x00" * 8,                          # too short to parse
    b"garbage-that-is-not-a-tdx-quote",   # wrong shape entirely
    b"\xff" * 5000,                       # right size, meaningless content
])
def test_attack_fabricated_attestation(quote):
    """A fabricated quote must REJECT THE MINER and never raise past the caller.

    Named as an attack test but previously asserting only that dcap_qvl was
    missing, so the attack it describes was never attempted. With the library
    present, verify_dcap raises on unparseable bytes — and those bytes come from
    a miner. Unguarded that exception escaped verify_proof, escaped the
    validator's per-miner loop, and was caught by the epoch loop's catch-all,
    abandoning the entire epoch. Any registered hotkey could halt every
    validator on the subnet, every epoch, by returning garbage.
    """
    proof = _make_proof()
    proof.attestation_quote = quote
    gold = {f"q{i}": {"question_id": f"q{i}"} for i in range(5)}
    try:
        result = verify_proof(
            proof,
            approved_measurements={"approved_measurement_1"},
            expected_questions_hash=proof.questions_hash,
            expected_nonce=proof.nonce,
            gold_answers=gold,
            # Required outside mock: a proof not bound to a miner can be
            # relayed. These tests are about hardware checks, so they supply
            # the hotkey their factory used and let the real subject fail.
            expected_hotkey=proof.hotkey,
            mock=False,
        )
    except ImportError:
        return          # no dcap-qvl: fail-closed, nothing accepted
    assert not result.valid, "a fabricated attestation was accepted"


def test_proof_content_hash_changes_on_any_tamper():
    """Any change to proof content must change the content hash."""
    proof = _make_proof()
    original = proof.content_hash()

    # Tamper: change a result
    proof.results[0].correct = not proof.results[0].correct
    assert proof.content_hash() != original

    # Restore and tamper differently
    proof.results[0].correct = not proof.results[0].correct
    assert proof.content_hash() == original  # restored

    proof.total_cost_usd += 0.001
    assert proof.content_hash() != original


# --- Harness unit tests (M3) ---

def test_compute_questions_hash_sorted_order():
    """compute_questions_hash is order-independent (sorted internally)."""
    from fugal_subnet.tee.proof import compute_questions_hash as cqh
    h1 = cqh(["q3", "q1", "q2"])
    h2 = cqh(["q1", "q2", "q3"])
    assert h1 == h2


def test_compute_questions_hash_unique():
    """Different question sets produce different hashes."""
    from fugal_subnet.tee.proof import compute_questions_hash as cqh
    h1 = cqh(["q1", "q2"])
    h2 = cqh(["q1", "q3"])
    assert h1 != h2


def test_cost_consistency_tolerance():
    """Verify M7 fix: relative + absolute cost tolerance."""
    from fugal_subnet.tee.verify import _costs_consistent
    # Small costs: 5% relative tolerance
    assert _costs_consistent(0.005, 0.005)
    assert _costs_consistent(0.005, 0.0055)
    # Large costs: 5% relative tolerance
    assert _costs_consistent(1.0, 1.04)
    assert not _costs_consistent(1.0, 1.06)
    # Absolute floor: $0.001
    assert _costs_consistent(0.0, 0.0005)
    assert not _costs_consistent(0.0, 0.002)


# --- TEE pipeline integration test (M2) ---

def test_tee_verify_then_score_pipeline():
    """End-to-end: make proof → verify → convert to HeadScore."""
    import numpy as np

    from fugal_subnet.tee.proof import compute_questions_hash as cqh

    proof = _make_proof()
    gold = {f"q{i}": {"question_id": f"q{i}"} for i in range(5)}
    expected_qhash = cqh([r.question_id for r in proof.results])

    # Step 1: verify
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash=expected_qhash,
        expected_nonce=proof.nonce,
        gold_answers=gold,
        mock=True,
    )
    assert result.valid, f"verify failed: {result.reason}"

    # Step 2: convert to HeadScore (same as validator._proof_to_head_score)
    from fugal_subnet.head_eval import HeadScore
    n_correct = proof.n_correct
    n_scored = proof.n_total
    total_head_cost = proof.total_cost_usd
    if proof.per_model_costs:
        cheapest = min(proof.per_model_costs.values())
        total_oracle_cost = cheapest * max(len(proof.results), 1)
    else:
        total_oracle_cost = total_head_cost
    cost_efficiency = min(1.0, total_oracle_cost / max(total_head_cost, 1e-10))

    score = HeadScore(
        accuracy=proof.accuracy,
        cost_efficiency=cost_efficiency,
        kl_score=0.0,
        routing_decisions=np.array([0, 1, 0, 1, 0], dtype=np.int32),
        correct_mask=np.array([r.correct for r in proof.results], dtype=bool),
        coverage=1.0,
        n_correct=n_correct,
        n_scored=n_scored,
        total_head_cost=total_head_cost,
        total_oracle_cost=total_oracle_cost,
        total_kl=0.0,
    )
    assert score.accuracy == proof.accuracy
    assert 0.0 <= score.cost_efficiency <= 1.0
    assert score.n_correct == 4
    assert score.n_scored == 5


# --- Binding tests: each covers a hole that was open before hardening ---

def _gold(n=5):
    return {f"q{i}": {"question_id": f"q{i}"} for i in range(n)}


def test_results_must_match_the_assigned_slice():
    """questions_hash is public, so matching it proves nothing on its own.

    A miner can copy the expected hash while grading an easier set of its own
    choosing. Only comparing the result ids against the assigned slice closes it.
    """
    assigned = {f"q{i}" for i in range(5)}
    easy = [
        QuestionResult(f"easy{i}", "model-a", True, 0.001,
                       hashlib.sha256(b"x").hexdigest())
        for i in range(5)
    ]
    proof = _make_proof(results=easy)
    proof.questions_hash = compute_questions_hash(sorted(assigned))
    # Re-attest so only the slice binding, not report_data, is under test.
    proof.attestation_quote = TEERuntime(mock=True).generate_attestation(
        bytes.fromhex(proof.content_hash())
    )
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash=proof.questions_hash,
        expected_nonce=proof.nonce,
        gold_answers={**_gold(), **{f"easy{i}": {} for i in range(5)}},
        expected_question_ids=assigned,
        mock=True,
    )
    assert not result.valid
    assert "does not match the assigned slice" in result.reason


def test_proof_must_run_the_head_committed_on_chain():
    """Commit head A, run head B: the evidence key would otherwise be free."""
    proof = _make_proof()
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash=proof.questions_hash,
        expected_nonce=proof.nonce,
        gold_answers=_gold(),
        expected_weights_hash="cafe" * 16,  # what the chain says
        mock=True,
    )
    assert not result.valid
    assert "Head mismatch" in result.reason


def test_bundled_head_must_hash_to_the_attested_weights_hash():
    proof = _make_proof()
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash=proof.questions_hash,
        expected_nonce=proof.nonce,
        gold_answers=_gold(),
        head_bytes=b"not the head that ran",
        mock=True,
    )
    assert not result.valid
    assert "Bundled head does not match" in result.reason


def test_downloaded_bundle_must_match_the_advertised_hash():
    proof = _make_proof()
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash=proof.questions_hash,
        expected_nonce=proof.nonce,
        gold_answers=_gold(),
        expected_proof_hash="f" * 64,
        mock=True,
    )
    assert not result.valid
    assert "Bundle mismatch" in result.reason


def test_all_bindings_satisfied_verifies():
    """The honest path: every expectation supplied and every one satisfied."""
    head_bytes = b"a real head artifact"
    results = _make_results()
    proof = _make_proof(results=results)
    proof.weights_hash = hashlib.sha256(head_bytes).hexdigest()
    proof.attestation_quote = TEERuntime(mock=True).generate_attestation(
        bytes.fromhex(proof.content_hash())
    )
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash=proof.questions_hash,
        expected_nonce=proof.nonce,
        gold_answers=_gold(),
        expected_question_ids={r.question_id for r in results},
        expected_weights_hash=proof.weights_hash,
        expected_proof_hash=proof.content_hash(),
        head_bytes=head_bytes,
        mock=True,
    )
    assert result.valid, result.reason


def test_measurement_comes_from_the_quote_not_the_proof():
    """The approved-image check must read hardware registers, not a claim.

    An attacker with real TDX hardware produces a genuine Intel-signed quote
    while running modified code. What separates them from an honest miner is
    the measurement register the CPU filled in — so measurement_id must be a
    function of the quote alone.
    """
    from fugal_subnet.tee.attestation import measurement_id

    proof = _make_proof(source_hash="i-claim-to-be-the-approved-image")
    quote = parse_quote(proof.attestation_quote)
    assert measurement_id(quote) != proof.source_hash
    # It is derived purely from the measurement registers.
    assert measurement_id(quote) == measurement_id(parse_quote(proof.attestation_quote))


def _quote_with_registers(rtmr0=b"\x00" * 48, rtmr1=b"\x00" * 48,
                          rtmr2=b"\x00" * 48, rtmr3=b"\x00" * 48):
    """A synthetic v4 quote with the four RTMRs set explicitly."""
    import struct

    q = bytearray(1000)
    struct.pack_into("<H", q, 0, 4)             # version
    struct.pack_into("<I", q, 4, 0x00000081)    # tee_type = TDX
    q[376:424] = rtmr0
    q[424:472] = rtmr1
    q[472:520] = rtmr2
    q[520:568] = rtmr3
    return bytes(q)


def test_measurement_id_ignores_rtmr0_machine_shape():
    """RTMR0 must not change the identity. It is the host's TDVF config —
    CPU count, memory size, device layout — chosen by the cloud provider and
    not by us. Measured on live TDX: the same pinned image on two machine
    shapes yields different RTMR0. Including it forked the approved list by
    instance size while proving nothing about the code. INVARIANTS.md I8.
    """
    from fugal_subnet.tee.attestation import measurement_id

    small = measurement_id(parse_quote(_quote_with_registers(rtmr0=b"\x11" * 48)))
    large = measurement_id(parse_quote(_quote_with_registers(rtmr0=b"\x22" * 48)))
    assert small == large, "measurement_id must not depend on RTMR0"


def test_measurement_id_ignores_rtmr3_application_register():
    """RTMR3 must not change the identity either. It is where the runtime
    identity is extended, and a userspace extend is forgeable on an unlocked
    image — an attacker extends whatever value we expect. Binding it is a
    verification step against a replayed event log, never a term in this hash.
    """
    from fugal_subnet.tee.attestation import measurement_id

    a = measurement_id(parse_quote(_quote_with_registers(rtmr3=b"\x33" * 48)))
    b = measurement_id(parse_quote(_quote_with_registers(rtmr3=b"\x44" * 48)))
    assert a == b, "measurement_id must not depend on RTMR3"


def test_measurement_id_tracks_the_boot_chain():
    """It must still change when the code the image boots changes. RTMR1 is
    the kernel and RTMR2 the cmdline and initrd; a change to either is a
    different runtime and must not pass as the approved one.
    """
    from fugal_subnet.tee.attestation import measurement_id

    base = measurement_id(parse_quote(_quote_with_registers()))
    kernel = measurement_id(parse_quote(_quote_with_registers(rtmr1=b"\x55" * 48)))
    initrd = measurement_id(parse_quote(_quote_with_registers(rtmr2=b"\x66" * 48)))
    assert base != kernel, "a different kernel must be a different identity"
    assert base != initrd, "a different cmdline/initrd must be a different identity"


def test_runtime_identity_is_register_width_and_deterministic():
    """RTMRs are SHA384. A digest of any other width cannot be extended, and
    the value must be reproducible off-hardware so an approved list of it is
    reviewable in a pull request rather than requiring a live quote.
    """
    from fugal_subnet.tee.attestation import runtime_identity

    args = ("a" * 64, "b" * 64, "sha256:" + "c" * 64)
    ident = runtime_identity(*args)
    assert len(bytes.fromhex(ident)) == 48, "RTMR3 needs a 48-byte SHA384 digest"
    assert ident == runtime_identity(*args), "runtime identity must be deterministic"
    # Each component is load-bearing: change any one and the identity moves.
    assert runtime_identity("z" * 64, args[1], args[2]) != ident
    assert runtime_identity(args[0], "z" * 64, args[2]) != ident
    assert runtime_identity(args[0], args[1], "z" * 64) != ident


def test_nothing_writes_rtmr3_from_userspace():
    """The validator replays dstack's RTMR3 log. An extend from the miner's own
    code is not in that log, so it would stop every honest proof replaying.
    Nothing shipped may write a measurement register (the tsm-mr sysfs files,
    or the configfs RTMR interface)."""
    import pathlib

    root = pathlib.Path(__file__).resolve().parent.parent
    writers = [
        str(path.relative_to(root))
        for d in ("fugal_subnet", "neurons", "scripts")
        for path in (root / d).rglob("*.py")
        if any(m in path.read_text()
               for m in ("tdx_guest/measurements", "rtmr3:sha384", "/tsm/rtmr"))
    ]
    assert writers == []


def test_parse_quote_rejects_non_tdx():
    import struct
    bad = bytearray(_mock_quote(b"x" * 64))
    struct.pack_into("<I", bad, 4, 0x0)  # tee_type: not TDX
    with pytest.raises(ValueError, match="not TDX"):
        parse_quote(bytes(bad))


def test_parse_quote_rejects_other_versions():
    """The field offsets are known for v4 and v5 only (tests/test_tdx_quote_v5.py).
    A v4 body labelled 5 has no v5 body descriptor, so it is refused too: read at
    v5 offsets it would yield shifted, wrong registers."""
    import struct
    for version in (3, 6):
        bad = bytearray(_mock_quote(b"x" * 64))
        struct.pack_into("<H", bad, 0, version)
        with pytest.raises(ValueError, match="Unsupported quote version"):
            parse_quote(bytes(bad))
    bad = bytearray(_mock_quote(b"x" * 64))
    struct.pack_into("<H", bad, 0, 5)
    with pytest.raises(ValueError, match="v5 body is type 0"):
        parse_quote(bytes(bad))


def test_parse_quote_rejects_a_quote_shorter_than_the_td_report():
    """A quote that ends inside the TD report would yield truncated fields."""
    quote = _mock_quote(b"x" * 64)
    parse_quote(quote[:632])                      # header + full report: parses
    with pytest.raises(ValueError, match="expected at least 632"):
        parse_quote(quote[:631])
    with pytest.raises(ValueError, match="too short"):
        extract_report_data(quote[:631])


def _with_debug_bit(quote: bytes) -> bytes:
    q = bytearray(quote)
    q[168] |= 0x01                                # TDATTRIBUTES bit 0: DEBUG
    return bytes(q)


def test_td_is_debug_reads_bit_0_of_td_attributes():
    from fugal_subnet.tee.attestation import td_is_debug

    quote = _mock_quote(b"x" * 64)
    assert not td_is_debug(parse_quote(quote))
    assert td_is_debug(parse_quote(_with_debug_bit(quote)))
    # Another attribute bit alone (SEPT_VE_DISABLE, bit 28, set on real GCP
    # TDs) is not DEBUG.
    q = bytearray(quote)
    q[171] |= 0x10
    assert not td_is_debug(parse_quote(bytes(q)))


def test_verify_proof_refuses_a_debug_td():
    """Checked in every mode: it costs nothing and needs no hardware."""
    proof = _make_proof()
    gold = {f"q{i}": {"question_id": f"q{i}"} for i in range(5)}
    kw = dict(approved_measurements={"approved_measurement_1"},
              expected_questions_hash=proof.questions_hash,
              expected_nonce=proof.nonce, gold_answers=gold, mock=True)
    assert verify_proof(proof, **kw).valid
    proof.attestation_quote = _with_debug_bit(proof.attestation_quote)
    result = verify_proof(proof, **kw)
    assert not result.valid and "DEBUG TD" in result.reason


# --- runtime identity in the approved list (I8) --------------------------------

def test_parse_approved_accepts_bare_and_paired_entries():
    """A bare base is the pre-existing behaviour and must keep working."""
    from fugal_subnet.tee.verify import parse_approved

    parsed = parse_approved(["base1", "base2:app_a", "base2:app_b", " base3 "])
    assert parsed["base1"] == set()                      # nothing required of RTMR3
    assert parsed["base2"] == {"app_a", "app_b"}         # transition window: two approved
    assert "base3" in parsed                             # whitespace tolerated
    assert not parse_approved(["", "   "])


def test_rtmr3_is_replayed_not_compared():
    """The register never holds the value written to it.

    RTMR = SHA384(RTMR || input) from 48 zero bytes at boot, measured on live
    TDX. A verifier comparing RTMR3 to the identity directly would reject every
    honest miner, so this pins the replay.
    """
    import hashlib

    from fugal_subnet.tee.attestation import expected_rtmr3, replay_rtmr, runtime_identity

    identity = runtime_identity("src", "pool", "grader", "https://openrouter.ai/api/v1")
    assert expected_rtmr3(identity) != identity, "compared instead of replayed"
    assert expected_rtmr3(identity) == hashlib.sha384(
        bytes(48) + bytes.fromhex(identity)
    ).hexdigest()
    assert replay_rtmr([]) == "00" * 48
    # Order is load-bearing: two extends are not commutative.
    other = runtime_identity("other", "pool", "grader", "")
    assert replay_rtmr([identity, other]) != replay_rtmr([other, identity])


def test_replay_rejects_wrong_width_extends():
    from fugal_subnet.tee.attestation import replay_rtmr

    with pytest.raises(ValueError, match="SHA384"):
        replay_rtmr(["00" * 32])          # a SHA256 digest is the wrong width


def test_approved_entry_with_app_identity_binds_rtmr3():
    """A paired entry must reject a TD whose RTMR3 replays from something else.

    Advisory in trust terms until the image is locked — an attacker on an
    unlocked filesystem extends whatever is expected — but the machinery has to
    exist and be correct before locking the image can make it evidence.
    """
    from fugal_subnet.tee.attestation import runtime_identity
    from fugal_subnet.tee.verify import parse_approved

    honest = runtime_identity("src", "pool", "grader", "https://openrouter.ai/api/v1")
    substituted = runtime_identity("src", "pool", "grader", "http://127.0.0.1:8799")
    assert honest != substituted, "the upstream must change the identity"

    parsed = parse_approved([f"base:{honest}"])
    assert parsed["base"] == {honest}
    assert substituted not in parsed["base"]


# --- dstack event log replay (I8) ---------------------------------------------

def _ev(name, payload_hex, imr=3, version=2):
    from fugal_subnet.tee.attestation import dstack_event_digest
    return {
        "imr": imr, "event_type": 0x08000001, "event": name,
        "event_payload": payload_hex,
        "digest": dstack_event_digest(name, bytes.fromhex(payload_hex), version),
    }


def test_dstack_event_digest_matches_their_canonical_form():
    """dstack's own test vector, reproduced without a JCS library.

    json.dumps with sorted keys and no whitespace equals RFC 8785 for this
    object shape only — flat, ASCII keys, string and small-int values. The
    shortcut is safe here and is documented as conditional in the function.
    """
    import hashlib
    import json

    from fugal_subnet.tee.attestation import dstack_event_digest

    canonical = json.dumps(
        {"name": "compose-hash", "payload": "abcd", "type": 134217729},
        sort_keys=True, separators=(",", ":"),
    )
    assert canonical == '{"name":"compose-hash","payload":"abcd","type":134217729}'
    assert dstack_event_digest("compose-hash", bytes.fromhex("abcd")) == (
        hashlib.sha384(canonical.encode()).hexdigest()
    )


def test_replay_filters_to_the_register_and_keeps_order():
    from fugal_subnet.tee.attestation import replay_event_log

    log = [
        _ev("kernel", "aa", imr=1),          # different register, must be ignored
        _ev("compose-hash", "abcd"),
        _ev("instance-id", "beef"),
    ]
    rtmr3, seen = replay_event_log(log, imr=3)
    assert set(seen) == {"compose-hash", "instance-id"}

    # Extends are not commutative. A verifier that sorted the log would let a
    # miner rearrange it to reach a chosen register value.
    reordered = [log[0], log[2], log[1]]
    assert replay_event_log(reordered, imr=3)[0] != rtmr3


def test_changing_the_compose_hash_changes_the_register():
    """The property the whole scheme rests on: different app, different RTMR3."""
    from fugal_subnet.tee.attestation import replay_event_log

    a = [_ev("compose-hash", "aaaa"), _ev("instance-id", "beef")]
    b = [_ev("compose-hash", "bbbb"), _ev("instance-id", "beef")]
    assert replay_event_log(a)[0] != replay_event_log(b)[0]


def test_replay_rejects_a_relabelled_payload():
    """The exploit the digest binding closes: keep every genuine digest and
    rewrite the compose-hash PAYLOAD to an approved value. The chain of digests
    still reproduces RTMR3, so a replay that only checks the register believes
    the relabelled field. The digest must bind the (name, payload) it travels
    with, in either dstack encoding."""
    from fugal_subnet.tee.attestation import replay_event_log

    for version in (1, 2):
        honest = [_ev("compose-hash", "abcd", version=version),
                  _ev("instance-id", "beef", version=version)]
        rtmr3, seen = replay_event_log(honest)
        assert seen["compose-hash"].hex() == "abcd"
        forged = [dict(honest[0], event_payload="ab" * 32), honest[1]]
        with pytest.raises(ValueError, match="does not bind"):
            replay_event_log(forged)
        renamed = [dict(honest[0], event="instance-id"), honest[1]]
        with pytest.raises(ValueError, match="does not bind"):
            replay_event_log(renamed)
    # A mixed-encoding log is fine: each event binds in its own encoding.
    mixed = [_ev("compose-hash", "abcd", version=1), _ev("instance-id", "beef", version=2)]
    assert replay_event_log(mixed)[1]["compose-hash"].hex() == "abcd"


def test_replay_refuses_a_repeated_name():
    """The initrd extends compose-hash once, before any container runs. A
    second event under the same name is the application's, so a log that
    carries two is refused rather than read either way, in both encodings."""
    from fugal_subnet.tee.attestation import replay_event_log

    for version in (1, 2):
        log = [_ev("compose-hash", "abcd", version=version),
               _ev("instance-id", "beef", version=version),
               _ev("compose-hash", "dead", version=version)]
        with pytest.raises(ValueError, match="repeats the name 'compose-hash'"):
            replay_event_log(log)
        assert replay_event_log(log[:2])[1]["compose-hash"].hex() == "abcd"
    # Every name, not only compose-hash.
    with pytest.raises(ValueError, match="repeats the name 'instance-id'"):
        replay_event_log([_ev("instance-id", "beef"), _ev("instance-id", "beef")])


def _colon_compose_hash():
    """A sha256 compose hash whose first byte is ':', found by varying the
    compose, as a miner can for its own compose (about 1 try in 256)."""
    i = 0
    while True:
        h = hashlib.sha256(b'{"compose": %d}' % i).digest()
        if h[0] == ord(":"):
            return h
        i += 1


def test_replay_refuses_a_name_that_resplits_a_digest():
    """The v1 encoding joins type, name and payload with ':', so a compose
    hash that starts with ':' lets the genuine compose-hash digest be read as
    the name 'compose-hash:' over the rest. The real event then no longer
    carries its name, and a later extend under 'compose-hash' would be the
    only one. A name may not contain ':', so every digest has one reading."""
    from fugal_subnet.tee.attestation import replay_event_log, replay_rtmr

    mine = _colon_compose_hash()
    genuine = [_ev("compose-hash", mine.hex(), version=1),
               _ev("instance-id", "beef", version=1),
               _ev("compose-hash", "ab" * 32, version=1)]
    resplit = [dict(genuine[0], event="compose-hash:", event_payload=mine[1:].hex()),
               genuine[1], genuine[2]]
    # Same digests, so the same register: only the name rule tells them apart.
    rtmr3 = replay_rtmr([e["digest"] for e in genuine])
    assert replay_rtmr([e["digest"] for e in resplit]) == rtmr3
    with pytest.raises(ValueError, match="is not an event name"):
        replay_event_log(resplit)
    # Anywhere in the name, in either encoding: a ':' inside the payload
    # moves the split point just as well as one at its start.
    for version in (1, 2):
        with pytest.raises(ValueError, match="is not an event name"):
            replay_event_log([_ev("compose-hash:x", "beef", version=version)])
    # Names are an allow-list: empty, non-ASCII, whitespace and other
    # separators are refused in both encodings, before the digest is checked.
    for bad in ("", "compose hash", "compose-hash\u00e9", "compose/hash", "x" * 65):
        for version in (1, 2):
            with pytest.raises(ValueError, match="is not an event name"):
                replay_event_log([_ev(bad, "beef", version=version)])
    for good in ("compose-hash", "boot-mr-done", "os_image.hash2", "x" * 64):
        replay_event_log([_ev(good, "beef")])
    # The v2 (JSON) encoding has no such split: the digest itself refuses it.
    v2 = _ev("compose-hash", mine.hex(), version=2)
    with pytest.raises(ValueError, match="does not bind"):
        replay_event_log([dict(v2, event="compose-hash2", event_payload=mine[1:].hex())])


def test_event_log_must_reproduce_the_quote_before_it_is_read():
    """The log comes from a miner. Replaying it is the only reason to believe it.

    A log naming an approved compose-hash but not reproducing the register the
    CPU signed must be rejected outright — reading the field first and checking
    the replay afterwards would trust attacker-supplied data.
    """
    from fugal_subnet.tee.attestation import replay_event_log

    honest = [_ev("compose-hash", "abcd"), _ev("instance-id", "beef")]
    real_rtmr3, _ = replay_event_log(honest)

    # A forged log that claims the same approved app but a different chain.
    forged = [_ev("compose-hash", "abcd"), _ev("instance-id", "0bad")]
    forged_rtmr3, events = replay_event_log(forged)
    assert events["compose-hash"].hex() == "abcd"      # the claim looks right
    assert forged_rtmr3 != real_rtmr3                  # the chain does not


def test_a_fresh_td_starts_from_zero():
    """Measured on hardware: a GCP confidential VM stop/start yields a new TD
    with RTMR3 cleared, so a miner cannot accumulate extends across restarts to
    walk the register to a chosen value."""
    from fugal_subnet.tee.attestation import replay_rtmr

    assert replay_rtmr([]) == "00" * 48


@pytest.mark.parametrize("override, reason", [
    ({"total_cost_usd": 0.5}, "per-question sum"),
    ({"per_model_costs": {"model-a": 0.004, "model-b": 0.5}}, "per-model sum"),
])
def test_attested_costs_must_reconcile(override, reason):
    """Under real attestation the proxy produces every cost figure, so figures
    that disagree mean the proof is not what it claims. Built and attested
    with the inconsistency, so report_data binding passes and only the cost
    check can refuse it. (Planting a no-op for the per-model check survived the
    whole suite and every attack suite; the per-question one only the TEE
    attack suite caught.)"""
    proof = _make_proof(**override)
    result = verify_proof(
        proof,
        approved_measurements={"approved_measurement_1"},
        expected_questions_hash=proof.questions_hash,
        expected_nonce=proof.nonce,
        gold_answers={f"q{i}": {"question_id": f"q{i}"} for i in range(5)},
        mock=True,
    )
    assert not result.valid
    assert "Cost inconsistency" in result.reason and reason in result.reason
