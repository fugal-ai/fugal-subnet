"""Mechanism 1 (inference): the validator's weights for a second mechanism.

What must hold while no inference score exists: on a subnet with two or more
mechanisms every epoch's mechanism-1 weight goes to the router's burn UID,
once per epoch however often the epoch is retried; on a subnet with one
mechanism nothing is sent; and nothing here can fail, delay or read the
router's epoch (docs/INVARIANTS.md, "Mechanism 1"). The chain facts these
tests encode (per-mechanism `LastUpdate`, the storage index, what the SDK's
`set_weights` reads) were measured on a subtensor v493 local chain,
2026-11-22.
"""
import ast
import importlib.util
import json
import pathlib
import shutil
from types import SimpleNamespace

import pytest

from fugal_subnet import inference
from fugal_subnet.inference import mech1, scoring
from fugal_subnet.inference.scoring import InferenceEpoch, burn_everything, weight_vector

NETUID = 70
MECH1 = 4096 + NETUID
HOTKEY = "5Validator"
BPE = 360
EPOCH = 100
BOUNDARY = EPOCH * BPE          # 36000
DEADLINE = (EPOCH + 1) * BPE - 5


# ------------------------------------------------------------------ the scorer --

def _epoch(burn_uid=0):
    return InferenceEpoch(netuid=NETUID, epoch_index=EPOCH, boundary_block=BOUNDARY, burn_uid=burn_uid)


def test_until_a_score_exists_everything_burns():
    assert burn_everything(_epoch(burn_uid=7)) == {7: 1.0}
    assert weight_vector(burn_everything(_epoch(7)), 7) == ([7], [1.0])


def test_what_is_not_earned_goes_to_the_burn_uid():
    uids, weights = weight_vector({40: 0.25, 12: 0.125}, burn_uid=0)
    assert uids == [0, 12, 40]
    assert weights == [0.625, 0.125, 0.25]
    assert sum(weights) == 1.0


def test_a_scored_burn_uid_keeps_its_score_and_takes_the_remainder():
    assert weight_vector({0: 0.1, 5: 0.4}, burn_uid=0) == ([0, 5], [0.6, 0.4])


def test_more_than_the_whole_is_scaled_down_and_nothing_burns():
    uids, weights = weight_vector({3: 1.5, 9: 0.5}, burn_uid=0)
    assert uids == [3, 9]
    assert weights == [0.75, 0.25]


def test_no_scores_and_zero_scores_burn_everything():
    assert weight_vector({}, burn_uid=4) == ([4], [1.0])
    assert weight_vector({9: 0.0}, burn_uid=4) == ([4], [1.0])


@pytest.mark.parametrize("scores", [{3: -0.1}, {3: float("nan")}, {3: float("inf")},
                                    {-1: 0.5}, {1.5: 0.5}, {True: 0.5}])
def test_a_weight_that_is_not_a_share_of_emission_is_refused(scores):
    with pytest.raises(ValueError):
        weight_vector(scores, burn_uid=0)


def test_a_burn_uid_that_is_not_a_uid_is_refused():
    with pytest.raises(ValueError):
        weight_vector({}, burn_uid=-1)


# ------------------------------------------------------------------- the chain --

class Chain:
    """A subnet as mechanism 1 sees it. Records every read and every submit."""

    def __init__(self, count=2, block=BOUNDARY + 200, uid=3, commit_reveal=True,
                 last_update=None, rate_limit=100, submit_ok=True, lands=True):
        self.count, self.block, self.uid = count, block, uid
        self.commit_reveal, self.rate_limit = commit_reveal, rate_limit
        # storage index -> per-UID LastUpdate, as the chain keeps it
        self.last_update = {NETUID: [0, 0, 0, BOUNDARY + 190]} | (last_update or {})
        self.submit_ok, self.lands = submit_ok, lands
        self.reads, self.submits = [], []
        self.raise_on = None

    def _read(self, what):
        self.reads.append(what)
        if self.raise_on == what:
            raise ConnectionError("socket closed")

    def get_mechanism_count(self, netuid):
        self._read("mechanism_count")
        return self.count

    def get_current_block(self):
        self._read("block")
        return self.block

    def get_uid_for_hotkey_on_subnet(self, hotkey, netuid):
        self._read(("uid", hotkey, netuid))
        return self.uid

    def query_subtensor(self, name, params=None):
        self._read((name, tuple(params)))
        return SimpleNamespace(value=list(self.last_update.get(params[0], [])))

    def weights_rate_limit(self, netuid):
        self._read("rate_limit")
        return self.rate_limit

    def commit_reveal_enabled(self, netuid):
        self._read("commit_reveal")
        return self.commit_reveal

    def set_weights(self, *a, **k):          # mechanism 0's entry point: never ours
        raise AssertionError("mechanism 1 must not call subtensor.set_weights")


WALLET = SimpleNamespace(hotkey=SimpleNamespace(ss58_address=HOTKEY))


@pytest.fixture
def chain(monkeypatch, tmp_path):
    c = Chain()

    def submit(subtensor, wallet, netuid, uids, weights, *, commit_reveal):
        c.submits.append((netuid, list(uids), list(weights), commit_reveal))
        if c.lands:
            row = c.last_update.setdefault(MECH1, [])
            row.extend([0] * (c.uid + 1 - len(row)))
            row[c.uid] = c.block + 1
        return c.submit_ok, "" if c.submit_ok else "Custom error: 1010"

    monkeypatch.setattr(mech1, "submit", submit)
    c.log_dir = str(tmp_path)
    return c


def step(chain, burn_uid=0, **kw):
    kw.setdefault("epoch_index", EPOCH)
    kw.setdefault("boundary_block", BOUNDARY)
    kw.setdefault("deadline_block", DEADLINE)
    kw.setdefault("resolve_burn_uid", lambda: burn_uid)
    kw.setdefault("enabled", True)
    kw.setdefault("log_dir", chain.log_dir)
    return inference.epoch_step(chain, WALLET, NETUID, **kw)


def _log(chain):
    path = pathlib.Path(chain.log_dir) / "inference.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_the_storage_index_is_the_sdks():
    from bittensor.utils import get_mechid_storage_index

    for netuid in (0, 1, 70, 4095):
        for mechid in (0, 1, 2, 7):
            assert mech1.storage_index(netuid, mechid) == get_mechid_storage_index(netuid, mechid)
    assert mech1.storage_index(NETUID, inference.INFERENCE_MECHID) == MECH1


def test_one_mechanism_sends_nothing_and_resolves_nothing(chain):
    chain.count = 1

    def never():
        raise AssertionError("the burn UID is not needed on a one-mechanism subnet")

    out = step(chain, resolve_burn_uid=never)
    assert out.status == mech1.SINGLE_MECHANISM and not out.submitted
    assert chain.submits == [] and chain.reads == ["mechanism_count"]
    assert _log(chain) == []                      # silent: this is every epoch today


def test_two_mechanisms_burn_all_of_mechanism_1(chain):
    out = step(chain, burn_uid=0)
    assert out.status == mech1.SET and out.submitted
    assert chain.submits == [(NETUID, [0], [1.0], True)]
    assert (out.uids, out.weights, out.commit_reveal) == ((0,), (1.0,), True)
    assert out.mechanism_count == 2 and out.epoch_index == EPOCH
    (line,) = _log(chain)
    assert line["status"] == "set" and line["uids"] == [0] and line["weights"] == [1.0]


def test_the_burn_uid_is_the_one_the_router_resolved(chain):
    step(chain, burn_uid=41)
    assert chain.submits == [(NETUID, [41], [1.0], True)]


def test_a_subnet_without_commit_reveal_gets_a_direct_set(chain):
    chain.commit_reveal = False
    assert step(chain).commit_reveal is False
    assert chain.submits == [(NETUID, [0], [1.0], False)]


def test_a_retried_epoch_submits_once(chain):
    assert step(chain).status == mech1.SET
    chain.block += 3
    again = step(chain)
    assert again.status == mech1.ALREADY_SET and not again.submitted
    assert len(chain.submits) == 1
    # and a restart has nothing to remember: the chain is the record
    assert step(chain).status == mech1.ALREADY_SET


def test_the_next_epoch_submits_again(chain):
    step(chain)
    chain.block = BOUNDARY + BPE + 200
    out = step(chain, epoch_index=EPOCH + 1, boundary_block=BOUNDARY + BPE,
               deadline_block=DEADLINE + BPE)
    assert out.status == mech1.SET and len(chain.submits) == 2


def test_it_reads_mechanism_1s_last_update_not_the_routers(chain):
    # The router's weights went in 10 blocks ago (mechanism 0's LastUpdate):
    # the SDK's set_weights would refuse to submit. Mechanism 1 has its own.
    assert chain.last_update[NETUID][chain.uid] == chain.block - 10
    assert step(chain).status == mech1.SET
    asked = [r for r in chain.reads if isinstance(r, tuple) and r[0] == "LastUpdate"]
    assert asked and all(r == ("LastUpdate", (MECH1,)) for r in asked)


def test_a_mechanism_whose_last_update_is_empty_or_short_reads_as_never(chain):
    for row in ([], [5]):                          # just created; shorter than the UID table
        chain.last_update[MECH1] = row
        assert mech1.last_update_block(chain, NETUID, 1, chain.uid) == 0
    chain.last_update[MECH1] = []
    assert step(chain).status == mech1.SET


def test_a_submission_inside_the_chains_rate_limit_is_not_attempted(chain):
    chain.last_update[MECH1] = [0, 0, 0, BOUNDARY - 20]      # late in the previous epoch
    chain.block = BOUNDARY + 50
    out = step(chain)
    assert out.status == mech1.RATE_LIMITED and chain.submits == []
    chain.block = BOUNDARY + 80                               # exactly the limit later
    assert step(chain).status == mech1.SET


def test_nothing_is_submitted_after_the_epochs_deadline(chain):
    chain.block = DEADLINE + 1
    out = step(chain)
    assert out.status == mech1.PAST_DEADLINE and chain.submits == []
    chain.block = DEADLINE - mech1.START_GUARD_BLOCKS
    assert step(chain).status == mech1.SET


def test_no_step_starts_too_close_to_the_epochs_end_to_finish_inside_its_budget(chain):
    """A step may take its whole budget: one started later than the guard
    before the deadline could still be running when the router's next epoch
    begins, so it is not started. One started at the guard ends, at the
    latest, at the deadline: five blocks before the next boundary."""
    assert mech1.START_GUARD_BLOCKS * mech1.BLOCK_TIME_S >= mech1.STEP_BUDGET_S
    assert DEADLINE + 5 == BOUNDARY + BPE                    # the router's next epoch
    chain.block = DEADLINE - mech1.START_GUARD_BLOCKS + 1
    out = step(chain)
    assert out.status == mech1.PAST_DEADLINE and chain.submits == []
    assert "budget" in out.detail and not out.retry
    chain.block = DEADLINE - mech1.START_GUARD_BLOCKS
    assert step(chain).status == mech1.SET


def test_the_uid_is_looked_up_by_hotkey_every_epoch(chain):
    # A UID trim renumbers the UIDs that survive it.
    chain.uid = 200
    step(chain)
    assert ("uid", HOTKEY, NETUID) in chain.reads
    assert chain.last_update[MECH1][200] == chain.block + 1


def test_an_unregistered_hotkey_submits_nothing(chain):
    chain.uid = None
    out = step(chain)
    assert out.status == mech1.NOT_REGISTERED and chain.submits == []


def test_an_unresolvable_burn_uid_submits_nothing_and_does_not_raise(chain):
    def refuse():
        raise RuntimeError("Could not read the subnet owner hotkey at block 36000")

    out = step(chain, resolve_burn_uid=refuse)
    assert out.status == mech1.FAILED and "subnet owner hotkey" in out.detail
    assert chain.submits == []
    assert _log(chain)[-1]["status"] == "failed"


@pytest.mark.parametrize("read", ["mechanism_count", "block", "rate_limit", "commit_reveal",
                                  ("uid", HOTKEY, NETUID), ("LastUpdate", (MECH1,))])
def test_a_failed_chain_read_never_raises_and_never_submits(chain, read):
    chain.raise_on = read
    out = step(chain)
    assert out.status == mech1.FAILED and "ConnectionError" in out.detail
    assert chain.submits == []


def test_a_scorer_that_fails_or_misbehaves_burns_everything(chain):
    def broken(epoch):
        raise KeyError("no probe data")

    assert step(chain, scorer=broken, burn_uid=9).status == mech1.SET
    chain.last_update[MECH1] = []
    assert step(chain, scorer=lambda e: {5: float("nan")}, burn_uid=9).status == mech1.SET
    assert [s[1:3] for s in chain.submits] == [([9], [1.0]), ([9], [1.0])]


def test_a_scorer_decides_the_vector_and_the_rest_burns(chain):
    out = step(chain, scorer=lambda e: {17: 0.25, 30: 0.25}, burn_uid=0)
    assert out.status == mech1.SET
    assert chain.submits == [(NETUID, [0, 17, 30], [0.5, 0.25, 0.25], True)]


def test_a_refused_submission_is_reported_not_raised(chain):
    chain.submit_ok, chain.lands = False, False
    out = step(chain)
    assert out.status == mech1.FAILED and "1010" in out.detail and not out.submitted
    assert len(chain.submits) == 1                 # one attempt, no retry loop


def test_a_submission_that_landed_despite_an_error_counts(chain):
    chain.submit_ok, chain.lands = False, True
    out = step(chain)
    assert out.status == mech1.SET and "is on chain" in out.detail


def test_a_reported_success_the_chain_does_not_show_is_a_failure(chain):
    chain.submit_ok, chain.lands = True, False
    out = step(chain)
    assert out.status == mech1.FAILED and "LastUpdate" in out.detail


def test_switched_off_it_touches_nothing(chain):
    out = step(chain, enabled=False)
    assert out.status == mech1.DISABLED and chain.reads == [] and chain.submits == []


def test_the_switch_defaults_to_on(monkeypatch, chain):
    from fugal_subnet import config

    assert config.INFERENCE_MECH1_ENABLED is True
    monkeypatch.setattr(config, "INFERENCE_MECH1_ENABLED", False)
    assert step(chain, enabled=None).status == mech1.DISABLED


def test_the_switch_is_in_no_digest_mechanism_0_publishes():
    """Mechanism 1's variables are classified, in two lists of their own
    (consensus inputs, operational) that neither consensus section hashes:
    adding a mechanism-1 name moves no digest (tests/test_consensus_v4_frozen.py
    pins the v4 section's bytes)."""
    from fugal_subnet import config, consensus_v4, consensus_v5

    assert config.OPERATIONAL_ENV_VARS_MECH1 == (
        "FUGAL_INFERENCE_MECH1", "FUGAL_INFERENCE_SCORER", "FUGAL_INFERENCE_LEDGER_URL",
        "FUGAL_INFERENCE_LEDGER_KEYS")
    assert config.CONSENSUS_ENV_INPUTS_MECH1 == (
        "FUGAL_INFERENCE_TEE_MEASUREMENTS", "FUGAL_INFERENCE_LEDGER_ON_BLOCK",
        "FUGAL_INFERENCE_LEDGER_OFF_BLOCK", "FUGAL_INFERENCE_RECEIPTS_ON_BLOCK")
    mech1 = set(config.OPERATIONAL_ENV_VARS_MECH1) | set(config.CONSENSUS_ENV_INPUTS_MECH1)
    for label in ("CONSENSUS_ENV_VARS", "CONSENSUS_ENV_INPUTS", "OPERATIONAL_ENV_VARS",
                  "CONSENSUS_ENV_INPUTS_V5", "OPERATIONAL_ENV_VARS_V5"):
        assert not mech1 & set(getattr(config, label)), label
    # those two lists and no third one
    assert sorted(n for n in vars(config) if n.endswith("_MECH1") and "_ENV_" in n) == [
        "CONSENSUS_ENV_INPUTS_MECH1", "OPERATIONAL_ENV_VARS_MECH1"]
    assert tuple(_safety().MECH1_ENV_LISTS) == ("CONSENSUS_ENV_INPUTS_MECH1",
                                                "OPERATIONAL_ENV_VARS_MECH1")
    for section in (consensus_v4.section(), consensus_v5.section()):
        text = json.dumps(section, sort_keys=True)
        assert "MECH1" not in text and "fugal_subnet.inference" not in text
        assert "FUGAL_INFERENCE_" not in text
    assert consensus_v4.problems() == []           # and every constant here is classified


MISCLASSIFIED = {
    "the switch in a list the v4 section hashes": (
        "OPERATIONAL_ENV_VARS", "FUGAL_INFERENCE_MECH1", "which a mechanism-0 digest covers"),
    "the relay list in the router's consensus inputs": (
        "CONSENSUS_ENV_INPUTS", "FUGAL_INFERENCE_TEE_MEASUREMENTS",
        "which a mechanism-0 digest covers"),
    "a new inference variable in a list the v5 section hashes": (
        "CONSENSUS_ENV_INPUTS_V5", "FUGAL_INFERENCE_LEDGER_URL",
        "belongs in CONSENSUS_ENV_INPUTS_MECH1 or OPERATIONAL_ENV_VARS_MECH1"),
    "a new mechanism-1 variable among the consensus variables": (
        "CONSENSUS_ENV_VARS", "FUGAL_MECH1_SHARE",
        "belongs in CONSENSUS_ENV_INPUTS_MECH1 or OPERATIONAL_ENV_VARS_MECH1"),
    "one variable in both mechanism-1 lists": (
        "CONSENSUS_ENV_INPUTS_MECH1", "FUGAL_INFERENCE_MECH1", "not both"),
    "a third mechanism-1 list": (
        "CONSENSUS_ENV_VARS_MECH1", "FUGAL_INFERENCE_SOMETHING",
        "is a mechanism-1 environment list nothing reads"),
}


@pytest.mark.parametrize("case", sorted(MISCLASSIFIED))
def test_the_check_catches_a_misclassified_mechanism_1_variable(case, monkeypatch):
    """Both mechanism-1 lists are recognised, and nothing else is: a
    mechanism-1 variable anywhere a mechanism-0 digest reaches, in both
    lists, or in a list of its own is refused."""
    from fugal_subnet import config

    label, name, expected = MISCLASSIFIED[case]
    monkeypatch.setattr(config, label, tuple(getattr(config, label, ())) + (name,), raising=False)
    errors = []
    _safety().check_mechanism_1_isolated(errors)
    assert any(expected in e for e in errors), errors


def test_the_check_catches_a_registered_mechanism_1_list(monkeypatch):
    from fugal_subnet import consensus_v4, consensus_v5

    for registry, label, listed in ((consensus_v4.REGISTERED, "consensus_v4", "CONSENSUS_ENV_INPUTS_MECH1"),
                                    (consensus_v5.REGISTERED, "consensus_v5", "OPERATIONAL_ENV_VARS_MECH1")):
        with monkeypatch.context() as m:
            m.setitem(registry, "fugal_subnet.config",
                      tuple(registry.get("fugal_subnet.config", ())) + (listed,))
            errors = []
            _safety().check_mechanism_1_isolated(errors)
        assert any(f"{label}.REGISTERED registers fugal_subnet.config:{listed}" in e
                   for e in errors), errors


def test_a_report_that_cannot_be_written_or_logged_is_not_raised(chain, monkeypatch, tmp_path):
    blocker = tmp_path / "a-file"
    blocker.write_text("not a directory")
    assert step(chain, log_dir=str(blocker / "logs")).status == mech1.SET

    def boom(*a, **k):
        raise RuntimeError("the log handler is broken")

    monkeypatch.setattr(mech1.logger, "info", boom)
    monkeypatch.setattr(mech1.logger, "warning", boom)
    chain.last_update[MECH1] = []
    assert step(chain).status == mech1.SET
    chain.raise_on = "mechanism_count"
    assert step(chain).status == mech1.FAILED


def test_no_failure_pays_a_miner(chain):
    """Whatever fails, the only vectors mechanism 1 ever submits are the
    scorer's own or all-burn: a failure before the submission sends nothing,
    and a failed scorer sends {burn UID: 1.0}."""
    def broken(epoch):
        raise RuntimeError("the scorer is broken")

    reads = ["mechanism_count", "block", "rate_limit", "commit_reveal",
             ("uid", HOTKEY, NETUID), ("LastUpdate", (MECH1,))]
    for read in reads:
        chain.raise_on = read
        for scorer in (burn_everything, broken, lambda e: {17: 1.0}):
            assert step(chain, scorer=scorer, burn_uid=9).status == mech1.FAILED
    assert chain.submits == []
    chain.raise_on = None

    def unresolved():
        raise RuntimeError("no owner hotkey")

    assert step(chain, scorer=lambda e: {17: 1.0}, resolve_burn_uid=unresolved).status == mech1.FAILED
    assert chain.submits == []
    for scorer in (broken, lambda e: {17: -1.0}, lambda e: {17: float("nan")}, lambda e: None,
                   lambda e: {"17": 1.0}, lambda e: [(17, 1.0)]):
        chain.last_update[MECH1] = []
        step(chain, scorer=scorer, burn_uid=9)
    assert chain.submits and all(s[1:3] == ([9], [1.0]) for s in chain.submits)


def test_mechanism_0_is_never_read_or_written(chain):
    step(chain)
    step(chain)
    assert ("LastUpdate", (NETUID,)) not in chain.reads
    assert all(s[0] == NETUID for s in chain.submits)       # set_weights would have raised


# ------------------------------------------------- the real submit, SDK patched --

@pytest.mark.parametrize("commit_reveal", [True, False])
def test_submit_sends_mechid_1_through_the_sdks_own_extrinsic(monkeypatch, commit_reveal):
    from bittensor.core.extrinsics import weights as sdk
    from bittensor.core.settings import version_as_int

    calls = []

    def record(name):
        def extrinsic(**kw):
            calls.append((name, kw))
            return True, "ok"
        return extrinsic

    monkeypatch.setattr(sdk, "commit_timelocked_weights_extrinsic", record("commit"))
    monkeypatch.setattr(sdk, "set_weights_extrinsic", record("set"))
    chain = Chain()
    assert mech1.submit(chain, WALLET, NETUID, [0], [1.0], commit_reveal=commit_reveal) == (True, "ok")
    ((name, kw),) = calls
    assert name == ("commit" if commit_reveal else "set")
    assert (kw["netuid"], kw["mechid"], kw["uids"], kw["weights"]) == (NETUID, 1, [0], [1.0])
    assert kw["subtensor"] is chain and kw["wallet"] is WALLET
    assert kw["version_key"] == version_as_int
    assert kw["wait_for_inclusion"] is True and kw["wait_for_finalization"] is True
    if commit_reveal:
        assert kw["block_time"] == 12.0            # finney's, as for mechanism 0


def test_the_sdks_extrinsics_still_take_what_submit_passes():
    """bittensor is pinned, but these two functions are called directly
    rather than through `subtensor.set_weights`, so hold their signatures."""
    import inspect

    from bittensor.core.extrinsics.weights import (
        commit_timelocked_weights_extrinsic,
        set_weights_extrinsic,
    )

    commit = set(inspect.signature(commit_timelocked_weights_extrinsic).parameters)
    direct = set(inspect.signature(set_weights_extrinsic).parameters)
    shared = {"subtensor", "wallet", "netuid", "mechid", "uids", "weights", "version_key",
              "period", "wait_for_inclusion", "wait_for_finalization"}
    assert shared | {"block_time"} <= commit
    assert shared <= direct


# ------------------------------------------------------- the validator's hook --

ROOT = pathlib.Path(__file__).resolve().parents[1]
VALIDATOR = ROOT / "neurons" / "validator.py"


def _safety():
    spec = importlib.util.spec_from_file_location(
        "check_safety_invariants", ROOT / "scripts" / "check_safety_invariants.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_hook_passes_the_routers_burn_uid_and_deadline(monkeypatch):
    from neurons import validator

    seen = {}

    def epoch_step(subtensor, wallet, netuid, **kw):
        seen.update(kw, args=(subtensor, wallet, netuid))

    monkeypatch.setattr(inference, "epoch_step", epoch_step)
    asked = []
    monkeypatch.setattr(validator, "resolve_burn_uid",
                        lambda *a: asked.append(a) or 7)
    took, retry = validator._inference_step("chain", "wallet", NETUID, BOUNDARY, "metagraph",
                                            True, EPOCH, BPE)
    assert isinstance(took, float) and took >= 0.0
    assert retry is None                           # an outcome it cannot read: not asked again
    assert seen["args"] == ("chain", "wallet", NETUID)
    assert (seen["epoch_index"], seen["boundary_block"]) == (EPOCH, BOUNDARY)
    assert seen["deadline_block"] == validator._weights_deadline(EPOCH, BPE) == DEADLINE
    assert asked == []                             # resolved only when a submission is due
    assert seen["resolve_burn_uid"]() == 7
    assert asked == [("chain", NETUID, BOUNDARY, "metagraph", True)]


def test_the_hook_never_raises(monkeypatch):
    from neurons import validator

    def boom(*a, **k):
        raise RuntimeError("mechanism 1 is broken")

    args = ("chain", "wallet", NETUID, BOUNDARY, "metagraph", True, EPOCH, BPE)
    monkeypatch.setattr(inference, "epoch_step", boom)
    assert validator._inference_step(*args)[0] >= 0.0
    # nor when its own report of the failure fails, nor without a clock
    monkeypatch.setattr(validator.logger, "warning", boom)
    assert validator._inference_step(*args)[0] >= 0.0
    monkeypatch.setattr(validator, "time", SimpleNamespace(monotonic=boom))
    assert validator._inference_step(*args) == (0.0, None)


def test_the_hook_survives_a_package_that_does_not_import(monkeypatch):
    import sys

    import fugal_subnet
    from neurons import validator

    monkeypatch.setitem(sys.modules, "fugal_subnet.inference", None)   # import raises
    monkeypatch.delattr(fugal_subnet, "inference", raising=False)
    took, retry = validator._inference_step("chain", "wallet", NETUID, BOUNDARY, "metagraph",
                                            True, EPOCH, BPE)
    assert took >= 0.0 and retry is None


def _hook_with_the_shipped_step(chain, monkeypatch, tmp_path):
    """The validator's start-up check and its hook, on the step and the
    configuration this release ships (no `enabled`, `scorer` or `log_dir`
    passed: the switch, the scorer selection and the log directory are the
    release's own). Returns the hook's answer."""
    from fugal_subnet import epoch_logger
    from neurons import validator

    monkeypatch.setattr(epoch_logger, "EPOCH_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(validator, "resolve_burn_uid", lambda *a: 0)
    validator._warn_if_mechanism_1_off_while_paying()
    return validator._inference_step(chain, WALLET, NETUID, BOUNDARY, "metagraph", True,
                                     EPOCH, BPE)


def test_a_one_mechanism_subnet_logs_nothing_about_mechanism_1(chain, monkeypatch, tmp_path,
                                                               caplog):
    """Every epoch on finney until the owner adds the second mechanism: the
    release's validator says nothing at warning level or above about it, at
    start or at the end of an epoch, and writes no mechanism-1 log."""
    import logging

    chain.count = 1
    caplog.set_level(logging.DEBUG)
    took, retry = _hook_with_the_shipped_step(chain, monkeypatch, tmp_path)
    assert took >= 0.0 and retry is None and chain.submits == []
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []
    assert not (tmp_path / "inference.jsonl").exists()


def test_a_second_mechanism_gets_burn_only_weights_with_the_shipped_configuration(
        chain, monkeypatch, tmp_path, caplog):
    """The same hook once the mechanism count is 2: with nothing configured
    (the release sets no ledger block or key) it submits the burn vector,
    once, and warns about nothing. The loop around the hook is not run here:
    the in-process loop world's 10-block epochs leave no block inside the
    step's start guard; the Docker rehearsal (`--scenario inference_mech1`)
    runs the loop on a local chain."""
    import logging

    caplog.set_level(logging.DEBUG)
    took, retry = _hook_with_the_shipped_step(chain, monkeypatch, tmp_path)
    assert took >= 0.0 and retry is None
    assert chain.submits == [(NETUID, [0], [1.0], True)]
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []
    (line,) = [json.loads(x) for x in (tmp_path / "inference.jsonl").read_text().splitlines()]
    assert line["status"] == "set" and line["uids"] == [0] and "burn-only" in line["detail"]


def test_a_failed_router_epoch_steps_mechanism_1_once_per_epoch():
    """The step after a failed router epoch: not when the epoch succeeded
    (the epoch's own end ran it), not before the boundary and the metagraph
    were read, and once per epoch however often the router's epoch fails."""
    from neurons.validator import _inference_due_after_failure as due

    assert not due(False, (EPOCH, BOUNDARY), None)
    assert not due(True, None, None)
    assert due(True, (EPOCH, BOUNDARY), None)
    assert due(True, (EPOCH, BOUNDARY), EPOCH - 1)
    assert not due(True, (EPOCH, BOUNDARY), EPOCH)
    assert due(True, (EPOCH + 1, BOUNDARY + BPE), EPOCH)


# ------------------------------------------- asked again from the loop's wait --

def _outcome(status, **kw):
    return mech1.Outcome(status, "", epoch_index=EPOCH, **kw)


def test_only_a_not_yet_outcome_is_asked_again():
    again = {mech1.PENDING, mech1.DEFERRED, mech1.FAILED, mech1.RATE_LIMITED}
    for status in again | {mech1.SET, mech1.ALREADY_SET, mech1.SINGLE_MECHANISM, mech1.DISABLED,
                           mech1.PAST_DEADLINE, mech1.NOT_REGISTERED}:
        assert _outcome(status).retry is (status in again), status


def test_a_pending_epoch_is_asked_again_from_the_wait_until_it_is_set(monkeypatch):
    """The hook hands back what the loop's wait needs to ask again (the
    epoch, its boundary, its metagraph, when), and nothing once the step has
    submitted or can no longer submit for that epoch."""
    from neurons import validator

    answers = iter([mech1.PENDING, mech1.DEFERRED, mech1.SET])
    seen = []

    def epoch_step(subtensor, wallet, netuid, **kw):
        seen.append((kw["epoch_index"], kw["boundary_block"]))
        return _outcome(next(answers))

    monkeypatch.setattr(inference, "epoch_step", epoch_step)
    args = ("chain", "wallet", NETUID, BOUNDARY, "metagraph", True, EPOCH, BPE)
    _took, retry = validator._inference_step(*args)
    assert retry[:3] == (EPOCH, BOUNDARY, "metagraph")
    assert not validator._inference_retry_due(retry)            # not at once: an interval
    assert validator._inference_retry_due(retry[:3] + (retry[3] - 61,))
    assert not validator._inference_retry_due(None)
    _took, retry = validator._inference_step("chain", "wallet", NETUID, retry[1], retry[2], True,
                                             retry[0], BPE)
    assert retry is not None
    _took, retry = validator._inference_step("chain", "wallet", NETUID, retry[1], retry[2], True,
                                             retry[0], BPE)
    assert retry is None
    assert seen == [(EPOCH, BOUNDARY)] * 3


def test_the_interval_between_asks_from_the_wait(monkeypatch):
    from neurons import validator

    monkeypatch.setattr(inference, "epoch_step", lambda *a, **k: _outcome(mech1.PENDING))
    clock = iter([100.0, 105.0])
    monkeypatch.setattr(validator, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    _took, retry = validator._inference_step("chain", "wallet", NETUID, BOUNDARY, "metagraph",
                                             True, EPOCH, BPE)
    # sixty seconds (five blocks) from when this ask ended
    assert retry[3] == 165.0


def test_asked_again_after_the_cutoff_it_burns_exactly_once(monkeypatch, chain):
    """The wait asks again until the epoch is set; the step's own record (the
    chain's LastUpdate for mechanism 1) makes every later ask a no-op."""
    from neurons import validator

    chain.last_update[MECH1] = []
    cutoff = BOUNDARY + 300                  # until then the scorer answers "not yet"
    real = inference.epoch_step

    def epoch_step(subtensor, wallet, netuid, **kw):
        if chain.block < cutoff:
            return _outcome(mech1.PENDING)
        return real(subtensor, wallet, netuid, scorer=burn_everything, enabled=True,
                    log_dir=chain.log_dir, **kw)

    monkeypatch.setattr(inference, "epoch_step", epoch_step)
    monkeypatch.setattr(validator, "resolve_burn_uid", lambda *a: 0)
    retry = (EPOCH, BOUNDARY, "metagraph", 0.0)
    statuses = []
    for block in range(BOUNDARY + 200, DEADLINE + 20, 5):
        chain.block = block
        if retry is not None:
            _took, retry = validator._inference_step(chain, WALLET, NETUID, retry[1], retry[2],
                                                     True, retry[0], BPE)
            statuses.append(retry is None)
    assert chain.submits == [(NETUID, [0], [1.0], True)]       # once
    assert statuses[-1] is True and statuses.count(True) == 1
    # and asked again anyway (a restart, a second wait), nothing more is sent
    monkeypatch.setattr(inference, "epoch_step", real)
    chain.block = DEADLINE - mech1.START_GUARD_BLOCKS
    assert step(chain).status == mech1.ALREADY_SET
    assert len(chain.submits) == 1


# ------------------------------------------------------------ the time budget --

def _wait_for_the_step_left_running():
    worker = mech1._left_running
    if worker is not None:
        worker.join(10)
        assert not worker.is_alive()


def test_a_chain_read_that_hangs_gives_up_inside_the_budget(chain):
    """The whole step has one budget. Past it the call answers "pending" and
    returns; the step left running submits nothing, and no second step starts
    beside it."""
    import threading
    import time

    gate = threading.Event()
    real = chain.get_current_block

    def hangs():
        gate.wait(30)
        return real()

    chain.get_current_block = hangs
    started = time.monotonic()
    out = step(chain, budget_s=0.3)
    took = time.monotonic() - started
    try:
        assert out.status == mech1.PENDING and out.retry and "budget" in out.detail
        assert took < 2.0
        reads = len(chain.reads)
        again = step(chain, budget_s=0.3)
        assert again.status == mech1.PENDING and "still running" in again.detail
        assert len(chain.reads) == reads                     # nothing started beside it
    finally:
        gate.set()
        _wait_for_the_step_left_running()
    assert chain.submits == []                               # out of time: never sent
    assert step(chain).status == mech1.SET                   # and the next ask works


def test_the_hook_returns_inside_the_budget_when_the_step_hangs(monkeypatch, chain):
    """What the router's loop waits for is the budget, not the chain."""
    import threading
    import time

    from neurons import validator

    gate = threading.Event()
    real = chain.weights_rate_limit

    def hangs(netuid):
        gate.wait(30)
        return real(netuid)

    chain.weights_rate_limit = hangs
    chain.last_update[MECH1] = []
    monkeypatch.setattr(mech1, "STEP_BUDGET_S", 0.3)
    monkeypatch.setattr(validator, "resolve_burn_uid", lambda *a: 0)
    from fugal_subnet import config
    monkeypatch.setattr(config, "INFERENCE_MECH1_ENABLED", True)
    started = time.monotonic()
    took, retry = validator._inference_step(chain, WALLET, NETUID, BOUNDARY, "metagraph", True,
                                            EPOCH, BPE)
    try:
        assert time.monotonic() - started < 2.0 and took < 2.0
        assert retry is not None and retry[:2] == (EPOCH, BOUNDARY)
    finally:
        gate.set()
        _wait_for_the_step_left_running()
    assert chain.submits == []


def test_the_budget_is_less_than_the_waits_it_runs_in():
    assert 0 < mech1.STEP_BUDGET_S <= 90
    assert mech1.START_GUARD_BLOCKS == -(-int(mech1.STEP_BUDGET_S) // int(mech1.BLOCK_TIME_S))


# --------------------------------------------------------- the emergency switch --

def _log_lines(tmp_path, *records):
    path = tmp_path / "inference.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return str(tmp_path)


def test_the_outcome_records_the_burn_uid(chain):
    step(chain, burn_uid=4)
    assert _log(chain)[-1]["burn_uid"] == 4


def test_switched_off_while_a_paying_vector_is_in_force_warns_at_start(tmp_path):
    """Off leaves the last submitted vector in force on chain. If that vector
    pays miners, the validator says so at start, and names the switch that
    stops the paying."""
    from neurons.validator import _mechanism_1_switch_warning as warning

    paying = _log_lines(tmp_path, {"status": "set", "uids": [0], "weights": [1.0], "burn_uid": 0},
                        {"status": "pending", "uids": []},
                        {"status": "set", "uids": [0, 12], "weights": [60000, 5535],
                         "burn_uid": 0, "block": 9612400})
    text = warning(False, paying)
    assert text and "FUGAL_INFERENCE_SCORER=burn" in text and "keeps paying" in text
    assert warning(True, paying) is None                      # on: the next step decides


@pytest.mark.parametrize("records", [
    [],
    [{"status": "set", "uids": [0], "weights": [1.0], "burn_uid": 0}],
    [{"status": "set", "uids": [7], "weights": [65535], "burn_uid": 7}, {"status": "failed"}],
    [{"status": "set", "uids": [3], "weights": [1.0]}],       # written before the burn UID was
    ["not json", {"status": "already_set"}],
])
def test_no_warning_when_the_last_vector_burns_or_none_was_sent(tmp_path, records):
    from neurons.validator import _mechanism_1_switch_warning as warning

    path = tmp_path / "inference.jsonl"
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n"
                            for r in records), encoding="utf-8")
    assert warning(False, str(tmp_path)) is None
    assert warning(False, str(tmp_path / "missing")) is None


def test_main_checks_the_switch_at_start():
    tree = ast.parse(VALIDATOR.read_text(encoding="utf-8"))
    (main,) = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main"]
    loop = next(n for n in ast.walk(main) if isinstance(n, ast.While))
    calls = [n for n in ast.walk(main) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "_warn_if_mechanism_1_off_while_paying"]
    assert len(calls) == 1 and calls[0].lineno < loop.lineno


def test_mechanism_1_is_outside_mechanism_0_in_this_tree():
    """The shape check_safety_invariants holds: who imports the package,
    what it imports, where `main` calls the step, and that no mechanism-1
    name is in a digest."""
    errors = []
    _safety().check_mechanism_1_isolated(errors)
    assert errors == []


def _tree(tmp_path):
    """A copy of the two source trees the shape check reads."""
    for rel in ("fugal_subnet", "neurons"):
        shutil.copytree(ROOT / rel, tmp_path / rel,
                        ignore=shutil.ignore_patterns("__pycache__", "*.gz", "*.npz", "*.npy"))
    return tmp_path


def _edit(root, rel, old, new, count=1):
    path = root / rel
    text = path.read_text(encoding="utf-8")
    assert text.count(old) >= count, (rel, old)
    path.write_text(text.replace(old, new, count), encoding="utf-8")


CALL = """                _took, inference_retry = _inference_step(
                    subtensor, wallet, netuid, boundary_block, metagraph, live, epoch_index,
                    blocks_per_epoch, schedule=schedule_tracker)
"""
CALL_EARLY = CALL.replace("schedule=schedule_tracker)", "schedule=schedule_tracker, settle=True)")
PLANTED = {
    "a router module imports the package": (
        "fugal_subnet/rewards.py", None,
        "\nfrom fugal_subnet.inference import scoring as _s  # noqa\n", "imports fugal_subnet.inference"),
    "a router module imports it by name": (
        "fugal_subnet/payout.py", None,
        "\nimport importlib\n_m = importlib.import_module('fugal_subnet.inference.mech1')\n",
        "imports fugal_subnet.inference"),
    "the validator imports it at module level": (
        "neurons/validator.py", None, "\nfrom fugal_subnet import inference  # noqa\n",
        "outside _inference_step"),
    "the package reads the router's scoring": (
        "fugal_subnet/inference/scoring.py", None, "\nfrom fugal_subnet import rewards  # noqa\n",
        "imports fugal_subnet.rewards"),
    "the relay reads the router's scoring": (
        "fugal_subnet/inference/relay/receipt.py", None,
        "\nfrom fugal_subnet import rewards  # noqa\n", "imports fugal_subnet.rewards"),
    "the relay reads what only the validator's side may": (
        "fugal_subnet/inference/relay/upstreams.py", None,
        "\nfrom fugal_subnet import chain_reads  # noqa\n", "imports fugal_subnet.chain_reads"),
    "the relay imports the validator's side of the package": (
        "fugal_subnet/inference/relay/keys.py", None,
        "\nfrom fugal_subnet.inference import ledger_scorer  # noqa\n",
        "imports fugal_subnet.inference: the relay"),
    "the validator's side imports the relay": (
        "fugal_subnet/inference/scoring.py", None,
        "\nfrom fugal_subnet.inference.relay import contract  # noqa\n",
        "imports fugal_subnet.inference.relay: mechanism 1"),
    "the validator's side reads the sealed channel": (
        "fugal_subnet/inference/pool.py", None,
        "\nfrom fugal_subnet.tee import provision  # noqa\n", "imports fugal_subnet.tee: mechanism 1"),
    "a module the relay reads imports the relay": (
        "fugal_subnet/tee/provision.py", None,
        "\nfrom fugal_subnet.inference.relay import keys  # noqa\n",
        "imports fugal_subnet.inference: mechanism 0"),
    "the package calls mechanism 0's set_weights": (
        "fugal_subnet/inference/mech1.py", None,
        "\n\ndef _wrong(subtensor):\n    return subtensor.set_weights(mechid=1)\n", ".set_weights()"),
    "the step moves ahead of the no-proof epoch's save": (
        "neurons/validator.py", ("                last_epoch_index = epoch_index\n",
                                 CALL + "                last_epoch_index = epoch_index\n"),
        None, "before the router's epoch is saved"),
    "a call site is dropped": (
        "neurons/validator.py", ("                # Mechanism 1 (inference): after the epoch is "
                                 "committed.\n" + CALL, ""), None, "it must be 2, 1, 1 and 1"),
    "the early step is dropped": (
        "neurons/validator.py", ("            if mech1_early:\n" + CALL_EARLY,
                                 "            if mech1_early:\n                pass\n"),
        None, "it must be 2, 1, 1 and 1"),
    "the early step moves ahead of the router's weights": (
        "neurons/validator.py", ("            # --- SET WEIGHTS ---\n",
                                 "            if mech1_early:\n" + CALL
                                 + "            # --- SET WEIGHTS ---\n"),
        None, "before the router's weights are submitted"),
    "the wait's step loses its guard": (
        "neurons/validator.py", ("                if _inference_retry_due(inference_retry):\n",
                                 "                if True:\n"), None, "it must be 2, 1, 1 and 1"),
    "the wait's step moves out of the wait branch": (
        "neurons/validator.py", ("                time.sleep(max(0.0, 30 - waited))\n"
                                 "                continue\n",
                                 "                time.sleep(max(0.0, 30 - waited))\n"
                                 "                continue\n"
                                 "            if _inference_retry_due(inference_retry):\n"
                                 "                waited, inference_retry = _inference_step(\n"
                                 "                    subtensor, wallet, netuid, inference_retry[1],"
                                 " inference_retry[2],\n"
                                 "                    live, inference_retry[0], blocks_per_epoch,"
                                 " schedule=schedule_tracker)\n"),
        None, "inside the loop's wait for the next epoch"),
    "the wait's step drops the schedule": (
        "neurons/validator.py", ("                        live, inference_retry[0], blocks_per_epoch,"
                                 " schedule=schedule_tracker)\n",
                                 "                        live, inference_retry[0], blocks_per_epoch)\n"),
        None, "without `schedule=schedule_tracker`"),
    "a committed step is handed another schedule": (
        "neurons/validator.py", (CALL, CALL.replace("schedule=schedule_tracker", "schedule=None")),
        None, "without `schedule=schedule_tracker`"),
}


@pytest.mark.parametrize("case", sorted(PLANTED))
def test_the_shape_check_catches(case, tmp_path):
    rel, swap, append, expected = PLANTED[case]
    root = _tree(tmp_path)
    if swap is not None:
        _edit(root, rel, *swap)
    if append is not None:
        with open(root / rel, "a", encoding="utf-8") as f:
            f.write(append)
    errors = []
    _safety().check_mechanism_1_isolated(errors, root=root)
    assert any(expected in e for e in errors), errors


def test_the_relay_has_an_import_list_of_its_own():
    """The relay is a separate program (a mechanism-1 miner's TDX VM), so the
    check holds it to its own list and the validator's side to another: what
    the relay may read of the sealed channel the validator's side may not, and
    the reverse. The list is what the relay's image test sees it load."""
    safety = _safety()
    spec = importlib.util.spec_from_file_location(
        "relay_image_test", ROOT / "tests" / "test_inference_relay_image.py")
    image = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(image)
    assert set(safety.MECH1_RELAY_MAY_IMPORT) == image.MAY_IMPORT
    assert not any(m == safety.MECH1_PACKAGE or m.startswith(safety.MECH1_PACKAGE + ".")
                   for m in safety.MECH1_RELAY_MAY_IMPORT)
    assert not any(m.startswith(safety.MECH1_RELAY_PACKAGE) for m in safety.MECH1_MAY_IMPORT)
    # the sealed channel is the relay's to read, the chain and the epoch id the scorer's
    only_relay = set(safety.MECH1_RELAY_MAY_IMPORT) - set(safety.MECH1_MAY_IMPORT)
    assert only_relay == {"fugal_subnet", "fugal_subnet.tee", "fugal_subnet.tee.dstack_client",
                          "fugal_subnet.tee.provision", "fugal_subnet.tee.runtime"}
    for module in ("fugal_subnet.chain_reads", "fugal_subnet.benchmarks.slicer",
                   "fugal_subnet.tee.verify", "fugal_subnet.epoch_logger"):
        assert module in safety.MECH1_MAY_IMPORT
        assert module not in safety.MECH1_RELAY_MAY_IMPORT


def test_the_step_inside_the_epochs_try_is_caught(tmp_path):
    """The failed-epoch step belongs after the `try`: inside it, an exception
    it follows would skip it, and one it precedes would be the router's."""
    root = _tree(tmp_path)
    src = (root / "neurons" / "validator.py").read_text(encoding="utf-8")
    start = src.index("        waited = 0.0\n        if _inference_due_after_failure(")
    end = src.index("        if once:\n            break\n", start)
    block = src[start:end]
    moved = "".join(("    " + line if line.strip() else line)
                    for line in block.splitlines(keepends=True))
    anchor = "            if head_publisher is not None:\n                head_publisher.publish(epoch_index)\n"
    assert src.count(anchor) == 1
    src = src[:start] + "        waited = 0.0\n" + src[end:]
    src = src.replace(anchor, anchor + moved)
    (root / "neurons" / "validator.py").write_text(src, encoding="utf-8")
    ast.parse(src)
    errors = []
    _safety().check_mechanism_1_isolated(errors, root=root)
    assert any("must follow the epoch's try" in e for e in errors), errors


def test_importing_the_validator_does_not_import_mechanism_1():
    """The hook imports the package when it runs, never at module load: a
    package that failed to import could not stop the validator starting."""
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-c",
         "import sys; import neurons.validator; "
         "print(sorted(m for m in sys.modules if m.startswith('fugal_subnet.inference')))"],
        capture_output=True, text=True, cwd=str(ROOT), timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "[]"


def test_scoring_is_pure():
    """A scorer is tested without a chain: scoring.py imports no I/O."""
    tree = ast.parse(pathlib.Path(scoring.__file__).read_text(encoding="utf-8"))
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
               {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert imported <= {"__future__", "math", "collections.abc", "dataclasses"}


# ------------------------------------------------- the local-chain rehearsal --

def _rehearsal():
    spec = importlib.util.spec_from_file_location(
        "dress_rehearsal_inference_under_test", ROOT / "scripts" / "dress_rehearsal_inference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_rehearsal_scenario_is_wired_into_the_driver():
    """`--scenario inference_mech1` exists, is not part of "all", runs on its
    own pinned chain image and calls the scenario this tree ships."""
    src = (ROOT / "scripts" / "dress_rehearsal.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    (choices,) = [k.value for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and any(isinstance(a, ast.Constant) and a.value == "--scenario" for a in n.args)
                  for k in n.keywords if k.arg == "choices"]
    assert "inference_mech1" in ast.literal_eval(choices)
    (everything,) = [n.body for n in ast.walk(tree) if isinstance(n, ast.IfExp)
                     and "args.scenario == 'all'" in ast.unparse(n.test)]
    assert "inference_mech1" not in ast.literal_eval(everything)
    assert "dress_rehearsal_inference.scenario_inference_mech1(" in src
    assert 'CHAIN_IMAGE_MECH1 if args.scenario\n' in src and "@sha256:" in src
    module = _rehearsal()
    assert callable(module.scenario_inference_mech1) and module.S == "inference_mech1"


def test_the_rehearsal_reads_what_the_step_writes(tmp_path, chain):
    """The scenario's rows read the step's own log and the storage index the
    step uses; held here so a rename on one side fails without Docker."""
    module = _rehearsal()
    assert module.STRIDE == mech1.STORAGE_INDEX_STRIDE
    chain.log_dir = str(tmp_path / "val1_mech1")
    assert step(chain, burn_uid=0).status == mech1.SET
    (line,) = module._inference_lines("val1_mech1", str(tmp_path))
    assert (line["status"], line["uids"], line["weights"], line["commit_reveal"],
            line["mechanism_count"]) == ("set", [0], [1.0], True, 2)
    assert module._inference_lines("val2_mech1", str(tmp_path)) == []
    assert module._ints([1, {"bits": 7}, "3"]) == [1, 7, 3] and module._ints(None) == []
    assert module._both([{"ok": True}, {"ok": 1}], "ok") and not module._both([{"ok": True}, {}], "ok")


def test_the_early_step_asks_again_until_the_answer_is_final(monkeypatch):
    """v0.13.1: the early step (settle=True) is followed by the wait for the next
    boundary, after which the loop enters the next epoch at once, so the wait's
    retry never ran and a "not yet" was dropped (a follower set no mechanism-1
    weights). It now asks again until the answer is final; the other calls do not."""
    from neurons import validator

    answers = [SimpleNamespace(retry=True), SimpleNamespace(retry=True),
               SimpleNamespace(retry=False)]
    calls, slept = [], []
    monkeypatch.setattr(inference, "epoch_step",
                        lambda *a, **k: calls.append(k) or answers[len(calls) - 1])
    chain = SimpleNamespace(get_current_block=lambda: BOUNDARY + 200)
    args = (chain, "wallet", NETUID, BOUNDARY, "metagraph", True, EPOCH, BPE)
    _took, retry = validator._inference_step(*args, settle=True, sleep=slept.append)
    assert len(calls) == 3 and retry is None and slept == [60.0, 60.0]

    calls.clear()
    _took, retry = validator._inference_step(*args, sleep=slept.append)
    assert len(calls) == 1 and retry is not None        # the wait's retry, as before


def test_the_early_step_stops_asking_at_the_deadline(monkeypatch):
    from neurons import validator

    calls = []
    monkeypatch.setattr(inference, "epoch_step",
                        lambda *a, **k: calls.append(k) or SimpleNamespace(retry=True))
    blocks = iter([DEADLINE - 40, DEADLINE - 10])
    chain = SimpleNamespace(get_current_block=lambda: next(blocks))
    _took, retry = validator._inference_step(chain, "wallet", NETUID, BOUNDARY, "metagraph",
                                             True, EPOCH, BPE, settle=True,
                                             sleep=lambda s: None)
    assert len(calls) == 2 and retry is not None


def test_the_early_step_makes_one_ask_at_the_cutoff_and_stops(monkeypatch):
    """v0.15.0: the loop is bounded by the ledger's cutoff, not the deadline: the ask
    at or after the cutoff is the final one (the scorer answers all-burn there)."""
    from fugal_subnet.inference import ledger_scorer
    from neurons import validator

    cutoff = DEADLINE - ledger_scorer.CUTOFF_BLOCKS
    calls = []
    monkeypatch.setattr(inference, "epoch_step",
                        lambda *a, **k: calls.append(k) or SimpleNamespace(retry=True))
    blocks = iter([cutoff - 10, cutoff + 1, cutoff + 6, cutoff + 11])
    chain = SimpleNamespace(get_current_block=lambda: next(blocks))
    slept = []
    validator._inference_step(chain, "wallet", NETUID, BOUNDARY, "metagraph", True, EPOCH,
                              BPE, settle=True, sleep=slept.append)
    assert len(calls) == 3 and len(slept) == 2           # first, before, at the cutoff


def test_the_early_step_never_asks_near_the_next_boundary(monkeypatch):
    """However long the ledger stays "not yet", the loop ends before the router's read of
    the next menu at the boundary (MECH1_SETTLE_MARGIN_BLOCKS), and in at most an epoch."""
    from neurons import validator

    calls = []
    monkeypatch.setattr(inference, "epoch_step",
                        lambda *a, **k: calls.append(k) or SimpleNamespace(retry=True))
    nxt = (EPOCH + 1) * BPE
    chain = SimpleNamespace(get_current_block=lambda: nxt - validator.MECH1_SETTLE_MARGIN_BLOCKS)
    validator._inference_step(chain, "wallet", NETUID, BOUNDARY, "metagraph", True, EPOCH,
                              BPE, settle=True, sleep=lambda s: None)
    assert len(calls) == 1


def test_the_early_step_survives_a_failed_block_read(monkeypatch):
    """A chain read that raises inside the early step's loop is caught by the step's own
    try/except: it returns (no retry) and never raises into the router's epoch."""
    from neurons import validator

    calls = []
    monkeypatch.setattr(inference, "epoch_step",
                        lambda *a, **k: calls.append(k) or SimpleNamespace(retry=True))

    def boom():
        raise ConnectionError("websocket closed")
    chain = SimpleNamespace(get_current_block=boom)
    took, retry = validator._inference_step(chain, "wallet", NETUID, BOUNDARY, "metagraph",
                                            True, EPOCH, BPE, settle=True,
                                            sleep=lambda s: None)
    assert len(calls) == 1 and retry is None and took >= 0.0
