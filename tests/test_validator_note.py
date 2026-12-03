"""v0.12.2: a non-root validator's version note in its commitment
(fugal_subnet/validator_note.py, neurons/validator._publish_version_note).

Two halves. The note itself: its one canonical form, when a validator writes
it (never the root, never over anything it does not recognise, at most once
a start, never raising) and how the auto-updater's layout is recognised.
Then the audit: every reader of chain commitments is fed a validator's note
and must read it as nothing (no head, proposal, join, reveal, menu or
schedule pointer), so a note can never move consensus.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import fugal_subnet
from fugal_subnet import chain_proposals as cp
from fugal_subnet import (
    commitments,
    copy_rule,
    join_step,
    memo_sync,
    menu_publish,
    protocol_schedule,
    reveal_sync,
    v5_node,
)
from fugal_subnet import validator_note as vn
from fugal_subnet.benchmarks.slicer import epoch_id_for_block
from neurons import validator

VAL = "5Validator" + "x" * 38
ROOT = "5Root" + "r" * 43
MINER = "5Miner" + "m" * 42
HEAD = "ab" * 32
NOTES = ["fugal-validator:0.12.2;auto=1", "fugal-validator:0.12.2;auto=0",
         "fugal-validator:10.0.0;auto=1"]
NOTE = NOTES[0]


# --- the note --------------------------------------------------------------------------------


def test_the_note_has_one_canonical_form_and_round_trips():
    assert vn.note_text("0.12.2", True) == "fugal-validator:0.12.2;auto=1"
    assert vn.note_text("0.12.2", False) == "fugal-validator:0.12.2;auto=0"
    assert vn.parse_note(vn.note_text("1.2.3", True)) == ("1.2.3", True)
    for bad in ("", None, 7, "fugal-validator:0.12.2", "fugal-validator:0.12.2;auto=2",
                "fugal-validator:v0.12.2;auto=1", "fugal-validator:0.12.2;auto=1 ",
                "FUGAL-VALIDATOR:0.12.2;auto=1", "fugal-validator:01.2.3;auto=1", HEAD):
        assert vn.parse_note(bad) is None, bad
    with pytest.raises(ValueError):
        vn.note_text("0.12.2rc1", True)


def test_the_note_fits_one_commitment_field():
    note = vn.note_text("999999.999999.999999", True)
    assert len(note) <= 128
    assert cp.commitment_info([note])["fields"][0][0] == {f"Raw{len(note)}": note.encode()}


def test_this_release_writes_its_own_version():
    assert vn.parse_note(vn.note_text(fugal_subnet.__version__, False)) == (
        fugal_subnet.__version__, False)


# --- auto-updater detection --------------------------------------------------------------------


def test_a_release_directory_under_the_default_root_is_auto(tmp_path):
    root = tmp_path / "opt" / "fugal-releases"
    d = root / "fugal-subnet-0.12.2"
    d.mkdir(parents=True)
    assert vn.auto_updated([d], release_root=str(root), systemd=str(tmp_path / "none"))


def test_a_release_directory_named_in_the_updaters_drop_in_is_auto(tmp_path):
    """An updater configured with another install_root: its drop-in names the dir."""
    d = tmp_path / "srv" / "fugal-subnet-0.12.2"
    d.mkdir(parents=True)
    systemd = tmp_path / "systemd"
    (systemd / "fugal-validator.service.d").mkdir(parents=True)
    assert not vn.auto_updated([d], release_root="/opt/fugal-releases", systemd=str(systemd))
    (systemd / "fugal-validator.service.d" / vn.dropin_name).write_text(
        "# Written by fugal-autoupdate\n[Service]\n"
        f"WorkingDirectory={d}\nExecStart=\nExecStart={d}/.venv/bin/python neurons/validator.py\n")
    assert vn.auto_updated([d], release_root="/opt/fugal-releases", systemd=str(systemd))


def test_a_hand_run_checkout_is_not_auto(tmp_path):
    root = tmp_path / "opt" / "fugal-releases"
    for name in ("fugal-subnet", "fugal-subnet-v0100", "fugal-subnet-0.12", "fugal-v0122"):
        d = root / name
        d.mkdir(parents=True)
        assert not vn.auto_updated([d], release_root=str(root), systemd=str(tmp_path)), name
    # The checkout these tests run from.
    assert vn.auto_updated(systemd=str(tmp_path)) is False or \
        vn.code_root().name.startswith("fugal-subnet-")


def test_the_updaters_own_layout_matches_what_detection_reads():
    """The names detection reads are the updater's (deploy/autoupdate)."""
    import importlib.util
    import sys

    mod = sys.modules.get("fugal_autoupdate")
    if mod is None:
        spec = importlib.util.spec_from_file_location(
            "fugal_autoupdate", vn.code_root() / "deploy" / "autoupdate" / "fugal_autoupdate.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["fugal_autoupdate"] = mod
        spec.loader.exec_module(mod)
    assert mod.DROPIN_NAME == vn.dropin_name
    assert mod.Config().install_root == vn.default_release_root
    assert mod.Config().dropin_dir.startswith(vn.systemd_dir + "/")
    assert mod.MANAGED_DIR_RE.match("fugal-subnet-0.12.2")
    assert vn._release_dir.fullmatch("fugal-subnet-0.12.2")


# --- who writes, and when ----------------------------------------------------------------------


def _skip(**kw):
    args = dict(root=False, root_hotkeys=(ROOT,), publishes_reveals=False, live=True, check=False)
    args.update(kw)
    return vn.skip_reason(VAL, **args)


def test_only_a_live_non_root_non_publishing_validator_writes():
    assert _skip() is None
    assert "root" in _skip(root=True)
    assert "root hotkey" in vn.skip_reason(ROOT, root=False, root_hotkeys=(ROOT,),
                                           publishes_reveals=False, live=True, check=False)
    assert "reveal" in _skip(publishes_reveals=True)
    assert "check" in _skip(check=True)
    assert "mock" in _skip(live=False)


class Chain:
    """The part of a subtensor the note reads and writes."""

    def __init__(self, current="", ok=True, raise_on_read=False, raise_on_write=False):
        self.current, self.ok = current, ok
        self.raise_on_read, self.raise_on_write = raise_on_read, raise_on_write
        self.writes = []

    def query_map(self, module, name, params, block=None):
        if self.raise_on_read:
            raise ConnectionError("node down")
        if not self.current:
            return []
        raw = self.current.encode()
        return [(VAL, {"block": 5, "info": {"fields": [{f"Raw{len(raw)}": "0x" + raw.hex()}]}})]

    def set_commitment(self, wallet, netuid, data):
        if self.raise_on_write:
            raise TimeoutError("no inclusion")
        self.writes.append(data)
        if self.ok:
            self.current = data
        return self.ok, "" if self.ok else "RateLimited"


WALLET = SimpleNamespace(hotkey=SimpleNamespace(ss58_address=VAL))


def test_the_note_is_written_once_and_only_when_it_changes():
    chain = Chain()
    assert vn.publish(chain, WALLET, 70, NOTE)[0] is True
    assert chain.writes == [NOTE]
    written, what = vn.publish(chain, WALLET, 70, NOTE)
    assert written is False and "already" in what and chain.writes == [NOTE]
    # An older release's note is replaced by the new one.
    chain = Chain(current="fugal-validator:0.12.2;auto=0")
    assert vn.publish(chain, WALLET, 70, "fugal-validator:0.12.3;auto=1")[0] is True
    assert chain.writes == ["fugal-validator:0.12.3;auto=1"]


@pytest.mark.parametrize("held", [HEAD, f"reveal:e00026800:{HEAD}", "anything else"])
def test_the_note_never_replaces_a_commitment_it_does_not_recognise(held):
    chain = Chain(current=held)
    written, what = vn.publish(chain, WALLET, 70, NOTE)
    assert written is False and chain.writes == [] and "never replaces" in what


def test_a_failed_read_or_write_is_reported_never_raised():
    assert vn.publish(Chain(raise_on_read=True), WALLET, 70, NOTE)[0] is False
    chain = Chain(raise_on_write=True)
    written, what = vn.publish(chain, WALLET, 70, NOTE)
    assert written is False and "TimeoutError" in what
    chain = Chain(ok=False)
    written, what = vn.publish(chain, WALLET, 70, NOTE)
    assert written is False and "RateLimited" in what and chain.writes == [NOTE]


def test_the_validators_startup_step_writes_for_a_follower_and_skips_the_root(monkeypatch):
    from fugal_subnet import config

    monkeypatch.setattr(config, "ROOT_VALIDATOR", None)
    monkeypatch.setattr(config, "REVEAL_BUCKET", "")
    chain = Chain()
    assert validator._publish_version_note(chain, WALLET, 70, on_finney=True, live=True,
                                           check=False) is True
    assert vn.parse_note(chain.writes[0])[0] == fugal_subnet.__version__
    # --check and mock write nothing.
    for kw in ({"check": True, "live": True}, {"check": False, "live": False}):
        chain = Chain()
        assert validator._publish_version_note(chain, WALLET, 70, on_finney=True, **kw) is False
        assert chain.writes == []
    # The root by configuration.
    monkeypatch.setattr(config, "ROOT_VALIDATOR", True)
    chain = Chain()
    assert validator._publish_version_note(chain, WALLET, 70, on_finney=True, live=True,
                                           check=False) is False
    assert chain.writes == []
    # The root's hotkey, whatever the configuration says.
    monkeypatch.setattr(config, "ROOT_VALIDATOR", False)
    root_wallet = SimpleNamespace(hotkey=SimpleNamespace(ss58_address=config.FINNEY_ROOT_HOTKEY))
    chain = Chain()
    assert validator._publish_version_note(chain, root_wallet, 70, on_finney=True, live=True,
                                           check=False) is False
    assert chain.writes == []
    # A validator that publishes its own reveals (its commitment is its pointer).
    monkeypatch.setattr(config, "ROOT_VALIDATOR", None)
    monkeypatch.setattr(config, "REVEAL_BUCKET", "my-own-bucket")
    chain = Chain()
    assert validator._publish_version_note(chain, WALLET, 70, on_finney=True, live=True,
                                           check=False) is False
    assert chain.writes == []


def test_the_validators_startup_step_never_raises(monkeypatch):
    monkeypatch.setattr(vn, "publish", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    from fugal_subnet import config

    monkeypatch.setattr(config, "ROOT_VALIDATOR", None)
    monkeypatch.setattr(config, "REVEAL_BUCKET", "")
    assert validator._publish_version_note(object(), WALLET, 70, on_finney=True, live=True,
                                           check=False) is False


# --- the audit: every reader of commitments reads a note as nothing ------------------------------


@pytest.mark.parametrize("note", NOTES)
def test_a_note_is_never_a_head(note):
    """Head binding (validator._check_response) needs 64 lowercase hex."""
    assert commitments.is_head_hash(note) is False


@pytest.mark.parametrize("note", NOTES)
def test_a_proof_naming_a_note_as_its_head_is_rejected(note, monkeypatch):
    """A miner that sends a note as its weights_hash, against a hotkey whose
    commitment is that note, binds to nothing (validator._check_response)."""
    monkeypatch.setattr(validator, "_get_bundle_for_uid", lambda uid, resp: (object(), b"h"))
    checks = validator._EpochChecks(
        boundary_block=10_000, require_commitment=True, approved_measurements=set(),
        questions_hash="", nonce_hex="", slice_gold={}, question_ids=set(), explore_map={},
        mock=False, collateral_budget=None, protocol_version=5)
    got = validator._check_response(1, SimpleNamespace(proof_hash="ab" * 32, weights_hash=note),
                                    VAL, (note, 9_000), 100, checks)
    assert got.status == "invalid" and got.commit_block is None and got.seniority is None


@pytest.mark.parametrize("note", NOTES)
def test_the_copy_rule_snapshot_drops_a_note(note):
    """v2-v5 seniority and ownership (copy_rule.observe) never see a note."""
    snap = validator._copy_rule_snapshot([VAL, MINER], ["ck-v", "ck-m"],
                                         {VAL: (note, 50), MINER: (HEAD, 60)})
    valid = copy_rule.valid_commitments(snap, 100)
    assert [c.hotkey for c in valid] == [MINER]
    state = copy_rule.observe(copy_rule.CopyState(), 1, 100, snap, ghost_retire=4)
    assert [r.head_hash for r in state.heads] == [HEAD]


@pytest.mark.parametrize("note", NOTES)
def test_a_note_is_never_a_reveal_or_menu_pointer(note):
    """Every reader of the root's reveal commitment parses it with
    reveal_sync.parse_commitment: followers, memo_sync, menu_publish, v5_node,
    join_step and the miner (neurons/miner.py)."""
    assert reveal_sync.parse_commitment(note) is None
    assert reveal_sync.parse_pointer(note) is None
    for epoch in (2, 26_800):
        assert menu_publish.menu_hash_in_commitment(note, epoch) is None
        assert menu_publish.reveal_sha_in_commitment(note, epoch) is None


@pytest.mark.parametrize("note", NOTES)
def test_a_note_is_never_a_proposal_join_or_schedule_pointer(note):
    eid_epoch = 26_800
    assert cp.parse_proposal_field(note) is None
    assert cp.parse_join_field(note, eid_epoch) is None
    assert protocol_schedule.parse_pointer(note) is None
    # In any field position: one field (as written), or after a head.
    for fields in ((note,), (HEAD, note), (note, note, note)):
        assert cp.proposals_at({VAL: fields}) == ()
        assert protocol_schedule.pointer_in_fields(fields) is None


class Pinned:
    """A chain holding the note under VAL and, optionally, under the root's
    hotkey too (which never writes one): every pinned read sees it."""

    def __init__(self, note, root_too=False):
        self.note, self.root_too = note, root_too

    def _rows(self):
        raw = self.note.encode()
        value = {"block": 5, "info": {"fields": [{f"Raw{len(raw)}": "0x" + raw.hex()}]}}
        return [(VAL, value)] + ([(ROOT, value)] if self.root_too else [])

    def query_map(self, module, name, params, block=None):
        return self._rows()

    def query_module(self, module, name, params, block=None):
        return dict(self._rows()).get(params[1])


@pytest.mark.parametrize("note", NOTES)
def test_the_pinned_readers_read_a_note_as_no_commitment(note):
    chain = Pinned(note, root_too=True)
    # Decoding: the note comes back as the text it is (one field).
    assert cp.read_fields_at(chain, 70, 100)[VAL] == (note,)
    # Root-keyed readers: nothing named.
    assert reveal_sync.read_root_pointer(chain, 70, ROOT) is None
    assert menu_publish.read_menu_commitment(chain, 70, ROOT, 3, 300) is None
    assert menu_publish.read_reveal_commitment(chain, 70, ROOT, 3, 500) is None
    assert menu_publish.read_join_pointer(chain, 70, ROOT, 3, 300) is None
    assert menu_publish.read_root_anchor(
        chain, 70, ROOT, 3, 300,
        fetch_reveal=lambda *a: pytest.fail("a note named a reveal")) is None
    assert protocol_schedule.read_pointer(chain, 70, ROOT, 3, 100) is None
    spec = v5_node.published_spec_reader(chain, netuid=70, root_hotkey=ROOT, blocks_per_epoch=100,
                                         fetch_reveal=lambda *a: pytest.fail("named a reveal"))
    assert spec(5) == (None, {})
    # memo_sync's published set folds nothing from it.
    assert memo_sync.ChainSet._commitment(SimpleNamespace(read_at=lambda b: note), 300) is None


@pytest.mark.parametrize("note", NOTES)
def test_the_join_read_admits_no_proposal_from_a_note(note):
    """join_step.chain_read_at: a note under any hotkey proposes nothing and,
    under the root's, names no reveal."""
    epoch = 30
    reveal_eid = epoch_id_for_block(epoch - 2)
    fields = {VAL: (note,), MINER: (HEAD, note), ROOT: (note,)}
    read = join_step.chain_read_at(
        epoch=epoch, blocks_per_epoch=100, fields_at=lambda b: fields,
        coldkeys_at=lambda b: {VAL: "ck-v", MINER: "ck-m", ROOT: "ck-r"},
        block_hash_at=lambda b: "00" * 32, root_hotkey=ROOT,
        served_of=lambda eid, sha: pytest.fail(f"a note named reveal {eid}"))
    assert read.proposals == () and read.reveal is None and read.serving == frozenset()
    assert reveal_eid  # the reveal a real root pointer would have to name


def test_the_collection_report_does_not_count_a_validator_as_a_miner():
    class Reply:
        dendrite = SimpleNamespace(status_code=None, status_message=None, process_time=None)

    report, line = validator._collection_report(
        [Reply(), Reply()], [VAL, MINER], {VAL: (NOTE, 5), MINER: (HEAD, 5)}, {})
    assert sorted(report) == ["1"] and "uid 1 " in line and "uid 0" not in line


def test_the_versions_script_lists_permitted_validators_and_their_notes():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "validator_versions", vn.code_root() / "scripts" / "validator_versions.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("validator_versions", mod)
    spec.loader.exec_module(mod)
    mg = SimpleNamespace(hotkeys=[VAL, ROOT, MINER], validator_permit=[True, True, False],
                         S=[10.0, 900.0, 1.0], last_update=[990, 700, 5])
    table = mod.rows(mg, {VAL: (NOTE, 5), ROOT: (f"reveal:e00026800:{HEAD}", 6)}, 1000)
    assert [r["uid"] for r in table] == [1, 0]
    assert table[1]["note"] == "0.12.2 (auto-updater)" and table[1]["weights_age"] == 10
    assert table[0]["note"].startswith("reveal pointer e00026800")
    assert mod.describe("") == "no note: older than 0.12.2"
    assert mod.describe("fugal-validator:0.12.2;auto=0") == "0.12.2 (manual)"
    assert "older than 0.12.2" in mod.describe(HEAD)
    assert "0.12.2 (auto-updater)" in mod.render(table)
