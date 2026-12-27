"""neurons/miner.py's protocol v6 wiring of in-box training (D31) and proposals: the pushed
proposal checked, the trained head adopted from the epoch before v6's block (at once for a
TD provisioned without a head), and the v6 commitment fields written in one transaction."""
import base64
import hashlib

import pytest

from fugal_subnet.v6 import wiring as Wi


def _miner_module():
    from neurons import miner
    return miner


class _Trained:
    head = b"TRAINED-HEAD"
    head_sha256 = hashlib.sha256(b"TRAINED-HEAD").hexdigest()


class _Source:
    head_sha256 = _Trained.head_sha256


class _Training:
    def __init__(self, ready=True):
        self.ready = ready

    def result(self):
        return (_Trained(), _Source()) if self.ready else None


def _v6_miner(propose=""):
    return Wi.MinerV6(subtensor=None, netuid=70, hotkey="5Fhk", root_hotkey="root", store=None,
                      blocks_per_epoch=360, v6_block=3600, head_data=b"V5-HEAD", run_cells=None,
                      attest=lambda rd: rd, propose=propose)


def test_propose_entry_is_checked():
    m = _miner_module()
    assert m._v6_propose_entry(None) == "" and m._v6_propose_entry("  ") == ""
    assert m._v6_propose_entry(" openai/gpt-x@high ") == "openai/gpt-x@high"
    for bad in ("openai/gpt-x", "gpt-x@high", "openai/gpt-x@huge"):
        with pytest.raises(ValueError, match="v6_propose"):
            m._v6_propose_entry(bad)


def test_trained_head_is_adopted_just_before_the_first_v6_cutoff():
    m = _miner_module()
    from fugal_subnet.config import EPOCH_COLLECT_FRACTION
    from fugal_subnet.v6 import plan as P
    v6 = _v6_miner(propose="openai/gpt-x@high")
    at = m._v6_adopt_block(3600, 360)
    assert at == P.cutoff_block(10, 360) - 10
    # after the last v5 epoch's collection block, before the first v6 plan's cutoff read
    assert 3600 - 360 + int(360 * EPOCH_COLLECT_FRACTION) < at < P.cutoff_block(10, 360)
    served = {"b64": "old", "hash": "old", "v6": False}
    # not ready yet
    assert not m._v6_adopt(_Training(False), v6, served, at, 360, has_head=True)
    # ready, but the v5 head still serves v5 proofs until then
    assert not m._v6_adopt(_Training(), v6, served, at - 1, 360, has_head=True)
    assert served["v6"] is False and v6.head_data == b"V5-HEAD"
    assert m._v6_adopt(_Training(), v6, served, at, 360, has_head=True)
    assert served == {"b64": base64.b64encode(b"TRAINED-HEAD").decode(),
                      "hash": _Trained.head_sha256, "v6": True}
    assert v6.head_data == b"TRAINED-HEAD" and isinstance(v6.recipe, _Source)
    assert v6.commitment_fields() == [_Trained.head_sha256, "propose:openai/gpt-x@high"]


def test_a_td_without_a_pushed_head_adopts_at_once():
    m = _miner_module()
    v6 = _v6_miner()
    served = {"b64": "", "hash": "", "v6": False}
    assert m._v6_adopt(_Training(), v6, served, 10, 360, has_head=False)
    assert served["v6"] and v6.commitment_fields() == [_Trained.head_sha256]


def test_v6_fields_written_once_in_one_transaction(monkeypatch):
    m = _miner_module()
    from fugal_subnet import chain_proposals as cp
    chain = {}
    writes = []

    class Hotkey:
        ss58_address = "5Fhk"

    class Wallet:
        hotkey = Hotkey()

    class Sub:
        def get_current_block(self):
            return 100

    monkeypatch.setattr(cp, "read_fields_at", lambda s, n, b: dict(chain))

    def write(s, w, n, fields):
        writes.append(list(fields))
        chain[w.hotkey.ss58_address] = tuple(fields)
        return True
    monkeypatch.setattr(cp, "set_commitment_fields", write)
    fields = ["a" * 64, "propose:openai/gpt-x@high"]
    assert m._ensure_v6_fields(Sub(), Wallet(), 70, fields)
    assert m._ensure_v6_fields(Sub(), Wallet(), 70, fields)
    assert writes == [fields]
    assert m._ensure_v6_fields(Sub(), Wallet(), 70, ["b" * 64])
    assert writes[-1] == ["b" * 64]


def test_no_training_without_a_push_or_a_staging_folder(monkeypatch, tmp_path):
    m = _miner_module()
    v6 = _v6_miner()
    monkeypatch.setattr(m, "V6_PUSHED", {})
    assert m._v6_start_training(v6, hotkey="5Fhk", tee_runtime=None) is None
    assert m._v6_start_training(None, hotkey="5Fhk", tee_runtime=None) is None
    monkeypatch.setattr(m, "V6_PUSHED", {"v6_train_py_b64": base64.b64encode(b"x = 1\n").decode()})
    from fugal_subnet.tee import trainer
    monkeypatch.setattr(trainer, "STAGING_ROOT", str(tmp_path / "absent"))
    assert m._v6_start_training(v6, hotkey="5Fhk", tee_runtime=None) is None
