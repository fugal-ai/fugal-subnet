"""v0.11.0: a validator with a v5.1 block set checks at startup that the pinned routing
backbone is at hand (validator_setup.backbone_status), and its READY line says so: a
missing or altered model is NOT READY (the warm-up's first v5.1 exams need it two epochs
before the block)."""
import huggingface_hub

from fugal_subnet import validator_setup
from fugal_subnet.vendor import success_contract as contract

_BASE = dict(entries=1, newest="", v3="ok:48320", archive=True, collateral=True, role="ROOT")


def test_ready_line_reports_the_backbone_only_with_a_v51_block():
    ok, line = validator_setup.ready_line(**_BASE)
    assert ok and "backbone" not in line
    ok, line = validator_setup.ready_line(**_BASE, backbone="ok")
    assert ok and line.endswith(", v5.1 backbone ok")
    ok, line = validator_setup.ready_line(**_BASE, backbone="failed:FileNotFoundError: x")
    assert not ok and line.startswith("NOT READY") and "v5.1 backbone" in line
    assert "FUGAL_BACKBONE" in line


def test_backbone_status_resolves_the_pinned_revision_and_checks_its_files(monkeypatch, tmp_path):
    seen = {}

    def snap(model_id, revision):
        seen["args"] = (model_id, revision)
        return str(tmp_path)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snap)
    monkeypatch.setattr(contract, "check_backbone", lambda d: seen.setdefault("dir", d))
    assert validator_setup.backbone_status(contract.MODEL_ID) == "ok"
    assert seen["args"] == (contract.MODEL_ID, contract.REVISION) and seen["dir"] == str(tmp_path)


def test_backbone_status_reports_a_wrong_or_missing_model(monkeypatch, tmp_path):
    def bad(d):
        raise ValueError("backbone/tokenizer identity mismatch: model.safetensors")
    monkeypatch.setattr(contract, "check_backbone", bad)
    got = validator_setup.backbone_status(str(tmp_path))
    assert got.startswith("failed:ValueError") and "identity mismatch" in got
    monkeypatch.undo()
    got = validator_setup.backbone_status(str(tmp_path / "absent"))
    assert got.startswith("failed:")
