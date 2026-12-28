"""The protocol v6 trainer service in the measured compose (design D31) and the safety
check that accepts exactly it (scripts/check_safety_invariants.trainer_service_problems)."""
import importlib.util
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("csi", REPO / "scripts" / "check_safety_invariants.py")
csi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(csi)

LIVE = sorted((REPO / "deploy" / "dstack").glob("docker-compose*.yaml"))


def load(path=LIVE[0]):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def problems(doc):
    return csi.trainer_service_problems(yaml.safe_dump(doc))


@pytest.mark.parametrize("path", LIVE, ids=lambda p: p.name)
def test_live_composes_carry_the_sealed_trainer(path):
    assert csi.trainer_service_problems(path.read_text(encoding="utf-8")) == []
    t = load(path)["services"]["trainer"]
    assert t["user"] == "10002:10002" and t["network_mode"] == "none" and t["read_only"] is True


def test_frozen_composes_without_a_trainer_still_pass():
    errors = []
    csi.check_trainer_service(errors)
    assert errors == []


def test_trainer_has_no_dstack_socket():
    doc = load()
    doc["services"]["trainer"]["volumes"].append("/var/run/dstack.sock:/var/run/dstack.sock")
    assert problems(doc)


def test_trainer_has_no_wallet_mount():
    doc = load()
    doc["services"]["trainer"]["volumes"] = ["/dev/shm:/dev/shm"]
    assert problems(doc)


def test_trainer_has_no_results_volume():
    doc = load()
    doc["services"]["trainer"]["volumes"] = ["fugal-results:/staging"]
    assert problems(doc)


def test_trainer_has_no_api_keys():
    doc = load()
    doc["services"]["trainer"]["environment"] = ["OPENROUTER_API_KEY=x"]
    assert any("environment" in p for p in problems(doc))


def test_trainer_has_no_network():
    for change in ({"network_mode": "bridge"}, {"network_mode": "host"}, {"ports": ["9000:9000"]},
                   {"networks": ["default"]}, {"extra_hosts": ["x:1.2.3.4"]}):
        doc = load()
        t = doc["services"]["trainer"]
        if "network_mode" not in change:
            t.update(change)
        else:
            t["network_mode"] = change["network_mode"]
        assert problems(doc), change


@pytest.mark.parametrize("key,value", [
    ("user", "10001:10001"), ("user", "0:0"), ("read_only", False), ("cap_drop", []),
    ("security_opt", ["no-new-privileges:true", "seccomp=unconfined"]),
    ("security_opt", []), ("mem_limit", None), ("cpus", None), ("pids_limit", -1),
    ("entrypoint", ["/bin/sh", "-c", "anything"]),
    ("image", "ghcr.io/fugal-ai/fugal-miner:latest"),
    ("image", "ghcr.io/other/image@sha256:" + "0" * 64),
])
def test_looser_trainer_settings_are_refused(key, value):
    doc = load()
    t = doc["services"]["trainer"]
    if value is None:
        t.pop(key)
    else:
        t[key] = value
    assert problems(doc), (key, value)


@pytest.mark.parametrize("key,value", [
    ("privileged", True), ("pid", "host"), ("ipc", "host"), ("cap_add", ["SYS_ADMIN"]),
    ("devices", ["/dev/tdx_guest:/dev/tdx_guest"]), ("volumes_from", ["miner"]),
    ("tmpfs", ["/tmp"]), ("env_file", [".env"]), ("userns_mode", "host"), ("sysctls", {"a": 1}),
])
def test_extra_trainer_keys_are_refused(key, value):
    doc = load()
    doc["services"]["trainer"][key] = value
    assert any(repr(key) in p for p in problems(doc))


def test_staging_volume_must_be_a_miner_owned_tmpfs():
    for opts in ({"type": "none", "device": "/home", "o": "bind"},
                 {"type": "tmpfs", "device": "tmpfs", "o": "size=4g,uid=10002,gid=10002,mode=0777"},
                 {"type": "tmpfs", "device": "tmpfs", "o": "size=4g,uid=10001,gid=10002,mode=0770"}):
        doc = load()
        doc["volumes"]["fugal-staging"]["driver_opts"] = opts
        assert problems(doc), opts


def test_staging_volume_is_shared_by_miner_and_trainer_only():
    doc = load()
    doc["services"]["other"] = {"image": "x", "volumes": ["fugal-staging:/s"]}
    assert problems(doc)
    doc = load()
    doc["services"]["miner"]["volumes"] = [v for v in doc["services"]["miner"]["volumes"]
                                           if not v.startswith("fugal-staging")]
    assert problems(doc)


def test_no_third_service():
    doc = load()
    doc["services"]["sidecar"] = {"image": doc["services"]["miner"]["image"]}
    assert any("sidecar" in p for p in problems(doc))


def test_the_trainer_entrypoint_runs_the_trainer_module():
    from fugal_subnet.tee import trainer
    t = load()["services"]["trainer"]
    assert t["entrypoint"][2] == trainer.__name__
    assert t["entrypoint"][-1] == trainer.STAGING_ROOT
    assert "fugal-staging:" + trainer.STAGING_ROOT in load()["services"]["miner"]["volumes"]


def test_dockerfile_adds_the_trainer_user():
    text = (REPO / "Dockerfile").read_text(encoding="utf-8")
    assert "useradd --uid 10002 --gid 10002" in text
    assert "--shell /usr/sbin/nologin fugal-trainer" in text
