"""fugal_subnet/inference/approved.py: the relay's approved list, read on its own.

The relay list is FUGAL_INFERENCE_TEE_MEASUREMENTS and nothing else: unset or
empty approves nothing, the router miner's list is never a fallback, a bare
base is refused, and an entry whose compose hash is a router miner's is
refused. The variable is classified as a mechanism-1 consensus input, in no
list or digest of mechanism 0's.
"""
from __future__ import annotations

import ast
import hashlib
import json
import pathlib

import pytest

from fugal_subnet.inference import approved

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = "f4be9383e31c6cc87707b2b01ace9114ed958435b524425677e63d65065aa427"
RELAY = "1" * 64
RELAY2 = "2" * 64
OTHER_BASE = "a" * 64
ENV = "FUGAL_INFERENCE_TEE_MEASUREMENTS"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv("FUGAL_TEE_MEASUREMENTS", raising=False)


def _miner_frozen_hash() -> str:
    path = sorted((ROOT / "deploy" / "dstack").glob("app-compose.frozen-*-finney.json"))[-1]
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_an_unset_or_empty_relay_list_approves_nothing(monkeypatch):
    assert approved.load_relay_entries() == {}
    for value in ("", " ", ",", " , ,"):
        monkeypatch.setenv(ENV, value)
        entries = approved.load_relay_entries()
        assert entries == {}
        assert not approved.relay_approved(entries, BASE, RELAY)
        assert not approved.relay_approved(entries, BASE, "")


def test_the_miner_list_is_never_a_fallback(monkeypatch):
    """A validator carrying only the router miner's entries approves no relay:
    neither its variable nor the frozen composes approved from the code, nor
    config's parsed copy, is read as relay entries."""
    from fugal_subnet import config

    monkeypatch.setenv("FUGAL_TEE_MEASUREMENTS", f"{BASE}:{RELAY}")
    monkeypatch.setattr(config, "TEE_APPROVED_MEASUREMENTS", [f"{BASE}:{RELAY}"])
    entries = approved.load_relay_entries()
    assert entries == {}
    assert not approved.relay_approved(entries, BASE, RELAY)


def test_relay_entries_parse_as_the_live_miner_list_does(monkeypatch):
    monkeypatch.setenv(ENV, f" {BASE.upper()}:{RELAY} ,{BASE}:{RELAY2},{OTHER_BASE}:{RELAY}")
    entries = approved.load_relay_entries(miner_entries="")
    assert entries == {BASE: {RELAY, RELAY2}, OTHER_BASE: {RELAY}}
    assert approved.relay_approved(entries, BASE, RELAY2.upper())
    assert not approved.relay_approved(entries, BASE, "3" * 64)
    assert not approved.relay_approved(entries, "b" * 64, RELAY)
    assert not approved.relay_approved(entries, BASE, "")         # a base alone is not enough
    assert not approved.relay_approved(entries, "", RELAY)


@pytest.mark.parametrize("value,match", [
    (BASE, "bare base"),
    (f"{BASE}:{RELAY},{BASE}", "bare base"),
    (f"{BASE}:", "ends in a colon"),
    (f":{RELAY}", "no base measurement"),
    (f"{BASE}:abc", "64 hex"),
    (f"rehearsal-local-entry:{RELAY}", "64 hex"),
])
def test_a_bare_base_or_a_malformed_entry_is_refused(monkeypatch, value, match):
    monkeypatch.setenv(ENV, value)
    with pytest.raises(ValueError, match=match):
        approved.load_relay_entries(miner_entries="")


def test_a_router_miner_compose_is_refused_as_a_relay_entry(monkeypatch):
    """The base is shared by design; the compose hash is what tells the images
    apart. A committed miner frozen compose, or a compose half of the miner's
    variable, is never a relay entry."""
    frozen = _miner_frozen_hash()
    with pytest.raises(ValueError, match="router miner's compose hash"):
        approved.load_relay_entries(f"{BASE}:{frozen}", miner_entries="")
    with pytest.raises(ValueError, match="router miner's compose hash"):
        approved.load_relay_entries(f"{BASE}:{RELAY}", miner_entries=f"{OTHER_BASE}:{RELAY.upper()}")
    monkeypatch.setenv("FUGAL_TEE_MEASUREMENTS", f"{BASE}:{RELAY2}")
    with pytest.raises(ValueError, match="router miner's compose hash"):
        approved.load_relay_entries(f"{BASE}:{RELAY},{BASE}:{RELAY2}")
    assert approved.load_relay_entries(f"{BASE}:{RELAY}") == {BASE: {RELAY}}


def test_miner_compose_hashes_cover_every_committed_miner_compose(tmp_path):
    d = tmp_path / "deploy" / "dstack"
    d.mkdir(parents=True)
    (d / "app-compose.frozen-a-finney.json").write_bytes(b'{"a": 1}')
    (d / "app-compose.frozen-a-test.json").write_bytes(b'{"a": 2}')
    (d / "docker-compose.yaml").write_bytes(b"services: {}\n")
    r = tmp_path / "deploy" / "relay"
    r.mkdir(parents=True)
    (r / "app-compose.frozen-r-finney.json").write_bytes(b'{"r": 1}')
    got = approved.miner_compose_hashes(str(tmp_path), miner_entries=f"{BASE}, {BASE}:{RELAY.upper()}")
    assert got == {hashlib.sha256(b'{"a": 1}').hexdigest(), hashlib.sha256(b'{"a": 2}').hexdigest(),
                   RELAY}
    real = approved.miner_compose_hashes(miner_entries="")
    assert len(real) == len(list((ROOT / "deploy" / "dstack").glob("app-compose.frozen-*.json")))


def test_what_the_relay_fetcher_prints_is_what_the_loader_reads(monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("fetch_m4", ROOT / "scripts" / "fetch_approved_entries.py")
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    message = f"Relay image inference-image-vX\n\napproved-inference-entry finney: {BASE}:{RELAY}\n"
    line = f"{fetch.RELAY_ENV}={fetch.select_relay('inference-image-vX', 'finney', message, '')}"
    name, value = line.split("=", 1)
    assert name == ENV
    monkeypatch.setenv(name, value)
    assert approved.load_relay_entries(miner_entries="") == {BASE: {RELAY}}


# --- classification, and mechanism 0 untouched -----------------------------


def test_the_variable_is_a_mechanism_1_consensus_input_only():
    from fugal_subnet import config

    assert ENV in config.CONSENSUS_ENV_INPUTS_MECH1
    for name in ("CONSENSUS_ENV_VARS", "CONSENSUS_ENV_INPUTS", "OPERATIONAL_ENV_VARS",
                 "CONSENSUS_ENV_INPUTS_V5", "OPERATIONAL_ENV_VARS_V5"):
        assert ENV not in getattr(config, name), name
    assert "FUGAL_TEE_MEASUREMENTS" in config.CONSENSUS_ENV_INPUTS
    assert "FUGAL_TEE_MEASUREMENTS" not in config.CONSENSUS_ENV_INPUTS_MECH1


def test_no_digest_of_mechanism_0_names_the_relay_list():
    """The v4 and v5 sections register the env lists they hash; neither
    registers the mechanism-1 list, and no config constant either section
    hashes mentions it (read off config directly: the sections' constants()
    would import the neurons, and torch with them)."""
    from fugal_subnet import config, consensus_v4, consensus_v5

    for registry in (consensus_v4.REGISTERED, consensus_v5.REGISTERED):
        names = registry.get("fugal_subnet.config", ())
        assert "CONSENSUS_ENV_INPUTS_MECH1" not in names
        assert not any(m.startswith("fugal_subnet.inference") for m in registry)
        text = json.dumps({n: consensus_v4.canonical(getattr(config, n)) for n in names})
        assert ENV not in text and "MECH1" not in text
    assert "CONSENSUS_ENV_INPUTS_MECH1" in consensus_v4.NOT_V4["fugal_subnet.config"]
    assert consensus_v4.class_hashes()["fugal_subnet.config"] == consensus_v4.CLASS_PINS["fugal_subnet.config"]


def _imports(path: pathlib.Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
            out |= {f"{node.module}.{a.name}" for a in node.names}
    return out


def test_nothing_outside_the_package_imports_the_relay_list():
    """No module outside the package names the relay list, and the only one
    that names the package at all is the validator, whose mechanism-1 hook
    loads it when the router's epoch has ended (where it may is held by
    check_safety_invariants.check_mechanism_1_isolated)."""
    importers = set()
    for path in list((ROOT / "fugal_subnet").rglob("*.py")) + list((ROOT / "neurons").glob("*.py")):
        if "inference" in path.relative_to(ROOT).parts:
            continue
        named = {m for m in _imports(path) if m.startswith("fugal_subnet.inference")}
        assert not any("approved" in m for m in named), path
        if named:
            importers.add(path.relative_to(ROOT).as_posix())
    assert importers <= {"neurons/validator.py"}, importers


def test_the_relay_list_reads_only_parse_approved_of_the_router():
    repo = {m for m in _imports(ROOT / "fugal_subnet" / "inference" / "approved.py")
            if m.split(".")[0] in ("fugal_subnet", "neurons")}
    assert repo == {"fugal_subnet.tee.verify", "fugal_subnet.tee.verify.parse_approved"}
