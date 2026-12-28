"""Protocol v6's approved entries (fugal_subnet/validator_setup.before_v6_only).

The v6 runner scores only v6 epochs. Of the entries the code approves it keeps only those
whose frozen compose sets FUGAL_V6_ACTIVATION_BLOCK to the v6 block and runs the trainer
service; a v5 image cannot answer a v6 plan or train in the sealed trainer. Entries the
operator names in FUGAL_TEE_MEASUREMENTS are not cut. With no v6 block nothing is cut.
"""
import ast
import json
from pathlib import Path

from fugal_subnet import validator_setup as vs

ROOT = Path(__file__).resolve().parents[1]
V6 = 9_800_000

TRAINER = ("  trainer:\n    image: x@sha256:aa\n    user: \"10002:10002\"\n"
           "    entrypoint:\n      - python\n")


def _compose(*env: str, trainer: bool = True) -> bytes:
    lines = "".join(f"      - {e}\n" for e in env)
    text = ("services:\n  miner:\n    image: x@sha256:aa\n"
            f"    environment:\n{lines}" + (TRAINER if trainer else "")
            + "\nvolumes:\n  fugal-results:\n")
    return json.dumps({"docker_compose_file": text, "name": "fugal"}).encode()


def _root(tmp_path, files: dict[str, bytes]) -> str:
    d = tmp_path / "deploy" / "dstack"
    d.mkdir(parents=True)
    for name, raw in files.items():
        (d / f"app-compose.frozen-{name}.json").write_bytes(raw)
    return str(tmp_path)


V55 = _compose("FUGAL_V5_5_BLOCK=9720360", trainer=False)
V6_OK = _compose("FUGAL_V5_5_BLOCK=9720360", f"FUGAL_V6_ACTIVATION_BLOCK={V6}")
V6_NO_TRAINER = _compose(f"FUGAL_V6_ACTIVATION_BLOCK={V6}", trainer=False)
V6_OTHER_BLOCK = _compose(f"FUGAL_V6_ACTIVATION_BLOCK={V6 + 360}")
TRAINER_NO_BLOCK = _compose("FUGAL_V5_5_BLOCK=9720360")
COMMENTED = _compose("FUGAL_V5_5_BLOCK=9720360").replace(
    b"9720360\\n", f"9720360\\n      # - FUGAL_V6_ACTIVATION_BLOCK={V6}\\n".encode())


def _setup(tmp_path):
    root = _root(tmp_path, {"A-finney": V55, "B-finney": V6_NO_TRAINER, "C-finney": V6_OTHER_BLOCK,
                            "D-finney": TRAINER_NO_BLOCK, "E-finney": COMMENTED,
                            "F-finney": V6_OK, "F-test": V6_OK})
    entries, added = vs.resolve_approved(["op:named"], "finney", root=root, from_code=True)
    return root, entries, added


def test_only_composes_with_the_v6_block_and_the_trainer_are_kept(tmp_path):
    root, entries, added = _setup(tmp_path)
    cut = vs.before_v6_only(added, V6, root)
    kept = vs.v6_approved(entries, added, V6, root)
    names = {n for _, n in added if _ not in cut}
    assert names == {"app-compose.frozen-F-finney.json"}
    assert set(cut.values()) == {f"app-compose.frozen-{x}-finney.json" for x in "ABCDE"}
    assert kept[0] == "op:named"                          # the operator's entry stays, first
    assert all(e in entries for e in kept) and len(kept) == 1 + len(vs.PINNED_BASE_MEASUREMENTS["finney"])


def test_no_v6_block_cuts_nothing(tmp_path):
    root, entries, added = _setup(tmp_path)
    assert vs.before_v6_only(added, None, root) == {}
    assert vs.v6_approved(entries, added, None, root) == entries


def test_an_entry_with_no_frozen_compose_in_the_checkout_is_cut(tmp_path):
    root, _, _ = _setup(tmp_path)
    assert vs.before_v6_only([("base:" + "ee" * 32, "gone.json")], V6, root) == {
        "base:" + "ee" * 32: "gone.json"}


def test_compose_services_reads_only_the_first_level():
    text = ("version: '3'\nservices:\n  # a comment\n  miner:\n    image: a\n    trainer: no\n"
            "  trainer:\n    image: a\nvolumes:\n  trainer:\n")
    assert vs.compose_services(text) == {"miner", "trainer"}
    assert vs.compose_services("volumes:\n  trainer:\n") == set()


def test_the_repository_live_compose_runs_the_trainer():
    text = (ROOT / "deploy" / "dstack" / "docker-compose.yaml").read_text(encoding="utf-8")
    assert vs.compose_services(text) == {"miner", vs.V6_TRAINER_SERVICE}


def test_a_block_no_release_froze_keeps_none_of_the_repository_composes():
    """No frozen compose in the checkout carries v6 block 360 (no release can use it), so
    every entry the code approves is cut for it: a v5 compose is never kept by accident."""
    code = vs.frozen_compose_entries("finney")
    assert vs.before_v6_only(code, 360) == dict(code)


def test_the_validator_hands_the_v6_runner_the_cut_set():
    src = (ROOT / "neurons" / "validator.py").read_text(encoding="utf-8")
    fn = next(n for n in ast.walk(ast.parse(src))
              if isinstance(n, ast.FunctionDef) and n.name == "_v6_setup")
    body = ast.get_source_segment(src, fn)
    assert "v6_approved(" in body and "approved=approved" in body
    assert "approved=_c.TEE_APPROVED_MEASUREMENTS" not in body
    assert "code_entries=code_entries" in src


def test_v6_bucket_on_a_follower_falls_back_to_the_public_reveal_bucket(monkeypatch):
    import types

    from fugal_subnet import config as cfg
    from fugal_subnet import reveal_sync
    from neurons import validator as v
    monkeypatch.setattr(cfg, "REVEAL_BUCKET", "")
    monkeypatch.setattr(cfg, "REFERENCE_BUCKET", "")
    follower = types.SimpleNamespace(root=False)
    assert v._v6_bucket(follower, on_finney=True) == reveal_sync.FINNEY_REFERENCE_BUCKET
    assert v._v6_bucket(follower, on_finney=False) == ""
    monkeypatch.setattr(cfg, "REFERENCE_BUCKET", "mirror-bucket")
    assert v._v6_bucket(follower, on_finney=True) == "mirror-bucket"
    monkeypatch.setattr(cfg, "REVEAL_BUCKET", "root-bucket")
    assert v._v6_bucket(types.SimpleNamespace(root=True), on_finney=True) == "root-bucket"
