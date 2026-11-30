"""The owner's decisions register (docs/decisions/OWNER_DECISIONS.md) and the
CI check that holds the code to it (check_safety_invariants.check_owner_decisions).

A locked decision must not change or disappear without the owner: the file is
pinned, and every constant it names must have exactly the value it gives.
"""
import hashlib
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _checker():
    spec = importlib.util.spec_from_file_location(
        "check_safety_invariants", ROOT / "scripts" / "check_safety_invariants.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _register(tmp_path, block: str) -> tuple[pathlib.Path, str]:
    text = "# Owner decisions\n\n```locked-constants\n" + block + "```\n"
    path = tmp_path / "OWNER_DECISIONS.md"
    path.write_text(text, encoding="utf-8")
    return path, hashlib.sha256(text.encode()).hexdigest()


def test_the_shipped_register_passes():
    errors: list[str] = []
    _checker().check_owner_decisions(errors)
    assert errors == []


def test_an_edit_without_the_pin_is_refused(tmp_path):
    path, pin = _register(tmp_path, 'fugal_subnet.config.TAKE_MARGIN_V5 = "1/4"\n')
    path.write_text(path.read_text() + "a dropped decision\n", encoding="utf-8")
    errors: list[str] = []
    _checker().check_owner_decisions(errors, path=path, pin=pin)
    assert any("does not match the pin" in e for e in errors)


def test_a_constant_moved_away_from_the_decision_is_refused(tmp_path):
    path, pin = _register(tmp_path, 'fugal_subnet.config.TAKE_MARGIN_V5 = "1/8"\n')
    errors: list[str] = []
    _checker().check_owner_decisions(errors, path=path, pin=pin)
    assert len(errors) == 1 and "TAKE_MARGIN_V5" in errors[0] and "1/8" in errors[0]


def test_the_type_must_match_as_well_as_the_value(tmp_path):
    path, pin = _register(tmp_path, "fugal_subnet.config.N_MIN_V5 = 2000.0\n")
    errors: list[str] = []
    _checker().check_owner_decisions(errors, path=path, pin=pin)
    assert len(errors) == 1


def test_a_named_constant_that_does_not_exist_is_refused(tmp_path):
    path, pin = _register(tmp_path, "fugal_subnet.config.NO_SUCH_DECIDED_NAME = 1\n")
    errors: list[str] = []
    _checker().check_owner_decisions(errors, path=path, pin=pin)
    assert len(errors) == 1 and "does not exist" in errors[0]


def test_pending_lines_are_checked_for_form_only(tmp_path):
    path, pin = _register(tmp_path, "# a comment\n"
                          "PENDING fugal_subnet.config.NOT_ADDED_YET = 1000\n"
                          "PENDING broken line\n")
    errors: list[str] = []
    _checker().check_owner_decisions(errors, path=path, pin=pin)
    assert len(errors) == 1 and "broken line" in errors[0]


def test_a_register_without_the_block_is_refused(tmp_path):
    path = tmp_path / "OWNER_DECISIONS.md"
    path.write_text("# no block\n", encoding="utf-8")
    pin = hashlib.sha256(b"# no block\n").hexdigest()
    errors: list[str] = []
    _checker().check_owner_decisions(errors, path=path, pin=pin)
    assert any("locked-constants" in e for e in errors)


def test_crlf_checkouts_hash_like_lf(tmp_path):
    path, pin = _register(tmp_path, 'fugal_subnet.config.TAKE_MARGIN_V5 = "1/4"\n')
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    errors: list[str] = []
    _checker().check_owner_decisions(errors, path=path, pin=pin)
    assert errors == []
