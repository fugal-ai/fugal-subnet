"""scripts/provision_td.py's protocol v6 fields: each only when given, checked before any
push, and the gateway key never printed."""
import base64
import importlib.util
from pathlib import Path

import pytest

from fugal_subnet.tee.provision import ProvisionError, validate_payload

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("provision_td", REPO / "scripts" / "provision_td.py")
ptd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ptd)


def test_v6_fields_only_when_given(tmp_path):
    assert ptd.v6_fields(None, None, None) == {}
    script = tmp_path / "train.py"
    script.write_bytes(b"print('fit')\n")
    day0 = tmp_path / "day0.json"
    day0.write_text('{"entries": ["openai/gpt-x@high"], "count": 100}\n')
    got = ptd.v6_fields(str(script), "b" * 64, "@" + str(day0))
    assert base64.b64decode(got["v6_train_py_b64"]) == b"print('fit')\n"
    assert got["v6_init_head_sha256"] == "b" * 64
    assert got["v6_day0"] == '{"entries": ["openai/gpt-x@high"], "count": 100}'
    assert validate_payload(got) == got
    assert ptd.v6_fields(None, None, None, " openai/gpt-x@high ") == {
        "v6_propose": "openai/gpt-x@high"}
    with pytest.raises(ProvisionError, match="v6_propose"):
        validate_payload(ptd.v6_fields(None, None, None, "not-an-entry"))


def test_an_oversized_train_py_is_refused_before_a_push(tmp_path):
    script = tmp_path / "train.py"
    script.write_bytes(b"#" * 17_000)
    with pytest.raises(ProvisionError, match="protocol v6"):
        validate_payload(ptd.v6_fields(str(script), None, None))


def test_the_gateway_key_is_never_printed():
    src = (REPO / "scripts" / "provision_td.py").read_text(encoding="utf-8")
    prints = [ln for ln in src.splitlines() if "print(" in ln]
    assert not [ln for ln in prints if "gkey" in ln or 'payload["fugal_api_key"]' in ln]
    assert "fugal_api_key" not in "".join(ln for ln in prints if "payload[" in ln)
