"""Protocol v6 provisioning fields, checked in full before a TD keeps any of them.

    fugal_api_key         the miner's own Fugal gateway key (design D13/D14): exam calls are
                          ordinary paid gateway requests, OpenRouter (openrouter_api_key) is
                          the fallback. A secret: never logged, printed or echoed.
    v6_train_py_b64       the miner's train.py, base64 (D31): within the script limit
                          (trainer.check_script).
    v6_init_head_sha256   optional: train from this published winner head (--init), named by
                          its sha256; the TD fetches the public file and checks the hash.
    v6_day0               optional: a day-0 request {"entries": [...], "count": n}
                          (day0.parse_request): the miner names entries and a count, never a
                          question.
    v6_propose            optional: a model entry `<model>@<effort>` the miner proposes; the
                          TD writes `propose:<entry>` in its second commitment field beside
                          its v6 head (v6/plan.propose_field).

None of them is an input of the grader, the question draw, the menu or the cost model.
A refusal names the field and the rule, never the value.
"""
from __future__ import annotations

import base64
import binascii
import re

FIELDS = ("fugal_api_key", "v6_train_py_b64", "v6_init_head_sha256", "v6_day0", "v6_propose")
API_KEY_MAX_CHARS = 512
_KEY_RE = re.compile(r"[\x21-\x7e]+")
_HEX64 = re.compile(r"[0-9a-f]{64}")


class OptionRefused(ValueError):
    """A v6 field outside its rule (the message never holds the value)."""


def decode_train_py(value: str) -> bytes:
    from fugal_subnet.tee.trainer import ScriptRefused, check_script

    try:
        src = base64.b64decode(value.encode("ascii"), validate=True)
    except (binascii.Error, ValueError, UnicodeEncodeError):
        raise OptionRefused("v6_train_py_b64 is not base64") from None
    try:
        return check_script(src)
    except ScriptRefused as e:
        raise OptionRefused(f"v6_train_py_b64: {e}") from None


def check_pushed(payload: dict) -> None:
    """Refuse a push whose v6 fields are out of rule; fields it does not carry are fine."""
    if "fugal_api_key" in payload:
        key = payload["fugal_api_key"]
        if (not isinstance(key, str) or not 0 < len(key) <= API_KEY_MAX_CHARS
                or not _KEY_RE.fullmatch(key)):
            raise OptionRefused(f"fugal_api_key is 1 to {API_KEY_MAX_CHARS} printable "
                                "characters with no spaces")
    if "v6_train_py_b64" in payload:
        decode_train_py(payload["v6_train_py_b64"])
    if "v6_init_head_sha256" in payload:
        if not _HEX64.fullmatch(payload["v6_init_head_sha256"] or ""):
            raise OptionRefused("v6_init_head_sha256 is 64 lowercase hex characters")
    if "v6_propose" in payload:
        from fugal_subnet.v6 import plan as P
        value = payload["v6_propose"]
        try:
            if not isinstance(value, str):
                raise ValueError
            P.propose_field(value)
        except ValueError:
            raise OptionRefused("v6_propose is <vendor>/<model>@<effort> (a v6 entry id), "
                                "at most 120 characters") from None
    if "v6_day0" in payload:
        from fugal_subnet.tee.day0 import Day0Refused, parse_request
        try:
            parse_request(payload["v6_day0"])
        except Day0Refused as e:
            raise OptionRefused(f"v6_day0: {e}") from None
