"""v6 data tooling: canonical rows, question ids, row hashes, row checks (scripts/v6/common.py)."""
import hashlib

import pytest

from scripts.v6 import common

ROW = {"family": "chat", "source": "generated",
       "messages": [{"role": "user", "content": "Héllo"}], "tools": [],
       "grader": {"kind": "exact", "answer": "4", "normalize": "number"}}


def test_canonical_form_is_the_schema_one():
    assert common.canonical({"b": 1, "a": "é"}) == '{"a":"é","b":1}'


def test_qid_ignores_qid_and_in_tokens_golden():
    q = common.compute_qid(ROW)
    assert q == hashlib.sha256(common.canonical(ROW).encode()).hexdigest()
    assert common.compute_qid(dict(ROW, qid="x", in_tokens=9)) == q
    # golden value: a change here means a change to the shared format (schema section 1)
    assert q == "c1ca7ec25bd7b4ff6971327446e3df03ae511c2561ae794dbde8164f44b736d8"


def test_row_hash_concatenation():
    r = common.finalize_row(ROW, 5)
    emb = b"\x00\x00\x80\x3f" * 4
    salt = common.row_salt(b"seed", 3)
    want = hashlib.sha256(salt + bytes.fromhex(r["qid"]) + common.canonical(r).encode()
                          + emb).digest()
    assert common.row_hash(r, emb, salt) == want


def test_split_counts_exact_and_deterministic():
    c = common.split_counts(10, {"a": 1, "b": 1, "c": 1})
    assert sum(c.values()) == 10 and sorted(c.values()) == [3, 3, 4]
    assert common.to_ppm(common.DEFAULT_FAMILY_PPM) == common.DEFAULT_FAMILY_PPM
    assert sum(common.to_ppm({"x": 1, "y": 2}).values()) == 1_000_000


@pytest.mark.parametrize("bad", [
    dict(ROW, family="poetry"),
    dict(ROW, source="public:"),
    dict(ROW, messages=[{"role": "assistant", "content": "hi"}]),
    dict(ROW, grader={"kind": "judge"}),
    dict(ROW, grader={"kind": "exact", "answer": "4", "normalize": "fuzzy"}),
    dict(ROW, extra=1),
    dict(ROW, messages=[{"role": "tool", "tool_call_id": "nope", "content": "x"}]),
])
def test_validate_row_rejects(bad):
    with pytest.raises(ValueError):
        common.validate_row(bad, require_final=False)


def test_validate_row_final_checks_qid_and_tokens():
    r = common.finalize_row(ROW, 12)
    common.validate_row(r)
    with pytest.raises(ValueError):
        common.validate_row(dict(r, in_tokens=common.PROMPT_TOKEN_CAP + 1))
    with pytest.raises(ValueError):
        common.validate_row(dict(r, qid="0" * 64))


def test_tool_call_grader_must_name_offered_tools():
    row = dict(ROW, grader={"kind": "tool_call", "order": "exact", "allow_extra": False,
                            "expect": [{"name": "Read", "arguments": {"p": "x"}, "match": {"p": "exact"}}]})
    with pytest.raises(ValueError, match="not offered"):
        common.validate_row(row, require_final=False)


def test_the_tooling_prompt_cap_is_the_consensus_cap():
    # D34: 80,000 tokens by the pinned tokenizer, in the batch tools and in consensus alike
    from fugal_subnet.v6 import constants as K
    assert common.PROMPT_TOKEN_CAP == K.PROMPT_MAX_TOKENS == 80_000
    assert common.LENGTH_BUCKETS[-1][2] == common.PROMPT_TOKEN_CAP
