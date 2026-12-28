"""The provisioning channel's allow-list is pinned, structurally.

`ALLOWED_FIELDS` is the security boundary between "per-miner data the enclave
may receive" and "consensus inputs a miner must not be able to choose". A field
added to it silently is the upstream-substitution exploit arriving through the
front door, so this test reads the literal out of the AST: adding one is a
failing test and a deliberate review, not a diff nobody reads.

Same treatment as tests/test_grader_policy.py gives the harness's exec policy,
and for the same reason — the value matters more than the code around it.
"""
import ast
from pathlib import Path

import pytest

from fugal_subnet.tee.provision import (
    ALLOWED_FIELDS,
    V6_FIELDS,
    ProvisionError,
    validate_payload,
)

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "fugal_subnet" / "tee" / "provision.py"

# Exactly what may cross into a TD. Neither entry is an input the grader, the
# pool, the slice or the cost model reads:
#   head_b64            per-miner, changes every epoch, bound by the on-chain
#                       weights_hash committed before the nonce
#   hotkey_ss58         public, on chain; binds the proof to a miner so relay
#                       fails cryptographically rather than statistically
#   openrouter_api_key  a secret, and only the miner's own money
#   hotkey_keyfile_b64  a secret, and only the miner's own identity; the TD
#                       signs serve_axon and the head commitment itself
#   coldkeypub_b64      public; the SDK reads the coldkey address to serve
#   v4_proposal         protocol v4: the entry this operator's miner serves
#                       and commits on chain; the compiled entry rules and
#                       the shipped signed list judge it here, and the root
#                       judges it again at admission
#   v4_scored           protocol v4: whether the TD answers the scored
#                       questions (auto, on, off), visible in every proof
# The two v4 fields are one operator's choices, so they cannot be in the
# shared, hashed compose; each is checked in full by validate_payload
# (tee/v4_options.py), and none is an input of the grader, the pool, the
# slice, the menu or the cost model.
#   fugal_api_key       protocol v6: a secret, and only the miner's own money
#                       (the gateway key; OpenRouter is the fallback)
#   v6_train_py_b64     protocol v6: the miner's train.py, within the script
#                       limit; it runs only in the sealed trainer service
#   v6_init_head_sha256 protocol v6: which published winner head to train from
#   v6_day0             protocol v6: entries and a count; the TD draws the
#                       questions by hash
#   v6_propose          protocol v6: a model entry the miner proposes (its
#                       second commitment field); the root admits it by rule
# The v6 fields are checked in full by validate_payload (tee/v6_options.py);
# none is an input of the grader, the question draw, the menu or the cost model.
# They are a list of their own (V6_FIELDS): ALLOWED_FIELDS is a registered v4
# constant and keeps its v4 value.
EXPECTED = {
    "head_b64", "hotkey_ss58", "openrouter_api_key",
    "hotkey_keyfile_b64", "coldkeypub_b64",
    "v4_proposal", "v4_challenge", "v4_challenge_usd",
}
EXPECTED_V6 = {"fugal_api_key", "v6_train_py_b64", "v6_init_head_sha256", "v6_day0",
               "v6_propose"}
# What a v0.6.0 operator (and any operator before protocol v4) pushes, and
# what a receiver before protocol v4 accepts: tests/test_td_v4_options.py
# shows both directions still work.
EXPECTED_BEFORE_V4 = {
    "head_b64", "hotkey_ss58", "openrouter_api_key",
    "hotkey_keyfile_b64", "coldkeypub_b64",
}

# Named individually so a failure says WHICH consensus input leaked in, rather
# than that a set comparison failed. Every one of these is covered by
# runtime_identity() precisely so a miner cannot choose it.
FORBIDDEN = [
    "upstream", "openrouter_base", "FUGAL_OPENROUTER_BASE",
    "pool", "pool_hash", "benchmark_pool", "FUGAL_BENCHMARK_POOL",
    "grader", "grader_hash", "source_hash",
    "slice_size", "nonce", "questions_hash",
    # Protocol v4 options a TD must not take from its operator: the menu it
    # runs on and where it keeps state are read and checked by the TD itself.
    "v4_anchor", "v4_state_dir", "v4_menu", "menu_hash", "v4_activation_block",
    # Protocol v6: where calls go, what is drawn and what is graded are the TD's own.
    "gateway_base", "FUGAL_GATEWAY_BASE", "v6_questions", "v6_qids", "v6_seed",
    "v6_labels", "v6_grader", "v6_menu", "v6_target_round",
]


def _literal_from_ast(name: str = "ALLOWED_FIELDS") -> set:
    """Read ALLOWED_FIELDS (or `name`) out of the source, not the imported module.

    Importing would report whatever the module computed; parsing reports what
    is written down. Those differ exactly when something assembles the set at
    runtime, which is the case this test exists to forbid.
    """
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not any(getattr(t, "id", "") == name for t in node.targets):
            continue
        call = node.value
        assert isinstance(call, ast.Call), f"{name} must be a frozenset literal"
        assert getattr(call.func, "id", "") == "frozenset", "must be frozenset(...)"
        return {ast.literal_eval(e) for e in call.args[0].elts}
    raise AssertionError(f"{name} not found in provision.py")


def test_allow_list_is_a_literal_and_has_not_changed():
    assert _literal_from_ast() == EXPECTED, (
        "The provisioning allow-list changed. This is a consensus boundary: a "
        "field here can be chosen by the miner and must not be one the grader, "
        "pool, slice or cost model depends on. Review, then update EXPECTED."
    )
    assert set(ALLOWED_FIELDS) == EXPECTED, "runtime value disagrees with the source"


def test_the_v6_list_is_a_literal_of_its_own_and_has_not_changed():
    assert _literal_from_ast("V6_FIELDS") == EXPECTED_V6
    assert set(V6_FIELDS) == EXPECTED_V6 and not V6_FIELDS & ALLOWED_FIELDS


@pytest.mark.parametrize("field", FORBIDDEN)
def test_consensus_inputs_are_not_accepted(field):
    """A miner-chosen upstream is a total break, not a misconfiguration.

    With FUGAL_OPENROUTER_BASE under miner control the pool's gold answers are
    already inside the TD, so a miner returns them with two tokens of usage and
    collects perfect accuracy at near-zero attested cost — every hash binding,
    the DCAP signature and the approved measurement all still passing.
    """
    assert field not in ALLOWED_FIELDS and field not in V6_FIELDS
    with pytest.raises(ProvisionError, match="unknown provisioning field"):
        validate_payload({field: "x"})


def test_unknown_field_is_refused_rather_than_ignored():
    with pytest.raises(ProvisionError, match="unknown provisioning field"):
        validate_payload({"openrouter_api_key": "k", "extra": "v"})


def test_rejection_never_echoes_the_value():
    """The likeliest unknown field is a secret someone added by mistake."""
    with pytest.raises(ProvisionError) as e:
        validate_payload({"some_token": "sk-super-secret-value"})
    assert "sk-super-secret-value" not in str(e.value)


def test_allowed_payload_passes_through_unchanged():
    payload = {"head_b64": "AAAA", "hotkey_ss58": "5Fk...", "openrouter_api_key": "sk-or-v1-x"}
    assert validate_payload(payload) == payload


def test_non_string_and_non_dict_are_refused():
    with pytest.raises(ProvisionError, match="must be a string"):
        validate_payload({"openrouter_api_key": 1234})
    with pytest.raises(ProvisionError, match="must be an object"):
        validate_payload(["openrouter_api_key"])


# --- protocol v6 fields ------------------------------------------------------

def _b64(b: bytes) -> str:
    import base64
    return base64.b64encode(b).decode()


def test_v6_fields_pass_when_in_rule():
    payload = {"fugal_api_key": "fk-live-abc123", "v6_train_py_b64": _b64(b"print('train')\n"),
               "v6_init_head_sha256": "a" * 64,
               "v6_day0": '{"entries": ["openai/gpt-x@high"], "count": 50}',
               "v6_propose": "openai/gpt-x@high"}
    assert validate_payload(payload) == payload


@pytest.mark.parametrize("field,value", [
    ("fugal_api_key", ""), ("fugal_api_key", "has space"), ("fugal_api_key", "k" * 513),
    ("v6_train_py_b64", "not base64!"), ("v6_train_py_b64", _b64(b"x" * 16_385)),
    ("v6_train_py_b64", _b64(b"def (:")),
    ("v6_init_head_sha256", "A" * 64), ("v6_init_head_sha256", "ab"),
    ("v6_day0", '{"entries": [], "count": 1}'),
    ("v6_day0", '{"entries": ["a/b@high"], "count": 2001}'),
    ("v6_day0", '{"entries": ["a/b@high"], "count": 5, "qids": ["x"]}'),
    ("v6_propose", "openai/gpt-x"), ("v6_propose", "openai/gpt-x@huge"),
    ("v6_propose", "gpt-x@high"), ("v6_propose", "a/" + "b" * 130 + "@high"),
])
def test_v6_fields_out_of_rule_are_refused(field, value):
    with pytest.raises(ProvisionError, match="protocol v6"):
        validate_payload({field: value})


def test_v6_refusal_never_echoes_the_gateway_key():
    secret = "fk live secret value"
    with pytest.raises(ProvisionError) as e:
        validate_payload({"fugal_api_key": secret})
    assert secret not in str(e.value)
