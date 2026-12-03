"""Mechanism 1's ledger artifact (fugal_subnet/inference/artifact.py): the
schemas are the gateway's, the five files are fetched under caps and a time
budget, and `verify` believes nothing it has not checked (docs/INVARIANTS.md,
"Mechanism 1: the ledger scorer", L1 and L2).

No chain, no network beyond this machine: the one server here binds an
ephemeral port on 127.0.0.1.
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import pathlib
import threading

import pytest

from fugal_subnet.benchmarks.slicer import epoch_id_for_block
from fugal_subnet.inference import artifact
from fugal_subnet.inference import attacks as world_of
from fugal_subnet.inference.artifact import Files, Refused

ROOT = pathlib.Path(__file__).resolve().parents[1]

# The contract's three schemas, as the gateway publishes them (at the version
# this package was built against). The copies under
# fugal_subnet/inference/schemas/ must be these bytes: a schema changes on both
# sides of the contract or on neither.
SCHEMA_SHA256 = {
    "aggregated_row": "fe09c315a2e88da87fefe22b217809442a45bde8bfd7acea3acc2b09ca010aef",
    "epoch_summary": "ee66b90b07a302a1d6e1bf79794f650e627c83942aeb3d4347eefc150fd1bd4e",
    "manifest": "51aa6b10064a31fccb6685a841407c08cd3639e0680a7e09eb335b02879bdf47",
}
# The cross-check against the gateway's own copies is opt-in: set
# GATEWAY_SCHEMAS_DIR to a directory holding them. Unset (CI, and anywhere
# else), the pinned hashes above are the check.
GATEWAY_SCHEMAS_DIR = os.environ.get("GATEWAY_SCHEMAS_DIR", "").strip()


@pytest.fixture
def world():
    return world_of.World()


def verify(world, files, **over):
    kw = {"keys": world.keys(), "netuid": world.netuid, "epoch_index": world.ledger_index,
          "epoch_id_of": epoch_id_for_block}
    kw.update(over)
    return artifact.verify(files, **kw)


def refused(world, files, **over) -> str:
    with pytest.raises(Refused) as e:
        verify(world, files, **over)
    return e.value.reason


def resigned(world, files: Files, **replace) -> Files:
    """`files` with some bytes replaced and the manifest's signature and
    `_FINALIZED` made right again for whatever the manifest now is."""
    parts = {"aggregated": files.aggregated, "summary": files.summary,
             "manifest": files.manifest, **replace}
    return Files(parts["aggregated"], parts["summary"], parts["manifest"],
                 world_of.sign(world_of.signing_key(world.key_seed), parts["manifest"]),
                 hashlib.sha256(parts["manifest"]).hexdigest().encode())


# ── the schemas ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", sorted(SCHEMA_SHA256))
def test_the_shipped_schemas_are_the_pinned_ones(name):
    data = (artifact.SCHEMA_DIR / f"{name}.schema.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == SCHEMA_SHA256[name]
    assert artifact.schema(name)["$id"] == f"fugal-gateway/{name}.schema.json"


def test_only_the_three_schemas_are_shipped():
    assert sorted(p.name for p in artifact.SCHEMA_DIR.iterdir()) == sorted(
        f"{name}.schema.json" for name in SCHEMA_SHA256)


@pytest.mark.parametrize("name", sorted(SCHEMA_SHA256))
def test_the_gateways_copies_are_the_pinned_ones(name):
    if not GATEWAY_SCHEMAS_DIR:
        pytest.skip("GATEWAY_SCHEMAS_DIR is not set: the pinned hashes are the check")
    path = pathlib.Path(GATEWAY_SCHEMAS_DIR).expanduser() / f"{name}.schema.json"
    assert path.is_file(), f"GATEWAY_SCHEMAS_DIR has no {path.name}"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SCHEMA_SHA256[name]


def test_the_schemas_are_package_data():
    import tomllib

    with open(ROOT / "pyproject.toml", "rb") as f:
        data = tomllib.load(f)["tool"]["setuptools"]["package-data"]
    assert "schemas/*.json" in data["fugal_subnet.inference"]


def test_a_schema_keyword_the_validator_does_not_implement_is_refused():
    with pytest.raises(RuntimeError, match="not implemented"):
        artifact._known_schema({"type": "object", "patternProperties": {}}, "x")
    with pytest.raises(RuntimeError, match="not implemented"):
        artifact._known_schema({"properties": {"a": {"type": "number"}}}, "x")


def test_the_schema_alone_admits_a_float_which_is_why_it_is_not_alone(world):
    """JSON Schema's `integer` is a value, not a type: 1.0 passes. The
    module's own check is what refuses it."""
    row = world_of.row(world, world_of.hotkey(3), 5)
    artifact._conforms(dict(row, earnings_ndollars=5.0), artifact.schema("aggregated_row"), "r")
    for bad in (-1, 1.5, "5", True, None):
        with pytest.raises(Refused):
            artifact._conforms(dict(row, earnings_ndollars=bad),
                               artifact.schema("aggregated_row"), "r")
    with pytest.raises(Refused):
        artifact._conforms(dict(row, extra=1), artifact.schema("aggregated_row"), "r")
    summary = json.loads(world_of.publish(world, []).summary)
    for key, bad in (("mechid", True), ("mechid", 2), ("miner_share_ppb", 10**9 + 1),
                     ("mech_split_u16", 65536), ("pinned_block_hash", "0xAB"),
                     ("carried_from", ["a", "b", "c", "d"]), ("sources", {"a": 1})):
        with pytest.raises(Refused):
            artifact._conforms(dict(summary, **{key: bad}), artifact.schema("epoch_summary"), "s")


# ── an honest artifact ──────────────────────────────────────────────────────

def test_an_honest_artifact_verifies(world):
    files = world_of.publish(world, world_of.honest_rows(world))
    ledger = verify(world, files)
    assert (ledger.netuid, ledger.epoch_index, ledger.key_id) == (
        world.netuid, world.ledger_index, world_of.TEST_KEY_ID)
    assert ledger.epoch_id == epoch_id_for_block(world.ledger_index)
    assert ledger.published_at_block == world.published_block
    assert ledger.manifest_sha256 == hashlib.sha256(files.manifest).hexdigest()
    assert len(ledger.rows) == 4 and ledger.summary.rows == 4
    assert ledger.summary.total_earnings_ndollars == 4_500_000_000
    assert dict(ledger.summary.sources) == {
        "chain": "local", "price_alpha_spot_ppb": "2338957",
        "price_alpha_moving_ppb": "2662671", "price_alpha_rule": "max_spot_moving/1"}
    assert ledger.earnings() == {world_of.hotkey(3): 3_000_000_000,
                                 world_of.hotkey(5): 1_000_000_000,
                                 world_of.hotkey(6): 500_000_000}
    assert all(type(v) is int for row in ledger.rows
               for v in (row.earnings_ndollars, row.input_tokens, row.output_tokens))


def test_an_epoch_nobody_earned_in_verifies(world):
    files = world_of.publish(world, [])
    assert files.aggregated == b""
    ledger = verify(world, files)
    assert ledger.rows == () and ledger.summary.total_earnings_ndollars == 0


def test_a_final_newline_on_either_side_of_the_contract_is_one_artifact(world):
    """The contract says one row per line. With and without the last line's
    newline are both read; nothing else about the bytes is flexible."""
    files = world_of.publish(world, world_of.honest_rows(world))
    bare = world_of.publish(world, world_of.honest_rows(world),
                            aggregated=files.aggregated[:-1])
    assert verify(world, bare).rows == verify(world, files).rows
    newline = Files(files.aggregated, files.summary, files.manifest, files.signature + b"\n",
                    files.finalized + b"\n")
    assert verify(world, newline).rows == verify(world, files).rows


def test_verify_is_a_pure_function_of_the_bytes(world):
    files = world_of.publish(world, world_of.honest_rows(world))
    assert verify(world, files) == verify(world, Files(*map(bytes, (
        files.aggregated, files.summary, files.manifest, files.signature, files.finalized))))


def test_carried_epochs_are_earlier_epochs_from_the_one_source(world):
    def carried(value):
        def edit(body):
            body["carried_from"] = value
        return world_of.publish(world, [], edit_summary=edit)

    earlier = [epoch_id_for_block(world.ledger_index - k) for k in (1, 2, 3)]
    assert verify(world, carried(earlier)).summary.carried_from == tuple(earlier)
    for bad in ([epoch_id_for_block(world.ledger_index)], [earlier[0], earlier[0]],
                [f"E{world.ledger_index - 1}"], ["latest"], [7], earlier + ["e00000001"]):
        assert refused(world, carried(bad)) == "schema", bad


# ── what verify refuses ─────────────────────────────────────────────────────

def test_no_pinned_key_no_ledger(world):
    files = world_of.publish(world, world_of.honest_rows(world))
    assert refused(world, files, keys={}) == "no_pinned_key"
    assert refused(world, files, keys={"other": b"\x07" * 32}) == "bad_signature"


def test_a_signature_by_an_unpinned_key_is_refused_before_anything_is_parsed(world, monkeypatch):
    files = world_of.publish(world, world_of.honest_rows(world), key=world_of.signing_key(2))
    parsed = []
    monkeypatch.setattr(artifact, "_loads", lambda *a, **k: parsed.append(a) or {})
    assert refused(world, files) == "bad_signature"
    assert parsed == []


@pytest.mark.parametrize("signature", [b"", b"AAAA", b"not base64!!", b"A" * 87 + b"=",
                                       b"\xff" * 88])
def test_a_malformed_signature_is_refused(world, signature):
    files = world_of.publish(world, [])
    assert refused(world, Files(files.aggregated, files.summary, files.manifest, signature,
                                files.finalized)) == "bad_signature"


def test_the_manifest_names_the_key_that_signed_it(world):
    files = world_of.publish(world, [], key_id="another-key")
    assert refused(world, files) == "wrong_key"


def test_finalized_must_name_the_manifest(world):
    files = world_of.publish(world, [])
    for finalized in (b"", b"0" * 64, files.finalized.upper(), files.finalized + b"\n\n",
                      b" " + files.finalized):
        assert refused(world, Files(files.aggregated, files.summary, files.manifest,
                                    files.signature, finalized)) == "not_finalized"


def test_a_file_that_is_not_the_one_the_manifest_hashed_is_refused(world):
    files = world_of.publish(world, world_of.honest_rows(world))
    flipped = files.aggregated.replace(b"3000000000", b"3000000001")
    assert refused(world, Files(flipped, files.summary, files.manifest, files.signature,
                                files.finalized)) == "wrong_hash"
    assert refused(world, Files(files.aggregated + b"\n", files.summary, files.manifest,
                                files.signature, files.finalized)) == "wrong_size"
    assert refused(world, Files(files.aggregated, files.summary + b" ", files.manifest,
                                files.signature, files.finalized)) == "wrong_size"


@pytest.mark.parametrize("field,value,reason", [
    ("netuid", 71, "wrong_netuid"), ("netuid", True, "not_an_integer"),
    ("netuid", 70.0, "not_an_integer"), ("mechid", 0, "wrong_mechid"),
    ("mechid", True, "not_an_integer"), ("epoch_index", 1, "wrong_epoch"),
    ("epoch_id", "e00000001", "wrong_epoch"), ("schema", "fugal.inference.manifest/2", "schema"),
    ("published_at_block", -1, "negative"), ("published_at_block", 1.0, "not_an_integer"),
    ("files", [], "schema"), ("extra", 1, "unknown_field"),
])
def test_the_manifest_is_for_this_subnet_mechanism_and_epoch(world, field, value, reason):
    def edit(body):
        body[field] = value
    assert refused(world, world_of.publish(world, [], edit_manifest=edit)) == reason


def test_the_manifest_lists_each_file_once(world):
    def twice(body):
        body["files"] = [body["files"][0], body["files"][0]]

    def third(body):
        body["files"].append(dict(body["files"][0], name="extra.json"))

    def upper(body):
        body["files"][0]["sha256"] = body["files"][0]["sha256"].upper()

    for edit in (twice, third, upper):
        assert refused(world, world_of.publish(world, [], edit_manifest=edit)) == "schema"


@pytest.mark.parametrize("field,value,reason", [
    ("netuid", 71, "wrong_netuid"), ("mechid", 2, "wrong_mechid"),
    ("epoch_index", 3, "wrong_epoch"), ("pool_ndollars", 1.0, "not_an_integer"),
    ("pool_ndollars", True, "not_an_integer"), ("pool_ndollars", -1, "negative"),
    ("pool_ndollars", "1", "not_an_integer"), ("pool_ndollars", None, "not_an_integer"),
    ("emission_alpha_rao", 2**63, "out_of_range"), ("miner_share_ppb", 10**9 + 1, "out_of_range"),
    ("mech_split_u16", 65536, "out_of_range"), ("tao_usd_micro", 1e6, "not_an_integer"),
    ("rows", 3, "wrong_total"), ("total_earnings_ndollars", 1, "wrong_total"),
    ("pinned_block_hash", "0x" + "AB" * 32, "schema"), ("pinned_block_hash", "ab" * 32, "schema"),
    ("sources", {"a": 1}, "schema"), ("sources", [], "schema"),
    ("finalizer_version", 3, "schema"), ("carried_from", "e1", "schema"),
    ("extra", 0, "unknown_field"),
])
def test_the_summary_is_checked_field_by_field(world, field, value, reason):
    def edit(body):
        body[field] = value
    assert refused(world, world_of.publish(world, world_of.honest_rows(world)[:1],
                                           edit_summary=edit)) == reason


def test_a_summary_missing_a_field_is_refused(world):
    def edit(body):
        del body["pool_ndollars"]
    assert refused(world, world_of.publish(world, [], edit_summary=edit)) == "schema"


@pytest.mark.parametrize("field", artifact.ROW_AMOUNTS)
@pytest.mark.parametrize("value,reason", [
    (1.0, "not_an_integer"), (1.5, "not_an_integer"), (True, "not_an_integer"),
    (False, "not_an_integer"), ("1", "not_an_integer"), (None, "not_an_integer"),
    ([1], "not_an_integer"), (-1, "negative"), (2**63, "out_of_range"),
])
def test_every_money_and_count_field_is_a_non_negative_int(world, field, value, reason):
    rows = [world_of.row(world, world_of.hotkey(3), 5, **{field: value})]
    assert refused(world, world_of.publish(world, rows)) == reason


def test_the_largest_amount_a_row_may_hold_is_accepted(world):
    rows = [world_of.row(world, world_of.hotkey(3), artifact.MAX_AMOUNT)]
    assert verify(world, world_of.publish(world, rows)).rows[0].earnings_ndollars == 2**63 - 1


@pytest.mark.parametrize("over,reason", [
    ({"epoch_id": "e00000001"}, "wrong_epoch"), ({"epoch_index": 1}, "wrong_epoch"),
    ({"schema": "fugal.inference.aggregated/2"}, "schema"), ({"product": 5}, "schema"),
    ({"provider": None}, "schema"), ({"miner_hotkey": 5}, "schema"),
    ({"miner_hotkey": "5" + "1" * 47}, "bad_hotkey"), ({"note": "x"}, "unknown_field"),
])
def test_a_row_is_checked_field_by_field(world, over, reason):
    rows = [world_of.row(world, world_of.hotkey(3), 5, **over)]
    assert refused(world, world_of.publish(world, rows)) == reason


def test_a_row_missing_a_field_is_refused(world):
    row = world_of.row(world, world_of.hotkey(3), 5)
    del row["input_tokens"]
    body = artifact.canonical_json(row) + b"\n"
    assert refused(world, world_of.publish(world, [row], aggregated=body)) == "schema"


def test_rows_are_in_strict_order_and_none_repeats(world):
    a, b = world_of.hotkey(3), world_of.hotkey(5)
    first, second = sorted((a, b))
    rows = [world_of.row(world, first, 1), world_of.row(world, second, 1)]
    assert len(verify(world, world_of.publish(world, rows)).rows) == 2
    assert refused(world, world_of.publish(world, rows[::-1], ordered=False)) == "unsorted"
    assert refused(world, world_of.publish(world, [rows[0], dict(rows[0])])) == "duplicate_row"
    # the same miner on two products is two rows, in product then provider order
    two = [world_of.row(world, a, 1, product="p", provider="b"),
           world_of.row(world, a, 1, product="p", provider="a")]
    assert refused(world, world_of.publish(world, two, ordered=False)) == "unsorted"
    assert len(verify(world, world_of.publish(world, two)).rows) == 2


def _line_variants(world):
    row = world_of.row(world, world_of.hotkey(3), 5)
    canonical = artifact.canonical_json(row)
    yield "spaces", json.dumps(row, sort_keys=True).encode()
    yield "key order", json.dumps(dict(reversed(list(row.items()))),
                                  separators=(",", ":")).encode()
    yield "leading space", b" " + canonical
    yield "trailing space", canonical + b" "
    yield "carriage return", canonical + b"\r"
    yield "exponent", canonical.replace(b'"earnings_ndollars":5', b'"earnings_ndollars":5e0')
    yield "minus zero", canonical.replace(b'"failed_requests":1', b'"failed_requests":-0')
    yield "leading plus", canonical.replace(b'"failed_requests":1', b'"failed_requests":+1')
    yield "escaped", canonical.replace(b"anthropic", b"\\u0061nthropic")
    yield "byte order mark", b"\xef\xbb\xbf" + canonical
    yield "nan", canonical.replace(b'"failed_requests":1', b'"failed_requests":NaN')
    yield "duplicate key", canonical[:-1] + b',"failed_requests":1}'
    yield "an array", b"[" + canonical + b"]"
    yield "not utf-8", canonical.replace(b"anthropic", b"anthr\xffpic")
    yield "lone surrogate", canonical.replace(b"anthropic", b"\\ud800")


@pytest.mark.parametrize("what", [name for name, _ in _line_variants(world_of.World())])
def test_a_row_spelled_any_other_way_is_refused_even_signed(world, what):
    """The bytes are signed, so a second spelling of one row is not the same
    ledger: it is refused, not read through."""
    line = dict(_line_variants(world))[what]
    row = world_of.row(world, world_of.hotkey(3), 5)
    files = world_of.publish(world, [row], aggregated=line + b"\n")
    assert refused(world, files) in ("not_canonical", "malformed", "schema")


def test_blank_lines_and_stray_newlines_are_refused(world):
    row = world_of.row(world, world_of.hotkey(3), 5)
    line = artifact.canonical_json(row)
    for body in (b"\n", line + b"\n\n", b"\n" + line + b"\n", line + b"\n\n" + line + b"\n",
                 line + b"\r\n"):
        assert refused(world, world_of.publish(world, [row], aggregated=body)) in (
            "malformed", "not_canonical", "wrong_total", "duplicate_row"), body[:20]


def test_size_caps(world):
    files = world_of.publish(world, [])
    for name, limit in (("aggregated", artifact.MAX_AGGREGATED_BYTES),
                        ("summary", artifact.MAX_SUMMARY_BYTES),
                        ("manifest", artifact.MAX_MANIFEST_BYTES),
                        ("signature", artifact.MAX_SIGNATURE_BYTES),
                        ("finalized", artifact.MAX_FINALIZED_BYTES)):
        parts = {f: getattr(files, f) for f in ("aggregated", "summary", "manifest", "signature",
                                                "finalized")}
        parts[name] = b"x" * (limit + 1)
        assert refused(world, Files(**parts)) == "oversize", name
    long = world_of.row(world, world_of.hotkey(3), 5, product="p" * artifact.MAX_ROW_BYTES)
    assert refused(world, world_of.publish(world, [long])) == "oversize"


def test_more_rows_than_the_cap_is_refused(world, monkeypatch):
    monkeypatch.setattr(artifact, "MAX_ROWS", 3)
    assert refused(world, world_of.publish(world, world_of.honest_rows(world))) == "oversize"


def test_files_that_are_not_bytes_are_refused(world):
    files = world_of.publish(world, [])
    assert refused(world, Files("", files.summary, files.manifest, files.signature,
                                files.finalized)) == "malformed"


# ── hotkeys ─────────────────────────────────────────────────────────────────

ALICE = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"


def test_an_address_is_the_chains_own_format():
    assert artifact.account_of(ALICE).hex() == (
        "d43593c715fdd31c61141abd04a99fd6822c8558854ccde39a5684e7a56da27d")
    assert artifact.ss58_address(artifact.account_of(ALICE)) == ALICE
    for bad in (ALICE.lower(), ALICE.upper(), ALICE + " ", " " + ALICE, ALICE[:-1], ALICE + "1",
                "1" + ALICE, ALICE.replace("G", "H", 1), "", "0" * 48, "l" * 48, None, 5,
                # the same account under another network's prefix
                "15oF4uVJwmo4TdGW7VfQxNLavjCXviqxT9S1MgbjMNHr6Sp5"):
        assert artifact.account_of(bad) is None, bad


def test_the_address_codec_is_the_sdks():
    ss58 = pytest.importorskip("scalecodec.utils.ss58")
    for i in range(20):
        account = hashlib.sha256(b"account-%d" % i).digest()
        assert artifact.ss58_address(account) == ss58.ss58_encode(account, 42)
        assert artifact.account_of(ss58.ss58_encode(account, 42)) == account
        assert artifact.account_of(ss58.ss58_encode(account, 0)) is None


# ── the pinned keys ─────────────────────────────────────────────────────────

def test_the_release_pins_exactly_one_ledger_key_and_no_local_setting():
    """Release 0.10.0 pins one ledger key, compiled; nothing local adds or
    moves one on finney (an environment key counts only off finney, below)."""
    from fugal_subnet import config

    assert len(config.INFERENCE_LEDGER_KEYS) == 1
    assert config.INFERENCE_SCORER == ""             # unset: follow the release
    assert config.INFERENCE_LEDGER_URL == ""
    assert config.FINNEY_INFERENCE_LEDGER_URL == "https://fugalai.com/ledger"
    pinned = artifact.pinned_keys(config.FINNEY_GENESIS_HASH)
    assert set(pinned) == set(config.INFERENCE_LEDGER_KEYS)
    assert all(len(v) == 32 for v in pinned.values())


def test_an_environment_key_counts_only_off_finney(monkeypatch):
    from fugal_subnet import config

    monkeypatch.setattr(config, "INFERENCE_LEDGER_KEYS", {})   # as a release with no key
    key = world_of.public_bytes(world_of.signing_key(1))
    monkeypatch.setattr(config, "INFERENCE_LEDGER_KEYS_ENV", f"rehearsal={key.hex()}")
    assert artifact.pinned_keys("0x" + "11" * 32) == {"rehearsal": key}
    assert artifact.pinned_keys(config.FINNEY_GENESIS_HASH) == {}
    assert artifact.pinned_keys(config.FINNEY_GENESIS_HASH.upper().replace("0X", "0x")) == {}
    assert artifact.pinned_keys(None) == {}          # a genesis that could not be read
    monkeypatch.setattr(config, "INFERENCE_LEDGER_KEYS",
                        {"prod": {"public_key": key.hex(), "first_epoch": 0}})
    assert artifact.pinned_keys(config.FINNEY_GENESIS_HASH) == {"prod": key}
    other = world_of.public_bytes(world_of.signing_key(2))
    monkeypatch.setattr(config, "INFERENCE_LEDGER_KEYS_ENV", f"prod={other.hex()}")
    assert artifact.pinned_keys("0x" + "11" * 32) == {"prod": key}   # compiled wins


@pytest.mark.parametrize("text", ["a", "a=", "=aa", "a=zz", "a=" + "0" * 63, "a=" + "0" * 66])
def test_a_key_that_is_not_exactly_a_key_pins_nothing(text):
    with pytest.raises(ValueError):
        artifact.parse_keys(text)


def test_keys_parse():
    key = "ab" * 32
    assert artifact.parse_keys("") == {}
    assert artifact.parse_keys(f" k1={key} , k2={key.upper()} ,") == {
        "k1": bytes.fromhex(key), "k2": bytes.fromhex(key)}


# ── fetch ───────────────────────────────────────────────────────────────────

class _Store(http.server.BaseHTTPRequestHandler):
    files: dict[str, bytes] = {}
    headers_for: dict[str, dict[str, str]] = {}
    asked: list[dict[str, str]] = []
    redirect_to: str | None = None

    def do_GET(self):
        self.asked.append({k.lower(): v for k, v in self.headers.items()})
        if self.redirect_to:
            self.send_response(302)
            self.send_header("Location", self.redirect_to)
            self.end_headers()
            return
        body = self.files.get(self.path)
        if body is None:
            self.send_response(404)
            self.end_headers()
            return
        if isinstance(body, int):
            self.send_response(body)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        for name, value in self.headers_for.get(self.path, {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def store(world):
    """A local stand-in for the ledger store, on an ephemeral port."""
    handler = type("Store", (_Store,), {"files": {}, "headers_for": {}, "asked": [],
                                        "redirect_to": None})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    epoch = epoch_id_for_block(world.ledger_index)

    def put(files: Files, skip=()):
        for name, data in ((artifact.AGGREGATED, files.aggregated),
                           (artifact.SUMMARY, files.summary), (artifact.MANIFEST, files.manifest),
                           (artifact.SIGNATURE, files.signature),
                           (artifact.FINALIZED, files.finalized)):
            if name not in skip:
                handler.files[f"/{artifact.ARTIFACT_PATH}/{epoch}/{name}"] = data

    yield SimpleStore(base=base, epoch=epoch, put=put, handler=handler)
    server.shutdown()
    server.server_close()


class SimpleStore:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_fetch_reads_the_five_files_and_they_verify(world, store):
    files = world_of.publish(world, world_of.honest_rows(world))
    store.put(files)
    got = artifact.fetch(store.base, store.epoch)
    assert got == files
    assert len(verify(world, got).rows) == 4
    assert artifact.fetch(store.base + "/", store.epoch) == files


def test_an_epoch_without_finalized_is_not_published(world, store):
    with pytest.raises(artifact.NotPublished):
        artifact.fetch(store.base, store.epoch)
    store.put(world_of.publish(world, []), skip=(artifact.FINALIZED,))
    with pytest.raises(artifact.NotPublished):
        artifact.fetch(store.base, store.epoch)


def test_a_file_missing_behind_finalized_is_not_yet_not_never(world, store):
    store.put(world_of.publish(world, []), skip=(artifact.SUMMARY,))
    with pytest.raises(artifact.Unavailable):
        artifact.fetch(store.base, store.epoch)


def test_a_server_error_is_unavailable(world, store):
    store.put(world_of.publish(world, []))
    store.handler.files[f"/{artifact.ARTIFACT_PATH}/{store.epoch}/{artifact.MANIFEST}"] = 503
    with pytest.raises(artifact.Unavailable):
        artifact.fetch(store.base, store.epoch)


def test_a_redirect_is_not_followed(world, store):
    store.put(world_of.publish(world, []))
    store.handler.redirect_to = "https://elsewhere.invalid/ledger"
    with pytest.raises(artifact.Unavailable):
        artifact.fetch(store.base, store.epoch)


def test_a_file_past_its_cap_is_refused_unread(world, store):
    files = world_of.publish(world, [])
    store.put(files)
    path = f"/{artifact.ARTIFACT_PATH}/{store.epoch}/{artifact.SIGNATURE}"
    store.handler.files[path] = b"A" * (artifact.MAX_SIGNATURE_BYTES + 1)
    with pytest.raises(Refused) as e:
        artifact.fetch(store.base, store.epoch)
    assert e.value.reason == "oversize"


def test_a_compressed_response_is_refused_before_it_is_inflated(world, store):
    """A few kilobytes of gzip can inflate to far more than the cap, and a
    client that decodes on the fly hands over the inflated bytes before any
    count sees them. The fetch asks for the bytes as they are, and refuses a
    response that declares an encoding anyway."""
    import gzip

    files = world_of.publish(world, world_of.honest_rows(world))
    store.put(files)
    path = f"/{artifact.ARTIFACT_PATH}/{store.epoch}/{artifact.AGGREGATED}"
    bomb = gzip.compress(b"\n" * (2 * artifact.MAX_AGGREGATED_BYTES))
    assert len(bomb) < artifact.MAX_AGGREGATED_BYTES // 100
    store.handler.files[path] = bomb
    store.handler.headers_for[path] = {"Content-Encoding": "gzip"}
    with pytest.raises(Refused) as e:
        artifact.fetch(store.base, store.epoch)
    assert e.value.reason == "encoded"
    assert store.handler.asked and all(h.get("accept-encoding") == "identity"
                                       for h in store.handler.asked)


@pytest.mark.parametrize("encoding", ["gzip", "deflate", "br", "identity", "x-anything"])
def test_any_declared_encoding_is_refused(world, store, encoding):
    files = world_of.publish(world, [])
    store.put(files)
    path = f"/{artifact.ARTIFACT_PATH}/{store.epoch}/{artifact.MANIFEST}"
    store.handler.headers_for[path] = {"Content-Encoding": encoding}
    with pytest.raises(Refused) as e:
        artifact.fetch(store.base, store.epoch)
    assert e.value.reason == "encoded"


def test_the_cap_counts_the_bytes_on_the_wire(world, store, monkeypatch):
    """The body is read as it came, never through the client's decoder, and
    a body that says it is larger than the cap is refused unread."""
    import httpx

    def decoder(*a, **k):
        raise AssertionError("the fetch must not read through the decoder")

    monkeypatch.setattr(httpx.Response, "iter_bytes", decoder)
    files = world_of.publish(world, world_of.honest_rows(world))
    store.put(files)
    assert artifact.fetch(store.base, store.epoch) == files


def test_a_store_that_is_down_is_unavailable(world):
    with pytest.raises(artifact.Unavailable):
        artifact.fetch("http://127.0.0.1:1", epoch_id_for_block(world.ledger_index))


def test_the_fetch_has_one_time_budget(world):
    """The step can run inside the validator's wait before a retried epoch:
    a store that drips cannot stretch it past the budget."""
    files = world_of.publish(world, [])
    clock = {"calls": 0}

    def get(url, limit, timeout):
        clock["calls"] += 1
        assert 0 < timeout <= 0.2
        import time
        time.sleep(0.12)
        return files.finalized

    with pytest.raises(artifact.Unavailable, match="out of time"):
        artifact.fetch("https://ledger.invalid", "e1", get=get, budget_s=0.2)
    assert clock["calls"] <= 2
    assert artifact.FETCH_BUDGET_S <= 20 and artifact.FETCH_TIMEOUT_S <= artifact.FETCH_BUDGET_S


def test_a_transport_that_raises_anything_is_unavailable(world):
    def get(url, limit, timeout):
        raise OSError("no route")

    with pytest.raises(artifact.Unavailable):
        artifact.fetch("https://ledger.invalid", "e1", get=get)

    def too_much(url, limit, timeout):
        return b"x" * (limit + 1)

    with pytest.raises(Refused):
        artifact.fetch("https://ledger.invalid", "e1", get=too_much)


@pytest.mark.parametrize("url", ["http://ledger.example", "ftp://ledger.example", "ledger.example",
                                 "https://user:pw@ledger.example", "https://ledger.example/?a=1",
                                 "https://ledger.example/#x", "", "file:///etc"])
def test_the_store_url_is_plain_https(url):
    with pytest.raises(ValueError):
        artifact.artifact_url(url, "e00000001")


def test_the_artifact_url():
    assert artifact.artifact_url("https://ledger.example/base/", "e00000007") == (
        "https://ledger.example/base/inference/v1/e00000007")
    assert artifact.artifact_url("http://127.0.0.1:8000", "e00000007") == (
        "http://127.0.0.1:8000/inference/v1/e00000007")
    for bad in ("../e1", "e1/x", "", "e 1"):
        with pytest.raises(ValueError):
            artifact.artifact_url("https://ledger.example", bad)


def test_the_module_needs_only_the_standard_library_to_import():
    """`cryptography` and `httpx` are imported where they are used, so a
    missing one is a loud failure of that step and never of the import."""
    import ast

    tree = ast.parse(pathlib.Path(artifact.__file__).read_text(encoding="utf-8"))
    top = {a.name.split(".")[0] for n in tree.body if isinstance(n, ast.Import) for a in n.names}
    top |= {n.module.split(".")[0] for n in tree.body if isinstance(n, ast.ImportFrom)}
    assert top <= {"__future__", "base64", "binascii", "hashlib", "json", "re", "time",
                   "collections", "dataclasses", "functools", "pathlib", "urllib"}
