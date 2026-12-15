"""Google Vertex AI: a cloud upstream whose host names a region (from a
baked list) and whose credential is a token the relay makes from the miner's
service-account key. Also the rules every entry now shares: no forced or
refused field under another case, no model name the provider documents as a
customer's own resource.

What is held:
  - a template can make only the hosts its file lists, whatever value is
    pushed; a list whose templates could overlap, or that names a kind or
    auth style that is not built (Azure's per-customer hosts), does not load;
  - the region crosses only in the sealed push, is checked again in the
    relay, is reported in its attestation document, and cannot change
    without a restart;
  - the token is made with a throwaway key generated here and the list's own
    scope, refreshed before it runs out, made once for concurrent requests,
    sent only to the bound Vertex host, never returned or logged; the token
    service's refusals map to fixed answers;
  - only publisher-model paths are forwarded (no `endpoints/`, where tuned
    and customer models live);
  - Azure OpenAI and Microsoft Foundry are not in the list.

No call reaches Google: every host resolves to a local stand-in.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging

import pytest
from aiohttp import web

from fugal_subnet.inference.relay import contract, google_auth, keys, upstreams
from fugal_subnet.tee.provision import ProvisionError
from tests import test_inference_relay_support as support
from tests.inference_upstreams_reference import load_reference, reference_upstreams
from tests.test_inference_relay_support import ALICE, NODE_SECRET

# The cloud rows are in the reference list, not in the release image's list:
# see tests/inference_upstreams_reference.py.
pytestmark = pytest.mark.usefixtures(reference_upstreams.__name__)

LISTED = load_reference()
VERTEX, VERTEX_ANTHROPIC = LISTED["vertex"], LISTED["vertex_anthropic"]
FIXED_HOSTS = {u.host for u in LISTED.values() if u.template is None}
PROJECT = "fugal-test-proj"
TOKEN = "ya29.TEST-access-token-not-real-0001"
# --- a throwaway service-account key -------------------------------------------

_KEYS: dict = {}


def _rsa(bits: int = 2048):
    if bits not in _KEYS:
        from cryptography.hazmat.primitives.asymmetric import rsa

        _KEYS[bits] = rsa.generate_private_key(public_exponent=65537, key_size=bits)
    return _KEYS[bits]


def _pem(key) -> str:
    from cryptography.hazmat.primitives import serialization

    return key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                             serialization.NoEncryption()).decode()


def sa_doc(project: str = PROJECT, **changes) -> dict:
    """A service-account key file as Google issues it, for a key made here.
    Nobody's account."""
    email = f"relay-test@{project}.iam.gserviceaccount.com"
    doc = {
        "type": "service_account", "project_id": project, "private_key_id": "ab" * 20,
        "private_key": _pem(_rsa()), "client_email": email, "client_id": "123456789012345",
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
        "client_x509_cert_url": "https://www.googleapis.com/robot/v1/metadata/x509/"
                                + email.replace("@", "%40"),
        "universe_domain": "googleapis.com",
    }
    doc.update(changes)
    return {k: v for k, v in doc.items() if v is not None}


def sa_text(project: str = PROJECT, **changes) -> str:
    return json.dumps(sa_doc(project, **changes), indent=2)


# The publisher models a test push names: the relay serves no other model,
# and checks each one's provider-side logging switch.
MODELS = ["gemini-2.5-pro", "gemini-2.5-flash", "claude-haiku-4-5@20251001",
          "claude-x@20251001", "m"]


def _t(region: str, models=None) -> dict:
    """A Vertex target: a region and the models pushed for it."""
    return {"region": region, "models": list(models or MODELS)}


def _b64d(part: str) -> bytes:
    return base64.urlsafe_b64decode(part + "=" * (-len(part) % 4))


# --- templates: what host a pushed value can make --------------------------------


def test_a_vertex_region_makes_one_of_three_documented_hosts():
    t = VERTEX.template
    assert t.host_for("global") == "aiplatform.googleapis.com"
    assert t.host_for("us") == "aiplatform.us.rep.googleapis.com"
    assert t.host_for("eu") == "aiplatform.eu.rep.googleapis.com"
    assert t.host_for("us-central1") == "us-central1-aiplatform.googleapis.com"
    assert t.host_for("europe-west4") == "europe-west4-aiplatform.googleapis.com"
    for template in (VERTEX.template, VERTEX_ANTHROPIC.template):
        hosts = template.all_hosts()
        assert len(set(hosts)) == len(template.regions)
        assert all(h.endswith(".googleapis.com") and "aiplatform" in h for h in hosts)


@pytest.mark.parametrize("value", [
    "us-central2", "US-CENTRAL1", "us-central1.", "us-central1.evil.com", "evil.com",
    "global.", ".global", "", " us-central1", "us-central1 ", "us_central1", "../us",
    "us-central1/x", "us-central1@x", "uk", "mars-east1", "us-centraе1", None, 7,
])
def test_a_region_not_in_the_file_makes_no_host(value):
    with pytest.raises(upstreams.UpstreamListError):
        VERTEX.template.host_for(value)


def test_the_anthropic_entry_has_its_own_shorter_region_list():
    assert VERTEX_ANTHROPIC.template.host_for("us-east5") == "us-east5-aiplatform.googleapis.com"
    with pytest.raises(upstreams.UpstreamListError):
        VERTEX_ANTHROPIC.template.host_for("us-central1")


def test_no_template_reaches_a_fixed_host_or_a_token_host():
    token_hosts = {u.token_host for u in LISTED.values() if u.token_host}
    assert token_hosts == {"oauth2.googleapis.com"}
    for u in LISTED.values():
        if u.template is None:
            continue
        for host in FIXED_HOSTS | token_hosts:
            assert not u.template.covers(host), (u.provider, host)
    # the Gemini API key's host and Vertex's are different hosts
    assert "generativelanguage.googleapis.com" not in VERTEX.template.all_hosts()


_FIXED_ROW = {"provider": "fixed", "class": "maker", "host": "api.example.com",
              "paths": ["/v1/chat/completions"], "auth": "bearer", "wire": "openai"}
_VERTEX_ROW = {"provider": "vx", "class": "cloud",
               "host_template": {"kind": "vertex_region", "suffix": "googleapis.com",
                                 "regions": ["us-central1", "global"]},
               "paths": ["/v1/projects/{project}/locations/{region}/publishers/google/models/"],
               "auth": "google-service-account", "token_host": "oauth2.googleapis.com",
               "token_scope": "https://www.googleapis.com/auth/cloud-platform.read-only",
               "wire": "gemini"}
# The per-customer Azure template that was built and then taken out: neither
# its kind nor its auth style loads.
_AZURE_ROW = {"provider": "az", "class": "cloud",
              "host_template": {"kind": "azure_resource", "suffix": "openai.azure.com"},
              "paths": ["/openai/v1/chat/completions"], "auth": "api-key", "wire": "openai"}


def _parse(*rows):
    return upstreams.parse(json.dumps({"schema": "fugal.inference.upstreams/1",
                                       "upstreams": list(rows)}))


def _with(row, **changes):
    out = json.loads(json.dumps(row))
    for k, v in changes.items():
        if v is None:
            out.pop(k, None)
        elif k == "host_template":
            out[k] = {**out[k], **v}
            out[k] = {kk: vv for kk, vv in out[k].items() if vv is not None}
        else:
            out[k] = v
    return out


def test_the_reference_rows_load():
    listed = _parse(_FIXED_ROW, _VERTEX_ROW)
    assert listed["vx"].template.kind == "vertex_region" and listed["vx"].host == ""
    assert listed["vx"].token_scope.endswith("/cloud-platform.read-only")


@pytest.mark.parametrize("rows", [
    # Azure's per-customer hosts are not built: the kind and the auth style
    [_AZURE_ROW],
    [_with(_AZURE_ROW, auth="bearer")],
    [_with(_FIXED_ROW, auth="api-key")],
    # a vertex suffix that is not a plain name
    [_with(_VERTEX_ROW, host_template={"suffix": "*.googleapis.com"})],
    [_with(_VERTEX_ROW, host_template={"suffix": "googleapis.com."})],
    [_with(_VERTEX_ROW, host_template={"suffix": "GoogleApis.com"})],
    [_with(_VERTEX_ROW, host_template={"suffix": "googleapis.com:443"})],
    [_with(_VERTEX_ROW, host_template={"suffix": "googleapis.c\u043em"})],
    [_with(_VERTEX_ROW, host_template={"suffix": ""})],
    [_with(_VERTEX_ROW, host_template={"kind": "wildcard"})],
    [_with(_VERTEX_ROW, host_template={"extra": 1})],
    # a host and a template, or neither
    [_with(_VERTEX_ROW, host="aiplatform.googleapis.com")],
    [_with(_VERTEX_ROW, host_template=None)],
    # credentials that do not fit the template; the scope is baked and Google's
    [_with(_VERTEX_ROW, token_scope=None)],
    [_with(_VERTEX_ROW, token_scope="https://evil.example/auth/cloud-platform")],
    [_with(_VERTEX_ROW, token_scope="https://www.googleapis.com/auth/cloud-platform x")],
    [_with(_VERTEX_ROW, token_scope="cloud-platform")],
    [_with(_FIXED_ROW, token_scope="https://www.googleapis.com/auth/cloud-platform")],
    # refused model prefixes are a few lower-case shapes
    [_with(_FIXED_ROW, refuse_model_prefixes=[])],
    [_with(_FIXED_ROW, refuse_model_prefixes=["ARN:"])],
    [_with(_FIXED_ROW, refuse_model_prefixes=["ft:", "ft:"])],
    [_with(_FIXED_ROW, refuse_model_prefixes=[f"p{i}:" for i in range(9)])],
    [_with(_FIXED_ROW, refuse_model_prefixes=["x" * 40])],
    [_with(_FIXED_ROW, refuse_model_prefixes=[""])],
    [_with(_FIXED_ROW, token_host="oauth2.googleapis.com")],
    [_with(_FIXED_ROW, auth="google-service-account")],
    [_with(_VERTEX_ROW, auth="bearer", token_host=None)],
    [_with(_VERTEX_ROW, token_host=None)],
    [_with(_VERTEX_ROW, token_host="https://oauth2.googleapis.com/token")],
    [_with(_VERTEX_ROW, token_host="OAUTH2.googleapis.com")],
    # vertex regions and paths
    [_with(_VERTEX_ROW, host_template={"regions": None})],
    [_with(_VERTEX_ROW, host_template={"regions": []})],
    [_with(_VERTEX_ROW, host_template={"regions": ["US-CENTRAL1"]})],
    [_with(_VERTEX_ROW, host_template={"regions": ["us-central1", "us-central1"]})],
    [_with(_VERTEX_ROW, host_template={"regions": ["central"]})],
    [_with(_VERTEX_ROW, host_template={"regions": ["us-central1.evil"]})],
    [_with(_VERTEX_ROW, paths=["/v1/projects/p/locations/r/publishers/google/models/"])],
    [_with(_VERTEX_ROW, paths=["/v1/projects/{project}/locations/{region}/x/{region}/models/"])],
    [_with(_VERTEX_ROW, paths=["/v1/projects/{project}/locations/{region}/publishers/google"])],
    [_with(_VERTEX_ROW, paths=["/v1/projects/{project}/locations/{region}/../models/"])],
    [_with(_VERTEX_ROW, paths=["/v1/projects/{project}/locations/{region}/models/",
                               "/v1/x/"])],
    [_with(_VERTEX_ROW, paths=["/v1/projects/{project}/locations/{region}/{host}/models/"])],
    [_with(_VERTEX_ROW, wire="openai")],
    [_with(_VERTEX_ROW, force_body={"zdr": True})],          # gemini wire: never forced
    # overlaps: a template covering a fixed host or the token host
    [_VERTEX_ROW, _with(_FIXED_ROW, host="aiplatform.googleapis.com")],
    [_VERTEX_ROW, _with(_FIXED_ROW, host="us-central1-aiplatform.googleapis.com")],
    [_VERTEX_ROW, _with(_FIXED_ROW, host="oauth2.googleapis.com")],
    [_with(_VERTEX_ROW, token_host="api.example.com"), _FIXED_ROW],
    [_with(_VERTEX_ROW, token_host="us-central1-aiplatform.googleapis.com")],
    # two vertex entries on the same hosts that are not one service
    [_VERTEX_ROW, _with(_VERTEX_ROW, provider="vx2", **{"class": "reseller"})],
    [_VERTEX_ROW, _with(_VERTEX_ROW, provider="vx2", token_host="oauth2.example.com")],
    [_VERTEX_ROW, _with(_VERTEX_ROW, provider="vx2",
                        token_scope="https://www.googleapis.com/auth/cloud-platform")],
])
def test_a_template_that_could_reach_outside_its_domain_does_not_load(rows):
    with pytest.raises(upstreams.UpstreamListError):
        _parse(*rows)


def test_two_vertex_entries_of_one_service_may_share_regional_hosts():
    anthropic = _with(_VERTEX_ROW, provider="vx-anthropic", wire="anthropic",
                      paths=["/v1/projects/{project}/locations/{region}/publishers/"
                             "anthropic/models/"])
    assert set(_parse(_VERTEX_ROW, anthropic)) == {"vx", "vx-anthropic"}


# --- binding: the pushed values, checked again ------------------------------------


def test_bind_makes_the_host_and_the_paths_and_reports_them():
    vx = upstreams.bind(VERTEX, _t("us-central1"), PROJECT)
    assert vx.host == "us-central1-aiplatform.googleapis.com"
    assert vx.paths == (f"/v1/projects/{PROJECT}/locations/us-central1/publishers/google/"
                        "models/",)
    assert dict(vx.target) == {"host": vx.host, "project": PROJECT, "region": "us-central1",
                               "models": MODELS}
    # a fixed entry is returned as it is
    assert upstreams.bind(LISTED["openai"], {}) is LISTED["openai"]


@pytest.mark.parametrize("target,project", [
    (_t("us-central2"), PROJECT), (_t("us-central1"), ""),
    (_t("us-central1"), "Bad-Project"), (_t("us-central1"), "p/../x"),
    (_t("us-central1"), "proj-"), (_t("us-central1"), "abc"),
    ({}, PROJECT),
])
def test_bind_refuses_a_bad_vertex_target(target, project):
    with pytest.raises(upstreams.UpstreamListError):
        upstreams.bind(VERTEX, target, project)


# --- the model rule and the echo rule ---------------------------------------------


def test_a_vertex_path_names_one_model_under_the_bound_prefix():
    vx = upstreams.bind(VERTEX, _t("us-central1"), PROJECT)
    va = upstreams.bind(VERTEX_ANTHROPIC, _t("us-east5"), PROJECT)
    base = vx.paths[0]
    assert upstreams.check_model(vx, base + "gemini-2.5-pro:generateContent", b"{}",
                                 "gemini-2.5-pro") == {}
    assert upstreams.check_model(vx, base + "gemini-2.5-pro:streamGenerateContent", b"{}",
                                 "gemini-2.5-pro") == {}
    assert upstreams.check_model(va, va.paths[0] + "claude-haiku-4-5@20251001:rawPredict",
                                 b"{}", "claude-haiku-4-5@20251001") == {}
    other_project = base.replace(PROJECT, "someone-elses")
    other_region = base.replace("us-central1", "us-east1")
    for path, model, code in [
        (other_project + "gemini-2.5-pro:generateContent", "gemini-2.5-pro", "path_not_allowed"),
        (other_region + "gemini-2.5-pro:generateContent", "gemini-2.5-pro", "path_not_allowed"),
        (base + "gemini-2.5-pro:predict", "gemini-2.5-pro", "path_not_allowed"),
        (base + "gemini-2.5-pro:rawPredict", "gemini-2.5-pro", "path_not_allowed"),
        (base + "gemini-2.5-pro", "gemini-2.5-pro", "path_not_allowed"),
        (base + "x/gemini-2.5-pro:generateContent", "gemini-2.5-pro", "path_not_allowed"),
        (base.replace("google", "anthropic") + "m:generateContent", "m", "path_not_allowed"),
        (base + "gemini-2.5-pro:generateContent", "gemini-2.5-flash", "model_mismatch"),
    ]:
        with pytest.raises(upstreams.Refused) as e:
            upstreams.check_model(vx, path, b"{}", model)
        assert e.value.code == code, path
    with pytest.raises(upstreams.Refused) as e:
        upstreams.check_model(va, va.paths[0] + "m:rawPredict", b'{"model":"other"}', "m")
    assert e.value.code == "model_mismatch"


def test_a_cloud_entry_takes_only_gemini_s_stream_query():
    vx = upstreams.bind(VERTEX, _t("global"), PROJECT)
    assert upstreams.clean_query(vx, "alt=sse") == "alt=sse"
    va = upstreams.bind(VERTEX_ANTHROPIC, _t("global"), PROJECT)
    for u, query in [(vx, "key=abc"), (vx, "alt=sse&alt=sse"), (va, "beta=true"),
                     (va, "alt=sse&key=x")]:
        with pytest.raises(upstreams.Refused):
            upstreams.clean_query(u, query)


def test_the_auth_header_of_the_service_account_style():
    assert VERTEX.auth_header("tok") == ("authorization", "Bearer tok")


def test_azure_and_foundry_are_not_shipped():
    """A Foundry resource also answers on <resource>.openai.azure.com and can
    serve imported custom weights, with their own tokenizer, under any model
    and deployment name: no reply-side check can tell. Both entries are out
    until each deployment can be bound to a catalog model
    (docs/INFERENCE_UPSTREAMS.md)."""
    assert not {"azure", "foundry"} & set(LISTED)
    assert upstreams.TEMPLATE_KINDS == ("vertex_region",)
    assert "api-key" not in upstreams.AUTH_STYLES
    for u in LISTED.values():
        hosts = u.template.all_hosts() if u.template else (u.host,)
        assert not any(h.endswith((".azure.com", ".azure.us", ".azure.cn")) for h in hosts)
    schema = contract.load_schema("upstreams")["properties"]["upstreams"]["items"]
    assert schema["properties"]["host_template"]["properties"]["kind"] == {
        "enum": ["vertex_region"]}


# --- service-account keys -----------------------------------------------------------


def test_a_service_account_key_is_parsed_and_only_the_key_object_is_kept():
    sa = google_auth.parse_service_account(sa_text(), token_host="oauth2.googleapis.com")
    assert sa.project_id == PROJECT
    assert "PRIVATE" not in repr(sa) and "relay-test" not in repr(sa)
    assert not any(isinstance(v, str) and "PRIVATE KEY" in v for v in vars(sa).values())


@pytest.mark.parametrize("changes", [
    {"type": "authorized_user"},
    {"project_id": "Bad_Project"}, {"project_id": "abc"}, {"project_id": "proj-"},
    {"project_id": "a" * 31},
    {"client_email": "relay-test@other-project.iam.gserviceaccount.com"},
    {"client_email": f"relay-test@{PROJECT}.iam.gserviceaccount.com.evil.com"},
    {"client_email": "123-compute@developer.gserviceaccount.com"},
    {"client_email": "x@y@" + PROJECT + ".iam.gserviceaccount.com"},
    {"private_key_id": "zz" * 20}, {"private_key_id": "ab"},
    {"token_uri": "https://evil.example/token"},
    {"token_uri": "https://accounts.google.com/o/oauth2/token"},
    {"universe_domain": "example.com"},
    {"auth_uri": "https://evil.example/auth"},
    {"client_id": "abc"},
    {"client_x509_cert_url": "https://evil.example/x509"},
    {"private_key": "-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----\n"},
    {"private_key": "not a key"},
    {"extra_field": "x"},
    {"type": None}, {"private_key": None}, {"client_email": None},
    {"client_id": 123},
])
def test_a_service_account_key_that_is_not_googles_shape_is_refused(changes):
    with pytest.raises(google_auth.CredentialError):
        google_auth.parse_service_account(sa_text(**changes), token_host="oauth2.googleapis.com")


def test_weak_encrypted_or_non_rsa_keys_are_refused():
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    small = _rsa(1024)
    ec_key = ec.generate_private_key(ec.SECP256R1())
    encrypted = _rsa().private_bytes(serialization.Encoding.PEM,
                                     serialization.PrivateFormat.PKCS8,
                                     serialization.BestAvailableEncryption(b"pw")).decode()
    for pem in (_pem(small), _pem(ec_key), encrypted):
        with pytest.raises(google_auth.CredentialError):
            google_auth.parse_service_account(sa_text(private_key=pem),
                                              token_host="oauth2.googleapis.com")
    for text in ("", "{}", "[]", "not json", '{"type":"service_account","type":"x"}',
                 "x" * 9000, None, 5):
        with pytest.raises(google_auth.CredentialError):
            google_auth.parse_service_account(text, token_host="oauth2.googleapis.com")


def test_the_jwt_is_rs256_with_googles_claims_and_verifies():
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    sa = google_auth.parse_service_account(sa_text(), token_host="oauth2.googleapis.com")
    jwt = sa.assertion("https://oauth2.googleapis.com/token", 1_800_000_000,
                       google_auth.DEFAULT_SCOPE)
    head, claims, signature = jwt.split(".")
    assert json.loads(_b64d(head)) == {"alg": "RS256", "typ": "JWT", "kid": "ab" * 20}
    assert json.loads(_b64d(claims)) == {
        "iss": f"relay-test@{PROJECT}.iam.gserviceaccount.com",
        "scope": "https://www.googleapis.com/auth/cloud-platform.read-only",
        "aud": "https://oauth2.googleapis.com/token",
        "iat": 1_800_000_000, "exp": 1_800_003_600}
    _rsa().public_key().verify(_b64d(signature), f"{head}.{claims}".encode(),
                               padding.PKCS1v15(), hashes.SHA256())
    body = google_auth.token_request(sa, "oauth2.googleapis.com", 1_800_000_000,
                                     google_auth.DEFAULT_SCOPE).decode()
    from urllib.parse import parse_qs

    form = parse_qs(body)
    assert form["grant_type"] == ["urn:ietf:params:oauth:grant-type:jwt-bearer"]
    assert form["assertion"][0].count(".") == 2


@pytest.mark.parametrize("status,body,expected", [
    (200, {"access_token": TOKEN, "token_type": "Bearer", "expires_in": 3599}, (TOKEN, 3599)),
    (200, {"access_token": TOKEN, "token_type": "bearer", "expires_in": 7200}, (TOKEN, 3600)),
    (400, {"error": "invalid_grant", "error_description": "Invalid JWT Signature."},
     (401, "provider_credential_refused")),
    (401, {"error": "invalid_client"}, (401, "provider_credential_refused")),
    (403, {"error": "access_denied"}, (401, "provider_credential_refused")),
    (429, {}, (429, "token_rate_limited")),
    (500, {}, (502, "token_endpoint_failed")),
    (302, {}, (502, "token_endpoint_failed")),
    (200, "not json", (502, "token_endpoint_failed")),
    (200, [], (502, "token_endpoint_failed")),
    (200, {"access_token": TOKEN, "token_type": "MAC", "expires_in": 3599},
     (502, "token_endpoint_failed")),
    (200, {"access_token": "tok with space and more", "token_type": "Bearer",
           "expires_in": 3599}, (502, "token_endpoint_failed")),
    (200, {"access_token": TOKEN + "\r\nx-injected: 1", "token_type": "Bearer",
           "expires_in": 3599}, (502, "token_endpoint_failed")),
    (200, {"access_token": "short", "token_type": "Bearer", "expires_in": 3599},
     (502, "token_endpoint_failed")),
    (200, {"access_token": TOKEN, "token_type": "Bearer", "expires_in": True},
     (502, "token_endpoint_failed")),
    (200, {"access_token": TOKEN, "token_type": "Bearer", "expires_in": "3599"},
     (502, "token_endpoint_failed")),
    (200, {"access_token": TOKEN, "token_type": "Bearer", "expires_in": 10},
     (502, "token_endpoint_failed")),
    (200, {"access_token": TOKEN, "token_type": "Bearer"}, (502, "token_endpoint_failed")),
])
def test_the_token_reply_is_read_strictly(status, body, expected):
    raw = body.encode() if isinstance(body, str) else json.dumps(body).encode()
    if isinstance(expected[0], str):
        assert google_auth.read_token_reply(status, raw) == expected
    else:
        with pytest.raises(google_auth.TokenError) as e:
            google_auth.read_token_reply(status, raw)
        assert (e.value.status, e.value.code) == expected
        assert TOKEN not in str(e.value)


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _token_service(replies):
    """A fake token service: answers from `replies` in turn, records calls."""
    calls = []

    async def fetch(url, body):
        calls.append((url, body))
        await asyncio.sleep(0.01)
        status, doc = replies[min(len(calls), len(replies)) - 1]
        return status, json.dumps(doc).encode()

    return fetch, calls


def _ok(token=TOKEN, lifetime=3599):
    return 200, {"access_token": token, "token_type": "Bearer", "expires_in": lifetime}


def test_a_token_is_made_once_reused_and_refreshed_before_it_runs_out():
    sa = google_auth.parse_service_account(sa_text(), token_host="oauth2.googleapis.com")
    clock = _Clock()
    fetch, calls = _token_service([_ok(TOKEN), _ok(TOKEN + "-2")])
    cache = google_auth.TokenCache("oauth2.googleapis.com", google_auth.DEFAULT_SCOPE, fetch,
                                   clock=clock, wall=lambda: 1_800_000_000)

    async def run():
        # ten requests at once: one token request
        got = await asyncio.gather(*(cache.get("slot1", sa) for _ in range(10)))
        assert got == [TOKEN] * 10 and len(calls) == 1
        assert calls[0][0] == "https://oauth2.googleapis.com/token"
        clock.now += 3599 - google_auth.REFRESH_MARGIN_S - 1
        assert await cache.get("slot1", sa) == TOKEN and len(calls) == 1
        clock.now += 2          # inside the refresh margin: a new one
        assert await cache.get("slot1", sa) == TOKEN + "-2" and len(calls) == 2
        # another slot has its own token
        assert await cache.get("slot2", sa) == TOKEN + "-2" and len(calls) == 3

    asyncio.run(run())


def test_a_refused_token_is_not_remembered():
    sa = google_auth.parse_service_account(sa_text(), token_host="oauth2.googleapis.com")
    fetch, calls = _token_service([(400, {"error": "invalid_grant"}), _ok()])
    cache = google_auth.TokenCache("oauth2.googleapis.com", google_auth.DEFAULT_SCOPE, fetch)

    async def run():
        with pytest.raises(google_auth.TokenError):
            await cache.get("slot1", sa)
        assert await cache.get("slot1", sa) == TOKEN and len(calls) == 2

    asyncio.run(run())


# --- the push ------------------------------------------------------------------------

def _payload(**targets) -> dict:
    keys_ = {"anthropic": ["sk-ant-key-number-one"]}
    out = {"hotkey_ss58": ALICE, "node_secret": NODE_SECRET, "provider_keys": keys_}
    if targets:
        out["provider_targets"] = {}
        for provider, target in targets.items():
            keys_[provider] = [sa_text()] if provider.startswith("vertex") else \
                [f"TESTKEY-{provider}-0001"]
            out["provider_targets"][provider] = target
    return out


def test_a_push_with_targets_is_validated_and_reported():
    payload = _payload(vertex=_t("us-central1"), vertex_anthropic=_t("global"))
    assert keys.validate_payload(payload, LISTED) == payload
    report = keys.provider_report(payload, LISTED)
    by = {row["provider"]: row for row in report}
    assert "target" not in by["anthropic"]
    assert by["vertex_anthropic"]["target"]["host"] == "aiplatform.googleapis.com"
    assert by["vertex"]["target"] == {"host": "us-central1-aiplatform.googleapis.com",
                                      "project": PROJECT, "region": "us-central1",
                                      "models": MODELS}
    assert "PRIVATE" not in json.dumps(report)


@pytest.mark.parametrize("mutate,match", [
    (lambda p: p["provider_targets"].pop("vertex"), "is required"),
    (lambda p: p["provider_targets"].update(openai=_t("global")), "not a templated"),
    (lambda p: p["provider_targets"].update(vertex_anthropic=_t("global")), "no keys"),
    (lambda p: p["provider_targets"].update(azure={"resource": "x"}), "not a templated"),
    (lambda p: p["provider_targets"]["vertex"].update(host="evil.example"), "exactly"),
    (lambda p: p["provider_targets"]["vertex"].update(region="evil.example"), "region"),
    (lambda p: p["provider_targets"]["vertex"].update(region="EVIL"), "region"),
    (lambda p: p["provider_targets"]["vertex"].update(region="mars-east1"), "region"),
    (lambda p: p["provider_targets"]["vertex"].update(project="other"), "exactly"),
    (lambda p: p.update(provider_targets=[]), "must be an object"),
    (lambda p: p["provider_keys"]["vertex"].append(sa_text("another-project")), "same project"),
    (lambda p: p["provider_keys"].update(vertex=["AIzaNOTASERVICEACCOUNT"]), "not JSON"),
    (lambda p: p["provider_keys"].update(vertex=[sa_text(token_uri="https://evil.example/t")]),
     "token"),
])
def test_a_bad_target_or_cloud_key_is_refused_without_echoing_it(mutate, match):
    payload = _payload(vertex=_t("us-central1"))
    mutate(payload)
    with pytest.raises(ProvisionError, match=match) as e:
        keys.validate_payload(payload, LISTED)
    for value in ("evil.example", "EVIL", "mars-east1", "BEGIN PRIVATE KEY", "AIzaNOT"):
        assert value not in str(e.value)


def test_the_store_holds_the_parsed_account_and_the_bound_entries():
    store = keys.KeyStore(LISTED)
    payload = _payload(vertex=_t("global"))
    store.accept(payload)
    slot = contract.slot_id(bytes.fromhex(NODE_SECRET), payload["provider_keys"]["vertex"][0])
    held = store.key_for("vertex", slot)
    assert isinstance(held, google_auth.ServiceAccount) and held.project_id == PROJECT
    assert store.upstream_for("vertex").host == "aiplatform.googleapis.com"
    assert store.upstream_for("vertex_anthropic") is None
    assert store.upstream_for("anthropic") is LISTED["anthropic"]
    assert store.provider_slots() == keys.provider_report(payload, LISTED)
    # the values cannot change without a restart
    with pytest.raises(ProvisionError, match="already provisioned"):
        store.accept(_payload(vertex=_t("us-central1")))
    assert store.upstream_for("vertex").host == "aiplatform.googleapis.com"


# --- end to end through the relay ----------------------------------------------------


@pytest.fixture
def make_world():
    yield from support.worlds()


LOG_TOKEN = "ya29.TEST-logging-scope-token-not-real-02"
NOT_CONFIGURED = (404, {"error": {"code": 404, "message": "not found",
                                  "status": "NOT_FOUND"}})


class CloudStandIn:
    """Answers as the token service and Vertex would, by the host the relay
    called."""

    def __init__(self) -> None:
        self.token_replies = [_ok()]
        # scope -> replies, overriding token_replies for tokens of that scope
        self.token_replies_by_scope = {}
        self.token_calls = 0
        self.token_scopes = []
        self.status = 200
        self.error_body = None
        # model -> (status, body) of its fetchPublisherModelConfig; default:
        # never configured, which Google answers 404 NOT_FOUND (logging off)
        self.config = {}
        self.config_calls = []

    async def __call__(self, request: web.Request, body: bytes):
        host = request.headers["host"]
        if host == "oauth2.googleapis.com":
            from urllib.parse import parse_qs

            self.token_calls += 1
            assertion = parse_qs(body.decode())["assertion"][0]
            scope = json.loads(_b64d(assertion.split(".")[1]))["scope"]
            self.token_scopes.append(scope)
            replies = self.token_replies_by_scope.get(scope, self.token_replies)
            n = self.token_scopes.count(scope)
            status, doc = replies[min(n, len(replies)) - 1]
            if status == 200 and scope == google_auth.FALLBACK_SCOPE and "access_token" in doc \
                    and doc["access_token"] == TOKEN:
                doc = {**doc, "access_token": LOG_TOKEN}
            if status == 302:
                return web.Response(status=302, headers={"location": "https://evil.example/"})
            return web.json_response(doc, status=status)
        model = request.path.rsplit("/", 1)[1].split(":")[0]
        if request.method == "GET" and request.path.endswith(":fetchPublisherModelConfig"):
            self.config_calls.append((host, request.path, request.headers["authorization"]))
            status, doc = self.config.get(model, NOT_CONFIGURED)
            return web.json_response(doc, status=status)
        if self.status != 200:
            return web.json_response(self.error_body, status=self.status,
                                     headers={"retry-after": "7"})
        if "/publishers/google/" in request.path:
            return web.json_response({
                "candidates": [{"content": {"parts": [{"text": "hello"}]}}],
                "modelVersion": model,
                "usageMetadata": {"promptTokenCount": 9, "candidatesTokenCount": 4}})
        return web.json_response({"id": "msg_v", "type": "message", "model": model,
                                  "content": [{"type": "text", "text": "hello"}],
                                  "usage": {"input_tokens": 9, "output_tokens": 4}})


def _cloud_world(make_world):
    w = make_world(rate=1000.0, burst=1000)
    stand_in = CloudStandIn()
    w.upstream.respond = stand_in
    payload = w.payload(provider_keys={
        "anthropic": ["sk-ant-TESTKEY-anthropic-one"], "vertex": [sa_text()],
        "vertex_anthropic": [sa_text()]},
        provider_targets={"vertex": _t("us-central1"),
                          "vertex_anthropic": _t("us-east5")})
    w.provision(payload)
    _settled(w)
    w.after_push = len(w.upstream.calls)
    stand_in.tokens_after_push = stand_in.token_calls
    return w, stand_in


def _settled(w, timeout: float = 10) -> None:
    """Wait for the relay's first provider-side logging round."""
    import time

    deadline = time.monotonic() + timeout
    while not w.relay._logging_ready:
        assert time.monotonic() < deadline, "the first logging round did not finish"
        time.sleep(0.02)


def _new_calls(w) -> list[dict]:
    return w.upstream.calls[w.after_push:]


def _recheck(w) -> None:
    """One round of the relay's periodic logging check, now."""
    w.loop.run(w.relay.logging.refresh_all())


def _h(provider: str, model: str, key: str, **extra) -> dict:
    return {"x-fugal-node-key": NODE_SECRET, "x-fugal-provider": provider,
            "x-fugal-slot": contract.slot_id(bytes.fromhex(NODE_SECRET), key),
            "x-fugal-upstream-model": model, "x-fugal-request-id": "01JTESTREQUESTID0000000000",
            "x-fugal-epoch": "27050", "content-type": "application/json", **extra}


def _err(body: bytes) -> str:
    return json.loads(body)["error"]


GEMINI = f"/v1/projects/{PROJECT}/locations/us-central1/publishers/google/models/"
CLAUDE = f"/v1/projects/{PROJECT}/locations/us-east5/publishers/anthropic/models/"


def test_vertex_makes_a_token_once_and_sends_it_only_to_the_vertex_host(make_world, caplog):
    caplog.set_level(logging.DEBUG)
    w, stand_in = _cloud_world(make_world)
    # the push: one logging-scope token, one config read per pushed model
    pushed = w.upstream.calls[:w.after_push]
    reads = [c for c in pushed if c["target"].endswith(":fetchPublisherModelConfig")]
    assert len(reads) == 2 * len(MODELS)
    assert stand_in.token_scopes == [google_auth.FALLBACK_SCOPE]
    for _ in range(3):
        status, headers, body = w.call(GEMINI + "gemini-2.5-pro:generateContent",
                                       headers=_h("vertex", "gemini-2.5-pro", sa_text()),
                                       body={"contents": []})
        assert status == 200, body
        assert TOKEN.encode() not in body and TOKEN not in json.dumps(headers)
    # serving: one token of the list's inference scope, then three calls with it
    assert stand_in.token_scopes == [google_auth.FALLBACK_SCOPE, VERTEX.token_scope]
    token_call, *served = _new_calls(w)
    assert token_call["target"] == "/token" and token_call["method"] == "POST"
    assert dict(token_call["headers"])["host"] == "oauth2.googleapis.com"
    assert b"grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer" in \
        token_call["body"]
    assert len(served) == 3
    for call in served:
        got = dict(call["headers"])
        assert got["host"] == "us-central1-aiplatform.googleapis.com"
        assert got["authorization"] == f"Bearer {TOKEN}"
        assert call["target"] == GEMINI + "gemini-2.5-pro:generateContent"
    # each token reached only Vertex hosts, and no log line
    for call in w.upstream.calls:
        host = dict(call["headers"])["host"]
        if not host.endswith("aiplatform.googleapis.com"):
            text = json.dumps(call["headers"]) + call["body"].decode("latin-1")
            assert TOKEN not in text and LOG_TOKEN not in text
    for call in reads:
        assert dict(call["headers"])["authorization"] == f"Bearer {LOG_TOKEN}"
    assert TOKEN not in caplog.text and LOG_TOKEN not in caplog.text
    assert "PRIVATE" not in caplog.text
    signed = json.loads(base64.b64decode(headers["x-fugal-receipt-payload"]))
    assert (signed["upstream_host"], signed["model_echo"], signed["input_tokens"],
            signed["output_tokens"]) == ("us-central1-aiplatform.googleapis.com",
                                         "gemini-2.5-pro", 9, 4)
    assert set(w.resolver.asked) == {"oauth2.googleapis.com",
                                     "us-central1-aiplatform.googleapis.com",
                                     "us-east5-aiplatform.googleapis.com"}


def test_vertex_refuses_another_project_region_publisher_or_method_before_a_token(make_world):
    w, stand_in = _cloud_world(make_world)
    h = _h("vertex", "gemini-2.5-pro", sa_text())
    for target, code in [
        (GEMINI.replace(PROJECT, "someone-elses") + "gemini-2.5-pro:generateContent",
         "path_not_allowed"),
        (GEMINI.replace("us-central1", "us-east1") + "gemini-2.5-pro:generateContent",
         "path_not_allowed"),
        (GEMINI.replace("google", "anthropic") + "gemini-2.5-pro:generateContent",
         "path_not_allowed"),
        (GEMINI + "gemini-2.5-pro:predict", "path_not_allowed"),
        (GEMINI + "gemini-2.5-flash:generateContent", "model_mismatch"),
        (GEMINI + "gemini-2.5-pro:generateContent?key=AIzaX", "bad_query"),
        ("/v1beta/models/gemini-2.5-pro:generateContent", "path_not_allowed"),
    ]:
        status, _h2, body = w.call(target, headers=h, body={"contents": []})
        assert status in (400, 403) and _err(body) == code, target
    assert _new_calls(w) == [] and stand_in.token_calls == stand_in.tokens_after_push
    status, _h2, _b = w.call(GEMINI + "gemini-2.5-pro:streamGenerateContent?alt=sse",
                             headers=h, body={"contents": []})
    assert status == 200


def test_vertex_anthropic_forces_the_version_and_takes_the_model_from_the_path(make_world):
    w, _s = _cloud_world(make_world)
    h = _h("vertex_anthropic", "claude-haiku-4-5@20251001", sa_text())
    raw = b'{"max_tokens":5,"messages":[]}'
    status, _h2, body = w.call(CLAUDE + "claude-haiku-4-5@20251001:rawPredict", headers=h,
                               body=raw)
    assert status == 200, body
    call = w.upstream.calls[-1]
    assert dict(call["headers"])["host"] == "us-east5-aiplatform.googleapis.com"
    assert call["body"] == b'{"anthropic_version":"vertex-2023-10-16","max_tokens":5,' \
                           b'"messages":[]}'
    status, _h2, body = w.call(CLAUDE + "claude-haiku-4-5@20251001:rawPredict", headers=h,
                               body=b'{"anthropic_version":"2023-06-01","messages":[]}')
    assert (status, _err(body)) == (400, "forced_field")


@pytest.mark.parametrize("reply,status,code", [
    ((400, {"error": "invalid_grant"}), 401, "provider_credential_refused"),
    ((401, {"error": "invalid_client"}), 401, "provider_credential_refused"),
    ((429, {"error": "rate"}), 429, "token_rate_limited"),
    ((500, {}), 502, "token_endpoint_failed"),
    ((302, {}), 502, "token_endpoint_failed"),
    ((200, {"access_token": "x y", "token_type": "Bearer", "expires_in": 3599}), 502,
     "token_endpoint_failed"),
])
def test_a_token_service_refusal_is_a_fixed_answer_and_nothing_reaches_vertex(
        make_world, reply, status, code):
    w, stand_in = _cloud_world(make_world)
    stand_in.token_replies_by_scope[VERTEX.token_scope] = [reply]
    got, _h2, body = w.call(GEMINI + "gemini-2.5-pro:generateContent",
                            headers=_h("vertex", "gemini-2.5-pro", sa_text()),
                            body={"contents": []})
    assert (got, _err(body)) == (status, code)
    assert [dict(c["headers"])["host"] for c in _new_calls(w)] == ["oauth2.googleapis.com"]
    assert "evil.example" not in w.resolver.asked


def test_vertex_forwards_only_publisher_model_paths_never_endpoints(make_world):
    """Tuned models and a customer's own deployed models are served under
    `.../endpoints/<id>`, where the model is whatever the customer put there.
    Only `.../publishers/<google|anthropic>/models/<id>` is forwarded."""
    w, stand_in = _cloud_world(make_world)
    base = f"/v1/projects/{PROJECT}/locations/us-central1"
    h = _h("vertex", "gemini-2.5-pro", sa_text())
    for target in (
        base + "/endpoints/1234567890:generateContent",
        base + "/endpoints/1234567890:predict",
        base + "/endpoints/1234567890:rawPredict",
        base + "/endpoints/openapi/chat/completions",
        base + "/endpoints/gemini-2.5-pro:generateContent",
        base + "/publishers/google/models/gemini-2.5-pro/endpoints/1:generateContent",
        base + "/tunedModels/gemini-2.5-pro:generateContent",
        base + "/publishers/meta/models/gemini-2.5-pro:generateContent",
        "/v1/publishers/google/models/gemini-2.5-pro:generateContent",
    ):
        status, _h2, body = w.call(target, headers=h, body={"contents": []})
        assert (status, _err(body)) == (403, "path_not_allowed"), target
    assert _new_calls(w) == [] and stand_in.token_calls == stand_in.tokens_after_push


@pytest.mark.parametrize("status,error", [
    (401, {"error": {"code": 401, "status": "UNAUTHENTICATED"}}),
    (403, {"error": {"code": 403, "status": "PERMISSION_DENIED"}}),
    (404, {"error": {"code": 404, "status": "NOT_FOUND"}}),
    (429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}),
])
def test_vertex_errors_pass_through_unchanged(make_world, status, error):
    w, stand_in = _cloud_world(make_world)
    stand_in.status, stand_in.error_body = status, error
    got, headers, body = w.call(GEMINI + "gemini-2.5-pro:generateContent",
                                headers=_h("vertex", "gemini-2.5-pro", sa_text()),
                                body={"contents": []})
    assert got == status and json.loads(body) == error
    assert headers.get("retry-after") == "7"


def test_the_token_uses_the_lists_baked_scope(make_world):
    from urllib.parse import parse_qs

    assert VERTEX.token_scope == VERTEX_ANTHROPIC.token_scope == google_auth.DEFAULT_SCOPE
    assert google_auth.FALLBACK_SCOPE == "https://www.googleapis.com/auth/cloud-platform"
    w, _s = _cloud_world(make_world)
    assert w.call(GEMINI + "gemini-2.5-pro:generateContent",
                  headers=_h("vertex", "gemini-2.5-pro", sa_text()),
                  body={"contents": []})[0] == 200
    assertion = parse_qs(_new_calls(w)[0]["body"].decode())["assertion"][0]
    claims = json.loads(_b64d(assertion.split(".")[1]))
    assert claims["scope"] == VERTEX.token_scope


def test_the_attestation_document_reports_each_bound_host(make_world):
    w, _s = _cloud_world(make_world)
    record = w.record
    by = {row["provider"]: row for row in record["providers"]}
    assert by["vertex"]["target"] == {"host": "us-central1-aiplatform.googleapis.com",
                                      "project": PROJECT, "region": "us-central1",
                                      "models": MODELS}
    assert by["vertex_anthropic"]["target"]["host"] == "us-east5-aiplatform.googleapis.com"
    assert "target" not in by["anthropic"]
    assert "PRIVATE" not in json.dumps(record)
    # the worker registration the miner signs carries the same rows
    doc = {"schema": contract.SCHEMA_WORKER, "hotkey": ALICE, "endpoint": "https://relay.example",
           "td_pubkey": "ab" * 32, "tls_spki_sha256": "cd" * 32, "node_secret": "0a" * 32,
           "providers": record["providers"], "accepted_terms_version": "1", "timestamp": 1,
           "signature": "00"}
    contract.validate(doc, contract.load_schema("worker_registration"))


def test_a_provider_listed_but_not_pushed_is_an_unknown_slot(make_world):
    w = make_world()
    w.provision()           # the default keys: no cloud provider
    status, _h2, body = w.call(GEMINI + "gemini-2.5-pro:generateContent",
                               headers=_h("vertex", "gemini-2.5-pro", sa_text()),
                               body={"contents": []})
    assert (status, _err(body)) == (421, "unknown_slot")
    assert w.upstream.calls == []


def test_the_provisioning_tool_reads_the_region_and_shows_hosts_not_secrets(tmp_path, capsys):
    prov = support.load_script("inference_provision")

    def private(name, text):
        path = tmp_path / name
        path.write_text(text)
        path.chmod(0o600)
        return str(path)

    args = ["--mock", "--dry-run", "--provision-address", "http://127.0.0.1:9",
            "--relay", "https://127.0.0.1:9", "--hotkey-ss58", ALICE,
            "--node-secret-file", private("node.secret", NODE_SECRET + "\n"),
            "--key-file", f"vertex={private('vertex.json', sa_text())}",
            "--region", "vertex=europe-west4", "--models", "vertex=gemini-2.5-pro"]
    assert prov.main(args) == 0, capsys.readouterr().err
    out = capsys.readouterr().out
    assert "host europe-west4-aiplatform.googleapis.com" in out and f"project {PROJECT}" in out
    assert "PRIVATE" not in out and NODE_SECRET not in out
    # a region the relay would refuse is refused before anything is sent
    assert prov.main([a if a != "vertex=europe-west4" else "vertex=evil.example"
                      for a in args]) == 1
    err = capsys.readouterr().err
    assert "REFUSED" in err and "evil.example" not in err
    # a cloud upstream's key without its region and models is refused too
    bare = args[:-4]
    assert prov.main(bare) == 1 and "is required" in capsys.readouterr().err
    # the Azure flags are gone with the entries
    with pytest.raises(SystemExit):
        prov.main([*args, "--resource", "azure=x"])


def test_only_a_vertex_path_may_hold_an_at_sign():
    vx = upstreams.bind(VERTEX_ANTHROPIC, _t("global"), PROJECT)
    assert upstreams.split_target(vx.paths[0] + "claude-x@20251001:rawPredict", vx)[0].endswith(
        "@20251001:rawPredict")
    for upstream in (LISTED["anthropic"], LISTED["openai"], None):
        with pytest.raises(upstreams.Refused):
            upstreams.split_target("/v1/messages@evil.example", upstream)


def test_a_body_that_names_a_resource_of_the_miners_account_is_refused():
    vx = upstreams.bind(VERTEX, _t("global"), PROJECT)
    path = vx.paths[0] + "gemini-2.5-pro:generateContent"
    for body in (b'{"cachedContent":"projects/p/locations/global/cachedContents/1"}',
                 b'{"cached_content":"x"}', b'{"CachedContent":"x"}', b'{"CACHED_CONTENT":"x"}',
                 '{"\uff43achedContent":"x"}'.encode()):
        with pytest.raises(upstreams.Refused) as e:
            upstreams.check_model(vx, path, body, "gemini-2.5-pro")
        assert e.value.code == "field_not_allowed", body


# --- provider-side content logging (logging_check.py) -----------------------------


def _gemini(w, model="gemini-2.5-pro"):
    return w.call(GEMINI + f"{model}:generateContent", headers=_h("vertex", model, sa_text()),
                  body={"contents": []})


def _logging_row(w, provider):
    rows = {r["provider"]: r for r in w.relay.provider_report()}
    return rows[provider]["logging"]


def test_the_logging_read_is_the_one_baked_call_on_the_bound_host():
    for u, pub in ((VERTEX, "google"), (VERTEX_ANTHROPIC, "anthropic")):
        assert u.logging_path == (f"/v1beta1/projects/{{project}}/locations/{{region}}/"
                                  f"publishers/{pub}/models/{{model}}:fetchPublisherModelConfig")
        assert u.logging_scope == google_auth.FALLBACK_SCOPE
        assert u.logging_interval_s == 300
        bound = upstreams.bind(u, _t("us-east5"), PROJECT)
        assert upstreams.logging_path_for(bound, "m") == (
            f"/v1beta1/projects/{PROJECT}/locations/us-east5/publishers/{pub}/models/"
            "m:fetchPublisherModelConfig")
        for model in ("not-pushed", "m/../x", "m:other"):
            with pytest.raises(upstreams.UpstreamListError):
                upstreams.logging_path_for(bound, model)
    assert [p for p, u in LISTED.items() if u.logging_path] == ["vertex", "vertex_anthropic"]


@pytest.mark.parametrize("bad", [
    {"path": "/v1beta1/projects/{project}/locations/{region}/publishers/google/models/"
             "{model}:fetchPublisherModelConfig", "scope": "x", "interval_s": 300},
    {"path": "/v1/projects/{project}/locations/{region}/publishers/google/models/"
             "{model}:fetchPublisherModelConfig",
     "scope": "https://www.googleapis.com/auth/cloud-platform", "interval_s": 300},
    {"path": "/v1beta1/projects/{project}/locations/{region}/publishers/google/models/"
             "{model}:setPublisherModelConfig",
     "scope": "https://www.googleapis.com/auth/cloud-platform", "interval_s": 300},
    {"path": "/v1beta1/projects/{project}/locations/{region}/endpoints/{model}",
     "scope": "https://www.googleapis.com/auth/cloud-platform", "interval_s": 300},
    {"path": "/v1beta1/projects/{project}/locations/{region}/publishers/anthropic/models/"
             "{model}:fetchPublisherModelConfig",
     "scope": "https://www.googleapis.com/auth/cloud-platform", "interval_s": 300},
    {"path": "/v1beta1/projects/{project}/locations/{region}/publishers/google/models/"
             "{model}:fetchPublisherModelConfig",
     "scope": "https://www.googleapis.com/auth/cloud-platform", "interval_s": 10},
    {"path": "/v1beta1/projects/{project}/locations/{region}/publishers/google/models/"
             "{model}:fetchPublisherModelConfig",
     "scope": "https://www.googleapis.com/auth/cloud-platform"},
])
def test_a_logging_check_that_is_not_exactly_the_vertex_read_does_not_load(bad):
    with pytest.raises(upstreams.UpstreamListError):
        _parse(_with(_VERTEX_ROW, logging_check=bad))
    with pytest.raises(upstreams.UpstreamListError):
        _parse(_with(_FIXED_ROW, logging_check={**bad, "interval_s": 300}))


@pytest.mark.parametrize("status,body,state", [
    (404, {"error": {"code": 404, "status": "NOT_FOUND", "message": "x"}}, "verified_off"),
    (200, {"loggingConfig": {}}, "verified_off"),
    (200, {"loggingConfig": {"enabled": False, "samplingRate": 1}}, "verified_off"),
    (200, {"loggingConfig": {"enabled": False},
           "dataSharingEnabledProvider": "MODEL_PROVIDER_UNSPECIFIED"}, "verified_off"),
    # only documented "off" shapes count as off: anything not understood is unknown
    (200, {}, "unknown"),
    (200, {"dataSharingEnabledProvider": "MODEL_PROVIDER_UNSPECIFIED"}, "unknown"),
    (200, {"loggingConfig": {"samplingRate": 1}}, "unknown"),
    (200, {"loggingConfig": {"enabled": False, "newSink": {"uri": "x"}}}, "unknown"),
    (200, {"loggingConfig": {}, "newSetting": True}, "unknown"),
    (200, {"loggingConfig": {"enabled": False}, "name": "projects/p/x"}, "unknown"),
    (200, {"loggingConfig": {"enabled": True, "samplingRate": 0.01,
                             "bigqueryDestination": {"outputUri": "bq://p.d.t"}}}, "enabled"),
    (200, {"loggingConfig": {"enableOtelLogging": True}}, "enabled"),
    (200, {"loggingConfig": {}, "dataSharingEnabledProvider": "ANTHROPIC"}, "enabled"),
    (200, {"dataSharingEnabledProvider": "ANTHROPIC"}, "unknown"),
    (403, {"error": {"code": 403, "status": "PERMISSION_DENIED"}}, "unknown"),
    (401, {"error": {"code": 401, "status": "UNAUTHENTICATED"}}, "unknown"),
    (404, {"error": {"code": 404, "status": "SOMETHING_ELSE"}}, "unknown"),
    (404, "not json", "unknown"),
    (200, "not json", "unknown"),
    (200, [], "unknown"),
    (200, {"loggingConfig": {"enabled": "yes"}}, "unknown"),
    (200, {"loggingConfig": []}, "unknown"),
    (200, {"dataSharingEnabledProvider": 1}, "unknown"),
    (500, {}, "unknown"),
    (302, {}, "unknown"),
])
def test_a_config_reply_is_read_strictly(status, body, state):
    from fugal_subnet.inference.relay import logging_check

    raw = body.encode() if isinstance(body, str) else json.dumps(body).encode()
    assert logging_check.read_vertex_config(status, raw) == state


@pytest.mark.parametrize("config,status,code", [
    ((200, {"loggingConfig": {"enabled": True,
                              "bigqueryDestination": {"outputUri": "bq://p.d.t"}}}),
     403, "provider_logging_enabled"),
    ((200, {"loggingConfig": {}, "dataSharingEnabledProvider": "ANTHROPIC"}), 403,
     "provider_logging_enabled"),
    ((403, {"error": {"code": 403, "status": "PERMISSION_DENIED"}}), 503,
     "provider_logging_unknown"),
    ((200, "not json"), 503, "provider_logging_unknown"),
])
def test_a_model_whose_logging_is_on_or_unreadable_is_not_served(make_world, config, status,
                                                                 code):
    w, stand_in = _cloud_world(make_world)
    stand_in.config["gemini-2.5-pro"] = config
    _recheck(w)
    got, headers, body = _gemini(w)
    assert (got, _err(body)) == (status, code)
    assert not [c for c in _new_calls(w) if c["target"].endswith(":generateContent")]
    # another model of the same provider is still served
    assert _gemini(w, "gemini-2.5-flash")[0] == 200
    row = _logging_row(w, "vertex")
    by_model = {m["model"]: m for m in row["models"]}
    assert by_model["gemini-2.5-pro"]["state"] == code.removeprefix("provider_logging_")
    assert by_model["gemini-2.5-flash"]["state"] == "verified_off"
    assert row["state"] == by_model["gemini-2.5-pro"]["state"]
    text = json.dumps(row) + body.decode() + json.dumps(headers)
    for secret in (TOKEN, LOG_TOKEN, "PRIVATE", "bq://"):
        assert secret not in text


def test_the_periodic_read_flips_a_model_off_and_back_on(make_world):
    w, stand_in = _cloud_world(make_world)
    assert _gemini(w)[0] == 200
    stand_in.config["gemini-2.5-pro"] = (200, {"loggingConfig": {"enabled": True}})
    assert _gemini(w)[0] == 200            # not read again until the next round
    _recheck(w)
    assert (lambda r: (r[0], _err(r[2])))(_gemini(w)) == (403, "provider_logging_enabled")
    stand_in.config["gemini-2.5-pro"] = NOT_CONFIGURED
    _recheck(w)
    assert _gemini(w)[0] == 200
    assert _logging_row(w, "vertex")["state"] == "verified_off"


def test_an_upstream_refusal_makes_the_relay_read_the_switch_again(make_world):
    from fugal_subnet.inference.relay import logging_check

    w, stand_in = _cloud_world(make_world)
    now = [w.relay.logging._clock()]
    w.relay.logging._clock = lambda: now[0]
    reads = len(stand_in.config_calls)
    stand_in.status, stand_in.error_body = 400, {"error": {"code": 400}}
    # an error within MIN_REREAD_S of the last read causes no read: a buyer
    # provoking errors cannot spend the miner's quota on reads
    for _ in range(5):
        assert _gemini(w)[0] == 400
    assert len(stand_in.config_calls) == reads
    now[0] += logging_check.MIN_REREAD_S
    stand_in.config["gemini-2.5-pro"] = (200, {"loggingConfig": {"enabled": True}})
    assert _gemini(w)[0] == 400            # Vertex's own refusal, passed through
    stand_in.status = 200
    got, _h2, body = _gemini(w)           # read again before serving: now on
    assert (got, _err(body)) == (403, "provider_logging_enabled")
    assert len(stand_in.config_calls) == reads + 1
    for _ in range(3):                     # and not again until it is due
        _gemini(w)
    assert len(stand_in.config_calls) == reads + 1


def test_a_refused_logging_token_means_unknown_and_nothing_is_served(make_world):
    w, stand_in = _cloud_world(make_world)
    stand_in.token_replies_by_scope[google_auth.FALLBACK_SCOPE] = [(400, {"error": "x"})]
    w.relay._tokens[("oauth2.googleapis.com", google_auth.FALLBACK_SCOPE)]._tokens.clear()
    _recheck(w)
    got, _h2, body = _gemini(w)
    assert (got, _err(body)) == (503, "provider_logging_unknown")
    assert _logging_row(w, "vertex")["state"] == "unknown"


def test_a_model_not_pushed_is_refused_and_every_row_reports_logging(make_world):
    w, _s = _cloud_world(make_world)
    got, _h2, body = _gemini(w, "gemini-9-ultra")
    assert (got, _err(body)) == (400, "model_not_offered")
    rows = {r["provider"]: r for r in w.relay.provider_report()}
    assert rows["anthropic"]["logging"] == {"state": "not_verifiable", "checked_at": None}
    assert rows["vertex"]["logging"]["state"] == "verified_off"
    assert {m["model"] for m in rows["vertex"]["logging"]["models"]} == set(MODELS)
    assert all(isinstance(m["checked_at"], int) for m in rows["vertex"]["logging"]["models"])
    doc = {"schema": "fugal.inference.attestation/1", "hotkey": ALICE, "td_pubkey": "ab" * 32,
           "tls_spki_sha256": "cd" * 32, "nonce": "0f" * 16, "report_data": "ee" * 64,
           "attestation": {"kind": "mock"}, "relay_version": "1", "providers": list(rows.values())}
    contract.validate(doc, contract.load_schema("attestation_info"))
    status, _h3, health = w.call("/healthz", headers={"x-fugal-node-key": NODE_SECRET},
                                 body=b"", method="GET")
    assert status == 200 and json.loads(health)["status"] == "ok"


def test_the_monitor_counts_a_stale_reading_as_unknown():
    from fugal_subnet.inference.relay import logging_check

    now = [1000.0]

    async def check(provider, model):
        return logging_check.VERIFIED_OFF

    async def run():
        mon = logging_check.LoggingMonitor(check, clock=lambda: now[0])
        mon.watch("vertex", ["m"], 300)
        assert mon.state("vertex", "m") == "unknown"
        assert await mon.ensure("vertex", "m") == "verified_off"
        now[0] += 599
        assert mon.state("vertex", "m") == "verified_off"
        now[0] += 2                       # two intervals without a read
        assert mon.state("vertex", "m") == "unknown"

    asyncio.run(run())


def test_vertex_carries_its_documented_reasoning_fields_only(make_world):
    w, _s = _cloud_world(make_world)
    raw = (b'{"contents":[],"generationConfig":{"maxOutputTokens":2048,'
           b'"thinkingConfig":{"thinkingBudget":1024}}}')
    status, _h2, _b = w.call(GEMINI + "gemini-2.5-pro:generateContent",
                             headers=_h("vertex", "gemini-2.5-pro", sa_text()), body=raw)
    assert status == 200 and _new_calls(w)[-1]["body"] == raw
    h = _h("vertex_anthropic", "m", sa_text())
    ok = b'{"max_tokens":4096,"thinking":{"type":"enabled","budget_tokens":2048}}'
    assert w.call(CLAUDE + "m:rawPredict", headers=h, body=ok)[0] == 200
    # effort is not documented for Claude on Vertex: refused, not translated
    status, _h3, body = w.call(CLAUDE + "m:rawPredict", headers=h,
                               body=b'{"max_tokens":4096,"output_config":{"effort":"high"}}')
    assert (status, _err(body)) == (400, "reasoning_not_allowed")
