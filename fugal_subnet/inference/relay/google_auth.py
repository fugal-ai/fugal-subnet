"""Access tokens for Google Vertex AI, made inside the relay from the miner's
own service-account key.

Vertex AI takes no long-lived key in its standard setup: a request carries a
short-lived OAuth access token. The relay makes one the way Google documents
for a service account (https://developers.google.com/identity/protocols/oauth2/service-account,
"Preparing to make an authorized API call", read 2026-11-28):

    1. a JWT, header {"alg": "RS256", "typ": "JWT", "kid": <private_key_id>},
       claims {iss: <client_email>, scope, aud: <token URL>, iat, exp <= iat + 1 h},
       signed RS256 (RSASSA-PKCS1-v1_5 with SHA-256) with the key's private key;
    2. POSTed to the token URL as
       grant_type=urn:ietf:params:oauth:grant-type:jwt-bearer&assertion=<JWT>;
    3. the reply's `access_token` goes on Vertex requests as
       `Authorization: Bearer <token>` until shortly before `expires_in` runs out.

What holds:

  - The key arrives only in the sealed push (keys.py) and lives only in this
    process's memory: the PEM text is parsed once into a key object and the
    object is all that is kept. Nothing here writes a file.
  - The token URL is not the key file's: its host is the one the measured
    upstream list names (`token_host`), the path is fixed below, and a key
    file whose `token_uri` names anything else is refused rather than ignored.
  - The scope is the entry's `token_scope`, baked in the measured list: the
    narrowest Vertex AI's prediction service lists (see DEFAULT_SCOPE).
  - A token is never logged, never put in a reply, and never sent anywhere but
    the Vertex host the relay was provisioned for (server.py). Errors carry a
    fixed word, never a value.
  - The signing primitive is `cryptography`'s RSA PKCS#1 v1.5 with SHA-256,
    already in the relay image for its TLS and provisioning keys: no new
    dependency.

Standard library plus `cryptography`.
"""
from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from dataclasses import dataclass, field

TOKEN_PATH = "/token"
# The scope a token is asked for is the entry's `token_scope` in
# upstreams.json (measured with the image), not a value here. What the list
# names: the narrowest scope Vertex AI's prediction service accepts per its
# published service configuration (google/cloud/aiplatform/v1/
# prediction_service.proto, `oauth_scopes`, covering GenerateContent,
# RawPredict and StreamRawPredict): `cloud-platform.read-only`. Google's
# prose examples all use `cloud-platform`. UNVERIFIED against the live
# service; if the release check is refused with it, the list's value becomes
# FALLBACK_SCOPE in a new image.
DEFAULT_SCOPE = "https://www.googleapis.com/auth/cloud-platform.read-only"
FALLBACK_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
GRANT_TYPE = "urn:ietf:params:oauth:grant-type:jwt-bearer"
JWT_LIFETIME_S = 3600          # Google's maximum
# A token is refreshed this long before it runs out, so no request leaves
# with one that expires on the way.
REFRESH_MARGIN_S = 300
MAX_KEY_CHARS = 8192
MAX_TOKEN_REPLY_BYTES = 64 * 1024
MIN_RSA_BITS = 2048

_PROJECT = re.compile(r"[a-z][a-z0-9-]{4,28}[a-z0-9]")
_ACCOUNT = re.compile(r"[a-z][a-z0-9-]{4,28}[a-z0-9]")
_KEY_ID = re.compile(r"[0-9a-f]{40}")
_CLIENT_ID = re.compile(r"[0-9]{1,32}")
# What an Authorization header can carry as it is.
_ACCESS_TOKEN = re.compile(r"[\x21-\x7e]{16,4096}")
_PEM = re.compile(r"-----BEGIN PRIVATE KEY-----\n[A-Za-z0-9+/=\n]+-----END PRIVATE KEY-----\n?")

# The fields of a service-account key file as Google issues it. A field not
# named here is a refusal: the stricter reading of a file whose shape changed.
_REQUIRED = frozenset({"type", "project_id", "private_key_id", "private_key", "client_email"})
_OPTIONAL = frozenset({"client_id", "auth_uri", "token_uri", "auth_provider_x509_cert_url",
                       "client_x509_cert_url", "universe_domain"})
# Values the optional fields may hold when present. Anything else (another
# universe, another token service) is not this relay's Google.
_FIXED_OPTIONAL = {
    "auth_uri": "https://accounts.google.com/o/oauth2/auth",
    "auth_provider_x509_cert_url": "https://www.googleapis.com/oauth2/v1/certs",
    "universe_domain": "googleapis.com",
}


class CredentialError(ValueError):
    """A service-account key the relay will not hold. The message names the
    field and the rule, never a value."""


class TokenError(Exception):
    """No token: `status` and `code` are what the relay answers with."""

    def __init__(self, status: int, code: str):
        super().__init__(code)
        self.status, self.code = status, code


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


@dataclass(frozen=True, eq=False)
class ServiceAccount:
    """One parsed service-account key. `repr` shows the project only."""
    project_id: str
    client_email: str = field(repr=False)
    key_id: str = field(repr=False)
    _private: object = field(repr=False)

    def assertion(self, token_url: str, now: int, scope: str) -> str:
        """The signed JWT that is exchanged for an access token."""
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding

        header = {"alg": "RS256", "typ": "JWT", "kid": self.key_id}
        claims = {"iss": self.client_email, "scope": scope, "aud": token_url,
                  "iat": now, "exp": now + JWT_LIFETIME_S}
        signing_input = ".".join(
            _b64url(json.dumps(part, separators=(",", ":"), sort_keys=True).encode())
            for part in (header, claims))
        signature = self._private.sign(signing_input.encode("ascii"), padding.PKCS1v15(),
                                       hashes.SHA256())
        return f"{signing_input}.{_b64url(signature)}"


def token_url(token_host: str) -> str:
    return f"https://{token_host}{TOKEN_PATH}"


def _no_repeated_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise CredentialError("the service-account key names a field twice")
        seen[key] = value
    return seen


def parse_service_account(text, *, token_host: str) -> ServiceAccount:
    """A service-account key file's text, checked field by field, as a
    ServiceAccount. Raises CredentialError."""
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives.serialization import load_pem_private_key

    if not isinstance(text, str) or not 2 <= len(text) <= MAX_KEY_CHARS:
        raise CredentialError(f"a service-account key is a JSON text of at most "
                              f"{MAX_KEY_CHARS} characters")
    try:
        doc = json.loads(text, object_pairs_hook=_no_repeated_keys)
    except CredentialError:
        raise
    except (ValueError, RecursionError):
        raise CredentialError("the service-account key is not JSON") from None
    if not isinstance(doc, dict):
        raise CredentialError("the service-account key is not a JSON object")
    names = set(doc)
    if names - _REQUIRED - _OPTIONAL:
        raise CredentialError("the service-account key has fields a Google service-account "
                              "key file does not have")
    if _REQUIRED - names:
        raise CredentialError(f"the service-account key lacks {sorted(_REQUIRED - names)}")
    if any(not isinstance(doc[n], str) for n in names):
        raise CredentialError("every field of a service-account key is a string")
    if doc["type"] != "service_account":
        raise CredentialError("the key is not of type service_account")
    project = doc["project_id"]
    if not _PROJECT.fullmatch(project):
        raise CredentialError("project_id is not a Google Cloud project id (6 to 30 lower-case "
                              "letters, digits and hyphens, starting with a letter)")
    if not _KEY_ID.fullmatch(doc["private_key_id"]):
        raise CredentialError("private_key_id is not 40 lower-case hex characters")
    account, at, domain = doc["client_email"].partition("@")
    # Only a service account made in the key's own project: its address is
    # <name>@<project_id>.iam.gserviceaccount.com.
    if not at or not _ACCOUNT.fullmatch(account) or \
            domain != f"{project}.iam.gserviceaccount.com":
        raise CredentialError("client_email is not a service account of the key's own project")
    if "token_uri" in doc and doc["token_uri"] != token_url(token_host):
        raise CredentialError("token_uri names another token service than the one this image "
                              "uses")
    for name, value in _FIXED_OPTIONAL.items():
        if name in doc and doc[name] != value:
            raise CredentialError(f"{name} is not Google's public value")
    if "client_id" in doc and not _CLIENT_ID.fullmatch(doc["client_id"]):
        raise CredentialError("client_id is not a number")
    if "client_x509_cert_url" in doc and doc["client_x509_cert_url"] != (
            "https://www.googleapis.com/robot/v1/metadata/x509/"
            + doc["client_email"].replace("@", "%40")):
        raise CredentialError("client_x509_cert_url is not the account's own")
    pem = doc["private_key"]
    if not _PEM.fullmatch(pem):
        raise CredentialError("private_key is not an unencrypted PKCS#8 PEM key")
    try:
        private = load_pem_private_key(pem.encode("ascii"), password=None)
    except (ValueError, TypeError):
        raise CredentialError("private_key does not load") from None
    if not isinstance(private, rsa.RSAPrivateKey) or private.key_size < MIN_RSA_BITS:
        raise CredentialError(f"private_key is not an RSA key of at least {MIN_RSA_BITS} bits")
    return ServiceAccount(project_id=project, client_email=doc["client_email"],
                          key_id=doc["private_key_id"], _private=private)


def token_request(sa: ServiceAccount, token_host: str, now: int, scope: str) -> bytes:
    """The form body of one token request."""
    from urllib.parse import urlencode

    return urlencode({"grant_type": GRANT_TYPE,
                      "assertion": sa.assertion(token_url(token_host), now, scope)}
                     ).encode("ascii")


def read_token_reply(status: int, body: bytes) -> tuple[str, int]:
    """(access token, seconds it is good for) from the token service's reply,
    or TokenError with what the relay answers:

        400, 401, 403      401 provider_credential_refused (a revoked or
                           disabled key, a deleted account, a clock far off)
        429                429 token_rate_limited
        anything else      502 token_endpoint_failed
    """
    if status in (400, 401, 403):
        raise TokenError(401, "provider_credential_refused")
    if status == 429:
        raise TokenError(429, "token_rate_limited")
    if status != 200:
        raise TokenError(502, "token_endpoint_failed")
    try:
        doc = json.loads(body)
    except (ValueError, RecursionError):
        raise TokenError(502, "token_endpoint_failed") from None
    if not isinstance(doc, dict):
        raise TokenError(502, "token_endpoint_failed")
    token, kind, lifetime = doc.get("access_token"), doc.get("token_type"), doc.get("expires_in")
    if not isinstance(token, str) or not _ACCESS_TOKEN.fullmatch(token) \
            or not isinstance(kind, str) or kind.lower() != "bearer" \
            or isinstance(lifetime, bool) or not isinstance(lifetime, int) \
            or not 60 <= lifetime <= 86400:
        raise TokenError(502, "token_endpoint_failed")
    return token, min(lifetime, JWT_LIFETIME_S)


class TokenCache:
    """One access token per slot, made on first use and again shortly before
    it runs out. One request at a time per slot goes to the token service;
    the others wait for its answer. A failure is not remembered: the next
    request tries again.

    `fetch(url, body) -> (status, bytes)` makes the token request. `scope`
    is the entry's baked `token_scope`. `clock` is monotonic and decides
    refreshes; `wall` is the JWT's own `iat`.
    """

    def __init__(self, token_host: str, scope: str, fetch, *, clock=time.monotonic,
                 wall=time.time) -> None:
        self._host, self._scope, self._fetch = token_host, scope, fetch
        self._clock, self._wall = clock, wall
        self._tokens: dict[str, tuple[str, float]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def _fresh(self, slot: str) -> str | None:
        held = self._tokens.get(slot)
        if held is not None and self._clock() < held[1]:
            return held[0]
        return None

    async def get(self, slot: str, sa: ServiceAccount) -> str:
        token = self._fresh(slot)
        if token is not None:
            return token
        lock = self._locks.setdefault(slot, asyncio.Lock())
        async with lock:
            token = self._fresh(slot)
            if token is not None:
                return token
            self._tokens.pop(slot, None)
            started = self._clock()
            status, body = await self._fetch(token_url(self._host),
                                             token_request(sa, self._host, int(self._wall()),
                                                           self._scope))
            token, lifetime = read_token_reply(status, body)
            self._tokens[slot] = (token, started + lifetime - REFRESH_MARGIN_S)
            return token
