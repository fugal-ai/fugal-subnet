"""The measured upstream list: the only hosts a relay may call.

`upstreams.json` sits beside this file and ships inside the image, so its
bytes are part of what the relay's attestation proves. `load()` takes no
argument and reads no environment variable: there is no setting, flag or
request field that names a host. A different list is a different image.

A request reaches an upstream only as

    https://<host from the list><path the list allows>[?<query this file allows>]

on port 443, with ordinary certificate and hostname verification. The path and
the query are held to a narrow alphabet (no percent escapes, no empty or dot
segments), so what the list's prefixes are compared with is exactly what goes
on the wire.

Standard library only.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from fugal_subnet.inference.relay.contract import SCHEMA_UPSTREAMS, load_schema, validate

UPSTREAMS_FILE = Path(__file__).resolve().parent / "upstreams.json"

# How each upstream wants the key, and which wire shapes carry the model
# where. One line per value the schema allows; a list that names another
# fails at load.
AUTH_STYLES = ("bearer", "x-api-key", "x-goog-api-key")
WIRE_SHAPES = ("openai", "anthropic", "gemini")

# Query parameters a caller may send, per wire shape. Everything else is
# refused, credentials in a query string included.
QUERY_ALLOWED = {
    "openai": frozenset(),
    "anthropic": frozenset({"beta"}),
    "gemini": frozenset({"alt"}),
}

MAX_PATH_CHARS = 512
MAX_MODEL_CHARS = 128

_HOST = re.compile(r"(?=.{4,253}\Z)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")
_PATH = re.compile(r"/[A-Za-z0-9._~:/-]*")
_QUERY_VALUE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@/-]*")
# Gemini names the model in the path: /v1beta/models/<model>:<method>.
_GEMINI_CALL = re.compile(
    r"/v1beta/models/([A-Za-z0-9][A-Za-z0-9._-]*):(generateContent|streamGenerateContent)")


class UpstreamListError(ValueError):
    """The shipped upstream list is not one this relay will run on."""


class Refused(ValueError):
    """A request is not one this relay forwards. `code` is a short fixed word
    for the reply and the log; the message never carries a value."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Upstream:
    provider: str
    cls: str
    host: str
    paths: tuple[str, ...]
    auth: str
    wire: str

    def auth_header(self, api_key: str) -> tuple[str, str]:
        """The one header that carries the miner's key, in this upstream's style."""
        if self.auth == "bearer":
            return "authorization", f"Bearer {api_key}"
        return self.auth, api_key

    def lists_models(self, path: str) -> bool:
        """Is `path` this upstream's model list? The one thing a GET is
        forwarded for: a listed path, exactly, whose last segment is
        `models`. Anything else under a prefix (a stored reply, a batch, one
        model's record) is the miner's account's business and is not read out
        through the relay."""
        return path in self.paths and path.endswith("/models")

    def allows_path(self, path: str) -> bool:
        """Is `path` (already through `clean_path`) under one of the prefixes?
        A prefix ending in "/" covers what follows it; any other prefix covers
        itself and what follows it after a "/"."""
        for prefix in self.paths:
            if prefix.endswith("/"):
                if path.startswith(prefix) and len(path) > len(prefix):
                    return True
            elif path == prefix or path.startswith(prefix + "/"):
                return True
        return False


def parse(text: str) -> dict[str, Upstream]:
    """{provider id: Upstream} from the text of an upstream list."""
    try:
        doc = json.loads(text)
    except ValueError as e:
        raise UpstreamListError(f"upstream list is not JSON: {e}") from None
    try:
        validate(doc, load_schema("upstreams"))
    except ValueError as e:
        raise UpstreamListError(f"upstream list does not match its schema: {e}") from None
    if doc["schema"] != SCHEMA_UPSTREAMS:
        raise UpstreamListError("upstream list has the wrong schema id")
    out: dict[str, Upstream] = {}
    for row in doc["upstreams"]:
        provider, host = row["provider"], row["host"]
        if provider in out:
            raise UpstreamListError(f"provider {provider!r} is listed twice")
        if not _HOST.fullmatch(host):
            raise UpstreamListError(
                f"{provider}: host must be a lower-case DNS name with no scheme, port, "
                "path or address literal")
        if row["auth"] not in AUTH_STYLES or row["wire"] not in WIRE_SHAPES:
            raise UpstreamListError(f"{provider}: unknown auth style or wire shape")
        for prefix in row["paths"]:
            if clean_path_or_none(prefix) is None:
                raise UpstreamListError(f"{provider}: path prefix {prefix!r} is not a plain path")
        if len(set(row["paths"])) != len(row["paths"]):
            raise UpstreamListError(f"{provider}: a path prefix is listed twice")
        out[provider] = Upstream(provider=provider, cls=row["class"], host=host,
                                 paths=tuple(row["paths"]), auth=row["auth"], wire=row["wire"])
    return out


def load() -> dict[str, Upstream]:
    """The list this image ships. No argument, on purpose."""
    return parse(UPSTREAMS_FILE.read_text(encoding="utf-8"))


def clean_path_or_none(path: str) -> str | None:
    """`path` if it is a plain absolute path this relay is willing to compare
    with a prefix and put on the wire unchanged, else None."""
    if not isinstance(path, str) or len(path) > MAX_PATH_CHARS or not _PATH.fullmatch(path):
        return None
    segments = path.split("/")[1:]
    if any(seg in (".", "..") for seg in segments):
        return None
    if any(seg == "" for seg in segments[:-1]):      # "//" anywhere
        return None
    return path


def split_target(raw_target: str) -> tuple[str, str]:
    """(path, query) of a request target exactly as it arrived. Only the
    origin form is taken: a target that names a scheme or a host is refused."""
    if not isinstance(raw_target, str) or not raw_target.startswith("/") or "#" in raw_target:
        raise Refused("bad_path", "the request target is not a plain path")
    path, _, query = raw_target.partition("?")
    if clean_path_or_none(path) is None:
        raise Refused("bad_path", "the request path is not a plain path")
    return path, query


def clean_query(upstream: Upstream, query: str) -> str:
    """The query string to send upstream: the caller's, when every parameter
    is one this wire shape allows and every value is a plain word."""
    if not query:
        return ""
    allowed = QUERY_ALLOWED[upstream.wire]
    seen = set()
    for pair in query.split("&"):
        name, eq, value = pair.partition("=")
        if not eq or name not in allowed or name in seen or not _QUERY_VALUE.fullmatch(value):
            raise Refused("bad_query", "a query parameter is not one this upstream is sent")
        seen.add(name)
    return query


def clean_model(model) -> str:
    """The upstream-model header's value, when it is a plain model name."""
    if not isinstance(model, str) or len(model) > MAX_MODEL_CHARS or not _MODEL.fullmatch(model):
        raise Refused("bad_model", "the upstream-model header is missing or not a model name")
    return model


def _no_repeated_keys(pairs):
    seen = {}
    for key, value in pairs:
        if key in seen:
            raise Refused("bad_body", "the body names a field twice")
        seen[key] = value
    return seen


def check_model(upstream: Upstream, path: str, body: bytes, model: str) -> None:
    """Raise Refused unless the request asks the upstream for exactly `model`.

    The body is forwarded as it arrived, so the relay never rewrites a model
    name: a request that names another one is refused. A field sent twice is
    refused as well, since which of the two a given upstream reads is not
    something to guess at.
    """
    try:
        doc = json.loads(body, object_pairs_hook=_no_repeated_keys)
    except Refused:
        raise
    except (ValueError, RecursionError):
        raise Refused("bad_body", "the body is not JSON") from None
    if not isinstance(doc, dict):
        raise Refused("bad_body", "the body is not a JSON object")
    named = doc.get("model")
    if upstream.wire == "gemini":
        call = _GEMINI_CALL.fullmatch(path)
        if call is None:
            raise Refused("path_not_allowed", "not a generateContent call on one model")
        if call.group(1) != model:
            raise Refused("model_mismatch", "the path names another model than the header")
        if named is not None and named not in (model, f"models/{model}"):
            raise Refused("model_mismatch", "the body names another model than the header")
        return
    if not isinstance(named, str):
        raise Refused("model_mismatch", "the body names no model")
    if named != model:
        raise Refused("model_mismatch", "the body names another model than the header")
