"""The measured upstream list: the only hosts a relay may call.

`upstreams.json` sits beside this file and ships inside the image, so its
bytes are part of what the relay's attestation proves. `load()` takes no
argument and reads no environment variable: there is no setting, flag or
request field that names a host. A different list is a different image.

A request reaches an upstream only as

    https://<host from the list><path the list allows>[?<query this file allows>]

(for a templated entry, below: the one host and path its template made at the
push) on port 443, with ordinary certificate and hostname verification. The path and
the query are held to a narrow alphabet (no percent escapes, no empty or dot
segments), so what the list's prefixes are compared with is exactly what goes
on the wire.

Each entry names its provider's class: what kind of business answers the
request. The gateway reads it from this same file to decide which buyers a
route may serve, so it is a label shown to buyers and is held to what the
provider is, the stricter class when in doubt:

    maker           the model's own maker, called directly
    cloud           a cloud platform's hosted model service
    host            runs open-weight models under its own name, no attestation
    attested_host   runs models inside attested hardware under its own name
    aggregator      routes each request on to one of many hosts
    reseller        resells other companies' capacity
    marketplace     the model behind a public model id is run by independent
                    operators, or reached through other people's accounts or
                    keys (that customers may also host private models on the
                    same API does not by itself make a provider one: the
                    gateway sends only catalog model ids)

Vertex AI cannot be one fixed host, because its host names a region and its
paths name the customer's project. Such an entry has a `host_template`
instead of a `host`, and the miner's region arrives in the sealed push
(keys.py) and is checked here, again, before anything is bound. One kind
exists:

    vertex_region   the suffix is Google's API domain, and the host is one
                    of Vertex AI's three documented forms for the region:
                    `aiplatform.<suffix>` for "global",
                    `aiplatform.<us|eu>.rep.<suffix>` for a multi-region,
                    `<region>-aiplatform.<suffix>` for one region. The region
                    must be one the file lists, so every host this entry can
                    reach follows from the file alone (`Template.all_hosts`).
                    Paths carry `{project}` and `{region}`, filled from the
                    service-account key's own project and the pushed region.

No template is a wildcard: the hosts one entry can produce are written out by
the file, and never overlap a fixed host or another entry's, which `parse`
refuses at load. (Per-customer Azure hosts were considered and left out:
docs/INFERENCE_UPSTREAMS.md says why.)

An entry may also carry `force_body`: fields every request to that upstream
must carry with exactly that value, such as a provider's own zero-retention
flag. A plain name (`"zdr"`) is a top-level field whose whole value is fixed.
A dotted name (`"provider.data_collection"`) is one key inside a top-level
object: the relay sets or checks that key and leaves its siblings alone,
unless `force_body_siblings` names the only siblings allowed under that
parent. A request that leaves a forced field out has it added (as the first
member of its object; the rest of the body goes on byte for byte), and a
request that sets it to anything else is refused, and so is a request where a
name on the forced path matches only when case is ignored (`"ZDR"` for
`"zdr"`, `"Provider"` for `"provider"`), or two names in the same object
differ only in case: an upstream that reads names without regard to case
could take that one instead. The fields live in this file, so they are
measured with it.

A request's reasoning settings (an effort level, a thinking budget, thinking
on or off) are fields the relay knows by name for each wire (REASONING_PATHS
below). An entry's `reasoning` names the ones its provider documents, each
with its allowed values; a request may set only those, to those values, and
they go on unchanged. Any other value under a reasoning name, a reasoning
name under another case, or any reasoning field on an entry that names none
(the provider documents none) is refused (400 reasoning_not_allowed). The
relay never translates a setting from one provider's spelling to another's:
that is the gateway's job (docs/INFERENCE_UPSTREAMS.md has the table).

An entry may carry `refuse_model_prefixes`: model-name shapes the provider
documents as a customer's own resource rather than a public model (a Bedrock
ARN, a DeepInfra `deploy_id:`, an OpenAI `ft:` fine-tune). A request naming
one is refused (400 model_not_public). Telling every other customer model
from a public one is the gateway's job: it sends only catalog model ids.

Standard library only.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from fugal_subnet.inference.relay.contract import SCHEMA_UPSTREAMS, load_schema, validate

UPSTREAMS_FILE = Path(__file__).resolve().parent / "upstreams.json"

# How each upstream wants the key, and which wire shapes carry the model
# where. One line per value the schema allows; a list that names another
# fails at load.
AUTH_STYLES = ("bearer", "x-api-key", "x-goog-api-key", "google-service-account")
# Templated hosts (see above), one line per kind the schema allows.
TEMPLATE_KINDS = ("vertex_region",)
WIRE_SHAPES = ("openai", "anthropic", "gemini")
# The supply classes, in the order the schema lists them (see above).
CLASSES = ("maker", "cloud", "host", "attested_host", "aggregator", "reseller", "marketplace")

# Query parameters a caller may send, per wire shape. Everything else is
# refused, credentials in a query string included.
QUERY_ALLOWED = {
    "openai": frozenset(),
    "anthropic": frozenset({"beta"}),
    "gemini": frozenset({"alt"}),
}

MAX_PATH_CHARS = 512
MAX_MODEL_CHARS = 128
# Bounds on an entry's forced body fields: a few flags, not a template.
MAX_FORCED_FIELDS = 4
MAX_FORCED_BYTES = 512
# Fields a forced value may never name: the relay checks `model` itself, and a
# forced `stream` would change what kind of reply comes back.
_NOT_FORCEABLE = frozenset({"model", "stream"})
_FIELD_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
# Bounds on an entry's refused model prefixes.
MAX_REFUSED_PREFIXES = 8
_MODEL_PREFIX = re.compile(r"[a-z0-9][a-z0-9_.:/-]{0,31}")
# The OAuth scopes a token-minting entry may name: Google's, nothing else.
_SCOPE = re.compile(r"https://www\.googleapis\.com/auth/[a-z][a-z0-9.-]{0,63}")

_HOST = re.compile(r"(?=.{4,253}\Z)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}")
_PATH = re.compile(r"/[A-Za-z0-9._~:/-]*")
# A Vertex call path may carry a model version after "@" in its last segment
# (claude-...@20251001); no other entry's path may hold "@".
_PATH_AT = re.compile(r"/[A-Za-z0-9._~:/@-]*")
_QUERY_VALUE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@/-]*")
# A cloud region id: "us-central1", "europe-west4", "global".
_REGION = re.compile(r"(?:[a-z]+(?:-[a-z]+)*[0-9]+|global|us|eu)")
MAX_REGIONS = 64
MAX_MODELS = 32
# The model segment of a Vertex call path: a publisher model id, which may
# carry a version after "@" (claude-...@20250514).
_VERTEX_MODEL = r"([A-Za-z0-9][A-Za-z0-9._@-]{0,127})"
_VERTEX_METHODS = {"gemini": ("generateContent", "streamGenerateContent"),
                   "anthropic": ("rawPredict", "streamRawPredict")}
_PLACEHOLDERS = ("{project}", "{region}")
# Top-level request fields a cloud entry refuses: each names a resource in
# the miner's own account for the service to read on the buyer's behalf (a
# Vertex context cache). Proto-JSON services take a field under either
# spelling, so both are listed; any other casing is refused as well.
_REFUSED_FIELDS = {
    "vertex_region": frozenset({"cachedContent", "cached_content"}),
}
# Gemini names the model in the path: /v1beta/models/<model>:<method>.
_GEMINI_CALL = re.compile(
    r"/v1beta/models/([A-Za-z0-9][A-Za-z0-9._-]*):(generateContent|streamGenerateContent)")


class UpstreamListError(ValueError):
    """The shipped upstream list is not one this relay will run on."""


@dataclass(frozen=True)
class Template:
    kind: str
    suffix: str
    regions: tuple[str, ...] = ()

    def host_for(self, value: str) -> str:
        """The one host this template makes of a miner's region, or
        UpstreamListError. The value is checked here whatever checked it
        before."""
        if not isinstance(value, str) or value not in self.regions \
                or not _REGION.fullmatch(value):
            raise UpstreamListError("the region is not one this image lists")
        if value == "global":
            host = f"aiplatform.{self.suffix}"
        elif value in ("us", "eu"):
            host = f"aiplatform.{value}.rep.{self.suffix}"
        else:
            host = f"{value}-aiplatform.{self.suffix}"
        if not _HOST.fullmatch(host) or not host.endswith("." + self.suffix):
            raise UpstreamListError("the templated host is not a plain name under its suffix")
        return host

    def all_hosts(self) -> tuple[str, ...]:
        """Every host this template can make."""
        return tuple(self.host_for(r) for r in self.regions)

    def covers(self, host: str) -> bool:
        """Could this template make `host`?"""
        return host in self.all_hosts()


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
    # ((field name, canonical JSON of its value), ...) from `force_body`.
    force_body: tuple[tuple[str, str], ...] = ()
    # ((parent, key, canonical JSON of its value), ...) from the dotted names
    # of `force_body`, and ((parent, allowed sibling keys), ...) from
    # `force_body_siblings` (a parent not named there allows any sibling).
    force_nested: tuple[tuple[str, str, str], ...] = ()
    force_siblings: tuple[tuple[str, frozenset], ...] = ()
    # A templated entry (host == "" until it is bound to one miner's values).
    template: Template | None = None
    # The token service and OAuth scope of the google-service-account auth
    # style: both baked in the list, so both are measured.
    token_host: str = ""
    token_scope: str = ""
    # The provider-side logging check (logging_check.py), from
    # `logging_check`: the config path (with {model} still in it until bound,
    # then only {model}), the token scope it is read with, and how often.
    logging_path: str = ""
    logging_scope: str = ""
    logging_interval_s: int = 0
    # Set by `bind` for a vertex_region entry: the publisher models the miner
    # pushed, the only ones a request may name.
    models: tuple[str, ...] = ()
    # Lower-case model-name prefixes the provider documents as a customer's
    # own resource (`refuse_model_prefixes`).
    refused_model_prefixes: tuple[str, ...] = ()
    # ((path, allowed), ...) from `reasoning`: a dotted path under one of the
    # wire's REASONING_PATHS, and a frozenset of allowed JSON scalars or an
    # inclusive (min, max) integer range.
    reasoning: tuple[tuple[tuple[str, ...], object], ...] = ()
    # From `refuse_own_key_replies`: the paths of the reply fields that are
    # true when the provider served the request with the account owner's own
    # upstream key (OpenRouter BYOK). Such a reply is never delivered whole.
    own_key_markers: tuple[tuple[str, ...], ...] = ()
    # From `upstream_headers`: fixed headers every request to this upstream
    # carries (for example the one that makes OpenRouter report BYOK).
    upstream_headers: tuple[tuple[str, str], ...] = ()
    # From `allow_model_orgs`: a model id must be <one of these>/<name>.
    model_orgs: frozenset = frozenset()
    # Body fields refused for this upstream (`refuse_body_fields`), and model
    # id substrings refused anywhere in the id (`refuse_model_substrings`).
    refused_fields: frozenset = frozenset()
    refused_model_substrings: tuple[str, ...] = ()
    # Set by `bind`: what the relay reports about the bound host.
    target: tuple[tuple[str, object], ...] = ()

    @property
    def bound(self) -> bool:
        return bool(self.host)

    def auth_header(self, credential: str) -> tuple[str, str]:
        """The one header that carries the miner's key (or, for a service
        account, the access token made from it), in this upstream's style."""
        if self.auth in ("bearer", "google-service-account"):
            return "authorization", f"Bearer {credential}"
        return self.auth, credential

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
        provider = row["provider"]
        if provider in out:
            raise UpstreamListError(f"provider {provider!r} is listed twice")
        if ("host" in row) == ("host_template" in row):
            raise UpstreamListError(f"{provider}: an entry has a host or a host_template")
        host = row.get("host", "")
        template = _template(provider, row) if "host_template" in row else None
        if template is None and not _HOST.fullmatch(host):
            raise UpstreamListError(
                f"{provider}: host must be a lower-case DNS name with no scheme, port, "
                "path or address literal")
        if row["auth"] not in AUTH_STYLES or row["wire"] not in WIRE_SHAPES:
            raise UpstreamListError(f"{provider}: unknown auth style or wire shape")
        if row["class"] not in CLASSES:
            raise UpstreamListError(f"{provider}: unknown class")
        for prefix in row["paths"]:
            if template is not None and template.kind == "vertex_region":
                continue        # checked with its placeholders in _template
            if clean_path_or_none(prefix) is None:
                raise UpstreamListError(f"{provider}: path prefix {prefix!r} is not a plain path")
        if len(set(row["paths"])) != len(row["paths"]):
            raise UpstreamListError(f"{provider}: a path prefix is listed twice")
        service_account = row["auth"] == "google-service-account"
        if service_account != (template is not None and template.kind == "vertex_region"):
            raise UpstreamListError(f"{provider}: the google-service-account auth style is "
                                    "for vertex_region entries, and they use only it")
        token_host, token_scope = row.get("token_host", ""), row.get("token_scope", "")
        if service_account != bool(token_host) or (
                token_host and not _HOST.fullmatch(token_host)):
            raise UpstreamListError(f"{provider}: token_host is a plain host name, given "
                                    "exactly when the auth style mints tokens")
        if service_account != bool(token_scope) or (
                token_scope and not _SCOPE.fullmatch(token_scope)):
            raise UpstreamListError(f"{provider}: token_scope is one Google OAuth scope, given "
                                    "exactly when the auth style mints tokens")
        forced = _forced_fields(provider, row)
        logging = _logging_check(provider, row, template)
        out[provider] = Upstream(provider=provider, cls=row["class"], host=host,
                                 paths=tuple(row["paths"]), auth=row["auth"], wire=row["wire"],
                                 force_body=forced[0], force_nested=forced[1],
                                 force_siblings=forced[2], template=template,
                                 token_host=token_host, token_scope=token_scope,
                                 logging_path=logging[0], logging_scope=logging[1],
                                 logging_interval_s=logging[2],
                                 refused_model_prefixes=_refused_prefixes(provider, row),
                                 reasoning=_reasoning(provider, row),
                                 own_key_markers=_markers(provider, row),
                                 upstream_headers=_upstream_headers(provider, row),
                                 model_orgs=_names(provider, row, "allow_model_orgs",
                                                   _MODEL_ORG, 64),
                                 refused_fields=_names(provider, row, "refuse_body_fields"),
                                 refused_model_substrings=tuple(
                                     _names(provider, row, "refuse_model_substrings",
                                            _MODEL_SUBSTRING)))
    _no_shared_hosts(out)
    return out


def _template(provider: str, row: dict) -> Template:
    spec = row["host_template"]
    kind, suffix = spec["kind"], spec["suffix"]
    if kind not in TEMPLATE_KINDS:
        raise UpstreamListError(f"{provider}: unknown host_template kind")
    if not _HOST.fullmatch(suffix):
        raise UpstreamListError(f"{provider}: host_template suffix must be a lower-case DNS "
                                "name")
    regions = spec.get("regions")
    if not isinstance(regions, list) or not 1 <= len(regions) <= MAX_REGIONS \
            or len(set(regions)) != len(regions) \
            or not all(isinstance(r, str) and _REGION.fullmatch(r) for r in regions):
        raise UpstreamListError(f"{provider}: a vertex_region template lists 1 to "
                                f"{MAX_REGIONS} distinct region ids")
    if row["wire"] not in _VERTEX_METHODS or len(row["paths"]) != 1:
        raise UpstreamListError(f"{provider}: a vertex_region entry has one path, on the "
                                "gemini or anthropic wire")
    prefix = row["paths"][0]
    filled = prefix.replace("{project}", "p0000a").replace("{region}", "r0")
    if any(prefix.count(p) != 1 for p in _PLACEHOLDERS) or not prefix.endswith("/models/") \
            or clean_path_or_none(filled) is None or "{" in filled or "}" in filled:
        raise UpstreamListError(f"{provider}: a vertex_region path holds {{project}} and "
                                "{region} once each and ends with /models/")
    template = Template(kind=kind, suffix=suffix, regions=tuple(regions))
    template.all_hosts()
    return template


# The provider-side logging check's bounds, and the one call it may make:
# Vertex AI's `fetchPublisherModelConfig` (v1beta1 only), on the entry's own
# publisher path. No broader pattern: the path must be exactly this.
LOGGING_INTERVAL_S = (60, 3600)
_VERTEX_LOGGING_SUFFIX = "{model}:fetchPublisherModelConfig"


def _logging_check(provider: str, row: dict, template) -> tuple[str, str, int]:
    spec = row.get("logging_check")
    if spec is None:
        return "", "", 0
    if template is None or template.kind != "vertex_region":
        raise UpstreamListError(f"{provider}: a logging_check is defined for vertex_region "
                                "entries only")
    if not isinstance(spec, dict) or set(spec) != {"path", "scope", "interval_s"}:
        raise UpstreamListError(f"{provider}: logging_check holds path, scope and interval_s")
    expected = "/v1beta1/" + row["paths"][0][len("/v1/"):] + _VERTEX_LOGGING_SUFFIX
    if not row["paths"][0].startswith("/v1/") or spec["path"] != expected:
        raise UpstreamListError(f"{provider}: logging_check path must be the entry's own "
                                "publisher path under /v1beta1/, then "
                                f"{_VERTEX_LOGGING_SUFFIX}")
    if not isinstance(spec["scope"], str) or not _SCOPE.fullmatch(spec["scope"]):
        raise UpstreamListError(f"{provider}: logging_check scope is one Google OAuth scope")
    interval = spec["interval_s"]
    if isinstance(interval, bool) or not isinstance(interval, int) \
            or not LOGGING_INTERVAL_S[0] <= interval <= LOGGING_INTERVAL_S[1]:
        raise UpstreamListError(f"{provider}: logging_check interval_s is "
                                f"{LOGGING_INTERVAL_S[0]} to {LOGGING_INTERVAL_S[1]} seconds")
    return spec["path"], spec["scope"], interval


# The request fields that carry a reasoning setting, per wire, as paths from
# the body's top level. Everything under one of these is a reasoning field:
# it is forwarded only where the entry's `reasoning` allows that exact leaf
# and value. Names are the providers' own (sources in
# docs/INFERENCE_UPSTREAMS.md, "Reasoning settings").
REASONING_PATHS = {
    "openai": (("reasoning_effort",), ("reasoning",), ("thinking",), ("include_reasoning",),
               ("reasoning_format",), ("enable_thinking",), ("thinking_token_budget",),
               ("chat_template_kwargs",)),
    "anthropic": (("thinking",), ("output_config", "effort")),
    "gemini": (("generationConfig", "thinkingConfig"),),
}
# Google's JSON parsers take a field under its camelCase or its snake_case
# name, so a Gemini body could carry the same setting twice under two names,
# and the one Google applies need not be the one the gateway reserved on. On
# the Gemini wire a body with two names that are one name once case and
# underscores are ignored is refused at every level, and the fields the relay
# and the gateway rely on are taken under their documented camelCase names
# only (a snake_case or other spelling of them is refused).
_GEMINI_CANONICAL = {
    (): ("generationConfig",),
    ("generationConfig",): ("maxOutputTokens", "thinkingConfig"),
    ("generationConfig", "thinkingConfig"): ("thinkingLevel", "thinkingBudget",
                                             "includeThoughts"),
}


def _fold_gemini(name: str) -> str:
    return _fold(name).replace("_", "")


# The Google-defined objects of a generateContent request whose own field
# names are checked for two spellings: the request itself and the
# configuration objects under it. User-defined content is not entered:
# `contents` and `systemInstruction` parts (text, function call arguments and
# responses), `tools` (function parameter schemas), `generationConfig`'s
# response schemas, and `labels` hold names the caller chooses, where
# `userId` beside `user_id` is legitimate. A path segment "*" is each item
# of a list.
_GEMINI_CHECKED = (
    (),
    ("generationConfig",),
    ("generationConfig", "thinkingConfig"),
    ("toolConfig",),
    ("toolConfig", "functionCallingConfig"),
    ("safetySettings", "*"),
)


def _gemini_objects(doc: dict, path: tuple[str, ...]):
    nodes = [doc]
    for segment in path:
        nxt = []
        for node in nodes:
            if segment == "*":
                nxt.extend(node if isinstance(node, list) else [])
            elif isinstance(node, dict) and isinstance(node.get(segment), (dict, list)):
                nxt.append(node[segment])
        nodes = nxt
    return [n for n in nodes if isinstance(n, dict)]


def check_gemini_spellings(doc: dict) -> None:
    """Raise Refused for a Gemini body that names one of Google's fields
    twice under two spellings, at the request's level or in a Google-defined
    object under it (_GEMINI_CHECKED), or a relied-on field under another
    spelling."""
    for path in _GEMINI_CHECKED:
        for node in _gemini_objects(doc, path):
            if len({_fold_gemini(k) for k in node}) != len(node):
                raise Refused("bad_body", "the body names a field twice under two spellings")
    for path, names in _GEMINI_CANONICAL.items():
        node = doc
        for segment in path:
            node = node.get(segment) if isinstance(node, dict) else None
        if not isinstance(node, dict):
            continue
        for name in names:
            if any(key != name for key in node if _fold_gemini(key) == _fold_gemini(name)):
                raise Refused("bad_body", "a Gemini field under another spelling than its "
                                          "documented one")
MAX_REASONING_FIELDS = 8
MAX_REASONING_VALUES = 16
_REASONING_SEGMENT = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}")


def _reasoning(provider: str, row: dict):
    spec = row.get("reasoning")
    if spec is None:
        return ()
    if not isinstance(spec, dict) or not 1 <= len(spec) <= MAX_REASONING_FIELDS:
        raise UpstreamListError(f"{provider}: reasoning names 1 to {MAX_REASONING_FIELDS} "
                                "fields")
    out = []
    for name, allowed in sorted(spec.items()):
        path = tuple(name.split("."))
        if not all(_REASONING_SEGMENT.fullmatch(p) for p in path) or not any(
                path[:len(prefix)] == prefix for prefix in REASONING_PATHS[row["wire"]]):
            raise UpstreamListError(f"{provider}: reasoning field {name!r} is not under one of "
                                    "the wire's reasoning names")
        if isinstance(allowed, list):
            if not 1 <= len(allowed) <= MAX_REASONING_VALUES or not all(
                    isinstance(v, (str, bool)) for v in allowed) \
                    or len({json.dumps(v) for v in allowed}) != len(allowed):
                raise UpstreamListError(f"{provider}: reasoning[{name}] lists 1 to "
                                        f"{MAX_REASONING_VALUES} distinct strings or booleans")
            out.append((path, frozenset(json.dumps(v) for v in allowed)))
        elif isinstance(allowed, dict) and set(allowed) == {"min", "max"} and all(
                isinstance(allowed[k], int) and not isinstance(allowed[k], bool)
                for k in allowed) and allowed["min"] <= allowed["max"]:
            out.append((path, (allowed["min"], allowed["max"])))
        else:
            raise UpstreamListError(f"{provider}: reasoning[{name}] is a list of values or "
                                    "{min, max} integers")
    return tuple(out)


def _leaves(value, path: tuple[str, ...]):
    """(path, value) of each leaf under a reasoning field. An object's keys
    that differ only in case are refused here, at every level."""
    if isinstance(value, dict) and value:
        if len({_fold(k) for k in value}) != len(value):
            raise Refused("bad_body", "the body names a field twice, ignoring case")
        for key, sub in value.items():
            yield from _leaves(sub, path + (key,))
    else:
        yield path, value


def check_reasoning(upstream: Upstream, doc: dict) -> None:
    """Raise Refused unless every reasoning field the body sets is one the
    entry allows, with an allowed value. Never changes the body."""
    allowed = dict(upstream.reasoning)
    fold = _fold_gemini if upstream.wire == "gemini" else _fold
    for prefix in REASONING_PATHS[upstream.wire]:
        node, found = doc, True
        for depth, segment in enumerate(prefix):
            if not isinstance(node, dict):
                found = False
                break
            if any(key != segment for key in node if fold(key) == fold(segment)):
                raise Refused("reasoning_not_allowed", "a reasoning field under another case")
            if segment not in node:
                found = False
                break
            node = node[segment]
        if not found:
            continue
        for path, value in _leaves(node, prefix):
            rule = allowed.get(path)
            if rule is None:
                raise Refused("reasoning_not_allowed", "a reasoning field this upstream does "
                                                       "not document")
            if isinstance(rule, tuple):
                ok = isinstance(value, int) and not isinstance(value, bool) \
                    and rule[0] <= value <= rule[1]
            else:
                ok = isinstance(value, (str, bool)) and json.dumps(value) in rule
            if not ok:
                raise Refused("reasoning_not_allowed", "a reasoning value this upstream does "
                                                       "not document")


_MODEL_SUBSTRING = re.compile(r"[A-Za-z0-9@:/._-]{1,32}")
_MODEL_ORG = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_HEADER_NAME = re.compile(r"x-[a-z0-9-]{1,62}")
_HEADER_VALUE = re.compile(r"[A-Za-z0-9._-]{1,64}")


def _names(provider: str, row: dict, key: str, pattern=None, most: int = 16) -> frozenset:
    names = row.get(key)
    if names is None:
        return frozenset()
    pattern = pattern or _FIELD_NAME
    if not isinstance(names, list) or not 1 <= len(names) <= most \
            or len(set(names)) != len(names) \
            or not all(isinstance(n, str) and pattern.fullmatch(n) for n in names):
        raise UpstreamListError(f"{provider}: {key} lists 1 to {most} distinct names")
    return frozenset(names)


def _markers(provider: str, row: dict) -> tuple[tuple[str, ...], ...]:
    markers = row.get("refuse_own_key_replies")
    if markers is None:
        return ()
    if not isinstance(markers, list) or not 1 <= len(markers) <= 4 or row["wire"] != "openai":
        raise UpstreamListError(f"{provider}: refuse_own_key_replies lists 1 to 4 dotted "
                                "field paths of an OpenAI-wire reply")
    out = []
    for marker in markers:
        parts = marker.split(".") if isinstance(marker, str) else []
        if not 1 <= len(parts) <= 3 or not all(_FIELD_NAME.fullmatch(p) for p in parts):
            raise UpstreamListError(f"{provider}: refuse_own_key_replies[{marker!r}] is not a "
                                    "dotted field path")
        out.append(tuple(parts))
    return tuple(out)


def _upstream_headers(provider: str, row: dict) -> tuple[tuple[str, str], ...]:
    headers = row.get("upstream_headers")
    if headers is None:
        return ()
    if not isinstance(headers, dict) or not 1 <= len(headers) <= 4 or not all(
            isinstance(k, str) and _HEADER_NAME.fullmatch(k) and isinstance(v, str)
            and _HEADER_VALUE.fullmatch(v) for k, v in headers.items()):
        raise UpstreamListError(f"{provider}: upstream_headers holds 1 to 4 x- headers with "
                                "plain values")
    return tuple(sorted(headers.items()))


def own_key_state(upstream: Upstream, doc) -> str | None:
    """For an upstream with own-key markers: "own_key" when a reply object
    sets any marker true, "provider_key" when it sets one false and none
    true, None when it carries none of them (or is not an object)."""
    seen = set()
    for marker in upstream.own_key_markers:
        node = doc
        for segment in marker:
            node = node.get(segment) if isinstance(node, dict) else None
        if isinstance(node, bool):
            seen.add(node)
    if True in seen:
        return "own_key"
    if False in seen:
        return "provider_key"
    return None


def _refused_prefixes(provider: str, row: dict) -> tuple[str, ...]:
    prefixes = row.get("refuse_model_prefixes")
    if prefixes is None:
        return ()
    if not isinstance(prefixes, list) or not 1 <= len(prefixes) <= MAX_REFUSED_PREFIXES \
            or len(set(prefixes)) != len(prefixes) \
            or not all(isinstance(p, str) and _MODEL_PREFIX.fullmatch(p) for p in prefixes):
        raise UpstreamListError(f"{provider}: refuse_model_prefixes lists 1 to "
                                f"{MAX_REFUSED_PREFIXES} distinct lower-case prefixes")
    return tuple(prefixes)


def _prefixes_overlap(a: str, b: str) -> bool:
    """Could one request path be under path prefix `a` and under `b`
    (`Upstream.allows_path`)? A prefix covers its own segments and what
    follows them, so two prefixes overlap when one's segments equal, or start,
    the other's."""
    ra, rb = a.rstrip("/"), b.rstrip("/")
    return ra == rb or ra.startswith(rb + "/") or rb.startswith(ra + "/")


def _same_service_fixed(u: Upstream, other: Upstream) -> bool:
    """Two fixed entries of one service on one host: the same class and auth
    style (so the same kind of key, sent the same way, to the same company),
    and no request path that both entries' prefixes cover, so every path on
    the host belongs to exactly one entry and is held to that entry's rules
    (its wire, its forced fields, its reasoning allowlist). SayGM's Chat
    Completions and generateContent APIs are one such pair."""
    return u.host == other.host and (u.cls, u.auth) == (other.cls, other.auth) and not any(
        _prefixes_overlap(p, q) for p in u.paths for q in other.paths)


def _no_shared_hosts(listed: dict[str, Upstream]) -> None:
    """One host, one entry: a key is only ever sent to its own provider's
    host. A template counts with every host it can make (the listed regions'
    hosts). Two exceptions: two vertex_region entries of one service (same
    suffix, class, auth and token service), which reach the same regional
    hosts for two publishers with the same kind of credential; and two fixed
    entries of one service (`_same_service_fixed`: same host, class and auth,
    disjoint paths), such as one provider's OpenAI-shaped and Gemini-shaped
    APIs."""
    fixed = [u for u in listed.values() if u.template is None]
    templated = [u for u in listed.values() if u.template is not None]
    hosts = [u.host for u in fixed]
    for i, u in enumerate(fixed):
        for other in fixed[i + 1:]:
            if u.host == other.host and not _same_service_fixed(u, other):
                raise UpstreamListError("a host is listed under two providers")
    hosts = sorted(set(hosts))
    token_hosts = sorted({u.token_host for u in templated if u.token_host})
    for u in templated:
        t = u.template
        for host in hosts + token_hosts:
            if t.covers(host):
                raise UpstreamListError(f"{u.provider}: its template could reach a host "
                                        "listed elsewhere")
        for other in templated:
            if other is u:
                continue
            o = other.template
            same_service = (t.suffix, u.cls, u.auth, u.token_host, u.token_scope) == \
                (o.suffix, other.cls, other.auth, other.token_host, other.token_scope)
            clash = bool(set(t.all_hosts()) & set(o.all_hosts())) and not same_service
            if clash:
                raise UpstreamListError(f"{u.provider} and {other.provider} could reach the "
                                        "same host")
        if u.token_host in hosts:
            raise UpstreamListError(f"{u.provider}: token_host is another provider's host")


def bind(upstream: Upstream, target: dict, project: str = "") -> Upstream:
    """A templated entry made concrete for one miner: its host, its paths,
    and what the relay reports about them. `target` is the miner's pushed
    region, checked by keys.py and checked again here; `project` comes from
    the service-account key."""
    from dataclasses import replace

    t = upstream.template
    if t is None:
        return upstream
    region, models = target.get("region"), target.get("models")
    if not isinstance(models, (list, tuple)) or not 1 <= len(models) <= MAX_MODELS \
            or len(set(models)) != len(models) \
            or not all(isinstance(m, str) and re.fullmatch(_VERTEX_MODEL, m) for m in models):
        raise UpstreamListError(f"models are 1 to {MAX_MODELS} distinct publisher model ids")
    if not isinstance(project, str) or not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]",
                                                         project):
        raise UpstreamListError("the project id is not a Google Cloud project id")
    host = t.host_for(region)
    paths = tuple(p.replace("{project}", project).replace("{region}", region)
                  for p in upstream.paths)
    if any(clean_path_or_none(p) is None for p in paths):
        raise UpstreamListError("the bound path is not a plain path")
    logging_path = upstream.logging_path.replace("{project}", project).replace(
        "{region}", region)
    return replace(upstream, host=host, paths=paths, models=tuple(models),
                   logging_path=logging_path, target=(
                       ("host", host), ("models", list(models)), ("project", project),
                       ("region", region)))


def logging_path_for(upstream: Upstream, model: str) -> str:
    """The bound config path of one of the upstream's pushed models."""
    if not upstream.bound or model not in upstream.models or not upstream.logging_path:
        raise UpstreamListError("not a pushed model of a bound entry with a logging check")
    path = upstream.logging_path.replace("{model}", model)
    if clean_path_or_none(path, at=True) is None:
        raise UpstreamListError("the bound logging path is not a plain path")
    return path


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False)


MAX_SIBLINGS = 32


def _forced_fields(provider: str, row: dict):
    """(top-level forced fields, nested forced keys, sibling allowlists)."""
    forced = row.get("force_body")
    siblings = row.get("force_body_siblings")
    if forced is None:
        if siblings is not None:
            raise UpstreamListError(f"{provider}: force_body_siblings needs force_body")
        return (), (), ()
    if row["wire"] == "gemini":
        raise UpstreamListError(f"{provider}: force_body is for the OpenAI and Anthropic wires")
    if not isinstance(forced, dict) or not 1 <= len(forced) <= MAX_FORCED_FIELDS:
        raise UpstreamListError(
            f"{provider}: force_body must hold 1 to {MAX_FORCED_FIELDS} fields")
    top, nested = [], []
    for name, value in sorted(forced.items()):
        parts = name.split(".")
        if len(parts) > 2 or not all(_FIELD_NAME.fullmatch(p) for p in parts) \
                or parts[0] in _NOT_FORCEABLE:
            raise UpstreamListError(f"{provider}: force_body cannot set the field {name!r}")
        try:
            text = _canonical(value)
        except ValueError:
            raise UpstreamListError(f"{provider}: force_body[{name}] is not plain JSON") from None
        if len(parts) == 1:
            top.append((name, text))
        else:
            nested.append((parts[0], parts[1], text))
    if {n for n, _ in top} & {p for p, _, _ in nested}:
        raise UpstreamListError(f"{provider}: a field is forced whole and inside at once")
    if sum(len(n) + len(t) for n, t in top) + sum(len(p) + len(k) + len(t)
                                                   for p, k, t in nested) > MAX_FORCED_BYTES:
        raise UpstreamListError(f"{provider}: force_body is longer than {MAX_FORCED_BYTES} bytes")
    allow = []
    if siblings is not None:
        parents = {p for p, _, _ in nested}
        if not isinstance(siblings, dict) or not siblings or not set(siblings) <= parents:
            raise UpstreamListError(f"{provider}: force_body_siblings names only parents of "
                                    "dotted force_body fields")
        for parent, names in sorted(siblings.items()):
            if not isinstance(names, list) or not 1 <= len(names) <= MAX_SIBLINGS \
                    or len(set(names)) != len(names) \
                    or not all(isinstance(n, str) and _FIELD_NAME.fullmatch(n) for n in names) \
                    or {k for p, k, _ in nested if p == parent} & set(names):
                raise UpstreamListError(f"{provider}: force_body_siblings[{parent}] lists 1 to "
                                        f"{MAX_SIBLINGS} distinct field names, not the forced "
                                        "key itself")
            allow.append((parent, frozenset(names)))
    return tuple(top), tuple(nested), tuple(allow)


def load() -> dict[str, Upstream]:
    """The list this image ships. No argument, on purpose."""
    return parse(UPSTREAMS_FILE.read_text(encoding="utf-8"))


def clean_path_or_none(path: str, *, at: bool = False) -> str | None:
    """`path` if it is a plain absolute path this relay is willing to compare
    with a prefix and put on the wire unchanged, else None. `at` admits "@"
    (a Vertex entry only)."""
    alphabet = _PATH_AT if at else _PATH
    if not isinstance(path, str) or len(path) > MAX_PATH_CHARS or not alphabet.fullmatch(path):
        return None
    segments = path.split("/")[1:]
    if any(seg in (".", "..") for seg in segments):
        return None
    if any(seg == "" for seg in segments[:-1]):      # "//" anywhere
        return None
    return path


def split_target(raw_target: str, upstream: Upstream | None = None) -> tuple[str, str]:
    """(path, query) of a request target exactly as it arrived. Only the
    origin form is taken: a target that names a scheme or a host is refused.
    For a vertex_region entry the path may hold "@" (a model version)."""
    if not isinstance(raw_target, str) or not raw_target.startswith("/") or "#" in raw_target:
        raise Refused("bad_path", "the request target is not a plain path")
    path, _, query = raw_target.partition("?")
    at = upstream is not None and upstream.template is not None \
        and upstream.template.kind == "vertex_region"
    if clean_path_or_none(path, at=at) is None:
        raise Refused("bad_path", "the request path is not a plain path")
    return path, query


def clean_query(upstream: Upstream, query: str) -> str:
    """The query string to send upstream: the caller's, when every parameter
    is one this wire shape allows and every value is a plain word."""
    if not query:
        return ""
    allowed = QUERY_ALLOWED[upstream.wire]
    if upstream.template is not None:
        # A cloud entry takes Gemini's `alt` (for a stream) and nothing else.
        allowed = allowed & frozenset({"alt"})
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


def _fold(name: str) -> str:
    """A field name as a reader that ignores case (and width) would see it."""
    return unicodedata.normalize("NFKC", name).casefold()


def _same_ignoring_case(doc: dict, name: str) -> list[str]:
    """The top-level keys of `doc` that are `name` once case is ignored."""
    target = _fold(name)
    return [key for key in doc if _fold(key) == target]


def check_model(upstream: Upstream, path: str, body: bytes, model: str) -> dict:
    """Raise Refused unless the request asks the upstream for exactly `model`;
    return the parsed body.

    The body is forwarded as it arrived, so the relay never rewrites a model
    name: a request that names another one is refused. A field sent twice is
    refused as well, since which of the two a given upstream reads is not
    something to guess at; at the top level that includes two names that
    differ only in case. A model name the list marks as a customer's own
    resource is refused.
    """
    if any(model.lower().startswith(p) for p in upstream.refused_model_prefixes) or any(
            s.lower() in model.lower() for s in upstream.refused_model_substrings):
        raise Refused("model_not_public", "the model names a customer's own resource")
    if upstream.model_orgs:
        org, slash, name = model.partition("/")
        if not slash or not name or "/" in name or org not in upstream.model_orgs:
            raise Refused("model_not_public", "the model is not under one of the provider's "
                                              "public organisations")
    try:
        # UTF-8 only, no byte-order mark: the bytes an upstream reads are the
        # text the relay checked, with no second guess at the encoding.
        doc = json.loads(body.decode("utf-8"), object_pairs_hook=_no_repeated_keys)
    except Refused:
        raise
    except (ValueError, RecursionError):
        raise Refused("bad_body", "the body is not UTF-8 JSON") from None
    if not isinstance(doc, dict):
        raise Refused("bad_body", "the body is not a JSON object")
    if len({_fold(key) for key in doc}) != len(doc):
        raise Refused("bad_body", "the body names a field twice, ignoring case")
    if upstream.wire == "gemini":
        check_gemini_spellings(doc)
    check_reasoning(upstream, doc)
    if any(_same_ignoring_case(doc, name) for name in upstream.refused_fields):
        raise Refused("field_not_allowed", "the body sets a field this upstream does not take")
    named = doc.get("model")
    t = upstream.template
    if t is not None and any(_same_ignoring_case(doc, name) for name in _REFUSED_FIELDS[t.kind]):
        raise Refused("field_not_allowed", "the body names a resource of the miner's account")
    if t is not None and t.kind == "vertex_region":
        # The model is in the path, after the bound prefix: one segment, then
        # one of this wire's methods. The body may name it only identically.
        prefix = upstream.paths[0]
        methods = "|".join(_VERTEX_METHODS[upstream.wire])
        call = re.fullmatch(re.escape(prefix) + _VERTEX_MODEL + f":({methods})", path)
        if not upstream.bound or call is None:
            raise Refused("path_not_allowed", "not a call on one model under this entry's path")
        if call.group(1) != model:
            raise Refused("model_mismatch", "the path names another model than the header")
        if named is not None and named != model:
            raise Refused("model_mismatch", "the body names another model than the header")
        if model not in upstream.models:
            raise Refused("model_not_offered", "the model is not one the miner pushed")
        return doc
    if upstream.wire == "gemini":
        call = _GEMINI_CALL.fullmatch(path)
        if call is None:
            raise Refused("path_not_allowed", "not a generateContent call on one model")
        if call.group(1) != model:
            raise Refused("model_mismatch", "the path names another model than the header")
        if named is not None and named not in (model, f"models/{model}"):
            raise Refused("model_mismatch", "the body names another model than the header")
        return doc
    if not isinstance(named, str):
        raise Refused("model_mismatch", "the body names no model")
    if named != model:
        raise Refused("model_mismatch", "the body names another model than the header")
    return doc


def _member_offsets(body: bytes, start: int) -> dict[str, int]:
    """{decoded member name: byte offset of its value} of the JSON object
    that opens at `body[start]`. The body has already been parsed whole, so
    this only walks it: strings (with escapes) and nesting are skipped."""
    ws = b" \t\r\n"
    i, n, out = start + 1, len(body), {}

    def skip_ws(j):
        while j < n and body[j] in ws:
            j += 1
        return j

    def skip_string(j):           # body[j] == '"'; returns the index after it
        j += 1
        while body[j:j + 1] != b'"':
            j += 2 if body[j:j + 1] == b"\\" else 1
        return j + 1

    def skip_value(j):            # returns the index after the value at body[j]
        c = body[j:j + 1]
        if c == b'"':
            return skip_string(j)
        if c in (b"{", b"["):
            depth = 0
            while True:
                c = body[j:j + 1]
                if c == b'"':
                    j = skip_string(j)
                    continue
                if c in (b"{", b"["):
                    depth += 1
                elif c in (b"}", b"]"):
                    depth -= 1
                    if depth == 0:
                        return j + 1
                j += 1
        while j < n and body[j:j + 1] not in (b",", b"}", b"]") and body[j] not in ws:
            j += 1            # a number, true, false or null
        return j

    i = skip_ws(i)
    if body[i:i + 1] == b"}":
        return out
    while True:
        i = skip_ws(i)
        key_end = skip_string(i)
        name = json.loads(body[i:key_end].decode("utf-8"))
        i = skip_ws(key_end)
        if body[i:i + 1] != b":":
            raise ValueError("not a member")
        i = skip_ws(i + 1)
        out[name] = i
        i = skip_ws(skip_value(i))
        if body[i:i + 1] == b"}":
            return out
        i += 1                                   # past ','


def _refuse_case_variants(obj: dict, name: str, where: str) -> None:
    if any(key != name for key in _same_ignoring_case(obj, name)):
        raise Refused("forced_field", f"the body sets {where} this upstream must be sent with a "
                                      "fixed value, under another case")


def apply_forced_body(upstream: Upstream, body: bytes, doc: dict) -> bytes:
    """The body to send: `body` with each of the upstream's forced fields it
    lacks added as the first member of its object. `doc` is `body` parsed (by
    `check_model`, which has already refused a field named twice). A field the
    request sets to another value is refused, never overwritten: what the
    caller sent and what the upstream received must not differ silently.
    A name on a forced path that matches only when case is ignored ("ZDR",
    "Provider") is refused too, and so are two names in a forced parent that
    differ only in case: an upstream that reads names that way would take
    another value. Siblings of a nested forced key are left as they are, or
    refused when the list names the only siblings allowed."""
    import copy

    if not upstream.force_body and not upstream.force_nested:
        return body
    expected = copy.deepcopy(doc)
    top_missing: list[bytes] = []
    for name, text in upstream.force_body:
        _refuse_case_variants(doc, name, "a field")
        if name not in doc:
            top_missing.append(f"{json.dumps(name)}:{text}".encode())
            expected[name] = json.loads(text)
            continue
        try:
            same = _canonical(doc[name]) == text
        except ValueError:
            same = False
        if not same:
            raise Refused("forced_field", "the body sets a field this upstream must be sent "
                                          "with a fixed value")
    allowed = dict(upstream.force_siblings)
    nested_missing: dict[str, list[bytes]] = {}
    for parent in dict.fromkeys(p for p, _, _ in upstream.force_nested):
        keys = [(k, t) for p, k, t in upstream.force_nested if p == parent]
        _refuse_case_variants(doc, parent, "a field")
        if parent not in doc:
            inner = ",".join(f"{json.dumps(k)}:{t}" for k, t in keys)
            top_missing.append(f"{json.dumps(parent)}:{{{inner}}}".encode())
            expected[parent] = {k: json.loads(t) for k, t in keys}
            continue
        obj = doc[parent]
        if not isinstance(obj, dict):
            raise Refused("forced_field", "a field this upstream forces a key inside is not an "
                                          "object")
        if len({_fold(k) for k in obj}) != len(obj):
            raise Refused("bad_body", "the body names a field twice, ignoring case")
        if parent in allowed and set(obj) - allowed[parent] - {k for k, _ in keys}:
            raise Refused("forced_field", "the body sets a key this upstream does not take "
                                          "beside a forced one")
        for key, text in keys:
            _refuse_case_variants(obj, key, "a key")
            if key not in obj:
                nested_missing.setdefault(parent, []).append(
                    f"{json.dumps(key)}:{text}".encode())
                expected[parent][key] = json.loads(text)
                continue
            try:
                same = _canonical(obj[key]) == text
            except ValueError:
                same = False
            if not same:
                raise Refused("forced_field", "the body sets a key this upstream must be sent "
                                              "with a fixed value")
    if not top_missing and not nested_missing:
        return body
    start = len(body) - len(body.lstrip(b" \t\r\n"))
    if body[start:start + 1] != b"{":
        # A byte-order mark or another encoding than UTF-8: nothing to splice into.
        raise Refused("bad_body", "the body is not a UTF-8 JSON object")
    try:
        offsets = _member_offsets(body, start) if nested_missing else {}
    except (ValueError, IndexError):
        raise Refused("bad_body", "the body is not a UTF-8 JSON object") from None
    # Insert from the end of the body backwards, so earlier offsets hold.
    inserts = []
    for parent, members in nested_missing.items():
        at = offsets.get(parent)
        if at is None or body[at:at + 1] != b"{":
            raise Refused("bad_body", "the body is not a UTF-8 JSON object")
        empty = not doc[parent]
        inserts.append((at + 1, b",".join(members) + (b"" if empty else b",")))
    if top_missing:
        inserts.append((start + 1, b",".join(top_missing) + (b"," if doc else b"")))
    out = body
    for at, text in sorted(inserts, reverse=True):
        out = out[:at] + text + out[at:]
    # What goes on the wire is read back the way the upstream will read it,
    # and must be the request plus the forced fields, nothing else.
    try:
        sent = json.loads(out.decode("utf-8"), object_pairs_hook=_no_repeated_keys)
    except (Refused, ValueError, RecursionError):
        raise Refused("bad_body", "the body is not a UTF-8 JSON object") from None
    if sent != expected:
        raise Refused("bad_body", "the body is not a UTF-8 JSON object")
    return out


# The one field the relay adds to a streamed OpenAI-wire chat request: the
# stream then ends with a usage chunk, which the stream's receipt is read from
# (receipt.StreamUsage). Without it an OpenAI-compatible upstream may send no
# usage on a stream, and a stream with no usage has no receipt.
STREAM_USAGE = ("stream_options", "include_usage", "true")
_CHAT_PATH_SUFFIX = "/chat/completions"


def ensure_stream_usage(upstream: Upstream, path: str, body: bytes, doc: dict) -> bytes:
    """`body` (as `apply_forced_body` returned it) with
    `stream_options.include_usage: true` added when it is a streamed chat
    request on the OpenAI wire and does not say so already. Added the way a
    forced field is: as the first member of its object, the rest of the bytes
    untouched; a request that sets it to another value, or sets
    `stream_options` to something that is not an object, is refused, never
    rewritten."""
    import dataclasses

    if upstream.wire != "openai" or not path.endswith(_CHAT_PATH_SUFFIX) \
            or not isinstance(doc, dict) or doc.get("stream") is not True:
        return body
    try:
        current = json.loads(body.decode("utf-8"), object_pairs_hook=_no_repeated_keys)
    except (Refused, ValueError, RecursionError):
        raise Refused("bad_body", "the body is not a UTF-8 JSON object") from None
    only = dataclasses.replace(upstream, force_body=(), force_nested=(STREAM_USAGE,),
                               force_siblings=())
    return apply_forced_body(only, body, current)
