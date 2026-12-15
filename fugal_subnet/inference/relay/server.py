"""The relay's two listeners and its request path.

    the relay port (TLS)      what the gateway calls. `GET /healthz` and
                              `GET /attestation/info?nonce=<hex>` are open;
                              every other request must carry the node key and
                              is forwarded to one measured upstream.
    the provisioning port     where the operator pushes the miner's keys once
                              after boot, sealed (keys.py). Plain HTTP: the
                              payload is encrypted to a key the quote covers,
                              and nothing else on this port is secret. Firewall
                              it to the operator's address.

A forwarded request, in order: the node key (401), the rate limit (429), the
provider (501), the slot (421), the method (405), the model header and the
path and query (400, 403), a model name the list marks as a customer's own
resource (400), a reasoning field or value the entry does not document (400), the body size (413), the model named in the body
(400), any field the list forces for that upstream (400 when the body sets
it otherwise). For a service-account upstream (Vertex AI) an access token is
then made or reused (google_auth.py; 401, 429 or 502 when the token service
refuses or fails). Then the body goes to `https://<host><path>` exactly as it
arrived (plus a forced field it left out, added at the front), with the
caller's headers replaced by a short fixed set plus the miner's key, redirects
never followed, and the reply is streamed back as it arrives with a short
fixed set of its headers. The host is the listed one, or for a templated
entry the one host bound at the push (upstreams.bind). The gateway reads four
of those statuses: 401 wrong node key, 421 unknown slot, 501 missing or
unknown provider, 429 saturated.

The model echo of a reply is the gateway's to check.

A POST carries a model call. The one GET that is forwarded is an upstream's
model list, when the image's list names that path: it costs nothing, and it
is how the gateway learns a key works before it spends a token on it.

WHAT IS LOGGED: one line per request with the request id (when it is a plain
id), the provider, the slot id, the status, byte counts and the time taken.
Never a body, a key, a header value or a path. The HTTP library's own loggers
are switched off, since a parser error can quote the bytes it choked on.

There is no flag, environment variable or request field that names an upstream
host: the list is `upstreams.json`, inside the image.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import signal
import ssl
import time
from dataclasses import dataclass

import aiohttp
from aiohttp import web
from yarl import URL

from fugal_subnet.inference.relay import RELAY_VERSION, google_auth, logging_check, receipt
from fugal_subnet.inference.relay import upstreams as upstream_list
from fugal_subnet.inference.relay.contract import (
    ATTESTATION_PATH,
    H_EPOCH,
    H_NODE_KEY,
    H_PROVIDER,
    H_RECEIPT,
    H_RECEIPT_PAYLOAD,
    H_REQUEST_ID,
    H_SLOT,
    H_UPSTREAM_MODEL,
    HEALTH_PATH,
    RECEIPT_EVENT_NAME,
    parse_nonce,
)
from fugal_subnet.inference.relay.identity import Identity
from fugal_subnet.inference.relay.keys import KeyStore, unseal
from fugal_subnet.tee.provision import ProvisionError, report_data_for

logger = logging.getLogger(__name__)

RELAY_PORT = 8443
PROVISION_PORT = 8444

# Requests forwarded per second, and how many may arrive at once. Above it the
# relay answers 429 rather than queueing: the gateway reads that as "busy" and
# sends the request elsewhere.
RATE_PER_S = 50.0
RATE_BURST = 100
# The attestation and health paths are open to anyone, and a quote is a call
# to the guest agent. Each calling address has its own small bucket, so one
# caller cannot use up another's, and all of them share a larger one.
OPEN_RATE_PER_S = 2.0
OPEN_RATE_BURST = 10
OPEN_TOTAL_RATE_PER_S = 10.0
OPEN_TOTAL_BURST = 40
OPEN_PEERS_REMEMBERED = 1024
ATTEST_IN_FLIGHT = 2

MAX_BODY_BYTES = 8 * 1024 * 1024
# Upstream statuses after which a model's provider-side logging switch is read
# again before the model is served again: refusals that a configuration
# change (a role, an API, a model's settings) could explain.
RECHECK_LOGGING_ON = frozenset({400, 401, 403, 404, 412})
# The one SSE event the relay writes before it cuts a stream on its verdict
# (an upstream with own-key markers): the gateway consumes it and never
# forwards it. %s is the reason, own_key_reply_refused or own_key_unverified.
CUT_EVENT = b'event: fugal_relay_cut\ndata: {"reason": "%s"}\n\n'
# The event name is reserved: an upstream's own event of that name is dropped
# on every route (ReservedEventFilter), and an SSE event held for that check
# may be at most this long. The receipt event's name (RECEIPT_EVENT_NAME) is
# reserved the same way.
CUT_EVENT_NAME = b"fugal_relay_cut"
RESERVED_EVENT_NAMES = frozenset({CUT_EVENT_NAME, RECEIPT_EVENT_NAME})
MAX_SSE_EVENT_BYTES = 4 * 1024 * 1024
MAX_PROVISION_BODY_BYTES = 256 * 1024
BODY_READ_TIMEOUT_S = 60.0
# How long a connection is read after a request was refused before its body
# arrived, so the caller can finish sending and read the refusal.
LINGER_S = 2.0
UPSTREAM_CONNECT_TIMEOUT_S = 15.0
# Longest silence from an upstream, and longest whole call. A reasoning model
# can think for minutes before its first byte.
UPSTREAM_IDLE_TIMEOUT_S = 600.0
UPSTREAM_TOTAL_TIMEOUT_S = 1800.0
ATTEST_TIMEOUT_S = 45.0
MAX_PENDING_NONCES = 64

# The caller's headers that go upstream. Everything else is dropped: every
# x-fugal-* header, every credential the caller sent (authorization,
# x-api-key, x-goog-api-key, cookies), the providers' beta headers (they switch
# on features the provider runs itself, such as tools, connectors and file
# stores, which reach other hosts on the miner's key; version 1 passes none
# through), and whatever a later client library adds that nobody here has read.
FORWARD_REQUEST_HEADERS = (
    "content-type",
    "accept",
    "anthropic-version",
    "idempotency-key",
)
# The upstream's headers that go back to the caller.
PASS_RESPONSE_HEADERS = frozenset({
    "content-type",
    "content-encoding",
    "retry-after",
    "request-id",
    "x-request-id",
    "openai-processing-ms",
})
PASS_RESPONSE_PREFIXES = ("x-ratelimit-", "anthropic-ratelimit-")
MAX_HEADER_VALUE_CHARS = 2048

_PLAIN_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_LIBRARY_LOGGERS = ("aiohttp.access", "aiohttp.client", "aiohttp.internal", "aiohttp.server",
                    "aiohttp.web", "aiohttp.websocket")


def silence_library_logs() -> None:
    """Switch the HTTP library's loggers off. A parse error there can quote
    the offending bytes, and a relay's bytes are other people's prompts and
    this miner's keys."""
    for name in _LIBRARY_LOGGERS:
        logging.getLogger(name).setLevel(logging.CRITICAL + 10)


class TokenBucket:
    """`rate` tokens a second up to `burst`. `take()` never waits."""

    def __init__(self, rate: float, burst: int, clock=time.monotonic) -> None:
        if rate <= 0 or burst < 1:
            raise ValueError("rate must be positive and burst at least 1")
        self._rate, self._burst, self._clock = float(rate), float(burst), clock
        self._tokens = float(burst)
        self._at = clock()

    def take(self) -> bool:
        now = self._clock()
        self._tokens = min(self._burst, self._tokens + (now - self._at) * self._rate)
        self._at = now
        if self._tokens < 1.0:
            return False
        self._tokens -= 1.0
        return True


class PeerBuckets:
    """One small bucket per calling address under one shared bucket, with a
    bound on how many addresses are remembered (the oldest is forgotten)."""

    def __init__(self, rate: float, burst: int, total_rate: float, total_burst: int,
                 clock=time.monotonic, remembered: int = OPEN_PEERS_REMEMBERED) -> None:
        self._rate, self._burst, self._clock, self._remembered = rate, burst, clock, remembered
        self._total = TokenBucket(total_rate, total_burst, clock)
        self._peers: dict[str, TokenBucket] = {}

    def take(self, peer: str) -> bool:
        bucket = self._peers.pop(peer, None)
        if bucket is None:
            bucket = TokenBucket(self._rate, self._burst, self._clock)
        self._peers[peer] = bucket               # most recently seen last
        while len(self._peers) > self._remembered:
            self._peers.pop(next(iter(self._peers)))
        return bucket.take() and self._total.take()


def _peer(request: web.Request) -> str:
    """The caller's address as the socket has it. Never a header: a caller
    chooses those."""
    name = request.transport.get_extra_info("peername") if request.transport else None
    return str(name[0]) if name else "-"


class _Stop(Exception):
    """End a request with a status and a fixed word. Never carries a value."""

    def __init__(self, status: int, code: str, headers: dict | None = None):
        super().__init__(code)
        self.status, self.code, self.headers = status, code, headers or {}


@dataclass
class _Seen:
    """What one request's log line says."""
    rid: str = "-"
    provider: str = "-"
    slot: str = "-"
    status: int = 0
    received: int = 0
    sent: int = 0
    outcome: str = "ok"
    # What a receipt echoes: the gateway's epoch (None: no receipt) and the
    # model it named.
    epoch: int | None = None
    model: str = ""
    # The reply once its status line has gone out: from then on no other
    # response can be sent on this connection.
    started: web.StreamResponse | None = None


def _one(headers, name: str) -> str | None:
    """A header's value when it was sent exactly once and is of sane length."""
    values = headers.getall(name, ())
    if len(values) != 1 or len(values[0]) > MAX_HEADER_VALUE_CHARS:
        return None
    return values[0]


class ReservedEventFilter:
    """Drops, from an upstream's SSE stream, any event whose `event` field is
    one of the relay's reserved names (RESERVED_EVENT_NAMES: the cut event and
    the receipt event), with all that event's lines, so the only such event a
    caller can see is one the relay wrote. Every
    other byte goes on unchanged and in order.

    Lines end with CR, LF or CRLF (the SSE rule); an event ends at an empty
    line. An event is held until its empty line, since its `event` field may
    follow its data lines. The field is matched after the SSE parsing: the
    name `event` exactly, an optional single space after the colon, the
    value exactly a reserved name."""

    def __init__(self) -> None:
        self._pending = b""          # bytes not yet split into whole lines
        self._event: list[bytes] = []
        self._reserved = False
        self._size = 0

    def _lines(self, data: bytes, final: bool):
        buf = self._pending + data
        out, start, i, n = [], 0, 0, len(buf)
        while i < n:
            c = buf[i]
            if c == 0x0A:                                    # LF
                out.append(buf[start:i + 1])
                start = i = i + 1
            elif c == 0x0D:                                  # CR or CRLF
                if i + 1 < n:
                    end = i + 2 if buf[i + 1] == 0x0A else i + 1
                    out.append(buf[start:end])
                    start = i = end
                elif final:
                    out.append(buf[start:i + 1])
                    start = i = i + 1
                else:
                    break                                    # wait: CR may be CRLF
            else:
                i += 1
        self._pending = buf[start:]
        if final and self._pending:
            out.append(self._pending)
            self._pending = b""
        return out

    def _take(self, line: bytes) -> bytes:
        bare = line.rstrip(b"\r\n")
        if not bare:                                         # the event ends here
            event, reserved = b"".join(self._event) + line, self._reserved
            self._event, self._reserved, self._size = [], False, 0
            return b"" if reserved else event
        name, colon, value = bare.partition(b":")
        if colon and name == b"event":
            if value.startswith(b" "):
                value = value[1:]
            if value in RESERVED_EVENT_NAMES:
                self._reserved = True
        self._event.append(line)
        self._size += len(line)
        if self._size > MAX_SSE_EVENT_BYTES:
            raise ValueError("an SSE event longer than the relay holds")
        return b""

    def feed(self, data: bytes) -> bytes:
        return b"".join(self._take(line) for line in self._lines(data, False))

    def flush(self) -> bytes:
        """At the end of the stream: what is left, unless it is reserved."""
        out = b"".join(self._take(line) for line in self._lines(b"", True))
        rest = b"" if self._reserved else b"".join(self._event)
        self._event, self._reserved, self._size = [], False, 0
        return out + rest


def _ends_answer(doc) -> bool:
    """Does a stream chunk end the answer: a finish reason in any choice, a
    usage object, or the provider's request metadata?"""
    if not isinstance(doc, dict):
        return False
    if doc.get("usage") is not None or doc.get("openrouter_metadata") is not None:
        return True
    choices = doc.get("choices")
    return isinstance(choices, list) and any(
        isinstance(c, dict) and (c.get("finish_reason") is not None
                                 or c.get("native_finish_reason") is not None)
        for c in choices)


def _error(status: int, code: str, headers: dict | None = None) -> web.Response:
    return web.json_response({"error": code}, status=status, headers=headers)


async def _name_the_server(_request, response) -> None:
    # Otherwise the library announces itself and its version on every reply.
    response.headers["Server"] = "fugal-inference-relay"


class Relay:
    """One relay process: its identity, its keys, its two listeners.

    `resolver` and `upstream_ssl` exist for the tests, which stand a local
    server in for an upstream: the relay still builds the URL from the shipped
    list and still verifies the certificate against the host name, only
    against the tests' own authority. Neither is reachable from the command
    line, the environment or a request, and neither can add a host.
    """

    def __init__(self, *, mock: bool = False, rate: float = RATE_PER_S,
                 burst: int = RATE_BURST, clock=time.monotonic,
                 resolver=None, upstream_ssl=None, clock_wall=time.time) -> None:
        self.upstreams = upstream_list.load()
        self.identity = Identity(mock=mock)
        self.store = KeyStore(self.upstreams)
        self._bucket = TokenBucket(rate, burst, clock)
        self._open = PeerBuckets(OPEN_RATE_PER_S, OPEN_RATE_BURST, OPEN_TOTAL_RATE_PER_S,
                                 OPEN_TOTAL_BURST, clock)
        self._resolver = resolver
        self._upstream_ssl = upstream_ssl
        self._session: aiohttp.ClientSession | None = None
        # One token cache per token service and scope the list names
        # (google_auth.py); both come from the measured list.
        self._tokens = {pair: google_auth.TokenCache(pair[0], pair[1], self._fetch_token)
                        for pair in sorted({(u.token_host, scope)
                                            for u in self.upstreams.values() if u.token_host
                                            for scope in (u.token_scope, u.logging_scope)
                                            if scope})}
        # Provider-side content logging, per (provider, model) the miner pushed
        # (logging_check.py). The first round runs right after the push, and
        # /healthz says "checking" until it is done.
        self.logging = logging_check.LoggingMonitor(self._read_logging, clock=clock_wall)
        self._logging_ready = False
        self._logging_task: asyncio.Task | None = None
        self._attesting: asyncio.Semaphore | None = None
        self._pending: dict[str, None] = {}
        self._runners: list[web.AppRunner] = []
        self.relay_port = 0
        self.provision_port = 0

    # --- lifecycle ---------------------------------------------------------

    async def start(self, *, host: str = "0.0.0.0", port: int = RELAY_PORT,
                    provision_port: int = PROVISION_PORT) -> None:
        """Bind both listeners. Port 0 asks the system for a free one; the
        ports bound are in `relay_port` and `provision_port`."""
        silence_library_logs()
        self._attesting = asyncio.Semaphore(ATTEST_IN_FLIGHT)
        # The system's trust store, with the host name checked: an upstream is
        # who the list says only if its certificate says so too.
        context = self._upstream_ssl if self._upstream_ssl is not None \
            else ssl.create_default_context()
        connector = aiohttp.TCPConnector(limit=256, resolver=self._resolver, ssl=context)
        self._session = aiohttp.ClientSession(
            connector=connector, auto_decompress=False, trust_env=False,
            cookie_jar=aiohttp.DummyCookieJar())

        relay_app = web.Application(client_max_size=MAX_BODY_BYTES)
        relay_app.router.add_route("*", "/{tail:.*}", self._handle)
        provision_app = web.Application(client_max_size=MAX_PROVISION_BODY_BYTES)
        provision_app.router.add_route("*", "/{tail:.*}", self._handle_provision)
        for app in (relay_app, provision_app):
            app.on_response_prepare.append(_name_the_server)

        bound = []
        for app, bind_port, ssl_context in ((relay_app, port, self.identity.ssl_context),
                                            (provision_app, provision_port, None)):
            runner = web.AppRunner(app, access_log=None, handle_signals=False,
                                   lingering_time=LINGER_S)
            await runner.setup()
            self._runners.append(runner)
            site = web.TCPSite(runner, host, bind_port, ssl_context=ssl_context)
            await site.start()
            bound.append(runner.addresses[0][1])
        self.relay_port, self.provision_port = bound
        logger.info("relay %s listening: relay port %d (TLS), provisioning port %d; "
                    "attestation %s; %d upstream(s) in the image",
                    RELAY_VERSION, self.relay_port, self.provision_port,
                    "MOCK" if self.identity.mock else "dstack", len(self.upstreams))
        if self.identity.mock:
            logger.warning("MOCK ATTESTATION: this relay proves nothing about its hardware "
                           "or image. For tests and rehearsals only.")

    async def stop(self) -> None:
        if self._logging_task is not None:
            self._logging_task.cancel()
            try:
                await self._logging_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            self._logging_task = None
        for runner in self._runners:
            await runner.cleanup()
        self._runners = []
        if self._session is not None:
            await self._session.close()
            self._session = None

    # --- the provisioning port ---------------------------------------------

    async def _handle_provision(self, request: web.Request) -> web.Response:
        path = request.path
        if request.method == "GET" and path == "/provision/status":
            return web.json_response({"provisioned": self.store.ready})
        if request.method != "POST" or path not in ("/provision/attest", "/provision"):
            return _error(404, "not_found")
        if self.store.ready:
            # After the one push there is nothing left to do here, and the
            # attest path must not stay open as a source of quotes.
            return _error(409, "already_provisioned")
        try:
            body = json.loads(await asyncio.wait_for(request.read(), BODY_READ_TIMEOUT_S))
        except web.HTTPRequestEntityTooLarge:
            return _error(413, "body_too_large")
        except (ValueError, asyncio.TimeoutError):
            return _error(400, "bad_json")
        if not isinstance(body, dict):
            return _error(400, "bad_json")

        if path == "/provision/attest":
            nonce = body.get("nonce", "")
            try:
                data = report_data_for(nonce, self.identity.provision_pubkey)
            except (ProvisionError, ValueError, TypeError):
                return _error(400, "bad_nonce")
            if not self._open.take(_peer(request)):
                return _error(429, "rate_limited", {"retry-after": "1"})
            try:
                blob = await self._quote(data)
            except Exception as e:  # noqa: BLE001 - reported by class, never by content
                logger.error("attestation failed during provisioning: %s", type(e).__name__)
                return _error(503, "attestation_unavailable")
            self._pending[nonce] = None
            while len(self._pending) > MAX_PENDING_NONCES:
                self._pending.pop(next(iter(self._pending)))
            return web.json_response({
                "attestation": blob.hex(),
                "pubkey": self.identity.provision_pubkey.hex(),
                "kind": self.identity.kind,
            })

        nonce = body.get("nonce", "")
        if not isinstance(nonce, str) or self._pending.pop(nonce, "absent") is not None:
            # Never attested here, or already spent.
            return _error(400, "nonce_not_attested")
        try:
            payload = unseal(self.identity.provision_private, body, self.upstreams)
            self.store.accept(payload)
        except ProvisionError as e:
            # The message names fields and rules, never values.
            return web.json_response({"error": "refused", "detail": str(e)}, status=400)
        self._start_logging_checks()
        return web.json_response({"provisioned": True})

    async def _quote(self, data: bytes) -> bytes:
        async with self._attesting:
            return await asyncio.wait_for(
                asyncio.get_running_loop().run_in_executor(None, self.identity.quote, data),
                ATTEST_TIMEOUT_S)

    # --- the relay port ------------------------------------------------------

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        started = time.monotonic()
        seen = _Seen()
        try:
            response = await self._route(request, seen)
        except _Stop as stop:
            seen.outcome = stop.code
            response = _error(stop.status, stop.code, stop.headers)
        except upstream_list.Refused as refused:
            seen.outcome = refused.code
            response = _error(403 if refused.code == "path_not_allowed" else 400, refused.code)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - the class is logged, never the text
            seen.outcome = f"internal:{type(e).__name__}"
            if seen.started is not None:
                # Part of a reply is out already: cut it short rather than
                # write a second response into the first.
                if request.transport is not None:
                    request.transport.close()
                response = seen.started
            else:
                response = _error(500, "internal")
        seen.status = response.status
        logger.info("request id=%s provider=%s slot=%s status=%d in=%d out=%d ms=%d outcome=%s",
                    seen.rid, seen.provider, seen.slot, seen.status, seen.received, seen.sent,
                    int((time.monotonic() - started) * 1000), seen.outcome)
        return response

    async def _route(self, request: web.Request, seen: _Seen) -> web.StreamResponse:
        target = request.raw_path
        bare = target.partition("?")[0]
        if bare == HEALTH_PATH:
            seen.outcome = "health"
            # The gateway's own check carries the node key and is never
            # limited by what strangers send here.
            if not self.store.node_key_matches(_one(request.headers, H_NODE_KEY)) \
                    and not self._open.take(_peer(request)):
                raise _Stop(429, "rate_limited", {"retry-after": "1"})
            # A relay without its keys cannot serve: 503 until the push, and
            # until the first provider-side logging round is done.
            ready = self.store.ready
            status = "ok" if ready and self._logging_ready else \
                "checking_provider_logging" if ready else "not_provisioned"
            return web.json_response(
                {"status": status, "provisioned": ready, "relay_version": RELAY_VERSION},
                status=200 if status == "ok" else 503)
        if bare == ATTESTATION_PATH:
            seen.outcome = "attestation"
            return await self._attestation(request)
        return await self._forward(request, seen)

    async def _attestation(self, request: web.Request) -> web.Response:
        if request.method != "GET":
            raise _Stop(405, "method_not_allowed")
        if not self.store.ready:
            # No hotkey to bind yet: an attestation before the push would
            # prove an image and no miner.
            raise _Stop(503, "not_provisioned")
        try:
            nonce = parse_nonce(request.query.get("nonce"))
        except ValueError:
            raise _Stop(400, "bad_nonce") from None
        if not self._open.take(_peer(request)):
            raise _Stop(429, "rate_limited", {"retry-after": "1"})
        store, identity = self.store, self.identity
        try:
            async with self._attesting:
                doc = await asyncio.wait_for(
                    asyncio.get_running_loop().run_in_executor(
                        None, identity.attestation_info, store.hotkey, store.hotkey_pubkey,
                        nonce, self.provider_report()),
                    ATTEST_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001
            logger.error("attestation failed: %s", type(e).__name__)
            raise _Stop(503, "attestation_unavailable") from None
        return web.json_response(doc)

    def _upstream_headers(self, request: web.Request, upstream, api_key: str) -> dict:
        headers = {}
        for name in FORWARD_REQUEST_HEADERS:
            value = _one(request.headers, name)
            if value is not None:
                headers[name] = value
        headers.setdefault("accept", "*/*")
        # Replies come back uncompressed, so a JSON reply can be read for its
        # receipt and a stream is relayed byte for byte.
        headers["accept-encoding"] = "identity"
        headers["user-agent"] = f"fugal-inference-relay/{RELAY_VERSION}"
        for name, value in upstream.upstream_headers:
            headers[name] = value
        name, value = upstream.auth_header(api_key)
        headers[name] = value
        return headers

    async def _forward(self, request: web.Request, seen: _Seen) -> web.StreamResponse:
        store = self.store
        if not store.ready:
            raise _Stop(503, "not_provisioned")
        if not store.node_key_matches(_one(request.headers, H_NODE_KEY)):
            raise _Stop(401, "bad_node_key")
        rid = _one(request.headers, H_REQUEST_ID)
        if rid is not None and _PLAIN_ID.fullmatch(rid):
            seen.rid = rid
        seen.epoch = receipt.parse_epoch(_one(request.headers, H_EPOCH))
        if not self._bucket.take():
            raise _Stop(429, "rate_limited", {"retry-after": "1"})
        listed = self.upstreams.get(_one(request.headers, H_PROVIDER) or "")
        if listed is None:
            raise _Stop(501, "unknown_provider")
        seen.provider = listed.provider
        slot = _one(request.headers, H_SLOT)
        api_key = store.key_for(listed.provider, slot)
        # The entry as pushed: a templated one bound to the miner's host.
        upstream = store.upstream_for(listed.provider)
        if api_key is None or upstream is None or not upstream.bound:
            raise _Stop(421, "unknown_slot")
        seen.slot = slot
        method = request.method
        if method not in ("POST", "GET"):
            raise _Stop(405, "method_not_allowed")
        path, query = upstream_list.split_target(request.raw_path, upstream)
        model = ""
        if method == "GET":
            # Only an upstream's model list is read. It names no model, so
            # the model header has nothing to be checked against.
            if not upstream.lists_models(path):
                raise _Stop(405, "method_not_allowed")
        else:
            model = upstream_list.clean_model(_one(request.headers, H_UPSTREAM_MODEL))
            seen.model = model
            if not upstream.allows_path(path):
                raise upstream_list.Refused("path_not_allowed", "outside this upstream's paths")
        query = upstream_list.clean_query(upstream, query)
        if request.content_length is not None and request.content_length > MAX_BODY_BYTES:
            raise _Stop(413, "body_too_large")
        try:
            body = await asyncio.wait_for(request.read(), BODY_READ_TIMEOUT_S)
        except web.HTTPRequestEntityTooLarge:
            raise _Stop(413, "body_too_large") from None
        except asyncio.TimeoutError:
            raise _Stop(408, "body_timeout") from None
        seen.received = len(body)
        if method == "GET":
            if body:
                raise upstream_list.Refused("bad_body", "a model list request has no body")
        else:
            doc = upstream_list.check_model(upstream, path, body, model)
            body = upstream_list.apply_forced_body(upstream, body, doc)
            body = upstream_list.ensure_stream_usage(upstream, path, body, doc)
        if upstream.logging_path and method == "POST":
            # The model is served only while its provider-side logging reads off.
            state = await self.logging.ensure(upstream.provider, model)
            if state == logging_check.ENABLED:
                raise _Stop(403, "provider_logging_enabled")
            if state != logging_check.VERIFIED_OFF:
                raise _Stop(503, "provider_logging_unknown", {"retry-after": "30"})
        credential = api_key
        if upstream.auth == "google-service-account":
            # After every check above: a refused request never makes a token.
            credential = await self._token(upstream, slot, api_key)

        url = URL.build(scheme="https", host=upstream.host, path=path, query_string=query,
                        encoded=True)
        timeout = aiohttp.ClientTimeout(total=UPSTREAM_TOTAL_TIMEOUT_S,
                                        connect=UPSTREAM_CONNECT_TIMEOUT_S,
                                        sock_read=UPSTREAM_IDLE_TIMEOUT_S)
        try:
            reply = await self._session.request(
                method, url, data=body or None,
                headers=self._upstream_headers(request, upstream, credential),
                allow_redirects=False, timeout=timeout)
        except asyncio.TimeoutError:
            raise _Stop(504, "upstream_timeout") from None
        except (aiohttp.ClientError, OSError):
            # Unreachable, or a certificate that does not verify for the host.
            raise _Stop(502, "upstream_unreachable") from None
        if upstream.logging_path and method == "POST" and reply.status in RECHECK_LOGGING_ON:
            # An error that could follow a configuration change: read the
            # switch again before this model is served again.
            self.logging.invalidate(upstream.provider, model)
        try:
            return await self._relay_reply(request, reply, upstream, seen)
        finally:
            # Returns the connection when the reply was read to its end and
            # closes it otherwise.
            reply.release()

    # --- provider-side content logging (logging_check.py) -------------------

    def provider_report(self) -> list[dict]:
        """The attestation document's provider rows: slots, bound targets,
        and each provider's logging state. Never a key or a token."""
        rows = self.store.provider_slots()
        for row in rows:
            upstream = self.store.upstream_for(row["provider"])
            if upstream is not None and upstream.logging_path:
                row["logging"] = self.logging.report(row["provider"])
            else:
                row["logging"] = {"state": logging_check.NOT_VERIFIABLE, "checked_at": None}
        return rows

    def _start_logging_checks(self) -> None:
        for provider in sorted(self.upstreams):
            upstream = self.store.upstream_for(provider)
            if upstream is not None and upstream.logging_path:
                self.logging.watch(provider, upstream.models, upstream.logging_interval_s)
        if not self.logging.watched():
            self._logging_ready = True
            return
        self._logging_task = asyncio.get_running_loop().create_task(self._logging_loop())

    async def _logging_loop(self) -> None:
        interval = min(u.logging_interval_s for u in self.upstreams.values()
                       if u.logging_interval_s)
        while True:
            await self.logging.refresh_all()
            self._logging_ready = True
            await asyncio.sleep(interval)

    async def _read_logging(self, provider: str, model: str) -> str:
        """One read of a model's provider-side logging switch: Vertex AI's
        fetchPublisherModelConfig on the bound host, with a token of the
        list's logging scope made from the provider's first key. Same session,
        same certificate checks, no redirects; the reply is read up to a
        bound, judged, and dropped."""
        upstream = self.store.upstream_for(provider)
        first = self.store.first_slot(provider)
        if upstream is None or first is None:
            return logging_check.UNKNOWN
        slot, account = first
        try:
            token = await self._tokens[(upstream.token_host, upstream.logging_scope)].get(
                slot, account)
        except (google_auth.TokenError, asyncio.TimeoutError, aiohttp.ClientError, OSError):
            return logging_check.UNKNOWN
        url = URL.build(scheme="https", host=upstream.host,
                        path=upstream_list.logging_path_for(upstream, model), encoded=True)
        timeout = aiohttp.ClientTimeout(total=UPSTREAM_CONNECT_TIMEOUT_S * 2,
                                        connect=UPSTREAM_CONNECT_TIMEOUT_S)
        headers = {"authorization": f"Bearer {token}", "accept": "application/json",
                   "accept-encoding": "identity",
                   "user-agent": f"fugal-inference-relay/{RELAY_VERSION}"}
        try:
            async with self._session.get(url, headers=headers, allow_redirects=False,
                                         timeout=timeout) as reply:
                held, whole = await self._read_bounded(reply, logging_check.MAX_REPLY_BYTES)
                status = reply.status
        except (asyncio.TimeoutError, aiohttp.ClientError, OSError):
            return logging_check.UNKNOWN
        if not whole:
            return logging_check.UNKNOWN
        return logging_check.read_vertex_config(status, held)

    async def _token(self, upstream, slot: str, account) -> str:
        """An access token for a service-account slot. The token service's
        refusals become the relay's own fixed answers; the token never leaves
        this process except as the one upstream's credential header."""
        try:
            return await self._tokens[(upstream.token_host, upstream.token_scope)].get(
                slot, account)
        except google_auth.TokenError as e:
            raise _Stop(e.status, e.code,
                        {"retry-after": "1"} if e.status == 429 else None) from None
        except asyncio.TimeoutError:
            raise _Stop(504, "upstream_timeout") from None
        except (aiohttp.ClientError, OSError):
            raise _Stop(502, "upstream_unreachable") from None

    async def _fetch_token(self, url: str, body: bytes) -> tuple[int, bytes]:
        """POST one token request to the baked token service (the URL comes
        from google_auth.token_url of the list's token_host). Same session,
        same certificate checks, no redirects; the reply is read up to a
        bound and never passed on."""
        timeout = aiohttp.ClientTimeout(total=UPSTREAM_CONNECT_TIMEOUT_S * 2,
                                        connect=UPSTREAM_CONNECT_TIMEOUT_S)
        headers = {"content-type": "application/x-www-form-urlencoded",
                   "accept": "application/json", "accept-encoding": "identity",
                   "user-agent": f"fugal-inference-relay/{RELAY_VERSION}"}
        async with self._session.post(URL(url, encoded=True), data=body, headers=headers,
                                      allow_redirects=False, timeout=timeout) as reply:
            held, whole = await self._read_bounded(reply, google_auth.MAX_TOKEN_REPLY_BYTES)
            return reply.status, held if whole else b""

    async def _relay_reply(self, request: web.Request, reply: aiohttp.ClientResponse,
                           upstream, seen: _Seen) -> web.StreamResponse:
        headers = {}
        for name, value in reply.headers.items():
            low = name.lower()
            if (low in PASS_RESPONSE_HEADERS or low.startswith(PASS_RESPONSE_PREFIXES)) \
                    and len(value) <= MAX_HEADER_VALUE_CHARS:
                headers[low] = value

        held = b""
        media = reply.headers.get("content-type", "").partition(";")[0].strip().lower()
        own_key = bool(upstream.own_key_markers) and reply.status == 200
        if (reply.status == 200 and media == "application/json"
                and (seen.rid != "-" or own_key)
                and "content-encoding" not in reply.headers):
            # A whole JSON reply: hold it (up to a bound) so its receipt can
            # go out as a header. Nothing has been sent yet, so an upstream
            # that fails here is still an honest 502.
            try:
                held, whole = await self._read_bounded(reply, receipt.RECEIPT_MAX_BYTES)
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                raise _Stop(502, "upstream_failed") from None
            if own_key:
                # A reply served with the account owner's own upstream key is
                # not supply through the provider: never delivered, and one
                # that does not say is not delivered either.
                try:
                    state = upstream_list.own_key_state(upstream, json.loads(held)) \
                        if whole else None
                except (ValueError, RecursionError):
                    state = None
                if state == "own_key":
                    raise _Stop(502, "own_key_reply_refused")
                if state != "provider_key":
                    raise _Stop(502, "own_key_unverified")
            if whole:
                sent = receipt.BodyHash()
                sent.update(held)
                signed = self._receipt(upstream, seen, receipt.read_usage(upstream.wire, held),
                                       sent, streamed=False)
                if signed is not None:
                    headers[H_RECEIPT], headers[H_RECEIPT_PAYLOAD] = receipt.headers(*signed)
                seen.sent = len(held)
                return web.Response(status=200, body=held, headers=headers)

        if own_key and media != "text/event-stream":
            # Neither a whole JSON reply nor a stream the relay can read.
            raise _Stop(502, "own_key_unverified")
        response = web.StreamResponse(status=reply.status, headers=headers)
        seen.started = response
        if own_key:
            return await self._relay_checked_stream(request, reply, upstream, seen, response)
        sse = ReservedEventFilter() if media == "text/event-stream" else None
        # A stream's receipt: its usage read as it passes, and the bytes sent.
        usage = receipt.StreamUsage(upstream.wire) \
            if sse is not None and reply.status == 200 else None
        sent = receipt.BodyHash()
        try:
            await response.prepare(request)
            if held:
                await response.write(held)
                seen.sent += len(held)
        except (ConnectionError, OSError):
            seen.outcome = "caller_gone"
            return response
        while True:
            try:
                raw = await reply.content.readany()
                chunk = raw if sse is None else sse.feed(raw) if raw else sse.flush()
            except ValueError:
                seen.outcome = "sse_event_too_large"
                if request.transport is not None:
                    request.transport.close()
                return response
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                # The status has gone out, so it cannot be changed. The one
                # honest signal left is a reply that does not end properly:
                # close without the final chunk, and the caller sees a
                # transfer cut short rather than a complete answer.
                seen.outcome = "upstream_failed_midstream"
                if request.transport is not None:
                    request.transport.close()
                return response
            if chunk:
                try:
                    await response.write(chunk)
                except (ConnectionError, OSError):
                    seen.outcome = "caller_gone"
                    return response
                seen.sent += len(chunk)
                sent.update(chunk)
                if usage is not None:
                    usage.feed(chunk)
            if not raw:
                break
        try:
            if usage is not None:
                await self._write_stream_receipt(response, upstream, seen, usage, sent)
            await response.write_eof()
        except (ConnectionError, OSError):
            seen.outcome = "caller_gone"
        return response

    async def _relay_checked_stream(self, request, reply, upstream, seen: _Seen,
                                    response: web.StreamResponse) -> web.StreamResponse:
        """A stream from an upstream with own-key markers, passed on line by
        line. The status has gone out, so what the relay controls is which
        lines go out and how the stream ends.

        From the first line that ends the answer (a chunk with a
        `finish_reason` in any choice, a `usage` object or the provider's
        metadata, or `data: [DONE]`), every line is held back, in order,
        until a chunk says how the reply was served. Served with the
        provider's key: the held lines go out byte for byte and the stream
        goes on to its end. Served with the account owner's own key, or a
        stream that never says: the held lines never go out, and the stream
        is cut, so the caller sees no finish reason, no usage and no end.
        Text that went out before the first ending line cannot be called
        back; a cut stream has no receipt, and the gateway pays nothing for
        a stream without its end.

        A cut the relay makes on its verdict is explicit: immediately before
        closing it writes exactly one SSE event, `event: fugal_relay_cut`
        with `data: {"reason": "<own_key_reply_refused|own_key_unverified>"}`
        (CUT_EVENT), so the gateway can tell it from a network break. It is
        preceded by a lone newline only when the text before it ended inside
        an event. An upstream that fails mid-stream, or a caller that goes,
        gets no such event."""
        tail = b"\n\n"

        async def cut(outcome: str) -> web.StreamResponse:
            seen.outcome = outcome
            if outcome in ("own_key_reply_refused", "own_key_unverified"):
                event = CUT_EVENT % outcome.encode()
                if not tail.endswith(b"\n\n"):
                    event = b"\n" + event
                try:
                    await response.write(event)
                except (ConnectionError, OSError):
                    pass
            if request.transport is not None:
                request.transport.close()
            return response

        try:
            await response.prepare(request)
        except (ConnectionError, OSError):
            seen.outcome = "caller_gone"
            return response
        pending, held, verdict = b"", [], None
        sse = ReservedEventFilter()
        usage = receipt.StreamUsage(upstream.wire)
        sent = receipt.BodyHash()
        while True:
            try:
                raw = await reply.content.readany()
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
                return await cut("upstream_failed_midstream")
            try:
                chunk = sse.feed(raw) if raw else sse.flush()
            except ValueError:
                return await cut("own_key_unverified")
            last = not raw
            usage.feed(chunk)
            pending += chunk
            lines = pending.split(b"\n")
            pending = b"" if last else lines.pop()
            if len(pending) > receipt.RECEIPT_MAX_BYTES or \
                    sum(len(x) for x in held) > receipt.RECEIPT_MAX_BYTES:
                return await cut("own_key_unverified")
            out = []
            for n, line in enumerate(lines):
                if last and n == len(lines) - 1 and not line:
                    continue
                data = line.rstrip(b"\r")
                state, ending = None, False
                if data.startswith(b"data:"):
                    payload = data[5:].strip()
                    if payload == b"[DONE]":
                        ending = True
                    else:
                        try:
                            doc = json.loads(payload)
                        except (ValueError, RecursionError):
                            doc = None
                        state = upstream_list.own_key_state(upstream, doc)
                        ending = _ends_answer(doc)
                if state == "own_key":
                    # Only text from before the first ending line can be in
                    # `out` while no verdict has been reached.
                    if out and verdict is None:
                        body = b"".join(out)
                        await response.write(body)
                        seen.sent += len(body)
                        sent.update(body)
                        tail = (tail + body)[-2:]
                    return await cut("own_key_reply_refused")
                if verdict is None and (held or ending or state == "provider_key"):
                    held.append(line + b"\n")
                    if state == "provider_key":
                        verdict = state
                        out.extend(held)
                        held = []
                    continue
                out.append(line + b"\n")
            try:
                if out:
                    body = b"".join(out)
                    await response.write(body)
                    seen.sent += len(body)
                    sent.update(body)
                    tail = (tail + body)[-2:]
                if last:
                    if verdict != "provider_key":
                        return await cut("own_key_unverified")
                    await self._write_stream_receipt(response, upstream, seen, usage, sent)
                    await response.write_eof()
                    return response
            except (ConnectionError, OSError):
                seen.outcome = "caller_gone"
                return response

    # --- receipts (receipt.py) ------------------------------------------------

    def _receipt(self, upstream, seen: _Seen, usage, sent: receipt.BodyHash, *,
                 streamed: bool) -> tuple[bytes, bytes] | None:
        """(payload, signature) of a reply relayed whole with status 200, or
        None when it has no receipt: no usage the relay could read, or a
        request without the gateway's request id or epoch."""
        if usage is None or seen.rid == "-" or seen.epoch is None or not self.store.hotkey:
            return None
        payload = receipt.build(
            hotkey=self.store.hotkey, td_pubkey=self.identity.td_pubkey.hex(),
            epoch_index=seen.epoch, request_id=seen.rid, provider=upstream.provider,
            upstream_host=upstream.host, model_requested=seen.model,
            model_echo=usage.echo, streamed=streamed, input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens, cache_read_input_tokens=usage.cache_read,
            cache_creation_input_tokens=usage.cache_created, body_sha256=sent.hexdigest(),
            body_bytes=sent.size, relay_version=RELAY_VERSION)
        return payload, self.identity.sign(receipt.message(payload))

    async def _write_stream_receipt(self, response, upstream, seen: _Seen,
                                    usage: receipt.StreamUsage, sent: receipt.BodyHash) -> None:
        """At the end of a stream relayed whole: its receipt event, when it
        has one. Raises what a write raises."""
        signed = self._receipt(upstream, seen, usage.result(), sent, streamed=True)
        if signed is not None:
            event = receipt.stream_event(*signed, sent.tail)
            await response.write(event)
            seen.sent += len(event)

    @staticmethod
    async def _read_bounded(reply: aiohttp.ClientResponse, limit: int) -> tuple[bytes, bool]:
        """(the bytes read, whether that is the whole reply) with at most
        `limit` bytes held."""
        parts, size = [], 0
        while size <= limit:
            chunk = await reply.content.readany()
            if not chunk:
                return b"".join(parts), True
            parts.append(chunk)
            size += len(chunk)
        return b"".join(parts), False


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m fugal_subnet.inference.relay",
        description="Run the inference relay. The upstream list is inside the image; "
                    "no flag names a host.")
    ap.add_argument("--bind", default="0.0.0.0", help="address both listeners bind")
    ap.add_argument("--port", type=int, default=RELAY_PORT, help="the relay port (TLS)")
    ap.add_argument("--provision-port", type=int, default=PROVISION_PORT,
                    help="the provisioning port (operator only)")
    ap.add_argument("--rate", type=float, default=RATE_PER_S,
                    help="forwarded requests per second before 429")
    ap.add_argument("--burst", type=int, default=RATE_BURST,
                    help="forwarded requests that may arrive at once")
    ap.add_argument("--mock-attestation", action="store_true",
                    help="synthetic quotes, for tests and rehearsals: proves nothing")
    ap.add_argument("--rehearsal-resolve", default="", metavar="FILE",
                    help="rehearsals only, refused without --mock-attestation: listed hosts "
                         "resolve to 127.0.0.1 at the file's ports and only the file's "
                         "authority is trusted (rehearsal.py). Adds no host")
    return ap


def _relay_from_args(args) -> Relay:
    """The relay the command line asks for. A rehearsal file is read only for
    a mock relay (rehearsal.load refuses any other before reading it)."""
    if not args.rehearsal_resolve:
        return Relay(mock=args.mock_attestation, rate=args.rate, burst=args.burst)
    from fugal_subnet.inference.relay import rehearsal

    plan = rehearsal.load(args.rehearsal_resolve, mock=args.mock_attestation,
                          listed_hosts=[u.host for u in upstream_list.load().values()
                                        if u.host])
    logger.warning("REHEARSAL RESOLUTION: %s resolve to 127.0.0.1 and only the rehearsal "
                   "authority is trusted. Never on a real relay.", ", ".join(sorted(plan.ports)))
    return Relay(mock=args.mock_attestation, rate=args.rate, burst=args.burst,
                 resolver=plan.resolver(), upstream_ssl=plan.ssl_context())


async def _serve(args, relay: Relay) -> None:
    # As the first process of a container nothing ends this one on SIGTERM
    # unless it asks to be told.
    done = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, done.set)
    await relay.start(host=args.bind, port=args.port, provision_port=args.provision_port)
    logger.info("waiting to be provisioned (scripts/inference_provision.py)")
    try:
        await done.wait()
    finally:
        await relay.stop()
        logger.info("stopped")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from fugal_subnet.inference.relay.rehearsal import RehearsalError

    try:
        relay = _relay_from_args(args)
    except (RehearsalError, OSError) as e:
        # Before any port is bound. The message names rules, never a value.
        logger.error("not started: %s", e if isinstance(e, RehearsalError) else type(e).__name__)
        return 2
    asyncio.run(_serve(args, relay))
    return 0
