"""TEE runtime: MeteringProxy and benchmark execution environment.

The MeteringProxy sits between the benchmark harness and the OpenRouter API,
recording every API call with exact token counts and costs. Inside a real
TEE, the proxy's records are covered by the hardware attestation.

Forked from ThirtySpokes/Chutes (MIT licensed) runtime patterns, adapted
for Fugal's model routing benchmark.
"""
from __future__ import annotations

import errno
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from threading import Thread
from urllib.request import Request

from fugal_subnet.config import PROXY_CALL_DEADLINE_S

logger = logging.getLogger(__name__)

# Upstream the metering proxy forwards to. Configurable because operators
# legitimately front OpenRouter with a gateway, a regional endpoint, or an
# OpenAI-compatible provider — and because it lets a local testnet point the
# REAL proxy at a local stub, so the metering, pricing and token accounting
# under test are the production ones rather than a monkeypatch.
_OPENROUTER_BASE = os.getenv(
    "FUGAL_OPENROUTER_BASE", "https://openrouter.ai/api/v1",
).rstrip("/")

# Protocol v6 (design D13): two upstreams, both fixed in the measured image and never set
# by the miner: the Fugal gateway first, OpenRouter (`_OPENROUTER_BASE`, above) when the
# gateway answers any non-2xx status, sends no answer, or does not answer in time. The
# gateway's base has no environment override at all: nothing a compose or an operator sets
# can move it. Exam calls are ordinary paid gateway requests (D14): the body is the one the
# OpenRouter call would carry, under the miner's own gateway key, with no extra header.
# Used only by a proxy started for protocol v6 (MeteringProxy.failover); the calls of
# earlier protocols go to `_OPENROUTER_BASE` exactly as before.
# The sealed gateway's own endpoint: TLS ends inside the gateway's TD. (fugalai.com/v1 is a
# compatibility path through the site's web host, which sees requests in the clear, and a
# redirect counts as a non-2xx answer here.)
GATEWAY_BASE = "https://api.fugalai.com/v1"
# The gateway's attempt ends at this share of the call's own deadline (numerator,
# denominator); OpenRouter then has the rest. One wall-clock deadline bounds the whole call.
GATEWAY_DEADLINE_SHARE = (1, 2)
# A v6 call's wall-clock deadline, both upstreams and every retry included: the slowest
# v3 effort's (config.PROXY_CALL_DEADLINE_V3_S), since a 32,000-token answer from a slow
# model needs it whatever its effort. The harness may still ask for a shorter one.
# Kept beside the proxy that reads it (classified here, and registered in v6's own section
# of the digest, consensus_v6); the test chain confirms it against the collection window
# (design section 13).
V6_CALL_DEADLINE_S = 1800.0
UPSTREAM_GATEWAY = "gateway"
UPSTREAM_OPENROUTER = "openrouter"
# The gateway attempt's connect bound: TCP and TLS set up, and each send of the request, within
# this many seconds, else OpenRouter is asked at once. A healthy connect takes well under a
# second; an unreachable or blackholed gateway would otherwise hold the call for its whole
# share. The ANSWER cannot get a bound this short: for a non-streamed request the gateway sends
# its status line only once the whole answer is ready (it collects the run, then writes one
# JSON body), so a short wait for the first byte would send every long reasoning call to
# OpenRouter as well and pay for it twice. That wait stays bounded by GATEWAY_DEADLINE_SHARE,
# and by the two rules below.
GATEWAY_CONNECT_S = 20.0
# Until the gateway has sent any reply in this proxy's life, an attempt that has waited this
# long while at least GATEWAY_BREAKER_FAILURES attempts are waiting opens the breaker (below).
# A healthy gateway answers its first short call (a tool turn, a one-line chat reply) in a few
# seconds at the opening burst, so this only fires on a gateway that takes requests and
# answers none; it never applies once the gateway has replied.
GATEWAY_FIRST_ANSWER_S = 60.0
# The breaker: after this many gateway attempts in a row that got no reply at all (a transport
# error, the connect bound, the deadline), the proxy asks OpenRouter directly for the rest of its
# life, and the attempts still waiting on the gateway move to OpenRouter at once. A v6 proxy
# lives for one epoch's calls (harness_v6.run_epoch_cells starts and tears down one per run),
# so the next epoch asks the gateway first again. Any reply from the gateway, whatever its status, resets the count: a gateway that
# answers quickly (a 402 or 429 when it has no supplier) costs no time, and its calls keep
# going to it first (D14).
GATEWAY_BREAKER_FAILURES = 3

# Upstream retry policy, inside the measured image so every miner has it.
# Mainnet day one (2026-11-03): ~13% of a seed's calls failed on 429 from one
# provider's shared pool and every failure was scored as a wrong answer, which
# put an otherwise frontier-level head 0.11 below the frontier. A bounded retry
# with backoff turns most of those into answers. Hard limits keep the whole
# attempt inside PROXY_CALL_DEADLINE_S (wall clock, retries included), which is
# itself inside the harness's wait (HARNESS_CALL_TIMEOUT_S): at most
# PROXY_MAX_ATTEMPTS tries, no new try after PROXY_RETRY_BUDGET_S, each wait
# capped at PROXY_MAX_WAIT_S.
# 401/402 are never retried: they mean the operator's key or balance, and
# they are logged as such so a payment problem is never read as model quality.
PROXY_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
PROXY_OPERATOR_STATUS = {
    401: "unauthorized key",
    402: "payment required: the account balance is exhausted",
    # A key with a total spend limit returns 403 once the limit is reached, on
    # every call: an operator problem exactly like 402, never transient.
    403: "forbidden: the key's spend limit is reached or the key is disabled",
}
# OpenRouter's in-flight spending budget (prepaid accounts below a balance
# threshold, and newer accounts): every running request holds its input plus
# max_tokens at the endpoint's prices, and a request that does not fit is
# refused with 402 before it reaches a provider, even with a positive balance.
# The 402 body's metadata.reason says which: "in_flight_budget_exhausted" is
# temporary (the holds of running calls release) and is retried like a 429;
# "weight_exceeds_budget" means this one request is larger than the whole budget
# and no retry can help. Any other 402 is the balance itself.
OPENROUTER_402_TRANSIENT = "in_flight_budget_exhausted"
OPENROUTER_402_TOO_LARGE = "weight_exceeds_budget"
PROXY_MAX_ATTEMPTS = 3
PROXY_RETRY_BUDGET_S = 300.0   # no new attempt after this; the call itself ends by PROXY_CALL_DEADLINE_S
PROXY_MAX_WAIT_S = 20.0
# A 200 is not always an answer. OpenRouter also reports a provider's failure
# inside a 200 body ({"error": {"code": 429 | 502 | 403, ...}}, no `choices`),
# and a reply can arrive cut short or not as JSON at all. Relayed as they were,
# those were recorded with zero tokens and graded as a wrong answer that
# completed, and a wrong answer votes in the grade every miner shares for that
# (question, model) cell. They go through the same retry loop as a 429/5xx
# status instead, inside the same attempts and the same deadline, and a call
# that still has no answer at the end fails: 502 to the harness, `failed` in the
# proof, no vote. An error no retry can change fails at once: an operator status
# (PROXY_OPERATOR_STATUS) as the body's error code, or an error code or type
# that names a refusal, matched against these after lower-casing and reading
# "-" and " " as "_".
PROXY_REFUSAL_MARKERS = ("content_policy", "content_filter", "moderation", "forbidden")


def _retry_wait(attempt: int, retry_after: str | None) -> float:
    """Backoff in seconds before attempt+1: 1, 3, 9 … with jitter, or the
    upstream's Retry-After when it is larger, capped at PROXY_MAX_WAIT_S."""
    import random
    base = min(PROXY_MAX_WAIT_S, 3.0 ** (attempt - 1)) + random.uniform(0.0, 1.0)
    if retry_after:
        try:
            base = max(base, float(retry_after))
        except ValueError:
            pass
    return min(PROXY_MAX_WAIT_S, base)


def _log_cap_overrun(model_id: str, completion_tokens) -> None:
    """Name any reply that exceeded the harness's answer budget.

    Some providers bound reasoning tokens loosely or not at all, so a reply can
    bill more than `HARNESS_MAX_TOKENS` asked for (measured 2026-11-04: one model
    returned 17,763 against 16,384). Nothing is refused, because the call
    happened and its tokens are attested and billed either way; the warning is so
    the operator sees which model, how far over and how often, from every call
    rather than from a one-off probe.
    """
    from fugal_subnet.config import HARNESS_MAX_TOKENS
    try:
        n = int(completion_tokens or 0)
    except (TypeError, ValueError):
        return
    if n > HARNESS_MAX_TOKENS:
        logger.warning("Model %s returned %d completion tokens, over the %d answer budget (+%d)",
                       model_id, n, HARNESS_MAX_TOKENS, n - HARNESS_MAX_TOKENS)


def _metadata_reason(body) -> str:
    """error.metadata.reason of a decoded OpenRouter error body, or "" when there is none."""
    try:
        meta = (body.get("error") or {}).get("metadata") or {}
        reason = meta.get("reason", "")
        return reason if isinstance(reason, str) else ""
    except Exception:
        return ""


def _402_reason(err) -> str:
    """metadata.reason from an OpenRouter 402 body, or "" when there is none."""
    try:
        return _metadata_reason(json.loads(err.read() or b"{}"))
    except Exception:
        return ""


def reply_has_choices(data) -> bool:
    """True when a decoded reply is a chat completion with at least one choice.

    The one definition of "the model answered", used by the proxy and by the
    harness: only such a reply is relayed, and only such a reply is graded. The
    choice may still hold no text (`content: null`, the whole budget spent on
    reasoning); that is a completed reply, billed and graded as a wrong answer.
    """
    if not isinstance(data, dict):
        return False
    choices = data.get("choices")
    return isinstance(choices, list) and bool(choices) and isinstance(choices[0], dict)


def _reports_tokens(data: dict) -> bool:
    """True when a reply body reports tokens used: a completion ran and is billed."""
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return False
    return any(
        isinstance(n, int) and not isinstance(n, bool) and n > 0
        for n in (usage.get("prompt_tokens"), usage.get("completion_tokens"))
    )


def _body_error_code(data: dict) -> int | None:
    """The integer `error.code` of a reply body ("429" counts), or None."""
    err = data.get("error")
    code = err.get("code") if isinstance(err, dict) else None
    if isinstance(code, str) and code.isdigit() and len(code) == 3:
        code = int(code)
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def _body_refusal(data: dict) -> str | None:
    """Why a 200 body with no `choices` is not retried, or None when a retry can help.

    The text returned is written here and goes to the log. Nothing the upstream
    sent is echoed into it: an error message is free text from a third party,
    and some providers quote part of the key they were called with.
    """
    err = data.get("error")
    if not isinstance(err, dict):
        return None
    code = _body_error_code(data)
    if code == 402 and _metadata_reason(data) == OPENROUTER_402_TRANSIENT:
        return None
    if code == 403:
        # Inside a body a 403 is a moderation refusal as often as it is the key.
        return "forbidden: the provider refused the request, or the key's spend limit is reached"
    if code in PROXY_OPERATOR_STATUS:
        return (f"{PROXY_OPERATOR_STATUS[code]}. OPERATOR ACTION REQUIRED "
                "(OpenRouter key or balance)")
    named = "|".join(
        v.lower().replace("-", "_").replace(" ", "_")
        for v in (err.get("code"), err.get("type")) if isinstance(v, str)
    )
    if any(marker in named for marker in PROXY_REFUSAL_MARKERS):
        return "a content-policy or moderation refusal"
    return None


class UpstreamDeadline(TimeoutError):
    """The upstream call ran past PROXY_CALL_DEADLINE_S of wall-clock time."""


class UpstreamNoAnswer(RuntimeError):
    """The upstream replied, but with no answer, and no retry is left or allowed."""


class ReplyTooLarge(ValueError):
    """A reply body over the byte cap its caller set."""


def _post_with_deadline(req, deadline: float, max_bytes: int | None = None, *,
                        connect_s: float | None = None, cancel_box: list | None = None) -> bytes:
    """Send `req` (its method: POST for a model call, GET for an endpoints
    read) and return the body, or raise by `deadline` (time.monotonic()).

    A socket timeout alone is not a deadline: it bounds each read, and OpenRouter
    keeps a non-streamed request alive while the model reasons, so a call with a
    "420 s" timeout was measured at 917 s. Here every read gets the time left as
    its timeout, and a watchdog shuts the socket down at the deadline, which also
    ends a read blocked inside a chunk. The connection is closed either way.
    A non-2xx status raises urllib's HTTPError with the body, as urlopen did; a
    redirect is a non-2xx status and is never followed. With `max_bytes`, a
    body longer than that raises ReplyTooLarge as soon as it is known to be.
    With `connect_s`, connecting (TCP and TLS) and each send of the request time
    out after that many seconds (TimeoutError) if the deadline is not nearer.
    With `cancel_box`, the call appends a function that ends it early from
    another thread, exactly as the deadline does (UpstreamDeadline).
    """
    import http.client
    import io
    import socket
    import ssl
    from urllib.error import HTTPError
    from urllib.parse import urlsplit

    def left() -> float:
        return deadline - time.monotonic()

    if left() <= 0:
        raise UpstreamDeadline("no time left before the call deadline")
    u = urlsplit(req.full_url)
    first = left() if connect_s is None else min(left(), float(connect_s))
    if u.scheme == "https":
        conn = http.client.HTTPSConnection(u.hostname, u.port, timeout=first,
                                           context=ssl.create_default_context())
    else:
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=first)
    fired = threading.Event()
    sock_box: list = []

    def watchdog() -> None:
        fired.set()
        for s in sock_box:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    if cancel_box is not None:
        cancel_box.append(watchdog)
    timer = threading.Timer(max(0.0, left()), watchdog)
    timer.daemon = True
    timer.start()
    try:
        path = (u.path or "/") + (f"?{u.query}" if u.query else "")
        conn.connect()
        sock = conn.sock          # kept: http.client drops conn.sock on Connection: close
        # The watchdog shuts the connection down through a DUPLICATE descriptor.
        # When the reply closes the connection (Content-Length plus HTTP/1.0 or
        # "Connection: close"), getresponse() calls conn.close(), which marks
        # `sock` closed while the response still reads through it: any call on
        # `sock` then raises EBADF. shutdown() acts on the TCP connection, not
        # the descriptor, so the duplicate still ends a blocked read.
        # Not sock.dup(): SSLSocket.dup() raises NotImplementedError, and every
        # production call is HTTPS. A plain socket on a dup'd descriptor shuts
        # down the same TCP connection under the TLS layer.
        ctl = socket.socket(sock.family, sock.type, sock.proto, fileno=os.dup(sock.fileno()))
        sock_box.append(ctl)
        if fired.is_set():
            raise UpstreamDeadline("deadline reached while connecting")
        conn.request(req.get_method(), path, body=req.data, headers=dict(req.header_items()))
        sock.settimeout(max(0.001, left()))
        resp = conn.getresponse()
        if max_bytes is not None:
            declared = resp.getheader("Content-Length")
            if declared and declared.strip().isdigit() and int(declared) > max_bytes:
                raise ReplyTooLarge(f"a reply of {declared} bytes, at most {max_bytes}")
        chunks = []
        received = 0
        while True:
            if fired.is_set() or left() <= 0:
                raise UpstreamDeadline("deadline reached while reading the reply")
            try:
                sock.settimeout(max(0.001, left()))
            except OSError:
                # `sock` was marked closed by getresponse(); the read keeps the
                # timeout set before it, and the watchdog still enforces the deadline.
                pass
            chunk = resp.read1(65536)
            if not chunk:
                break
            received += len(chunk)
            if max_bytes is not None and received > max_bytes:
                raise ReplyTooLarge(f"a reply of more than {max_bytes} bytes")
            chunks.append(chunk)
        if fired.is_set():
            raise UpstreamDeadline("deadline reached while reading the reply")
        body = b"".join(chunks)
        if not 200 <= resp.status < 300:
            raise HTTPError(req.full_url, resp.status, resp.reason, resp.headers, io.BytesIO(body))
        return body
    except (TimeoutError, OSError, http.client.HTTPException) as e:
        if isinstance(e, (UpstreamDeadline, HTTPError)):
            raise
        if fired.is_set() or left() <= 0:
            raise UpstreamDeadline(f"deadline reached ({type(e).__name__})") from e
        raise
    finally:
        timer.cancel()
        conn.close()
        for s in sock_box:
            try:
                s.close()
            except OSError:
                pass


def _deadline_for(request_data) -> float:
    """This call's wall-clock deadline: a v3 entry's own (config.call_deadline_s),
    or PROXY_CALL_DEADLINE_S for every older request."""
    from fugal_subnet import config
    if isinstance(request_data, dict) and "provider" in request_data:
        return config.call_deadline_s(request_data)
    return PROXY_CALL_DEADLINE_S


def _shorter_deadline(own: float, asked) -> float:
    """The harness may ask for a SHORTER deadline than the call's own (a
    provisional entry's calls, protocol v4: `X-Fugal-Deadline`, whole
    seconds); it is never lengthened, and anything that is not a positive
    whole number of seconds is ignored."""
    if isinstance(asked, str) and asked.isdigit() and 0 < int(asked) < own:
        return float(int(asked))
    return own


def _fetch_upstream(req, model_id: str, meter_unanswered=None,
                    deadline_s: float | None = None) -> bytes:
    """POST to the upstream with the retry policy above. Returns the body of a
    reply that carries `choices`, or raises.

    PROXY_CALL_DEADLINE_S is wall-clock time for the whole call, retries included;
    `deadline_s` replaces it for a call that has its own (a v3 menu entry,
    _deadline_for).

    `meter_unanswered(body, data)` is called for a 200 body that has no answer
    but reports tokens used, before the retry is decided. The provider billed
    that completion, so it is metered like any other: every upstream completion
    is recorded once, whether or not an answer came of it.
    """
    import http.client
    from urllib.error import HTTPError
    started = time.time()
    limit = PROXY_CALL_DEADLINE_S if deadline_s is None else float(deadline_s)
    deadline = time.monotonic() + limit
    attempt = 0
    while True:
        attempt += 1
        try:
            body = _post_with_deadline(req, deadline)
        except http.client.IncompleteRead:
            # The connection closed inside the body. Over chunked encoding, which
            # is how OpenRouter sends a reply it kept alive, this is what a
            # truncated reply looks like; it never reaches the JSON check below.
            problem = "a reply that ended early"
        except UpstreamDeadline:
            logger.warning(
                "Upstream call for %s hit the %.0f s wall-clock deadline; connection closed, "
                "recorded as failed. The provider bills a non-streamed reply in full, so the "
                "call may still be charged.", model_id, limit,
            )
            raise
        except HTTPError as e:
            code = e.code
            transient = False
            if code == 402:
                reason = _402_reason(e)
                if reason == OPENROUTER_402_TRANSIENT:
                    transient = True
                elif reason == OPENROUTER_402_TOO_LARGE:
                    logger.error(
                        "Upstream 402 for %s: this one request is larger than the key's whole "
                        "OpenRouter in-flight budget (weight_exceeds_budget). OPERATOR ACTION "
                        "REQUIRED: add credits; not retried; the call is recorded as failed",
                        model_id,
                    )
                    raise
            if code in PROXY_OPERATOR_STATUS and not transient:
                logger.error(
                    "Upstream %s for %s: %s. OPERATOR ACTION REQUIRED (OpenRouter key or "
                    "balance); not retried; the call is recorded as failed",
                    code, model_id, PROXY_OPERATOR_STATUS[code],
                )
                raise
            elapsed = time.time() - started
            retryable = code in PROXY_RETRYABLE_STATUS or transient
            if retryable and attempt < PROXY_MAX_ATTEMPTS and elapsed < PROXY_RETRY_BUDGET_S:
                wait = _retry_wait(attempt, e.headers.get("Retry-After") if e.headers else None)
                logger.warning("Upstream %s%s for %s; retry %d/%d in %.1fs", code,
                               " (OpenRouter in-flight budget full)" if transient else "",
                               model_id, attempt, PROXY_MAX_ATTEMPTS - 1, wait)
                time.sleep(wait)
                continue
            if transient:
                logger.error(
                    "Upstream 402 for %s: the key's OpenRouter in-flight budget stayed full "
                    "through %d attempts; the call is recorded as failed. A low balance throttles "
                    "concurrent calls: add credits (see MINER_GUIDE, harness concurrency)",
                    model_id, attempt,
                )
            raise
        else:
            try:
                data = json.loads(body)
            except (ValueError, RecursionError):
                data = None
            if reply_has_choices(data):
                return body
            if not isinstance(data, dict):
                problem = "a 200 reply that is not a JSON object"
            else:
                if meter_unanswered is not None and _reports_tokens(data):
                    meter_unanswered(body, data)
                code = _body_error_code(data)
                problem = ("a 200 reply with no choices"
                           + (f" (error code {code})" if code is not None else ""))
                refusal = _body_refusal(data)
                if refusal:
                    logger.error("Upstream sent %s for %s: %s; not retried; the call is "
                                 "recorded as failed", problem, model_id, refusal)
                    raise UpstreamNoAnswer(f"{problem}, not retried")
        # No answer, for a reason the next try may not meet again.
        if attempt < PROXY_MAX_ATTEMPTS and time.time() - started < PROXY_RETRY_BUDGET_S:
            wait = _retry_wait(attempt, None)
            logger.warning("Upstream sent %s for %s; retry %d/%d in %.1fs",
                           problem, model_id, attempt, PROXY_MAX_ATTEMPTS - 1, wait)
            time.sleep(wait)
            continue
        logger.error("Upstream sent %s for %s on attempt %d and no retry is left; the call "
                     "is recorded as failed", problem, model_id, attempt)
        raise UpstreamNoAnswer(f"{problem} after {attempt} attempts")


class GatewayBreaker:
    """One proxy's view of the gateway (D13): open after GATEWAY_BREAKER_FAILURES attempts in
    a row with no reply, or when, before the gateway's first reply, an attempt has waited
    GATEWAY_FIRST_ANSWER_S with at least that many attempts waiting. Open, it stays open for
    its proxy's life (one epoch's calls, harness_v6.run_epoch_cells): every later call of that
    proxy goes to OpenRouter directly, and opening ends the attempts still waiting (they go to
    OpenRouter at once). Thread-safe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.failures = 0
        self.replied = False
        self.open = False
        self._waiting: dict[int, list] = {}
        self._next = 0

    def allow(self) -> bool:
        with self._lock:
            return not self.open

    def enter(self, cancel_box: list) -> int:
        with self._lock:
            self._next += 1
            self._waiting[self._next] = cancel_box
            return self._next

    def leave(self, token: int, replied: bool) -> None:
        with self._lock:
            self._waiting.pop(token, None)
            if replied:
                self.replied = True
                self.failures = 0
                return
            self.failures += 1
            trip = not self.open and self.failures >= GATEWAY_BREAKER_FAILURES
        if trip:
            self._open("%d gateway attempts in a row got no reply" % GATEWAY_BREAKER_FAILURES)

    def first_answer_check(self) -> None:
        with self._lock:
            trip = (not self.open and not self.replied
                    and len(self._waiting) >= GATEWAY_BREAKER_FAILURES)
        if trip:
            self._open("the gateway has not replied to any call in %.0f s"
                       % GATEWAY_FIRST_ANSWER_S)

    def _open(self, why: str) -> None:
        with self._lock:
            if self.open:
                return
            self.open = True
            cancels = [f for box in self._waiting.values() for f in box]
        logger.error("Gateway breaker open (%s): this proxy asks OpenRouter directly from now "
                     "on; %d waiting gateway attempts move to OpenRouter", why, len(cancels))
        for f in cancels:
            f()


def _gateway_attempt(body: bytes, model_id: str, gateway_key: str, deadline: float,
                     meter_unanswered=None, breaker: GatewayBreaker | None = None) -> bytes | None:
    """One call to the gateway (GATEWAY_BASE) by `deadline` (time.monotonic()). Returns the
    body of a reply that carries `choices`, or None when OpenRouter must be asked instead:
    any non-2xx status, a 200 with no answer, a reply that is not JSON, a transport error,
    the connect bound (GATEWAY_CONNECT_S), the deadline, or `breaker` opening. Never retried:
    the fallback is the retry. A 200 without an answer that reports tokens is metered
    (`meter_unanswered`), like every billed completion."""
    import http.client
    from urllib.error import HTTPError

    req = Request(f"{GATEWAY_BASE}/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {gateway_key}",
    }, method="POST")
    cancel_box: list = []
    token = breaker.enter(cancel_box) if breaker is not None else 0
    check = None
    if breaker is not None and not breaker.replied:
        check = threading.Timer(GATEWAY_FIRST_ANSWER_S, breaker.first_answer_check)
        check.daemon = True
        check.start()
    replied = False
    try:
        resp = _post_with_deadline(req, deadline, connect_s=GATEWAY_CONNECT_S,
                                   cancel_box=cancel_box)
        replied = True
    except HTTPError as e:
        replied = True
        logger.warning("Gateway answered %s for %s; asking OpenRouter", e.code, model_id)
        return None
    except UpstreamDeadline:
        logger.warning("Gateway did not answer %s in time (its share of the deadline, or the "
                       "gateway breaker opened); asking OpenRouter", model_id)
        return None
    except (OSError, http.client.HTTPException, ValueError) as e:
        logger.warning("Gateway call for %s failed (%s); asking OpenRouter", model_id,
                       type(e).__name__)
        return None
    finally:
        if check is not None:
            check.cancel()
        if breaker is not None:
            breaker.leave(token, replied)
    try:
        data = json.loads(resp)
    except (ValueError, RecursionError):
        data = None
    if reply_has_choices(data):
        return resp
    if isinstance(data, dict) and meter_unanswered is not None and _reports_tokens(data):
        meter_unanswered(resp, data)
    logger.warning("Gateway sent no answer for %s; asking OpenRouter", model_id)
    return None


def fetch_with_failover(body: bytes, model_id: str, *, gateway_key: str, openrouter_key: str,
                        deadline_s: float, meter_unanswered=None,
                        breaker: GatewayBreaker | None = None) -> tuple[bytes, str]:
    """Protocol v6's upstream order (D13): the gateway first, when the miner provisioned a
    gateway key and `breaker` (the proxy's) is not open, for at most GATEWAY_DEADLINE_SHARE
    of `deadline_s`; then OpenRouter, with the usual retry policy, in whatever time is left.
    Returns (reply body with `choices`, the upstream that served it), or raises like
    _fetch_upstream. Only the two fixed bases are ever called. `meter_unanswered(body, data,
    upstream)` meters a billed completion that carried no answer."""
    started = time.monotonic()
    deadline = started + float(deadline_s)
    if gateway_key and (breaker is None or breaker.allow()):
        num, den = GATEWAY_DEADLINE_SHARE
        meter_gw = (None if meter_unanswered is None
                    else (lambda b, d: meter_unanswered(b, d, UPSTREAM_GATEWAY)))
        resp = _gateway_attempt(body, model_id, gateway_key,
                                started + float(deadline_s) * num / den, meter_gw, breaker)
        if resp is not None:
            return resp, UPSTREAM_GATEWAY
    req = Request(f"{_OPENROUTER_BASE}/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {openrouter_key}",
    }, method="POST")
    meter_or = (None if meter_unanswered is None
                else (lambda b, d: meter_unanswered(b, d, UPSTREAM_OPENROUTER)))
    left = deadline - time.monotonic()
    if left <= 0:
        raise UpstreamDeadline("no time left for OpenRouter after the gateway")
    return _fetch_upstream(req, model_id, meter_unanswered=meter_or, deadline_s=left), \
        UPSTREAM_OPENROUTER


class UnpricedModel(RuntimeError):
    """Raised when a routed model has no entry in the pinned price table."""


# --- protocol v4: the endpoints listing and what a reply says it billed --------

# Wall-clock bound on one endpoints-listing read (I6, A10: no call on the epoch
# path is unbounded). A read that misses it is a failed read, which is no vote.
ENDPOINT_READ_DEADLINE_S = 20.0


def fetch_endpoints_page(model: str, *, deadline_s: float = ENDPOINT_READ_DEADLINE_S,
                         max_bytes: int | None = None) -> bytes:
    """GET OpenRouter's public endpoints listing of one model (protocol v4,
    docs/decisions/LIVE_MENU_V4.md section 7.1) through the TD's one permitted
    base URL, `_OPENROUTER_BASE`, and return the body.

    The listing is public: the request carries no key. The model id is checked
    against the listing's id shape before it is put in the path, the reply is
    capped at `max_bytes` (default: endpoint_reads.MAX_LISTING_BYTES), a
    redirect or any other non-2xx status raises, and the whole read ends by
    `deadline_s`. Costs nothing."""
    from fugal_subnet.tee import endpoint_reads as er

    if not isinstance(model, str) or len(model) > er.MAX_MODEL_LEN or not er.MODEL_RE.fullmatch(model):
        raise ValueError(f"model {model!r:.80} is not <lab>/<name>")
    req = Request(f"{_OPENROUTER_BASE}/models/{model}/endpoints",
                  headers={"Accept": "application/json"}, method="GET")
    return _post_with_deadline(req, time.monotonic() + float(deadline_s),
                               max_bytes=er.MAX_LISTING_BYTES if max_bytes is None else max_bytes)


NANO = 10**9


class _JsonNumber(str):
    """The text of a JSON number, kept apart from a JSON string."""


_COST_RE = re.compile(r"(0|[1-9][0-9]{0,8})(?:\.([0-9]{1,30}))?(?:[eE]([-+]?[0-9]{1,2}))?")


def billed_nanodollars(resp_body: bytes) -> int | None:
    """`usage.cost` of a reply, the provider's billed dollars, in integer
    nanodollars rounded half up; None when the reply reports none or reports
    something that is not a bounded non-negative number.

    Read from the reply's own text with no float in between: the body is
    parsed again with every JSON number left as its text, and the cost's text
    is converted with integer arithmetic (a plain or exponent decimal, as a
    JSON serialiser writes small numbers)."""
    from fugal_subnet.tee.proof import MAX_PROVIDER_COST_NANO

    try:
        doc = json.loads(resp_body, parse_float=_JsonNumber, parse_int=_JsonNumber,
                         parse_constant=str)
    except (ValueError, RecursionError, TypeError):
        return None
    usage = doc.get("usage") if isinstance(doc, dict) else None
    text = usage.get("cost") if isinstance(usage, dict) else None
    if not isinstance(text, _JsonNumber) or len(text) > 48:
        return None
    m = _COST_RE.fullmatch(text)
    if m is None:
        return None
    whole, frac, exp = m.group(1), m.group(2) or "", int(m.group(3) or 0)
    from fractions import Fraction
    value = Fraction(int(whole + frac), 10 ** len(frac)) * (Fraction(10) ** exp) * NANO
    nano = int((2 * value + 1) // 2)
    return nano if 0 <= nano <= MAX_PROVIDER_COST_NANO else None


def served_by_of(resp_data) -> str:
    """The provider a reply names (`provider`), when it is a name a proof may
    carry (proof.served_by_ok); "" otherwise."""
    from fugal_subnet.tee.proof import served_by_ok

    name = resp_data.get("provider") if isinstance(resp_data, dict) else None
    return name if served_by_ok(name) else ""


class _ProxyServer(ThreadingHTTPServer):
    """The proxy's listener, with an accept queue sized for the harness.

    socketserver's default backlog is 5. The harness opens HARNESS_CONCURRENCY
    (24) connections in the same instant at the start of an epoch, and one that
    does not fit is reset before the proxy has seen it: a failed call, scored as
    a wrong answer, for a question whose model was never asked. 128 holds
    several such bursts and is within the kernel's cap (net.core.somaxconn) on
    every distribution.
    Threaded: a single-threaded server would serialise the calls again behind
    its accept loop.
    """

    request_queue_size = 128


@dataclass
class APICallRecord:
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float           # priced from the pinned table — the consensus figure
    timestamp: float
    response_hash: str
    provider_cost_usd: float = 0.0  # what the provider itself reported, if any
    # Which question this call belonged to, from the X-Fugal-Request header the
    # harness sends. The harness attributes cost by this, not by list position:
    # with several calls in flight the records interleave, and "the records
    # appended since I started" would bill one question for another's tokens.
    request_id: str = ""
    # Protocol v4 (LIVE_MENU_V4.md, section 12), carried into a v4 proof's
    # results and read by nothing before v4: the provider's billed cost exactly
    # (`billed_nanodollars`, None when the reply reported none) and the
    # provider that served the reply (`served_by_of`, "" when unnamed).
    billed_nano: int | None = None
    served_by: str = ""
    # Protocol v6 (D13): which fixed upstream answered (UPSTREAM_GATEWAY or
    # UPSTREAM_OPENROUTER); "" for every call of an earlier protocol.
    upstream: str = ""


@dataclass
class MeteringProxy:
    """Records API calls for attestation. In real TEE mode, this runs
    inside the confidential VM so its records are hardware-attested.

    Cost is priced from the pinned table (`data/models.json`), not from
    whatever the provider happened to bill. That split is deliberate:

    - The **pinned table** is the consensus denominator. Every validator must
      reach the same cost for the same proof, and provider prices move without
      warning, so two miners benchmarking hours apart would otherwise be scored
      against different denominators.
    - The **provider's own figure** is recorded alongside it, attested, so a
      drift between the table and reality is detectable rather than silent.
    """

    port: int = 8199
    api_key: str = ""
    records: list[APICallRecord] = field(default_factory=list)
    prices: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Protocol v6 (D13): when set, every call goes gateway-first with OpenRouter as the
    # fallback (fetch_with_failover); the gateway is skipped when no gateway key was
    # provisioned. Off for every earlier protocol.
    failover: bool = False
    gateway_key: str = field(default="", repr=False)
    # Protocol v6: this proxy's gateway breaker (GatewayBreaker); a fresh proxy starts closed.
    gateway_breaker: GatewayBreaker = field(default_factory=GatewayBreaker, repr=False)
    _server: HTTPServer | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _thread: Thread | None = field(default=None, repr=False)

    def price_call(self, model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
        """Cost of one call under the pinned price table.

        An unpriced model is a hard error, never a default. A silent fallback
        rate is what let every model cost the same and made routing to a cheap
        model indistinguishable from routing to a frontier one.
        """
        if model_id not in self.prices:
            raise UnpricedModel(
                f"Model {model_id!r} is not in the pinned price table "
                f"({len(self.prices)} models). Routing to an unpriced model "
                "cannot be costed, so it cannot be scored."
            )
        p_in, p_out = self.prices[model_id]
        return prompt_tokens * p_in + completion_tokens * p_out

    def start(self) -> None:
        if not self.api_key:
            self.api_key = os.environ.get("OPENROUTER_API_KEY", "")
        if not self.prices:
            from fugal_subnet.api import load_prices
            self.prices = load_prices()
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                request_data = json.loads(body)
                # The price-table key: the v3 menu ENTRY (`model@effort`) the
                # harness names, else the request's model id (v1, v2).
                model_id = (self.headers.get("X-Fugal-Entry", "")
                            or request_data.get("model", "unknown"))
                request_id = self.headers.get("X-Fugal-Request", "")
                deadline_s = _shorter_deadline(
                    V6_CALL_DEADLINE_S if proxy.failover else _deadline_for(request_data),
                    self.headers.get("X-Fugal-Deadline", ""))

                upstream_url = f"{_OPENROUTER_BASE}/chat/completions"
                req = Request(
                    upstream_url,
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {proxy.api_key}",
                    },
                    method="POST",
                )

                def meter(resp_body: bytes, resp_data: dict, upstream: str = "") -> None:
                    """Record one upstream completion under this request's id."""
                    usage = resp_data.get("usage", {})
                    prompt_tokens = usage.get("prompt_tokens", 0)
                    completion_tokens = usage.get("completion_tokens", 0)

                    cost = proxy.price_call(model_id, prompt_tokens, completion_tokens)
                    resp_hash = hashlib.sha256(resp_body).hexdigest()
                    _log_cap_overrun(model_id, completion_tokens)

                    provider_cost = 0.0
                    try:
                        provider_cost = float(usage.get("cost") or 0.0)
                    except (TypeError, ValueError):
                        provider_cost = 0.0

                    with proxy._lock:
                        proxy.records.append(APICallRecord(
                            model_id=model_id,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            cost_usd=cost,
                            timestamp=time.time(),
                            response_hash=resp_hash,
                            provider_cost_usd=provider_cost,
                            request_id=request_id,
                            billed_nano=billed_nanodollars(resp_body),
                            served_by=served_by_of(resp_data),
                            upstream=upstream,
                        ))

                try:
                    # Only a reply with `choices` comes back from here. A 200
                    # that carried none was retried, and metered on the way if
                    # it reported tokens; a call left without an answer raises.
                    if proxy.failover:
                        resp_body, upstream = fetch_with_failover(
                            body, model_id, gateway_key=proxy.gateway_key,
                            openrouter_key=proxy.api_key, deadline_s=deadline_s,
                            meter_unanswered=meter, breaker=proxy.gateway_breaker)
                        meter(resp_body, json.loads(resp_body), upstream)
                    else:
                        resp_body = _fetch_upstream(req, model_id, meter_unanswered=meter,
                                                    deadline_s=deadline_s)
                        meter(resp_body, json.loads(resp_body))

                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(resp_body)

                except Exception:
                    logger.exception("Proxy upstream error")
                    self.send_response(502)
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "upstream request failed"}).encode())

            def log_message(self, format, *args):
                logger.debug(format, *args)

        # Fall back to an ephemeral port if the configured one is taken.
        # The port is a private detail between this proxy and the harness that
        # calls it — nothing on the wire and nothing in consensus depends on
        # its value — but it is a single fixed constant, so two miners sharing
        # a host collide on it and the second one dies with EADDRINUSE at the
        # start of every epoch, forever, benchmarking nothing. Binding 0 and
        # recording what the kernel gave us costs nothing and removes a whole
        # class of "my second miner earns zero" reports.
        # Threaded, with an accept queue for the harness's opening burst
        # (config.HARNESS_CONCURRENCY calls in flight): see _ProxyServer.
        try:
            self._server = _ProxyServer(("127.0.0.1", self.port), Handler)
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
            self._server = _ProxyServer(("127.0.0.1", 0), Handler)
            actual = self._server.server_address[1]
            logger.warning(
                "MeteringProxy port %d is in use (another miner on this host?); "
                "using ephemeral port %d instead", self.port, actual,
            )
            self.port = actual
        # port=0 asks the OS for an ephemeral port; report the one actually bound.
        self.port = self._server.server_address[1]
        self._thread = Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        logger.info("MeteringProxy started on port %d", self.port)

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server = None
        if self._thread:
            self._thread.join(timeout=5)
            self._thread = None

    # math.fsum, not sum: with several calls in flight the records complete in
    # a different order every run, and a left-to-right float sum rounds
    # differently with the order. fsum returns the correctly rounded total
    # whatever the order, so the attested figures do not depend on scheduling.
    @property
    def total_cost(self) -> float:
        return math.fsum(r.cost_usd for r in self.records)

    @property
    def provider_total_cost(self) -> float:
        """What the provider itself reported, where it reported anything."""
        return math.fsum(r.provider_cost_usd for r in self.records)

    @property
    def per_model_costs(self) -> dict[str, float]:
        by_model: dict[str, list[float]] = {}
        for r in self.records:
            by_model.setdefault(r.model_id, []).append(r.cost_usd)
        return {m: math.fsum(v) for m, v in sorted(by_model.items())}

    def clear(self) -> None:
        self.records.clear()


@dataclass
class TEERuntime:
    """Manages the TEE execution environment for a benchmark run."""

    mock: bool = True
    proxy: MeteringProxy | None = None

    def setup(self, api_key: str = "", proxy_port: int = 8199,
              prices: dict | None = None, *, failover: bool = False,
              gateway_key: str = "") -> MeteringProxy:
        """`failover` (protocol v6 only): gateway first, OpenRouter on any non-2xx or
        timeout (fetch_with_failover), the gateway under `gateway_key`."""
        self.proxy = MeteringProxy(port=proxy_port, api_key=api_key, failover=failover,
                                   gateway_key=gateway_key)
        if prices:
            # The epoch's protocol table (routing_protocol.price_table(version)), so a v2 call is
            # priced on v2 rates; with none, the proxy loads the v1 table as before.
            self.proxy.prices = dict(prices)
        self.proxy.start()
        return self.proxy

    def teardown(self) -> None:
        if self.proxy:
            self.proxy.stop()

    def generate_attestation(self, report_data: bytes) -> bytes:
        """Generate a TDX attestation quote binding report_data.

        In mock mode, returns a synthetic quote with the report_data
        embedded at the correct offset. In live mode, calls the TDX
        quote generator.
        """
        if self.mock:
            return _mock_quote(report_data)
        return _real_quote(report_data)


def _mock_quote(report_data: bytes) -> bytes:
    """Build a synthetic TDX quote for testing (no real hardware)."""
    import struct

    padded = report_data[:64].ljust(64, b"\x00")

    header = struct.pack("<H", 4)  # version
    header += struct.pack("<H", 0)  # att_key_type
    header += struct.pack("<I", 0x00000081)  # tee_type = TDX
    header += b"\x00" * 20  # reserved
    header += b"\x00" * 20  # user_data in header

    body = b"\x00" * 520  # fields before report_data
    body += padded  # report_data at offset 568

    # Pad to a realistic quote size
    signature_area = b"\x00" * 368

    return header + body + signature_area


_CONFIGFS_TSM = "/sys/kernel/config/tsm/report"


def _quote_via_configfs(report_data: bytes) -> bytes | None:
    """Ask the kernel for a TDX quote through configfs-tsm.

    This is the standard interface on Linux 6.7+ and is what GCP c3 and Azure
    DCesv5 confidential guests actually expose. Create a report directory,
    write the 64-byte report_data to `inblob`, read the quote from `outblob`.

    Returns None if the interface is not present, so the caller can fall back.
    Requires write access to configfs — run the miner as root, or grant it.
    """
    import os
    import uuid
    from pathlib import Path

    base = Path(_CONFIGFS_TSM)
    if not base.is_dir():
        return None

    report_dir = base / f"fugal-{uuid.uuid4().hex[:12]}"
    try:
        report_dir.mkdir()
    except OSError as e:
        raise RuntimeError(
            f"configfs-tsm is present at {base} but a report could not be "
            f"created ({e}). This usually means insufficient privilege — the "
            "quote generator needs write access to configfs."
        ) from e

    try:
        (report_dir / "inblob").write_bytes(report_data)
        quote = (report_dir / "outblob").read_bytes()
    except OSError as e:
        raise RuntimeError(f"configfs-tsm quote generation failed: {e}") from e
    finally:
        try:
            os.rmdir(report_dir)
        except OSError:
            logger.warning("Could not clean up %s", report_dir)

    if not quote:
        raise RuntimeError(
            "configfs-tsm returned an empty quote — the guest reports a TSM "
            "provider but produced nothing."
        )
    return quote


def _real_quote(report_data: bytes) -> bytes:
    """Generate a real TDX quote.

    Three paths, tried in order, and the order is load-bearing:

    0. **The dstack guest agent**, when its socket is present. Under a measured
       dstack image this is the only source that yields a usable proof: it
       returns the whole envelope — quote, event log, and on GCP a TPM quote —
       and RTMR3 on a measured image is a chain including per-deploy values, so
       without the log there is nothing to replay and an approved entry naming
       a compose hash cannot be checked. Falling through to configfs here would
       produce a bare quote and a rejection that reads as "unapproved image"
       rather than "wrong API".
    1. **configfs-tsm** (`/sys/kernel/config/tsm/report`) — the kernel's own
       interface on Linux 6.7+, and what the confidential guests on GCP and
       Azure actually provide. No vendor package required.
    2. A vendor quote-generator binary, if one happens to be installed.

    NOTE: this path cannot be exercised without TDX silicon, so it is verified
    by `scripts/tdx_measurement.py --verify` on a real confidential VM rather
    than by any test in this repo. See docs/TDX_VALIDATION.md.
    """
    import subprocess
    import tempfile
    from pathlib import Path

    padded = report_data[:64].ljust(64, b"\x00")

    from fugal_subnet.tee import dstack_client

    if dstack_client.available():
        # No try/except: under dstack this is the correct source and a failure
        # here must stop the miner, not quietly downgrade it to a proof shape
        # that every validator rejects.
        blob = dstack_client.attest(padded)
        logger.info("attestation obtained from the dstack guest agent (%d bytes)",
                    len(blob))
        return blob

    quote = _quote_via_configfs(padded)
    if quote is not None:
        logger.info("TDX quote obtained via configfs-tsm (%d bytes)", len(quote))
        return quote

    generator = "/usr/bin/tdx-quote-generator"
    if not Path(generator).exists():
        raise RuntimeError(
            f"No TDX quote source. Neither {_CONFIGFS_TSM} (the kernel's "
            f"configfs-tsm interface, Linux 6.7+) nor {generator} is present.\n"
            "This requires an Intel TDX guest — see docs/TDX_VALIDATION.md. "
            "Check with: ls /dev/tdx_guest"
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "quote.bin"
        result = subprocess.run(
            [generator, "--report-data", padded.hex(), "--hex", "--output", str(out)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"tdx-quote-generator failed (exit {result.returncode}):\n{result.stderr}"
            )
        return out.read_bytes()
