"""Protocol v6 upstream order inside the MeteringProxy (design D13): the gateway first, then
OpenRouter on any non-2xx, a reply with no answer, or a timeout; both bases fixed in the
image; every completion metered. Fake upstreams on loopback, no provider is called."""
import ast
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

from fugal_subnet.tee import runtime

REPO = Path(__file__).resolve().parent.parent


def reply(text="ok", pt=11, ct=7):
    return {"choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct}}


class Upstream:
    """A loopback chat-completions server that answers from a script and records calls."""

    def __init__(self, behaviour):
        self.behaviour = behaviour   # callable(n) -> (status, body dict | bytes, delay_s)
        self.calls = []
        up = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = len(up.calls)
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                up.calls.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                 "headers": dict(self.headers), "body": body})
                status, out, delay = up.behaviour(n)
                if delay:
                    time.sleep(delay)
                data = out if isinstance(out, bytes) else json.dumps(out).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:
                    pass

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def upstreams(monkeypatch):
    made = []

    def make(gw, orr):
        g, o = Upstream(gw), Upstream(orr)
        made.extend([g, o])
        monkeypatch.setattr(runtime, "GATEWAY_BASE", g.base)
        monkeypatch.setattr(runtime, "_OPENROUTER_BASE", o.base)
        monkeypatch.setattr(runtime, "_retry_wait", lambda attempt, ra: 0.0)
        return g, o

    yield make
    for u in made:
        u.close()


def ok(n):
    return 200, reply("from-upstream"), 0


def fetch(**kw):
    metered = []
    body, up = runtime.fetch_with_failover(
        b'{"model": "a/b", "messages": []}', "a/b@high",
        gateway_key=kw.get("gateway_key", "gw-key"), openrouter_key="or-key",
        deadline_s=kw.get("deadline_s", 10.0),
        meter_unanswered=lambda b, d, u: metered.append(u))
    return json.loads(body), up, metered


def test_gateway_answers_first(upstreams):
    g, o = upstreams(ok, ok)
    data, up, _ = fetch()
    assert up == runtime.UPSTREAM_GATEWAY and data["choices"]
    assert len(g.calls) == 1 and not o.calls
    assert g.calls[0]["path"] == "/v1/chat/completions"
    assert g.calls[0]["auth"] == "Bearer gw-key"


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 429, 500, 502, 503])
def test_any_gateway_non_2xx_goes_to_openrouter(upstreams, status):
    g, o = upstreams(lambda n: (status, {"error": {"code": status}}, 0), ok)
    data, up, _ = fetch()
    assert up == runtime.UPSTREAM_OPENROUTER
    assert len(g.calls) == 1, "the gateway is not retried: OpenRouter is the retry"
    assert len(o.calls) == 1 and o.calls[0]["auth"] == "Bearer or-key"


def test_gateway_redirect_is_not_followed(upstreams):
    g, o = upstreams(lambda n: (307, {}, 0), ok)
    _, up, _ = fetch()
    assert up == runtime.UPSTREAM_OPENROUTER


def test_gateway_timeout_goes_to_openrouter_within_one_deadline(upstreams):
    g, o = upstreams(lambda n: (200, reply(), 3.0), ok)
    started = time.monotonic()
    _, up, _ = fetch(deadline_s=2.0)
    assert up == runtime.UPSTREAM_OPENROUTER
    assert time.monotonic() - started < 2.5


def test_gateway_reply_without_answer_goes_to_openrouter_and_is_metered(upstreams):
    billed = {"error": {"code": 502}, "usage": {"prompt_tokens": 5, "completion_tokens": 3}}
    g, o = upstreams(lambda n: (200, billed, 0), ok)
    _, up, metered = fetch()
    assert up == runtime.UPSTREAM_OPENROUTER
    assert metered == [runtime.UPSTREAM_GATEWAY]


def test_gateway_garbage_goes_to_openrouter(upstreams):
    g, o = upstreams(lambda n: (200, b"<html>", 0), ok)
    _, up, _ = fetch()
    assert up == runtime.UPSTREAM_OPENROUTER


def test_no_gateway_key_skips_the_gateway(upstreams):
    g, o = upstreams(ok, ok)
    _, up, _ = fetch(gateway_key="")
    assert up == runtime.UPSTREAM_OPENROUTER and not g.calls


def test_openrouter_keeps_its_retry_policy_after_the_gateway(upstreams):
    g, o = upstreams(lambda n: (402, {}, 0),
                     lambda n: (429, {}, 0) if n == 0 else (200, reply(), 0))
    _, up, _ = fetch()
    assert up == runtime.UPSTREAM_OPENROUTER and len(o.calls) == 2


def test_both_failing_raises(upstreams):
    from urllib.error import HTTPError
    g, o = upstreams(lambda n: (500, {}, 0), lambda n: (401, {}, 0))
    with pytest.raises(HTTPError):
        fetch()


def test_the_body_is_forwarded_unchanged_with_no_extra_header(upstreams):
    g, o = upstreams(ok, ok)
    body = b'{"model": "a/b", "messages": [{"role": "user", "content": "hi"}]}'
    runtime.fetch_with_failover(body, "a/b@high", gateway_key="k", openrouter_key="o",
                                deadline_s=5)
    call = g.calls[0]
    assert call["body"] == body
    assert not [h for h in call["headers"] if h.lower().startswith("x-fugal")]


# --- connect bound and breaker ---------------------------------------------------------

def test_gateway_connect_is_bounded_separately(monkeypatch):
    import http.client
    seen = []

    class Conn:
        def __init__(self, host, port, timeout=None, **kw):
            seen.append(timeout)
            raise TimeoutError("connect")
    monkeypatch.setattr(http.client, "HTTPConnection", Conn)
    req = Request("http://127.0.0.1:9/v1/chat/completions", data=b"{}", method="POST")
    with pytest.raises(TimeoutError):
        runtime._post_with_deadline(req, time.monotonic() + 900, connect_s=runtime.GATEWAY_CONNECT_S)
    assert seen and seen[0] == runtime.GATEWAY_CONNECT_S
    assert 10 <= runtime.GATEWAY_CONNECT_S <= 60


def _fetch_b(breaker, deadline_s=10.0):
    body, up = runtime.fetch_with_failover(
        b'{"model": "a/b", "messages": []}', "a/b@high", gateway_key="gw-key",
        openrouter_key="or-key", deadline_s=deadline_s, breaker=breaker)
    return up


def test_breaker_opens_after_consecutive_silent_gateway_attempts(upstreams):
    g, o = upstreams(lambda n: (200, reply(), 3.0), ok)
    br = runtime.GatewayBreaker()
    n = runtime.GATEWAY_BREAKER_FAILURES
    for _ in range(n):
        assert _fetch_b(br, deadline_s=1.0) == runtime.UPSTREAM_OPENROUTER
    assert br.open and len(g.calls) == n
    started = time.monotonic()
    assert _fetch_b(br) == runtime.UPSTREAM_OPENROUTER
    assert len(g.calls) == n and time.monotonic() - started < 1.0


def test_breaker_counts_only_attempts_with_no_reply(upstreams):
    g, o = upstreams(lambda n: (402, {}, 0) if n % 2 else (200, reply(), 3.0), ok)
    br = runtime.GatewayBreaker()
    for _ in range(3 * runtime.GATEWAY_BREAKER_FAILURES):
        assert _fetch_b(br, deadline_s=1.0) == runtime.UPSTREAM_OPENROUTER
    assert not br.open and br.replied
    assert len(g.calls) == 3 * runtime.GATEWAY_BREAKER_FAILURES


def test_gateway_that_never_replies_moves_waiting_calls_to_openrouter(upstreams, monkeypatch):
    monkeypatch.setattr(runtime, "GATEWAY_FIRST_ANSWER_S", 0.5)
    g, o = upstreams(lambda n: (200, reply(), 8.0), ok)
    br = runtime.GatewayBreaker()
    n = runtime.GATEWAY_BREAKER_FAILURES + 1
    ups = []
    started = time.monotonic()
    threads = [threading.Thread(target=lambda: ups.append(_fetch_b(br, deadline_s=60.0)))
               for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert ups == [runtime.UPSTREAM_OPENROUTER] * n
    assert br.open and time.monotonic() - started < 4.0


def test_first_answer_rule_is_off_once_the_gateway_replied(upstreams, monkeypatch):
    monkeypatch.setattr(runtime, "GATEWAY_FIRST_ANSWER_S", 0.3)
    g, o = upstreams(lambda n: (200, reply(), 0 if n == 0 else 1.0), ok)
    br = runtime.GatewayBreaker()
    assert _fetch_b(br) == runtime.UPSTREAM_GATEWAY and br.replied
    ups = []
    threads = [threading.Thread(target=lambda: ups.append(_fetch_b(br)))
               for _ in range(runtime.GATEWAY_BREAKER_FAILURES)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert ups == [runtime.UPSTREAM_GATEWAY] * runtime.GATEWAY_BREAKER_FAILURES
    assert not br.open and not o.calls


def test_proxy_meters_openrouter_calls_after_the_breaker_opens(upstreams):
    g, o = upstreams(ok, ok)
    proxy = _proxy(True)
    proxy.gateway_breaker._open("test")
    try:
        status, data = _post(proxy)
        assert status == 200 and data["choices"] and not g.calls
        assert [r.upstream for r in proxy.records] == [runtime.UPSTREAM_OPENROUTER]
        assert proxy.records[0].prompt_tokens == 11
    finally:
        proxy.stop()


# --- the proxy end to end ---------------------------------------------------------------

def _proxy(failover, gateway_key="gw-key"):
    proxy = runtime.MeteringProxy(port=0, api_key="or-key", prices={"a/b@high": (1e-6, 2e-6)},
                                  failover=failover, gateway_key=gateway_key)
    proxy.start()
    return proxy


def _post(proxy, body=None):
    body = body or {"model": "a/b", "messages": [{"role": "user", "content": "hi"}]}
    req = Request(f"http://127.0.0.1:{proxy.port}/chat/completions",
                  data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json", "X-Fugal-Request": "r1",
                           "X-Fugal-Entry": "a/b@high"}, method="POST")
    try:
        with urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        return getattr(e, "code", None), None


def test_proxy_failover_records_the_upstream(upstreams):
    g, o = upstreams(lambda n: (402, {}, 0), ok)
    proxy = _proxy(True)
    try:
        status, data = _post(proxy)
        assert status == 200 and data["choices"]
        assert [r.upstream for r in proxy.records] == [runtime.UPSTREAM_OPENROUTER]
        assert proxy.records[0].request_id == "r1"
        assert proxy.records[0].prompt_tokens == 11
    finally:
        proxy.stop()


def test_proxy_without_failover_never_calls_the_gateway(upstreams):
    g, o = upstreams(ok, ok)
    proxy = _proxy(False)
    try:
        status, _ = _post(proxy)
        assert status == 200 and not g.calls and len(o.calls) == 1
        assert proxy.records[0].upstream == ""
    finally:
        proxy.stop()


def test_proxy_failover_reaches_only_the_two_fixed_bases(upstreams):
    """Whatever the request body names, the proxy calls only GATEWAY_BASE and
    _OPENROUTER_BASE."""
    g, o = upstreams(lambda n: (500, {}, 0), ok)
    other = Upstream(ok)
    try:
        proxy = _proxy(True)
        try:
            _post(proxy, {"model": "a/b", "messages": [], "base_url": other.base,
                          "url": other.base, "api_base": other.base})
        finally:
            proxy.stop()
        assert not other.calls
        assert len(g.calls) == 1 and len(o.calls) == 1
    finally:
        other.close()


def test_gateway_base_is_a_fixed_https_literal_with_no_override():
    """The gateway base is a module literal: no environment read, no provisioning field."""
    src = (REPO / "fugal_subnet" / "tee" / "runtime.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assigns = [n for n in tree.body if isinstance(n, ast.Assign)
               and any(getattr(t, "id", "") == "GATEWAY_BASE" for t in n.targets)]
    assert len(assigns) == 1
    value = assigns[0].value
    assert isinstance(value, ast.Constant) and value.value.startswith("https://")
    # the sealed gateway's direct endpoint, not the compatibility path through the web host
    assert value.value == "https://api.fugalai.com/v1"
    assert "FUGAL_GATEWAY" not in src
    from fugal_subnet.tee.provision import ALLOWED_FIELDS
    assert not {f for f in ALLOWED_FIELDS if "base" in f or "upstream" in f or "url" in f}
