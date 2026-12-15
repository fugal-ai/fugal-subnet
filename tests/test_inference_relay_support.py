"""Shared fixtures for the inference relay's tests. No tests of its own.

A `world` is a relay in mock-attestation mode, a local server standing in for
every upstream, and a client. Everything binds 127.0.0.1 on a port the system
picks. The stand-in upstream is reached the way a real one is: the relay
builds `https://<host from the shipped list>/...`, a resolver made for the
test answers that name with the local server's address, and the relay
verifies the server's certificate for that host name against an authority
made for the test. So the URL building, the host name check and the TLS
verification under test are the production ones.

No torch, no chain, no network.
"""
from __future__ import annotations

import asyncio
import datetime
import http.client
import importlib.util
import json
import pathlib
import socket
import ssl
import threading

from aiohttp import web
from aiohttp.abc import AbstractResolver

ROOT = pathlib.Path(__file__).resolve().parents[1]

# The well-known development address (//Alice) and its public key.
ALICE = "5GrwvaEF5zXb26Fz9rcQpDWS57CtERHpNehXCPcNoHGKutQY"
ALICE_PUBKEY = "d43593c715fdd31c61141abd04a99fd6822c8558854ccde39a5684e7a56da27d"

NODE_SECRET = "5ec2e7" + "ab" * 29
# The gateway's billing epoch every test request names (x-fugal-epoch).
EPOCH = "27050"
PROVIDER_KEYS = {
    "anthropic": ["sk-ant-TESTKEY-anthropic-one", "sk-ant-TESTKEY-anthropic-two"],
    "openai": ["sk-TESTKEY-openai-one"],
    "google": ["AIzaTESTKEY-google-one"],
}


def stand_in_hosts() -> list[str]:
    """Every name the stand-in upstream answers for: each fixed host, and
    every host a Vertex template can make with its token host."""
    from fugal_subnet.inference.relay import upstreams

    names = set()
    for u in upstreams.load().values():
        if u.template is None:
            names.add(u.host)
        else:
            names.update(u.template.all_hosts())
            names.add(u.token_host)
    return sorted(names)


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_under_test",
                                                  ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Loop:
    """An event loop on its own thread, so a test can drive servers with
    ordinary blocking calls."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self._thread.start()

    def run(self, coro, timeout: float = 30):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(10)
        self.loop.close()


class Authority:
    """A certificate authority that exists for one test."""

    def __init__(self) -> None:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID

        self._key = ec.generate_private_key(ec.SECP256R1())
        self._name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "relay test authority")])
        now = datetime.datetime.now(datetime.timezone.utc)
        self._cert = (
            x509.CertificateBuilder()
            .subject_name(self._name).issuer_name(self._name)
            .public_key(self._key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=2))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .sign(self._key, hashes.SHA256())
        )

    def server_context(self, *hostnames: str) -> ssl.SSLContext:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID

        from fugal_subnet.inference.relay.identity import _load_cert_chain_from_memory

        key = ec.generate_private_key(ec.SECP256R1())
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, hostnames[0])]))
            .issuer_name(self._name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=2))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(h) for h in hostnames]),
                           critical=False)
            .sign(self._key, hashes.SHA256())
        )
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        _load_cert_chain_from_memory(
            ctx, cert.public_bytes(serialization.Encoding.PEM),
            key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                              serialization.NoEncryption()))
        return ctx

    def client_context(self) -> ssl.SSLContext:
        from cryptography.hazmat.primitives import serialization

        return ssl.create_default_context(
            cadata=self._cert.public_bytes(serialization.Encoding.PEM).decode())


class MapResolver(AbstractResolver):
    """Answers every name with the local stand-in's address, and remembers
    which names the relay asked for."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.asked: list[str] = []

    async def resolve(self, host, port=0, family=socket.AF_INET):
        self.asked.append(host)
        return [{"hostname": host, "host": "127.0.0.1", "port": self.port,
                 "family": socket.AF_INET, "proto": 0, "flags": socket.AI_NUMERICHOST}]

    async def close(self) -> None:
        return None


class FakeUpstream:
    """The stand-in for every upstream: records each call it receives and
    answers with `respond` (an async function of the request and its body)."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.respond = self.json_reply
        self.port = 0
        self._runner = None

    async def start(self, ssl_context: ssl.SSLContext) -> None:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_route("*", "/{tail:.*}", self._handle)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0, ssl_context=ssl_context)
        await site.start()
        self.port = self._runner.addresses[0][1]

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    async def _handle(self, request: web.Request):
        body = await request.read()
        self.calls.append({
            "method": request.method,
            "target": request.raw_path,
            "headers": [(k.lower(), v) for k, v in request.headers.items()],
            "body": body,
        })
        return await self.respond(request, body)

    @staticmethod
    async def json_reply(request: web.Request, body: bytes):
        model = json.loads(body).get("model", "echo")
        return web.json_response({
            "id": "msg_1", "model": model, "content": [{"type": "text", "text": "hello"}],
            "usage": {"input_tokens": 11, "output_tokens": 7},
            # what OpenRouter returns when asked (x-openrouter-metadata): served
            # with its own capacity, not the account's own provider key
            "openrouter_metadata": {"is_byok": False},
        }, headers={"request-id": "req_upstream_1", "set-cookie": "session=UPSTREAMCOOKIE",
                    "x-internal-thing": "UPSTREAMINTERNAL"})

    def headers_of(self, index: int = -1) -> dict[str, str]:
        return dict(self.calls[index]["headers"])


class World:
    def __init__(self, **relay_args) -> None:
        from fugal_subnet.inference.relay.server import Relay

        self.loop = Loop()
        self.authority = Authority()
        self.upstream = FakeUpstream()
        self.hosts = stand_in_hosts()
        self.loop.run(self.upstream.start(self.authority.server_context(*self.hosts)))
        self.resolver = MapResolver(self.upstream.port)
        relay_args.setdefault("upstream_ssl", self.authority.client_context())
        if relay_args["upstream_ssl"] == "system":
            relay_args["upstream_ssl"] = None
        self.relay = Relay(mock=True, resolver=self.resolver, **relay_args)
        self.loop.run(self.relay.start(host="127.0.0.1", port=0, provision_port=0))
        self.relay_url = f"https://127.0.0.1:{self.relay.relay_port}"
        self.provision_url = f"http://127.0.0.1:{self.relay.provision_port}"
        self.record: dict | None = None

    def close(self) -> None:
        self.loop.run(self.relay.stop())
        self.loop.run(self.upstream.stop())
        self.loop.close()

    # --- the operator ---------------------------------------------------------

    def payload(self, **changes) -> dict:
        return {"hotkey_ss58": ALICE, "node_secret": NODE_SECRET,
                "provider_keys": {p: list(k) for p, k in PROVIDER_KEYS.items()}, **changes}

    def provision(self, payload: dict | None = None) -> dict:
        script = load_script("inference_provision")
        self.record = script.provision(self.provision_url, self.relay_url,
                                       payload or self.payload(), mock=True, timeout=10)
        return self.record

    def slot(self, provider: str, index: int = 0) -> str:
        from fugal_subnet.inference.relay.contract import slot_id

        return slot_id(bytes.fromhex(NODE_SECRET), PROVIDER_KEYS[provider][index])

    # --- the gateway ------------------------------------------------------------

    def gateway_headers(self, provider: str = "anthropic", model: str = "claude-test-1",
                        slot: int = 0, **extra) -> dict:
        return {"x-fugal-node-key": NODE_SECRET, "x-fugal-provider": provider,
                "x-fugal-slot": self.slot(provider, slot), "x-fugal-upstream-model": model,
                "x-fugal-request-id": "01JTESTREQUESTID0000000000", "x-fugal-epoch": EPOCH,
                "content-type": "application/json", **extra}

    def connect(self, timeout: float = 10) -> http.client.HTTPSConnection:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return http.client.HTTPSConnection("127.0.0.1", self.relay.relay_port, context=ctx,
                                           timeout=timeout)

    def call(self, target: str = "/v1/messages", *, headers: dict | None = None,
             body: bytes | dict | None = None, method: str = "POST"):
        """(status, {header: value}, body) of one request to the relay port."""
        if headers is None:
            headers = self.gateway_headers()
        if body is None:
            body = {"model": dict(headers).get("x-fugal-upstream-model", "claude-test-1"),
                    "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        conn = self.connect()
        try:
            pairs = list(headers.items()) if isinstance(headers, dict) else list(headers)
            conn.putrequest(method, target, skip_accept_encoding=True,
                            skip_host=any(name.lower() == "host" for name, _ in pairs))
            for name, value in pairs:
                conn.putheader(name, value)
            conn.putheader("content-length", str(len(body)))
            conn.endheaders(body)
            resp = conn.getresponse()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read()
        finally:
            conn.close()


def worlds():
    """The body of a `make_world` fixture: yields a function that makes a
    World, and closes every World it made afterwards. Each test module wraps
    it in its own two-line fixture."""
    made = []

    def make(**relay_args) -> World:
        world = World(**relay_args)
        made.append(world)
        return world

    yield make
    for world in made:
        world.close()
