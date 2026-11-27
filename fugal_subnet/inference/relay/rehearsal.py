"""Rehearsal resolution: a mock-attestation relay that reaches stand-in
upstreams on this machine, with nothing about the production path changed.

    python -m fugal_subnet.inference.relay --mock-attestation \
        --rehearsal-resolve rehearsal-resolve.json

The relay still dials only hosts in its shipped `upstreams.json`, still builds
`https://<listed host><listed path>`, still sends that name as SNI and in the
Host header, and still verifies the certificate for that name. A rehearsal
file changes two things, and only for a relay whose attestation is mock:

  where a listed name resolves   always 127.0.0.1, at a port the file gives;
                                 a listed name the file does not map does not
                                 resolve at all (no system DNS), and a name
                                 the list does not have is refused when the
                                 file is read
  which authority is trusted     the one certificate in the file, and not the
                                 system's roots, so a rehearsal relay cannot
                                 reach a real provider even by accident

The file:

    {"schema": "fugal.inference.relay-rehearsal/1",
     "ca_pem": "-----BEGIN CERTIFICATE-----...",
     "ports": {"api.openai.com": 18443}}

A real relay never sees it. `--rehearsal-resolve` without
`--mock-attestation` stops the relay before it binds a port. A mock relay
proves nothing about its hardware or image and the gateway's real verifier
refuses it, so no file can make a production worker reach anything but the
listed hosts. The flag is on the command line, which on a TDX image is part of
the measured compose, so an image that passed it would be a different image.

Standard library and aiohttp only.
"""
from __future__ import annotations

import json
import socket
import ssl
from dataclasses import dataclass
from pathlib import Path

from aiohttp.abc import AbstractResolver

SCHEMA = "fugal.inference.relay-rehearsal/1"
LOOPBACK = "127.0.0.1"
MAX_FILE_BYTES = 64 * 1024
_FIELDS = {"schema", "ca_pem", "ports"}


class RehearsalError(ValueError):
    """The rehearsal file is not one this relay will run with."""


@dataclass(frozen=True)
class Rehearsal:
    ports: dict[str, int]          # listed host -> port on 127.0.0.1
    ca_pem: str

    def resolver(self) -> RehearsalResolver:
        return RehearsalResolver(self.ports)

    def ssl_context(self) -> ssl.SSLContext:
        """Trusts the file's certificate and nothing else; host names checked."""
        context = ssl.create_default_context(cadata=self.ca_pem)
        if context.verify_mode != ssl.CERT_REQUIRED or not context.check_hostname:
            raise RehearsalError("the rehearsal TLS context does not verify")
        return context


class RehearsalResolver(AbstractResolver):
    """Answers a mapped listed host with 127.0.0.1 and its port. Any other
    name is not resolved: the relay then answers 502, as for a provider it
    cannot reach."""

    def __init__(self, ports: dict[str, int]) -> None:
        self._ports = dict(ports)

    async def resolve(self, host, port=0, family=socket.AF_INET):
        mapped = self._ports.get(str(host))
        if mapped is None:
            raise OSError(f"rehearsal resolution has no entry for {host}")
        return [{"hostname": host, "host": LOOPBACK, "port": mapped, "family": socket.AF_INET,
                 "proto": 0, "flags": socket.AI_NUMERICHOST}]

    async def close(self) -> None:
        return None


def parse(text: str, listed_hosts) -> Rehearsal:
    """A Rehearsal from the file's text, against the hosts the shipped list
    names."""
    try:
        doc = json.loads(text)
    except ValueError:
        raise RehearsalError("the rehearsal file is not JSON") from None
    if not isinstance(doc, dict) or set(doc) != _FIELDS:
        raise RehearsalError(f"the rehearsal file has exactly the fields {sorted(_FIELDS)}")
    if doc["schema"] != SCHEMA:
        raise RehearsalError("the rehearsal file has the wrong schema id")
    ports, ca_pem = doc["ports"], doc["ca_pem"]
    if not isinstance(ports, dict) or not ports:
        raise RehearsalError("ports maps at least one listed host to a port")
    listed = set(listed_hosts)
    out: dict[str, int] = {}
    for host, port in ports.items():
        if host not in listed:
            raise RehearsalError("a rehearsal file maps only hosts the shipped upstream list "
                                 "names; it cannot add one")
        if type(port) is not int or not 1 <= port <= 65535:
            raise RehearsalError(f"the port for {host} is not 1..65535")
        out[host] = port
    if not isinstance(ca_pem, str) or "BEGIN CERTIFICATE" not in ca_pem:
        raise RehearsalError("ca_pem is not a PEM certificate")
    rehearsal = Rehearsal(ports=out, ca_pem=ca_pem)
    try:
        rehearsal.ssl_context()
    except ssl.SSLError:
        raise RehearsalError("ca_pem does not load as a certificate") from None
    return rehearsal


def load(path: str, *, mock: bool, listed_hosts) -> Rehearsal:
    """The rehearsal file at `path`, for a relay whose attestation is mock.
    Refused for any other relay before the file is read."""
    if not mock:
        raise RehearsalError("--rehearsal-resolve is refused unless --mock-attestation is "
                             "given: a real relay dials the listed hosts as DNS has them")
    data = Path(path).read_bytes()[:MAX_FILE_BYTES + 1]
    if len(data) > MAX_FILE_BYTES:
        raise RehearsalError("the rehearsal file is too large")
    return parse(data.decode("utf-8", "replace"), listed_hosts)
