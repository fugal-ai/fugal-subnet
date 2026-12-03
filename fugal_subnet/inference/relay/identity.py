"""What a relay is: the keys it makes at boot, and its attestation.

At start the relay makes three keys and keeps all of them in memory only:

    an ed25519 key      "the TD key": it signs receipts, and its public half
                        is in every attestation
    a TLS key           P-256, with a self-signed certificate. Nobody is asked
                        to trust the certificate: the gateway pins the sha256
                        of its public key (SubjectPublicKeyInfo), which the
                        attestation carries
    an X25519 key       what the operator's push is encrypted to (keys.py)

`attestation_info` answers a verifier's nonce with a quote whose report_data
is SHA-512("fugal-inference/1" || hotkey || TD key || sha256(TLS SPKI) ||
nonce): one hardware-signed statement that this image serves this hotkey,
signs with this key and speaks TLS with this key, made for this nonce.

The quote comes from the dstack guest agent (`fugal_subnet.tee.dstack_client`).
What the agent returns is not a bare TDX quote but the whole attestation: the
quote, the event log a verifier replays to the compose hash, and on GCP the TPM
quote with its attestation-key certificate. The document carries that whole
answer, as hex, in `attestation.quote`: it is exactly what
`fugal_subnet.tee.verify.unwrap_attestation` takes, the same bytes a router
miner's proof carries. There is no fallback to another quote source: a quote
with no event log would read to a verifier as an unapproved image, so a relay
that cannot reach the agent fails its attestation loudly.

NOT in the document: `tpm_intermediates`, the Google certificates between the
attestation key and the pinned root. They are public, and a verifier builds
them from the key's certificate, which is inside the quote member
(`fugal_subnet.tee.provision.operator_tpm_chain`). A relay that built them
itself would have to fetch them from an address its upstream list does not
name, and a relay calls no such address.

With `mock=True` the attestation is `{"kind": "mock"}`: no quote, nothing a
real verifier accepts, and the document's own fields are all there is to
check. The provisioning port still answers with the repository's synthetic
quote (`TEERuntime(mock=True)`), so the operator's check of the nonce and the
key it encrypts to runs the same way in a rehearsal.
"""
from __future__ import annotations

import datetime
import hashlib
import logging
import os
import ssl

from fugal_subnet.inference.relay import RELAY_VERSION
from fugal_subnet.inference.relay.contract import (
    KIND_MOCK,
    KIND_TDX,
    SCHEMA_ATTESTATION,
    report_data,
)

logger = logging.getLogger(__name__)

_CERT_DAYS = 3650


def _memory_file(name: str) -> int:
    """A descriptor for an anonymous file that lives in memory only."""
    if hasattr(os, "memfd_create"):
        return os.memfd_create(name, os.MFD_CLOEXEC)
    # A Python built without the wrapper: the C library still has the call.
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.memfd_create(name.encode(), 1)          # 1 = MFD_CLOEXEC
    if fd < 0:
        raise OSError(ctypes.get_errno(), "memfd_create failed")
    return fd


def _load_cert_chain_from_memory(ctx: ssl.SSLContext, cert_pem: bytes, key_pem: bytes) -> None:
    """`ssl` loads a certificate and key only from a path. An anonymous
    in-memory file (memfd) has one under /proc/self/fd, so the private key
    reaches OpenSSL without touching any disk. Where the system has no such
    file the relay does not start: it never falls back to writing the key."""
    fds = []
    try:
        for name, data in (("relay-cert", cert_pem), ("relay-key", key_pem)):
            fd = _memory_file(name)
            fds.append(fd)
            os.write(fd, data)
        ctx.load_cert_chain(f"/proc/self/fd/{fds[0]}", f"/proc/self/fd/{fds[1]}")
    finally:
        for fd in fds:
            os.close(fd)


class Identity:
    """The relay's three keys and its TLS context. Made once per process."""

    def __init__(self, *, mock: bool = False) -> None:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec, ed25519, x25519
        from cryptography.x509.oid import NameOID

        self.mock = bool(mock)
        self._signing = ed25519.Ed25519PrivateKey.generate()
        self.td_pubkey = self._signing.public_key().public_bytes_raw()

        self.provision_private = x25519.X25519PrivateKey.generate()
        self.provision_pubkey = self.provision_private.public_key().public_bytes_raw()

        tls_key = ec.generate_private_key(ec.SECP256R1())
        spki = tls_key.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        self.tls_spki_sha256 = hashlib.sha256(spki).digest()
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "fugal-inference-relay")])
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(name).issuer_name(name)
            .public_key(tls_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=_CERT_DAYS))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .sign(tls_key, hashes.SHA256())
        )
        self.tls_cert_der = cert.public_bytes(serialization.Encoding.DER)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.set_alpn_protocols(["http/1.1"])
        _load_cert_chain_from_memory(
            ctx,
            cert.public_bytes(serialization.Encoding.PEM),
            tls_key.private_bytes(serialization.Encoding.PEM,
                                  serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()),
        )
        self.ssl_context = ctx

    def sign(self, message: bytes) -> bytes:
        """An ed25519 signature by the TD key."""
        return self._signing.sign(message)

    @property
    def kind(self) -> str:
        return KIND_MOCK if self.mock else KIND_TDX

    def quote(self, data: bytes) -> bytes:
        """An attestation over 64 bytes of report_data, as the guest agent
        returns it. Blocking (a socket call to the agent): the server calls
        it off the event loop."""
        if len(data) != 64:
            raise ValueError("report_data must be 64 bytes")
        if self.mock:
            from fugal_subnet.tee.runtime import TEERuntime

            return TEERuntime(mock=True).generate_attestation(data)
        from fugal_subnet.tee import dstack_client

        return dstack_client.attest(data)

    def attestation_info(self, hotkey: str, hotkey_pubkey: bytes, nonce: bytes,
                         providers: list[dict]) -> dict:
        """The document GET /attestation/info returns (schema
        `attestation_info`). Blocking, like `quote`."""
        data = report_data(hotkey_pubkey, self.td_pubkey, self.tls_spki_sha256, nonce)
        attestation = {"kind": KIND_MOCK} if self.mock else {
            "kind": KIND_TDX, "quote": self.quote(data).hex()}
        return {
            "schema": SCHEMA_ATTESTATION,
            "hotkey": hotkey,
            "td_pubkey": self.td_pubkey.hex(),
            "tls_spki_sha256": self.tls_spki_sha256.hex(),
            "nonce": nonce.hex(),
            "report_data": data.hex(),
            "attestation": attestation,
            "relay_version": RELAY_VERSION,
            "providers": providers,
        }
