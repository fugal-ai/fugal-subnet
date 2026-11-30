# The inference relay image. Build from the repository root:
#
#     docker build -f deploy/relay/Dockerfile .
#
# STATUS: relay image 1 (sha256:a7fda581...0159) and image 2
# (sha256:51b41353...c47e) were each built from this file at a commit whose
# text differs from this one only in these comment lines. See
# deploy/relay/README.md, "Release".
#
# Same base, by the same digest, as the miner image (the repository's
# Dockerfile): one base to review, and a trust store and Python already known
# to work under dstack. Linux amd64 only.
FROM ghcr.io/astral-sh/uv:0.8.14-python3.12-bookworm-slim@sha256:b748a09ec61c993083278020a84e16f0c81485c5349b30c64dd29d6a22da7462

# Part of the image config and therefore of the digest: changing a label is a
# new image and a new approved entry, like any other byte here.
LABEL org.opencontainers.image.source="https://github.com/fugal-ai/fugal-subnet" \
      org.opencontainers.image.title="fugal-inference-relay" \
      org.opencontainers.image.description="Fugal inference relay: forwards gateway requests to a fixed list of model providers with the miner's own keys, from a TDX confidential VM under dstack. Deploy by digest; see deploy/relay/README.md." \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.vendor="Fugal"

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Two libraries and what they need, every wheel pinned by hash from uv.lock
# (deploy/relay/lock_requirements.py). Nothing is resolved or compiled here,
# and the project itself is not installed: no torch, no chain SDK.
COPY deploy/relay/requirements.txt /app/requirements.txt
RUN uv venv /app/.venv \
    && uv pip install --python /app/.venv/bin/python --require-hashes --no-deps \
       -r /app/requirements.txt

# The code, and only the code the relay imports. Every file here is measured
# surface; tests/test_inference_relay_image.py holds this list equal to what
# `import fugal_subnet.inference.relay.server` actually loads, and to the
# relay's import list (scripts/check_safety_invariants.py,
# MECH1_RELAY_MAY_IMPORT): none of the validator's side of the package.
#   inference/__init__  the package file on the relay's import path (it loads
#                       nothing of the validator's side on import)
#   inference/relay/    the relay, with upstreams.json: the only hosts it calls
#   tee/dstack_client   the guest agent socket (quotes)
#   tee/provision       the sealed channel's primitives
#   tee/runtime, config the synthetic quote of --mock-attestation only
COPY fugal_subnet/__init__.py fugal_subnet/config.py /app/fugal_subnet/
COPY fugal_subnet/tee/__init__.py fugal_subnet/tee/dstack_client.py \
     fugal_subnet/tee/provision.py fugal_subnet/tee/runtime.py /app/fugal_subnet/tee/
COPY fugal_subnet/inference/__init__.py /app/fugal_subnet/inference/
COPY fugal_subnet/inference/relay/ /app/fugal_subnet/inference/relay/

RUN groupadd --gid 10001 fugal \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /nonexistent fugal

USER 10001:10001
EXPOSE 8443 8444

ENTRYPOINT ["/app/.venv/bin/python", "-m", "fugal_subnet.inference.relay"]
