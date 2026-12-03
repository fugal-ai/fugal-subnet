"""The relay's reference upstream list, for the tests of the code that serves it.

The list that ships in the image (`fugal_subnet/inference/relay/upstreams.json`)
names only the providers that passed a real request through a real attested
relay. The relay code still supports every row the reference list holds (the
23 rows, each read from its provider's documentation, except
`otherreseller`, a fictitious reseller kept for the tests), so
the request-path, cloud and script tests run against this copy: a provider
joins the shipped list later by copying its row back, byte for byte, after its
own real test, and its code path has been tested all along.

`tests/test_inference_relay_image.py` holds the shipped list to exactly
RELEASE_PROVIDERS and each shipped row equal to its reference row.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from fugal_subnet.inference.relay import upstreams

REFERENCE_FILE = Path(__file__).resolve().parent / "fixtures" / "inference_upstreams_reference.json"

# Relay image 1 (inference-image-v2026.11.29): each passed a real request
# through a real attested relay (OpenRouter on 2026-11-28; OpenAI, Anthropic and
# Google on 2026-11-29, UTC).
R1_PROVIDERS = ("anthropic", "openai", "google", "openrouter")

# Relay image 2 (inference-image-v2026.12.01): image 1's four plus Engy, Chutes,
# SayGM and Cheaper Inference, each of which passed a real request through a
# real attested relay running image 2 (2026-11-30 UTC). Order is the reference
# list's, which is the shipped file's.
RELEASE_PROVIDERS = ("anthropic", "openai", "google", "engy", "chutes", "openrouter",
                     "cheaperinference", "saygm")


def load_reference() -> dict[str, upstreams.Upstream]:
    return upstreams.parse(REFERENCE_FILE.read_text(encoding="utf-8"))


@pytest.fixture
def reference_upstreams(monkeypatch):
    """Make `upstreams.load()` (and so every relay a test starts) read the
    reference list for the length of one test."""
    monkeypatch.setattr(upstreams, "UPSTREAMS_FILE", REFERENCE_FILE)
