"""Router input text and token counts for the batch builder and the pilot.

There is one serializer and one token count, the consensus ones in
`fugal_subnet/v6/router_input.py` (D5, D21): `render_question` is the text the router
reads, and `in_tokens` is the pinned tokenizer's count of the FULL prompt (every message
and every tool schema, untruncated; `router_input.prompt_text`). The tokenizer is the
pinned backbone's tokenizer.json, its sha256 checked (`fugal_subnet/v6/backbone.py`).

`estimate=True` (tests and dry runs only) estimates the count from the characters of the
same prompt text; it is recorded as "estimate" in every output that uses it, so nothing
built with it can pass for consensus data. There is no other fallback: without the pinned
tokenizer and no `estimate`, TokenCounter refuses to start.
"""
from __future__ import annotations

import json
import math

from fugal_subnet.v6 import router_input as RI

PINNED_MODEL = "Qwen/Qwen3.5-0.8B"
ESTIMATE_CHARS_PER_TOKEN = 3.6
SERIALIZER = "fugal_subnet.v6.router_input"


def find_backbone_dir(model_dir: str | None = None) -> str | None:
    """The pinned backbone's directory: `model_dir`, else the local hub snapshot at the
    pinned revision (never a download), else None."""
    if model_dir:
        return model_dir
    from fugal_subnet.v6 import backbone
    return backbone.cached_dir()


class TokenCounter:
    """Counts tokens with the pinned tokenizer (router_input.in_tokens), or estimates them
    from characters when `estimate=True` (tests and dry runs only; recorded as such).

    `tokenizer_path` is a tokenizer.json or the backbone directory; its hash is checked."""

    def __init__(self, tokenizer_path: str | None = None, *, estimate: bool = False):
        self.method = "estimate"
        self._tok = None
        if not estimate:
            from pathlib import Path

            from fugal_subnet.v6 import backbone
            path = tokenizer_path or find_backbone_dir()
            if path is None:
                raise FileNotFoundError(
                    f"no pinned tokenizer for {PINNED_MODEL} (revision {backbone.REVISION}); "
                    "pass --tokenizer <backbone dir or tokenizer.json> or --estimate-tokens")
            p = Path(path)
            directory = p.parent if p.is_file() else p
            self._tok = backbone.load_tokenizer(directory)
            self.method = "tokenizer:" + str(directory)
        self.serializer_name = SERIALIZER

    @property
    def tokenizer(self):
        return self._tok

    def text(self, row: dict) -> str:
        """The text the router reads (router_input.render_question)."""
        return RI.render_question(row)

    def ids(self, text: str) -> list[int]:
        if self._tok is None:
            raise RuntimeError("estimate mode has no token ids")
        return RI.token_ids(text, self._tok)

    def count(self, row: dict) -> int:
        """in_tokens of the row (schema section 1)."""
        if self._tok is None:
            return max(1, math.ceil(len(RI.prompt_text(row)) / ESTIMATE_CHARS_PER_TOKEN))
        return RI.in_tokens(row, self._tok)

    def describe(self) -> dict:
        return {"in_tokens": self.method, "serializer": self.serializer_name}


def dumps(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)
