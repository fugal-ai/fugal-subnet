"""Routing backbones beside the vendored success contract (protocol v5.5, v0.16.0).

`fugal_subnet/vendor/success_contract.py` is a byte-for-byte copy of fugal-core's file at the
commit `vendor/SOURCE.json` pins (scripts/check_success_vendor.py proves it), so subnet-side
additions live here. Backbone v1 is the vendored contract's (MODEL_ID, REVISION, PROFILE_ID,
BACKBONE_FILES, unchanged). Backbone v2 is Qwen3-0.6B with a routing LoRA merged into its
weights: same architecture, tokenizer, prompt format, 2048-token limit and pooling; only
model.safetensors differs. A head names its backbone by `profile_id` and `backbone_revision`;
a reader accepts the backbones it is given (v1 alone unless told otherwise). Protocol v5.5
ships v2 OFF (config.ROUTING_BACKBONE_V2_AT_V5_5): see head_v2.proof_backbones/pick_backbone.
"""
from __future__ import annotations

from pathlib import Path

from fugal_subnet.vendor import success_contract as contract

# Published 2026-12-13 (Apache-2.0): the hashes below were checked against the hub's files at
# this revision and against the export (fugal-research training/export_merged_backbone.py).
MODEL_ID_V2 = "fugal-ai/qwen3-0.6b-routing-v1"
REVISION_V2 = "4194a67647f14622716790316fcbd754f011f4e3"
PROFILE_V2 = {**contract.PROFILE, "version": "qwen3-routing-lora-2048-v2", "model": MODEL_ID_V2,
              "model_revision": REVISION_V2, "tokenizer_revision": REVISION_V2}
BACKBONE_FILES_V2 = {
    **contract.BACKBONE_FILES,
    "model.safetensors": "96633170779f4f743b01ff888e1565a29ba63a800a010242d2811180ddaeb6e5",
}
PROFILE_ID_V2 = contract.digest(PROFILE_V2)


class Backbone:
    """One embedding backbone: its hub id and revision, its profile id and file hashes."""

    __slots__ = ("model_id", "revision", "profile_id", "files", "version")

    def __init__(self, model_id, revision, profile_id, files, version):
        self.model_id, self.revision, self.profile_id = model_id, revision, profile_id
        self.files, self.version = dict(files), version

    @property
    def published(self):
        return "TBD" not in (self.model_id, self.revision) and "TBD" not in self.files.values()

    def __repr__(self):
        return f"Backbone(v{self.version}, {self.model_id}@{self.revision[:12]})"


BACKBONE_V1 = Backbone(contract.MODEL_ID, contract.REVISION, contract.PROFILE_ID,
                       contract.BACKBONE_FILES, 1)
BACKBONE_V2 = Backbone(MODEL_ID_V2, REVISION_V2, PROFILE_ID_V2, BACKBONE_FILES_V2, 2)
BACKBONES = (BACKBONE_V1, BACKBONE_V2)


def backbone_of_head(z, accepted=(BACKBONE_V1,)):
    """The backbone among `accepted` a head's arrays name (its `profile_id` and
    `backbone_revision` both match), or ValueError ("unsupported profile_id" /
    "unsupported backbone_revision", the contract's own refusals for v1)."""
    pid, rev = contract.scalar(z, "profile_id"), contract.scalar(z, "backbone_revision")
    for bb in accepted:
        if pid == bb.profile_id and rev == bb.revision:
            return bb
    if all(pid != bb.profile_id for bb in accepted):
        raise ValueError("unsupported profile_id")
    raise ValueError("unsupported backbone_revision")


def check_backbone(directory, files):
    """success_contract.check_backbone for any backbone's `files` ({name: sha256})."""
    directory = Path(directory)
    for name, expected in files.items():
        if contract.file_hash(directory / name) != expected:
            raise ValueError(f"backbone/tokenizer identity mismatch: {name}")
    permitted = set(files) | {"generation_config.json"}
    for path in directory.iterdir():
        if path.suffix in {".safetensors", ".bin", ".py", ".json"} and path.name not in permitted:
            raise ValueError(f"unexpected model loading file: {path.name}")
