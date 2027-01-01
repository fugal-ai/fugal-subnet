"""Protocol v6's backbone: Qwen/Qwen3.5-0.8B at a pinned revision, frozen, CPU float32.

Pinned like routing backbones v1 and v2 (fugal_subnet/backbones.py): a hub revision and the
sha256 of every file transformers may load, checked byte for byte before anything loads
(`check_files`, backbones.check_backbone). The hashes below are those of the hub snapshot at
REVISION (the same files fugal-core's launch profile pins).

An embedding is one forward pass over the router window (router_input.encode: the ids are
given to the model as they are; batch 1, no padding), the last hidden states pooled and L2
normalised in float32:

    mean   the plain mean over the window's positions (the attention-mask mean of the
           success profile, with no padding);
    tail   a tail-weighted mean, position t (0-based) of n weighted t + 1, for the pilot to
           compare (constants.POOLING; off unless the pilot ships it).

A forward pass is not bit-identical across CPU types, so no node recomputes a whole exam:
a batch pins every row's embedding by hash and each validator recomputes a few rows within
a tolerance (the batch module). The pooling here is what produced them.
"""
from __future__ import annotations

from pathlib import Path

from fugal_subnet.v6 import constants as K

MODEL_ID = K.BACKBONE_MODEL_ID
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
BACKBONE_FILES = {
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    "config.json": "b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "model.safetensors-00001-of-00001.safetensors":
        "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
    "model.safetensors.index.json":
        "d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
}
TOKENIZER_FILE = "tokenizer.json"


def resolve_dir() -> str:
    """The backbone's local directory: FUGAL_BACKBONE_V6 (config.BACKBONE_MODEL_V6) when set,
    else the hub snapshot at REVISION (only the pinned files downloaded, once, then read from
    the local cache), through `loadable_dir`."""
    from fugal_subnet import config

    if config.BACKBONE_MODEL_V6:
        return config.BACKBONE_MODEL_V6
    return loadable_dir(_hub_snapshot(local_files_only=False))


def cached_dir() -> str | None:
    """The local hub snapshot at REVISION if it is already on disk (through `loadable_dir`),
    else None (never a download; for tests and tools that must not reach the network)."""
    from fugal_subnet import config

    if config.BACKBONE_MODEL_V6:
        return config.BACKBONE_MODEL_V6
    try:
        return loadable_dir(_hub_snapshot(local_files_only=True))
    except Exception:  # noqa: BLE001 - not cached (or no hub library): None
        return None


def _hub_snapshot(*, local_files_only: bool) -> str:
    """The hub snapshot at REVISION, asking only for the pinned files (the repository also
    holds files the text model never loads)."""
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=sorted(BACKBONE_FILES),
                             local_files_only=local_files_only)


STAGED_DIR = "fugal-pinned"


# What backbones.check_backbone refuses when unpinned: a file of these suffixes, but for the
# one unpinned name it permits.
_LOADING_SUFFIXES = frozenset({".safetensors", ".bin", ".py", ".json"})
_ALWAYS_PERMITTED = frozenset({"generation_config.json"})


def _unpinned(directory: Path, files) -> list[str]:
    """The files of `directory` that check_files refuses as unpinned loading files."""
    return sorted(p.name for p in directory.iterdir()
                  if p.suffix in _LOADING_SUFFIXES and p.name not in files
                  and p.name not in _ALWAYS_PERMITTED)


def loadable_dir(snapshot, files=None) -> str:
    """`snapshot` itself when it holds no unpinned loading file, else a directory of its
    pinned files alone: symlinks to them, beside the snapshot (`<repo folder>/fugal-pinned/
    <snapshot name>`). A snapshot made by an earlier download of the whole repository keeps
    the files that download brought (a download with allow_patterns adds files, it removes
    none); this loads it as it is, with nothing deleted. The hashes are checked when the
    files load (load_model, load_tokenizer), not here."""
    files = BACKBONE_FILES if files is None else files
    snap = Path(snapshot)
    extra = _unpinned(snap, files)
    if not extra:
        return str(snap)
    out = snap.parent.parent / STAGED_DIR / snap.name
    want = {}
    for name in sorted(files):
        try:
            want[name] = (snap / name).resolve(strict=True)
        except OSError:
            raise ValueError(f"the backbone snapshot has no {name}") from None
    if _staged_ok(out, want):
        return str(out)
    import os
    import shutil

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / f".{out.name}.{os.getpid()}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    for name, target in want.items():
        os.symlink(target, tmp / name)
    if out.exists() or out.is_symlink():
        shutil.rmtree(out, ignore_errors=True)
    try:
        os.rename(tmp, out)
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        if not _staged_ok(out, want):   # another process staged it at the same moment
            raise
    import logging

    logging.getLogger(__name__).info(
        "v6 backbone: the snapshot also holds %s; loading its pinned files from %s",
        ", ".join(extra), out)
    return str(out)


def _staged_ok(out: Path, want) -> bool:
    try:
        names = {p.name for p in out.iterdir()}
    except OSError:
        return False
    if names != set(want):
        return False
    try:
        return all((out / n).resolve(strict=True) == t for n, t in want.items())
    except OSError:
        return False


def check_files(directory, files=None) -> None:
    """Every pinned file has its sha256 and no loadable file is unpinned
    (backbones.check_backbone with these pins); ValueError otherwise."""
    from fugal_subnet import backbones

    backbones.check_backbone(directory, BACKBONE_FILES if files is None else files)


def check_tokenizer_file(directory) -> Path:
    """The pinned tokenizer.json of `directory`, its hash checked; ValueError otherwise."""
    from fugal_subnet.vendor import success_contract as contract

    path = Path(directory) / TOKENIZER_FILE
    if not path.is_file() or contract.file_hash(path) != BACKBONE_FILES[TOKENIZER_FILE]:
        raise ValueError("backbone/tokenizer identity mismatch: tokenizer.json")
    return path


def load_tokenizer(directory=None):
    """The pinned tokenizer (router_input.load_tokenizer), its file's hash checked."""
    from fugal_subnet.v6 import router_input

    directory = resolve_dir() if directory is None else directory
    return router_input.load_tokenizer(check_tokenizer_file(directory))


_model_cache: dict = {}


def load_model(directory=None):
    """The pinned backbone, CPU float32, eval mode, deterministic settings
    (backbone.configure_determinism), every file checked first. Cached per directory."""
    directory = resolve_dir() if directory is None else str(directory)
    if directory in _model_cache:
        return _model_cache[directory]
    check_files(directory)
    from fugal_subnet.backbone import configure_determinism

    configure_determinism()
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(directory, dtype=torch.float32, local_files_only=True,
                                      trust_remote_code=False).eval()
    _model_cache[directory] = model
    return model


def pool(hidden, mode: str | None = None):
    """(n, EMB_DIM) last hidden states -> one L2-normalised float32 vector (module
    docstring). `hidden` is a torch tensor or an array."""
    import numpy as np
    import torch

    mode = K.POOLING if mode is None else mode
    h = torch.as_tensor(np.asarray(hidden) if not isinstance(hidden, torch.Tensor) else hidden)
    h = h.float()
    if h.ndim != 2 or h.shape[0] < 1:
        raise ValueError("pool reads (n, dim) hidden states with n >= 1")
    if mode == "mean":
        pooled = h.mean(dim=0)
    elif mode == "tail":
        w = torch.arange(1, h.shape[0] + 1, dtype=torch.float32)
        pooled = (h * w[:, None]).sum(dim=0) / w.sum()
    else:
        raise ValueError(f"unknown pooling {mode!r} (one of {K.POOLING_CHOICES})")
    return torch.nn.functional.normalize(pooled, p=2, dim=0).cpu().numpy().astype(np.float32)


def embed_ids(model, ids, mode: str | None = None):
    """One question's embedding from its window ids (router_input.encode): (EMB_DIM,)
    float32."""
    import torch

    ids = [int(i) for i in ids]
    if not ids:
        raise ValueError("no ids to embed")
    with torch.inference_mode():
        x = torch.tensor([ids], dtype=torch.long)
        out = model(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state[0]
    vec = pool(out, mode)
    if vec.shape != (K.EMB_DIM,):
        raise ValueError(f"the backbone gave a {vec.shape} embedding, not ({K.EMB_DIM},)")
    return vec


def features(question: dict, emb, n_tokens: int):
    """The head's input for one question: the embedding, then (only when EXTRA_INPUTS is 3)
    router_input.extra_inputs. (D_IN,) float32."""
    import numpy as np

    from fugal_subnet.v6 import router_input

    emb = np.asarray(emb, dtype=np.float32)
    if emb.shape != (K.EMB_DIM,):
        raise ValueError(f"an embedding is ({K.EMB_DIM},), not {emb.shape}")
    if K.EXTRA_INPUTS == 0:
        return emb
    return np.concatenate([emb, router_input.extra_inputs(question, n_tokens)])
