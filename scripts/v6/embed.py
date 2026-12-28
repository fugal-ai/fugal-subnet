"""Pluggable question embedders for the batch builder and the pilot.

- `FakeEmbedder`: deterministic pseudo-random unit vectors from the row's bytes
  (tests, dry runs). Carries no information about the question.
- `QwenEmbedder`: the consensus embedding (D3, D5, D17), built from the consensus code
  itself: the pinned backbone's files checked (`fugal_subnet.v6.backbone.check_files`),
  the router window from `router_input.encode`, and the pooling of `backbone.pool`
  (mean, or the pilot's tail-weighted variant), L2-normalised float32. Only the device
  differs from a validator's CPU recompute (GPU vs CPU is within the batch check's
  tolerance, which NEEDS A MEASUREMENT before batch 1). The model is loaded once per
  process and shared by every window and pooling.

Every embedder returns float32 arrays of shape (n, dim); `emb_bytes` gives the
little-endian bytes that enter H[i].
"""
from __future__ import annotations

import contextlib
import hashlib

import numpy as np

from fugal_subnet.v6 import constants as K

from . import common

DIM = K.EMB_DIM
HEAD = K.W_HEAD_TOKENS


def emb_bytes(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype="<f4").tobytes()


class FakeEmbedder:
    name = "fake"

    def __init__(self, dim: int = DIM, window: int = 2048, salt: bytes = b"",
                 pooling: str = "mean"):
        self.dim, self.window, self.salt, self.pooling = dim, window, salt, pooling

    def embed(self, rows: list[dict]) -> np.ndarray:
        out = np.empty((len(rows), self.dim), dtype=np.float32)
        for i, r in enumerate(rows):
            seed = hashlib.sha256(self.salt + str(self.window).encode()
                                  + (b"" if self.pooling == "mean" else self.pooling.encode())
                                  + common.canonical_bytes(r)).digest()
            v = np.random.default_rng(int.from_bytes(seed[:8], "little")).standard_normal(self.dim)
            out[i] = (v / np.linalg.norm(v)).astype(np.float32)
        return out


_MODELS: dict = {}


@contextlib.contextmanager
def strict_fp32_scope(device: str = "cpu"):
    """`strict_fp32(device)` for the body of a `with` (yields the runtime record); torch's
    previous settings come back afterwards, so nothing else in the process changes."""
    import torch

    before = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
              torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
              torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled())
    try:
        yield strict_fp32(device)
    finally:
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark) = before[:4]
        torch.set_float32_matmul_precision(before[4])
        torch.use_deterministic_algorithms(before[5])


def strict_fp32(device: str = "cpu", *, deterministic: bool = True) -> dict:
    """Pin torch to strict float32 and deterministic algorithms before any model runs, on any
    device (a rented GPU defaults to TF32 matmuls, which leave the batch check's tolerance
    against a validator's CPU recompute): TF32 off for matmul and cuDNN, the highest float32
    matmul precision, deterministic algorithms and cuDNN kernels, a fixed cuBLAS workspace.
    Returns the runtime record the batch's metadata keeps (device, versions, the flags).
    `deterministic=False` (the pilot's embedder) keeps only the float32 settings."""
    import os
    import platform

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
    try:
        import transformers
        tf_version = transformers.__version__
    except ImportError:                       # pragma: no cover - the image ships it
        tf_version = ""
    name = str(device)
    if name.startswith("cuda") and torch.cuda.is_available():
        name = f"{name} ({torch.cuda.get_device_name(torch.device(name))})"
    return {"device": name, "dtype": "float32", "torch": torch.__version__,
            "transformers": tf_version, "cuda": torch.version.cuda or "",
            "python": platform.python_version(),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "float32_matmul_precision": torch.get_float32_matmul_precision()}


def load_backbone(model_dir: str | None, device: str = "cpu", dtype: str = "float32"):
    """(directory, tokenizer, model): the pinned backbone, every file checked, loaded once
    per (directory, device, dtype)."""
    from fugal_subnet.v6 import backbone
    from scripts.v6.tokens import find_backbone_dir

    directory = find_backbone_dir(model_dir)
    if directory is None:
        raise FileNotFoundError(f"the pinned backbone (revision {backbone.REVISION}) is not on "
                                "disk; pass --model-dir or download the snapshot first")
    key = (str(directory), device, dtype)
    if key not in _MODELS:
        backbone.check_files(directory)
        tok = backbone.load_tokenizer(directory)
        if device == "cpu" and dtype == "float32":
            model = backbone.load_model(directory)
        else:
            import torch
            from transformers import AutoModel
            model = AutoModel.from_pretrained(directory, dtype=getattr(torch, dtype),
                                              local_files_only=True,
                                              trust_remote_code=False).eval().to(device)
        _MODELS[key] = (str(directory), tok, model)
    return _MODELS[key]


def free_backbones() -> None:
    """Drop every loaded backbone (and the GPU cache)."""
    _MODELS.clear()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:                       # pragma: no cover
        pass


class QwenEmbedder:
    """The consensus embedding (module docstring). Heavy: ~1.7 GB; a GPU for real batches."""

    def __init__(self, window: int = K.W_TOKENS, pooling: str = K.POOLING, device: str = "cpu",
                 model_dir: str | None = None, dtype: str = "float32"):
        if pooling not in K.POOLING_CHOICES:
            raise ValueError(f"pooling must be one of {K.POOLING_CHOICES}")
        self.window, self.pooling, self.device, self.dtype = int(window), pooling, device, dtype
        self.model_dir = model_dir
        self.name = f"qwen3.5-0.8b:W={window}:pool={pooling}:{device}:{dtype}"

    def embed(self, rows: list[dict]) -> np.ndarray:
        import torch

        from fugal_subnet.v6 import backbone, router_input

        if self.dtype != "float32":
            raise ValueError("the consensus embedding is float32 only")
        strict_fp32(self.device, deterministic=False)
        _d, tok, model = load_backbone(self.model_dir, self.device, self.dtype)
        out = np.empty((len(rows), DIM), dtype=np.float32)
        for i, r in enumerate(rows):
            ids, _n = router_input.encode(r, tok, self.window)
            if self.device == "cpu" and self.dtype == "float32":
                out[i] = backbone.embed_ids(model, ids, self.pooling)
                continue
            with torch.inference_mode():
                x = torch.tensor([ids], dtype=torch.long, device=self.device)
                hs = model(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state[0]
            out[i] = backbone.pool(hs.float().cpu(), self.pooling)
        return out


def make(name: str, window: int, device: str = "cpu", pooling: str = "mean", salt: bytes = b"",
         model_dir: str | None = None):
    if name == "fake":
        return FakeEmbedder(window=window, salt=salt, pooling=pooling)
    if name == "qwen":
        return QwenEmbedder(window=window, pooling=pooling, device=device, model_dir=model_dir)
    raise ValueError(f"unknown embedder {name!r}")
