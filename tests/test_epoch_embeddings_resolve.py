"""epoch_embeddings.compute resolves the backbone directory once per exam, not
once per text (a hub round trip per text was slow and failed on a blip)."""
import numpy as np

from fugal_subnet import backbone
from fugal_subnet import epoch_embeddings as ee


def test_compute_resolves_the_model_once(monkeypatch):
    resolved, seen = [], []
    monkeypatch.setattr(ee, "resolve_model_dir", lambda: resolved.append(1) or "/m/qwen")
    monkeypatch.setattr(backbone, "configure_determinism", lambda: None)

    def fake(texts, batch_size=1, model_name=None):
        seen.append(model_name)
        return np.ones((len(texts), ee.DIM), dtype=np.float32)
    monkeypatch.setattr(backbone, "compute_hidden_states", fake)
    out = ee.compute(["a", "b", "c"])
    assert out.shape == (3, ee.DIM)
    assert resolved == [1]
    assert seen == ["/m/qwen"] * 3


def test_an_explicit_model_dir_is_not_resolved(monkeypatch):
    monkeypatch.setattr(ee, "resolve_model_dir", lambda: (_ for _ in ()).throw(AssertionError))
    monkeypatch.setattr(backbone, "configure_determinism", lambda: None)
    monkeypatch.setattr(backbone, "compute_hidden_states",
                        lambda texts, batch_size=1, model_name=None:
                        np.zeros((len(texts), ee.DIM), dtype=np.float32))
    assert ee.compute(["x"], model_name="/local").shape == (1, ee.DIM)
