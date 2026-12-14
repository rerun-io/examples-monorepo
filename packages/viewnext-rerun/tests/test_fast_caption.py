"""Fast caption adapter loads Gemma and Ref2VA lazily by default so server startup binds promptly."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from viewnext_rerun.runtime import fast_caption
from viewnext_rerun.runtime.fast_route import adapt_fast_caption
from viewnext_rerun.runtime.memory import MemoryManager


def _fake_app() -> SimpleNamespace:
    return SimpleNamespace(
        EMBEDDINGS={"scene": torch.zeros(1)},
        DEFAULT_PROMPT="default",
        _cache_get=lambda _k: None,
        _cache_put=lambda _k, _e, _p: None,
        _caption_view=lambda imgs: imgs,
        _embedding=None,
    )


def test_adapt_fast_caption_is_lazy_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []
    monkeypatch.delenv("VIEWNEXT_PRELOAD_CAPTION", raising=False)
    monkeypatch.setattr(fast_caption.FastGemmaCaptioner, "ensure_loaded", lambda self: calls.append("gemma"))
    monkeypatch.setattr(fast_caption.FastRef2VAEncoder, "ensure_loaded", lambda self: calls.append("ref2va"))
    app = _fake_app()
    adapt_fast_caption(app, tmp_path, MemoryManager(available_bytes=lambda: 200 * 2**30))
    assert calls == []
    assert app._embedding is not None


def test_adapt_fast_caption_preloads_only_when_requested(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []
    monkeypatch.setenv("VIEWNEXT_PRELOAD_CAPTION", "1")
    monkeypatch.setattr(fast_caption.FastGemmaCaptioner, "ensure_loaded", lambda self: calls.append("gemma"))
    monkeypatch.setattr(fast_caption.FastRef2VAEncoder, "ensure_loaded", lambda self: calls.append("ref2va"))
    app = _fake_app()
    adapt_fast_caption(app, tmp_path, MemoryManager(available_bytes=lambda: 200 * 2**30))
    assert calls == ["gemma", "ref2va"]


def test_unloaded_parameters_names_only_meta_tensors() -> None:
    module = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    module[1].weight = torch.nn.Parameter(torch.empty(2, 2, device="meta"))
    assert fast_caption.unloaded_parameters(module) == ["1.weight"]


def test_keep_per_layer_embeddings_on_cpu_preserves_exact_values() -> None:
    class FakeLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens_per_layer = torch.nn.Embedding(8, 4)

    class FakeInner(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = FakeLM()

    class FakeGemma(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = FakeInner()

    gemma = FakeGemma()
    idx = torch.tensor([[1, 3, 5]])
    expected = gemma.model.language_model.embed_tokens_per_layer(idx).clone()
    excluded = fast_caption.keep_per_layer_embeddings_on_cpu(gemma, torch.device("cpu"))
    assert id(gemma.model.language_model.embed_tokens_per_layer) in excluded
    actual = gemma.model.language_model.embed_tokens_per_layer(idx)
    assert torch.equal(actual, expected)


def test_adapt_fast_caption_registers_kept_host_swap_for_dit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from viewnext_rerun.runtime.memory import HostSwap

    monkeypatch.delenv("VIEWNEXT_PRELOAD_CAPTION", raising=False)
    monkeypatch.delenv("VIEWNEXT_PINNED_SWAP", raising=False)
    monkeypatch.setattr(fast_caption.FastGemmaCaptioner, "ensure_loaded", lambda self: None)
    monkeypatch.setattr(fast_caption.FastRef2VAEncoder, "ensure_loaded", lambda self: None)
    app = _fake_app()
    app.NVS = SimpleNamespace(pipe=SimpleNamespace(dit=torch.nn.Linear(4, 4)))
    memory = MemoryManager(available_bytes=lambda: 200 * 2**30)
    adapt_fast_caption(app, tmp_path, memory)
    swap = memory._models["dit"]
    assert isinstance(swap, HostSwap)
    assert swap.keep_host_copy is True
