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
