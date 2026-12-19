"""Fast caption adapter loads Gemma and Ref2VA lazily by default so server startup binds promptly."""

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from viewnext_rerun.runtime import fast_caption
from viewnext_rerun.runtime.fast_route import DIT_RELEASE_FOR_GEMMA_BYTES, FastConfig, adapt_fast_caption, caption_dit_swap, resident_tail_blocks
from viewnext_rerun.runtime.memory import HostSwap, MemoryManager, PartialHostSwap


class _FakeDiT(torch.nn.Module):
    def __init__(self, num_blocks: int = 4) -> None:
        super().__init__()
        self.layers: list[torch.nn.Linear] = [torch.nn.Linear(4, 4, bias=False) for _ in range(num_blocks)]
        self.blocks = torch.nn.ModuleList(self.layers)
        self.head = torch.nn.Linear(4, 4, bias=False)


def _fake_app() -> SimpleNamespace:
    return SimpleNamespace(
        EMBEDDINGS={"scene": torch.zeros(1)},
        DEFAULT_PROMPT="default",
        _cache_get=lambda _k: None,
        _cache_put=lambda _k, _e, _p: None,
        _caption_view=lambda imgs: imgs,
        _embedding=None,
        NVS=SimpleNamespace(pipe=SimpleNamespace(dit=_FakeDiT())),
    )


def test_adapt_fast_caption_is_lazy_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []
    monkeypatch.setattr(fast_caption.FastGemmaCaptioner, "ensure_loaded", lambda self: calls.append("gemma"))
    monkeypatch.setattr(fast_caption.FastRef2VAEncoder, "ensure_loaded", lambda self: calls.append("ref2va"))
    app = _fake_app()
    adapt_fast_caption(app, tmp_path, MemoryManager(available_bytes=lambda: 200 * 2**30), FastConfig())
    assert calls == []
    assert app._embedding is not None


def test_adapt_fast_caption_preloads_only_when_requested(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[str] = []
    monkeypatch.setattr(fast_caption.FastGemmaCaptioner, "ensure_loaded", lambda self: calls.append("gemma"))
    monkeypatch.setattr(fast_caption.FastRef2VAEncoder, "ensure_loaded", lambda self: calls.append("ref2va"))
    app = _fake_app()
    adapt_fast_caption(app, tmp_path, MemoryManager(available_bytes=lambda: 200 * 2**30), FastConfig(preload_caption=True))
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
    table = fast_caption.keep_per_layer_embeddings_on_cpu(gemma, torch.device("cpu"))
    assert table is gemma.model.language_model.embed_tokens_per_layer
    assert torch.equal(table(idx), expected)


def test_keep_per_layer_embeddings_on_cpu_refuses_a_model_without_the_table() -> None:
    with pytest.raises(AttributeError):
        fast_caption.keep_per_layer_embeddings_on_cpu(torch.nn.Linear(2, 2), torch.device("cpu"))


def _resident(dit: _FakeDiT, count: int) -> Callable[[torch.Tensor], bool]:
    ptrs: set[int] = {layer.weight.data_ptr() for layer in dit.layers[:count]}
    return lambda t: t.data_ptr() in ptrs


def test_resident_tail_blocks_takes_blocks_from_the_end_until_the_target_is_covered() -> None:
    dit = _FakeDiT()
    assert resident_tail_blocks(dit, 128, _resident(dit, 3)) == [dit.blocks[2], dit.blocks[1]]
    assert resident_tail_blocks(dit, 256, _resident(dit, 3)) == []


def test_caption_dit_swap_releases_part_of_the_dit_when_the_resident_blocks_cover_gemma(monkeypatch: pytest.MonkeyPatch) -> None:
    dit = _FakeDiT()
    monkeypatch.setattr("viewnext_rerun.runtime.fast_route.DIT_RELEASE_FOR_GEMMA_BYTES", 128)
    swap = caption_dit_swap(dit, FastConfig(), on_device=_resident(dit, 3))
    assert isinstance(swap, PartialHostSwap)
    assert isinstance(swap.primary, HostSwap) and swap.primary.keep_host_copy and swap.primary.pack_pinned
    assert isinstance(swap.primary.module, torch.nn.ModuleList) and list(swap.primary.module) == [dit.blocks[2], dit.blocks[1]]
    assert isinstance(swap.overflow, HostSwap) and swap.overflow.module is dit and not swap.overflow.keep_host_copy


def test_caption_dit_swap_keeps_the_plain_swap_when_the_resident_blocks_are_too_few() -> None:
    dit = _FakeDiT()
    logs: list[str] = []
    assert DIT_RELEASE_FOR_GEMMA_BYTES > 4 * 64
    assert caption_dit_swap(dit, FastConfig(), on_device=_resident(dit, 3), log=logs.append) is None
    assert len(logs) == 1 and "keeping the full unpinned DiT swap" in logs[0]


def test_caption_dit_swap_follows_the_switches() -> None:
    dit = _FakeDiT()
    assert caption_dit_swap(dit, FastConfig(pinned_swap=False), on_device=_resident(dit, 3)) is None
    whole = caption_dit_swap(dit, FastConfig(gemma_cpu_ple=False), on_device=_resident(dit, 3))
    assert isinstance(whole, HostSwap) and whole.module is dit and whole.keep_host_copy and whole.pack_pinned


def test_fast_config_reads_the_caption_switches_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIEWNEXT_PINNED_SWAP", raising=False)
    monkeypatch.setenv("VIEWNEXT_GEMMA_CPU_PLE", "0")
    cfg = FastConfig.from_env()
    assert cfg.pinned_swap is True and cfg.gemma_cpu_ple is False
