from pathlib import Path
from typing import Any

import pytest
import torch
from diffsynth.models.minimax_h3_video_vae import ViT3DDecoder
from torch import nn

from viewnext_rerun.kernels import derived_cache as cache
from viewnext_rerun.kernels.quant_blackwell import FusedFp8Linear, Mxfp8Linear, Nvfp4Linear
from viewnext_rerun.runtime.adaln import LowRankLinear


class TinyDit(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.adaln_proj: Any = nn.Module()
        self.adaln_proj.linear = nn.Linear(64, 64)
        self.blocks: Any = nn.Sequential(nn.Linear(64, 64), nn.Linear(64, 64, bias=False), nn.Linear(64, 64), nn.Linear(64, 64))
        self.norm: nn.LayerNorm = nn.LayerNorm(64, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.blocks(self.adaln_proj.linear(x)))


def test_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model: TinyDit = TinyDit()
    model.adaln_proj.linear = LowRankLinear.from_linear(model.adaln_proj.linear, torch.randn(64, 8))
    model.blocks[0] = Mxfp8Linear(model.blocks[0])
    model.blocks[1] = Nvfp4Linear(model.blocks[1], two_level=False)
    model.blocks[2] = Nvfp4Linear(model.blocks[2])
    model.blocks[3] = FusedFp8Linear(model.blocks[3])
    with torch.device("meta"):
        restored: TinyDit = TinyDit()
    key: str = cache.cache_key("dit", None, {}, 8)
    monkeypatch.setattr(cache, "MAX_SHARD_BYTES", 6000)
    cache.save_quantized_dit(model, tmp_path, key, {"route": "dit"})
    shards: list[Path] = list((tmp_path / key).glob("*.safetensors"))
    assert len(shards) > 1
    assert all(p.stat().st_size <= 6000 for p in shards)
    assert cache.load_quantized_dit(restored, tmp_path, key, "cpu")
    assert model.state_dict().keys() == restored.state_dict().keys()
    for name, tensor in model.state_dict().items():
        actual: torch.Tensor = restored.state_dict()[name]
        assert actual.dtype == tensor.dtype
        assert torch.equal(actual.view(torch.uint8), tensor.view(torch.uint8))
    x: torch.Tensor = torch.randn(16, 64, dtype=torch.bfloat16)
    assert torch.equal(model(x), restored(x))


def test_key(tmp_path: Path) -> None:
    adapter: Path = tmp_path / "adapter"
    adapter.write_bytes(b"a")
    key: str = cache.cache_key("dit", adapter, {"a": 1, "b": 2}, 8)
    assert len(bytes.fromhex(key)) == 32
    assert key == cache.cache_key("dit", adapter, {"b": 2, "a": 1}, 8)
    assert key != cache.cache_key("vae", adapter, {"a": 1, "b": 2}, 8)
    assert key != cache.cache_key("dit", adapter, {"a": 2, "b": 2}, 8)
    assert key != cache.cache_key("dit", adapter, {"a": 1, "b": 2}, 8, "next")
    assert key != cache.cache_key("dit", adapter, {"a": 1, "b": 2}, 9)
    adapter.write_bytes(b"ab")
    assert key != cache.cache_key("dit", adapter, {"a": 1, "b": 2}, 8)


def test_decoder(tmp_path: Path) -> None:
    key: str = cache.cache_key("decoder", None, {"format": "mxfp8"}, None)
    decoder: Any = ViT3DDecoder(num_layers=1, heads=1, patch_size=2)
    decoder.proj_out = Mxfp8Linear(decoder.proj_out)
    target: ViT3DDecoder = ViT3DDecoder(num_layers=1, heads=1, patch_size=2).eval()
    assert not cache.load_quantized_dit(target, tmp_path, key, "cpu")
    cache.save_quantized_dit(decoder, tmp_path, key, {})
    cache.save_quantized_dit(target, tmp_path, key, {})
    assert cache.load_quantized_dit(target, tmp_path, key, torch.device("cpu"))
    assert not target.proj_out.training
    x: torch.Tensor = torch.randn(1, 24, 1, 2, 2)
    assert torch.equal(target(x), decoder(x))
    (tmp_path / key / "COMPLETE").unlink()
    assert not cache.load_quantized_dit(target, tmp_path, key, "cpu")


def test_reject_wrong_model_before_mutation(tmp_path: Path) -> None:
    key: str = cache.cache_key("decoder", None, {}, None)
    cache.save_quantized_dit(nn.Sequential(Mxfp8Linear(nn.Linear(64, 32))), tmp_path, key, {})
    target: nn.Sequential = nn.Sequential(nn.Linear(64, 16))
    with pytest.raises(ValueError, match="Incompatible tensor"):
        cache.load_quantized_dit(target, tmp_path, key, "cpu")
    assert isinstance(target[0], nn.Linear)


def test_failed_save_does_not_publish(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key: str = cache.cache_key("dit", None, {}, None)
    monkeypatch.setattr(cache, "MAX_SHARD_BYTES", 1024)
    with pytest.raises(ValueError, match="too large"):
        cache.save_quantized_dit(nn.Sequential(nn.Linear(8, 8), nn.Linear(64, 64)), tmp_path, key, {})
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="Invalid cache key"):
        cache.load_quantized_dit(nn.Identity(), tmp_path, "../bad", "cpu")
