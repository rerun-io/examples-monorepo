"""The fast route decodes extra views in one batch with its configured parameters, with or without the timing hook."""

from typing import Any

import pytest
import torch
from diffsynth.pipelines import minimax_h3_nvs as nvs_mod

from viewnext_rerun.runtime import fast_route


class FakePipe:
    def __init__(self) -> None:
        self.video_vae: Any = type("Vae", (), {})()
        self.loaded: list[list[str]] = []

    def load_models_to_device(self, names: list[str]) -> None:
        self.loaded.append(names)

    def vae_output_to_image(self, pixels: torch.Tensor, **_kwargs: Any) -> torch.Tensor:
        return pixels


class FakeNvs:
    def __init__(self) -> None:
        self.pipe = FakePipe()


def upstream_generate(self: Any, images: list[int], c2w: list[int], intrinsics: Any, **_kwargs: Any) -> list[Any]:
    latents = [nvs_mod.decode_image_latent(self.pipe.video_vae, torch.zeros(1, 24, 1, 2, 2), tile_overlap=64) for _ in c2w[len(images) :]]
    return [*images, *latents]


@pytest.fixture
def decode_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def record(_vae: Any, latents: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        calls.append({"views": latents.shape[2], **kwargs})
        return torch.zeros(latents.shape[2], 3, 4, 4)

    monkeypatch.setattr(nvs_mod.MiniMaxH3NVSPipeline, "generate", upstream_generate)
    monkeypatch.setattr(nvs_mod, "_viewnext_batched_decode_patched", False, raising=False)
    monkeypatch.setattr(fast_route, "decode_image_latents_batched", record)
    return calls


def test_extra_views_decode_in_one_batch_with_the_configured_parameters(decode_calls: list[dict[str, Any]]) -> None:
    fast_route.patch_batched_image_decode(max_batch=8, tile_overlap=32, image_repeat=4, image_frame=3)
    nvs = FakeNvs()
    out = nvs_mod.MiniMaxH3NVSPipeline.generate(nvs, [0], [0, 1, 2, 3], None)  # pyrefly: ignore[bad-argument-type]
    assert len(out) == 4
    assert decode_calls == [{"views": 3, "max_batch": 8, "image_repeat": 4, "image_frame_index": 3, "tile_overlap": 32}]


def test_the_timing_hook_adds_time_and_leaves_the_decode_parameters_alone(decode_calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    fast_route.patch_batched_image_decode(max_batch=8, tile_overlap=32, image_repeat=4, image_frame=3)
    nvs = FakeNvs()
    app: Any = type("App", (), {"PROFILE": {}, "NVS": nvs})()
    fast_route.hook_vae_decode_profile(app)
    nvs_mod.MiniMaxH3NVSPipeline.generate(nvs, [0], [0, 1, 2, 3], None)  # pyrefly: ignore[bad-argument-type]
    assert decode_calls == [{"views": 3, "max_batch": 8, "image_repeat": 4, "image_frame_index": 3, "tile_overlap": 32}]
    assert app.PROFILE["vae_decode_s"] >= 0.0
