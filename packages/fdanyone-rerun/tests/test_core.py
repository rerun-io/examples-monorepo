"""The run core: view layouts and the observers attached to upstream (the STEP_HOOKS seam of fdanyone.model.denoise)."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
import torch

from fdanyone.errors import FourDAnyoneError
from fdanyone_rerun.core import RunConfig, StageRecord, ViewLayout, observers


@pytest.mark.parametrize(
    ("layout", "num_views"),
    [(ViewLayout(), 6), (ViewLayout(views_per_layer=24), 24), (ViewLayout(views_per_layer=16, layer_pitches=(-10, 15, 35)), 48)],
)
def test_layout_counts_views_across_rings(layout: ViewLayout, num_views: int) -> None:
    assert layout.num_views == num_views


@pytest.mark.parametrize(
    ("layout", "run", "message"),
    [
        ({"views_per_layer": 16}, {}, "divisible by 6"),  # one 16-view ring: upstream groups views by six
        ({"views_per_layer": 4}, {}, "divisible by 6"),
        ({"layer_pitches": (99,)}, {}, "between -15 and 45"),
        ({"layer_pitches": (15, 15)}, {}, "duplicates"),
        ({"yaw_span": 0}, {}, "yaw_span"),
        ({}, {"seed": -1}, "seed"),
        ({}, {"start_time": -1.0}, "start_time"),
    ],
)
def test_invalid_runs_are_rejected_when_configured(layout: dict, run: dict, message: str) -> None:
    with pytest.raises(FourDAnyoneError, match=message):
        RunConfig(layout=ViewLayout(**layout), **run)


def test_the_segment_id_names_the_clip_views_seed_and_run() -> None:
    assert RunConfig(video=Path("/clips/Pexels 2785536.mp4"), seed=7, run_id="0a1b2c").segment == "pexels-2785536__v06-seed7-0a1b2c"
    assert RunConfig(clip="jump", layout=ViewLayout(views_per_layer=18), run_id="0a1b2c").segment == "jump__v18-seed42-0a1b2c"
    assert RunConfig().run_id != RunConfig().run_id, "every run is its own segment"
    with pytest.raises(ValueError, match="run id"):
        RunConfig(run_id="nothex")


class _Scheduler:
    def __init__(self) -> None:
        self.sigmas: torch.Tensor = torch.tensor([0.9, 0.5])
        self.timesteps: torch.Tensor = self.sigmas * 1000.0

    def step(self, prediction: torch.Tensor, _timestep: torch.Tensor, latents: torch.Tensor) -> torch.Tensor:
        return latents - 0.4 * prediction


class _Model:
    def __call__(self, **inputs: torch.Tensor) -> torch.Tensor:
        return torch.full_like(inputs["x"], 2.0)


@dataclass
class _Denoiser:
    model: _Model
    scheduler: _Scheduler
    dtype: torch.dtype = torch.float32


def _step(view_indices: tuple[int, ...] | None) -> torch.Tensor:
    from fdanyone.model.denoise import denoise_group
    from fdanyone.model.loader import Denoiser  # noqa: F401 (named by the cast)

    latents: torch.Tensor = torch.ones(2, 3)
    empty: torch.Tensor = torch.zeros(1)
    # A duck-typed stand-in for upstream's Denoiser: model, scheduler, dtype.
    denoiser = cast("Denoiser", _Denoiser(_Model(), _Scheduler()))
    return denoise_group(denoiser, latents, empty, empty, empty, empty, 0, view_indices=view_indices)


def test_step_hook_sees_the_clean_estimate_and_views() -> None:
    seen: list[tuple[int, tuple[int, ...] | None, torch.Tensor]] = []
    with observers(None, lambda step, views, clean: seen.append((step, views, clean))):
        stepped: torch.Tensor = _step((3, 4))
    assert torch.allclose(stepped, torch.full((2, 3), 0.2))
    assert len(seen) == 1
    step, views, clean = seen[0]
    assert (step, views) == (0, (3, 4))
    # x_0 = x_t - sigma * prediction = 1 - 0.9 * 2
    assert torch.allclose(clean, torch.full((2, 3), -0.8))


def test_observers_detach_after_an_error() -> None:
    from fdanyone.model.denoise import STEP_HOOKS

    stages: list[tuple[str, float, object]] = []
    progress: logging.Logger = logging.getLogger("fdanyone.progress")
    with pytest.raises(RuntimeError), observers(lambda label, fraction, record: stages.append((label, fraction, record)), lambda *_: None):
        progress.info("Recovering human motion with GVHMR", extra={"fraction": 0.15})
        raise RuntimeError("stop")
    progress.info("after", extra={"fraction": 1.0})
    assert stages == [("Recovering human motion with GVHMR", 0.15, StageRecord())]
    assert STEP_HOOKS == []


def test_the_frames_of_many_views_wait_in_host_memory_when_all_of_them_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A finished view's frames: one group stays where the decoder made them; more would fill the GPU before the run ends."""
    from fdanyone_rerun import core

    frames = torch.zeros((2, 4, 4, 3), dtype=torch.uint8)
    assert core._frame_keeper(6)(frames) is frames
    monkeypatch.setattr(core, "available_bytes", lambda: core.SPARE_BYTES + 48 * frames.nbytes)
    keep = core._frame_keeper(48)
    kept = keep(frames)
    monkeypatch.setattr(core, "available_bytes", lambda: core.SPARE_BYTES)
    assert kept is not None and torch.equal(kept, frames) and keep(frames) is not None, "the first view decides for all"
    assert core._frame_keeper(48)(frames) is None, "too little RAM: the views' MP4s are what is left"
