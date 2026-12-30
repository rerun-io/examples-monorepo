"""The outpainting run with stand-ins for the models: what H3 is told, and what comes out."""

import gc
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
import torch
from minimax_h3.denoise import Prompt
from minimax_h3.layout import Condition, video_length
from minimax_h3.model import H3

from h3_edit import outpaint as module
from h3_edit.canvas import Margins
from h3_edit.outpaint import Part, Settings, observed_tokens, outpaint


class FakeVae:
    """One latent frame holds the mean colour of its cells' first frame; decoding repeats it."""

    device: torch.device = torch.device("cpu")

    @contextmanager
    def on_gpu(self) -> Iterator[None]:
        yield

    def encode(self, frames: torch.Tensor, drop_tail: bool = True) -> torch.Tensor:
        pixels: torch.Tensor = frames.float() / (255 if frames.dtype == torch.uint8 else 1)
        cells: torch.Tensor = torch.nn.functional.avg_pool2d(pixels, 16)
        first: list[int] = [clip * 17 + frame for clip in range(len(frames) // 17 + 1) for frame in (0, 1, 5, 9, 13)]
        return cells[[frame for frame in first if frame < len(frames)]].transpose(0, 1).repeat(8, 1, 1, 1)

    def round_trip(self, latents: torch.Tensor, first: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        clip: int = first // 5
        spans: list[int] = [1, 4, 4, 4, 4]
        frames: torch.Tensor = torch.cat([latents[:3, [t]].expand(-1, spans[t % 5], -1, -1) for t in range(clip * 5, latents.shape[1])], dim=1)
        pixels: torch.Tensor = frames.transpose(0, 1).repeat_interleave(16, 2).repeat_interleave(16, 3)
        return pixels, latents[:, first:]


class FakeH3(H3):
    """Remembers what it is asked."""

    def __init__(self) -> None:
        self.vae: Any = FakeVae()
        self.transformer: None = None
        self.pictures: list[torch.Size] = []

    def read(self, prompt: str, pictures: list[Any]) -> Prompt:
        self.pictures += [picture.shape for picture in pictures]
        return Prompt(torch.zeros(1, 1, 4), torch.ones(1, dtype=torch.long))


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """H3 draws mid grey everywhere, and keeps what it must keep."""
    seen: list[dict[str, Any]] = []

    def fake(_transformer: None, _prompt: Prompt, conditions: list[Condition], frames: int, noise: Any, _steps: Any, known: Any, on_step: Any) -> Any:
        seen.append({"conditions": conditions, "frames": frames, "known": known, "noise": noise})
        on_step(1, 1)
        return torch.where(known.keep[None], known.latents, torch.full_like(known.latents, 0.5)), noise.audio

    monkeypatch.setattr(module, "denoise", fake)
    return seen


def test_the_result_has_the_asked_size_and_the_sources_pixels(calls: list[dict[str, Any]]) -> None:
    source: torch.Tensor = torch.randint(0, 256, (100, 3, 160, 192), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    h3: FakeH3 = FakeH3()
    settings: Settings = Settings(window=56, max_pixels=10**6, small_pixels=0)
    parts: list[Part] = list(outpaint(h3, source, Margins(40, 0, 70, 10), "a street", seed=1, settings=settings))
    video: torch.Tensor = torch.cat([part.frames for part in parts])
    assert video.shape == (100, 3, 170, 302)
    assert [part.start for part in parts] == [0, *torch.tensor([len(part.frames) for part in parts]).cumsum(0)[:-1].tolist()]
    inside: torch.Tensor = video[:, :, :140, 40 + 16 : 40 + 192 - 16]  # the fade is 16 drawn pixels, 18 of these
    assert torch.equal(inside, source[:, :, :140, 16:176])
    assert len(calls) == len(h3.pictures) > 1 and h3.pictures[0] == (144, 192, 3)  # at the size that H3 draws


def test_each_window_knows_the_source_and_the_window_before(calls: list[dict[str, Any]]) -> None:
    source: torch.Tensor = torch.full((100, 3, 160, 192), 255, dtype=torch.uint8)
    h3: FakeH3 = FakeH3()
    settings: Settings = Settings(window=56, repeat_known=True, max_pixels=10**6, small_pixels=0)
    list(outpaint(h3, source, Margins(40, 0, 70, 0), "", seed=1, settings=settings))
    first, second = calls[0], calls[1]
    # 40 px are 3 cells (2.5, made odd), 70 px are 5; the source keeps 1 cell free next to them
    assert first["known"].keep.shape == (17, 10, 20)
    assert first["known"].keep[0, 0].nonzero().flatten().tolist() == list(range(4, 14))
    assert len(first["conditions"]) == 1
    assert (first["conditions"][0].left, first["conditions"][0].top) == (4, 0)
    assert first["conditions"][0].latents.shape == (24, 17, 10, 10)
    # 22 frames are finished: 7 latent frames of the whole canvas
    assert second["known"].keep[:7].all() and not second["known"].keep[7].all()
    assert second["known"].latents[0, 0, 0, 0] == 0.5 and second["known"].latents[0, 0, 0, 5] == 1.0
    assert second["conditions"][1].latents.shape == (24, 7, 10, 20)
    # the noise is one long draw, so an overlap has the same noise in both windows
    assert torch.equal(first["noise"].video[:, 10:], second["noise"].video[:, :7])


def test_frames_that_only_fill_the_last_window_are_not_known() -> None:
    assert observed_tokens(621, video_length(634)) == 183  # the reference's own number
    assert observed_tokens(22, 7) == 7
    assert observed_tokens(18, 7) == 6


def test_a_finished_part_leaves_nothing_on_the_gpu(calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> None:
    """While the part is written, and while the run waits for its next turn, other programs have the card."""
    decoded: list[weakref.ref[torch.Tensor]] = []
    plain: Any = FakeVae.round_trip

    def seen(self: FakeVae, latents: torch.Tensor, first: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        frames, again = plain(self, latents, first)
        frames = frames.clone()
        decoded.append(weakref.ref(frames))
        return frames, again

    monkeypatch.setattr(FakeVae, "round_trip", seen)
    source: torch.Tensor = torch.full((100, 3, 160, 192), 255, dtype=torch.uint8)
    run: Iterator[Part] = outpaint(FakeH3(), source, Margins(40, 0, 70, 0), "", seed=1, settings=Settings(window=56, max_pixels=10**6, small_pixels=0))
    next(run)
    gc.collect()
    assert len(decoded) == 1 and decoded[0]() is None
