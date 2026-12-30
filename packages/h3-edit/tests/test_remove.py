"""Person removal without the models: windows, the green video, pasting back, and what H3 is told."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest
import torch
from minimax_h3.denoise import Prompt
from minimax_h3.layout import video_length
from minimax_h3.model import H3

from h3_edit import remove as module
from h3_edit.remove import WorkSize, fill_holes, green_frames, grown, removal_starts, remove_person, work_size


def test_the_references_windows() -> None:
    assert removal_starts(124) == [0, 21, 42, 63, 84, 102]
    assert removal_starts(22) == removal_starts(5) == [0]
    for frames in (22, 23, 38, 39, 41, 43, 44, 64, 241):
        starts: list[int] = removal_starts(frames)
        covered: set[int] = {frame for start in starts for frame in range(start, start + 22)}
        assert covered >= set(range(frames))  # a second window can go past the end: it needs 17 finished frames before it
        assert all(17 <= later <= earlier + 21 for earlier, later in zip(starts, starts[1:], strict=False))


def test_a_mask_grows_by_a_square() -> None:
    mask: torch.Tensor = torch.zeros(2, 11, 11, dtype=torch.bool)
    mask[:, 5, 5] = True
    assert grown(mask, 1).sum(dim=(1, 2)).tolist() == [9, 9]
    assert grown(mask, 5).all()


def test_the_person_turns_pure_green_and_nothing_else_changes() -> None:
    frames: torch.Tensor = torch.randint(0, 200, (2, 3, 8, 8), dtype=torch.uint8)
    hole: torch.Tensor = torch.zeros(2, 8, 8, dtype=torch.bool)
    hole[:, 2:4, 2:4] = True
    green: torch.Tensor = green_frames(frames, hole)
    assert green[0, :, 2, 2].tolist() == [0, 255, 0]
    outside: torch.Tensor = ~hole[:, None].expand_as(frames)
    assert torch.equal(green[outside], frames[outside])


@pytest.mark.parametrize(("size", "expected"), [((1280, 720), (1280, 736, 1.0)), ((854, 480), (864, 480, 1.0)), ((640, 704), (640, 704, 1.0))])
def test_a_video_that_fits_is_only_padded(size: tuple[int, int], expected: tuple[int, int, float]) -> None:
    work: WorkSize = work_size(size)
    assert (work.width, work.height, work.inner_width / size[0]) == expected


def test_a_large_video_is_made_smaller() -> None:
    work: WorkSize = work_size((3840, 2160))
    assert work.width % 32 == work.height % 32 == 0 and work.width * work.height <= 1.06 * 768 * 1344
    assert work.inner_width / work.inner_height == pytest.approx(16 / 9, rel=0.003)


@pytest.mark.parametrize("size", [(640, 16), (16, 640), (60000, 40)])
def test_a_video_that_is_too_narrow_is_refused(size: tuple[int, int]) -> None:
    """Its mirrored border would be wider than itself."""
    with pytest.raises(ValueError, match="narrow"):
        work_size(size)
    assert work_size((640, 32)).height == 32


def test_a_smooth_error_is_continued_into_the_hole() -> None:
    ys, xs = torch.meshgrid(torch.linspace(0, 1, 96), torch.linspace(0, 1, 128), indexing="ij")
    error: torch.Tensor = (0.07 * xs - 0.03 * ys)[None, None].expand(1, 3, -1, -1)
    valid: torch.Tensor = torch.ones(1, 1, 96, 128)
    valid[:, :, 30:70, 40:90] = 0
    filled: torch.Tensor = fill_holes(error * valid, valid)
    assert (filled - error).abs().max() < 0.012  # of up to 0.07
    assert torch.equal(filled[valid.expand_as(filled) == 1], error[valid.expand_as(error) == 1])


class FakeVae:
    device: torch.device = torch.device("cpu")

    @contextmanager
    def on_gpu(self) -> Iterator[None]:
        yield

    def encode(self, frames: torch.Tensor, drop_tail: bool = True) -> torch.Tensor:
        tokens: int = 1 if len(frames) == 1 else 5 if len(frames) == 17 else video_length(len(frames))
        return torch.full((24, tokens, frames.shape[2] // 16, frames.shape[3] // 16), float(frames.float().mean()))

    def decode(self, latents: torch.Tensor) -> Iterator[torch.Tensor]:
        frames: int = (latents.shape[1] - 2) // 5 * 17 + 5
        yield torch.full((frames, 3, latents.shape[2] * 16, latents.shape[3] * 16), 0.5)


class FakeH3(H3):
    def __init__(self) -> None:
        self.vae: Any = FakeVae()
        self.transformer: None = None
        self.read_calls: list[tuple[int, int]] = []

    def read(self, prompt: str, pictures: list[Any], video: Any = None, sounds: int = 0) -> Prompt:
        assert sounds == 0
        self.read_calls.append((len(pictures), len(video)))
        return Prompt(torch.zeros(1, 1, 4), torch.ones(1, dtype=torch.long))


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    def fake(_transformer: None, _prompt: Prompt, conditions: Any, frames: int, noise: Any, _steps: Any, seed: int, on_step: Any) -> Any:
        seen.append({"conditions": [(c.frame, c.latents.shape[1]) for c in conditions], "frames": frames, "seed": seed})
        on_step(1, 1)
        return noise.video, noise.audio

    monkeypatch.setattr(module, "denoise", fake)
    return seen


def test_every_byte_outside_the_mask_is_the_sources(calls: list[dict[str, Any]]) -> None:
    source: torch.Tensor = torch.randint(100, 156, (50, 3, 90, 130), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    mask: torch.Tensor = torch.zeros(50, 90, 130, dtype=torch.bool)
    mask[:, 30:60, 40:70] = True
    h3: Any = FakeH3()
    parts = list(remove_person(h3, source, mask, seed=3))
    video: torch.Tensor = torch.cat([part.frames for part in parts])
    assert video.shape == source.shape and [part.start for part in parts] == [0, 22, 43]
    outside: torch.Tensor = ~grown(mask, 5)[:, None].expand_as(source)
    assert torch.equal(video[outside], source[outside])
    assert video[:, :, 45, 55].float().sub(127.5).abs().max() < 12  # H3's grey, in the tone of its surroundings
    # the green clip alone first; then 17 frames of history, the boundary frame, and the green clip
    assert calls[0]["conditions"] == [(0.0, 7)]
    assert calls[1]["conditions"] == [(-17.0, 5), (0.0, 1), (0.0, 7)]
    assert [call["seed"] for call in calls] == [3, 4, 5]
    assert h3.read_calls == [(0, 22), (1, 22), (1, 22)]


def test_another_person_beside_the_mask_stays(calls: list[dict[str, Any]]) -> None:
    source: torch.Tensor = torch.randint(100, 156, (22, 3, 64, 64), dtype=torch.uint8)
    mask, keep = torch.zeros(2, 22, 64, 64, dtype=torch.bool)
    mask[:, 20:40, 10:30] = True
    keep[:, 20:40, 30:50] = True
    video: torch.Tensor = torch.cat([part.frames for part in remove_person(FakeH3(), source, mask, seed=0, keep=keep)])
    assert len(calls) == 1
    kept: torch.Tensor = keep[:, None].expand_as(source)
    assert torch.equal(video[kept], source[kept]) and not torch.equal(video, source)


def test_windows_without_the_person_are_copied(calls: list[dict[str, Any]]) -> None:
    source: torch.Tensor = torch.randint(0, 256, (64, 3, 64, 64), dtype=torch.uint8)
    mask: torch.Tensor = torch.zeros(64, 64, 64, dtype=torch.bool)
    mask[50:, 20:40, 20:40] = True
    video: torch.Tensor = torch.cat([part.frames for part in remove_person(FakeH3(), source, mask, seed=0)])
    assert len(calls) == 1  # only the last window
    assert calls[0]["conditions"][0] == (-17.0, 5)  # with the source before it as its history
    assert torch.equal(video[:50], source[:50])


def test_a_mask_of_another_size_is_an_error() -> None:
    with pytest.raises(ValueError, match="mask"):
        next(remove_person(FakeH3(), torch.zeros(5, 3, 64, 64, dtype=torch.uint8), torch.zeros(4, 64, 64, dtype=torch.bool), seed=0))
