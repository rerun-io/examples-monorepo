"""Removing a person from a file: the masks, the run, and the H3 that both tools share."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import rerun as rr
import torch
from minimax_h3.model import H3

from h3_edit import models as models_module
from h3_edit import parts as parts_module
from h3_edit.apis import remove as remove_api
from h3_edit.apis.remove import RemoveConfig
from h3_edit.models import Models
from h3_edit.parts import Part
from h3_edit.video import VideoWriter, read_video


class FakeH3(H3):
    def __init__(self, files: Any, loras: Any) -> None:
        self.tasks: list[str] = [files.task]

    def use(self, files: Any, loras: Any) -> None:
        self.tasks.append(files.task)


def test_both_tools_share_one_h3(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(models_module, "H3", FakeH3)
    monkeypatch.setattr(models_module, "require_free_ram", lambda: None)
    models: Models = Models()
    assert not models.loaded
    first: Any = models.painter
    assert models.remover is first and first.tasks == ["fl2va", "ref2va"]
    assert models.loaded


def white_box(path: Path, frames: int, box: slice) -> Path:
    picture: torch.Tensor = torch.zeros(frames, 3, 64, 96, dtype=torch.uint8)
    picture[:, :, box, box] = 255
    with VideoWriter(path, (96, 64), fps=24.0) as writer:
        writer.write(picture)
    return path


def test_a_removal_reads_the_mask_and_writes_the_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[torch.Tensor] = []

    def fake(_h3: Any, source: torch.Tensor, mask: torch.Tensor, seed: int, keep: torch.Tensor, on_stage: Any) -> Iterator[Part]:
        seen.append(mask)
        yield Part(0, source[:20])
        yield Part(20, source[20:])

    monkeypatch.setattr(models_module, "H3", FakeH3)
    monkeypatch.setattr(models_module, "require_free_ram", lambda: None)
    monkeypatch.setattr(parts_module, "free_gpu_gb", lambda: 30.0)
    monkeypatch.setattr(remove_api, "remove_person", fake)
    monkeypatch.setattr(remove_api, "fetch", lambda *_: None)
    clip, mask = white_box(tmp_path / "in.mp4", 30, slice(0, 64)), white_box(tmp_path / "mask.mp4", 30, slice(16, 48))
    config: RemoveConfig = RemoveConfig(clip, mask, view="moving", output_dir=tmp_path / "out")
    monkeypatch.setattr(remove_api, "with_shadow", lambda _video, person, _others, _on_stage: person | (torch.arange(64) >= 60)[:, None])
    with rr.RecordingStream("test"):
        path: Path = remove_api.run(config, Models(), lambda _line: None)
        remove_api.run(replace(config, shadow=True), Models(), lambda _line: None)
    assert read_video(path).frames.shape == (30, 3, 64, 96)
    assert seen[0].shape == (30, 64, 96) and seen[0][:, 16:48, 16:48].all() and seen[0].sum() == 30 * 32 * 32
    assert seen[1][:, 60:].all() and seen[1].sum() == seen[0].sum() + 30 * 4 * 96


def test_a_mask_of_another_length_is_an_error(tmp_path: Path) -> None:
    clip, mask = white_box(tmp_path / "in.mp4", 30, slice(0, 64)), white_box(tmp_path / "mask.mp4", 29, slice(16, 48))
    with pytest.raises(ValueError, match="The mask has.*29"):
        remove_api.run(RemoveConfig(clip, mask, output_dir=tmp_path), Models(), lambda _line: None)


def test_a_fixed_camera_needs_no_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A white square passes in front of a grey room: every place is seen at some time. The plate has its own step for shadows."""
    monkeypatch.setattr(remove_api, "with_shadow", lambda *_: pytest.fail("SAM 3 is not needed here"))
    video: torch.Tensor = torch.full((40, 3, 64, 96), 90, dtype=torch.uint8)
    video[:, :, ::8] = 140
    mask: torch.Tensor = torch.zeros_like(video)
    for index in range(40):
        video[index, :, 20:40, 2 * index : 2 * index + 12] = 255
        mask[index, :, 20:40, 2 * index : 2 * index + 12] = 255
    for name, frames in (("in", video), ("mask", mask)):
        with VideoWriter(tmp_path / f"{name}.mp4", (96, 64), fps=24.0) as writer:
            writer.write(frames)
    models: Models = Models()
    lines: list[str] = []
    with rr.RecordingStream("test"):
        path: Path = remove_api.run(RemoveConfig(tmp_path / "in.mp4", tmp_path / "mask.mp4", output_dir=tmp_path, shadow=True), models, lines.append)
    assert not models.loaded and any("stands still" in line for line in lines)
    assert read_video(path).frames.max() < 170


def test_one_source_of_masks(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="either"):
        RemoveConfig(tmp_path / "in.mp4").masks(5)
    with pytest.raises(ValueError, match="either"):
        RemoveConfig(tmp_path / "in.mp4", tmp_path / "m.mp4", tmp_path / "l.rrd").masks(5)
