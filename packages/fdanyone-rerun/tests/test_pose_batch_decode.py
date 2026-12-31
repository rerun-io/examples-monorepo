"""Each skeleton is drawn and encoded alone, into its own camera's feature (CPU, fake drawing and encoder)."""

from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Any, cast

import pytest
import torch

from fdanyone.model import conditioning as pose_conditioning


@dataclass(frozen=True)
class _Skeleton:
    path: Path
    primitives: tuple = ((),) * 4
    crop: object = None


@dataclass(frozen=True)
class _Crop:
    output_height: int = 2
    output_width: int = 2


@dataclass(frozen=True)
class _Conditioning:
    target_skeletons: tuple[_Skeleton, ...]

    def prepare_skeleton(self, skeleton: _Skeleton, _device: str, out: torch.Tensor) -> None:
        out.fill_(float(skeleton.path.stem))


def test_each_skeleton_is_encoded_alone_into_its_own_feature(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pose_conditioning, "POSE_FEATURE_SHAPE", (3, 5, 2, 2))
    seen: list[tuple[int, ...]] = []

    class Encoder:
        temporal_prefix = 1

        def __call__(self, video: torch.Tensor) -> torch.Tensor:
            seen.append(tuple(video.shape))
            return video * 2

    skeletons = tuple(_Skeleton(Path(f"{index}.mp4"), crop=_Crop()) for index in range(5))
    features = torch.empty((6, 3, 5, 2, 2), dtype=torch.bfloat16)
    # The fakes stand in for the job's collaborators by duck typing. The null view comes in the middle: it leaves no trace.
    jobs = [(cast(Any, skeleton), features[index]) for index, skeleton in enumerate(skeletons)]
    jobs.insert(2, (None, features[5]))
    conditioning = cast(Any, _Conditioning(skeletons))

    pose_conditioning._encode_skeletons(jobs, pose_encoder=Encoder(), conditioning=conditioning, device="cpu", stopped=Event())

    assert seen == [(1, 3, 5, 2, 2)] * 6  # one view a call: six would want 20 GB
    for index in range(5):
        assert torch.all(features[index] == 2 * index)
    assert torch.all(features[5] == -2)

    stopped = Event()
    stopped.set()
    pose_conditioning._encode_skeletons(jobs, pose_encoder=Encoder(), conditioning=conditioning, device="cpu", stopped=stopped)
    assert len(seen) == 6
