"""The skeletons of one pose batch land in camera order, the null slot keeps its fill (CPU, fake drawing and encoder)."""

from dataclasses import dataclass
from pathlib import Path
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


class _Conditioning:
    def prepare_skeleton(self, skeleton: _Skeleton, _device: str, out: torch.Tensor) -> None:
        out.fill_(float(skeleton.path.stem))


class _Encoder:
    temporal_prefix = 1


@dataclass
class _Builder:
    stored: torch.Tensor | None = None

    def store(self, _job: object, encoded: torch.Tensor) -> None:
        self.stored = encoded


def test_batch_rows_follow_camera_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pose_conditioning, "_encode_pose_batch", lambda _encoder, batch: batch.clone())
    skeletons = tuple(_Skeleton(Path(f"{index}.mp4"), crop=_Crop()) for index in range(5))
    builder = _Builder()
    # The fakes stand in for the job's collaborators by duck typing; the job only calls the methods they define.
    job = pose_conditioning._PoseEncodingJob(
        feature_indices=(0, 1, 2, 3, 4), skeletons=cast(Any, skeletons), batch_size=6, packed_views=1, builder=cast(Any, builder)
    )

    pose_conditioning._execute_pose_job(job=job, pose_encoder=_Encoder(), conditioning=cast(Any, _Conditioning()), device="cpu")

    batch = builder.stored
    assert batch is not None and batch.shape == (6, 3, 5, 2, 2) and batch.dtype == torch.bfloat16
    for index in range(5):
        assert torch.all(batch[index] == index)
    assert torch.all(batch[5] == -1)  # the packed null slot keeps its fill, prefix included


def test_views_are_encoded_one_at_a_time_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pose_conditioning, "POSE_FEATURE_SHAPE", (3, 5, 2, 2))
    seen: list[int] = []

    def encoder(videos: torch.Tensor) -> torch.Tensor:
        seen.append(videos.shape[0])
        return videos * 2

    videos = torch.arange(6, dtype=torch.bfloat16).view(6, 1, 1, 1, 1).expand(6, 3, 5, 2, 2)

    encoded = pose_conditioning._encode_pose_batch(encoder, videos)

    assert seen == [1] * 6
    assert torch.equal(encoded, videos * 2)
    assert encoded.device.type == "cpu" and encoded.dtype == torch.bfloat16 and encoded.is_contiguous()


def test_inline_pose_encoder_matches_batch_and_caches_null(monkeypatch: pytest.MonkeyPatch) -> None:
    import fdanyone.skeleton.pipeline as skel_pipe

    monkeypatch.setattr(pose_conditioning, "POSE_FEATURE_SHAPE", (3, 5, 2, 2))
    calls: list[int] = []

    class _FakeModel:
        temporal_prefix = 1

        def to(self, _device: str) -> "_FakeModel":
            return self

        def __call__(self, videos: torch.Tensor) -> torch.Tensor:
            calls.append(int(videos.shape[0]))
            return videos * 3

    monkeypatch.setattr(pose_conditioning.InlinePoseEncoder, "_load_on_cpu", lambda _self: _FakeModel())
    monkeypatch.setattr(
        skel_pipe,
        "prepare_skeleton_frames",
        lambda frames, _crop, out: out.copy_(frames.permute(3, 0, 1, 2).to(torch.bfloat16)),
    )
    inline = pose_conditioning.InlinePoseEncoder("fake.safetensors", "cpu")
    try:
        frames = torch.arange(4 * 2 * 2 * 3, dtype=torch.uint8).reshape(4, 2, 2, 3)
        feat = inline.encode_frames(frames, _Crop())
        null_2 = inline.encode_null(4, 2, 2, packed_views=2)
        null_1 = inline.encode_null(4, 2, 2, packed_views=1)
    finally:
        inline.close()
    # One call for the view, one call for the cached null feature (reused for both packed_views=2 and 1).
    assert calls == [1, 1]
    assert feat.shape == (3, 5, 2, 2)
    assert torch.equal(feat[:, 0], feat[:, 1])  # temporal prefix repeats first frame
    assert null_2.shape == (2, 3, 5, 2, 2)
    assert torch.equal(null_2[0], null_2[1])
    assert torch.equal(null_2[0], null_1[0])
    assert torch.all(null_2 == -3)
