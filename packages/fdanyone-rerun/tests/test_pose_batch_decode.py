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


def test_inline_pose_encoder_matches_batch_and_caches_null(monkeypatch: pytest.MonkeyPatch) -> None:
    import fdanyone.skeleton.pipeline as skel_pipe
    from fdanyone.views import ViewPlan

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
    plan = ViewPlan(
        views_per_layer=6,
        layer_pitches=(15,),
        start_yaw=0,
        yaw_span=360,
        enable_rcp=True,
        enable_tcr=False,
        external_reference_count=2,
    )
    frames = torch.arange(4 * 2 * 2 * 3, dtype=torch.uint8).reshape(4, 2, 2, 3)
    rcp_frames = frames + 1
    with pose_conditioning.InlinePoseEncoder("fake.safetensors", "cpu") as inline:
        inline.record_target(frames, _Crop())
        inline.record_rcp(rcp_frames, _Crop())
        cache = inline.finalize(4, 2, 2, plan)
    # One call per target/rcp view, plus one shared null call reused across target and RCP banks.
    assert calls == [1, 1, 1]
    assert cache.target.features.shape == (1, 3, 5, 2, 2)
    assert torch.equal(cache.target.features[0, :, 0], cache.target.features[0, :, 1])
    assert cache.target.null_features.shape == (2, 3, 5, 2, 2)
    assert torch.equal(cache.target.null_features[0], cache.target.null_features[1])
    assert cache.rcp is not None and cache.rcp.features.shape == (1, 3, 5, 2, 2)
    assert torch.equal(cache.rcp.null_features[0], cache.target.null_features[0])
    assert torch.all(cache.target.null_features == -3)
