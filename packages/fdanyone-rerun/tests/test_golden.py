"""The example run against the banked reference recording (``$FDANYONE_GOLDEN_RRD``): per-view SSIM in a band.

Runs of the same code on the same kind of GPU are byte-identical (RTX 5090, 2027-01-02: three runs in one process, one in another).
The band leaves room for a library or a compiler that rounds differently, not for other maths: the step from row-wise FP8 to MXFP8
scored 0.885 (README "Goldens").
"""

import os
from collections.abc import Callable
from pathlib import Path

import av
import numpy as np
import pytest
import torch
from jaxtyping import Float32, UInt8
from numpy import ndarray
from trtkit.mxfp8 import mxfp8_works

from fdanyone_rerun.assets import PACKAGE_ROOT
from fdanyone_rerun.catalog import VIDEO_TIME, pinhole_entity
from fdanyone_rerun.outputs import read_camera_rig

pytestmark = pytest.mark.golden

GOLDEN_RRD: Path = Path(os.environ.get("FDANYONE_GOLDEN_RRD", PACKAGE_ROOT / "data" / "golden" / "example-mxfp8.rrd"))
MEAN_SSIM_MIN: float = 0.97
"""Mean over the six views, at frames 0/30/60/90/120: 0.03 below a same-code repeat, which scores 1.0."""
VIEW_SSIM_MIN: float = 0.96
"""Worst single view."""
SAMPLE_FRAMES: tuple[int, ...] = (0, 30, 60, 90, 120)


def _frames_from_mp4(path: Path) -> list[UInt8[ndarray, "h w 3"]]:
    with av.open(str(path)) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(container.streams.video[0])]


def _ssim(first: UInt8[ndarray, "h w 3"], second: UInt8[ndarray, "h w 3"]) -> float:
    from kornia.metrics import ssim

    def tensor(image: UInt8[ndarray, "h w 3"]) -> Float32[torch.Tensor, "1 3 h w"]:
        return torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255.0

    return float(ssim(tensor(first), tensor(second), window_size=11).mean())


def test_views_match_the_banked_reference(example_run: Path, rrd_video_frames: Callable[[Path, str, str], list[ndarray]]) -> None:
    if not GOLDEN_RRD.is_file():
        pytest.skip(f"needs the banked reference recording {GOLDEN_RRD} (README 'Goldens')")
    if not mxfp8_works():
        pytest.skip("the banked reference is an MXFP8 run (Blackwell); row-wise FP8 gives other pixels")
    rig = read_camera_rig(example_run)
    scores: list[float] = []
    for camera in rig.cameras:
        ours: list[UInt8[ndarray, "h w 3"]] = _frames_from_mp4(example_run / camera.video)
        reference: list[UInt8[ndarray, "h w 3"]] = rrd_video_frames(GOLDEN_RRD, f"{pinhole_entity(camera.camera_id)}/video", VIDEO_TIME)
        assert len(reference) == len(ours) == 121
        scores.append(float(np.mean([_ssim(ours[index], reference[index]) for index in SAMPLE_FRAMES])))
    print("per-view SSIM", [round(score, 4) for score in scores])
    assert float(np.mean(scores)) >= MEAN_SSIM_MIN, scores
    assert min(scores) >= VIEW_SSIM_MIN, scores
