"""The skeleton drawn on the GPU, and its CPU reference, are main's renderer pixel for pixel (``fixtures/skeleton_oracle.rrd``:
the base renderer's frames, frozen before the rewrite) at a fractional and an exact-2x area scale."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from rerun.chunk import RrdReader

from fdanyone.skeleton.renderer import goliath40_primitives, rasterize_primitives, render_goliath40, render_size

ORACLE: Path = Path(__file__).parent / "fixtures" / "skeleton_oracle.rrd"
"""Main's (d09a1d356) ``render_goliath40`` output for :func:`frame_inputs` at each of ``CASES``, as PNG ``EncodedImage`` s."""
CASES: dict[str, tuple[int, int]] = {"fractional": (960, 540), "half": (1024, 576)}
"""Output sizes: drawn at 2048x1152, then area-downscaled by 2.13 (OpenCV's fractional path) and by exactly 2 (its 2x path)."""


def frame_inputs() -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Three frames of keypoints on a 2160x3840 canvas: one with points behind the camera, one with coincident link
    ends (a degenerate link draws a disc), one with a body scale small enough to hit the minimum line width."""
    generator: np.random.Generator = np.random.default_rng(0)
    frames: list[tuple[np.ndarray, np.ndarray, float]] = []
    for scale in (1500.0, 900.0, 120.0):
        xy: np.ndarray = np.stack([generator.uniform(300, 1900, 70), generator.uniform(400, 3500, 70)], 1)
        depth: np.ndarray = generator.uniform(1.5, 4.0, 70)
        frames.append((xy, depth, scale))
    frames[0][1][[3, 17, 40]] = -1.0
    frames[1][0][11] = frames[1][0][13]  # left knee on the left ankle: their link collapses to a disc
    return frames

SIZES: dict[str, int] = {"canvas_height": 3840, "canvas_width": 2160}


def _oracle() -> dict[str, np.ndarray]:
    """``/<case>/<frame>`` -> the base renderer's RGB frame."""
    frames: dict[str, np.ndarray] = {}
    for chunk in RrdReader(ORACLE).stream():
        batch = chunk.to_record_batch()
        if "EncodedImage:blob" in batch.schema.names:
            blob: bytes = bytes(batch.column("EncodedImage:blob").to_pylist()[0][0])
            bgr = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
            assert bgr is not None, f"{chunk.entity_path}: not a PNG"
            frames[str(chunk.entity_path)] = bgr[..., ::-1]
    return frames


@pytest.mark.parametrize("case", CASES)
def test_the_cpu_reference_is_the_base_renderer(case: str) -> None:
    oracle = _oracle()
    height, width = CASES[case]
    for index, (xy, depth, scale) in enumerate(frame_inputs()):
        ours = render_goliath40(xy, depth, np.ones(70, np.float32), **SIZES, output_height=height, output_width=width, body_scale_px=scale)
        np.testing.assert_array_equal(ours, oracle[f"/{case}/{index}"])


@pytest.mark.integration
@pytest.mark.parametrize("case", CASES)
def test_the_gpu_skeleton_is_the_base_renderer(case: str) -> None:
    from fdanyone.skeleton.gpu_render import rasterize, render_skeleton_video

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA (Triton)")
    oracle = _oracle()
    height, width = CASES[case]
    inputs = frame_inputs()
    primitives = [goliath40_primitives(xy, depth, np.ones(70, np.float32), **SIZES, output_height=height, output_width=width, body_scale_px=scale) for xy, depth, scale in inputs]
    render_height, render_width = render_size(height, width)
    canvas: np.ndarray = rasterize(primitives, render_height, render_width, torch.device("cuda")).cpu().numpy()
    np.testing.assert_array_equal(canvas, np.stack([rasterize_primitives(frame, render_height, render_width) for frame in primitives]))
    video: np.ndarray = render_skeleton_video(primitives, height, width, torch.device("cuda")).cpu().numpy()
    np.testing.assert_array_equal(video, np.stack([oracle[f"/{case}/{index}"] for index in range(len(inputs))]))


def test_the_chroma_loss_is_swscales_420_trip() -> None:
    """``chroma_420`` stands in for upstream's rgb24 -> yuv420p -> rgb24 (PyAV/swscale) before x264: within 2 levels on
    the skeleton's pixels (lossless drawings are 8 away)."""
    import av

    from fdanyone.skeleton.gpu_render import chroma_420

    xy, depth, scale = frame_inputs()[0]
    rgb = render_goliath40(xy, depth, np.ones(70, np.float32), **SIZES, output_height=960, output_width=540, body_scale_px=scale)
    swscale: np.ndarray = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p").to_ndarray(format="rgb24").astype(int)
    on: np.ndarray = rgb.any(-1) | swscale.astype(bool).any(-1)
    ours: np.ndarray = chroma_420(torch.from_numpy(rgb)[None])[0].numpy().astype(int)
    assert np.abs(ours - swscale)[on].mean() < 2.0 < np.abs(rgb.astype(int) - swscale)[on].mean()
