"""The skeleton drawn on the GPU, and its CPU reference, are main's renderer pixel for pixel (``fixtures/skeleton_oracle.rrd``:
the base renderer's frames, frozen before the rewrite) at a fractional and an exact-2x area scale."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from rerun.chunk import RrdReader
from skeleton_oracle_inputs import CASES, frame_inputs

from fdanyone.skeleton.renderer import goliath40_primitives, rasterize_primitives, render_goliath40, render_size

ORACLE: Path = Path(__file__).parent / "fixtures" / "skeleton_oracle.rrd"
SIZES: dict[str, int] = {"canvas_height": 3840, "canvas_width": 2160}


def _oracle() -> dict[str, np.ndarray]:
    """``/<case>/<frame>`` -> the base renderer's RGB frame."""
    frames: dict[str, np.ndarray] = {}
    for chunk in RrdReader(ORACLE).stream():
        batch = chunk.to_record_batch()
        if "EncodedImage:blob" in batch.schema.names:
            blob: bytes = bytes(batch.column("EncodedImage:blob").to_pylist()[0][0])
            frames[str(chunk.entity_path)] = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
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
