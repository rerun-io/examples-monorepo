"""Stream Memor camera poses and aligned RGB-D frames to Rerun."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rerun as rr
import torch
from jaxtyping import Float32, UInt8
from numpy import ndarray
from simplecv.rerun_log_utils import RerunTyroConfig
from torch import Tensor

from monopriors.apis.multiview_calibration import load_rgb_images
from monopriors.models.multiview.multiview_model import MultiviewModelPredictions, preprocess_images
from monopriors.models.multiview.multiview_predictor import ImagePreprocessingMode, MemorBackend, MultiviewPredictorConfig


@dataclass(frozen=True, slots=True)
class MemorStreamingConfig:
    image_dir: Path
    """Directory of RGB frames in lexicographic order."""
    initial_chunk: int = 4
    """Number of views used to build scene memory."""
    stream_chunk: int = 2
    """Number of views to append per update."""
    max_frames: int | None = None
    """Stop after this many frames."""
    preprocessing_mode: ImagePreprocessingMode = "crop"
    """How to fit images to the Memor input grid."""
    predictor_config: MultiviewPredictorConfig = field(default_factory=lambda: MultiviewPredictorConfig(model_name="memor"))
    """Memor model and device settings."""
    rr_config: RerunTyroConfig = field(default_factory=RerunTyroConfig)
    """Rerun viewer and recording options."""

    def __post_init__(self) -> None:
        if self.initial_chunk < 1 or self.stream_chunk < 1:
            raise ValueError("initial_chunk and stream_chunk must be at least 1")
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError("max_frames must be at least 1")
        if self.predictor_config.model_name != "memor":
            raise ValueError("Streaming requires the memor backend")


def _log_views(images: Float32[Tensor, "n 3 h w"], predictions: MultiviewModelPredictions, offset: int) -> None:
    rgb: UInt8[ndarray, "n h w 3"] = (images.permute(0, 2, 3, 1).numpy(force=True) * 255).round().astype(np.uint8)
    for i, (frame, pose, intrinsic, depth) in enumerate(
        zip(rgb, predictions.cam_T_world_b34[0], predictions.intrinsic[0], predictions.depth[0], strict=True)
    ):
        rr.set_time("frame_index", sequence=offset + i)
        rr.log("world/camera", rr.Transform3D(mat3x3=pose[:, :3], translation=pose[:, 3], relation=rr.TransformRelation.ChildFromParent))
        rr.log("world/camera/image", rr.Pinhole(image_from_camera=intrinsic, resolution=[frame.shape[1], frame.shape[0]]))
        rr.log("world/camera/image/rgb", rr.Image(frame))
        rr.log("world/camera/image/depth", rr.DepthImage(depth[..., 0], meter=1.0))


@torch.inference_mode()
def run_memor_streaming(config: MemorStreamingConfig, *, backend: MemorBackend | None = None) -> int:
    """Decode each view once in the first camera's coordinate system."""
    paths: list[Path] = sorted(path for path in config.image_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.is_file())[
        : config.max_frames
    ]
    if not paths:
        raise ValueError(f"No RGB images found in {config.image_dir}")
    settings: MultiviewPredictorConfig = config.predictor_config
    images: Float32[Tensor, "n 3 h w"] = preprocess_images(
        load_rgb_images(paths), mode=config.preprocessing_mode, target_size=MemorBackend.input_size, patch_size=MemorBackend.patch_size
    ).images
    model: MemorBackend = backend if backend is not None else MemorBackend(settings)
    initial = images[: config.initial_chunk]
    try:
        with model.start_stream(initial.to(settings.device), settings) as memory:
            # start_stream builds memory without decoding the initial views.
            _log_views(initial, model._decode(memory, settings), 0)
            for offset in range(len(initial), len(paths), config.stream_chunk):
                chunk = images[offset : offset + config.stream_chunk]
                predictions = model.extend_and_decode(memory, chunk.to(settings.device), settings)
                _log_views(chunk, predictions, offset)
    finally:
        if backend is None:
            model.close()
    return len(paths)


def main(config: MemorStreamingConfig) -> None:
    try:
        run_memor_streaming(config)
    finally:
        config.rr_config.rec_stream.flush()
