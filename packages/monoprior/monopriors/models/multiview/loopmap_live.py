"""Causal LoopMap inference with a bounded window of encoded RGB frames."""

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeAlias, cast

import torch
from jaxtyping import Float32, Float64, UInt8
from numpy import ndarray
from torch import Tensor

from monopriors.models.multiview.multiview_model import preprocess_images
from monopriors.models.multiview.multiview_predictor import (
    LOOPMAP_CHECKPOINT_REVISION,
    LOOPMAP_REPO_ID,
    CheckpointUnavailableError,
    ImagePreprocessingMode,
    LoopMapAccelerate,
    LoopMapMemoryEfficient,
)

if TYPE_CHECKING:
    from loopmap import LoopMapper
else:
    # Keep annotations resolvable by pytest-beartype without importing LoopMap.
    LoopMapper = object


@dataclass(frozen=True, slots=True)
class LoopMapLiveConfig:
    """Settings for one live stream."""

    window_size: int = 8
    """Maximum number of views per refinement."""
    loops: int = 4
    """Maximum number of refinement passes."""
    adaptive_stopping: bool = False
    """Stop early when LoopMap's latent state settles."""
    input_size: int = 512
    """Preprocessing target in pixels."""
    patch_size: int = 16
    """Encoder patch width in pixels."""
    accelerate: LoopMapAccelerate = "auto"
    """Compute preset used at load time."""
    memory_efficient: LoopMapMemoryEfficient = "auto"
    """Memory preset used at load time."""
    device: Literal["cuda", "cpu"] = "cuda"
    """Device for inference and alignment."""
    local_files_only: bool = True
    """Load weights only from the local cache."""
    preprocessing_mode: ImagePreprocessingMode = "crop"
    """How to fit RGB frames to the model input."""

    def __post_init__(self) -> None:
        if self.window_size < 2:
            raise ValueError("window_size must be at least 2")
        if self.loops < 1:
            raise ValueError("loops must be at least 1")
        if self.patch_size <= 0:
            raise ValueError("patch_size must be positive")
        if self.input_size <= 0 or self.input_size % self.patch_size:
            raise ValueError("input_size must be a positive multiple of patch_size")


@dataclass(frozen=True, slots=True)
class LiveFrameResult:
    """Committed estimate for the newest frame. Tensors stay on the inference device."""

    frame_index: int
    """Zero-based index since reset."""
    world_T_cam_cv: Float32[Tensor, "4 4"]
    """OpenCV RDF camera-to-world transform in the running global frame."""
    depth: Float32[Tensor, "H W"]
    """Camera z-depth in the running global scale."""
    intrinsics: Float32[Tensor, "3 3"]
    """Inference-resolution pinhole matrix with pixel centers at half integers."""
    window_size_used: int
    """Number of frames in this refinement."""
    loops_executed: int
    """Number of completed refinement passes."""
    sim3_scale: float
    """Scale from this window to the global frame."""


PoseDepth: TypeAlias = tuple[Float32[Tensor, "4 4"], Float32[Tensor, "H W"]]


def _align(
    poses: Float32[Tensor, "V 4 4"], depths: Float32[Tensor, "V H W"], overlap: deque[PoseDepth]
) -> tuple[Float32[Tensor, "4 4"], Float32[Tensor, "H W"], float]:
    pose: Float32[Tensor, "4 4"] = torch.eye(4, device=poses.device, dtype=torch.float32)
    if not overlap:
        return pose, depths[-1].clone(), 1.0

    previous: list[PoseDepth] = list(overlap)[1 - len(poses) :]
    source: Float64[Tensor, "V 4 4"] = poses.double()
    target: Float64[Tensor, "N 4 4"] = torch.stack([p for p, _ in previous]).double()
    cross: Tensor = (target[:, :3, :3] @ source[:-1, :3, :3].mT).sum(0)
    u, _, vh = torch.linalg.svd(cross)
    if float(torch.linalg.det(u @ vh).item()) < 0.0:
        u = u.clone()
        u[:, -1] = -u[:, -1]
    rotation: Tensor = u @ vh

    old: Tensor = torch.stack([d[::8, ::8] for _, d in previous]).double()
    new: Tensor = depths[:-1, ::8, ::8].double()
    ratios: Tensor = old / new
    valid: Tensor = (old > 0) & (new > 0) & torch.isfinite(ratios) & (ratios > 0)
    median: Tensor = ratios.masked_fill(~valid, torch.nan).nanmedian()
    scale: Tensor = torch.where(torch.isfinite(median), median, 1.0)
    centers: Tensor = scale * (source[:, :3, 3] @ rotation.T)
    translation: Tensor = (target[:, :3, 3] - centers[:-1]).mean(0)
    pose[:3, :3] = rotation @ source[-1, :3, :3]
    pose[:3, 3] = centers[-1] + translation
    return pose, (depths[-1].double() * scale).float(), float(scale.item())


class LoopMapLiveStreamer:
    """Encode each frame once and refine the current window from scratch."""

    def __init__(self, config: LoopMapLiveConfig, *, mapper: LoopMapper | None = None) -> None:
        if mapper is None:
            from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError
            from loopmap import LoopMapper as Loader

            try:
                mapper = Loader.from_pretrained(
                    LOOPMAP_REPO_ID,
                    revision=LOOPMAP_CHECKPOINT_REVISION,
                    local_files_only=config.local_files_only,
                    device=config.device,
                    accelerate=config.accelerate,
                    memory_efficient=config.memory_efficient,
                )
            except (RepositoryNotFoundError, LocalEntryNotFoundError) as error:
                raise CheckpointUnavailableError(f"Could not load the LoopMap checkpoint {LOOPMAP_REPO_ID}") from error
        self.mapper: LoopMapper = mapper
        self.config: LoopMapLiveConfig = config
        self.window: deque[tuple[Tensor, Float32[Tensor, "1 1 3 H W"]]] = deque(maxlen=config.window_size)
        self.overlap: deque[PoseDepth] = deque(maxlen=config.window_size)
        self.frame_index: int = 0

    def reset(self) -> None:
        self.window.clear()
        self.overlap.clear()
        self.frame_index = 0

    def close(self) -> None:
        self.reset()
        self.mapper.model.cpu()

    @torch.inference_mode()
    def step(self, rgb: UInt8[ndarray, "H W 3"]) -> LiveFrameResult:
        from loopmap.inference import decode_cameras_and_points
        from loopmap.models.adaptive_stopping import AdaptiveStopping, AdaptiveStoppingConfig
        from loopmap.models.loopmap import LatentReplayInputs, LoopMap

        config: LoopMapLiveConfig = self.config
        model = cast(LoopMap, self.mapper.model)
        image: Float32[Tensor, "1 1 3 H W"] = (
            preprocess_images([rgb], mode=config.preprocessing_mode, target_size=config.input_size, patch_size=config.patch_size)
            .images.unsqueeze(0)
            .to(config.device)
        )
        if self.window and image.shape != self.window[-1][1].shape:
            raise ValueError("Model input resolution changed during the stream")

        views: int = min(len(self.window) + 1, config.window_size)
        special: Tensor = model.special_tokens(1, views)
        patches: Tensor
        accelerated: bool = model.accelerated_inference is not None
        drop_undecoded: bool = accelerated or model.memory_efficient_inference is not None
        if drop_undecoded:
            # These encoders fuse the prefix. Discard it before assigning window roles.
            encoded: Tensor = model.initialize_latent_state(image).original_tokens
            patches = encoded[0, :, special.size(1) :].clone()
        else:
            patches = model.image_encoder(image)
        window: list[tuple[Tensor, Tensor]] = [*list(self.window)[1 - config.window_size :], (patches, image)]
        images: Tensor = torch.cat([im for _, im in window], dim=1)
        tokens: Tensor = torch.cat([p for p, _ in window])
        replay: LatentReplayInputs = LatentReplayInputs(
            original_tokens=torch.cat([special.to(device=tokens.device, dtype=tokens.dtype), tokens], dim=1).unsqueeze(0)
        )
        stopping: AdaptiveStopping | None = (
            AdaptiveStopping(AdaptiveStoppingConfig(max_steps=config.loops), 1, image.device) if config.adaptive_stopping else None
        )
        latent: Tensor | None = None
        if accelerated:
            model._accelerated_session.reset()
        step: int = 0
        while True:
            step += 1
            can_be_endpoint: bool = stopping is not None and stopping.can_be_endpoint(step, config.loops)
            outputs, start, latent = model.refine_latent_once(
                images, replay, latent, retained_outputs="dense" if (not drop_undecoded or can_be_endpoint or step == config.loops) else "none"
            )
            if step == config.loops or (stopping and stopping.update(latent, start, step, accelerated=accelerated)):
                break
        encoding, depths = model.decode_refinement(images, outputs, start)
        poses, intrinsics, _ = decode_cameras_and_points(encoding, depths, relative_to_first_view=True)
        calibration: Tensor = intrinsics[0, -1].float().clone()
        calibration[:2, 2] += 0.5
        pose, depth, scale = _align(poses[0].float(), depths[0].float(), self.overlap)
        result: LiveFrameResult = LiveFrameResult(self.frame_index, pose, depth, calibration, views, step, scale)
        self.window.append((patches, image))
        self.overlap.append((pose, depth))
        self.frame_index += 1
        return result
