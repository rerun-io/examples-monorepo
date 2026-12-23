"""Typed multi-view predictor with backend-owned model and pose conventions."""

import gc
import warnings
from _thread import LockType
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Hashable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from threading import Lock
from timeit import default_timer as timer
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeAlias, TypeGuard, get_args

import numpy as np
import torch
from einops import rearrange
from jaxtyping import Bool, Float, Float32, UInt8
from numpy import ndarray
from simplecv.camera_orient_utils import auto_orient_and_center_poses, rotation_matrix_between
from simplecv.ops.conventions import CameraConventions, convert_pose
from torch import Tensor
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri as decode_vggt_camera_head

from monopriors.models.multiview.multiview_model import (
    MultiviewModelPredictions,
    MultiviewPred,
    PreprocessResults,
    amp_autocast,
    generate_multiview_pred,
    preprocess_images,
)
from monopriors.third_party.g3t.models.g3t import G3T
from monopriors.third_party.g3t.utils.pose_enc import pose_encoding_to_extri_intri as decode_g3t_pose_encoding

if TYPE_CHECKING:
    from memor import SceneMemory
else:
    SceneMemory = Any  # Keep Memor optional under runtime type checking.

MemorBackendMode: TypeAlias = Literal["auto", "exact_optimized", "exact_eager", "accelerated", "accelerated_w8a16_kv8"]
MemorPointmapHead: TypeAlias = Literal["dpt", "linear"]
MEMOR_REPO_ID: str = "facebook/memor"
MEMOR_CHECKPOINT_REVISION: str = "23cd35792ff576613a7a64a0e9e2d5674652c123"

MultiviewModelName: TypeAlias = Literal["vggt", "g3t", "loopmap", "memor"]
CenterMethod: TypeAlias = Literal["poses", "focus", "none"]
ImagePreprocessingMode: TypeAlias = Literal["crop", "pad"]
LoopMapAccelerate: TypeAlias = Literal["auto", "balanced", "sparse", "low_vram", "off"]
LoopMapMemoryEfficient: TypeAlias = Literal["auto", "on", "offload", "low_vram", "off"]

MULTIVIEW_MODEL_NAMES: tuple[str, ...] = get_args(MultiviewModelName)
IMAGE_PREPROCESSING_MODES: tuple[str, ...] = get_args(ImagePreprocessingMode)

G3T_REPO_ID: str = "thatbrguy/g3t"
G3T_CHECKPOINT_REVISION: str = "c55e91a04f1cbbad67359072536351201fd19e8b"
LOOPMAP_REPO_ID: str = "facebook/loopmap"
LOOPMAP_CHECKPOINT_REVISION: str = "62fda9617533dc0da792a8ac0062b5fb86dfd051"


def is_multiview_model_name(value: str) -> TypeGuard[MultiviewModelName]:
    """Return whether a string names a supported multi-view backend."""
    return value in MULTIVIEW_MODEL_NAMES


def is_image_preprocessing_mode(value: str) -> TypeGuard[ImagePreprocessingMode]:
    """Return whether a string names a supported preprocessing mode."""
    return value in IMAGE_PREPROCESSING_MODES


class CheckpointUnavailableError(RuntimeError):
    """A backend's checkpoint cannot be loaded: no access to a gated repo, or not in the local cache."""


@dataclass(frozen=True, slots=True)
class LoopMapConfig:
    """LoopMap settings; only the ``loopmap`` backend reads them."""

    loops: int = 4
    """Aggregator passes; with adaptive stopping, the most passes it may run. Read per call: no reload."""
    adaptive_stopping: bool = False
    """Stop before ``loops`` once the latent tokens settle (LoopMap's rule, cutoff 0.2). Read per call: no reload."""
    accelerate: LoopMapAccelerate = "auto"
    """LoopMap compute preset: Triton kernels and sparse global attention for long sequences. Set at load."""
    memory_efficient: LoopMapMemoryEfficient = "auto"
    """LoopMap memory preset: chunking, host offload and INT8 trunk weights ("off" keeps FP32 weights). Set at load."""

    def __post_init__(self) -> None:
        if self.loops < 1:
            raise ValueError(f"loops must be at least 1, got {self.loops}")


@dataclass(frozen=True, slots=True)
class MemorConfig:
    """Memor inference and geometry settings."""

    backend: MemorBackendMode = "auto"
    """Execution mode fixed at load."""
    pointmap_head: MemorPointmapHead = "dpt"
    """Pointmap decoder fixed at load."""
    metric: bool = True
    """Decode metric scale on this call."""
    filter_edges: bool = True
    """Exclude depth edges from the validity mask on this call."""


@dataclass(frozen=True, slots=True)
class MultiviewPredictorConfig:
    """Load-time and per-call settings for a predictor; ``cache_key`` selects the load-time part.

    Per-call settings (LoopMap's ``loops`` and ``adaptive_stopping``) are read from ``MultiviewPredictor.config``
    on every call. ``MultiviewPredictorCache.acquire`` rebinds that attribute to the requested config; a
    directly built ``MultiviewPredictor`` changes them only by assigning a new config (``dataclasses.replace``)
    with the same ``cache_key``.
    """

    model_name: MultiviewModelName = "loopmap"
    """Model backend: looped LoopMap (default; gated weights), standard VGGT, gravity-aligned G3T, or Memor."""
    device: Literal["cuda", "cpu"] = "cuda"
    """Torch execution device."""
    local_files_only: bool = False
    """Require checkpoints to be present in the local Hugging Face cache."""
    g3t_compile: bool = False
    """Compile G3T for fixed-shape CUDA workloads; ignored by VGGT and CPU runs."""
    loopmap: LoopMapConfig = field(default_factory=LoopMapConfig)
    """LoopMap settings; ignored by the other backends."""

    memor: MemorConfig = field(default_factory=MemorConfig)
    """Settings used only by Memor."""

    @property
    def cache_key(self) -> "MultiviewPredictorKey":
        """Return the settings that change the resident predictor; per-call settings are left out."""
        return MultiviewPredictorKey(
            model_name=self.model_name,
            device=self.device,
            load_settings=BACKENDS[self.model_name].load_settings(self),
        )


@dataclass(frozen=True, slots=True)
class MultiviewPredictorKey:
    """Canonical runtime identity for a cached predictor."""

    model_name: MultiviewModelName
    device: Literal["cuda", "cpu"]
    load_settings: Hashable
    """The selected backend's own load-time settings (``MultiviewBackend.load_settings``)."""


class MultiviewBackend(ABC):
    """Model adapter that owns checkpoint loading, decoding, and world convention."""

    input_size: ClassVar[int] = 518
    """Input long side in pad mode, width in crop mode."""
    patch_size: ClassVar[int] = 14
    """The image encoder's patch size; both input sides are multiples of it."""

    @abstractmethod
    def __init__(self, config: "MultiviewPredictorConfig") -> None:
        """Load the model that ``config`` selects."""

    @classmethod
    def load_settings(cls, config: "MultiviewPredictorConfig") -> Hashable:
        """The settings fixed when the model loads; a change to them reloads the predictor."""
        return None

    def predict(
        self,
        images: Float32[Tensor, "num_cams 3 H W"],
        *,
        center_method: CenterMethod,
        config: "MultiviewPredictorConfig",
    ) -> MultiviewModelPredictions:
        """Predict the common depth and camera contract in the canonical +Z-up frame."""
        decoded: MultiviewModelPredictions = self._run_and_decode(images, config)
        world_T_cam_gl: Float[ndarray, "num_cams 4 4"] = _world_poses_from_camera_extrinsics(decoded.cam_T_world_b34)
        canonical_world_T_cam_b34: Float[ndarray, "num_cams 3 4"] = self._canonicalize_world_poses(
            world_T_cam_gl,
            center_method=center_method,
        )
        return replace(decoded, cam_T_world_b34=_camera_extrinsics_from_world_poses(canonical_world_T_cam_b34))

    @abstractmethod
    def _run_and_decode(
        self,
        images: Float32[Tensor, "num_cams 3 H W"],
        config: "MultiviewPredictorConfig",
    ) -> MultiviewModelPredictions:
        """Run a backend and decode its native camera heads into the NumPy contract, poses still in the model's frame."""

    def _canonicalize_world_poses(
        self,
        world_T_cam_gl: Float[ndarray, "num_cams 4 4"],
        *,
        center_method: CenterMethod,
    ) -> Float[ndarray, "num_cams 3 4"]:
        """Rotate a gravity-free reconstruction so the up direction estimated from its cameras is +Z."""
        oriented_world_T_cam_b34, _ = auto_orient_and_center_poses(
            world_T_cam_gl.astype(np.float64), method="up", center_method=center_method
        )
        return oriented_world_T_cam_b34

    @abstractmethod
    def close(self) -> None:
        """Release model-owned accelerator memory."""


def _numpy_predictions(
    *,
    depth: Float32[Tensor, "batch num_cams H W 1"],
    depth_conf: Float32[Tensor, "batch num_cams H W"] | None,
    cam_T_world_b34: Float32[Tensor, "batch num_cams 3 4"],
    intrinsics: Float32[Tensor, "batch num_cams 3 3"],
    valid_mask: Bool[ndarray, "batch num_cams H W"] | None = None,
) -> MultiviewModelPredictions:
    """Move a backend's decoded tensors to the NumPy prediction contract."""
    return MultiviewModelPredictions(
        depth=depth.numpy(force=True),
        depth_conf=None if depth_conf is None else depth_conf.numpy(force=True),
        intrinsic=intrinsics.numpy(force=True).astype(np.float32),
        cam_T_world_b34=cam_T_world_b34.numpy(force=True).astype(np.float32),
        valid_mask=valid_mask,
    )


def decode_g3t_camera_heads(
    *,
    local_pose_encoding: Float32[Tensor, "batch num_cams 6"],
    relative_pose_encoding: Float32[Tensor, "batch num_cams 5"],
    image_size_hw: tuple[int, int],
) -> tuple[Float32[Tensor, "batch num_cams 3 4"], Float32[Tensor, "batch num_cams 3 3"]]:
    """Decode and compose G3T's gravity-to-camera and world-to-gravity heads."""
    cam_T_gravity_b34, intrinsic_b33 = decode_g3t_pose_encoding(
        local_pose_encoding,
        image_size_hw,
        pose_encoding_type="noT_quaR_FoV",
    )
    gravity_T_world_b34, _ = decode_g3t_pose_encoding(
        relative_pose_encoding,
        image_size_hw,
        pose_encoding_type="absT_quaRy_noFoV",
    )
    assert intrinsic_b33 is not None

    bottom_row: Float32[Tensor, "batch num_cams 1 4"] = torch.zeros(
        (*cam_T_gravity_b34.shape[:-2], 1, 4),
        dtype=cam_T_gravity_b34.dtype,
        device=cam_T_gravity_b34.device,
    )
    bottom_row[..., 0, 3] = 1.0
    cam_T_gravity_b44: Float32[Tensor, "batch num_cams 4 4"] = torch.cat([cam_T_gravity_b34, bottom_row], dim=-2)
    gravity_T_world_b44: Float32[Tensor, "batch num_cams 4 4"] = torch.cat(
        [gravity_T_world_b34, bottom_row], dim=-2
    )
    cam_T_world_b44: Float32[Tensor, "batch num_cams 4 4"] = cam_T_gravity_b44 @ gravity_T_world_b44
    return cam_T_world_b44[..., :3, :], intrinsic_b33


def _inference_dtype(device: Literal["cuda", "cpu"]) -> torch.dtype:
    """Select the shared mixed-precision dtype for a model device."""
    if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8:
        return torch.bfloat16
    return torch.float16


def _world_poses_from_camera_extrinsics(
    cam_T_world_np: Float32[ndarray, "batch num_cams 3 4"],
) -> Float[ndarray, "num_cams 4 4"]:
    """Convert a singleton batch of RDF world-to-camera poses to RUB camera-to-world poses."""
    if cam_T_world_np.shape[0] != 1:
        raise ValueError("Only batch size 1 is supported for multi-view inference.")
    num_cams: int = cam_T_world_np.shape[1]
    bottom_row: Float32[ndarray, "num_cams 1 4"] = np.broadcast_to(
        np.array([[[0.0, 0.0, 0.0, 1.0]]], dtype=np.float32),
        (num_cams, 1, 4),
    )
    cam_T_world_b44: Float32[ndarray, "num_cams 4 4"] = np.concatenate(
        [cam_T_world_np[0], bottom_row], axis=1
    )
    world_T_cam_cv: Float32[ndarray, "num_cams 4 4"] = np.linalg.inv(cam_T_world_b44).astype(np.float32)
    return convert_pose(world_T_cam_cv, CameraConventions.CV, CameraConventions.GL)


def _camera_extrinsics_from_world_poses(
    world_T_cam_gl_b34: Float[ndarray, "num_cams 3 4"],
) -> Float32[ndarray, "batch num_cams 3 4"]:
    """Convert RUB camera-to-world poses to an RDF world-to-camera NumPy batch."""
    num_cams: int = world_T_cam_gl_b34.shape[0]
    bottom_row: Float[ndarray, "num_cams 1 4"] = np.broadcast_to(
        np.array([[[0.0, 0.0, 0.0, 1.0]]]),
        (num_cams, 1, 4),
    )
    world_T_cam_gl_b44: Float[ndarray, "num_cams 4 4"] = np.concatenate(
        [world_T_cam_gl_b34, bottom_row], axis=1
    )
    world_T_cam_cv_b44: Float[ndarray, "num_cams 4 4"] = convert_pose(
        world_T_cam_gl_b44, CameraConventions.GL, CameraConventions.CV
    )
    cam_T_world_b44: Float32[ndarray, "num_cams 4 4"] = np.linalg.inv(world_T_cam_cv_b44).astype(np.float32)
    return cam_T_world_b44[None, :, :3, :]


class VGGTBackend(MultiviewBackend):
    """VGGT adapter that estimates up from cameras and returns the common contract."""

    def __init__(self, config: MultiviewPredictorConfig) -> None:
        self.device: Literal["cuda", "cpu"] = config.device
        self.dtype: torch.dtype = _inference_dtype(config.device)
        self.model: VGGT = VGGT.from_pretrained(
            "facebook/VGGT-1B", local_files_only=config.local_files_only
        ).to(config.device)
        self.model.eval()

    def _run_and_decode(
        self,
        images: Float32[Tensor, "num_cams 3 H W"],
        config: MultiviewPredictorConfig,
    ) -> MultiviewModelPredictions:
        with torch.no_grad(), amp_autocast(device_type=self.device, dtype=self.dtype):
            raw_predictions: dict[str, Tensor] = self.model(images)
        image_size_hw: tuple[int, int] = (images.shape[-2], images.shape[-1])
        decoded = decode_vggt_camera_head(raw_predictions["pose_enc"], image_size_hw)
        cam_T_world_b34: Float32[Tensor, "batch num_cams 3 4"] = decoded[0]
        intrinsic_b33: Float32[Tensor, "batch num_cams 3 3"] | None = decoded[1]
        assert intrinsic_b33 is not None
        return _numpy_predictions(
            depth=raw_predictions["depth"],
            depth_conf=raw_predictions["depth_conf"],
            cam_T_world_b34=cam_T_world_b34,
            intrinsics=intrinsic_b33,
        )

    def close(self) -> None:
        self.model.cpu()


class G3TBackend(MultiviewBackend):
    """G3T adapter that preserves predicted gravity and normalizes it to +Z up."""

    @classmethod
    def load_settings(cls, config: "MultiviewPredictorConfig") -> Hashable:
        """Whether the model is compiled, which only happens on CUDA."""
        return config.device == "cuda" and config.g3t_compile

    def __init__(self, config: MultiviewPredictorConfig) -> None:
        self.device: Literal["cuda", "cpu"] = config.device
        self.dtype: torch.dtype = _inference_dtype(config.device)
        self.model: G3T = G3T.from_pretrained(
            G3T_REPO_ID,
            revision=G3T_CHECKPOINT_REVISION,
            local_files_only=config.local_files_only,
        ).to(config.device)
        self.model.eval()
        self._compiled_model: Callable[[Tensor], dict[str, Tensor]] | None = None
        self._warmed_input_shapes: set[tuple[int, int, int]] = set()
        if config.g3t_compile and config.device == "cuda":
            self._compiled_model = torch.compile(self.model, mode="reduce-overhead", fullgraph=True)

    def _warm_position_caches(self, images: Float32[Tensor, "num_cams 3 H W"]) -> None:
        """Populate shape-only RoPE caches outside CUDA graph capture."""
        num_cams = images.shape[0]
        height, width = images.shape[-2:]
        input_shape = (num_cams, height, width)
        if input_shape in self._warmed_input_shapes:
            return
        self.model.aggregator.warm_shape_caches(
            num_cams=num_cams,
            height=height,
            width=width,
            device=images.device,
            dtype=images.dtype,
        )
        self._warmed_input_shapes.add(input_shape)

    def _run_and_decode(
        self,
        images: Float32[Tensor, "num_cams 3 H W"],
        config: MultiviewPredictorConfig,
    ) -> MultiviewModelPredictions:
        inference_model: Callable[[Tensor], dict[str, Tensor]] = self.model
        if self._compiled_model is not None:
            self._warm_position_caches(images)
            torch.compiler.cudagraph_mark_step_begin()
            inference_model = self._compiled_model
        with torch.inference_mode(), amp_autocast(device_type=self.device, dtype=self.dtype):
            raw_predictions: dict[str, Tensor] = inference_model(images)
        image_size_hw: tuple[int, int] = (images.shape[-2], images.shape[-1])
        decoded = decode_g3t_camera_heads(
            local_pose_encoding=raw_predictions["local_pose_enc"],
            relative_pose_encoding=raw_predictions["global_pose_enc"],
            image_size_hw=image_size_hw,
        )
        cam_T_world_b34: Float32[Tensor, "batch num_cams 3 4"] = decoded[0]
        intrinsic_b33: Float32[Tensor, "batch num_cams 3 3"] = decoded[1]
        return _numpy_predictions(
            depth=raw_predictions["depth"],
            depth_conf=raw_predictions["depth_conf"],
            cam_T_world_b34=cam_T_world_b34,
            intrinsics=intrinsic_b33,
        )

    def _canonicalize_world_poses(
        self,
        world_T_cam_gl: Float[ndarray, "num_cams 4 4"],
        *,
        center_method: CenterMethod,
    ) -> Float[ndarray, "num_cams 3 4"]:
        """Preserve G3T's gravity direction while applying optional centering."""
        if center_method == "none":
            centered_world_T_cam_b34: Float[ndarray, "num_cams 3 4"] = world_T_cam_gl[:, :3, :].astype(np.float64)
        else:
            centered_world_T_cam_b34, _ = auto_orient_and_center_poses(
                world_T_cam_gl.astype(np.float64), method="none", center_method=center_method
            )
        gravity_rotation_33: Float[ndarray, "3 3"] = rotation_matrix_between(
            np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])
        )
        canonical_world_T_cam_b34: Float[ndarray, "num_cams 3 4"] = (
            gravity_rotation_33 @ centered_world_T_cam_b34
        )
        return canonical_world_T_cam_b34

    def close(self) -> None:
        self.model.cpu()


class LoopMapBackend(MultiviewBackend):
    """LoopMap adapter: a fixed number of aggregator passes by default, up estimated from cameras like VGGT.

    LoopMap has no confidence head (its loader drops the untrained one), so it reports no confidence and
    masks depth edges instead.
    """

    input_size: ClassVar[int] = 512
    patch_size: ClassVar[int] = 16

    @classmethod
    def load_settings(cls, config: "MultiviewPredictorConfig") -> Hashable:
        """The compute and memory presets; LoopMap quantizes its weights at load under ``memory_efficient``."""
        return (config.loopmap.accelerate, config.loopmap.memory_efficient)

    def __init__(self, config: MultiviewPredictorConfig) -> None:
        # Imported here so environments without LoopMap (exo-calib, vistadream) still import this module.
        from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError
        from loopmap import AcceleratedInference, LoopMapper

        try:
            self.mapper: LoopMapper = LoopMapper.from_pretrained(
                LOOPMAP_REPO_ID,
                revision=LOOPMAP_CHECKPOINT_REVISION,
                local_files_only=config.local_files_only,
                device=config.device,
                accelerate=config.loopmap.accelerate,
                memory_efficient=config.loopmap.memory_efficient,
            )
        except (RepositoryNotFoundError, LocalEntryNotFoundError) as error:  # GatedRepoError is a RepositoryNotFoundError
            raise CheckpointUnavailableError(
                f"Could not load the LoopMap checkpoint {LOOPMAP_REPO_ID}@{LOOPMAP_CHECKPOINT_REVISION[:7]}: "
                "it is gated, or not in the local Hugging Face cache (offline or local_files_only). "
                f"Request access at https://huggingface.co/{LOOPMAP_REPO_ID}, run `hf auth login`, and download it once. "
                "To use another backend instead, set the predictor config's model_name to 'vggt' (or 'g3t'): "
                "pick it in the app's model dropdown, or pass the CLI flag that ends in `predictor-config.model-name`, "
                "e.g. --predictor-config.model-name vggt (multiview_geometry), "
                "--mv-calibrator-config.predictor-config.model-name vggt (multiview_calibration), "
                "--calib-config.predictor-config.model-name vggt (mv-api)."
            ) from error
        # LoopMapper resolves "auto" at construction and keeps the result on its model.
        accelerated: object = getattr(self.mapper.model, "accelerated_inference", None)
        resolved_backend: str = accelerated.backend if isinstance(accelerated, AcceleratedInference) else "off"
        print(f"LoopMap accelerate={config.loopmap.accelerate!r} resolved to backend {resolved_backend!r}.")
        if config.device == "cuda" and config.loopmap.accelerate != "off" and resolved_backend != "triton":
            warnings.warn(
                "LoopMap fell back from its Triton kernels to a slower backend. Triton could not compile on this GPU; "
                "on Blackwell this happens when the environment is not activated (run through `pixi run`), "
                "because Triton then finds no ptxas.",
                RuntimeWarning,
                stacklevel=2,
            )

    def _run_and_decode(
        self,
        images: Float32[Tensor, "num_cams 3 H W"],
        config: MultiviewPredictorConfig,
    ) -> MultiviewModelPredictions:
        from loopmap import LoopResult, Reconstruction
        from loopmap.utils.edges import non_edge_masks

        loops: int = config.loopmap.loops
        # adaptive_stopping=None is LoopMap's default rule with max_steps as its bound; False disables the
        # rule, so the loop runs exactly max_steps passes.
        result: LoopResult = self.mapper.loop(
            images,
            max_steps=loops,
            adaptive_stopping=None if config.loopmap.adaptive_stopping else False,
        )
        reconstruction: Reconstruction | None = result.stop_result
        if reconstruction is None:
            raise RuntimeError("LoopMap returned no reconstruction for its stop pass.")
        print(f"LoopMap ran {result.stop_step} of at most {loops} passes.")

        world_T_cam: Float32[Tensor, "num_cams 4 4"] = reconstruction.camera_to_world
        intrinsics: Float32[Tensor, "num_cams 3 3"] = reconstruction.intrinsics.clone()
        # LoopMap puts the first pixel centre at (0, 0); our pinholes put it at (0.5, 0.5).
        intrinsics[:, :2, 2] += 0.5
        valid_mask: Bool[ndarray, "num_cams H W"] = non_edge_masks(
            reconstruction.points.numpy(force=True), world_T_cam.numpy(force=True)
        )
        return _numpy_predictions(
            depth=rearrange(reconstruction.depth, "num_cams h w -> 1 num_cams h w 1"),
            depth_conf=None,
            cam_T_world_b34=rearrange(torch.linalg.inv(world_T_cam)[:, :3, :], "num_cams r c -> 1 num_cams r c"),
            intrinsics=rearrange(intrinsics, "num_cams r c -> 1 num_cams r c"),
            valid_mask=rearrange(valid_mask, "num_cams h w -> 1 num_cams h w"),
        )

    def close(self) -> None:
        # LoopMapper has no public release call; moving its model off the GPU is what VGGT and G3T do too.
        self.mapper.model.cpu()


class MemorBackend(MultiviewBackend):
    """Decode geometry from a batch or an appendable scene memory."""

    input_size: ClassVar[int] = 512
    patch_size: ClassVar[int] = 16

    @classmethod
    def load_settings(cls, config: MultiviewPredictorConfig) -> Hashable:
        return (config.memor.backend, config.memor.pointmap_head)

    def __init__(self, config: MultiviewPredictorConfig) -> None:
        from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError
        from memor import GeometryDecoder, Memor

        try:
            self.model = Memor.from_pretrained(
                MEMOR_REPO_ID,
                revision=MEMOR_CHECKPOINT_REVISION,
                local_files_only=config.local_files_only,
                device=config.device,
                backend=config.memor.backend,
            )
            self.geometry = GeometryDecoder.from_pretrained(
                MEMOR_REPO_ID,
                revision=MEMOR_CHECKPOINT_REVISION,
                local_files_only=config.local_files_only,
                device=config.device,
                backend=config.memor.backend,
                pointmap_head=config.memor.pointmap_head,
            )
        except (RepositoryNotFoundError, LocalEntryNotFoundError) as error:
            raise CheckpointUnavailableError(
                f"{MEMOR_REPO_ID} is gated under the FAIR Noncommercial Research License or missing from the local cache. "
                "Select --model-name loopmap, --model-name vggt, or --model-name g3t."
            ) from error

    def start_stream(self, images: Float32[Tensor, "num_cams 3 H W"], config: MultiviewPredictorConfig) -> SceneMemory:
        """Build caller-owned memory. Use it as a context manager to release its cache."""
        return self.model.build_memory(images, backend=config.memor.backend)

    def extend_and_decode(
        self,
        memory: SceneMemory,
        new_images: Float32[Tensor, "num_cams 3 H W"],
        config: MultiviewPredictorConfig,
        *,
        view_indices: Sequence[int] | None = None,
    ) -> MultiviewModelPredictions:
        """Append views and decode selected indices in the first camera frame. By default decode only new views."""
        first_new: int = memory.num_views
        memory.extend(new_images)
        if view_indices is None:
            view_indices = list(range(first_new, memory.num_views))
        return self._decode(memory, config, view_indices)

    def _run_and_decode(
        self, images: Float32[Tensor, "num_cams 3 H W"], config: MultiviewPredictorConfig
    ) -> MultiviewModelPredictions:
        with self.start_stream(images, config) as memory:
            return self._decode(memory, config)

    def _decode(
        self, memory: SceneMemory, config: MultiviewPredictorConfig, view_indices: Sequence[int] | None = None
    ) -> MultiviewModelPredictions:
        geom = self.geometry.decode(
            memory,
            view_indices=view_indices,
            metric=config.memor.metric,
            relative_to_first_view=True,
            filter_edges=config.memor.filter_edges,
        )
        world_T_cam: Float32[Tensor, "num_cams 4 4"] = geom.camera_to_world
        intrinsics: Float32[Tensor, "num_cams 3 3"] = geom.intrinsics.clone()
        # Convert integer pixel centres to the pinhole convention.
        intrinsics[:, :2, 2] += 0.5
        valid_mask: Bool[ndarray, "num_cams H W"] = geom.mask.numpy(force=True).astype(bool)
        return _numpy_predictions(
            depth=rearrange(geom.depth, "num_cams h w -> 1 num_cams h w 1"),
            depth_conf=None,
            cam_T_world_b34=rearrange(torch.linalg.inv(world_T_cam)[:, :3, :], "num_cams r c -> 1 num_cams r c"),
            intrinsics=rearrange(intrinsics, "num_cams r c -> 1 num_cams r c"),
            valid_mask=rearrange(valid_mask, "num_cams h w -> 1 num_cams h w"),
        )

    def close(self) -> None:
        self.model.cpu()
        self.geometry.to("cpu")


BACKENDS: dict[MultiviewModelName, type[MultiviewBackend]] = {
    "vggt": VGGTBackend,
    "g3t": G3TBackend,
    "loopmap": LoopMapBackend,
    "memor": MemorBackend,
}


class MultiviewPredictor:
    """Preprocess images and adapt one selected backend to ``MultiviewPred``."""

    def __init__(self, config: MultiviewPredictorConfig) -> None:
        self.config: MultiviewPredictorConfig = config
        load_start: float = timer()
        print(f"Loading {config.model_name.upper()} model...")
        self.backend: MultiviewBackend = BACKENDS[config.model_name](config)
        print("Model loaded in", timer() - load_start, "seconds")

    def __call__(
        self,
        rgb_list: list[UInt8[ndarray, "H W 3"]],
        *,
        preprocessing_mode: ImagePreprocessingMode = "pad",
        center_method: CenterMethod = "none",
    ) -> list[MultiviewPred]:
        preprocess_results: PreprocessResults = preprocess_images(
            rgb_list,
            mode=preprocessing_mode,
            target_size=self.backend.input_size,
            patch_size=self.backend.patch_size,
        )
        images: Float32[Tensor, "num_cams 3 H W"] = preprocess_results.images.to(self.config.device)
        print("Running inference...")
        predictions: MultiviewModelPredictions = self.backend.predict(
            images,
            center_method=center_method,
            config=self.config,
        )
        return generate_multiview_pred(
            predictions,
            img_tensors=images,
            rgb_list=rgb_list,
            metadata_list=preprocess_results.metadata if preprocessing_mode == "pad" else None,
        )

    def close(self) -> None:
        """Release this predictor's backend resources."""
        self.backend.close()


class MultiviewPredictorCache:
    """Single-slot predictor cache with atomic acquire/use/replacement."""

    def __init__(self, factory: Callable[[MultiviewPredictorConfig], MultiviewPredictor] = MultiviewPredictor) -> None:
        self._factory: Callable[[MultiviewPredictorConfig], MultiviewPredictor] = factory
        self._lock: LockType = Lock()
        self._key: MultiviewPredictorKey | None = None
        self._predictor: MultiviewPredictor | None = None

    @contextmanager
    def acquire(self, config: MultiviewPredictorConfig) -> Generator[MultiviewPredictor, None, None]:
        """Yield the exact requested predictor while preventing concurrent replacement."""
        with self._lock:
            requested_key: MultiviewPredictorKey = config.cache_key
            if self._key != requested_key:
                if self._predictor is not None:
                    self._predictor.close()
                self._predictor = None
                self._key = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                self._predictor = self._factory(config)
                self._key = requested_key
            if self._predictor is None:
                raise RuntimeError("Predictor cache failed to construct a predictor.")
            # Same key, so the same loaded model. Rebinding config is how per-call settings reach the run;
            # the lock is held for the whole yield, so no other request sees this config.
            self._predictor.config = config
            yield self._predictor
