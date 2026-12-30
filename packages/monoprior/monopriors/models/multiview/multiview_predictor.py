"""Typed multi-view predictor with backend-owned model and pose conventions."""

import gc
import warnings
from _thread import LockType
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator, Hashable
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from threading import Lock
from timeit import default_timer as timer
from typing import ClassVar, Literal, TypeAlias, TypeGuard, get_args
from unittest.mock import patch

import numpy as np
import torch
from einops import rearrange
from jaxtyping import Bool, Float, Float32, Float64, Shaped, UInt8
from numpy import ndarray
from simplecv.camera_orient_utils import auto_orient_and_center_poses, rotation_matrix_between
from simplecv.camera_parameters import Intrinsics, PinholeParameters
from simplecv.ops.conventions import CameraConventions, convert_pose
from torch import Tensor
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri as decode_vggt_camera_head

from monopriors.depth_edges import edge_free_mask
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

MultiviewModelName: TypeAlias = Literal["vggt", "g3t", "loopmap", "dmap", "mapanything"]
DMapFocal: TypeAlias = Literal["per-photo", "shared"]
CenterMethod: TypeAlias = Literal["poses", "focus", "none"]
ImagePreprocessingMode: TypeAlias = Literal["crop", "pad"]
LoopMapAccelerate: TypeAlias = Literal["auto", "balanced", "sparse", "low_vram", "off"]
LoopMapMemoryEfficient: TypeAlias = Literal["auto", "on", "offload", "low_vram", "off"]
LoopMapPrecision: TypeAlias = Literal["bf16", "fp16"]

MULTIVIEW_MODEL_NAMES: tuple[str, ...] = get_args(MultiviewModelName)
IMAGE_PREPROCESSING_MODES: tuple[str, ...] = get_args(ImagePreprocessingMode)

GIB: int = 2**30
VGGT_REPO_ID: str = "facebook/VGGT-1B"
VGGT_CHECKPOINT_REVISION: str = "860abec7937da0a4c03c41d3c269c366e82abdf9"
G3T_REPO_ID: str = "thatbrguy/g3t"
G3T_CHECKPOINT_REVISION: str = "c55e91a04f1cbbad67359072536351201fd19e8b"
LOOPMAP_REPO_ID: str = "facebook/loopmap"
LOOPMAP_CHECKPOINT_REVISION: str = "62fda9617533dc0da792a8ac0062b5fb86dfd051"
MAPANYTHING_REPO_ID: str = "facebook/map-anything-apache"
MAPANYTHING_CHECKPOINT_REVISION: str = "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a"
OTHER_BACKEND_HINT: str = (
    "To use another backend instead, set the predictor config's model_name to 'vggt' (or 'g3t'): "
    "pick it in the app's model dropdown, or pass the CLI flag that ends in `predictor-config.model-name`, "
    "e.g. --predictor-config.model-name vggt (multiview_geometry), "
    "--mv-calibrator-config.predictor-config.model-name vggt (multiview_calibration), "
    "--calib-config.predictor-config.model-name vggt (mv-api)."
)
"""How to leave a backend whose checkpoint cannot be loaded, in the app and in each CLI."""


def is_multiview_model_name(value: str) -> TypeGuard[MultiviewModelName]:
    """Return whether a string names a supported multi-view backend."""
    return value in MULTIVIEW_MODEL_NAMES


def is_image_preprocessing_mode(value: str) -> TypeGuard[ImagePreprocessingMode]:
    """Return whether a string names a supported preprocessing mode."""
    return value in IMAGE_PREPROCESSING_MODES


class BackendUnavailableError(RuntimeError):
    """This machine cannot run the selected backend; the message names one that it can."""

    def __init__(self, reason: str, way_out: str = "") -> None:
        super().__init__(f"{reason} {way_out}".strip())
        self.reason: str = reason
        """What is wrong, without the CLI flags in ``way_out``: for an application that offers the choice itself."""


class CheckpointUnavailableError(BackendUnavailableError):
    """A backend's checkpoint cannot be loaded: no access to a gated repo, or not in the local cache."""


class UnsupportedPhotosError(ValueError):
    """DMap cannot refine this set of photos; the message says why. The ``dmap`` backend then returns LoopMap's own result."""


@dataclass(frozen=True, slots=True)
class KnownCameras:
    """Cameras that are known before the run, one per photo, for a backend that ``takes_known_cameras``."""

    world_T_cam: Float64[ndarray, "num_cams 4 4"]
    """OpenCV camera-to-world poses, in metres."""
    intrinsics: Float64[ndarray, "num_cams 3 3"]
    """Pinhole intrinsics in photo pixels; the first pixel's centre is (0.5, 0.5)."""


@dataclass(frozen=True, slots=True)
class LoopMapConfig:
    """LoopMap settings; the ``dmap`` backend reads them only where it returns LoopMap's own result."""

    loops: int = 4
    """Aggregator passes; with adaptive stopping, the most passes it may run. Read per call: no reload."""
    adaptive_stopping: bool = False
    """Stop before ``loops`` once the latent tokens settle (LoopMap's rule, cutoff 0.2). Read per call: no reload."""
    accelerate: LoopMapAccelerate = "auto"
    """LoopMap compute preset: Triton kernels and sparse global attention for long sequences. Set at load."""
    memory_efficient: LoopMapMemoryEfficient = "auto"
    """LoopMap memory preset: chunking, host offload and INT8 trunk weights ("off" keeps FP32 weights). Set at load."""
    precision: LoopMapPrecision = "bf16"
    """Arithmetic of the transformer blocks on a GPU with LoopMap's Triton kernels; elsewhere LoopMap chooses. Read per call: no reload."""

    def __post_init__(self) -> None:
        if self.loops < 1:
            raise ValueError(f"loops must be at least 1, got {self.loops}")


@dataclass(frozen=True, slots=True)
class DMapConfig:
    """DMap settings; only the ``dmap`` backend reads them. It runs LoopMap with four passes at full precision, whatever ``loopmap`` says."""

    focal: DMapFocal = "per-photo"
    """Focal lengths to solve: "per-photo" for a rig, where each photo has its own camera, or "shared" for photos from one
    camera with a fixed zoom (DMap still splits them when LoopMap's focal lengths differ clearly). Read per call: no reload."""


@dataclass(frozen=True, slots=True)
class MultiviewPredictorConfig:
    """Load-time and per-call settings for a predictor; ``cache_key`` selects the load-time part.

    Per-call settings (LoopMap's ``loops``, ``adaptive_stopping`` and ``precision``, DMap's ``focal``) are read from ``MultiviewPredictor.config``
    on every call. ``MultiviewPredictorCache.acquire`` rebinds that attribute to the requested config; a
    directly built ``MultiviewPredictor`` changes them only by assigning a new config (``dataclasses.replace``)
    with the same ``cache_key``.
    """

    model_name: MultiviewModelName = "dmap"
    """Model backend: DMap (default; CUDA only, LoopMap's gated weights), which refines LoopMap's cameras with dense
    matches and bundle adjustment; looped LoopMap alone; standard VGGT; gravity-aligned G3T; or MapAnything, whose result is in metres. Where DMap cannot refine a
    set of photos, it returns LoopMap's own result and says why. DMap returns LoopMap's depth, so the point cloud is not
    cleaner than LoopMap's: a surface that two photos place differently stays doubled."""
    device: Literal["cuda", "cpu"] = "cuda"
    """Torch execution device."""
    local_files_only: bool = False
    """Require checkpoints to be present in the local Hugging Face cache."""
    g3t_compile: bool = False
    """Compile G3T for fixed-shape CUDA workloads; ignored by VGGT and CPU runs."""
    loopmap: LoopMapConfig = field(default_factory=LoopMapConfig)
    """LoopMap settings (``LoopMapConfig``); ignored by VGGT and G3T."""
    dmap: DMapConfig = field(default_factory=DMapConfig)
    """DMap settings; ignored by the other backends."""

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


@contextmanager
def _checkpoint_access(label: str, repo_id: str, revision: str) -> Generator[None]:
    """Turn a failed checkpoint lookup into an error that names the checkpoint and the way out."""
    from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError

    try:
        yield
    except (RepositoryNotFoundError, LocalEntryNotFoundError) as error:  # GatedRepoError is a RepositoryNotFoundError
        raise CheckpointUnavailableError(
            f"Could not load the {label} checkpoint {repo_id}@{revision[:7]}: "
            "it is gated, or not in the local Hugging Face cache (offline or local_files_only). "
            f"Request access at https://huggingface.co/{repo_id} if it asks for that, run `hf auth login`, and download it once.",
            OTHER_BACKEND_HINT,
        ) from error


def _fetch_checkpoint(label: str, repo_id: str, revision: str, *, local_files_only: bool) -> None:
    """Bring a checkpoint into the shared Hugging Face cache; a pinned one that is there needs no network."""
    import huggingface_hub

    with _checkpoint_access(label, repo_id, revision):
        for filename in ("config.json", "model.safetensors"):
            huggingface_hub.hf_hub_download(repo_id, filename, revision=revision, local_files_only=local_files_only)


class MultiviewBackend(ABC):
    """Model adapter that owns checkpoint loading, decoding, and world convention.

    The class states what a consumer has to know to offer the model and to share a GPU with it, so no consumer needs to
    know which backend it holds.
    """

    label: ClassVar[str]
    """Display name."""
    metric: ClassVar[bool] = False
    """Whether depth and camera positions are in metres; otherwise the scene's scale is arbitrary."""
    takes_known_cameras: ClassVar[bool] = False
    """Whether ``predict_with_cameras`` works; otherwise a consumer has to fit the result to the cameras it knows."""
    gpu_peaks_gib: ClassVar[dict[int, float]]
    """Measured peak of the GPU memory that PyTorch reserves, weights included, by number of photos (3:4 photos, RTX 5090)."""

    @classmethod
    def gpu_bytes(cls, num_photos: int) -> int:
        """Free GPU memory to have before a run on ``num_photos``, weights included: the measured peak and a tenth more.

        Between two measured numbers of photos the peak is interpolated; above the largest one it keeps growing at the last rate.
        """
        counts: list[int] = sorted(cls.gpu_peaks_gib)
        peaks: list[float] = [cls.gpu_peaks_gib[count] for count in counts]
        peak: float = float(np.interp(num_photos, counts, peaks))
        if num_photos > counts[-1]:
            peak += (num_photos - counts[-1]) * (peaks[-1] - peaks[-2]) / (counts[-1] - counts[-2])
        return round(1.1 * peak * GIB)

    @classmethod
    @abstractmethod
    def fetch_weights(cls, *, local_files_only: bool = False) -> None:
        """Bring the checkpoints into the shared caches without loading them.

        Raises:
            CheckpointUnavailableError: When a checkpoint is gated, or neither cached nor reachable.
        """

    @abstractmethod
    def __init__(self, config: "MultiviewPredictorConfig") -> None:
        """Load the model that ``config`` selects."""

    @abstractmethod
    def to(self, device: Literal["cuda", "cpu"]) -> None:
        """Leave the GPU ("cpu") and come back ("cuda"); a backend that cannot wait on the CPU drops its models and loads them in its next run."""

    @classmethod
    def load_settings(cls, config: "MultiviewPredictorConfig") -> Hashable:
        """The settings fixed when the model loads; a change to them reloads the predictor."""
        return None

    @abstractmethod
    def predict_photos(
        self,
        rgb_list: list[UInt8[ndarray, "H W 3"]],
        *,
        preprocessing_mode: ImagePreprocessingMode,
        center_method: CenterMethod,
        config: "MultiviewPredictorConfig",
    ) -> list[MultiviewPred]:
        """Return one prediction per photo in photo pixels."""

    def predict_with_cameras(self, rgb_list: list[UInt8[ndarray, "H W 3"]], known: KnownCameras) -> list[MultiviewPred]:
        """Return one prediction per photo, solved with these cameras and in their world."""
        raise ValueError(f"{self.label} takes no known cameras.")

    def _canonicalize(self, decoded: MultiviewModelPredictions, *, center_method: CenterMethod) -> MultiviewModelPredictions:
        """Move decoded cameras from the model's frame to the canonical +Z-up frame."""
        world_T_cam_gl: Float[ndarray, "num_cams 4 4"] = _world_poses_from_camera_extrinsics(decoded.cam_T_world_b34)
        canonical_world_T_cam_b34: Float[ndarray, "num_cams 3 4"] = self._canonicalize_world_poses(
            world_T_cam_gl,
            center_method=center_method,
        )
        return replace(decoded, cam_T_world_b34=_camera_extrinsics_from_world_poses(canonical_world_T_cam_b34))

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

    def close(self) -> None:
        """Release model-owned accelerator memory for good."""
        self.to("cpu")


class ResizedBatchBackend(MultiviewBackend):
    """A backend that reads the photos as one batch, resized to its own grid."""

    input_size: ClassVar[int] = 518
    """Input long side in pad mode, width in crop mode."""
    patch_size: ClassVar[int] = 14
    """The image encoder's patch size; both input sides are multiples of it."""

    def predict_photos(
        self,
        rgb_list: list[UInt8[ndarray, "H W 3"]],
        *,
        preprocessing_mode: ImagePreprocessingMode,
        center_method: CenterMethod,
        config: "MultiviewPredictorConfig",
    ) -> list[MultiviewPred]:
        """Resize the photos to the model's grid, run it, and return one prediction per photo in photo pixels."""
        preprocess_results: PreprocessResults = preprocess_images(
            rgb_list,
            mode=preprocessing_mode,
            target_size=self.input_size,
            patch_size=self.patch_size,
        )
        images: Float32[Tensor, "num_cams 3 H W"] = preprocess_results.images.to(config.device)
        return generate_multiview_pred(
            self._canonicalize(self._run_and_decode(images, config), center_method=center_method),
            img_tensors=preprocess_results.images,
            rgb_list=rgb_list,
            metadata_list=preprocess_results.metadata if preprocessing_mode == "pad" else None,
        )

    @abstractmethod
    def _run_and_decode(
        self,
        images: Float32[Tensor, "num_cams 3 H W"],
        config: "MultiviewPredictorConfig",
    ) -> MultiviewModelPredictions:
        """Run a backend and decode its native camera heads into the NumPy contract, poses still in the model's frame."""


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


class VGGTBackend(ResizedBatchBackend):
    """VGGT adapter that estimates up from cameras and returns the common contract."""

    label = "VGGT"
    gpu_peaks_gib = {2: 9.0, 4: 10.6, 8: 14.5, 30: 21.2}

    @classmethod
    def fetch_weights(cls, *, local_files_only: bool = False) -> None:
        _fetch_checkpoint(cls.label, VGGT_REPO_ID, VGGT_CHECKPOINT_REVISION, local_files_only=local_files_only)

    def __init__(self, config: MultiviewPredictorConfig) -> None:
        self.device: Literal["cuda", "cpu"] = config.device
        self.dtype: torch.dtype = _inference_dtype(config.device)
        with _checkpoint_access(self.label, VGGT_REPO_ID, VGGT_CHECKPOINT_REVISION):
            self.model: VGGT = VGGT.from_pretrained(
                VGGT_REPO_ID, revision=VGGT_CHECKPOINT_REVISION, local_files_only=config.local_files_only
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

    def to(self, device: Literal["cuda", "cpu"]) -> None:
        self.model.to(device)


class G3TBackend(ResizedBatchBackend):
    """G3T adapter that preserves predicted gravity and normalizes it to +Z up."""

    label = "G3T"
    gpu_peaks_gib = {2: 7.0, 4: 8.5, 8: 11.8, 30: 18.3}

    @classmethod
    def fetch_weights(cls, *, local_files_only: bool = False) -> None:
        _fetch_checkpoint(cls.label, G3T_REPO_ID, G3T_CHECKPOINT_REVISION, local_files_only=local_files_only)

    @classmethod
    def load_settings(cls, config: "MultiviewPredictorConfig") -> Hashable:
        """Whether the model is compiled, which only happens on CUDA."""
        return config.device == "cuda" and config.g3t_compile

    def __init__(self, config: MultiviewPredictorConfig) -> None:
        self.device: Literal["cuda", "cpu"] = config.device
        self.dtype: torch.dtype = _inference_dtype(config.device)
        with _checkpoint_access(self.label, G3T_REPO_ID, G3T_CHECKPOINT_REVISION):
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

    def to(self, device: Literal["cuda", "cpu"]) -> None:
        self.model.to(device)


@contextmanager
def loopmap_in_fp16() -> Generator[None]:
    """LoopMap's Triton path in FP16, with matrix products that also accumulate in FP16: the fast ones of recent NVIDIA GPUs.

    LoopMap takes bfloat16 wherever the GPU has it and offers no choice, so its answer is replaced while the context is open.
    The accumulation switch is one for the whole process: it goes back to what it was, also after an error.
    """
    from loopmap.models.accelerated import schedule

    matmul = torch.backends.cuda.matmul
    accumulation_before: bool = bool(matmul.allow_fp16_accumulation)
    with patch.object(schedule, "device_compute_dtype", lambda _device: torch.float16):
        matmul.allow_fp16_accumulation = True
        try:
            yield
        finally:
            matmul.allow_fp16_accumulation = accumulation_before


class LoopMapBackend(ResizedBatchBackend):
    """LoopMap adapter: a fixed number of aggregator passes by default, up estimated from cameras like VGGT.

    LoopMap has no confidence head (its loader drops the untrained one), so it reports no confidence and
    masks depth edges instead.
    """

    label = "LoopMap"
    gpu_peaks_gib = {2: 2.3, 4: 2.8, 8: 3.6, 30: 4.8}
    input_size: ClassVar[int] = 512
    patch_size: ClassVar[int] = 16

    @classmethod
    def fetch_weights(cls, *, local_files_only: bool = False) -> None:
        _fetch_checkpoint(cls.label, LOOPMAP_REPO_ID, LOOPMAP_CHECKPOINT_REVISION, local_files_only=local_files_only)

    @classmethod
    def load_settings(cls, config: "MultiviewPredictorConfig") -> Hashable:
        """The compute and memory presets; LoopMap quantizes its weights at load under ``memory_efficient``."""
        return (config.loopmap.accelerate, config.loopmap.memory_efficient)

    def __init__(self, config: MultiviewPredictorConfig) -> None:
        # Imported here so environments without LoopMap (exo-calib, vistadream) still import this module.
        from loopmap import AcceleratedInference, LoopMapper

        with _checkpoint_access(self.label, LOOPMAP_REPO_ID, LOOPMAP_CHECKPOINT_REVISION):
            self.mapper: LoopMapper = LoopMapper.from_pretrained(
                LOOPMAP_REPO_ID,
                revision=LOOPMAP_CHECKPOINT_REVISION,
                local_files_only=config.local_files_only,
                device=config.device,
                accelerate=config.loopmap.accelerate,
                memory_efficient=config.loopmap.memory_efficient,
            )
        # LoopMapper resolves "auto" at construction and keeps the result on its model.
        accelerated: object = getattr(self.mapper.model, "accelerated_inference", None)
        resolved_backend: str = accelerated.backend if isinstance(accelerated, AcceleratedInference) else "off"
        self.has_triton: bool = resolved_backend == "triton"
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

        loops: int = config.loopmap.loops
        # adaptive_stopping=None is LoopMap's default rule with max_steps as its bound; False disables the
        # rule, so the loop runs exactly max_steps passes.
        with loopmap_in_fp16() if self.has_triton and config.loopmap.precision == "fp16" else nullcontext():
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
        valid_mask: Bool[Tensor, "num_cams H W"] = edge_free_mask(reconstruction.depth, intrinsics)
        return _numpy_predictions(
            depth=rearrange(reconstruction.depth, "num_cams h w -> 1 num_cams h w 1"),
            depth_conf=None,
            cam_T_world_b34=rearrange(torch.linalg.inv(world_T_cam)[:, :3, :], "num_cams r c -> 1 num_cams r c"),
            intrinsics=rearrange(intrinsics, "num_cams r c -> 1 num_cams r c"),
            valid_mask=valid_mask.numpy(force=True)[None],
        )

    def to(self, device: Literal["cuda", "cpu"]) -> None:
        # LoopMapper has no public call for this; moving its model is what VGGT and G3T do too.
        self.mapper.model.to(device)


def refinement_note(mv_preds: list[MultiviewPred]) -> str:
    """What DMap could not refine, as a sentence for a log or a status line; empty when there is nothing to say."""
    if mv_preds and mv_preds[0].loopmap_only is not None:
        return f"LoopMap only: {mv_preds[0].loopmap_only}."
    left_out: list[str] = [f"camera_{index} (photo {index + 1})" for index, mv_pred in enumerate(mv_preds) if mv_pred.camera_refined is False]
    return f"DMap could not link {', '.join(left_out)} to the other photos: not refined, LoopMap's camera is kept." if left_out else ""


@contextmanager
def _dmap_access() -> Generator[None]:
    """Turn a missing DMap, or one of its checkpoints that is missing, into an error that names the way out."""
    from urllib.error import URLError

    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        yield
    except ModuleNotFoundError as error:
        if error.name != "dmap":
            raise
        raise BackendUnavailableError("The dmap backend is not installed in this environment.", "Use loopmap: --predictor-config.model-name loopmap.") from error
    except (RepositoryNotFoundError, FileNotFoundError, URLError) as error:  # LocalEntryNotFoundError is a FileNotFoundError
        raise CheckpointUnavailableError(
            f"Could not load the checkpoints of the dmap backend: {error} "
            f"If it is LoopMap's ({LOOPMAP_REPO_ID}), it is gated: request access on Hugging Face and run `hf auth login`.",
            f"If it is one of DMap's, loopmap works without it: --predictor-config.model-name loopmap. {OTHER_BACKEND_HINT}",
        ) from error


class DMapBackend(MultiviewBackend):
    """LoopMap's cameras refined by DMap, with LoopMap's depth at the refined scale.

    DMap reads the photos themselves: it matches them at a higher resolution than LoopMap's input, and the white border
    of our "pad" preprocessing would match itself. So ``preprocessing_mode`` has no effect on a refined result.

    A set that DMap cannot refine gets LoopMap's own result, so that every set which LoopMap handles works here too. One of
    the two is loaded at a time: a GPU that is too small for DMap must still hold LoopMap.
    """

    label = "LoopMap + DMap"
    gpu_peaks_gib = {2: 6.5, 4: 8.3, 8: 9.2, 30: 10.3}

    @classmethod
    def fetch_weights(cls, *, local_files_only: bool = False) -> None:
        with _dmap_access():
            from monopriors.models.multiview.dmap_refinement import checkpoint_files

            checkpoint_files(local_files_only=local_files_only)

    @classmethod
    def load_settings(cls, config: "MultiviewPredictorConfig") -> Hashable:
        """LoopMap's own, for the sets that DMap cannot refine."""
        return LoopMapBackend.load_settings(config)

    def __init__(self, config: MultiviewPredictorConfig) -> None:
        if config.device != "cuda" or not torch.cuda.is_available():
            raise BackendUnavailableError(
                "The dmap backend needs a CUDA GPU: DMap's matcher exists only as Triton kernels.",
                "Use loopmap: --predictor-config.model-name loopmap."
            )
        with _dmap_access():
            from monopriors.models.multiview import dmap_refinement

            self.refiner: dmap_refinement.DMapRefiner = dmap_refinement.DMapRefiner(local_files_only=config.local_files_only)
        self._loopmap: LoopMapBackend | None = None
        """LoopMap alone, while the last set was one that DMap could not refine."""

    def predict_photos(
        self,
        rgb_list: list[UInt8[ndarray, "H W 3"]],
        *,
        preprocessing_mode: ImagePreprocessingMode,
        center_method: CenterMethod,
        config: MultiviewPredictorConfig,
    ) -> list[MultiviewPred]:
        """Refine the photos' cameras together; ``camera_refined`` tells which ones DMap could link."""
        reason: str
        mv_preds: list[MultiviewPred]
        try:
            mv_preds = self._refine(rgb_list, center_method=center_method, config=config)
        except UnsupportedPhotosError as error:
            reason = str(error)
        except torch.OutOfMemoryError:
            reason = "the GPU has too little free memory for DMap with these photos"
        else:
            if note := refinement_note(mv_preds):
                print(note)
            return mv_preds

        # After the except blocks, because an error's traceback keeps DMap's tensors on the GPU.
        self.refiner.unload()
        torch.cuda.empty_cache()
        if self._loopmap is None:
            self._loopmap = LoopMapBackend(config)
        mv_preds = self._loopmap.predict_photos(rgb_list, preprocessing_mode=preprocessing_mode, center_method=center_method, config=config)
        for mv_pred in mv_preds:
            mv_pred.camera_refined = False
            mv_pred.loopmap_only = reason
        print(refinement_note(mv_preds))
        return mv_preds

    def _refine(
        self, rgb_list: list[UInt8[ndarray, "H W 3"]], *, center_method: CenterMethod, config: MultiviewPredictorConfig
    ) -> list[MultiviewPred]:
        """DMap's result, or an ``UnsupportedPhotosError``."""
        from monopriors.models.multiview.dmap_refinement import SceneGeometry

        if len(rgb_list) < 2:
            raise UnsupportedPhotosError("DMap needs at least two photos")
        aspects: list[float] = [rgb.shape[1] / rgb.shape[0] for rgb in rgb_list]
        if max(aspects) > 1.01 * min(aspects):  # DMap would stretch the others to fit the first
            raise UnsupportedPhotosError("the photos have different shapes")
        if self._loopmap is not None:
            self._loopmap = None
            gc.collect()
            torch.cuda.empty_cache()

        if (config.loopmap.loops, config.loopmap.adaptive_stopping) != (4, False):
            print("DMap runs LoopMap with four passes: the loopmap settings count with --predictor-config.model-name loopmap.")
        scene: SceneGeometry = self.refiner(rgb_list, focal=config.dmap.focal)
        intrinsics: Float32[ndarray, "num_cams 3 3"] = scene.intrinsics.astype(np.float32)
        world_T_cam: Float32[ndarray, "num_cams 4 4"] = scene.world_T_cam.astype(np.float32)
        depth: Float32[ndarray, "num_cams h w 1"] = rearrange(scene.depth, "num_cams h w -> num_cams h w 1")
        decoded: MultiviewModelPredictions = MultiviewModelPredictions(
            depth=depth[None],
            depth_conf=None,
            intrinsic=intrinsics[None],
            cam_T_world_b34=np.linalg.inv(world_T_cam)[None, :, :3, :],
            valid_mask=edge_free_mask(torch.from_numpy(scene.depth).to(config.device), torch.from_numpy(intrinsics).to(config.device)).numpy(force=True)[None],
        )
        mv_preds: list[MultiviewPred] = generate_multiview_pred(
            self._canonicalize(decoded, center_method=center_method), img_tensors=None, rgb_list=rgb_list
        )
        for mv_pred, refined in zip(mv_preds, scene.refined, strict=True):
            mv_pred.camera_refined = bool(refined)
            mv_pred.loopmap_only = scene.loopmap_only
        return mv_preds

    def to(self, device: Literal["cuda", "cpu"]) -> None:
        self.refiner.to(device)
        if self._loopmap is not None:
            self._loopmap.to(device)

    def close(self) -> None:
        self._loopmap = None
        self.refiner.close()


def _on_whole_photo(mv_pred: MultiviewPred, rgb: UInt8[ndarray, "H W 3"], box: tuple[int, int, int, int]) -> MultiviewPred:
    """A prediction for the part ``box`` (left, top, right, bottom) of a photo, as one for the whole photo: no depth outside the box."""
    left, top, right, bottom = box
    height, width = rgb.shape[:2]

    def placed(part: Shaped[ndarray, "h w"]) -> Shaped[ndarray, "H W"]:
        whole: Shaped[ndarray, "H W"] = np.zeros((height, width), part.dtype)
        whole[top:bottom, left:right] = part
        return whole

    assert mv_pred.confidence_mask is not None and mv_pred.valid_mask is not None
    seen: Intrinsics = mv_pred.pinhole_param.intrinsics
    assert seen.cx is not None and seen.cy is not None
    intrinsics: Intrinsics = Intrinsics(
        camera_conventions="RDF", fl_x=seen.fl_x, fl_y=seen.fl_y, cx=seen.cx + left, cy=seen.cy + top, width=width, height=height
    )
    return replace(
        mv_pred,
        rgb_image=rgb,
        depth_map=placed(mv_pred.depth_map),
        confidence_mask=placed(mv_pred.confidence_mask),
        valid_mask=placed(mv_pred.valid_mask),
        pinhole_param=PinholeParameters(name=mv_pred.cam_name, intrinsics=intrinsics, extrinsics=mv_pred.pinhole_param.extrinsics),
    )


class MapAnythingBackend(MultiviewBackend):
    """MapAnything adapter: metric cameras and depth, up estimated from cameras like VGGT.

    It reads the centre of each photo, cropped to the photos' mean shape, so ``preprocessing_mode`` has no effect. A
    prediction covers the whole photo like any other; outside the crop it has no valid depth.
    """

    label = "MapAnything"
    metric = True
    takes_known_cameras = True
    gpu_peaks_gib = {2: 6.0, 4: 6.0, 8: 6.5, 30: 10.0}
    """The least it works with: MapAnything splits its dense head to fit, and fills whatever is free."""

    @classmethod
    def fetch_weights(cls, *, local_files_only: bool = False) -> None:
        _fetch_checkpoint(cls.label, MAPANYTHING_REPO_ID, MAPANYTHING_CHECKPOINT_REVISION, local_files_only=local_files_only)

    def __init__(self, config: MultiviewPredictorConfig) -> None:
        try:
            import mapanything  # noqa: F401
        except ModuleNotFoundError as error:
            if error.name != "mapanything":
                raise
            raise BackendUnavailableError("The mapanything backend is not installed in this environment.", OTHER_BACKEND_HINT) from error
        from monopriors.models.multiview.mapanything_model import MapAnythingModel

        with _checkpoint_access(self.label, MAPANYTHING_REPO_ID, MAPANYTHING_CHECKPOINT_REVISION):
            self.model: MapAnythingModel = MapAnythingModel(device=config.device, local_files_only=config.local_files_only)

    def predict_photos(
        self,
        rgb_list: list[UInt8[ndarray, "H W 3"]],
        *,
        preprocessing_mode: ImagePreprocessingMode,
        center_method: CenterMethod,
        config: MultiviewPredictorConfig,
    ) -> list[MultiviewPred]:
        return self._predict(rgb_list, None, center_method=center_method)

    def predict_with_cameras(self, rgb_list: list[UInt8[ndarray, "H W 3"]], known: KnownCameras) -> list[MultiviewPred]:
        return self._predict(rgb_list, known, center_method="none")

    def _predict(self, rgb_list: list[UInt8[ndarray, "H W 3"]], known: KnownCameras | None, *, center_method: CenterMethod) -> list[MultiviewPred]:
        """The model's result; without known cameras in the canonical +Z-up frame, with them in their own world."""
        scene = self.model(rgb_list, known)
        decoded: MultiviewModelPredictions = MultiviewModelPredictions(
            depth=rearrange(scene.depth, "num_cams h w -> 1 num_cams h w 1"),
            depth_conf=scene.confidence[None],
            intrinsic=scene.intrinsics.astype(np.float32)[None],
            cam_T_world_b34=np.linalg.inv(scene.world_T_cam).astype(np.float32)[None, :, :3, :],
            valid_mask=scene.valid[None],
        )
        mv_preds: list[MultiviewPred] = generate_multiview_pred(
            self._canonicalize(decoded, center_method=center_method) if known is None else decoded,
            img_tensors=None,
            rgb_list=[rgb[top:bottom, left:right] for rgb, (left, top, right, bottom) in zip(rgb_list, scene.boxes, strict=True)],
        )
        return [_on_whole_photo(mv_pred, rgb, box) for mv_pred, rgb, box in zip(mv_preds, rgb_list, scene.boxes, strict=True)]

    def to(self, device: Literal["cuda", "cpu"]) -> None:
        self.model.model.to(device)


BACKENDS: dict[MultiviewModelName, type[MultiviewBackend]] = {
    "vggt": VGGTBackend,
    "g3t": G3TBackend,
    "loopmap": LoopMapBackend,
    "dmap": DMapBackend,
    "mapanything": MapAnythingBackend,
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
        known_cameras: KnownCameras | None = None,
    ) -> list[MultiviewPred]:
        """Return one prediction per photo.

        With ``known_cameras`` the result stays in their world; without, it is turned so that +Z points up.

        Raises:
            ValueError: When the backend takes no known cameras, or their number is not that of the photos.
        """
        print("Running inference...")
        if known_cameras is not None:
            if len(known_cameras.world_T_cam) != len(rgb_list):
                raise ValueError(f"{len(rgb_list)} photos but {len(known_cameras.world_T_cam)} known cameras")
            if len(known_cameras.intrinsics) != len(rgb_list):
                raise ValueError(f"{len(rgb_list)} photos but intrinsics for {len(known_cameras.intrinsics)}")
            return self.backend.predict_with_cameras(rgb_list, known_cameras)
        return self.backend.predict_photos(
            rgb_list,
            preprocessing_mode=preprocessing_mode,
            center_method=center_method,
            config=self.config,
        )

    def to(self, device: Literal["cuda", "cpu"]) -> None:
        """Leave the GPU ("cpu") between runs, or come back to it ("cuda") before the next one."""
        self.backend.to(device)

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

    def holds(self, config: MultiviewPredictorConfig) -> bool:
        """Whether this model is loaded, so that ``acquire`` returns it at once when no other run uses it."""
        return self._key == config.cache_key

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
