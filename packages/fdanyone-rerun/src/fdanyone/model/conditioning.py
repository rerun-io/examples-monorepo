"""Frozen, timestep-independent conditioning used by the denoiser."""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING

from fdanyone.config import INFERENCE
from fdanyone.errors import AssetError, FourDAnyoneError

if TYPE_CHECKING:
    from torch import Tensor

    from fdanyone.skeleton.pipeline import Conditioning, SkeletonVideo
    from fdanyone.views import ViewPlan

LOGGER = logging.getLogger("fdanyone")

PROMPT_CONTEXT_FORMAT = "fdanyone.prompt_context"
PROMPT_CONTEXT_VERSION = "2"
PROMPT_CONTEXT_KEY = "context"
PROMPT_CONTEXT_SHAPE = (1, 512, 4096)
PROMPT_CONTEXT_SOURCE_REPO = "Wan-AI/Wan2.1-T2V-1.3B"
PROMPT_CONTEXT_SOURCE_REVISION = "3f40b6dc4ca5c02dd23c9db74d9d2ccb82903b86"
POSE_FEATURE_SHAPE = (3072, 31, 40, 22)


def load_prompt_context(path: str | Path):
    """Load and validate the frozen UMT5 output consumed by the DiT."""

    import torch

    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise AssetError("safetensors is required to load prompt conditioning.") from exc

    resolved = Path(path).expanduser().resolve()
    try:
        with safe_open(str(resolved), framework="pt", device="cpu") as tensors:
            keys = tuple(tensors.keys())
            metadata = tensors.metadata() or {}
            if keys != (PROMPT_CONTEXT_KEY,):
                raise AssetError(f"Prompt conditioning must contain only {PROMPT_CONTEXT_KEY!r}, got {keys}.")
            context = tensors.get_tensor(PROMPT_CONTEXT_KEY)
    except AssetError:
        raise
    except Exception as exc:
        raise AssetError(f"Could not load prompt conditioning from {resolved}: {exc}") from exc

    expected_metadata = {
        "format": PROMPT_CONTEXT_FORMAT,
        "version": PROMPT_CONTEXT_VERSION,
        "prompt": INFERENCE.prompt,
        "source_repo": PROMPT_CONTEXT_SOURCE_REPO,
        "source_revision": PROMPT_CONTEXT_SOURCE_REVISION,
    }
    mismatched = {
        key: (metadata.get(key), expected)
        for key, expected in expected_metadata.items()
        if metadata.get(key) != expected
    }
    if mismatched:
        raise AssetError(f"Prompt conditioning metadata does not match the released method: {mismatched}.")
    for key in ("text_encoder_sha256", "tokenizer_manifest_sha256"):
        value = metadata.get(key, "")
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise AssetError(f"Prompt conditioning metadata has no valid {key} provenance hash.")
    if tuple(context.shape) != PROMPT_CONTEXT_SHAPE or context.dtype != torch.bfloat16:
        raise AssetError(
            "Prompt conditioning must be BF16 with shape "
            f"{PROMPT_CONTEXT_SHAPE}, got dtype={context.dtype}, shape={tuple(context.shape)}."
        )
    return context.contiguous()


@dataclass(frozen=True)
class PoseFeatureBank:
    """Owned CPU BF16 features in canonical camera-index order."""

    features: Tensor
    null_features: Tensor

    def __post_init__(self) -> None:
        import torch

        feature_shape = tuple(self.features.shape)
        null_shape = tuple(self.null_features.shape)
        if self.features.ndim != 5 or feature_shape[1:] != POSE_FEATURE_SHAPE:
            raise FourDAnyoneError(f"Pose features must have shape [views, {POSE_FEATURE_SHAPE}], got {feature_shape}.")
        if self.null_features.ndim != 5 or null_shape[1:] != POSE_FEATURE_SHAPE or null_shape[0] <= 0:
            raise FourDAnyoneError(
                f"Null pose features must have shape [packed_views, {POSE_FEATURE_SHAPE}], got {null_shape}."
            )
        if self.features.dtype != torch.bfloat16 or self.null_features.dtype != torch.bfloat16:
            raise FourDAnyoneError("Pose and null features must use BF16.")
        if self.features.device.type != "cpu" or self.null_features.device.type != "cpu":
            raise FourDAnyoneError("Pose feature banks must remain CPU-resident between denoising calls.")
        for label, tensor in (("pose", self.features), ("null pose", self.null_features)):
            exact_storage_bytes = tensor.numel() * tensor.element_size()
            if (
                not tensor.is_contiguous()
                or tensor.storage_offset() != 0
                or tensor.untyped_storage().nbytes() != exact_storage_bytes
            ):
                raise FourDAnyoneError(f"The {label} feature tensor must own one exact contiguous storage.")

    @property
    def num_features(self) -> int:
        return int(self.features.shape[0])

    def allocate_group(self, size: int, device: str) -> Tensor:
        """Allocate one reusable group buffer on the requested device."""

        import torch

        if size <= 0:
            raise FourDAnyoneError(f"A pose feature group must be non-empty, got {size}.")
        return torch.empty((size, *POSE_FEATURE_SHAPE), dtype=self.features.dtype, device=device)

    def copy_group(self, indices: tuple[int, ...], destination: Tensor) -> None:
        """Copy canonical camera features into a reusable device buffer."""

        if not indices:
            raise FourDAnyoneError("A pose feature group cannot be empty.")
        expected = (len(indices), *POSE_FEATURE_SHAPE)
        if tuple(destination.shape) != expected or destination.dtype != self.features.dtype:
            raise FourDAnyoneError(
                f"Pose destination must have dtype={self.features.dtype}, shape={expected}; "
                f"got dtype={destination.dtype}, shape={tuple(destination.shape)}."
            )
        invalid = tuple(index for index in indices if index < 0 or index >= self.num_features)
        if invalid:
            raise FourDAnyoneError(
                f"Pose feature indices {invalid} are outside camera range 0..{self.num_features - 1}."
            )
        for output_index, feature_index in enumerate(indices):
            destination[output_index].copy_(self.features[feature_index])


@dataclass(frozen=True)
class PoseFeatureCache:
    """Pose features grouped by the RCP and target denoising layouts."""

    rcp: PoseFeatureBank | None
    target: PoseFeatureBank


def _encode_pose_view(pose_encoder, video: Tensor) -> Tensor:
    """Encode one ``[1, 3, prefix + frames, height, width]`` video; its BF16 feature, on the CPU.

    One view per call. Six at once want 20 GB; when that is not free, PyTorch catches cuDNN's out-of-memory error and
    takes another convolution algorithm without a word, so the features changed with the free GPU memory (0.12 %, which
    moved a generated view's SSIM from 0.905 to 0.888). One view needs 4 GB and is no slower.
    """

    import torch

    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        encoded = pose_encoder(video)
    if tuple(encoded.shape) != (1, *POSE_FEATURE_SHAPE) or encoded.dtype != torch.bfloat16:
        raise FourDAnyoneError(
            f"PoseEncoder returned dtype={encoded.dtype}, shape={tuple(encoded.shape)}; expected BF16 {(1, *POSE_FEATURE_SHAPE)}."
        )
    return encoded[0].cpu()


def _write_pose_slice(destination: Tensor, prefix: int, fill_body: Callable[[Tensor], None]) -> None:
    """Populate ``[3, frames + prefix, H, W]`` with the rendered body and repeat frame 0 over ``prefix``."""

    fill_body(destination[:, prefix:])
    destination[:, :prefix].copy_(destination[:, prefix : prefix + 1])


def _encode_skeletons(
    jobs: Sequence[tuple[SkeletonVideo | None, Tensor]], *, pose_encoder, conditioning: Conditioning, device: str, stopped: Event
) -> None:
    """Draw and encode each skeleton (None: the null view, all -1) into its CPU feature, until ``stopped``."""

    import torch

    prefix = pose_encoder.temporal_prefix
    first = conditioning.target_skeletons[0]
    video_shape = (len(first.primitives), first.crop.output_height, first.crop.output_width)
    video = torch.empty((1, 3, prefix + video_shape[0], *video_shape[1:]), dtype=torch.bfloat16, device=device)
    for skeleton, feature in jobs:
        if stopped.is_set():
            return
        if skeleton is None:
            video.fill_(-1)
        else:
            LOGGER.info("Drawing skeleton conditioning %s", skeleton.path.name)
            shape = (len(skeleton.primitives), skeleton.crop.output_height, skeleton.crop.output_width)
            if shape != video_shape:
                raise FourDAnyoneError(f"Skeleton {skeleton.path} has shape {shape}, expected {video_shape}.")
            # The exact contiguous input PoseEncoder's cat produced: the first frame repeated over the temporal prefix.
            _write_pose_slice(video[0], prefix, lambda body, skel=skeleton: conditioning.prepare_skeleton(skel, device, body))
        feature.copy_(_encode_pose_view(pose_encoder, video))


def build_pose_feature_cache(
    *,
    conditioning: Conditioning,
    checkpoint_path: str | Path,
    devices: tuple[str, ...],
) -> PoseFeatureCache:
    """Encode every skeleton, and the null view once, on an ordered CUDA device pool.

    One worker owns one PoseEncoder and one full-resolution video at a time. Each
    feature goes to its camera's place, whichever worker finishes first.
    """

    import torch

    from fdanyone.model.loader import load_pose_encoder

    view_plan = conditioning.view_plan
    if not conditioning.target_skeletons:
        raise FourDAnyoneError("Pose conditioning requires at least one skeleton video.")
    if not devices:
        raise FourDAnyoneError("Pose conditioning requires at least one CUDA device.")

    def empty_features(count: int) -> Tensor:
        return torch.empty((count, *POSE_FEATURE_SHAPE), dtype=torch.bfloat16)

    null, rcp, target = empty_features(1), empty_features(len(conditioning.rcp_skeletons)), empty_features(len(conditioning.target_skeletons))
    jobs = [
        (None, null[0]),
        *zip(conditioning.rcp_skeletons, rcp, strict=True),
        *zip(conditioning.target_skeletons, target, strict=True),
    ]
    worker_count = min(len(jobs), len(devices))
    stopped = Event()
    prototype = load_pose_encoder(checkpoint_path, "cpu")
    pose_encoders = [prototype]
    pose_encoders.extend(deepcopy(prototype) for _ in range(worker_count - 1))

    def run(worker_index: int) -> None:
        device = devices[worker_index]
        device_index = int(device.removeprefix("cuda:"))
        torch.cuda.set_device(device_index)
        pose_encoder = pose_encoders[worker_index]
        try:
            pose_encoder.to(device)
            _encode_skeletons(
                jobs[worker_index::worker_count], pose_encoder=pose_encoder, conditioning=conditioning, device=device, stopped=stopped
            )
        except BaseException:
            stopped.set()
            raise
        finally:
            pose_encoder.to("cpu")
            torch.cuda.empty_cache()

    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="pose") as pool:
        futures = [pool.submit(run, worker_index) for worker_index in range(worker_count)]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            stopped.set()
            for future in futures:
                future.cancel()
            raise

    pose_encoders.clear()
    gc.collect()
    return PoseFeatureCache(
        rcp=PoseFeatureBank(rcp, null) if view_plan.enable_rcp else None,
        target=PoseFeatureBank(target, null.repeat(view_plan.target_packed_views, 1, 1, 1, 1)),
    )


def _joined(features: list[Tensor]) -> Tensor:
    """The views' features as one tensor. The list is emptied on the way: 48 views hold 8 GB, which would else be there twice."""

    import torch

    joined = torch.empty((len(features), *features[0].shape), dtype=features[0].dtype)
    for view in joined:
        view.copy_(features.pop(0))
    return joined


class InlinePoseEncoder:
    """Encode skeletons one view at a time as they are rendered during conditioning.

    Loads ``PoseEncoder`` on a background thread during BiRefNet/framing, encodes each rendered skeleton immediately
    without re-rendering it in a second pass, and encodes the constant ``-1`` null pose feature once.
    Every ``PoseEncoder`` call sees the exact ``[1, 3, prefix + frames, H, W]`` BF16 tensor that ``_encode_skeletons``
    feeds it, so the resulting ``PoseFeatureCache`` is bit-identical.
    """

    def __init__(self, checkpoint_path: str | Path, device: str) -> None:
        self._checkpoint_path: Path = Path(checkpoint_path)
        self._device: str = device
        self._pool: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pose-load")
        self._load_future = self._pool.submit(self._load_on_cpu)
        self._model = None
        self._single_buf: Tensor | None = None
        self._target_features: list[Tensor] = []
        self._rcp_features: list[Tensor] = []

    def __enter__(self) -> InlinePoseEncoder:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _load_on_cpu(self):
        from fdanyone.model.loader import load_pose_encoder

        return load_pose_encoder(self._checkpoint_path, "cpu")

    def _ensure_model(self):
        if self._model is None:
            model = self._load_future.result()
            self._model = model.to(self._device)
        return self._model

    def _buffer(self, shape: tuple[int, int, int, int, int]) -> Tensor:
        import torch

        if self._single_buf is None or tuple(self._single_buf.shape) != shape:
            self._single_buf = torch.empty(shape, dtype=torch.bfloat16, device=self._device)
        return self._single_buf

    def _encode_frames(self, frames: Tensor, crop) -> Tensor:
        """Encode one rendered GPU skeleton ``[frames, h, w, 3]`` uint8 into CPU BF16 ``[3072, 31, 40, 22]``."""

        from fdanyone.skeleton.pipeline import prepare_skeleton_frames

        model = self._ensure_model()
        prefix = model.temporal_prefix
        buf = self._buffer((1, 3, prefix + int(frames.shape[0]), crop.output_height, crop.output_width))
        _write_pose_slice(buf[0], prefix, lambda body: prepare_skeleton_frames(frames, crop, body))
        return _encode_pose_view(model, buf)

    def record_target(self, frames: Tensor, crop) -> None:
        """Encode and append one target view's skeleton feature."""

        self._target_features.append(self._encode_frames(frames, crop))

    def record_rcp(self, frames: Tensor, crop) -> None:
        """Encode and append one non-canonical RCP view's skeleton feature."""

        self._rcp_features.append(self._encode_frames(frames, crop))

    def finalize(
        self,
        num_frames: int,
        output_height: int,
        output_width: int,
        view_plan: ViewPlan,
    ) -> PoseFeatureCache:
        """Build the final ``PoseFeatureCache``, encoding the constant ``-1`` null feature once."""

        import torch

        model = self._ensure_model()
        buf = self._buffer((1, 3, model.temporal_prefix + num_frames, output_height, output_width))
        buf.fill_(-1)
        null = _encode_pose_view(model, buf).unsqueeze(0).contiguous()
        target = _joined(self._target_features)
        rcp_bank = None
        if view_plan.enable_rcp:
            reused_rcp = view_plan.rcp_target_camera_ids
            rcp = target[list(reused_rcp)] if reused_rcp is not None else _joined(self._rcp_features)
            rcp_bank = PoseFeatureBank(features=rcp, null_features=null)
        return PoseFeatureCache(
            rcp=rcp_bank, target=PoseFeatureBank(features=target, null_features=null.repeat(view_plan.target_packed_views, 1, 1, 1, 1))
        )

    def close(self) -> None:
        import torch

        if self._model is not None:
            self._model.to("cpu")
            self._model = None
        self._single_buf = None
        self._target_features.clear()
        self._rcp_features.clear()
        self._pool.shutdown(wait=True, cancel_futures=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
