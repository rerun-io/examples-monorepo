"""Helpers shared by the catalog-dataloader and raw-disk ARKitScenes PromptDA tools."""

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
import rerun as rr
import torch
from arkitscenes_download.paths import (
    CATALOG_NAME,
    DEPTH_CHUNK_FRAMES,
    DEPTH_GOP,
    DEPTH_METER,
    DEPTH_MM_PER_CODE,
    DEPTH_PROMPTDA,
    DEPTH_QP,
    DEPTH_RANGE_CODES,
    VIDEO_WIDE,
    ArkitDepthConfidence,
)
from einops import rearrange
from jaxtyping import Float, Float32, UInt8, UInt16
from monopriors.models.depth_completion.base_completion_depth import preprocess_completion_batch, upsample_depth_to_image
from monopriors.models.depth_completion.prompt_da import PromptDAPredictor
from numpy import ndarray
from rerun.catalog import CatalogClient
from scipy.spatial.transform import Rotation
from simplecv.depth_video import encode_depth_av1, log_depth_video, millimetres_to_codes
from simplecv.ops.depth import quantize_depth_m_to_mm
from torch import Tensor

# Beartype runs only under pytest (pytest-beartype imports it); its violations must escape broad handlers then.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()

ARKITSCENES_DATASET: str = CATALOG_NAME
NATIVE_FPS = 60.0


def stride_for(native_fps: float, target_fps: float) -> int:
    """Return the closest positive whole-frame stride for a target rate."""
    if target_fps <= 0.0:
        raise ValueError("target_fps must be greater than zero")
    return max(1, round(native_fps / target_fps))


def world_t_cam_from_pose(
    translation: Float[ndarray, "3"], quaternion_xyzw: Float[ndarray, "4"]
) -> Float[ndarray, "4 4"]:
    """Build a camera-to-world transform from an ARKit pose.

    Args:
        translation: World-space camera translation with shape ``(3,)``.
        quaternion_xyzw: Camera rotation as an xyzw quaternion with shape ``(4,)``.

    Returns:
        Homogeneous ``world_T_cam`` transform with shape ``(4, 4)``.
    """
    world_t_cam_44: Float[ndarray, "4 4"] = np.eye(4, dtype=np.float64)
    world_t_cam_44[:3, :3] = Rotation.from_quat(quaternion_xyzw).as_matrix()
    world_t_cam_44[:3, 3] = translation
    return world_t_cam_44


def filter_depth_for_fusion(
    depth_mm: UInt16[ndarray, "h w"], confidence: UInt8[ndarray, "h2 w2"], max_depth_meter: float
) -> UInt16[ndarray, "h w"]:
    """Mask low-confidence and out-of-range predictions before fusion.

    Args:
        depth_mm: Predicted uint16 depth in millimetres with shape ``(H, W)``.
        confidence: ARKit uint8 confidence values with shape ``(H2, W2)``.
        max_depth_meter: Furthest depth retained for fusion, in metres.

    Returns:
        Filtered uint16 depth with the same shape as ``depth_mm``.
    """
    confidence_hw: UInt8[ndarray, "h w"] = np.asarray(
        cv2.resize(confidence, (depth_mm.shape[1], depth_mm.shape[0]), interpolation=cv2.INTER_NEAREST), dtype=np.uint8
    )
    filtered_depth_mm: UInt16[ndarray, "h w"] = depth_mm.copy()
    filtered_depth_mm[confidence_hw < ArkitDepthConfidence.MEDIUM] = 0
    filtered_depth_mm[depth_mm > max_depth_meter * 1000.0] = 0
    return filtered_depth_mm


def connect_catalog(catalog_url: str, dataset_name: str) -> CatalogClient:
    """Connect to the local ARKitScenes catalog or terminate with setup guidance."""
    try:
        client: CatalogClient = CatalogClient(catalog_url)
        dataset_names: list[str] = client.dataset_names()
    except BeartypeException:
        raise
    except Exception as error:
        raise SystemExit(f"catalog not reachable at {catalog_url} — start it with `pixi run -e dataforge dataforge-serve`") from error
    if dataset_name not in dataset_names:
        raise SystemExit(f"dataset {dataset_name!r} is absent — create it with `pixi run -e dataforge dataforge-register arkitscenes`")
    return client


def segments_to_process(
    rows: list[dict[str, Any]],
    video_id: str | None,
    process_all: bool,
    layer_name: str,
    is_processable: Callable[[str], bool] | None = None,
) -> list[str]:
    """Select catalog segment ids according to the requested execution mode.

    An explicit ``video_id`` is always processed (replacing any existing layer);
    ``process_all`` selects segments still missing ``layer_name``, additionally
    filtered by ``is_processable`` when the tool needs local data to exist.
    """
    if (video_id is None) == (not process_all):
        raise SystemExit("give exactly one of --video-id or --process-all")
    available_ids: list[str] = [str(row["rerun_segment_id"]) for row in rows]
    if video_id is not None:
        if video_id not in available_ids:
            raise SystemExit(f"video id {video_id!r} is absent; available ids: {', '.join(available_ids)}")
        return [video_id]
    selected: list[str] = []
    for row in rows:
        segment_id: str = str(row["rerun_segment_id"])
        if layer_name in (row.get("rerun_layer_names") or []):
            continue
        if is_processable is not None and not is_processable(segment_id):
            continue
        selected.append(segment_id)
    return selected


def run_promptda_batch(
    predictor: PromptDAPredictor,
    rgb_bhw3: UInt8[Tensor, "b h w 3"],
    prompt_bhw: Float32[Tensor, "b 192 256"],
    output_hw: tuple[int, int],
    catalog_quarter_turns: int = 0,
    device: str = "cuda",
) -> tuple[UInt16[ndarray, "b oh ow"], UInt16[ndarray, "b nh nw"]]:
    """Run one PromptDA batch and convert both predictions to uint16 millimetres.

    Args:
        predictor: PromptDA predictor (the cached TensorRT one in production).
        rgb_bhw3: Landscape RGB batch with shape ``(B, H, W, 3)``.
        prompt_bhw: Prompt depth in metres with shape ``(B, 192, 256)``.
        output_hw: Full ``(H, W)`` resolution for the logged depth.
        catalog_quarter_turns: Counter-clockwise quarter turns applied to the full-resolution depth on the device
            before the host copy (``np.rot90`` semantics; 0 leaves it in landscape).
        device: Device the predictor runs on; both inputs are moved there.

    Returns:
        Full-resolution depth for logging (rotated by ``catalog_quarter_turns``) and network-resolution landscape
        depth for fusion, both in millimetres.
    """
    image_b3hw: Float32[Tensor, "b 3 nh nw"]
    prompt_b1hw: Float32[Tensor, "b 1 192 256"]
    image_b3hw, prompt_b1hw = preprocess_completion_batch(
        rgb_bhw3.to(device, non_blocking=True), prompt_bhw.to(device, non_blocking=True), predictor.image_hw
    )
    depth_model_b1hw: Float32[Tensor, "b 1 nh nw"] = predictor.runtime({"image": image_b3hw, "prompt_depth": prompt_b1hw})["depth"]
    depth_bhw: Float32[Tensor, "b oh ow"] = upsample_depth_to_image(depth_model_b1hw, output_hw)
    if catalog_quarter_turns % 4 != 0:
        depth_bhw = torch.rot90(depth_bhw, catalog_quarter_turns, dims=(1, 2))
    # Scale and cast on the GPU: halves the device-to-host copy and drops two full-size host passes.
    depth_mm_bhw: UInt16[ndarray, "b oh ow"] = quantize_depth_m_to_mm(depth_bhw).contiguous().cpu().numpy()
    depth_model_mm_bhw: UInt16[ndarray, "b nh nw"] = (
        quantize_depth_m_to_mm(
            rearrange(depth_model_b1hw, "b 1 h w -> b h w")
        )
        .cpu()
        .numpy()
    )
    return depth_mm_bhw, depth_model_mm_bhw


@dataclass(slots=True)
class PromptDADepthVideo:
    """PromptDA depth gathered into whole chunks: each full chunk is encoded and logged as one ``DepthVideoStream`` chunk.

    A chunk of ``DEPTH_CHUNK_FRAMES`` (whole GOPs) is its own encode, so a segment never holds more than one chunk of
    full-resolution depth and every chunk starts on a keyframe. Call ``flush`` once after the last frame.
    """

    recording: rr.RecordingStream
    """PromptDA layer recording stream."""
    entity: str = DEPTH_PROMPTDA
    """Entity of the depth stream (the raw-.mov tool writes its own layer's)."""
    times_ns: list[int] = field(default_factory=list)
    """``video_time`` of each pending frame, in nanoseconds."""
    codes: list[UInt16[ndarray, "h w"]] = field(default_factory=list)
    """Pending frames as depth-video codes."""
    logged_static: bool = False
    """The static components went out with the first chunk."""

    def add(self, timestamp_ns: int, predicted_depth_hw: UInt16[ndarray, "h w"]) -> None:
        """Queue one full-resolution millimetre depth frame; a full chunk is encoded and logged at once."""
        self.times_ns.append(timestamp_ns)
        self.codes.append(millimetres_to_codes(predicted_depth_hw, DEPTH_MM_PER_CODE))
        if len(self.codes) == DEPTH_CHUNK_FRAMES:
            self.flush()

    def flush(self) -> None:
        """Encode and log the pending frames; the first chunk also logs the static components."""
        if not self.codes:
            return
        log_depth_video(
            self.recording,
            self.entity,
            encode_depth_av1(self.codes, qp=DEPTH_QP, gop=DEPTH_GOP),
            times_ns=np.asarray(self.times_ns, dtype=np.int64),
            frame_indices=None,
            meter=DEPTH_METER,
            color_reference=f"/{VIDEO_WIDE}",
            chunk_frames=DEPTH_CHUNK_FRAMES,
            depth_range=DEPTH_RANGE_CODES,
            with_static=not self.logged_static,
        )
        self.times_ns, self.codes, self.logged_static = [], [], True
