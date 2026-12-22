"""The ARKitScenes layer contract that CA-1M, prompt-da, gauss-surf and zipdepth share: entity paths, layer names, ids.

The segments come from the dataforge ``arkitscenes`` dataset (``packages/dataforge/docs/arkitscenes.md``): recording id
``arkitscenes__<video_id>``, catalog ``dataforge.full.arkitscenes``, entity paths per exoego:v2
(``packages/simplecv/docs/exoego_schema.md``). dataforge depends on this package and its ARKitScenes writer imports the
ARKitScenes values from here (depth scale, confidence classes, entity paths, video layers), so writer and readers move
together. The generic dataforge names (``TIMELINE``, ``APPLICATION_ID``, the layer names) restate ``dataforge.schema``,
``dataforge.writing`` and ``dataforge.paths``, which this package cannot import. Standard-library only.
"""

from enum import IntEnum
from pathlib import Path
from typing import Final

TIMELINE: Final[str] = "video_time"
APPLICATION_ID: Final[str] = "dataforge"
"""``dataforge.writing.APPLICATION_ID``: the derived layers stack on dataforge's base layer."""
DATASET: Final[str] = "arkitscenes"
"""dataforge dataset name: the prefix of every recording id."""
CATALOG_NAME: Final[str] = f"dataforge.full.{DATASET}"
"""The catalog dataset ``dataforge-register arkitscenes`` creates."""
DEFAULT_CATALOG_URL: Final[str] = "rerun+http://127.0.0.1:51235"
"""gRPC URL of a locally running ``rerun server`` catalog."""

BASE_LAYER: Final[str] = "base"
DEPTH_LAYER: Final[str] = "depth"
GT_LAYER: Final[str] = "gt"
GT_POSES_LAYER: Final[str] = "gt_poses"
GT_DEPTH_LAYER: Final[str] = "gt_depth"
VIDEO_LAYERS: Final[tuple[str, ...]] = ("video_wide", "video_ultrawide")
"""dataforge's per-camera video layers (wide, ultrawide; ``arkitscenes_layers.VIDEO_LAYERS`` maps cameras to them): the base holds no video."""
ALL_LAYER_NAMES: Final[tuple[str, ...]] = (BASE_LAYER, *VIDEO_LAYERS, DEPTH_LAYER, GT_LAYER, "trail", "preview", GT_POSES_LAYER, GT_DEPTH_LAYER)
"""dataforge's layers (``base``, the two videos, ``depth``, ``gt``, and the derived ``trail`` and ``preview``), then CA-1M's
laser-GT layers, present only on covered captures."""

DEPTH_RANGE_MM: Final[tuple[float, float]] = (0.0, 4000.0)
"""Viewer colormap range for millimetre depth PNGs (the same 0-4 m the ARKit depth video uses)."""
# Depth-video meter shared by the ARKit depth (dataforge ``depth`` layer) and PromptDA depth (prompt-da's layer) writers; both
# encode with ``simplecv.depth_video``'s defaults (``DEPTH_QP``, ``DEPTH_GOP``, ``DEPTH_CHUNK_FRAMES``).
# float64 1000/6, not the float32 the stream stores: a code table built from the float32 value maps 512 inputs differently.
DEPTH_METER: Final[float] = 1000.0 / 6.0
"""Codes per metre of the ARKit and PromptDA depth videos (``DepthVideoStream:meter``): 6 mm a code. The writers encode
(``simplecv.depth_video.codes_from_millimetres``) and log with this one value; readers take the scale from the stream's
meter. Codes clamp at 1023, so the top code means "at or beyond 6.138 m". ARKit depth does reach further (up to 7.5 m in 4
of 10 validation captures, 0.04-0.6 % of their pixels); those pixels saturate (``simplecv.depth_video``)."""
DEPTH_RANGE_CODES: Final[tuple[float, float]] = (0.0, 4.0 * DEPTH_METER)
"""Colormap range in codes: the same 0-4 m as ``DEPTH_RANGE_MM`` (the scale the earlier PNG depth layers used)."""


class ArkitDepthConfidence(IntEnum):
    """ARKit per-pixel depth confidence: uint8 in the raw confidence PNGs, the class ids of the ``CONFIDENCE`` SegmentationImage."""

    LOW = 0
    MEDIUM = 1
    HIGH = 2


def recording_id(video_id: str) -> str:
    """The dataforge recording (and catalog segment) id of an ARKitScenes capture."""
    return f"{DATASET}__{video_id}"


def current_layer_file(root: Path, layer: str, video_id: str) -> Path:
    """The file of ``layer`` for one capture under a layer-major dataforge output root: ``<root>/<layer>/<recording id>.rrd``,
    or its newest rebuilt ``<root>/<layer>/v<stamp>/`` copy (``dataforge.paths.current_version``; tombstones not handled)."""
    target: Path = root / layer / f"{recording_id(video_id)}.rrd"
    versions: list[Path] = sorted(target.parent.glob(f"v*/{target.name}"), key=lambda path: path.parent.name)
    return versions[-1] if versions else target


WORLD: Final[str] = "world"
RIG: Final[str] = f"{WORLD}/rig_00"
CAM_WIDE: Final[str] = f"{RIG}/cam_00"
CAM_ULTRAWIDE: Final[str] = f"{RIG}/cam_01"
CAM_DEPTH: Final[str] = f"{RIG}/cam_02"
"""The ARKit low-resolution depth camera (exoego §4 ``kind = "depth"``), at the wide camera's pose."""
PINHOLE_WIDE: Final[str] = f"{CAM_WIDE}/pinhole"
PINHOLE_ULTRAWIDE: Final[str] = f"{CAM_ULTRAWIDE}/pinhole"
PINHOLE_DEPTH: Final[str] = f"{CAM_DEPTH}/pinhole"
"""The 256x192 depth grid's pinhole (the wide intrinsics scaled down)."""
VIDEO_WIDE: Final[str] = f"{PINHOLE_WIDE}/video"
VIDEO_ULTRAWIDE: Final[str] = f"{PINHOLE_ULTRAWIDE}/video"
DEPTH: Final[str] = f"{PINHOLE_DEPTH}/depth"
"""ARKit depth: a 10-bit ``DepthVideoStream`` in the dataforge ``depth`` layer."""
CONFIDENCE: Final[str] = f"{PINHOLE_DEPTH}/confidence"
# CA-1M laser ground truth (arkitscenes_download.ca1m): its own aligned frame, so it never moves the ARKit mesh and boxes.
LASER: Final[str] = f"{WORLD}/gt/laser"
"""Carries the static ARKit-from-FARO alignment."""
LASER_RIG: Final[str] = f"{LASER}/rig_00"
LASER_CAM_WIDE: Final[str] = f"{LASER_RIG}/cam_00"
LASER_PINHOLE_WIDE: Final[str] = f"{LASER_CAM_WIDE}/pinhole"
LASER_DEPTH: Final[str] = f"{LASER_PINHOLE_WIDE}/depth"
# PromptDA layer (written by the prompt-da package).
DEPTH_PROMPTDA: Final[str] = f"{PINHOLE_WIDE}/pred/promptda/depth"
"""PromptDA depth on the wide pixel grid: a 10-bit ``DepthVideoStream`` (``DEPTH_METER``), keyframe markers included."""
PROMPTDA_MESH: Final[str] = f"{WORLD}/pred/promptda/mesh"
# Frame-selection layer (written by the gauss-surf package).
SHARPNESS_WIDE: Final[str] = f"{PINHOLE_WIDE}/pred/frame_selection/sharpness"
SHARPNESS_ULTRAWIDE: Final[str] = f"{PINHOLE_ULTRAWIDE}/pred/frame_selection/sharpness"
FRAME_SELECTION_WIDE: Final[str] = f"{PINHOLE_WIDE}/pred/frame_selection/chosen"
FRAME_SELECTION_ULTRAWIDE: Final[str] = f"{PINHOLE_ULTRAWIDE}/pred/frame_selection/chosen"
# MoGe normals layer (written by the gauss-surf package): its own lower-resolution pinhole on the wide camera.
PINHOLE_MOGE: Final[str] = f"{CAM_WIDE}/pinhole_moge"
NORMALS_MOGE: Final[str] = f"{PINHOLE_MOGE}/normals"
# Rectified ultrawide layers (written by the gauss-surf package): their own pinhole on the ultrawide camera.
PINHOLE_ULTRAWIDE_RECT: Final[str] = f"{CAM_ULTRAWIDE}/pinhole_rect"
RGB_ULTRAWIDE_RECT: Final[str] = f"{PINHOLE_ULTRAWIDE_RECT}/rgb"
DEPTH_ULTRAWIDE_RECT: Final[str] = f"{PINHOLE_ULTRAWIDE_RECT}/depth"
NORMALS_ULTRAWIDE_RECT: Final[str] = f"{PINHOLE_ULTRAWIDE_RECT}/normals"
# Splat layer (written by the gauss-surf package).
SPLATS: Final[str] = f"{WORLD}/pred/gauss_surf/splats"
# Rendered splat-depth layer (written by the gauss-surf package).
DEPTH_SPLAT_WIDE: Final[str] = f"{PINHOLE_WIDE}/depth_splat"
DEPTH_SPLAT_ULTRAWIDE: Final[str] = f"{PINHOLE_ULTRAWIDE_RECT}/depth_splat"
# Splat fit-triage layer (written by the gauss-surf package).
NORMALS_SPLAT_WIDE: Final[str] = f"{PINHOLE_WIDE}/normals_splat"
RGB_SPLAT_ULTRAWIDE_RECT: Final[str] = f"{PINHOLE_ULTRAWIDE_RECT}/rgb_splat"
NORMALS_SPLAT_ULTRAWIDE_RECT: Final[str] = f"{PINHOLE_ULTRAWIDE_RECT}/normals_splat"
ERROR_RGB_ULTRAWIDE_RECT: Final[str] = f"{PINHOLE_ULTRAWIDE_RECT}/error_rgb"
ERROR_DEPTH_ULTRAWIDE_RECT: Final[str] = f"{PINHOLE_ULTRAWIDE_RECT}/error_depth"
ERROR_NORMAL_ULTRAWIDE_RECT: Final[str] = f"{PINHOLE_ULTRAWIDE_RECT}/error_normal"
