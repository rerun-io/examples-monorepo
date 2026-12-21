"""SelfCap rig facts shared by ingest, layouts and the curate tools.

Outside ``dataforge.datasets`` on purpose: importing ``dataforge.datasets.*`` needs httpx, which the selfcap-soma
environment lacks.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
from jaxtyping import Bool, Float64
from numpy import ndarray
from scipy.spatial.transform import Rotation
from serde import serde

from dataforge import schema

SOMA_MESH: str = "/world/pred/soma_x/mesh"
"""Fitted SOMA mesh, from the ``soma`` layer."""
SOMA_XLO: str = "/world/pred/soma_x/mesh_xlo"
"""Low-vertex SOMA mesh, from the ``soma_xlo`` layer."""
SOMA_LAYER: str = "soma"
"""Layer that carries ``SOMA_MESH``."""
SOMA_QUALITY_PROPERTY: str = "soma_quality"
"""Property group of a segment's fit quality: its columns are ``property:soma_quality:<field>``."""
SOMA_METRICS: tuple[str, ...] = ("body", "shoulders", "ears", "hands")
"""Body parts with a residual in the quality record: its fields are ``<metric>_median_mm``."""

SKELETON: str = "/world/skeleton"
"""Display skeleton shared by the fitted body and measured Quest hands."""
SOMA_JOINTS: str = "/world/pred/soma_x/joints"
"""Fitted SOMA joints in world metres."""
SOMA_EARS: str = "/world/pred/soma_x/ears"
"""Fitted SOMA ears in world metres."""
SAPIENS2_XYZ: str = "/world/gt/sapiens2/coco133_xyz"
"""Triangulated Sapiens2 keypoints retained at their production entity."""
PREDICTIONS: str = "/world/pred"
"""Parent annotation context for predicted world keypoints."""


EGO_STREAM_LAYOUTS: tuple[tuple[str, str], ...] = (("rgb", "center"), ("left", "left"), ("right", "right"))
"""OAK stream name → ``positional_layout`` in ``ego/calibration.json``, in cam_00..cam_02 order.

Keying on ``positional_layout`` rather than ``camera_id`` because the OAK's
``CAM_A``/``CAM_B``/``CAM_C`` lettering is device-firmware detail.
"""
QUEST_STREAM_LAYOUTS: tuple[tuple[str, str], ...] = (("left", "left"), ("right", "right"))
"""Quest stream name → ``positional_layout``, in cam_00..cam_01 order."""
IMU_DEVICE: int = 0
"""The OAK ships one IMU, so the ego rig has a single ``imu_00``."""
DEFAULT_EXO_CAMERAS: int = 4
"""Exo device count in 2937 of the 3085 readable ``cut`` episodes; shapes the dataset-wide blueprint."""

def rig_label_path(rig: int) -> str:
    """``.../rig_NN/cam_00/rig_label`` — the small labelled point that names a phone rig, at its camera."""
    return f"{schema.cam_path(rig, 0)}/rig_label"


HeadConvention: TypeAlias = Literal["RDF", "RUB"]


@dataclass(frozen=True, slots=True)
class HeadAxes:
    """Read-side orientations in RDF, with the source convention for provenance."""

    quaternions: Float64[ndarray, "n 4"]
    """Head-to-world xyzw orientations; invalid rows keep their source values."""
    convention: HeadConvention
    """Axes stored in the base recording."""

    @property
    def recorded_T_rdf(self) -> Float64[ndarray, "4 4"]:
        """RDF head frame to the unchanged base rig frame."""
        return recorded_head_basis(self.convention)


def recorded_head_basis(convention: HeadConvention) -> Float64[ndarray, "4 4"]:
    """RDF axes expressed in the unchanged recorded head frame."""
    return np.diag([1.0, -1.0, -1.0, 1.0]) if convention == "RUB" else np.eye(4)


def rdf_head(quaternions: Float64[ndarray, "n 4"], source_convention: HeadConvention = "RDF") -> HeadAxes:
    """Normalize SelfCap head axes without changing the stored recording.

    Camera-50 captures can store RUB axes. A worn headset's down axis points
    down in the Y-up world; a positive median world-Y component marks RUB.
    Right-multiplication by a 180-degree x rotation converts it to RDF.

    Args:
        quaternions: Float64[n, 4] head-to-world xyzw orientations.
        source_convention: Keep the recorded axes when an earlier catalog read
            has already normalized the quaternions.

    Returns:
        RDF quaternions and the basis needed to attach recorded extrinsics.
    """
    valid: Bool[ndarray, "n"] = np.isfinite(quaternions).all(-1) & (np.linalg.norm(quaternions, axis=-1) > 0.5)
    if not valid.any() or np.median(Rotation.from_quat(quaternions[valid]).as_matrix()[:, 1, 1]) <= 0.0:
        return HeadAxes(quaternions, source_convention)
    x, y, z, w = quaternions.T
    return HeadAxes(np.stack([w, z, -y, -x], axis=1), "RUB")


def oak_rig_of(phones: int, present: Collection[str], *, ego_rigs: Collection[int] = ()) -> int:
    """Prefer the discovered ego rig, then the legacy OAK left camera, else the reserved slot."""
    if len(ego_rigs) == 1:
        return next(iter(ego_rigs))
    return phones if schema.video_path(phones, 1) in present else DEFAULT_EXO_CAMERAS


@serde
@dataclass(frozen=True, slots=True)
class SyncRecord:
    """Partial read contract for aligned clocks; unrelated producer fields may grow."""

    offsets_ms: dict[str, float | None]
    """Capture-to-video offsets in milliseconds; unused devices may have no clock."""

    def require_offset(self, device: str) -> float:
        """Require only the clock this consumer uses."""
        value = self.offsets_ms.get(device)
        if value is None or not np.isfinite(value):
            raise ValueError(f"missing finite clock offset for {device}")
        return value


OAK_HAND_BASES: tuple[tuple[Literal["left", "right"], int], ...] = (("left", 91), ("right", 112))
"""EgoHand calibration layers use dense COCO-133: each hand occupies 21 consecutive slots."""


def oak_egohand_path(rig: int, cam: int) -> str:
    """Dense COCO-133 EgoHand calibration pixels, with raw scores on the ``confidence`` component."""
    return schema.coco133_uv_path(rig, cam, pred="egohand_calib")
