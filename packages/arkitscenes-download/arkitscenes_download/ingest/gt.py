"""Ground-truth mesh and oriented box logging."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rerun as rr
import trimesh
from jaxtyping import Float64
from scipy.spatial.transform import Rotation
from simplecv.rerun_log_utils import mesh_bounding_geometry

from arkitscenes_download.ingest.paths import ARKIT_MESH, GT_BOXES


@dataclass(frozen=True, slots=True)
class GroundTruthBox:
    """One world-frame oriented annotation box."""

    center_xyz: Float64[np.ndarray, "3"]
    """World-frame center in metres."""
    half_sizes_xyz: Float64[np.ndarray, "3"]
    """Half extents along the box axes."""
    world_R_box: Float64[np.ndarray, "3 3"]
    """Proper box-to-world rotation (determinant +1)."""
    label: str
    """Semantic category label."""
    uid: str
    """Stable annotation identifier."""


@dataclass(frozen=True, slots=True)
class ArkitMeshSummary:
    """Framing geometry from the ARKit mesh layer."""

    mesh_center_xyz: Float64[np.ndarray, "3"]
    """World-frame center of the mesh's axis-aligned bounds."""
    bounding_radius_m: float
    """Radius of the vertex bounding sphere around that center."""


def stable_label_color(label: str) -> tuple[int, int, int]:
    """Return a bright deterministic RGB color shared by 2D and 3D boxes."""
    digest: bytes = hashlib.sha256(label.encode()).digest()
    return tuple(80 + value % 176 for value in digest[:3])  # type: ignore[return-value]


def load_ground_truth_boxes(sequence_dir: Path, video_id: str) -> list[GroundTruthBox]:
    """Load oriented box annotations in world coordinates."""
    annotations: dict[str, Any] = json.loads((sequence_dir / f"{video_id}_3dod_annotation.json").read_text())
    boxes: list[GroundTruthBox] = []
    for item in annotations["data"]:
        box: dict[str, Any] = item["segments"]["obbAligned"]
        # normalizedAxes rows are the box axes in world coordinates: world = axes.T @ local + center (Apple's
        # compute_box_3d), so axes.T is box-to-world. A box is unchanged by flipping one axis, which makes a mirrored
        # axis set a proper rotation.
        world_R_box: Float64[np.ndarray, "3 3"] = np.asarray(box["normalizedAxes"], dtype=np.float64).reshape(3, 3).T
        if np.linalg.det(world_R_box) < 0.0:
            world_R_box = world_R_box @ np.diag([1.0, 1.0, -1.0])
        boxes.append(
            GroundTruthBox(
                center_xyz=np.asarray(box["centroid"], dtype=np.float64),
                half_sizes_xyz=np.asarray(box["axesLengths"], dtype=np.float64) / 2.0,
                world_R_box=world_R_box,
                label=str(item["label"]),
                uid=str(item["uid"]),
            )
        )
    return boxes


def log_arkit_mesh(sequence_dir: Path, video_id: str, recording: rr.RecordingStream) -> ArkitMeshSummary:
    """Log the reconstructed ARKit mesh and return its framing geometry."""
    loaded = trimesh.load(sequence_dir / f"{video_id}_3dod_mesh.ply", process=False)
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"expected a single triangle mesh in {video_id}_3dod_mesh.ply, got {type(loaded).__name__}")
    vertices: Float64[np.ndarray, "n 3"] = np.asarray(loaded.vertices, dtype=np.float64)
    mesh_center_xyz: Float64[np.ndarray, "3"]
    bounding_radius_m: float
    mesh_center_xyz, bounding_radius_m = mesh_bounding_geometry(vertices)
    recording.log(
        ARKIT_MESH,
        rr.Mesh3D(
            vertex_positions=vertices,
            vertex_colors=np.asarray(loaded.visual.vertex_colors),  # pyrefly: ignore  # missing-attribute
            triangle_indices=np.asarray(loaded.faces),
            face_rendering=rr.components.MeshFaceRendering.Front,
        ),
        static=True,
    )
    return ArkitMeshSummary(mesh_center_xyz=mesh_center_xyz, bounding_radius_m=bounding_radius_m)


def log_gt_boxes(sequence_dir: Path, video_id: str, recording: rr.RecordingStream) -> int:
    """Log each annotated oriented box and return the box count."""
    boxes: list[GroundTruthBox] = load_ground_truth_boxes(sequence_dir, video_id)
    if not boxes:
        # Some captures legitimately have no 3DOD annotations. A chunkless RRD
        # fails `rrd verify` and registers as NO layer at all, so an explicit
        # marker keeps the required-eight-layer contract and makes "no boxes"
        # queryable (the one-shot migration used the same marker).
        recording.log(GT_BOXES, rr.AnyValues(box_count=0), static=True)
        return 0
    # One entity holds every box: entity paths become dataset schema columns in the catalog, so per-box paths
    # widened the schema with the box count and slowed registration. The uid rides along per box.
    # Boxes3D rotates each box about its own center.
    quaternions_n4: Float64[np.ndarray, "n 4"] = Rotation.from_matrix(np.stack([box.world_R_box for box in boxes])).as_quat()
    recording.log(
        GT_BOXES,
        rr.Boxes3D(
            centers=[box.center_xyz for box in boxes],
            half_sizes=[box.half_sizes_xyz for box in boxes],
            quaternions=quaternions_n4,
            labels=[box.label for box in boxes],
            colors=[stable_label_color(box.label) for box in boxes],
        ),
        static=True,
    )
    recording.log(GT_BOXES, rr.AnyValues(uid=[box.uid for box in boxes]), static=True)
    return len(boxes)
