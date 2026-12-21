"""ARKitScenes ground truth: the ARKit mesh (``<video_id>_3dod_mesh.ply``) and the 3DOD oriented boxes (exoego §17).

Moved from ``arkitscenes_download.ingest.gt``. The mesh is read with numpy: the dataforge environment has no trimesh, and
every shipped mesh is the same VCGLIB binary PLY (float xyz, uchar rgba, triangle faces).
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
from jaxtyping import Float32, Float64, Int32, UInt8
from numpy import ndarray
from scipy.spatial.transform import Rotation
from serde import SerdeError, field, serde
from serde.json import from_json

from dataforge import schema

PLY_TYPES: dict[str, str] = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "int": "<i4", "int32": "<i4", "uint": "<u4"}
"""PLY scalar type names -> little-endian numpy dtypes."""


@serde
@dataclass(frozen=True, slots=True)
class AppleObb:
    """``segments.obbAligned`` of one Apple 3DOD annotation (partial schema: other keys are Apple's, not checked)."""

    centroid: Float64[ndarray, "3"]
    """World-frame box center in metres."""
    axes_lengths: Float64[ndarray, "3"] = field(rename="axesLengths")
    """Full box extents along its axes."""
    normalized_axes: Float64[ndarray, "9"] = field(rename="normalizedAxes")
    """Row-major 3x3 whose rows are the box axes in world coordinates."""


@serde
@dataclass(frozen=True, slots=True)
class AppleSegments:
    """The ``segments`` record of one annotation; only the oriented box is read."""

    obb_aligned: AppleObb = field(rename="obbAligned")
    """The oriented bounding box."""


@serde
@dataclass(frozen=True, slots=True)
class AppleAnnotation:
    """One labelled object of ``<video_id>_3dod_annotation.json``."""

    label: str
    """Semantic category label."""
    uid: str
    """Stable annotation identifier."""
    segments: AppleSegments
    """Geometry of the object."""


@serde
@dataclass(frozen=True, slots=True)
class AppleAnnotationFile:
    """``<video_id>_3dod_annotation.json`` as far as the converter reads it."""

    data: list[AppleAnnotation]
    """Every annotated object of the capture."""


@dataclass(frozen=True, slots=True)
class GroundTruthBox:
    """One world-frame oriented annotation box."""

    center_xyz: Float64[ndarray, "3"]
    """World-frame center in metres."""
    half_sizes_xyz: Float64[ndarray, "3"]
    """Half extents along the box axes."""
    world_R_box: Float64[ndarray, "3 3"]
    """Proper box-to-world rotation (determinant +1)."""
    label: str
    """Semantic category label."""
    uid: str
    """Stable annotation identifier."""


@dataclass(frozen=True, slots=True)
class PlyMesh:
    """A triangle mesh with per-vertex colours, as the ARKit mesh ships."""

    vertices: Float32[ndarray, "v 3"]
    """Vertex positions in metres, world frame."""
    colors: UInt8[ndarray, "v 4"]
    """Per-vertex RGBA."""
    triangles: Int32[ndarray, "f 3"]
    """Vertex indices of each triangle."""


def stable_label_color(label: str) -> tuple[int, int, int]:
    """Return a bright deterministic RGB color shared by 2D and 3D boxes."""
    digest: bytes = hashlib.sha256(label.encode()).digest()
    return tuple(80 + value % 176 for value in digest[:3])  # type: ignore[return-value]


def load_ground_truth_boxes(sequence_dir: Path, video_id: str) -> list[GroundTruthBox]:
    """Load oriented box annotations in world coordinates."""
    path: Path = sequence_dir / f"{video_id}_3dod_annotation.json"
    try:
        annotations: AppleAnnotationFile = from_json(AppleAnnotationFile, path.read_text())
    except SerdeError as error:
        raise ValueError(f"{path}: {error}") from error
    boxes: list[GroundTruthBox] = []
    for item in annotations.data:
        obb: AppleObb = item.segments.obb_aligned
        # normalizedAxes rows are the box axes in world coordinates: world = axes.T @ local + center (Apple's
        # compute_box_3d), so axes.T is box-to-world. A box is unchanged by flipping one axis, which makes a mirrored
        # axis set a proper rotation.
        world_R_box: Float64[ndarray, "3 3"] = obb.normalized_axes.reshape(3, 3).T
        if np.linalg.det(world_R_box) < 0.0:
            world_R_box = world_R_box @ np.diag([1.0, 1.0, -1.0])
        boxes.append(GroundTruthBox(center_xyz=obb.centroid, half_sizes_xyz=obb.axes_lengths / 2.0, world_R_box=world_R_box, label=item.label, uid=item.uid))
    return boxes


def read_ply_mesh(path: Path) -> PlyMesh:
    """Read a binary little-endian PLY of coloured vertices and triangle faces.

    Raises:
        ValueError: Another PLY flavour (ASCII, big-endian, polygons that are not triangles, no colour) or a malformed
            header (binary bytes, an unknown scalar type, a short line), named with the file.
    """
    try:
        return _parse_ply_mesh(path)
    except (ValueError, IndexError, KeyError) as error:  # UnicodeDecodeError is a ValueError
        raise ValueError(f"{path}: {error if isinstance(error, ValueError) else f'malformed PLY header ({error!r})'}") from error


def _parse_ply_mesh(path: Path) -> PlyMesh:
    """``read_ply_mesh`` without the file name on its errors."""
    with path.open("rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError("not a PLY file")
        header: list[list[str]] = []
        while (line := stream.readline()) and line.strip() != b"end_header":
            header.append(line.decode("ascii").split())
        data: bytes = stream.read()
    if ["format", "binary_little_endian", "1.0"] not in header:
        raise ValueError("only binary_little_endian PLY is read")
    elements: list[tuple[str, int, list[list[str]]]] = []
    for words in header:
        if words[0] == "element":
            elements.append((words[1], int(words[2]), []))
        elif words[0] == "property":
            elements[-1][2].append(words[1:])
    if [name for name, _, _ in elements] != ["vertex", "face"]:
        raise ValueError(f"expected a vertex then a face element, got {[name for name, _, _ in elements]}")
    (_, num_vertices, vertex_properties), (_, num_faces, face_properties) = elements
    vertex_dtype: np.dtype = np.dtype([(words[1], PLY_TYPES[words[0]]) for words in vertex_properties])
    if len(face_properties) != 1 or face_properties[0][0] != "list":
        raise ValueError(f"faces must hold one index list, got {face_properties}")
    _, count_type, index_type, _ = face_properties[0]
    face_dtype: np.dtype = np.dtype([("count", PLY_TYPES[count_type]), ("indices", PLY_TYPES[index_type], (3,))])
    vertex_bytes: int = num_vertices * vertex_dtype.itemsize
    if len(data) != vertex_bytes + num_faces * face_dtype.itemsize:
        raise ValueError(f"{len(data)} payload bytes do not fit {num_vertices} vertices and {num_faces} triangles")
    vertex_rows: ndarray = np.frombuffer(data, dtype=vertex_dtype, count=num_vertices)
    face_rows: ndarray = np.frombuffer(data, dtype=face_dtype, count=num_faces, offset=vertex_bytes)
    if not np.all(face_rows["count"] == 3):
        raise ValueError("not every face is a triangle")
    if not {"red", "green", "blue"} <= set(vertex_dtype.names or ()):
        raise ValueError("vertices carry no colour")
    alpha: ndarray = vertex_rows["alpha"] if "alpha" in (vertex_dtype.names or ()) else np.full(num_vertices, 255, dtype=np.uint8)
    return PlyMesh(
        vertices=np.stack([vertex_rows["x"], vertex_rows["y"], vertex_rows["z"]], axis=1).astype(np.float32),
        colors=np.stack([vertex_rows["red"], vertex_rows["green"], vertex_rows["blue"], alpha], axis=1).astype(np.uint8),
        triangles=face_rows["indices"].astype(np.int32),
    )


def log_env_mesh(recording: rr.RecordingStream, sequence_dir: Path, video_id: str) -> int:
    """Log the reconstructed ARKit mesh at ``/world/gt/env_mesh`` and return its vertex count."""
    mesh: PlyMesh = read_ply_mesh(sequence_dir / f"{video_id}_3dod_mesh.ply")
    recording.log(
        schema.env_mesh_path(),
        rr.Mesh3D(
            vertex_positions=mesh.vertices,
            vertex_colors=mesh.colors,
            triangle_indices=mesh.triangles,
            face_rendering=rr.components.MeshFaceRendering.Front,
        ),
        static=True,
    )
    return len(mesh.vertices)


def log_boxes(recording: rr.RecordingStream, sequence_dir: Path, video_id: str) -> int:
    """Log every annotated oriented box at ``/world/gt/boxes`` (exoego §17) and return the box count.

    One entity holds every box: entity paths become dataset schema columns in the catalog, so per-box paths widened the
    schema with the box count and slowed registration. A capture without annotations gets an empty batch.
    """
    boxes: list[GroundTruthBox] = load_ground_truth_boxes(sequence_dir, video_id)
    quaternions_n4: Float64[ndarray, "n 4"] = (
        Rotation.from_matrix(np.stack([box.world_R_box for box in boxes])).as_quat() if boxes else np.zeros((0, 4), dtype=np.float64)
    )
    recording.log(
        schema.boxes3d_path(),
        rr.Boxes3D(
            centers=np.asarray([box.center_xyz for box in boxes], dtype=np.float64).reshape(-1, 3),
            half_sizes=np.asarray([box.half_sizes_xyz for box in boxes], dtype=np.float64).reshape(-1, 3),
            quaternions=quaternions_n4,
            labels=[box.label for box in boxes],
            colors=[stable_label_color(box.label) for box in boxes],
        ),
        rr.AnyValues(instance_id=pa.array([box.uid for box in boxes], type=pa.string()), source=f"{video_id}_3dod_annotation.json"),
        static=True,
    )
    return len(boxes)
