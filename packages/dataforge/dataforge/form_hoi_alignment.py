"""How well FORM-HOI's two body releases agree with each other, with the human masks and with the depth.

Pure numpy, scipy and OpenCV, on the ``BodyTrack`` of each model (world metres) and the calibration of each view:

- SOMA vs MHR: the distance between corresponding joints (``JOINT_PAIRS``: SOMA's joint centres against SAM 3D Body's
  keypoints, so a few centimetres of offset at the hips and shoulders is the definition, not an error) and the symmetric
  surface-to-surface distance between the two meshes.
- Each model vs video: the mesh rasterised into each view at native resolution against the human mask: IoU and the
  symmetric mean distance between the two silhouette boundaries in pixels.
- Each model vs depth: the back-projected depth pixels inside the human mask against the mesh surface, signed along the
  camera ray (``signed_depth_residual_mm``).

Distances to a surface are distances to a dense sample of it (``surface_samples``: vertices plus 4 points per triangle),
so they overstate the true point-to-triangle distance by at most a fraction of the triangle size (~2 mm on MHR lod1).
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow as pa
from jaxtyping import Bool, Float32, Float64, Int32, UInt8, UInt16, UInt32
from numpy import ndarray
from rerun.experimental import Hdf5Reader
from scipy.spatial import KDTree

JOINT_PAIRS: tuple[tuple[str, str], ...] = (
    ("LeftArm", "left_shoulder"),
    ("RightArm", "right_shoulder"),
    ("LeftForeArm", "left_elbow"),
    ("RightForeArm", "right_elbow"),
    ("LeftHand", "left_wrist"),
    ("RightHand", "right_wrist"),
    ("LeftLeg", "left_hip"),
    ("RightLeg", "right_hip"),
    ("LeftShin", "left_knee"),
    ("RightShin", "right_knee"),
    ("LeftFoot", "left_ankle"),
    ("RightFoot", "right_ankle"),
    ("LeftHandThumbEnd", "left_thumb4"),
    ("RightHandThumbEnd", "right_thumb4"),
    ("LeftHandIndexEnd", "left_forefinger4"),
    ("RightHandIndexEnd", "right_forefinger4"),
    ("LeftHandMiddleEnd", "left_middle_finger4"),
    ("RightHandMiddleEnd", "right_middle_finger4"),
    ("LeftHandRingEnd", "left_ring_finger4"),
    ("RightHandRingEnd", "right_ring_finger4"),
    ("LeftHandPinkyEnd", "left_pinky_finger4"),
    ("RightHandPinkyEnd", "right_pinky_finger4"),
)
"""(SOMA joint, MHR-70 keypoint) pairs that name the same body point: limb joints and finger tips."""
FACE_SAMPLES: tuple[tuple[float, float, float], ...] = ((1 / 3, 1 / 3, 1 / 3), (2 / 3, 1 / 6, 1 / 6), (1 / 6, 2 / 3, 1 / 6), (1 / 6, 1 / 6, 2 / 3))
"""Barycentric points sampled on every triangle (``surface_samples``)."""


@dataclass(frozen=True, slots=True)
class Summary:
    """Statistics of one distance set."""

    mean: float
    median: float
    p95: float
    max: float
    count: int

    @staticmethod
    def of(values: Float64[ndarray, "n"]) -> "Summary":
        """Statistics of the finite values; NaN everywhere when there are none."""
        finite: Float64[ndarray, "k"] = values[np.isfinite(values)]
        if len(finite) == 0:
            return Summary(float("nan"), float("nan"), float("nan"), float("nan"), 0)
        return Summary(float(finite.mean()), float(np.median(finite)), float(np.percentile(finite, 95)), float(finite.max()), len(finite))


def joint_pairs_index(soma_names: tuple[str, ...], mhr_names: tuple[str, ...]) -> tuple[list[int], list[int]]:
    """Indices of ``JOINT_PAIRS`` in each model's joint list."""
    return [soma_names.index(soma) for soma, _ in JOINT_PAIRS], [mhr_names.index(mhr) for _, mhr in JOINT_PAIRS]


def joint_distances_mm(soma_joints: Float32[ndarray, "t js 3"], mhr_joints: Float32[ndarray, "t jm 3"], pairs: tuple[list[int], list[int]]) -> Float64[ndarray, "t p"]:
    """Distance of every ``JOINT_PAIRS`` pair on every frame, millimetres."""
    difference: Float64[ndarray, "t p 3"] = soma_joints[:, pairs[0]].astype(np.float64) - mhr_joints[:, pairs[1]].astype(np.float64)
    return np.linalg.norm(difference, axis=-1) * 1000.0


def surface_samples(vertices: Float32[ndarray, "v 3"], faces: UInt32[ndarray, "f 3"]) -> Float32[ndarray, "s 3"]:
    """The vertices plus ``FACE_SAMPLES`` points on every triangle: a dense stand-in for the surface."""
    corners: Float32[ndarray, "f 3 3"] = vertices[faces]
    weights: Float32[ndarray, "b 3"] = np.asarray(FACE_SAMPLES, dtype=np.float32)
    inside: Float32[ndarray, "f b 3"] = np.einsum("bk,fkc->fbc", weights, corners)
    return np.concatenate([vertices, inside.reshape(-1, 3)])


def surface_distance_mm(
    vertices_a: Float32[ndarray, "va 3"], faces_a: UInt32[ndarray, "fa 3"], vertices_b: Float32[ndarray, "vb 3"], faces_b: UInt32[ndarray, "fb 3"]
) -> Float64[ndarray, "n"]:
    """Symmetric surface-to-surface distances of one frame, millimetres: every sample of A to B, then every sample of B to A."""
    samples_a: Float32[ndarray, "sa 3"] = surface_samples(vertices_a, faces_a)
    samples_b: Float32[ndarray, "sb 3"] = surface_samples(vertices_b, faces_b)
    a_to_b: Float64[ndarray, "sa"] = KDTree(samples_b).query(samples_a)[0]
    b_to_a: Float64[ndarray, "sb"] = KDTree(samples_a).query(samples_b)[0]
    return np.concatenate([a_to_b, b_to_a]) * 1000.0


def project_px(points_world: Float32[ndarray, "n 3"], intrinsics: Float64[ndarray, "3 3"], cam_T_world: Float64[ndarray, "4 4"]) -> Float64[ndarray, "n 3"]:
    """Pixel coordinates (u, v) and camera depth z of world points (OpenCV pinhole, no distortion)."""
    camera: Float64[ndarray, "n 3"] = points_world.astype(np.float64) @ cam_T_world[:3, :3].T + cam_T_world[:3, 3]
    uv: Float64[ndarray, "n 2"] = (camera @ intrinsics.T)[:, :2] / camera[:, 2:3]
    return np.concatenate([uv, camera[:, 2:3]], axis=1)


def silhouette(
    vertices_world: Float32[ndarray, "v 3"], faces: UInt32[ndarray, "f 3"], intrinsics: Float64[ndarray, "3 3"], cam_T_world: Float64[ndarray, "4 4"], size_wh: tuple[int, int]
) -> Bool[ndarray, "h w"]:
    """The mesh's silhouette in one view: every triangle in front of the camera filled (pixel centres at integer coordinates).

    Each triangle is filled on its own: one ``cv2.fillPoly`` over all of them treats overlapping triangles as one polygon
    with self-intersections and leaves holes where they overlap (18 % of a SOMA silhouette on the probe episode).
    """
    projected: Float64[ndarray, "v 3"] = project_px(vertices_world, intrinsics, cam_T_world)
    in_front: Bool[ndarray, "f"] = (projected[faces, 2] > 1e-3).all(axis=1)
    # 4 fractional bits: sub-pixel triangle edges, so a thin limb does not lose a pixel of width to rounding.
    triangles: Int32[ndarray, "k 3 2"] = np.round(projected[faces[in_front], :2] * 16.0).astype(np.int32)
    canvas: UInt8[ndarray, "h w"] = np.zeros((size_wh[1], size_wh[0]), dtype=np.uint8)
    for triangle in triangles:
        cv2.fillConvexPoly(canvas, triangle, 1, lineType=cv2.LINE_8, shift=4)
    return canvas.astype(bool)


@dataclass(frozen=True, slots=True)
class MaskAgreement:
    """A rendered silhouette against a mask in one view and frame."""

    iou: float
    """Intersection over union; NaN when both are empty."""
    boundary_px: float
    """Symmetric mean distance between the two boundaries, pixels; NaN when either is empty."""


def boundary(mask: Bool[ndarray, "h w"]) -> Bool[ndarray, "h w"]:
    """Pixels of ``mask`` with a 4-neighbour outside it."""
    eroded: UInt8[ndarray, "h w"] = cv2.erode(mask.astype(np.uint8), np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return mask & ~eroded.astype(bool)


def mask_agreement(rendered: Bool[ndarray, "h w"], mask: Bool[ndarray, "h w"]) -> MaskAgreement:
    """IoU and the symmetric mean boundary distance of a rendered silhouette against a mask."""
    union: int = int((rendered | mask).sum())
    iou: float = float((rendered & mask).sum()) / union if union else float("nan")
    edge_rendered: Bool[ndarray, "h w"] = boundary(rendered)
    edge_mask: Bool[ndarray, "h w"] = boundary(mask)
    if not edge_rendered.any() or not edge_mask.any():
        return MaskAgreement(iou, float("nan"))
    # distanceTransform measures to the nearest zero pixel, so each boundary becomes the zeros of its own map.
    to_mask: Float32[ndarray, "h w"] = cv2.distanceTransform((~edge_mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    to_rendered: Float32[ndarray, "h w"] = cv2.distanceTransform((~edge_rendered).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    distances: Float32[ndarray, "n"] = np.concatenate([to_mask[edge_rendered], to_rendered[edge_mask]])
    return MaskAgreement(iou, float(distances.mean()))


def depth_points_world(
    depth_m: Float32[ndarray, "h w"], mask: Bool[ndarray, "h w"], intrinsics: Float64[ndarray, "3 3"], world_T_cam: Float64[ndarray, "4 4"]
) -> Float32[ndarray, "n 3"]:
    """The depth pixels inside ``mask`` with a finite positive depth, back-projected into the world, metres."""
    rows, columns = np.nonzero(mask & np.isfinite(depth_m) & (depth_m > 0))
    z: Float64[ndarray, "n"] = depth_m[rows, columns].astype(np.float64)
    x: Float64[ndarray, "n"] = (columns - intrinsics[0, 2]) / intrinsics[0, 0] * z
    y: Float64[ndarray, "n"] = (rows - intrinsics[1, 2]) / intrinsics[1, 1] * z
    camera: Float64[ndarray, "n 3"] = np.stack([x, y, z], axis=1)
    return (camera @ world_T_cam[:3, :3].T + world_T_cam[:3, 3]).astype(np.float32)



def human_masks(path: Path, size_wh: tuple[int, int]) -> Iterator[Bool[ndarray, "h w"]]:
    """Every frame of a release mask file (``frames``: n x h x w, values 0 or 255) in order, through Rerun's ``Hdf5Reader``."""
    for chunk in Hdf5Reader(path).stream(ignore_datasets=[]):
        if chunk.entity_path.startswith("/__hdf5_properties"):
            continue
        frames: pa.ListArray = chunk.to_record_batch().column("frames")
        pixels: UInt8[ndarray, "k"] = frames.values.values.to_numpy(zero_copy_only=False)
        yield from (pixels.reshape(len(frames), size_wh[1], size_wh[0]) > 0)


DEPTH_CODE_SCALE: float = 65535.0
"""FORM-HOI depth codes are inverse depth: ``depth_m = DEPTH_CODE_SCALE / code - 1``; code 0 is no depth (coordinator, 2026-12-12)."""
DEPTH_MASK_ERODE_PX: int = 2
"""Human-mask erosion on the depth grid before sampling depth: the stereo depth smears across the silhouette edge, and
those mixed pixels measure the edge, not the body."""


def depth_codes(path: Path) -> Iterator[UInt16[ndarray, "h w"]]:
    """Every frame of a release depth video (FFV1 gray16le in Matroska) in order.

    Measurement only, through PyAV: Rerun's ``Mp4Reader`` reads MP4 containers only ("ftyp not found" on this Matroska
    file), and the depth layer is W1's (it carries the converted ``DepthVideoStream``).
    """
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            yield frame.to_ndarray(format="gray16le")


def decode_depth_m(codes: UInt16[ndarray, "h w"]) -> Float32[ndarray, "h w"]:
    """Metric depth of release depth codes; NaN where the code is 0 (no depth)."""
    values: Float32[ndarray, "h w"] = codes.astype(np.float32)
    with np.errstate(divide="ignore"):
        depth: Float32[ndarray, "h w"] = np.float32(DEPTH_CODE_SCALE) / values - np.float32(1.0)
    depth[codes == 0] = np.nan
    return depth


def depth_grid_mask(mask: Bool[ndarray, "H W"], size_wh: tuple[int, int]) -> Bool[ndarray, "h w"]:
    """A colour-grid mask on the depth grid: covered on more than half of each depth pixel, then eroded by ``DEPTH_MASK_ERODE_PX``."""
    coverage: Float32[ndarray, "h w"] = cv2.resize(mask.astype(np.float32), size_wh, interpolation=cv2.INTER_AREA)
    kernel: UInt8[ndarray, "k k"] = np.ones((2 * DEPTH_MASK_ERODE_PX + 1, 2 * DEPTH_MASK_ERODE_PX + 1), dtype=np.uint8)
    return cv2.erode((coverage > 0.5).astype(np.uint8), kernel).astype(bool)


def signed_depth_residual_mm(
    vertices_world: Float32[ndarray, "v 3"], faces: UInt32[ndarray, "f 3"], points_world: Float32[ndarray, "n 3"], camera_world: Float64[ndarray, "3"]
) -> Float64[ndarray, "n"]:
    """Distance of each depth point to the mesh surface, millimetres, signed along the camera ray: positive where the depth
    lies behind the surface (farther from the camera), negative in front of it."""
    surface: Float32[ndarray, "s 3"] = surface_samples(vertices_world, faces)
    distance, nearest = KDTree(surface).query(points_world)
    rays: Float64[ndarray, "n 3"] = points_world.astype(np.float64) - camera_world
    along: Float64[ndarray, "n"] = np.einsum("nc,nc->n", points_world.astype(np.float64) - surface[nearest], rays)
    return np.where(along >= 0.0, distance, -distance) * 1000.0
