"""How well FORM-HOI's two body releases agree with each other, with the human masks and with the depth.

A check of the release, not part of the conversion: ``dataforge-form-hoi-check`` runs it and prints the table (``measure``,
``print_table``). Numpy, scipy and OpenCV, on the ``BodyTrack`` of each model (world metres) and the calibration of each view:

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

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from jaxtyping import Bool, Float32, Float64, Int32, Int64, UInt8, UInt32
from numpy import ndarray
from scipy.spatial import KDTree

from dataforge.datasets.form_hoi_body import BodyModel, BodyTrack
from dataforge.datasets.form_hoi_depth import depth_m_from_pixels, iter_depth_pixels
from dataforge.datasets.form_hoi_masks import mask_frames
from dataforge.datasets.form_hoi_source import DEPTH_SCALE, FormHoiCamera, FormHoiEpisode
from dataforge.identity import SequenceIdentity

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



DEPTH_MASK_ERODE_PX: int = 2
"""Human-mask erosion on the depth grid before sampling depth: the stereo depth smears across the silhouette edge, and
those mixed pixels measure the edge, not the body."""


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


@dataclass(frozen=True, slots=True)
class ViewAgreement:
    """One model against the human mask of one view, on the measured frames."""

    iou: Float64[ndarray, "k"]
    """IoU per measured frame."""
    boundary_px: Float64[ndarray, "k"]
    """Symmetric mean boundary distance per measured frame, pixels."""
    depth_mm: list[Float64[ndarray, "n"]]
    """Per measured frame: the signed distance of each depth point inside the human mask to the mesh surface
    (``signed_depth_residual_mm``; positive = depth behind the surface)."""
    depth_range_m: list[Float64[ndarray, "n"]]
    """Per measured frame: the camera distance of each of those depth points."""


@dataclass(frozen=True, slots=True)
class Alignment:
    """A segment's alignment numbers on its measured frames."""

    frames: Int64[ndarray, "k"]
    """Measured frame indices."""
    failed: Bool[ndarray, "k"]
    """Measured frames inside ``failure_segments.json``."""
    joint_mm: Float64[ndarray, "k p"]
    """SOMA-MHR distance per ``JOINT_PAIRS`` pair."""
    joint_offset_mm: Float64[ndarray, "3"]
    """Mean SOMA minus MHR joint position, world axes."""
    surface_mm: list[Float64[ndarray, "n"]]
    """Symmetric surface distances per measured frame."""
    views: dict[tuple[BodyModel, str], ViewAgreement]
    """Mask agreement per model and view."""


def measure_view(episode: FormHoiEpisode, tracks: dict[BodyModel, BodyTrack], camera: FormHoiCamera, frames: Int64[ndarray, "k"]) -> dict[BodyModel, ViewAgreement]:
    """Each model against one view's human mask and depth on the measured ``frames``."""
    measured: set[int] = set(frames.tolist())
    scores: dict[BodyModel, list[MaskAgreement]] = {"soma": [], "mhr": []}
    residuals: dict[BodyModel, list[Float64[ndarray, "n"]]] = {"soma": [], "mhr": []}
    ranges: list[Float64[ndarray, "n"]] = []
    size_wh: tuple[int, int] = (camera.width, camera.height)
    depth_wh: tuple[int, int] = (camera.width // DEPTH_SCALE, camera.height // DEPTH_SCALE)
    camera_world: Float64[ndarray, "3"] = camera.world_T_cam[:3, 3]
    streams = zip(mask_frames(episode.human_mask_path(camera.view), size_wh), iter_depth_pixels(episode.depth_video_path(camera.view)), strict=True)
    for index, (mask, codes) in enumerate(streams):
        if index not in measured:
            continue
        points: Float32[ndarray, "n 3"] = depth_points_world(
            depth_m_from_pixels(codes), depth_grid_mask(mask, depth_wh), camera.depth_K, camera.world_T_cam
        )
        ranges.append(np.linalg.norm(points.astype(np.float64) - camera_world, axis=1))
        for model, track in tracks.items():
            rendered: Bool[ndarray, "h w"] = silhouette(track.vertices[index], track.faces, camera.K, camera.cam_T_world, size_wh)
            scores[model].append(mask_agreement(rendered, mask))
            residuals[model].append(signed_depth_residual_mm(track.vertices[index], track.faces, points, camera_world))
    if len(ranges) != len(frames):
        raise ValueError(f"{episode.human_mask_path(camera.view)}: {len(ranges)} measured frames of {len(frames)}")
    return {
        model: ViewAgreement(np.array([a.iou for a in agreements]), np.array([a.boundary_px for a in agreements]), residuals[model], ranges)
        for model, agreements in scores.items()
    }


def measure(episode: FormHoiEpisode, tracks: dict[BodyModel, BodyTrack], stride: int) -> Alignment:
    """SOMA vs MHR, and each model vs each view's human mask and depth, on every ``stride``-th frame; one thread per view
    (mask and depth decoding and the KD-tree queries run outside the GIL)."""
    frames: Int64[ndarray, "k"] = np.arange(0, episode.count, stride)
    soma, mhr = tracks["soma"], tracks["mhr"]
    pairs: tuple[list[int], list[int]] = joint_pairs_index(soma.joint_names, mhr.joint_names)
    joint_mm: Float64[ndarray, "k p"] = joint_distances_mm(soma.joints[frames], mhr.joints[frames], pairs)
    offset: Float64[ndarray, "k p 3"] = soma.joints[frames][:, pairs[0]].astype(np.float64) - mhr.joints[frames][:, pairs[1]]
    with ThreadPoolExecutor(max_workers=len(episode.cameras)) as pool:
        per_view: list[Future[dict[BodyModel, ViewAgreement]]] = [pool.submit(measure_view, episode, tracks, camera, frames) for camera in episode.cameras]
        surface_mm: list[Float64[ndarray, "n"]] = [surface_distance_mm(soma.vertices[i], soma.faces, mhr.vertices[i], mhr.faces) for i in frames]
        views: dict[tuple[BodyModel, str], ViewAgreement] = {
            (model, camera.view): agreement for camera, future in zip(episode.cameras, per_view, strict=True) for model, agreement in future.result().items()
        }
    return Alignment(frames, episode.failure_mask()[frames], joint_mm, offset.reshape(-1, 3).mean(axis=0) * 1000.0, surface_mm, views)


RANGE_BINS_M: tuple[float, ...] = (0.0, 2.0, 3.0, 4.0, 5.0, float("inf"))
"""Camera-distance bins of the depth residual trend: a wrong depth decode shows as a signed bias that grows with distance."""


@dataclass(frozen=True, slots=True)
class DepthResidual:
    """One model's depth residuals in one view on a selection of frames."""

    signed_median_mm: float
    """Median signed residual (positive = depth behind the surface)."""
    abs_median_mm: float
    """Median absolute residual."""
    abs_p95_mm: float
    """95th percentile of the absolute residual."""
    count: int
    """Depth points."""
    range_median_m: float
    """Median camera distance of the points."""
    binned_signed_median_mm: tuple[float, ...]
    """Signed median per ``RANGE_BINS_M`` bin; NaN for an empty bin."""


def depth_residual(agreement: ViewAgreement, selected: Bool[ndarray, "k"]) -> DepthResidual:
    """Pool the selected frames' residuals of one model and view."""
    signed: Float64[ndarray, "n"] = np.concatenate([np.zeros(0), *(r for r, keep in zip(agreement.depth_mm, selected, strict=True) if keep)])
    distance: Float64[ndarray, "n"] = np.concatenate([np.zeros(0), *(r for r, keep in zip(agreement.depth_range_m, selected, strict=True) if keep)])
    if len(signed) == 0:
        return DepthResidual(float("nan"), float("nan"), float("nan"), 0, float("nan"), tuple(float("nan") for _ in RANGE_BINS_M[1:]))
    bins: list[float] = [
        float(np.median(signed[(distance >= low) & (distance < high)])) if ((distance >= low) & (distance < high)).any() else float("nan")
        for low, high in zip(RANGE_BINS_M[:-1], RANGE_BINS_M[1:], strict=True)
    ]
    absolute: Float64[ndarray, "n"] = np.abs(signed)
    return DepthResidual(
        float(np.median(signed)), float(np.median(absolute)), float(np.percentile(absolute, 95)), len(signed), float(np.median(distance)), tuple(bins)
    )


def print_table(identity: SequenceIdentity, alignment: Alignment) -> None:
    """The segment's alignment table, outside the failure segments (and inside them when there are any)."""
    for label, selected in (("ok", ~alignment.failed), ("failed", alignment.failed)):
        if not selected.any():
            continue
        joints: Summary = Summary.of(alignment.joint_mm[selected].reshape(-1))
        surface: Summary = Summary.of(np.concatenate([v for v, keep in zip(alignment.surface_mm, selected, strict=True) if keep]))
        per_joint: Float64[ndarray, "p"] = np.nanmedian(alignment.joint_mm[selected], axis=0)
        worst: list[str] = [f"{JOINT_PAIRS[i][0]} {per_joint[i]:.0f}" for i in np.argsort(per_joint)[::-1][:3]]
        print(f"  {identity.recording_id} [{label}, {int(selected.sum())} frames]")
        print(f"    SOMA-MHR joints mm  mean {joints.mean:.1f} median {joints.median:.1f} p95 {joints.p95:.1f} max {joints.max:.1f}; worst (median): {', '.join(worst)}")
        print(f"    SOMA-MHR surface mm mean {surface.mean:.1f} median {surface.median:.1f} p95 {surface.p95:.1f} max {surface.max:.1f}")
        print(f"    mean SOMA-MHR joint offset mm (x, y, z): {', '.join(f'{v:.1f}' for v in alignment.joint_offset_mm)}")
        for (model, view), agreement in alignment.views.items():
            iou, edge = Summary.of(agreement.iou[selected]), Summary.of(agreement.boundary_px[selected])
            print(f"    {model:4s} {view:5s} mask IoU mean {iou.mean:.3f} median {iou.median:.3f}; boundary px mean {edge.mean:.1f} median {edge.median:.1f} p95 {edge.p95:.1f}")
        print(f"    depth residual (mm, + = depth behind mesh), points inside the eroded human mask; signed median per range bin {RANGE_BINS_M[1:-1]} m")
        for (model, view), agreement in alignment.views.items():
            depth: DepthResidual = depth_residual(agreement, selected)
            trend: str = " ".join("-" if np.isnan(v) else f"{v:+.0f}" for v in depth.binned_signed_median_mm)
            print(
                f"    {model:4s} {view:5s} signed median {depth.signed_median_mm:+6.1f} |median| {depth.abs_median_mm:5.1f} p95 {depth.abs_p95_mm:6.1f} "
                f"n {depth.count:7d} range {depth.range_median_m:.2f} m; by range: {trend}"
            )
