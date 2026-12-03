"""KeyNet-F from the Rerun catalog (0.44 dataloader): NVDEC decode in the training process, perspective crops cut on the GPU, per-dataset echo pools.

Each producer decodes its dataset's cameras with ``simplecv.rerun_dataloader.KeyedBatchNvdecDecoder`` (BlockShuffle over the segments),
keeps native-resolution luma on the device and cuts ``stream.perspective_keynet_samples`` crops from it. The truth per segment:

* ``hand_model`` (UmeTrack, SHOW3D, HOT3D): the hand poses' forward kinematics (``segment_labels`` and ``keypoint_priors``).
* ``coco133`` (GSI six-view, Gen-HumanEgo, HO-Cap): the world COCO-133 keypoints, the rig pose per frame and each camera's extrinsic and
  lens (pinhole, or the double sphere of ``ds_coefficients``). Projecting them reproduces the stored ``coco133_uv_projected``
  exactly (2026-11-09: 0.000 px on both datasets). Landmark 20 (palm centre, absent in COCO) is built from the palm's rigid points.

Training reads both from label ``Field``s fetched with the frames (``data.label_fields``); the frozen holdout and the ``hand_stats``
layer read a whole segment with its own queries (``hand_model_truth``, ``coco3d_truth``). Both go through the same row cores.

``keynet_finish`` augments every draw from an echo pool anew, so a crop drawn several times is seen differently each time.
"""

import dataclasses
import functools
import itertools
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float32, Int64, UInt8
from numpy import ndarray
from rerun.catalog import DatasetEntry
from rerun.experimental.spans import Curation
from serde import serde
from simplecv.umetrack_temp.generic_hand_model_torch import LANDMARK
from torch import Tensor

from handtrack.data.batches import CropKind, KeyNetBatch
from handtrack.data.catalog import (
    HandRows,
    camera_angles,
    column_major_3x3,
    hand_timeline,
    layout_for,
    list_rows,
    read_rig,
    read_statics,
    read_timeline_table,
    rotation_from_quaternion_xyzw,
    static_floats,
    static_number,
    timeline_frames,
)
from handtrack.data.label_fields import HandColumns, HandStatics, LabelColumns, LabelRows
from handtrack.data.luma import grey_from_rgb
from handtrack.data.rerun_source import DATASET_SPECS, PASS_STRIDE, _video_field
from handtrack.data.segment_labels import STALE_TRACKER_STEPS, HandProjection, KeypointPriors, keypoint_priors, project_hands, segment_labels
from handtrack.data.stream import ImageHands, KeyNetAugment, KeyNetSamples, perspective_keynet_samples, sample_count
from handtrack.geometry.camera import CameraRig
from handtrack.geometry.letterbox import Letterbox, letterbox_for
from handtrack.labels.coco2d import COCO_SLOTS, RIGHT_HAND_SLOT_OFFSET, coco133_hands
from handtrack.labels.crops import boundary_occlusion, scale_intensity
from handtrack.labels.heatmaps import render_distance, render_heatmaps
from handtrack.labels.validity import HandLabel

COCO_XYZ: str = "/world/gt/coco133_xyz"
SegmentMeshes: TypeAlias = tuple[Int64[ndarray, "m"], Float32[Tensor, "m 2 v 3"], Bool[Tensor, "m 2"]]
"""The rows of a truth table that have a mesh read, both hands' vertices there, and which are finite."""
NVDEC_SLICE: int = 16
"""Frames converted to RGB per call (16 x 1080p = 100 MB of uint8); the luma transform takes them ``data.luma.LUMA_CHUNK`` at a time."""
FETCH_BLOCK_SIZE: dict[str, int] = {"dataforge-show3d": 512, "gsi-six-view": 128, "dataforge-gen-humanego-subset": 128, "dataforge-gsi-robocap": 256,
                                     "dataforge-gen-humanego": 256}
"""Frames per dataloader block (default 1024). The dataloader decodes every camera of a block before yielding it, at native
resolution here (KeyNet crops need the detail): six 1080p cameras cost 12.4 MB per frame, so a block of 128 holds about 1.5 GB and one
of 256 about 3 GB (the six-camera datasets; 1,024 ran out of a 14 GB training budget)."""


# --- the palm centre ----------------------------------------------------------------------------------------------------------------

_PALM_POINTS: tuple[int, int, int, int, int] = (int(LANDMARK.WRIST_JOINT), int(LANDMARK.INDEX_PROXIMAL_FRAME), int(LANDMARK.MIDDLE_PROXIMAL_FRAME),
                                                int(LANDMARK.RING_PROXIMAL_FRAME), int(LANDMARK.PINKY_PROXIMAL_FRAME))


def _palm_frame(points: Float32[Tensor, "*b 21 3"]) -> tuple[Float32[Tensor, "*b 3"], Float32[Tensor, "*b 3 3"], Float32[Tensor, "*b"]]:
    """Origin (wrist), orthonormal axes (rows: wrist->middle MCP, index->pinky MCP made orthogonal, their normal), wrist-middle MCP length."""
    wrist, index, middle, _, pinky = (points[..., i, :] for i in _PALM_POINTS)
    forward: Float32[Tensor, "*b 3"] = middle - wrist
    length: Float32[Tensor, "*b"] = torch.linalg.vector_norm(forward, dim=-1)
    e1: Float32[Tensor, "*b 3"] = forward / length.clamp_min(1e-9)[..., None]
    across: Float32[Tensor, "*b 3"] = pinky - index
    across = across - (across * e1).sum(-1, keepdim=True) * e1
    e2: Float32[Tensor, "*b 3"] = across / torch.linalg.vector_norm(across, dim=-1, keepdim=True).clamp_min(1e-9)
    return wrist, torch.stack([e1, e2, torch.linalg.cross(e1, e2)], dim=-2), length


def palm_coefficients(rest: Float32[Tensor, "21 3"]) -> Float32[Tensor, "3"]:
    """The palm centre of a hand model's rest landmarks in its palm frame, in units of the wrist-middle MCP length."""
    origin, axes, length = _palm_frame(rest)
    return axes @ (rest[int(LANDMARK.PALM_CENTER)] - origin) / length


def palm_centre(points: Float32[Tensor, "*b 21 3"], coefficients: Float32[Tensor, "3"]) -> Float32[Tensor, "*b 3"]:
    """Landmark 20 from the wrist and the four MCPs (rigid on the palm): the model's rest offset in each hand's palm frame."""
    origin, axes, length = _palm_frame(points)
    return origin + length[..., None] * torch.einsum("...ij,i->...j", axes, coefficients.to(points.device, points.dtype))


# --- truth per segment --------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SegmentTruth:
    """Every camera's KeyNet truth for the rows of one segment; ``row_of_frame`` maps a ``frame_index`` to its row (-1: none)."""

    rig: CameraRig
    letterboxes: tuple[Letterbox, ...]
    """The legacy letterboxes (net-frame validation metadata, as the old stream)."""
    rolls_rad: tuple[float, ...]
    phi: float
    row_of_frame: Int64[ndarray, "F"]
    image_valid: Bool[Tensor, "k c"]
    hand_label: Int64[Tensor, "k c 2"]
    truth: HandProjection
    valid: Bool[Tensor, "k 2"]
    priors: KeypointPriors
    contact_mm: Float32[Tensor, "k 2"] | None = None
    """Mesh-contact pinch distance per hand (``labels.pinch``; hand-model datasets with ``pinch=True``), else None."""


def _image_hands(projection: HandProjection, valid: Bool[Tensor, "k 2"], rows: Int64[Tensor, "m"], camera: int, device: torch.device,
                 contact: Float32[Tensor, "k 2"] | None = None) -> ImageHands:
    return ImageHands(net_xy=projection.net_xy[rows, camera].to(device), points_cam=projection.points_cam[rows, camera].to(device),
                      in_front=projection.in_front[rows, camera].to(device), valid=valid[rows].to(device),
                      hidden=None if projection.hidden is None else projection.hidden[rows, camera].to(device),
                      contact_mm=None if contact is None else contact[rows].to(device))


def _frame_rows(frames: Int64[ndarray, "k"]) -> Int64[ndarray, "F"]:
    out: Int64[ndarray, "F"] = np.full(int(frames.max()) + 1 if len(frames) else 0, -1, dtype=np.int64)
    out[frames] = np.arange(len(frames))
    return out


def hand_model_truth(dataset, name: str, segment: str, infos: dict, pinch: bool = False) -> SegmentTruth:
    """UmeTrack / SHOW3D / HOT3D truth of one segment from its own queries, every timeline row (the frozen holdout; training reads the
    same columns as dataloader ``Field``s, ``hand_model_sample_truth``). See ``hand_row_truth``."""
    info = infos[segment]
    statics: pa.Table = read_statics(dataset, info)
    rig, letterboxes = read_rig(statics, info, None)
    table: pa.Table = read_timeline_table(dataset, info)
    frames, rows = timeline_frames(table)
    return hand_row_truth(name, hand_timeline(table, statics, info), rig, letterboxes, tuple(math.radians(a) for a in camera_angles(statics, info)), frames, rows,
                          pinch)


def hand_model_sample_truth(name: str, columns: HandColumns, statics: HandStatics, frames: Sequence[int], samples: Sequence[Mapping[str, object]],
                            pinch: bool = False) -> SegmentTruth:
    """KeyNet truth of dataloader samples of one segment from their label ``Field`` values (``label_fields``, KeyNet windows): the
    window rows feed the priors, ``frames`` (the samples' own) are labelled. See ``hand_row_truth``."""
    from handtrack.data.label_fields import contiguous, hand_rows, keynet_window, rows_from_samples

    rows: LabelRows = contiguous(rows_from_samples(frames, samples, columns.all(), dict.fromkeys(columns.keynet_windowed(), keynet_window(name))))
    labelled: Int64[ndarray, "k"] = np.unique(np.asarray(frames, dtype=np.int64))
    return hand_row_truth(name, hand_rows(rows, columns, statics.model), statics.rig, statics.letterboxes, statics.rolls_rad, labelled, labelled - rows.frames[0],
                          pinch)


def hand_row_truth(name: str, hands: HandRows, rig: CameraRig, letterboxes: tuple[Letterbox, ...], rolls_rad: tuple[float, ...], frames: Int64[ndarray, "k"],
                   rows: Int64[ndarray, "k"], pinch: bool) -> SegmentTruth:
    """The truth of ``frames``, rows ``rows`` of ``hands`` (one row per frame, so a tracker step back is a fixed number of rows): the
    labels and the extrapolated and stale priors; ``pinch`` also skins both meshes for the mesh-contact pinch label
    (``segment_labels(mesh_labels=True)``, slower)."""
    layout = layout_for(name)
    labels = segment_labels(hands, rig, letterboxes, rows, layout.pose_gated, mesh_labels=pinch)
    return SegmentTruth(
        rig=rig, letterboxes=letterboxes, rolls_rad=rolls_rad, phi=float(hands.hand_scale), row_of_frame=_frame_rows(frames), image_valid=labels.image_valid,
        hand_label=labels.hand_label, truth=labels.projection, valid=torch.isfinite(labels.landmarks).all(dim=-1).all(dim=-1),
        priors=keypoint_priors(hands, rig, letterboxes, rows, layout.tracker_step), contact_mm=labels.contact_mm if pinch else None,
    )


def coco3d_rig(statics: pa.Table, cameras: Sequence[str], where: str) -> tuple[CameraRig, tuple[Letterbox, ...]]:
    """cam_from_rig, K and lens of each camera from the static row (``Transform3D:relation`` 2 = ChildFromParent, else ParentFromChild)."""
    cam_from_rig: list[Float32[ndarray, "4 4"]] = []
    focal, principal, sizes, spheres = [], [], [], []
    for camera in cameras:
        rotation: Float32[ndarray, "3 3"] = column_major_3x3(np.asarray(static_floats(statics, f"{camera}:Transform3D:mat3x3", where), dtype=np.float32))
        translation: Float32[ndarray, "3"] = np.asarray(static_floats(statics, f"{camera}:Transform3D:translation", where), dtype=np.float32)
        relation_column: str = f"{camera}:Transform3D:relation"
        child_from_parent: bool = relation_column in statics.column_names and static_number(statics, relation_column, where) == 2
        transform: Float32[ndarray, "4 4"] = np.eye(4, dtype=np.float32)
        transform[:3, :3], transform[:3, 3] = (rotation, translation) if child_from_parent else (rotation.T, -rotation.T @ translation)
        cam_from_rig.append(transform)
        intrinsics: Float32[ndarray, "3 3"] = column_major_3x3(np.asarray(static_floats(statics, f"{camera}/pinhole:Pinhole:image_from_camera", where), dtype=np.float32))
        focal.append([float(intrinsics[0, 0]), float(intrinsics[1, 1])])
        principal.append([float(intrinsics[0, 2]), float(intrinsics[1, 2])])
        sizes.append(static_floats(statics, f"{camera}/pinhole:Pinhole:resolution", where))
        if f"{camera}:ds_coefficients" in statics.column_names and statics[f"{camera}:ds_coefficients"][0].is_valid:
            fx, fy, cx, cy, xi, alpha = static_floats(statics, f"{camera}:ds_coefficients", where)
            focal[-1], principal[-1] = [fx, fy], [cx, cy]
            spheres.append([xi, alpha])
    if spheres and len(spheres) != len(cameras):
        raise ValueError(f"{where}: a rig mixes double-sphere and pinhole cameras")
    rig = CameraRig(names=tuple(cameras), image_size=torch.tensor(sizes), cam_from_rig=torch.from_numpy(np.stack(cam_from_rig)), focal=torch.tensor(focal),
                    principal=torch.tensor(principal), fisheye62=None, double_sphere=torch.tensor(spheres) if spheres else None)
    return rig, tuple(letterbox_for(int(w), int(h), None) for w, h in sizes)


def _world_from_rig(table: pa.Table, rig: str = "/world/rig_00") -> Float32[ndarray, "k 4 4"]:
    """The rig pose per row (xyzw quaternion or column-major mat3x3, plus translation), as ``catalog.hand_timeline``; NaN where missing."""
    out: Float32[ndarray, "k 4 4"] = np.zeros((table.num_rows, 4, 4), dtype=np.float32)
    out[:, 3, 3] = 1.0
    quaternion: str = f"{rig}:Transform3D:quaternion"
    if quaternion in table.column_names and table[quaternion].null_count < table.num_rows:
        out[:, :3, :3] = rotation_from_quaternion_xyzw(list_rows(table[quaternion], 4))
    else:
        out[:, :3, :3] = column_major_3x3(list_rows(table[f"{rig}:Transform3D:mat3x3"], 9))
    out[:, :3, 3] = list_rows(table[f"{rig}:Transform3D:translation"], 3)
    out[~np.isfinite(out).all(axis=(1, 2))] = np.nan
    return out


def coco_landmarks(xyz: Float32[Tensor, "k 133 3"], confidence: Float32[Tensor, "k 133"], coefficients: Float32[Tensor, "3"]) -> tuple[Float32[Tensor, "k 2 21 3"], Bool[Tensor, "k 2 21"]]:
    """Both hands' 21 landmarks from COCO-133 points (``labels.coco2d.COCO_SLOTS``) with the palm centre built from the palm (finite
    only when its five points are), and which landmarks carry a confident point."""
    slots: Int64[Tensor, "20"] = torch.tensor(list(COCO_SLOTS))
    landmarks: Int64[Tensor, "20"] = torch.tensor(list(COCO_SLOTS.values()))
    points: Float32[Tensor, "k 2 21 3"] = torch.full((xyz.shape[0], 2, 21, 3), torch.nan)
    known: Bool[Tensor, "k 2 21"] = torch.zeros((xyz.shape[0], 2, 21), dtype=torch.bool)
    for side in (0, 1):
        chosen: Float32[Tensor, "k 20 3"] = xyz[:, slots + side * RIGHT_HAND_SLOT_OFFSET]
        good: Bool[Tensor, "k 20"] = torch.isfinite(chosen).all(dim=-1) & (confidence[:, slots + side * RIGHT_HAND_SLOT_OFFSET] > 0)
        points[:, side, landmarks] = torch.where(good[..., None], chosen, torch.full_like(chosen, torch.nan))
        known[:, side, landmarks] = good
    # The coefficients come from the generic LEFT hand; a right hand is its mirror image, so its palm normal (e1 x e2) flips: negate
    # the normal coefficient for slot 1, or the palm centre lands ~37 mm on the back of every right hand.
    right: Float32[Tensor, "3"] = coefficients * torch.tensor([1.0, 1.0, -1.0], dtype=coefficients.dtype, device=coefficients.device)
    palm: Float32[Tensor, "k 2 3"] = torch.stack([palm_centre(points[:, 0], coefficients), palm_centre(points[:, 1], right)], dim=1)
    palm_known: Bool[Tensor, "k 2"] = known[..., list(_PALM_POINTS)].all(dim=-1) & torch.isfinite(palm).all(dim=-1)
    points[..., int(LANDMARK.PALM_CENTER), :] = torch.where(palm_known[..., None], palm, torch.full_like(palm, torch.nan))
    known[..., int(LANDMARK.PALM_CENTER)] = palm_known
    return points, known


def coco3d_truth(dataset, name: str, segment: str, coefficients: Float32[Tensor, "3"], generic_rest: Float32[Tensor, "21 3"],
                 mesh_frames: Int64[ndarray, "n"] | None = None) -> SegmentTruth:
    """GSI / Gen-HumanEgo / HO-Cap truth of one segment from its own queries, every row, phi from those rows (evaluation and the
    ``hand_stats`` layer; training reads the same columns as dataloader ``Field``s and phi from that layer). See ``coco3d_row_truth``.

    ``coco133_mesh`` datasets also read the hand meshes (``data.mesh_views``) on ``mesh_frames`` (every frame when None)."""
    from handtrack.data.label_fields import label_columns, rows_from_table

    cameras, _, labels, _, _ = DATASET_SPECS[name]
    statics: pa.Table = dataset.filter_segments([segment]).filter_contents([*cameras, *(f"{c}/pinhole" for c in cameras)]).reader(index=None).to_arrow_table()

    columns = label_columns(dataset, cameras, labels, DATASET_SPECS[name][4], keynet=True)
    names: list[str] = [c for c in columns.all() if c not in (columns.meshes or ())]
    rows = rows_from_table(dataset.filter_segments([segment]).filter_contents(sorted({n.split(":")[0] for n in names})).reader(index="frame_index").to_arrow_table(), names)
    meshes: SegmentMeshes | None = None
    faces: Int64[Tensor, "f 3"] | None = None
    if labels == "coco133_mesh":
        from handtrack.data.mesh_views import mesh_faces

        faces = mesh_faces(dataset, name, segment)
        meshes = _segment_meshes(dataset, segment, mesh_frames, _frame_rows(rows.frames), int(faces.max()) + 1)
    return coco3d_row_truth(name, columns, rows, statics, coefficients, generic_rest, None, meshes=meshes, mesh_frames=mesh_frames, faces=faces)


def coco3d_row_truth(name: str, columns: LabelColumns, rows: LabelRows, statics: pa.Table, coefficients: Float32[Tensor, "3"],
                     generic_rest: Float32[Tensor, "21 3"], phi: float | None, *, meshes: SegmentMeshes | None = None,
                     mesh_frames: Int64[ndarray, "n"] | None = None, faces: Int64[Tensor, "f 3"] | None = None) -> SegmentTruth:
    """GSI / Gen-HumanEgo / HO-Cap truth of the k frames of ``rows`` (``label_fields.LabelRows``, one segment): from the world COCO-133
    keypoints, the rig poses (HO-Cap: none, its cameras are posed in the world) and the lenses; priors extrapolated from them (a prior
    row must be among ``rows``). A hand is trusted as ``label_fields.hand_trust`` says (HO-Cap: where MANO fits it).

    ``meshes`` (``coco133_mesh``): the rows with a mesh read, their vertices and which are finite, on ``mesh_frames`` (every row when
    None): there a hand is valid only with a finite mesh, and ``truth.hidden`` marks keypoints behind the other hand. Other rows keep
    their keypoints for the priors and carry no hidden keypoints. ``phi`` None: the median over these rows (``_coco_phi``)."""
    from handtrack.data.label_fields import hand_trust, world_from_rig

    cameras, _, _, _, min_score = DATASET_SPECS[name]
    rig, letterboxes = coco3d_rig(statics, cameras, name)
    frames: Int64[ndarray, "k"] = rows.frames
    pose: Float32[Tensor, "k 4 4"] = torch.from_numpy(world_from_rig(rows, columns))
    xyz_column, weight_column = columns.world()
    xyz: Float32[ndarray, "k 133 3"] = rows.values(xyz_column).copy()
    weight: Float32[ndarray, "k 133"] = rows.values(weight_column)
    usable: Bool[ndarray, "k"] = rows.has(xyz_column) & rows.has(weight_column) & np.isfinite(pose.numpy()).all(axis=(1, 2))
    xyz[~usable] = np.nan
    weight = np.where(usable[:, None], weight, np.float32(0.0))
    trusted: Bool[ndarray, "k 2"] = usable[:, None] & hand_trust(rows, columns, min_score)  # the trust rule of rerun_source.coco133_row_labels
    uv = [(rows.values(columns.uv[c]), rows.values(columns.uv_weight[c]), rows.has(columns.uv[c]) & rows.has(columns.uv_weight[c])) for c in range(len(cameras))]
    return _coco_truth(rig, letterboxes, frames, pose, xyz, weight, usable, trusted, uv, coefficients, generic_rest, phi=phi, meshes=meshes,
                       mesh_frames=mesh_frames, faces=faces)


def coco3d_sample_truth(name: str, columns: LabelColumns, statics: pa.Table, coefficients: Float32[Tensor, "3"], generic_rest: Float32[Tensor, "21 3"], phi: float,
                        frames: Sequence[int], samples: Sequence[Mapping[str, object]], mesh_frames: Int64[ndarray, "n"] | None = None,
                        faces: Int64[Tensor, "f 3"] | None = None) -> SegmentTruth:
    """KeyNet truth of dataloader samples of one segment from their label ``Field`` values (``label_fields``, KeyNet windows): every
    frame the windows read is a row; ``frames`` are the samples' own. ``mesh_frames``: the frames whose mesh trust applies (the
    segment's curated frames), as ``coco3d_truth``."""
    from handtrack.data.label_fields import keynet_window, mesh_rows, rows_from_samples

    rows = rows_from_samples(frames, samples, columns.all(), dict.fromkeys(columns.keynet_windowed(), keynet_window(name)),
                             mesh_vertices=0 if faces is None else int(faces.max()) + 1)
    meshes: SegmentMeshes | None = None
    if columns.meshes is not None:
        at: Int64[ndarray, "m"] = np.flatnonzero(np.isin(rows.frames, mesh_frames) if mesh_frames is not None else np.ones(len(rows.frames), dtype=bool))
        vertices, finite = mesh_rows(rows, columns, at)
        meshes = (at, torch.from_numpy(vertices), torch.from_numpy(finite))
    return coco3d_row_truth(name, columns, rows, statics, coefficients, generic_rest, phi, meshes=meshes, mesh_frames=mesh_frames, faces=faces)


def _coco_truth(rig: CameraRig, letterboxes: tuple[Letterbox, ...], frames: Int64[ndarray, "k"], pose: Float32[Tensor, "k 4 4"], xyz: Float32[ndarray, "k 133 3"],
                weight: Float32[ndarray, "k 133"], usable: Bool[ndarray, "k"], trusted: Bool[ndarray, "k 2"],
                uv: list[tuple[Float32[ndarray, "k 133 2"], Float32[ndarray, "k 133"], Bool[ndarray, "k"]]], coefficients: Float32[Tensor, "3"],
                generic_rest: Float32[Tensor, "21 3"], *, phi: float | None = None, meshes: SegmentMeshes | None = None,
                mesh_frames: Int64[ndarray, "n"] | None = None, faces: Int64[Tensor, "f 3"] | None = None) -> SegmentTruth:
    points_world, known = coco_landmarks(torch.from_numpy(xyz), torch.from_numpy(weight), coefficients)
    if meshes is not None:
        # Every scored row needs a finite mesh of the hand: all rows without a frame list, the listed rows with one (a listed frame the
        # mesh query does not return stays untrusted). Unlisted rows only feed the priors and keep their keypoint trust.
        mesh_ok: Bool[ndarray, "k 2"] = np.ones((len(frames), 2), dtype=bool) if mesh_frames is not None else np.zeros((len(frames), 2), dtype=bool)
        if mesh_frames is not None:
            listed: Bool[ndarray, "k"] = np.isin(frames, mesh_frames)
            mesh_ok[listed] = False
        mesh_ok[meshes[0]] = meshes[2].numpy()
        trusted = trusted & mesh_ok
    valid: Bool[Tensor, "k 2"] = torch.from_numpy(trusted) & known.all(dim=-1)
    points_world = torch.where(valid[..., None, None], points_world, torch.full_like(points_world, torch.nan))
    truth: HandProjection = project_hands(rig, letterboxes, pose, points_world)
    if meshes is not None:
        from handtrack.data.mesh_views import hidden_by_other_hand, to_cameras

        if faces is None:
            raise ValueError("mesh truth needs the dataset's mesh faces")
        hidden: Bool[Tensor, "k c 2 21"] = torch.zeros(truth.points_cam.shape[:4], dtype=torch.bool)
        at: Tensor = torch.from_numpy(meshes[0])
        hidden[at] = hidden_by_other_hand(truth.points_cam[at], to_cameras(rig, pose[at], meshes[1]), faces)
        truth = dataclasses.replace(truth, hidden=hidden)
    # Presence follows labels.coco2d on the stored projections; unlike DetNet's rule (drop the image when either hand is untrusted),
    # an untrusted hand only becomes PARTIAL (no positive, no negative of its own) and the image still trains the trusted hand.
    image_valid: Bool[Tensor, "k c"] = torch.from_numpy(usable & trusted.any(axis=1))[:, None].repeat(1, len(uv))
    hand_label: Int64[Tensor, "k c 2"] = torch.zeros((len(frames), len(uv), 2), dtype=torch.int64)
    for c, (points, uv_weight, seen) in enumerate(uv):
        points = np.where(seen[:, None, None], points, np.float32(np.nan))
        hands = coco133_hands(torch.from_numpy(points), torch.from_numpy(np.where(seen[:, None], uv_weight, np.float32(0.0))), torch.from_numpy(trusted), letterboxes[c])
        hand_label[:, c] = torch.where(torch.from_numpy(trusted), hands.hand_label, torch.full_like(hands.hand_label, int(HandLabel.PARTIAL)))
        image_valid[:, c] &= torch.from_numpy(seen)  # a camera without keypoint rows on a frame cannot score it (HO-Cap has gaps)
    # A keypoint counts for crop fitting and in-crop counts when it is in front and confidently placed.
    truth = dataclasses.replace(truth, in_front=truth.in_front & known[:, None])
    extrapolated, extrapolated_valid, stale, stale_valid = _point_priors(points_world, valid, frames)
    # Crop roll 0: robocap-live cuts RoboCap's crops without a roll (hands/estimator.rs), and GSI's eye views, like RoboCap's cameras
    # 2-3, show the hands fingers-up as stored (99 % of hand frames), although world-up points down there.
    return SegmentTruth(
        rig=rig, letterboxes=letterboxes, rolls_rad=(0.0,) * len(uv), phi=_coco_phi(points_world, valid, generic_rest) if phi is None else phi,
        row_of_frame=_frame_rows(frames), image_valid=image_valid, hand_label=hand_label, truth=truth, valid=valid,
        priors=KeypointPriors(project_hands(rig, letterboxes, pose, extrapolated), extrapolated_valid,
                              project_hands(rig, letterboxes, pose, stale), stale_valid),
    )


def _segment_meshes(dataset, segment: str, frames: Int64[ndarray, "n"] | None, row_of_frame: Int64[ndarray, "F"], vertex_count: int) -> SegmentMeshes:
    """The hand meshes on ``frames`` (all when None): the keypoint-table rows they belong to, their vertices and which are finite.
    ``vertex_count``: the topology's (``mesh_faces``)."""
    from handtrack.data.mesh_views import MESH_ENTITIES, mesh_vertices
    from handtrack.data.rerun_source import frame_rows

    table: pa.Table = frame_rows(dataset, segment, MESH_ENTITIES, frames)
    ids: Int64[ndarray, "m"] = np.asarray(table["frame_index"].to_numpy(zero_copy_only=False), dtype=np.int64)
    rows: Int64[ndarray, "m"] = np.where(ids < len(row_of_frame), row_of_frame[np.clip(ids, 0, max(len(row_of_frame) - 1, 0))], -1)
    vertices, has_mesh = mesh_vertices(table, vertex_count)
    keep: Bool[ndarray, "m"] = rows >= 0
    return rows[keep], vertices[torch.from_numpy(keep)], has_mesh[torch.from_numpy(keep)]


def _point_priors(points: Float32[Tensor, "k 2 21 3"], valid: Bool[Tensor, "k 2"], frames: Int64[ndarray, "k"]
                  ) -> tuple[Float32[Tensor, "k 2 21 3"], Bool[Tensor, "k 2"], Float32[Tensor, "k 2 21 3"], Bool[Tensor, "k 2"]]:
    """World-point analogues of ``keypoint_priors`` at one frame per tracker step (30 fps): 2 p(t-1) - p(t-2), or p(t-1) when
    p(t-2) is missing; stale p(t - 20)."""
    rows: Int64[ndarray, "F"] = _frame_rows(frames)

    def lookup(offset: int) -> tuple[Float32[Tensor, "k 2 21 3"], Bool[Tensor, "k 2"]]:
        source: Int64[ndarray, "k"] = frames - offset
        row: Int64[ndarray, "k"] = np.where((source >= 0) & (source < len(rows)), rows[np.clip(source, 0, max(len(rows) - 1, 0))], -1)
        index: Int64[Tensor, "k"] = torch.from_numpy(np.clip(row, 0, None))
        return points[index], valid[index] & torch.from_numpy(row >= 0)[:, None]

    previous, previous_valid = lookup(1)
    before, before_valid = lookup(2)
    stale, stale_valid = lookup(STALE_TRACKER_STEPS)
    extrapolated: Float32[Tensor, "k 2 21 3"] = torch.where(before_valid[..., None, None], 2 * previous - before, previous)
    nan: Float32[Tensor, "k 2 21 3"] = torch.full_like(points, torch.nan)
    return torch.where(previous_valid[..., None, None], extrapolated, nan), previous_valid, torch.where(stale_valid[..., None, None], stale, nan), stale_valid


def _coco_phi(points: Float32[Tensor, "k 2 21 3"], valid: Bool[Tensor, "k 2"], generic_rest: Float32[Tensor, "21 3"]) -> float:
    """The subject's hand size against the generic hand (``hand_scale``'s phi): median ratio of the rigid wrist-to-MCP lengths."""
    wrist: int = int(LANDMARK.WRIST_JOINT)
    mcps: list[int] = list(_PALM_POINTS[1:])
    subject: Float32[Tensor, "k 2"] = torch.linalg.vector_norm(points[..., mcps, :] - points[..., wrist, None, :], dim=-1).sum(-1)
    generic: float = float(torch.linalg.vector_norm(generic_rest[mcps] - generic_rest[wrist], dim=-1).sum())
    ratios: Float32[Tensor, "n"] = subject[valid] * 1000.0 / generic  # metres against the model's millimetres
    return float(ratios.median()) if ratios.numel() else 1.0


# --- the producer -------------------------------------------------------------------------------------------------------------------

CutStream = Callable[[int], Iterator[tuple[KeyNetSamples, int, int]]]
"""An epoch of (crops, camera index within the dataset, augmentation variant index) from one dataset."""


class KeyNetCutter:
    """One ``perspective_keynet_samples`` cut per augment on one camera's frames of one segment. Every call draws from the one
    generator, so the order of the calls fixes the random draws (the frozen holdout replays its calls in their order)."""

    def __init__(self, dataset: DatasetEntry, name: str, dataset_index: int, augments: Sequence[KeyNetAugment], device: torch.device,
                 generator: torch.Generator, pinch: bool = False, frames: dict[str, Int64[ndarray, "n"]] | None = None) -> None:
        from handtrack.data.catalog import _generic_model, segment_infos, segment_table

        labels: str = DATASET_SPECS[name][2]
        self.generic_rest: Float32[Tensor, "21 3"] = _generic_model().landmark_rest_positions.float()
        self.coefficients: Float32[Tensor, "3"] = palm_coefficients(self.generic_rest)
        infos: dict = {i.segment_id: i for i in segment_infos(name, segment_table(dataset))} if labels == "hand_model" else {}
        # A whole segment's truth from its own queries (hand-model datasets, HO-Cap, the frozen holdout); a sparse curation's block
        # spans several segments
        wanted: dict[str, Int64[ndarray, "n"]] = frames or {}
        self.truth: Callable[[str], SegmentTruth] = functools.lru_cache(maxsize=1 if frames is None else 16)(
            lambda segment: hand_model_truth(dataset, name, segment, infos, pinch) if labels == "hand_model"
            else coco3d_truth(dataset, name, segment, self.coefficients, self.generic_rest, wanted.get(segment)))
        self.dataset_index: int = dataset_index
        self.augments: Sequence[KeyNetAugment] = augments
        self.device: torch.device = device
        self.generator: torch.Generator = generator

    def cut(self, truth: SegmentTruth, camera: int, frames: UInt8[Tensor, "m h w"], rows: Int64[Tensor, "m"]) -> Iterator[tuple[KeyNetSamples, int, int]]:
        """``(samples, camera, variant)`` per augment with any crop; ``rows`` index ``truth``, the inputs move to the device once."""
        inputs = (frames.to(self.device), truth.rig.select([camera]).to(self.device), truth.letterboxes[camera], truth.rolls_rad[camera],
                  _image_hands(truth.truth, truth.valid, rows, camera, self.device, truth.contact_mm), truth.hand_label[rows, camera].to(self.device))
        extrapolated: ImageHands = _image_hands(truth.priors.extrapolated, truth.priors.extrapolated_valid, rows, camera, self.device)
        stale: ImageHands = _image_hands(truth.priors.stale, truth.priors.stale_valid, rows, camera, self.device)
        for variant, augment in enumerate(self.augments):
            samples: KeyNetSamples = perspective_keynet_samples(*inputs, extrapolated=extrapolated, stale=stale, phi=truth.phi, dataset=self.dataset_index,
                                                                augment=augment, generator=self.generator)
            if sample_count(samples):
                yield samples, camera, variant


def stream_cuts(name: str, dataset_index: int, segments: Sequence[str], *, dataset: DatasetEntry, device: torch.device, augments: Sequence[KeyNetAugment],
                seed: int, endless: bool = False, fetch_block_size: int | None = None, chunk: int = 32, pinch: bool = False,
                curation: Curation | None = None) -> CutStream:
    """NVDEC decode in this process (``KeyedBatchNvdecDecoder`` on the fetched GOP windows), luma at native resolution, and per run of
    up to ``chunk`` samples of one segment and per camera one ``KeyNetCutter.cut`` (a cut is a cheap grid sample; a decode is not).

    The truth comes from label ``Field``s fetched with the frames (``data.label_fields``); their KeyNet windows reach ``window_reach``
    frames back, and the dataloader skips a frame closer than that to its segment's start (``sampled_curation(reach=...)`` keeps none
    there). The 2D-keypoint datasets' phi comes from the ``hand_stats`` layer, the hand-model datasets' from the segment's hand profile.
    ``fetch_block_size`` None takes the dataset's (``FETCH_BLOCK_SIZE``); ``pinch`` adds the mesh-contact label (hand-model datasets);
    ``curation`` given: its segments."""
    from rerun.experimental.dataloader import BlockShuffle, DataSource, Field, RerunIterableDataset
    from simplecv.rerun_dataloader import KeyedBatchNvdecDecoder, KeyedFrame

    from handtrack.data.catalog import segment_infos, segment_table
    from handtrack.data.label_fields import (
        hand_columns,
        hand_statics,
        keynet_window,
        label_columns,
        label_fields,
        segment_phi,
        segment_statics,
    )
    from handtrack.data.rerun_source import curated_frames, curated_segments, productive_pass, report_metrics, source_spec, static_entities

    spec = source_spec(name, dataset_index)
    fields: dict[str, Field] = {f"cam{c}": Field(_video_field(camera), decode=KeyedBatchNvdecDecoder(spec.codec, device, max_frames_per_call=NVDEC_SLICE,
                                                                                                     transform=grey_from_rgb))
                                for c, camera in enumerate(spec.cameras)}
    listed: list[str] = curated_segments(name, curation, segments)
    wanted: dict[str, Int64[ndarray, "n"]] = {} if curation is None else curated_frames(curation)
    columns: LabelColumns | HandColumns
    if spec.labels == "hand_model":
        model_columns: HandColumns = hand_columns(layout_for(name))
        listed_set: set[str] = set(listed)
        hands: dict[str, HandStatics] = hand_statics(dataset, [i for i in segment_infos(name, segment_table(dataset)) if i.segment_id in listed_set], None)
        columns = model_columns
    else:
        coco_columns: LabelColumns = label_columns(dataset, spec.cameras, spec.labels, spec.min_score, keynet=True)
        statics: dict[str, pa.Table] = segment_statics(dataset, listed, static_entities(spec))
        phi: dict[str, float] = segment_phi(segment_table(dataset), listed)
        faces: Int64[Tensor, "f 3"] | None = None
        if spec.labels == "coco133_mesh":
            from handtrack.data.mesh_views import mesh_faces

            faces = mesh_faces(dataset, name, listed[0])
        columns = coco_columns
    fields |= label_fields(columns, keynet_window(name))
    stream = RerunIterableDataset(DataSource(dataset, None if curation is not None else list(segments), curation=curation), index="frame_index", fields=fields,
                                  fetch_block_size=fetch_block_size or FETCH_BLOCK_SIZE.get(name, 1024), shuffle_strategy=BlockShuffle(), decode_threads=len(spec.cameras))

    def produce(epoch: int) -> Iterator[tuple[KeyNetSamples, int, int]]:
        cutter = KeyNetCutter(dataset, name, dataset_index, augments, device, torch.Generator(device=device).manual_seed(seed * 7919 + epoch), pinch)

        def truth_of(group: list[dict]) -> SegmentTruth:
            segment: str = group[0]["cam0"].segment_id
            frames: list[int] = [item["cam0"].index for item in group]
            if spec.labels == "hand_model":
                return hand_model_sample_truth(name, model_columns, hands[segment], frames, group, pinch)
            return coco3d_sample_truth(name, coco_columns, statics[segment], cutter.coefficients, cutter.generic_rest, phi[segment], frames, group,
                                       wanted.get(segment), faces)

        def cut(group: list[dict]) -> Iterator[tuple[KeyNetSamples, int, int]]:
            truth: SegmentTruth = truth_of(group)
            rows: list[int] = [int(truth.row_of_frame[s["cam0"].index]) if s["cam0"].index < len(truth.row_of_frame) else -1 for s in group]
            for c in range(len(spec.cameras)):
                keep: list[int] = [i for i, row in enumerate(rows) if row >= 0 and bool(truth.image_valid[row, c])]
                if keep:
                    yield from cutter.cut(truth, c, torch.stack([group[i][f"cam{c}"].image for i in keep]), torch.tensor([rows[i] for i in keep], dtype=torch.int64))

        reported: float = time.monotonic()

        def one_pass(pass_seed: int) -> Iterator[tuple[KeyNetSamples, int, int]]:
            nonlocal reported
            stream.set_epoch(pass_seed)
            group: list[dict] = []
            for sample in stream:
                for c in range(len(spec.cameras)):
                    if not isinstance(sample[f"cam{c}"], KeyedFrame):
                        raise TypeError(f"{name}: camera {c} decoded to {type(sample[f'cam{c}']).__name__}, not a KeyedFrame")
                first: KeyedFrame = sample["cam0"]  # pyrefly: ignore[bad-assignment]  # checked above
                if group and (first.segment_id != group[0]["cam0"].segment_id or len(group) >= chunk):
                    yield from cut(group)
                    group = []
                    reported = report_metrics(stream, name, reported)
                group.append(sample)
            if group:
                yield from cut(group)

        for pass_seed in itertools.count(epoch * PASS_STRIDE) if endless else (epoch,):
            yield from productive_pass(one_pass(pass_seed), name, listed, endless)

    return produce


# --- per-draw augmentation ------------------------------------------------------------------------------------------------------------


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class DrawAugment:
    """Augmentation applied every time a stored crop is drawn (the coherent prior error is the deployed net's recipe)."""

    intensity_range: tuple[float, float] = (0.6, 1.4)
    gamma_range: tuple[float, float] = (0.7, 1.4)
    """Drawn log-uniformly (exposure curves, IR-like grey)."""
    blur_probability: float = 0.25
    blur_sigma_range: tuple[float, float] = (0.4, 1.6)
    """Gaussian blur sigma in crop pixels."""
    noise_probability: float = 0.3
    noise_std_range: tuple[float, float] = (0.005, 0.04)
    """Additive Gaussian sensor noise (intensity units)."""
    occlusion_probability: float = 0.2
    occlusion_max_fraction: float = 0.4
    zero_input_probability: float = 0.2
    """The keypoint input set to zeros (an untracked hand after a DetNet detection)."""
    prior_probability: float = 0.7
    """Share of tracked priors given one coherent whole-hand error (rotation, scale, shift about the centroid, one d offset)."""
    prior_shift_std: float = 0.10
    prior_rotation_std_deg: float = 12.0
    prior_scale_std: float = 0.12
    prior_d_shift_std: float = 0.10

    def __post_init__(self) -> None:
        probabilities: tuple[float, ...] = (self.blur_probability, self.noise_probability, self.occlusion_probability, self.zero_input_probability, self.prior_probability)
        if not all(0.0 <= p <= 1.0 for p in probabilities):
            raise ValueError("augmentation probabilities must lie in [0, 1]")
        if not (0 < self.gamma_range[0] <= self.gamma_range[1] and 0 < self.blur_sigma_range[0] <= self.blur_sigma_range[1]):
            raise ValueError("gamma and blur ranges must be positive and ordered")


def coherent_prior_noise(keypoints: Float32[Tensor, "b 63"], generator: torch.Generator, augment: DrawAugment) -> Float32[Tensor, "b 63"]:
    """With ``prior_probability``, rotate and scale the 21 prior points about their centroid, shift them together and offset d for the
    whole hand (the tracker's own prior errors are coherent, not independent per keypoint). All-zero priors stay zero."""
    b: int = keypoints.shape[0]
    device: torch.device = keypoints.device
    points: Float32[Tensor, "b 21 3"] = keypoints.reshape(b, 21, 3)
    tracked: Bool[Tensor, "b"] = points.abs().sum(dim=(1, 2)) > 0
    draws: Float32[Tensor, "b 6"] = torch.randn((b, 6), generator=generator, device=device)
    chosen: Bool[Tensor, "b"] = tracked & (torch.rand(b, generator=generator, device=device) < augment.prior_probability)
    uv: Float32[Tensor, "b 21 2"] = points[..., :2]
    centre: Float32[Tensor, "b 1 2"] = uv.mean(dim=1, keepdim=True)
    angle: Float32[Tensor, "b"] = draws[:, 0] * math.radians(augment.prior_rotation_std_deg)
    scale: Float32[Tensor, "b"] = torch.exp(draws[:, 1] * augment.prior_scale_std)
    cosine, sine = torch.cos(angle) * scale, torch.sin(angle) * scale
    rotation: Float32[Tensor, "b 2 2"] = torch.stack((torch.stack((cosine, -sine), -1), torch.stack((sine, cosine), -1)), -2)
    moved: Float32[Tensor, "b 21 2"] = torch.einsum("bij,bkj->bki", rotation, uv - centre) + centre + draws[:, None, 2:4] * augment.prior_shift_std
    shifted: Float32[Tensor, "b 21 1"] = points[..., 2:] + draws[:, None, 4:5] * augment.prior_d_shift_std
    return torch.where(chosen[:, None], torch.cat((moved, shifted), dim=-1).reshape(b, 63), keypoints)


def _blur(images: Float32[Tensor, "b 1 h w"], sigma: Float32[Tensor, "b"]) -> Float32[Tensor, "b 1 h w"]:
    """Per-image separable Gaussian blur (radius 4 px, reflect padding) as one grouped convolution per axis."""
    b: int = images.shape[0]
    offsets: Float32[Tensor, "9"] = torch.arange(-4, 5, device=images.device, dtype=images.dtype)
    kernel: Float32[Tensor, "b 9"] = torch.exp(-offsets[None].square() / (2 * sigma[:, None].square()))
    kernel = kernel / kernel.sum(dim=-1, keepdim=True)
    flat: Float32[Tensor, "1 b h w"] = images.reshape(1, b, *images.shape[-2:])
    flat = F.conv2d(F.pad(flat, (4, 4, 0, 0), mode="reflect"), kernel[:, None, None, :], groups=b)
    flat = F.conv2d(F.pad(flat, (0, 0, 4, 4), mode="reflect"), kernel[:, None, :, None], groups=b)
    return flat.reshape(images.shape)


def keynet_finish(augment: DrawAugment | None):
    """``EchoStream`` finish: augment drawn crops (None: evaluation, no augmentation) and render the heatmap targets."""

    def finish(samples: KeyNetSamples, generator: torch.Generator) -> KeyNetBatch:
        crops: Float32[Tensor, "b 1 96 96"] = (samples.crops.float() / 255.0)[:, None]
        keypoints: Float32[Tensor, "b 63"] = samples.keypoints
        b: int = crops.shape[0]
        device: torch.device = crops.device
        if augment is not None:
            occluded: Bool[Tensor, "b 96 96"] = boundary_occlusion(b, generator, device, augment.occlusion_probability, augment.occlusion_max_fraction)
            crops = crops.masked_fill(occluded[:, None], 0.0)
            low, high = math.log(augment.gamma_range[0]), math.log(augment.gamma_range[1])
            gamma: Float32[Tensor, "b 1 1 1"] = torch.exp(low + (high - low) * torch.rand((b, 1, 1, 1), generator=generator, device=device))
            crops = scale_intensity(crops.clamp_min(0.0).pow(gamma), generator, *augment.intensity_range)
            draws: Float32[Tensor, "b 4"] = torch.rand((b, 4), generator=generator, device=device)
            sigma: Float32[Tensor, "b"] = augment.blur_sigma_range[0] + draws[:, 0] * (augment.blur_sigma_range[1] - augment.blur_sigma_range[0])
            crops = torch.where((draws[:, 1] < augment.blur_probability)[:, None, None, None], _blur(crops, sigma), crops)
            noise_std: Float32[Tensor, "b"] = augment.noise_std_range[0] + draws[:, 2] * (augment.noise_std_range[1] - augment.noise_std_range[0])
            noise: Float32[Tensor, "b 1 96 96"] = torch.randn(crops.shape, generator=generator, device=device) * noise_std[:, None, None, None]
            crops = torch.where((draws[:, 3] < augment.noise_probability)[:, None, None, None], (crops + noise).clamp(0.0, 1.0), crops)
            zero: Bool[Tensor, "b"] = torch.rand(b, generator=generator, device=device) < augment.zero_input_probability
            keypoints = torch.where(zero[:, None], torch.zeros_like(keypoints), coherent_prior_noise(keypoints, generator, augment))
        positive: Bool[Tensor, "b"] = samples.kind == int(CropKind.POSITIVE)
        return KeyNetBatch(
            crops=crops, keypoints=keypoints, heatmaps=render_heatmaps(samples.points_crop) * positive[:, None, None, None],
            distance=render_distance(samples.d_rel_mm) * positive[:, None, None], presence=samples.presence, positive=positive,
            presence_mask=torch.ones_like(positive), kind=samples.kind, dataset=samples.dataset, points_crop=samples.points_crop, d_rel_mm=samples.d_rel_mm,
        )

    return finish
