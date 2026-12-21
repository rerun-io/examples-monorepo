"""A COCO-133 dataset (GSI RoboCap-10k) as a tracker segment: the same ``SegmentData`` the hand-model datasets give, so
``run_pipeline`` runs on it unchanged.

GSI has no hand model or hand pose: the truth is its world COCO-133 hand keypoints (``data.keynet_rerun.coco_landmarks``, landmark 20
the palm centre built from the generic hand's palm), on the rig pose of each frame, through the static pinhole cameras
(``coco3d_rig``, legacy letterboxes). A hand is ground truth where its keypoints are confident and trusted (the rule of
``keynet_rerun.coco3d_truth``). The tracker's hand model is the generic hand scaled by the segment's ϕ (``keynet_rerun._coco_phi``):
the "known" hand mode means "the generic hand at the subject's size" here. There is no mesh, so no keypoint counts as hidden behind a
hand, and the mesh-vertex and mesh-contact scores stay NaN. Video comes from the segment's base ``.rrd`` (``data.rrd_video``): through
the catalog it opens in 7-50 s. Timeline rows are ``frame_index`` values, and ``video_time_ns`` holds them.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias, get_args

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Bool, Float32, Int64
from numpy import ndarray
from rerun.catalog import DatasetEntry
from simplecv.catalog_video_reader import VideoSource, dataset_clock, video_sources
from torch import Tensor

from handtrack.data.catalog import HandTimeline, SegmentInfo
from handtrack.data.keynet_rerun import COCO_XYZ, _coco_phi, _world_from_rig, coco3d_rig, coco_landmarks, palm_coefficients
from handtrack.data.label_fields import HANDS, _scalar, dense_rows
from handtrack.data.rerun_source import DATASET_SPECS, SIDES
from handtrack.data.rrd_frames import read_videos
from handtrack.data.rrd_video import RrdVideo
from handtrack.data.segment_labels import HandProjection, SegmentLabels, project_hands
from handtrack.fit.scale import scaled_hand_model
from handtrack.geometry.camera import CameraRig
from handtrack.geometry.letterbox import Letterbox
from handtrack.hand.pose import HandPose, generic_hand_model
from handtrack.labels.circles import enclosing_circles
from handtrack.labels.validity import HandLabel, classify_visibility
from handtrack.pipeline import SegmentData

CocoDatasetName: TypeAlias = Literal["dataforge.full.gsi-robocap"]
COCO_DATASETS: tuple[str, ...] = get_args(CocoDatasetName)


@dataclass(frozen=True, slots=True)
class CocoSegmentInfo(SegmentInfo):
    """A COCO-133 segment and its base ``.rrd`` on the local disk or NAS, both from one segment-table row."""

    base_path: str
    layer_paths: tuple[str, ...] = ()
    """Every local layer file of the segment: an in-place segment's video is in its source layer, not in base."""


def coco_segment_infos(entry: DatasetEntry, name: str, segments: Sequence[str]) -> tuple[CocoSegmentInfo, ...]:
    """``CocoSegmentInfo`` of each segment from the dataset's segment table, read once per process (``catalog.segment_table``: each
    read costs ~15 s on GSI's 4,110 segments, filtered or not)."""
    from handtrack.data.catalog import segment_table

    return coco_infos_from_table(segment_table(entry), name, segments)


def coco_infos_from_table(table: pa.Table, name: str, segments: Sequence[str]) -> tuple[CocoSegmentInfo, ...]:
    """``coco_segment_infos`` from the segment table: frame count and duration from the capture properties, the one local base layer."""
    selected: pa.Table = table.filter(pa.array(np.isin(table["rerun_segment_id"].to_numpy(zero_copy_only=False), list(segments))))
    rows: dict[str, dict[str, str | list]] = {row["rerun_segment_id"]: row for row in selected.to_pylist()}
    missing: list[str] = [segment for segment in segments if segment not in rows]
    if missing:
        raise ValueError(f"segments not in the dataset: {missing}")
    infos: list[CocoSegmentInfo] = []
    for segment in segments:
        row: dict[str, str | list] = rows[segment]
        local: list[tuple[str, str]] = [(layer, url.removeprefix("file://")) for layer, url in zip(row["rerun_layer_names"], row["rerun_storage_urls"], strict=True)
                                        if url.startswith("file://")]
        paths: list[str] = [path for layer, path in local if layer == "base"]
        if len(paths) != 1:
            raise ValueError(f"{segment}: not exactly one local base layer in {row['rerun_storage_urls']}")
        frames: int = int(row["property:capture:num_frames"][0])
        infos.append(CocoSegmentInfo(dataset=name, segment_id=segment, domain="real", interaction="", split="test", subject="", num_frames=frames,
                                     fps=round(frames / float(row["property:episode:duration_s"][0])), base_path=paths[0],
                                     layer_paths=tuple(path for _, path in local)))
    return tuple(infos)


def coco_labels(rig: CameraRig, letterboxes: tuple[Letterbox, ...], world_from_rig: Float32[Tensor, "k 4 4"], points_world: Float32[Tensor, "k 2 21 3"],
                valid: Bool[Tensor, "k 2"], usable: Bool[Tensor, "k"]) -> SegmentLabels:
    """``SegmentLabels`` of keypoint truth: a valid hand is labelled in every camera; a frame without keypoints or rig pose has no valid image."""
    frames, cameras = points_world.shape[0], len(letterboxes)
    points: Float32[Tensor, "k 2 21 3"] = torch.where(valid[..., None, None], points_world, torch.full_like(points_world, torch.nan))
    projection: HandProjection = project_hands(rig, letterboxes, world_from_rig, points)
    labelled: Bool[Tensor, "k c 2"] = valid[:, None, :].expand(frames, cameras, 2).clone()
    return SegmentLabels(
        rows=np.arange(frames, dtype=np.int64),
        landmarks=points,
        projection=projection,
        circles=torch.from_numpy(enclosing_circles(projection.net_xy.numpy(), projection.in_front.numpy())),
        image_valid=usable[:, None].expand(frames, cameras).clone(),
        labelled=labelled,
        hand_label=torch.where(labelled, classify_visibility(projection.visible), torch.full_like(projection.visible, int(HandLabel.ABSENT))),
        contact_mm=torch.full((frames, 2), torch.nan),
    )


def _truth(entry: DatasetEntry, info: SegmentInfo) -> tuple[CameraRig, tuple[Letterbox, ...], HandTimeline, SegmentLabels]:
    """The rig, the timeline (frame indices, rig poses, the scaled generic hand, no poses) and the labels of every frame."""
    cameras, _, _, _, min_score = DATASET_SPECS[info.dataset]
    where: str = f"{info.dataset} {info.segment_id}"
    statics: pa.Table = entry.filter_segments([info.segment_id]).filter_contents([*cameras, *(f"{c}/pinhole" for c in cameras)]).reader(index=None).to_arrow_table()
    rig, letterboxes = coco3d_rig(statics, cameras, where)
    entities: list[str] = ["/world/rig_00", COCO_XYZ, *(f"{HANDS}/{s}/{p}" for s in SIDES for p in ("confidence", "scores"))]
    table: pa.Table = entry.filter_segments([info.segment_id]).filter_contents(entities).reader(index="frame_index").to_arrow_table()
    frames: Int64[ndarray, "k"] = np.asarray(table["frame_index"].to_numpy(zero_copy_only=False), dtype=np.int64)
    world_from_rig: Float32[Tensor, "k 4 4"] = torch.from_numpy(_world_from_rig(table))
    xyz, has_xyz = dense_rows(table[f"{COCO_XYZ}:Points3D:positions"], 133, inner=3)
    weight, has_weight = dense_rows(table[f"{COCO_XYZ}:simplecv.KeypointConfidence3D:confidences"], 133)
    usable: Bool[ndarray, "k"] = has_xyz & has_weight & np.isfinite(world_from_rig.numpy()).all(axis=(1, 2))
    xyz[~usable] = np.nan
    weight = np.where(usable[:, None], weight, np.float32(0.0))
    trusted: Bool[ndarray, "k 2"] = np.repeat(usable[:, None], 2, axis=1)
    for side, hand in enumerate(SIDES):  # keynet_rerun.coco3d_truth's trust rule
        trusted[:, side] &= np.nan_to_num(_scalar(table[f"{HANDS}/{hand}/confidence:Scalars:scalars"])) > 0
        if min_score is not None:
            trusted[:, side] &= np.nan_to_num(_scalar(table[f"{HANDS}/{hand}/scores:pred_score_quality"])) >= min_score
    generic = generic_hand_model()
    rest: Float32[Tensor, "21 3"] = generic.landmark_rest_positions.float()
    points, known = coco_landmarks(torch.from_numpy(xyz), torch.from_numpy(weight), palm_coefficients(rest))
    valid: Bool[Tensor, "k 2"] = torch.from_numpy(trusted) & known.all(dim=-1)
    phi: float = _coco_phi(points, valid, rest)
    labels: SegmentLabels = coco_labels(rig, letterboxes, world_from_rig, points, valid, torch.from_numpy(usable))
    nan_pose: HandPose = HandPose(torch.full((len(frames), 3, 3), torch.nan), torch.full((len(frames), 3), torch.nan), torch.full((len(frames), 22), torch.nan))
    timeline: HandTimeline = HandTimeline(
        video_time_ns=frames, world_from_rig=world_from_rig, headset_valid=torch.from_numpy(usable), poses=(nan_pose, nan_pose),
        confidence=valid.float(), has_pose=valid, hand_model=scaled_hand_model(generic, phi), hand_scale=phi,
    )
    return rig, letterboxes, timeline, labels


def read_coco_segment(entry: DatasetEntry, info: CocoSegmentInfo, device: torch.device) -> SegmentData:
    """``pipeline.read_segment`` for a COCO-133 segment: the video from its local layer files, at the entity and on the frame
    clock its video pointer names (an in-place segment), else from its base ``.rrd``."""
    rig, letterboxes, timeline, labels = _truth(entry, info)
    camera_videos: list[str] = [f"{camera}/pinhole/video" for camera in rig.names]
    sources: dict[str, VideoSource] = video_sources(entry, camera_videos)
    files: str | tuple[str, ...] = info.layer_paths or info.base_path
    read = read_videos(files, rig.names, entities=[sources[f"/{v.lstrip('/')}"].entity for v in camera_videos], frame_clock=dataset_clock(entry, "frame_index"))
    videos = tuple(RrdVideo(f"{camera}/pinhole/video", video, device) for camera, video in zip(rig.names, read, strict=True))
    # Crop roll 0, as keynet_rerun trains GSI and robocap-live cuts RoboCap's crops.
    return SegmentData(info=info, rig=rig, letterboxes=letterboxes, timeline=timeline, labels=labels, videos=videos, camera_angles=(0.0,) * len(videos))
