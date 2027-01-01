"""3D joints of the people: Sapiens2 on every person's box in every camera, triangulated and cleaned up per person.

Sapiens2 has no points for COCO-133's 68 face landmarks (23 to 90): they are always NaN. Nose, eyes and ears are body joints.
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from dataforge import schema
from dataforge.hands import log_keypoints3d
from dataforge.logging_toolkit import annotation_context
from dataforge.temporal_keypoints import bridge_short_gaps, drop_bone_outliers
from dataforge.triangulation import Camera, TriangulationBatch, triangulate_frames
from jaxtyping import Float32, Float64, Int64
from numpy import ndarray
from open4dgs.catalog_clip import FRAME_TIMELINE, MultiViewClip
from open4dgs.evaluate import mask_box
from posekit.models.sapiens import SapiensPoseConfig
from posekit.multiview_people import layer
from posekit.predictions import BoxDetections, Keypoints2d
from simplecv.catalog_layers import LocalSegment, atomic_recording
from simplecv.catalog_video_reader import select_decode_device
from simplecv.run_record import RunStart, start_run, write_run_record

from studiorecon.clip import clip_frames, read_clip, serve_clip
from studiorecon.contract import JOINTS_LAYER, PRED_ROOT, Joints, layer_file
from studiorecon.masks import MASKS_LAYER, ClipPeople, read_people_masks

POSE_FRAMES: int = 16
"""Frames of one camera per pose call."""


def joints_entity(person: int) -> str:
    """The entity of a person's COCO-133 joints."""
    return schema.person_coco133_xyz_path(person, pred=PRED_ROOT.rpartition("/")[2])


def detect_poses(clip: MultiViewClip, people: ClipPeople, config: SapiensPoseConfig) -> Float64[ndarray, "people frames cameras 133 3"]:
    """COCO-133 ``x, y, score`` of every person in every camera, in the clip's pixels; score 0 where the person has no mask."""
    device: torch.device = torch.device(select_decode_device())
    estimator = config.setup()
    found: Float64[ndarray, "people frames cameras 133 3"] = np.zeros((len(people.people), len(clip.frame_indices), len(clip.frames), 133, 3))
    for camera, frames in enumerate(clip.frames):
        for start in range(0, len(frames), POSE_FRAMES):
            ids = people.ids[camera][start : start + POSE_FRAMES].to(device)
            boxes = [(slot, t, mask_box(image == person + 1, pad=0.0)) for t, image in enumerate(ids) for slot, person in enumerate(people.people)]
            seen = [(slot, t, box) for slot, t, box in boxes if box is not None]
            if not seen:
                continue
            slots, times, xyxy = zip(*seen, strict=True)
            detections = BoxDetections(
                xyxy=torch.tensor(xyxy, dtype=torch.float32, device=device),
                scores=torch.ones(len(seen), device=device),
                frame_indices=torch.tensor(times, device=device),
            )
            pose: Keypoints2d = estimator(frames[start : start + POSE_FRAMES].to(device), detections)
            found[list(slots), [start + t for t in times], camera] = np.concatenate([pose.xy_numpy(), pose.scores_numpy()[..., None]], axis=-1)
    return found


def triangulate_people(clip: MultiViewClip, people: tuple[int, ...], poses: Float64[ndarray, "people frames cameras 133 3"]) -> Joints:
    """World joints from the poses in the cameras.

    A joint needs two cameras that agree. One that breaks the length of its bones is dropped, then gaps of up to half a
    second are bridged at 75 % of the confidence, except where the straight line itself breaks a bone.
    """
    # Poses, intrinsics and triangulate_frames all put pixel centres at integers.
    cameras: list[Camera] = [
        Camera(K=k_matrix, world_T_cam=world_T_cam, radial=(0.0, 0.0), entity=name, size=size)
        for name, k_matrix, world_T_cam, size in zip(
            clip.camera_names, clip.K.double().numpy(), clip.world_T_cam.double().numpy(), clip.sizes, strict=True
        )
    ]
    xyz: Float32[ndarray, "people frames 133 3"] = np.empty((*poses.shape[:2], 133, 3), dtype=np.float32)
    confidence: Float32[ndarray, "people frames 133"] = np.empty(xyz.shape[:3], dtype=np.float32)
    for slot, pose in enumerate(poses):
        batch: TriangulationBatch = triangulate_frames(cameras, pose[..., :2], pose[..., 2])
        kept: Float32[ndarray, "frames 133 3"] = drop_bone_outliers(batch.xyz, batch.confidence)
        bridged, scores, _ = bridge_short_gaps(kept, batch.confidence, clip.fps)
        xyz[slot] = drop_bone_outliers(bridged, scores)
        confidence[slot] = np.where(np.isfinite(xyz[slot]).all(axis=-1), scores, 0.0)
    return Joints(people=people, frame_indices=clip.frame_indices.numpy(), xyz=xyz, confidence=confidence)


def write_joints(folder: Path, segment: str) -> None:
    """The ``joints`` layer: every frame of the clip, for the people to reconstruct."""
    config = SapiensPoseConfig()
    run: RunStart = start_run(config, source=Path(__file__))
    with serve_clip(folder, (MASKS_LAYER,)) as local:
        # posekit writes one row of this entity for every frame that it segmented.
        clock: pa.Table = local.dataset.filter_segments(segment).filter_contents([layer.UNSURE]).reader(index=FRAME_TIMELINE).to_arrow_table()
        clip: MultiViewClip = read_clip(local, clip_frames(local))
        people: ClipPeople = read_people_masks(local, clip)
    joints: Joints = triangulate_people(clip, people.people, detect_poses(clip, people, config))
    with atomic_recording(layer_file(folder, JOINTS_LAYER, segment), application_id="studiorecon", recording_id=segment, send_properties=False) as recording:
        recording.log(f"{PRED_ROOT}/people", annotation_context(), static=True)
        for slot, person in enumerate(joints.people):
            log_keypoints3d(
                recording,
                times_ns=clock.column("video_time").to_numpy().astype(np.int64),
                frame_indices=joints.frame_indices,
                positions=joints.xyz[slot],
                confidence=joints.confidence[slot],
                path=joints_entity(person),
            )
        write_run_record(recording, run.finish(JOINTS_LAYER, segment))


def read_joints(local: LocalSegment, clip: MultiViewClip) -> Joints:
    """The ``joints`` layer of a served clip, on the clip's frames.

    Raises:
        ValueError: If the layer lacks one of the frames.
    """
    table: pa.Table = (
        local.dataset.filter_segments(local.segment).filter_contents(f"{PRED_ROOT}/people/**").reader(index=FRAME_TIMELINE).to_arrow_table()
    )
    suffix: str = "/coco133_xyz:Points3D:positions"
    people: tuple[int, ...] = tuple(sorted(int(name.removesuffix(suffix).rpartition("_")[2]) for name in table.column_names if name.endswith(suffix)))
    wanted: Int64[ndarray, " frames"] = clip.frame_indices.numpy()
    held: Int64[ndarray, " rows"] = table.column(FRAME_TIMELINE).to_numpy().astype(np.int64)
    missing: list[int] = np.setdiff1d(wanted, held).tolist()
    if missing:
        raise ValueError(f"{local.segment}: no joints at the frames {missing}")
    table = table.take(np.searchsorted(held, wanted))

    def rows(component: str, *shape: int) -> Float32[ndarray, "people frames *shape"]:
        # Every row holds all 133 joints, so the flat values are dense.
        columns = [np.array(table.column(f"{joints_entity(person)}:{component}").to_pylist(), dtype=np.float32) for person in people]
        return np.stack(columns).reshape(len(people), len(wanted), *shape)

    return Joints(
        people=people,
        frame_indices=wanted,
        xyz=rows("Points3D:positions", 133, 3),
        confidence=rows("simplecv.KeypointConfidence3D:confidences", 133),
    )
