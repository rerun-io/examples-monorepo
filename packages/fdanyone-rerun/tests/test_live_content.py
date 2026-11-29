"""The views half's new live content, CPU only: GVHMR's detections over the source and the conditioning (ring, skeleton
videos, source crop and mask) in their own layers."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import rerun as rr
import torch
from rerun.chunk import RrdReader

FRAMES: int = 5


def _entities(path: Path) -> set[str]:
    return {str(chunk.entity_path) for chunk in RrdReader(path).stream().to_chunks()}


def test_detections_land_on_the_source_per_frame(tmp_path: Path) -> None:
    from fdanyone.motion.result import SMPL_PARAMETER_NAMES, MotionResult
    from fdanyone_rerun.rerun_log import DETECTIONS, log_detections

    motion = MotionResult(
        gvhmr_revision="0" * 40, fps=Fraction(25), frame_timestamps_sec=tuple(k / 25 for k in range(FRAMES)),
        source_frame_indices=tuple(range(FRAMES)), source_pts=(None,) * FRAMES, source_size_bytes=1, source_mtime_ns=1,
        image_height=64, image_width=32, smpl_params_global={name: torch.zeros(1) for name in SMPL_PARAMETER_NAMES},
        smpl_params_incam={name: torch.zeros(1) for name in SMPL_PARAMETER_NAMES}, K_fullimg=torch.eye(3).repeat(FRAMES, 1, 1),
        observed_keypoints_2d=torch.rand(FRAMES, 17, 3), person_boxes_xyxy=torch.tensor([[2.0, 4.0, 30.0, 60.0]] * FRAMES),
        person_crops_xys=torch.tensor([[16.0, 32.0, 40.0]] * FRAMES),
    )  # fmt: skip
    recording = rr.RecordingStream("fdanyone-detect-test", recording_id="detect")
    recording.save(tmp_path / "detect.rrd")
    log_detections(motion, recording)
    recording.disconnect()

    temporal: dict[str, int] = {}
    for chunk in RrdReader(tmp_path / "detect.rrd").stream().to_chunks():
        if not chunk.is_static:
            temporal[str(chunk.entity_path)] = temporal.get(str(chunk.entity_path), 0) + chunk.num_rows
    assert temporal == {f"{DETECTIONS}/{name}": FRAMES for name in ("person_box", "vitpose_crop", "vitpose_keypoints")}


def _conditioning(root: Path) -> Path:
    """A small skeleton-stage output: two target cameras, one RCP camera, their skeleton videos, the crop and the mask."""
    from fdanyone.skeleton.pipeline import SOURCE_MASK_VIDEO
    from fdanyone.video import write_video

    frames = tuple(np.full((64, 32, 3), 40 * k, dtype=np.uint8) for k in range(FRAMES))
    pose = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, -2.5], [0.0, 0.0, 0.0, 1.0]]

    def camera(camera_id: int, folder: str) -> dict:
        write_video(frames, root / folder / f"{camera_id:02d}.mp4", Fraction(25), preset="ultrafast")
        return {"camera_id": camera_id, "layer_index": 0, "pitch_degrees": 15.0, "yaw_degrees": 60.0 * camera_id, "K": [[50.0, 0, 16], [0, 50.0, 32], [0, 0, 1]],
                "camera_to_world": pose, "image_width": 32, "image_height": 64, "skeleton_video": f"{folder}/{camera_id:02d}.mp4", "position": [0, 0, 0]}  # fmt: skip

    rig = {"cameras": [camera(0, "goliath40"), camera(1, "goliath40")], "rcp_cameras": [camera(4, "rcp_goliath40")], "front_camera_ids": [0]}
    (root / "cameras.json").write_text(json.dumps(rig))
    (root / "metadata.json").write_text(json.dumps({"fps_num": 25, "fps_den": 1, "source_crop": {"left": 2, "top": 0, "width": 28, "height": 64}}))
    write_video(frames, root / "source.mkv", Fraction(25), preset="ultrafast")
    write_video(frames, root / SOURCE_MASK_VIDEO, Fraction(25), preset="ultrafast")
    return root


def test_the_conditioning_gives_the_ring_skeletons_crop_and_mask(tmp_path: Path) -> None:
    from fdanyone_rerun.catalog import SOURCE_PINHOLE, camera_entity, pinhole_entity
    from fdanyone_rerun.outputs import read_conditioning
    from fdanyone_rerun.rerun_log import SOURCE_MASK, log_conditioning, skeleton_entity

    root: Path = _conditioning(tmp_path / "conditioning")
    assert len(read_conditioning(root)[0].rcp_cameras) == 1
    recording = rr.RecordingStream("fdanyone-skeleton-test", recording_id="skeletons")
    recording.save(tmp_path / "skeletons.rrd")
    log_conditioning(root, recording)
    recording.disconnect()

    entities: set[str] = _entities(tmp_path / "skeletons.rrd")
    for view in (0, 1):
        assert {camera_entity(view), pinhole_entity(view), f"{skeleton_entity(view)}/video"} <= entities
        assert f"{pinhole_entity(view)}/skeleton" not in entities, "the skeleton canvas is not the view's image"
    assert {f"{SOURCE_PINHOLE}/crop", f"{SOURCE_MASK}/video"} <= entities
    assert not any(entity.endswith("/video") and "/world/rig_" in entity for entity in entities), "the views' videos come later"
    from simplecv.testing import read_video_stream_from_rrd

    _, _, samples = read_video_stream_from_rrd(str(tmp_path / "skeletons.rrd"), f"{skeleton_entity(0)}/video", "video_time")
    decoder = __import__("av").CodecContext.create("h264", "r")
    packets = [packet for sample in samples.to_pylist() for packet in decoder.parse(b"".join(bytes(blob) for blob in sample))]
    first = next(frame for packet in [*packets, None] for frame in decoder.decode(packet))
    assert (first.width, first.height) == (16, 32), "the skeleton preview is half of its canvas, aspect kept"


def test_the_viewer_masks_have_even_sides() -> None:
    """A 1920x1084 clip's quarter is 480x271: odd, which 4:2:0 H.264 cannot encode (the skeleton stage would fail)."""
    from fdanyone.skeleton.pipeline import viewer_masks

    assert viewer_masks(torch.zeros((2, 1084, 1920), dtype=torch.uint8)).shape == (2, 270, 480)


def test_a_video_without_b_frames_needs_no_transcode(tmp_path: Path) -> None:
    """The mask and the logged clips are written without B-frames, so a VideoStream takes their packets as they are.
    A preset that uses B-frames shows the flag at work (ultrafast has none either way)."""
    import av

    from fdanyone.video import write_video

    rng = np.random.default_rng(0)
    frames = tuple(np.roll(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8), shift=k, axis=1) for k in range(30))

    def has_b_frames(b_frames: bool) -> int:
        path: Path = write_video(frames, tmp_path / f"clip-{b_frames}.mp4", Fraction(25), preset="medium", b_frames=b_frames)
        with av.open(str(path)) as container:
            return container.streams.video[0].codec_context.has_b_frames

    assert has_b_frames(True) > 0 and has_b_frames(False) == 0


def test_the_person_half_logs_mattes_priors_and_training_steps(tmp_path: Path) -> None:
    from open4dgs.splat_export import DeviceSplats

    from fdanyone_rerun.rerun_log import (
        MATTES,
        PRIOR,
        TRAIN_PREVIEW_FRONT,
        TRAIN_SCALARS,
        TRAIN_SPLATS,
        TrainStep,
        log_matte,
        log_prior_view,
        log_train_step,
    )

    recording = rr.RecordingStream("fdanyone-person-test", recording_id="person")
    recording.save(tmp_path / "person.rrd")
    log_matte(0, torch.zeros((FRAMES, 64, 32), dtype=torch.uint8), Fraction(25), recording)
    log_prior_view(0, torch.rand(FRAMES, 64, 32).half() + 1.0, torch.full((FRAMES, 64, 32, 3), 128, dtype=torch.uint8), Fraction(25), recording)
    rows = 40
    splats = DeviceSplats(
        centers=torch.zeros((rows, 3)), scales=torch.ones((rows, 3)), quaternions=torch.tensor([0.0, 0, 0, 1]).repeat(rows, 1),
        colors=torch.full((rows, 4), 200, dtype=torch.uint8), opacity=torch.linspace(0.0, 1.0, rows),
    )  # fmt: skip
    step = TrainStep(step=1000, scalars={"loss/rgb": (1000, 0.02)}, renders={TRAIN_PREVIEW_FRONT: torch.zeros((64, 32, 3), dtype=torch.uint8)}, snapshot=splats)
    log_train_step(step, recording)
    late = TrainStep(step=1000, scalars={}, renders={}, snapshot=None, histories={"prior/depth": [(100, 0.5), (200, 0.4), (300, 0.3)]})
    log_train_step(late, recording)  # the prior loss's terms, which the trainer hands over only at the end
    recording.disconnect()

    entities: set[str] = _entities(tmp_path / "person.rrd")
    assert not any(entity.startswith("/world") for entity in entities), "a matte under a pinhole would draw in every 3D view's frustum"
    assert {f"{MATTES}/00/video", f"{PRIOR}/00/depth/video", f"{PRIOR}/00/normals/video", TRAIN_SPLATS, TRAIN_PREVIEW_FRONT, f"{TRAIN_SCALARS}/loss/rgb"} <= entities
    snapshot = next(chunk for chunk in RrdReader(tmp_path / "person.rrd").stream().to_chunks() if str(chunk.entity_path) == TRAIN_SPLATS and not chunk.is_static)
    assert len(snapshot.to_record_batch().column("GaussianSplats3D:centers").to_pylist()[0]) == 39  # the row at zero opacity is dropped (DeviceSplats.to_host)
    prior_rows = sum(chunk.num_rows for chunk in RrdReader(tmp_path / "person.rrd").stream().to_chunks() if str(chunk.entity_path) == f"{TRAIN_SCALARS}/prior/depth" and not chunk.is_static)
    assert prior_rows == 3, "a late history lands whole"
    static = [chunk for chunk in RrdReader(tmp_path / "person.rrd").stream().to_chunks() if str(chunk.entity_path) == TRAIN_SPLATS and chunk.is_static]
    assert any("ViewCoordinates:xyz" in chunk.to_record_batch().schema.names for chunk in static), "the snapshot stands upright (Y up, as /world)"
