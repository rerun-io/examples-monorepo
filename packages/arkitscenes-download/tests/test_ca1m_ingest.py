"""CA-1M reads the dataforge base layer and writes its layers under /world/gt/laser."""

from pathlib import Path

import numpy as np
import pytest
import rerun as rr
from rerun.chunk import RrdReader

from arkitscenes_download.ca1m.alignment import RigidAlignment
from arkitscenes_download.ca1m.ingest import BaseTrajectory, GtCoverage, _write_pose_layer, read_base_trajectory, read_capture_epoch
from arkitscenes_download.paths import APPLICATION_ID, LASER, LASER_RIG, TIMELINE, recording_id


def write_base(path: Path, cam_transform: rr.Transform3D) -> None:
    """A base layer as dataforge writes it: the capture property, world_T_rig on video_time, a static rig_T_cam."""
    with rr.RecordingStream(APPLICATION_ID, recording_id=recording_id("1"), send_properties=False) as recording:
        recording.save(path)
        recording.send_property("capture", rr.AnyValues(uptime_epoch_seconds=12.5))
        recording.log("world/rig_00/cam_00", cam_transform, static=True)
        rr.send_columns(
            "world/rig_00",
            indexes=[rr.TimeColumn(TIMELINE, duration=np.array([0.2, 0.0, 0.1]))],
            columns=rr.Transform3D.columns(translation=np.array([[2.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]]), quaternion=[[0.0, 0, 0, 1]] * 3),
            recording=recording,
        )


def test_reads_epoch_and_sorted_trajectory_from_the_base_layer(tmp_path: Path) -> None:
    base: Path = tmp_path / "base.rrd"
    write_base(base, rr.Transform3D(translation=[0.0, 0.0, 0.0], mat3x3=np.eye(3)))
    assert read_capture_epoch(base) == 12.5
    trajectory: BaseTrajectory = read_base_trajectory(base)
    np.testing.assert_allclose(trajectory.video_times_s, [0.0, 0.1, 0.2])
    np.testing.assert_allclose(trajectory.translations_xyz[:, 0], [0.0, 1.0, 2.0])


def test_refuses_a_wide_camera_that_is_not_the_rig_reference(tmp_path: Path) -> None:
    base: Path = tmp_path / "base.rrd"
    write_base(base, rr.Transform3D(translation=[0.1, 0.0, 0.0], mat3x3=np.eye(3)))
    with pytest.raises(ValueError, match="not the rig reference"):
        read_base_trajectory(base)


def test_pose_layer_aligns_its_own_laser_node(tmp_path: Path) -> None:
    """The alignment sits on /world/gt/laser, the poses below it; the property group is named after the layer."""
    output: Path = tmp_path / "gt_poses.rrd"
    alignment = RigidAlignment(rotation_33=np.eye(3), translation_xyz=np.zeros(3), rms_m=0.001, source_extent2_m=1.0)
    coverage = GtCoverage(gt_start_s=0.0, gt_end_s=1.0, video_end_s=1.0, max_interior_gap_s=0.1)
    _write_pose_layer(output, "1", np.array([0.0, 1.0]), np.tile(np.eye(4), (2, 1, 1)), alignment, coverage)
    entities: set[str] = {str(chunk.entity_path) for chunk in RrdReader(output).stream()}
    assert {f"/{LASER}", f"/{LASER_RIG}", "/__properties/gt_poses"} <= entities
