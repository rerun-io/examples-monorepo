"""derive_trail: the trail layer of a worn dataset, derived from the moving rigs' registered poses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
from conftest import column_rows, read_back


def pose_layer(
    path: Path,
    rig: str,
    xyz: np.ndarray,
    times_ns: np.ndarray,
    quaternions_xyzw: np.ndarray | None = None,
    view_coordinates: rr.components.ViewCoordinates | None = None,
    matrices: np.ndarray | None = None,
) -> Path:
    """A layer whose ``rig`` node moves through ``xyz`` at ``times_ns`` (plus a static exo rig that never moves); a base
    layer also states the world's axes at the root (``view_coordinates``)."""
    with rr.RecordingStream("dataforge", recording_id="seg") as rec:
        rec.save(path)
        if view_coordinates is not None:
            rec.log("/", rr.ViewCoordinates(view_coordinates), static=True)
        rec.log("/world/rig_01", rr.Transform3D(translation=[5.0, 0.0, 0.0]), static=True)
        rr.send_columns(
            rig,
            indexes=[rr.TimeColumn("video_time", duration=times_ns.astype("timedelta64[ns]"))],
            columns=rr.Transform3D.columns(translation=xyz, mat3x3=matrices)
            if matrices is not None
            else rr.Transform3D.columns(
                translation=xyz, quaternion=np.tile([0.0, 0.0, 0.0, 1.0], (len(xyz), 1)) if quaternions_xyzw is None else quaternions_xyzw
            ),
            recording=rec,
        )
    return path


def test_a_moving_rig_gets_a_trail_and_a_still_rig_gets_none(tmp_path: Path) -> None:
    from dataforge import schema
    from dataforge.trail import derive_trail

    times_ns: np.ndarray = np.arange(0, 3_000_000_000, 33_333_333, dtype=np.int64)
    xyz: np.ndarray = np.stack([np.linspace(0.0, 0.5, times_ns.size), np.zeros(times_ns.size), np.zeros(times_ns.size)], axis=1)
    target: Path = tmp_path / "trail.rrd"
    derive_trail([pose_layer(tmp_path / "pose.rrd", "/world/rig_00", xyz, times_ns)], "seg", target, rigs=(0, 1))

    store = read_back(target)
    rows: pa.Table = column_rows(store, f"{schema.trail_path('rig_00')}:LineStrips3D:strips")
    assert rows.num_rows == times_ns.size, "a row per pose at 30 Hz"
    assert schema.trail_path("rig_01") not in {c.entity_path for c in store.schema().component_columns()}
    assert schema.trajectory_path("rig_00") not in {c.entity_path for c in store.schema().component_columns()}, "0.5 m: no whole path"


def test_a_walking_rig_also_gets_its_whole_path_and_gaps_break_both(tmp_path: Path) -> None:
    from dataforge import schema
    from dataforge.trail import derive_trail

    times_ns: np.ndarray = np.concatenate([np.arange(0, 1_000_000_000, 100_000_000), np.arange(5_000_000_000, 6_000_000_000, 100_000_000)]).astype(np.int64)
    xyz: np.ndarray = np.stack([np.linspace(0.0, 4.0, times_ns.size), np.zeros(times_ns.size), np.zeros(times_ns.size)], axis=1)
    target: Path = tmp_path / "trail.rrd"
    derive_trail([pose_layer(tmp_path / "pose.rrd", "/world/rig_02", xyz, times_ns)], "seg", target, rigs=(2,))

    store = read_back(target)
    path = schema.trajectory_path("rig_02")
    strips = store.reader(index=None, contents=path).to_arrow_table().to_pylist()[0][f"{path}:LineStrips3D:strips"]
    assert len(strips) == 2, "one strip per span"
    for row in column_rows(store, f"{schema.trail_path('rig_02')}:LineStrips3D:strips").column(1).to_pylist():
        points = np.asarray([p for strip in row for p in strip])
        assert not (points[:, 0].min() < 1.9 and points[:, 0].max() > 2.0), "no trail row crosses the 4 s gap"


def test_a_diagonal_walk_over_a_metre_gets_its_whole_path(tmp_path: Path) -> None:
    """(0,0,0) -> (0.8,0.8,0) spans 1.13 m though no axis moves a metre."""
    from dataforge import schema
    from dataforge.trail import derive_trail

    times_ns: np.ndarray = np.arange(0, 2_000_000_000, 100_000_000, dtype=np.int64)
    ramp: np.ndarray = np.linspace(0.0, 0.8, times_ns.size)
    xyz: np.ndarray = np.stack([ramp, ramp, np.zeros(times_ns.size)], axis=1)
    target: Path = tmp_path / "trail.rrd"
    derive_trail([pose_layer(tmp_path / "pose.rrd", "/world/rig_00", xyz, times_ns)], "seg", target, rigs=(0,))
    assert schema.trajectory_path("rig_00") in {c.entity_path for c in read_back(target).schema().component_columns()}


def panning_camera(times_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An RDF camera standing still and panning about a z-up world's up axis, tilted 30 degrees down: (yaw, world_R_cam, xyz)."""
    from scipy.spatial.transform import Rotation

    yaw_rad: np.ndarray = np.linspace(0.0, 1.5 * np.pi, times_ns.size)
    level_R_cam: Rotation = Rotation.from_matrix([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    world_R_cam: Rotation = Rotation.from_euler("z", yaw_rad[:, None]) * level_R_cam * Rotation.from_euler("x", -np.pi / 6)
    xyz: np.ndarray = np.stack([np.linspace(0.0, 0.3, times_ns.size), np.zeros(times_ns.size), np.full(times_ns.size, 1.4)], axis=1)
    return yaw_rad, world_R_cam.as_matrix(), xyz


def follow_rows(target: Path) -> tuple[np.ndarray, np.ndarray]:
    """The follow frame's (translations, world_R_follow) as written."""
    from dataforge import schema

    store = read_back(target)
    follow: str = schema.follow_path("rig_00")
    translations: np.ndarray = np.asarray(column_rows(store, f"{follow}:Transform3D:translation").column(1).to_pylist(), dtype=np.float64).reshape(-1, 3)
    matrices: np.ndarray = np.asarray(column_rows(store, f"{follow}:Transform3D:mat3x3").column(1).to_pylist(), dtype=np.float64).reshape(-1, 3, 3)
    return translations, matrices.transpose(0, 2, 1)  # Rerun stores mat3x3 column-major


@pytest.mark.parametrize("encoding", ["quaternion", "mat3x3"])
def test_a_handheld_camera_gets_a_level_follow_frame_that_turns_with_it(tmp_path: Path, encoding: str) -> None:
    """The follow frame sits on the camera, its x along where the camera looks on the ground, its z the world's up (no tilt
    from the hand). The heading is low-passed: on a steady pan of rate w, sampled every dt, it settles to a lag of
    arg(1 - (1 - a) exp(-i w dt)), a = 1 - exp(-dt / tau) (about w tau). Either rotation encoding of the rig works."""
    from scipy.spatial.transform import Rotation

    from dataforge.trail import derive_trail

    times_ns: np.ndarray = np.arange(0, 20_000_000_000, 100_000_000, dtype=np.int64)
    yaw_rad, world_R_cam, xyz = panning_camera(times_ns)
    rotations: dict[str, np.ndarray] = {"quaternions_xyzw": Rotation.from_matrix(world_R_cam).as_quat()} if encoding == "quaternion" else {"matrices": world_R_cam}
    layer: Path = pose_layer(tmp_path / "pose.rrd", "/world/rig_00", xyz, times_ns, view_coordinates=rr.ViewCoordinates.RIGHT_HAND_Z_UP, **rotations)
    target: Path = tmp_path / "trail.rrd"
    derive_trail([layer], "seg", target, rigs=(0,), follow=True)

    translations, world_R_follow = follow_rows(target)
    np.testing.assert_allclose(translations, xyz, atol=1e-6)
    from simplecv.rerun_follow_frame import LOOK_TAU_S

    follow_yaw_rad: np.ndarray = np.arctan2(world_R_follow[:, 1, 0], world_R_follow[:, 0, 0])
    lag_rad: np.ndarray = np.angle(np.exp(1j * (yaw_rad - follow_yaw_rad)))
    dt_s: float = float(times_ns[1] - times_ns[0]) * 1e-9
    step_rad: float = float(yaw_rad[1] - yaw_rad[0])
    blend: float = 1.0 - float(np.exp(-dt_s / LOOK_TAU_S))
    settled_lag_rad: float = float(np.angle(1.0 - (1.0 - blend) * np.exp(-1j * step_rad)))
    settled: np.ndarray = times_ns > 10 * LOOK_TAU_S * 1e9
    np.testing.assert_allclose(lag_rad[settled], settled_lag_rad, atol=1e-4, err_msg="x turns with the camera, one filter lag behind")
    np.testing.assert_allclose(world_R_follow[:, :, 2], np.tile([0.0, 0.0, 1.0], (times_ns.size, 1)), atol=1e-6, err_msg="level")


def test_a_dataset_that_asks_for_a_follow_frame_needs_stated_world_axes(tmp_path: Path) -> None:
    """Up is the dataset's stated axis, never a guess: asked for without a root ViewCoordinates, the layer refuses."""
    from dataforge.trail import derive_trail

    times_ns: np.ndarray = np.arange(0, 2_000_000_000, 100_000_000, dtype=np.int64)
    xyz: np.ndarray = np.stack([np.linspace(0.0, 2.0, times_ns.size), np.zeros(times_ns.size), np.zeros(times_ns.size)], axis=1)
    with pytest.raises(ValueError, match="ViewCoordinates"):
        derive_trail([pose_layer(tmp_path / "pose.rrd", "/world/rig_00", xyz, times_ns)], "seg", tmp_path / "trail.rrd", rigs=(0,), follow=True)


def test_a_dataset_that_does_not_ask_gets_no_follow_frame(tmp_path: Path) -> None:
    from dataforge import schema
    from dataforge.trail import derive_trail

    times_ns: np.ndarray = np.arange(0, 2_000_000_000, 100_000_000, dtype=np.int64)
    yaw_rad, world_R_cam, xyz = panning_camera(times_ns)
    layer: Path = pose_layer(tmp_path / "pose.rrd", "/world/rig_00", xyz, times_ns, view_coordinates=rr.ViewCoordinates.RIGHT_HAND_Z_UP, matrices=world_R_cam)
    target: Path = tmp_path / "trail.rrd"
    derive_trail([layer], "seg", target, rigs=(0,))
    assert schema.follow_path("rig_00") not in {c.entity_path for c in read_back(target).schema().component_columns()}
