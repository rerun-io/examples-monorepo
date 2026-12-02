"""derive_trail: the trail layer of a worn dataset, derived from the moving rigs' registered poses."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
from conftest import column_rows, read_back


def pose_layer(path: Path, rig: str, xyz: np.ndarray, times_ns: np.ndarray) -> Path:
    """A layer whose ``rig`` node moves through ``xyz`` at ``times_ns`` (plus a static exo rig that never moves)."""
    with rr.RecordingStream("dataforge", recording_id="seg") as rec:
        rec.save(path)
        rec.log("/world/rig_01", rr.Transform3D(translation=[5.0, 0.0, 0.0]), static=True)
        rr.send_columns(
            rig,
            indexes=[rr.TimeColumn("video_time", duration=times_ns.astype("timedelta64[ns]"))],
            columns=rr.Transform3D.columns(translation=xyz, quaternion=np.tile([0.0, 0.0, 0.0, 1.0], (len(xyz), 1))),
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
