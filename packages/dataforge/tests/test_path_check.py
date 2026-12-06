"""check_segment flags each exoego_schema rule it enforces, and passes a clean segment."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import rerun as rr

Log = Callable[[rr.RecordingStream], None]


def write_layer(directory: Path, layer: str, log: Log) -> Path:
    """One layer file of segment ``seg``: whatever ``log`` writes, saved to ``<directory>/<layer>.rrd``."""
    path: Path = directory / f"{layer}.rrd"
    rec: rr.RecordingStream = rr.RecordingStream("path-check-test", recording_id="seg", send_properties=False)
    rec.save(path)
    log(rec)
    rec.flush()
    return path


def clean_base(rec: rr.RecordingStream) -> None:
    rec.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rec.log("/world/rig_00", rr.AnyValues(schema_version="exoego:v2"), static=True)
    rec.log("/world/rig_00/cam_00", rr.Transform3D(translation=[0.0, 0.0, 0.0]), static=True)
    rec.log("/world/rig_00/cam_00/pinhole", rr.Pinhole(focal_length=100.0, width=64, height=48), static=True)
    rec.send_property("capture", rr.AnyValues(sequence="seg"))


def clean_gt(rec: rr.RecordingStream) -> None:
    rec.set_time("video_time", duration=0.0)
    rec.log("/world/rig_00", rr.Transform3D(translation=[1.0, 0.0, 0.0]))
    rec.log("/world/runs/gt/trajectory", rr.LineStrips3D([np.zeros((2, 3), dtype=np.float32)]), static=True)
    rec.send_property("gt", rr.AnyValues(source="test"))
    rec.send_property("run_gt", rr.AnyValues(host="test"))


def check(tmp_path: Path, **layers: Log) -> list[str]:
    from dataforge.path_check import check_segment

    return [v.rule for v in check_segment({layer: write_layer(tmp_path, layer, log) for layer, log in layers.items()})]


def test_clean_segment_passes(tmp_path: Path) -> None:
    assert check(tmp_path, base=clean_base, gt=clean_gt) == []


def _with(extra: Log) -> Log:
    def log(rec: rr.RecordingStream) -> None:
        clean_base(rec)
        extra(rec)

    return log


@pytest.mark.parametrize(
    ("rule", "extra"),
    [
        ("top", lambda rec: rec.log("/camera/image", rr.Points2D([[0.0, 0.0]]), static=True)),
        ("world", lambda rec: rec.log("/world/hands/left", rr.Points3D([[0.0, 0.0, 0.0]]), static=True)),
        ("pad", lambda rec: rec.log("/world/rig_1", rr.AnyValues(schema_version="exoego:v2"), static=True)),
        ("cam", lambda rec: rec.log("/world/rig_00/cam_01/pinhole", rr.Pinhole(focal_length=1.0, width=2, height=2), static=True)),
        (
            "pinhole",
            lambda rec: (
                rec.log("/world/rig_00/cam_01", rr.Transform3D(translation=[0.0, 0.0, 0.0]), static=True),
                rec.log("/world/rig_00/cam_01/pinhole", rr.Pinhole(focal_length=1.0, width=2, height=2)),
            ),
        ),
        (
            "pinhole",
            lambda rec: (
                rec.log("/world/rig_00/cam_01", rr.Transform3D(translation=[0.0, 0.0, 0.0]), static=True),
                rec.log("/world/rig_00/cam_01/pinhole/video", rr.VideoStream(codec=rr.VideoCodec.H264), static=True),
            ),
        ),
        ("cam", lambda rec: rec.log("/world/rig_00/cam_01", rr.AnyValues(calibration_source="none"), static=True)
                or rec.log("/world/rig_00/cam_01/pinhole/video", rr.VideoStream(codec=rr.VideoCodec.H264), static=True)),
        ("rig", lambda rec: rec.log("/world/rig_03/imu_00", rr.Transform3D(translation=[0.0, 0.0, 0.0]), static=True)),
        ("video", lambda rec: rec.log("/world/rig_00/cam_00/video", rr.VideoStream(codec=rr.VideoCodec.H264), static=True)),
        ("rig", lambda rec: rec.log("/world/rig_02/cam_00", rr.Transform3D(translation=[0.0, 0.0, 0.0]), static=True)),
    ],
)
def test_base_rule_flags(tmp_path: Path, rule: str, extra: Log) -> None:
    assert rule in check(tmp_path, base=_with(extra))


def test_a_camera_that_states_its_missing_calibration_passes(tmp_path: Path) -> None:
    """§6.2 asks a Pinhole only of calibrated cameras: a camera node that says why it has none (calibration_source) passes."""

    def uncalibrated(rec: rr.RecordingStream) -> None:
        rec.log("/world/rig_00/cam_01", rr.Transform3D(translation=[0.0, 0.0, 0.0]), rr.AnyValues(calibration_source="none"), static=True)
        rec.log("/world/rig_00/cam_01/pinhole/video", rr.VideoStream(codec=rr.VideoCodec.H264), static=True)

    assert check(tmp_path, base=_with(uncalibrated)) == []


def test_component_written_by_two_layers(tmp_path: Path) -> None:
    def gt_rewrites_rig(rec: rr.RecordingStream) -> None:
        clean_gt(rec)
        rec.log("/world/rig_00", rr.AnyValues(schema_version="exoego:v2"), static=True)

    assert "writer" in check(tmp_path, base=clean_base, gt=gt_rewrites_rig)


def test_root_statics_only_in_base(tmp_path: Path) -> None:
    def gt_with_root(rec: rr.RecordingStream) -> None:
        clean_gt(rec)
        rec.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    assert "root" in check(tmp_path, base=clean_base, gt=gt_with_root)


@pytest.mark.parametrize("groups", [[], ["gt", "gsi_mano"]])
def test_layer_property_groups(tmp_path: Path, groups: list[str]) -> None:
    def gt(rec: rr.RecordingStream) -> None:
        rec.log("/world/runs/gt/trajectory", rr.LineStrips3D([np.zeros((2, 3), dtype=np.float32)]), static=True)
        for group in groups:
            rec.send_property(group, rr.AnyValues(x=1))

    assert "props" in check(tmp_path, base=clean_base, gt=gt)


SMOKE_ROOT_ENV: str = "DATAFORGE_SMOKE_ROOT"


@pytest.mark.integration
def test_smoke_tree_follows_the_schema(capsys: pytest.CaptureFixture[str]) -> None:
    """Every converted smoke dataset (``$DATAFORGE_SMOKE_ROOT/<dataset>/<layer>/<segment>.rrd``) passes the CLI's check."""
    import os

    from dataforge.apis import check_paths

    root: str | None = os.environ.get(SMOKE_ROOT_ENV)
    if not root or not Path(root).is_dir():
        pytest.skip(f"no smoke tree: set {SMOKE_ROOT_ENV} to a dataforge-smoke output tree")
    failed: list[str] = []
    for dataset in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        try:
            check_paths.main(check_paths.Config(root=dataset))
        except SystemExit:
            failed.append(dataset.name)
    assert not failed, capsys.readouterr().out


def test_the_check_reads_the_file_registration_takes(tmp_path: Path) -> None:
    """A rebuilt layer sits in ``<layer>/v<stamp>/``; the check must judge that one, as ``dataforge-register`` registers it."""
    from dataforge.path_check import segment_layers

    for relative in ("base/ds__seg.rrd", "trail/ds__seg.rrd", "trail/v20261202-030000-000000/ds__seg.rrd", "timing/ds__seg.rrd"):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / relative).touch()
    assert segment_layers(tmp_path) == {"ds__seg": {"base": tmp_path / "base/ds__seg.rrd", "trail": tmp_path / "trail/v20261202-030000-000000/ds__seg.rrd"}}
