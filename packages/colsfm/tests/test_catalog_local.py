"""A catalog input from local files: a base rrd and named layer rrds, served on a private in-process catalog."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import tyro

from colsfm.apis.run import CatalogCommand, Command
from colsfm.catalog import CatalogInputConfig, read_catalog_trajectory, serve_catalog_input


def _recording(path: Path, entity: str, translations: list[list[float]] | None = None) -> Path:
    import rerun as rr

    recording = rr.RecordingStream("colsfm-test", recording_id="seg")
    recording.save(path)
    recording.log(entity, rr.Points3D([[0.0, 0.0, 0.0]]), static=True)
    for index, translation in enumerate(translations or []):
        recording.set_time("video_time", duration=np.timedelta64(1_000 * (index + 1), "ns"))
        recording.log(entity, rr.Transform3D(translation=translation, quaternion=rr.Quaternion(xyzw=[0.0, 0.0, 0.0, 1.0])))
    recording.flush()
    recording.disconnect()
    return path


def _local(tmp_path: Path, segment: str = "") -> CatalogInputConfig:
    base: Path = _recording(tmp_path / "base.rrd", "/world/rig_00")
    poses: Path = _recording(tmp_path / "slam.rrd", "/world/runs/slam_rs/rig", [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    return CatalogInputConfig(dataset="insta360", segment=segment, rrd=base, layers={"slam_rs": poses}, output_root=tmp_path / "inputs")


@pytest.mark.integration
def test_a_local_base_and_layer_serve_the_segment_the_base_names(tmp_path: Path) -> None:
    """Needs a catalog server (an in-process one, on an OS port): the trajectory comes from the layer."""
    from rerun.catalog import CatalogClient

    config: CatalogInputConfig = _local(tmp_path)
    with serve_catalog_input(config) as served:
        assert served.segment == "seg"
        assert served.catalog_url != config.catalog_url
        dataset = CatalogClient(served.catalog_url).get_dataset(name="insta360")
        trajectory = read_catalog_trajectory(dataset, served.segment, "/world/runs/slam_rs/rig", "video_time")
        first_dir: Path = served.input_dir
    np.testing.assert_allclose(trajectory.translations[:, 0], [1.0, 2.0])
    with serve_catalog_input(config) as again:
        assert again.input_dir == first_dir  # the private server's port is not part of the snapshot's name


@pytest.mark.integration
def test_a_segment_that_is_not_the_base_s_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="other"), serve_catalog_input(_local(tmp_path, segment="other")):
        pass


def test_a_remote_input_keeps_its_snapshot_name_and_a_local_one_is_named_by_its_files(tmp_path: Path) -> None:
    remote = CatalogInputConfig(dataset="insta360", segment="seg", output_root=tmp_path)
    assert "rrd" not in remote.spec() and "layers" not in remote.spec()
    local = CatalogInputConfig(dataset="insta360", rrd=tmp_path / "base.rrd", layers={"slam_rs": tmp_path / "a.rrd"}, output_root=tmp_path)
    other = dataclasses.replace(local, layers={"slam_rs": tmp_path / "b.rrd"})
    assert "catalog_url" not in local.spec()
    assert local.spec() != other.spec()


@pytest.mark.parametrize(
    ("changes", "message"),
    [({}, "segment"), ({"layers": {"slam_rs": Path("a.rrd")}, "segment": "seg"}, "rrd")],
)
def test_an_input_without_a_segment_or_with_layers_but_no_base_is_refused(changes: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CatalogInputConfig(dataset="insta360", **changes)  # pyrefly: ignore[bad-argument-type]


def test_the_cli_takes_a_base_rrd_and_named_layers() -> None:
    command = tyro.cli(
        Command,
        args=["catalog", "--source.dataset", "insta360", "--source.rrd", "base.rrd", "--source.layers", "cube", "c.rrd", "slam_rs", "s.rrd"],
    )
    assert isinstance(command, CatalogCommand)
    assert command.source.rrd == Path("base.rrd")
    assert command.source.layers == {"cube": Path("c.rrd"), "slam_rs": Path("s.rrd")}


@pytest.mark.integration
def test_recording_without_imu_keeps_visual_options(tmp_path: Path, synthetic_rig) -> None:
    from conftest import colmap_model_bytes  # pyrefly: ignore[missing-import]

    from colsfm.frame_manifest import FRAME_SOURCE_FILE, FrameSourceManifest, write_manifest
    from colsfm.reconstruction import build_reconstruction
    from colsfm.run_config import PipelineOptions, resolve_imu
    from colsfm.stages import run_vi_ba_stage

    baseline = PipelineOptions(input_dir=tmp_path, output_dir=tmp_path / "out")
    with serve_catalog_input(_local(tmp_path)) as c:
        write_manifest(tmp_path / FRAME_SOURCE_FILE, FrameSourceManifest(c.catalog_url, c.dataset, c.segment, c.timeline, []))
        meta = synthetic_rig.frames_meta
        model = build_reconstruction(meta)
        before = colmap_model_bytes(tmp_path, "main", model.reconstruction)
        track = resolve_imu(baseline)
        report = run_vi_ba_stage(baseline, model, meta, track, depth_threshold=300.0)
        after = colmap_model_bytes(tmp_path, "candidate", model.reconstruction)
        assert before == after
        assert track is None and report is None


@pytest.mark.integration
def test_unsynchronised_imu_on_logged_clock(tmp_path: Path) -> None:
    import rerun as rr
    from rerun.catalog import CatalogClient

    from colsfm.catalog import probe_catalog_imu, read_imu_tables
    from colsfm.imu import IMU, ImuTrack, imu_from_tables

    base = tmp_path / "base.rrd"
    recording = rr.RecordingStream("colsfm-test", recording_id="seg")
    recording.save(base)
    recording.log(IMU, rr.Transform3D(translation=[0, 0, 0]), rr.AnyValues(applied_time_shift_ns=1000), static=True)
    for t in range(7):
        recording.set_time("video_time", duration=np.timedelta64(t * 1000000, "ns"))
        recording.log(IMU + ("/accel" if t % 2 == 0 else "/gyro"), rr.Scalars([float(t), 0.0, 1.0]))
    recording.flush()
    recording.disconnect()
    with serve_catalog_input(CatalogInputConfig(dataset="test", rrd=base)) as src:
        dataset = CatalogClient(src.catalog_url).get_dataset(name=src.dataset)
        track = probe_catalog_imu(dataset, src.segment, require_full_metadata=False)
        samples, statics = read_imu_tables(dataset, src.segment)
        from_tables = imu_from_tables(samples, statics, require_full_metadata=False)
        assert isinstance(track, ImuTrack)
        assert isinstance(from_tables, ImuTrack)
        assert "applied_ns=1000" in track.description
        np.testing.assert_array_equal(track.t_ns, [1000000, 3000000, 5000000])
        np.testing.assert_allclose(track.accel[:, 0], [1.0, 3.0, 5.0])
        np.testing.assert_array_equal(track.rig_T_imu.matrix(), np.eye(3, 4))
        np.testing.assert_array_equal(from_tables.t_ns, track.t_ns)
