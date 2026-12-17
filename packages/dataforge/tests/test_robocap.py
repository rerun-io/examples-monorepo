"""RoboCap discovery and IMU parsing against synthetic fixtures (no corpus needed)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import rerun.blueprint as rrb
from conftest import content_rules
from jaxtyping import Float64, Int64
from numpy import ndarray

pytest.importorskip("rerun.catalog", reason="catalog metadata tests need the Rerun catalog dependencies")

from rerun.catalog import CatalogClient, DatasetEntry  # noqa: E402
from robocap_factory import CAP_B_SLAM_SHIFTS_S, write_factory
from simplecv.imu_calibration import ImuCalibration  # noqa: E402

from dataforge import blueprints, schema  # noqa: E402
from dataforge.datasets.robocap import (  # noqa: E402
    ACCEL_SCALE,
    CAMERA_TO_IMU_OFFSET_NS,
    CAPS,
    FACTORY_TIME_SHIFT_SOURCE,
    GYRO_SCALE,
    LEGACY_TIME_SHIFT_SOURCE,
    LIVE_APPLICATION_ID,
    TIME_SHIFT_CAMERAS,
    FactoryCalibration,
    RobocapConfig,
    RobocapDataset,
    RobocapLayout,
    RobocapSource,
    build_blueprint,
    build_layout,
    build_table_blueprint,
    read_imu_database,
    write_layouts,
)
from dataforge.identity import SequenceIdentity  # noqa: E402
from dataforge.logging_toolkit import ImuChannel  # noqa: E402
from dataforge.robocap_kalibr import CAMERA_DISPLAY_ORDER  # noqa: E402
from dataforge.writing import blueprint_views

DEVICE: str = "f408193e6447b3b0"
"""Device id used by every fake session directory in these tests."""
CAM_NAMES: tuple[str, ...] = ("right-eye", "left-front", "left-eye", "right", "left", "right-front")
"""Video filename suffixes in device order (dev0..dev5)."""


def make_segment(session_dir: Path, session: int, segment: int) -> None:
    """Create the six empty MP4s and three empty IMU dbs of one fake segment."""
    session_dir.mkdir(parents=True, exist_ok=True)
    for device_index, cam_name in enumerate(CAM_NAMES):
        (session_dir / f"video_dev{device_index}_session{session}_segment{segment}_{cam_name}.mp4").touch()
    for imu_index in range(3):
        (session_dir / f"IMUWriter_dev{imu_index}_session{session}_segment{segment}.db").touch()


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    """A fake RoboCap root: two video sessions, one empty session, and one ``-old`` decoy."""
    (tmp_path / f"0factory-calibration-{DEVICE}").mkdir()
    make_segment(tmp_path / f"{DEVICE}_session_1", session=1, segment=1)
    make_segment(tmp_path / f"{DEVICE}_session_1", session=1, segment=2)
    make_segment(tmp_path / f"{DEVICE}_session_10", session=10, segment=1)
    (tmp_path / f"{DEVICE}_session_20").mkdir()
    make_segment(tmp_path / f"{DEVICE}_session_10-old", session=10, segment=9)
    return tmp_path


def test_discover_pairs_every_session_with_its_segments_and_skips_old_dirs(corpus: Path) -> None:
    dataset: RobocapDataset = RobocapDataset(RobocapConfig(root=corpus))
    discovered: list[tuple[SequenceIdentity, RobocapSource]] = dataset.discover()
    assert [identity.sequence_key for identity, _ in discovered] == [
        f"{DEVICE}/s00000001",
        f"{DEVICE}/s00000010",
    ]
    assert discovered[0][0].recording_id == f"robocap__{DEVICE}__s00000001"
    # The session is the sequence unit; its file-roll segments merge at convert.
    assert discovered[0][1] == RobocapSource(session_dir=corpus / f"{DEVICE}_session_1", device=DEVICE, session=1, segments=(1, 2))
    assert discovered[1][1].segments == (1,)
    # sequences() is derived from discover(), so the two can never disagree.
    assert dataset.sequences() == [identity for identity, _ in discovered]


def test_download_verifies_local_corpus_and_reports_video_less_sessions(corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    RobocapConfig(root=corpus).setup().download()
    output: str = capsys.readouterr().out
    assert "3 session dirs, 2 with videos" in output
    assert f"warning: session directories contain no videos: {DEVICE}_session_20" in output
    empty_root: Path = tmp_path / "empty"
    empty_root.mkdir()
    with pytest.raises(FileNotFoundError, match="missing"):
        RobocapConfig(root=empty_root).setup().download()


def test_blueprints_serialize_with_canonical_camera_order(tmp_path: Path) -> None:
    camera_names: list[str] = list(CAMERA_DISPLAY_ORDER)
    segment_blueprint: rrb.Blueprint = build_blueprint(camera_names)
    table_blueprint: rrb.Blueprint = build_table_blueprint(camera_names)
    segment_path: Path = tmp_path / "robocap.rbl"
    table_path: Path = tmp_path / "robocap-table.rbl"

    segment_blueprint.save("robocap", str(segment_path))
    table_blueprint.save("robocap", str(table_path))

    assert segment_path.stat().st_size > 0
    assert table_path.stat().st_size > 0
    assert schema.trail_path("basalt") == "/world/runs/basalt/trail"



def test_the_layout_plots_gyro_accel_and_the_magnetometer() -> None:
    """The live recorder sends the same layout, so its magnetometer field gets the third sensor pane (exoego:v2 §9)."""
    plots: dict[str, rrb.View] = {str(view.name): view for view in blueprint_views(build_blueprint(list(CAMERA_DISPLAY_ORDER))) if view.class_identifier == "TimeSeries"}

    assert list(plots) == ["Gyroscope", "Accelerometer", "Magnetometer"]
    assert plots["Magnetometer"].origin == schema.mag_path(0, 0)
    assert content_rules(plots["Magnetometer"]) == [schema.field_path(0, 0)]


@pytest.mark.parametrize("layout", list(RobocapLayout))
def test_every_layout_shows_the_same_cameras_and_plots(layout: RobocapLayout) -> None:
    """Each screen shape rearranges the default's camera panes and sensor plots; none drops or adds one."""
    full: list[rrb.View] = blueprint_views(build_blueprint(list(CAMERA_DISPLAY_ORDER)))
    views: list[rrb.View] = blueprint_views(build_layout(list(CAMERA_DISPLAY_ORDER), layout))

    def origins(views: list[rrb.View], kind: str) -> list[str]:
        return sorted(str(view.origin) for view in views if view.class_identifier == kind)

    assert origins(views, "2D") == origins(full, "2D")
    assert origins(views, "TimeSeries") == origins(full, "TimeSeries")


def test_desktop_and_tablet_landscape_are_the_stream_default() -> None:
    """The live stream carries ``build_blueprint``: a plain viewer on a laptop already shows the desktop layout."""
    default: list[str] = [str(view.name) for view in blueprint_views(build_blueprint(list(CAMERA_DISPLAY_ORDER)))]
    for layout in (RobocapLayout.DESKTOP, RobocapLayout.TABLET_LANDSCAPE):
        assert [str(view.name) for view in blueprint_views(build_layout(list(CAMERA_DISPLAY_ORDER), layout))] == default


@pytest.mark.parametrize("layout", [RobocapLayout.TABLET_PORTRAIT, RobocapLayout.PHONE_PORTRAIT, RobocapLayout.PHONE_LANDSCAPE])
def test_small_and_tall_layouts_drop_the_overview_and_the_frustum_videos(layout: RobocapLayout) -> None:
    """One chase 3D view (Now) without the frustum videos: only the shown camera panes decode video."""
    views: list[rrb.View] = blueprint_views(build_layout(list(CAMERA_DISPLAY_ORDER), layout))
    assert [view.name for view in views if view.class_identifier == "3D"] == ["Now"]
    now: rrb.View = next(view for view in views if view.class_identifier == "3D")
    assert all(f"- {schema.video_path(0, cam)}" in content_rules(now) for cam in range(len(CAMERA_DISPLAY_ORDER)))


def test_tablet_portrait_stacks_now_over_the_camera_grid_over_the_plots() -> None:
    root = build_layout(list(CAMERA_DISPLAY_ORDER), RobocapLayout.TABLET_PORTRAIT).root_container
    assert isinstance(root, rrb.Vertical)
    now, grid, plots = root.contents
    assert isinstance(now, rrb.Spatial3DView) and isinstance(grid, rrb.Grid) and isinstance(plots, rrb.Horizontal)
    assert len(list(grid.contents)) == len(CAMERA_DISPLAY_ORDER) and len(list(plots.contents)) == 3


@pytest.mark.parametrize("layout", [RobocapLayout.PHONE_PORTRAIT, RobocapLayout.PHONE_LANDSCAPE])
def test_phone_layouts_show_one_camera_and_tab_the_rest(layout: RobocapLayout) -> None:
    """A phone shows the first camera; the other cameras and the plots are tabs, one visible at a time."""
    root = build_layout(list(CAMERA_DISPLAY_ORDER), layout).root_container
    if layout is RobocapLayout.PHONE_PORTRAIT:
        assert isinstance(root, rrb.Vertical)
        now, camera, tabs = root.contents
    else:
        assert isinstance(root, rrb.Horizontal)
        now, column = root.contents
        assert isinstance(column, rrb.Vertical)
        camera, tabs = column.contents
    assert isinstance(now, rrb.Spatial3DView)
    assert isinstance(camera, rrb.Spatial2DView) and camera.origin == schema.pinhole_path(0, 0)
    assert isinstance(tabs, rrb.Tabs) and len(list(tabs.contents)) == len(CAMERA_DISPLAY_ORDER) - 1 + 3


def test_write_layouts_writes_every_layout_under_the_live_recorders_application_id(tmp_path: Path) -> None:
    """A blueprint applies only to recordings of its application: the live recorder streams as ``robocap``."""
    from rerun.chunk import RrdReader

    written: list[Path] = write_layouts(tmp_path / "layouts")
    assert [path.name for path in written] == [f"robocap-{layout}.rbl" for layout in RobocapLayout]
    for path, layout in zip(written, RobocapLayout, strict=True):
        reader: RrdReader = RrdReader(path)
        assert [store.application_id for store in reader.blueprints()] == [LIVE_APPLICATION_ID] and reader.recordings() == []
        names: list[str] = []
        for chunk in reader.stream(store=reader.blueprints()[0]).to_chunks():
            batch = chunk.to_record_batch()
            if "ViewBlueprint:display_name" in batch.schema.names:
                names.append(batch.column("ViewBlueprint:display_name").to_pylist()[0][0])
        assert sorted(names) == sorted(str(view.name) for view in blueprint_views(build_layout(list(CAMERA_DISPLAY_ORDER), layout)))


@pytest.mark.parametrize("source", ["slam_rs", "slam_rs_vio"])
def test_every_robocap_run_gets_the_shared_overview_and_now_treatment(source: str) -> None:
    """Both slam-rs runs: the Overview draws the path thin and dim with a 10 s trail, Now drops the path and keeps 5 s."""
    views: list[rrb.View] = blueprint_views(build_blueprint(list(CAMERA_DISPLAY_ORDER)))

    overview: rrb.View = next(view for view in views if view.name == "Overview")
    dimmed: object = overview.visualizer_overrides[schema.trajectory_path(source)]
    assert isinstance(dimmed, rr.LineStrips3D) and dimmed.radii is not None
    assert dimmed.radii.as_arrow_array().to_pylist() == [-blueprints.DIM_TRAJECTORY_RADIUS_UI_POINTS]
    assert overview.visualizer_overrides[schema.trail_path(source)] == blueprints.trail_style(blueprints.TRAIL_WINDOW_S)

    now: rrb.View = next(view for view in views if view.name == "Now")
    assert f"- {schema.trajectory_path(source)}/**" in content_rules(now)
    assert now.visualizer_overrides[schema.trail_path(source)] == blueprints.trail_style(blueprints.NOW_TRAIL_S)


def write_imu_db(db_path: Path) -> None:
    """Write a two-sample synthetic IMU db in the RoboCap writer's schema."""
    with sqlite3.connect(db_path) as database:
        for table in ("gyro_data", "acc_data"):
            database.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, imuid_ INTEGER, x INTEGER, y INTEGER, z INTEGER, timestamp INTEGER)")
        database.execute("INSERT INTO gyro_data VALUES (1, 0, 10, -20, 30, 1000000000)")
        database.execute("INSERT INTO gyro_data VALUES (2, 0, 11, -21, 31, 1002000000)")
        database.execute("INSERT INTO acc_data VALUES (1, 0, 100, 200, -300, 1001000000)")


def test_imu_parsing_scales_values_and_shifts_onto_camera_clock(tmp_path: Path) -> None:
    db_path: Path = tmp_path / "IMUWriter_dev0_session1_segment1.db"
    write_imu_db(db_path)
    offset_ns: int = 1_217_000
    channels: tuple[ImuChannel, ImuChannel] | None = read_imu_database(db_path, offset_ns)
    assert channels is not None
    gyro: ImuChannel = channels[0]
    accel: ImuChannel = channels[1]

    expected_gyro_times: Int64[ndarray, "2"] = np.array([1000000000, 1002000000], dtype=np.int64) - offset_ns
    np.testing.assert_array_equal(gyro.times_ns, expected_gyro_times)
    expected_gyro_xyz: Float64[ndarray, "2 3"] = np.array([[10.0, -20.0, 30.0], [11.0, -21.0, 31.0]]) * GYRO_SCALE
    np.testing.assert_allclose(gyro.values_xyz, expected_gyro_xyz)

    np.testing.assert_array_equal(accel.times_ns, np.array([1001000000 - offset_ns], dtype=np.int64))
    np.testing.assert_allclose(accel.values_xyz, np.array([[100.0, 200.0, -300.0]]) * ACCEL_SCALE)


def test_malformed_imu_db_is_skipped_not_fatal(tmp_path: Path) -> None:
    db_path: Path = tmp_path / "IMUWriter_dev2_session1_segment1.db"
    db_path.write_bytes(b"SQLite format 3\x00 this is not a database")
    assert read_imu_database(db_path, CAMERA_TO_IMU_OFFSET_NS) is None


def test_imu_time_shift_is_the_mean_factory_shift_of_the_slam_cameras(tmp_path: Path) -> None:
    write_factory(tmp_path, DEVICE)
    factory: FactoryCalibration = RobocapDataset(RobocapConfig(root=tmp_path)).factory_calibration(DEVICE)
    assert TIME_SHIFT_CAMERAS == ("left_front", "right_front", "left", "right")
    # The eye pair (2 ms) is not a SLAM camera and does not count.
    assert factory.time_shifts_ns == {"left_front": 866_129, "right_front": 976_658, "left": 1_591_904, "right": 1_449_320}
    assert factory.mean_time_shift_ns == round(sum(CAP_B_SLAM_SHIFTS_S) / 4 * 1e9) == 1_221_003
    assert factory.time_shift_spread_ns == 725_775
    assert factory.cap == CAPS[DEVICE]
    assert set(factory.fisheye62()) == {"left_front", "right_front", "left_eye", "right_eye", "left", "right"}


def test_a_slam_camera_without_a_factory_time_shift_is_an_error(tmp_path: Path) -> None:
    write_factory(tmp_path, DEVICE, (0.012, 0.013, None, 0.016))
    dataset: RobocapDataset = RobocapDataset(RobocapConfig(root=tmp_path))
    with pytest.raises(ValueError, match=f"Cap A \\({DEVICE}\\): no factory timeshift_cam_imu for left in"):
        dataset.factory_calibration(DEVICE)


def test_a_non_finite_factory_time_shift_is_an_error(tmp_path: Path) -> None:
    write_factory(tmp_path, DEVICE, (0.012, float("nan"), 0.019, 0.016))
    dataset: RobocapDataset = RobocapDataset(RobocapConfig(root=tmp_path))
    with pytest.raises(ValueError, match="front-camchain-imucam.yaml#cam1: timeshift_cam_imu must be finite"):
        dataset.factory_calibration(DEVICE)


def test_an_unknown_serial_is_refused_with_a_message_to_register_it(tmp_path: Path) -> None:
    serial: str = "0123456789abcdef"
    write_factory(tmp_path, serial)
    dataset: RobocapDataset = RobocapDataset(RobocapConfig(root=tmp_path))
    with pytest.raises(ValueError, match=f"unknown RoboCap serial {serial}.*add it to CAPS"):
        dataset.factory_calibration(serial)


def test_a_known_cap_without_its_calibration_folder_is_an_error(tmp_path: Path) -> None:
    dataset: RobocapDataset = RobocapDataset(RobocapConfig(root=tmp_path))
    with pytest.raises(FileNotFoundError, match=f"Cap A \\({DEVICE}\\).*{tmp_path / CAPS[DEVICE].calibration_dir}"):
        dataset.factory_calibration(DEVICE)


def test_the_registry_names_both_calibrated_caps() -> None:
    assert {serial: cap.name for serial, cap in CAPS.items()} == {"f408193e6447b3b0": "Cap A", "fe6fede545c972fa": "Cap B"}
    assert all(cap.calibration_dir == f"0factory-calibration-{serial}" for serial, cap in CAPS.items())


@pytest.mark.integration
@pytest.mark.parametrize(
    ("serial", "shifts_ns", "mean_ns", "spread_ns"),
    [
        ("f408193e6447b3b0", {"left_front": 12_219_303, "right_front": 13_052_872, "left": 18_961_111, "right": 16_751_992}, 15_246_320, 6_741_808),
        ("fe6fede545c972fa", {"left_front": 866_129, "right_front": 976_658, "left": 1_591_904, "right": 1_449_320}, 1_221_003, 725_775),
    ],
)
def test_factory_time_shifts_of_both_caps(serial: str, shifts_ns: dict[str, int], mean_ns: int, spread_ns: int) -> None:
    dataset: RobocapDataset = RobocapDataset(RobocapConfig())
    if not (dataset.config.root / CAPS[serial].calibration_dir).is_dir():
        pytest.skip(f"factory calibration {CAPS[serial].calibration_dir} not under {dataset.config.root}")
    factory: FactoryCalibration = dataset.factory_calibration(serial)
    assert factory.time_shifts_ns == shifts_ns
    assert factory.mean_time_shift_ns == mean_ns
    assert factory.time_shift_spread_ns == spread_ns


def read_metadata(dataset: RobocapDataset, path: Path, applied_shift_ns: int, time_shift_source: str) -> pa.Table:
    """Log one device's sensor metadata (left camera at ``cam_02``) to ``path`` and read it back as a catalog table."""
    with rr.RecordingStream("metadata", recording_id="test") as recording:
        recording.save(path)
        dataset.log_sensor_metadata(
            recording, dataset.factory_calibration(DEVICE), {"left": schema.cam_path(0, 2)}, applied_shift_ns=applied_shift_ns, time_shift_source=time_shift_source
        )
    with rr.server.Server(datasets={"test": [path]}) as server:
        client: CatalogClient = server.client()
        entry: DatasetEntry = client.get_dataset("test")
        return entry.reader(index=None).to_arrow_table()


@pytest.mark.integration
def test_factory_metadata_states_the_cap_the_applied_mean_shift_and_the_per_camera_spread(tmp_path: Path) -> None:
    write_factory(tmp_path, DEVICE)
    dataset: RobocapDataset = RobocapDataset(RobocapConfig(root=tmp_path))
    table: pa.Table = read_metadata(dataset, tmp_path / "metadata.rrd", 1_221_003, FACTORY_TIME_SHIFT_SOURCE)
    imu: ImuCalibration = ImuCalibration.from_catalog(table, "/world/rig_00/imu_00")
    assert imu.gyro_noise_density == 0.0007
    assert imu.rate_hz == 200.0
    assert imu.source == f"0factory-calibration-{DEVICE}/imus_intrinsic/imu_mid_0.yaml"
    assert table["/world/rig_00/imu_00:simplecv.ImuTimeShift:applied_ns"].to_pylist() == [[-1_221_003]]
    assert table["/world/rig_00/imu_00:simplecv.ImuTimeShift:spread_ns"].to_pylist() == [[725_775]]
    assert table["/world/rig_00/imu_00:simplecv.ImuTimeShift:source"].to_pylist() == [[FACTORY_TIME_SHIFT_SOURCE]]
    assert table["/world/rig_00/cam_02:simplecv.CameraImuTimeOffset:offset_ns"].to_pylist() == [[1_591_904]]
    assert table["/world/rig_00/cam_02:simplecv.CameraImuTimeOffset:reference"].to_pylist() == [["/world/rig_00/imu_00"]]
    assert table["/world/rig_00:cap_name"].to_pylist() == [["Cap A"]]
    assert table["/world/rig_00:cap_serial"].to_pylist() == [[DEVICE]]
    assert table["/world/rig_00:calibration_source"].to_pylist() == [[f"0factory-calibration-{DEVICE}"]]
    assert table["/world/rig_00:calibration_date"].to_pylist() == [["2026-03-02"]]


@pytest.mark.integration
def test_backfill_metadata_states_the_legacy_shift_old_recordings_carry(tmp_path: Path) -> None:
    write_factory(tmp_path, DEVICE)
    dataset: RobocapDataset = RobocapDataset(RobocapConfig(root=tmp_path))
    table: pa.Table = read_metadata(dataset, tmp_path / "metadata.rrd", CAMERA_TO_IMU_OFFSET_NS, LEGACY_TIME_SHIFT_SOURCE)
    assert table["/world/rig_00/imu_00:simplecv.ImuTimeShift:applied_ns"].to_pylist() == [[-14_902_432]]
    assert table["/world/rig_00/imu_00:simplecv.ImuTimeShift:source"].to_pylist() == [[LEGACY_TIME_SHIFT_SOURCE]]
    assert table["/world/rig_00:cap_name"].to_pylist() == [["Cap A"]]


@pytest.fixture
def one_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[RobocapDataset, SequenceIdentity, RobocapSource]:
    """A raw root with Cap A's factory calibration and one session of one tiny H.264 camera stream, converting into ``out``."""
    import subprocess

    from dataforge.video_encoding import resolve_ffmpeg

    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    root: Path = tmp_path / "raw"
    write_factory(root, DEVICE)
    session_dir: Path = root / f"{DEVICE}_session_1"
    session_dir.mkdir()
    video: Path = session_dir / "video_dev1_session1_segment1_left-front.mp4"
    subprocess.run(
        [str(resolve_ffmpeg()), "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=30", "-frames:v", "3", "-c:v", "libx264", "-bf", "0",
         "-pix_fmt", "yuv420p", "-metadata", "comment=1000000", str(video)],
        check=True,
    )
    dataset: RobocapDataset = RobocapDataset(RobocapConfig(root=root))
    ((identity, source),) = dataset.discover()
    return dataset, identity, source


def test_convert_writes_the_imu_metadata_into_its_own_sensor_metadata_layer(one_session: tuple[RobocapDataset, SequenceIdentity, RobocapSource]) -> None:
    """The base carries the samples; the noise model, the applied shift and the cap facts are in the sensor_metadata layer."""
    import rerun.chunk as rrc
    from conftest import read_back, static_values  # pyrefly: ignore[missing-import]

    from dataforge import paths

    dataset, identity, source = one_session
    base: rrc.ChunkStore = read_back(dataset.convert(identity, source, force=False))
    metadata: rrc.ChunkStore = read_back(dataset.targets(identity)[paths.SENSOR_METADATA_LAYER])

    assert "applied_ns" not in static_values(base, schema.imu_path(0, 0))
    assert "cap_serial" not in static_values(base, schema.rig_path(0))
    imu: dict[str, object] = static_values(metadata, schema.imu_path(0, 0))
    assert imu["applied_ns"] == -1_221_003  # simplecv.ImuTimeShift: minus Cap B's mean SLAM-camera shift
    assert imu["gyro_noise_density"] == 0.0007  # simplecv.ImuCalibration
    assert static_values(metadata, schema.rig_path(0))["cap_serial"] == DEVICE


def test_a_failed_forced_reconversion_keeps_the_published_metadata(
    one_session: tuple[RobocapDataset, SequenceIdentity, RobocapSource], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The metadata describes the base beside it, so it is published only once that base is written."""
    from dataforge import paths

    dataset, identity, source = one_session
    dataset.convert(identity, source, force=False)
    metadata: Path = dataset.targets(identity)[paths.SENSOR_METADATA_LAYER]
    published: bytes = metadata.read_bytes()

    def fail(*_: object) -> None:
        raise RuntimeError("IMU database unreadable")

    monkeypatch.setattr(dataset, "_log_imu", fail)
    with pytest.raises(RuntimeError, match="unreadable"):
        dataset.convert(identity, source, force=True)
    assert metadata.read_bytes() == published


def test_a_base_without_metadata_is_left_for_an_explicit_reconversion(
    one_session: tuple[RobocapDataset, SequenceIdentity, RobocapSource], capsys: pytest.CaptureFixture[str]
) -> None:
    """A base of unknown provenance gets no metadata invented for it: its shift may be the legacy one."""
    from dataforge import paths

    dataset, identity, source = one_session
    base: Path = dataset.convert(identity, source, force=False)
    metadata: Path = dataset.targets(identity)[paths.SENSOR_METADATA_LAYER]
    metadata.unlink()
    assert dataset.convert(identity, source, force=False) == base
    assert not metadata.exists()
    assert "--force" in capsys.readouterr().out
