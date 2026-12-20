"""The slam-rs result layer writes its runs under /world/runs on camera time, and animates the base rig only without a gt layer."""

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pyarrow as pa
import pytest
import rerun.chunk as rrc
from dataforge import schema
from fixture_types import Rows, RowsReader
from rerun.catalog import DatasetEntry
from simplecv.catalog_layers import atomic_recording
from simplecv.rerun_walk_path import TRAIL, TRAJECTORY

from slam_rs import catalog_layer
from slam_rs.apis import catalog_layer as catalog_layer_api
from slam_rs.catalog_feed import CatalogSegment
from slam_rs.catalog_layer import write_layer
from slam_rs.follow_frame import follow_entity
from slam_rs.gba_log import GBA_RIG_ENTITY
from slam_rs.tracking import DroppedFrameset, DropReason, SegmentRun
from slam_rs.trajectory import Trajectory, empty_trajectory


@pytest.fixture
def run() -> SegmentRun:
    """Two finite poses on an absolute inertial clock."""
    return SegmentRun(
        estimate=Trajectory(
            t_ns=np.array([8_014_902_432, 9_014_902_432], dtype=np.int64),
            position_m=np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]),
            quaternion_wxyz=np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        ),
        framesets=2, lost=0, wall_s=0.1, ground_truth=empty_trajectory(), median_tracker_ms=10.0, config_sha256="test-config", calibration_sha256="test-calibration",
    )


@pytest.mark.parametrize("run_root", ["/world/runs/slam_rs", "/world/runs/slam_rs_vio"])
def test_layer_writes_both_runs_on_camera_time(tmp_path: Path, read_rows: RowsReader, run: SegmentRun, run_root: str) -> None:
    """Absolute inertial poses return to camera time under the final and the raw VIO run; with the back end off (no ``final``) they are equal."""
    path: Path = tmp_path / "result.rrd"
    write_layer(path, "session", run, clock_offset_ns=7_014_902_432, profile="fast", backend="cpu")
    rows: Rows = read_rows(path)
    assert [row.t_ns for row in rows[f"{run_root}/rig"]] == [1_000_000_000, 2_000_000_000]
    np.testing.assert_allclose(rows[f"{run_root}/rig"][-1].values["Transform3D:translation"], [[1, 2, 3]])
    np.testing.assert_allclose(rows[f"{run_root}/rig"][-1].values["Transform3D:quaternion"], [[0, 0, 0, 1]])
    assert [row.t_ns for row in rows[f"{run_root}/trail"]] == [1_000_000_000, 2_000_000_000], "a trail row per pose"


def test_the_final_run_is_the_re_anchored_trajectory_and_the_raw_run_the_vio(tmp_path: Path, read_rows: RowsReader, run: SegmentRun) -> None:
    """``slam_rs`` holds :attr:`SegmentRun.final`, ``slam_rs_vio`` the raw estimate; a base rig without ``gt`` follows the final run."""
    final: Trajectory = replace(run.estimate, position_m=run.estimate.position_m + np.array([0.0, 0.0, 0.5]))
    path: Path = tmp_path / "result.rrd"
    write_layer(path, "session", replace(run, final=final), clock_offset_ns=0, profile="fast", backend="cpu", animate_base_rig=True)
    rows: Rows = read_rows(path)
    np.testing.assert_allclose(rows["/world/runs/slam_rs/rig"][-1].values["Transform3D:translation"], [[1, 2, 3.5]])
    np.testing.assert_allclose(rows["/world/runs/slam_rs_vio/rig"][-1].values["Transform3D:translation"], [[1, 2, 3]])
    assert rows["/world/rig_00"] == rows["/world/runs/slam_rs/rig"]
    with pytest.raises(ValueError, match="timestamps"):
        write_layer(tmp_path / "bad.rrd", "session", replace(run, final=replace(final, t_ns=final.t_ns + 1)), clock_offset_ns=0, profile="fast", backend="cpu")


def test_the_gba_keyframe_poses_go_into_the_layer_on_video_time(tmp_path: Path, read_rows: RowsReader, run: SegmentRun) -> None:
    """What the replay's ``_gba_keyframes.csv`` held (t_ns, position, quaternion) is a Transform3D under the run's ``gba``."""
    keyframes: Trajectory = Trajectory(
        t_ns=run.estimate.t_ns[1:].copy(), position_m=np.array([[1.0, 2.0, 2.5]]), quaternion_wxyz=np.array([[0.0, 1.0, 0.0, 0.0]]),
    )
    path: Path = tmp_path / "gba.rrd"
    write_layer(path, "session", replace(run, gba_keyframes=keyframes), clock_offset_ns=7_014_902_432, profile="fast", backend="cpu")
    rows: Rows = read_rows(path)
    assert [row.t_ns for row in rows[GBA_RIG_ENTITY]] == [2_000_000_000]
    np.testing.assert_allclose(rows[GBA_RIG_ENTITY][0].values["Transform3D:translation"], [[1, 2, 2.5]])
    np.testing.assert_allclose(rows[GBA_RIG_ENTITY][0].values["Transform3D:quaternion"], [[1, 0, 0, 0]])
    write_layer(tmp_path / "plain.rrd", "session", run, clock_offset_ns=0, profile="fast", backend="cpu")
    assert GBA_RIG_ENTITY not in read_rows(tmp_path / "plain.rrd")


def test_a_one_pose_run_still_reaches_the_layer(tmp_path: Path, read_rows: RowsReader, run: SegmentRun) -> None:
    """A short probe that ends just after initialization has one pose; its CSV kept it, so the layer keeps it and the clock offset."""
    last: Trajectory = Trajectory(t_ns=run.estimate.t_ns[1:].copy(), position_m=run.estimate.position_m[1:].copy(), quaternion_wxyz=run.estimate.quaternion_wxyz[1:].copy())
    one: SegmentRun = replace(run, estimate=last, framesets=1)
    path: Path = tmp_path / "one.rrd"
    with atomic_recording(path, application_id="dataforge", recording_id="session", send_properties=False) as rec:
        catalog_layer.log_layer(rec, one, clock_offset_ns=7_014_902_432, profile="fast", backend="cpu", strict=False)
    rows: Rows = read_rows(path)
    for root in ("/world/runs/slam_rs", "/world/runs/slam_rs_vio"):
        assert [row.t_ns for row in rows[f"{root}/rig"]] == [2_000_000_000]
    offsets: list[object] = [
        batch.column("export_to_video_time_offset_ns").to_pylist() for chunk in rrc.RrdReader(path).stream().filter(content="/world/runs/slam_rs").to_chunks()
        if "export_to_video_time_offset_ns" in (batch := chunk.to_record_batch()).schema.names
    ]
    assert offsets == [[[7_014_902_432]]]


def test_layer_leaves_the_base_rig_and_its_sensors_to_the_dataset(tmp_path: Path, run: SegmentRun) -> None:
    """The ground-truth layer owns ``/world/rig_00``: the result writes only under its two runs, no camera or IMU static."""
    path: Path = tmp_path / "result.rrd"
    write_layer(path, "session", run, clock_offset_ns=0, profile="fast", backend="cpu")
    entities: set[str] = {chunk.entity_path for chunk in rrc.RrdReader(path).stream().collect().stream()}
    parts: tuple[str, ...] = ("rig", "trajectory", "trail", "endpoints/start", "endpoints/start_ring", "endpoints/end", "follow")
    assert entities == {"/", "/world/runs/slam_rs", *(f"/world/runs/{name}/{part}" for name in ("slam_rs", "slam_rs_vio") for part in parts)}


def test_without_ground_truth_the_final_run_also_animates_the_base_rig(tmp_path: Path, read_rows: RowsReader, run: SegmentRun) -> None:
    """A dataset with no ``gt`` layer (RoboCap) has no clash: the final run moves the rig its cameras and Follow view hang from."""
    path: Path = tmp_path / "result.rrd"
    write_layer(path, "session", run, clock_offset_ns=7_014_902_432, profile="fast", backend="cpu", animate_base_rig=True)
    rows: Rows = read_rows(path)
    assert rows["/world/rig_00"] == rows["/world/runs/slam_rs/rig"]


def test_each_run_gets_its_level_follow_frame(tmp_path: Path, read_rows: RowsReader, run: SegmentRun) -> None:
    """``/world/runs/<run>/follow`` rides each run's position and turns about the world's up axis only, towards the walk;
    run-scoped, so it is written with or without the base rig. The final run's frame follows the final poses."""
    final: Trajectory = replace(run.estimate, position_m=run.estimate.position_m + np.array([0.0, 0.0, 0.5]))
    path: Path = tmp_path / "result.rrd"
    write_layer(path, "session", replace(run, final=final), clock_offset_ns=0, profile="fast", backend="cpu")
    rows: Rows = read_rows(path)
    for name, top in (("slam_rs", 3.5), ("slam_rs_vio", 3.0)):
        follow: str = f"/world/runs/{name}/follow"
        assert [row.t_ns for row in rows[follow]] == [row.t_ns for row in rows[f"/world/runs/{name}/rig"]]
        np.testing.assert_allclose(rows[follow][-1].values["Transform3D:translation"], [[1, 2, top]])
        # 1 m along x and 2 m along y in the second between the poses: a heading of atan2(2, 1) = 63.43 deg about z.
        np.testing.assert_allclose(rows[follow][-1].values["Transform3D:quaternion"], [[0.0, 0.0, 0.52573, 0.85065]], atol=1e-5)


def test_the_run_scoped_names_are_the_ones_the_dataforge_layouts_read() -> None:
    """dataforge's layouts root follow views at ``schema.follow_path(source)`` and draw ``trail_path`` / ``trajectory_path``."""
    assert follow_entity("/world/runs/slam_rs") == schema.follow_path(schema.SLAM_RS_SOURCE) == "/world/runs/slam_rs/follow"
    # The replay's core restates the path names (it runs without dataforge): one vocabulary for both writers.
    assert f"/world/runs/slam_rs/{TRAIL}" == schema.trail_path(schema.SLAM_RS_SOURCE)
    assert f"/world/runs/slam_rs_vio/{TRAJECTORY}" == schema.trajectory_path(schema.SLAM_RS_VIO_SOURCE)


class _FakeCalibration:
    """Stands in for the compiled calibration; the tool only passes it on."""

    @staticmethod
    def from_catalog(*_args: object) -> "_FakeCalibration":
        return _FakeCalibration()


class _FakeVioConfig:
    """Stands in for the compiled VIO config."""

    @staticmethod
    def from_json(_text: str) -> "_FakeVioConfig":
        return _FakeVioConfig()


class _FakeVio:
    """A CPU estimator; the run itself comes from the patched ``drive``."""

    gpu: bool = False

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        pass


@pytest.mark.parametrize(("segment_id", "ground_truth_uri", "writes_base_rig"), [
    ("msd-g2__MGO07", "file:///gt/MGO07.rrd", False),
    ("robocap__session", None, True),
])
def test_the_shipped_tool_moves_the_base_rig_only_without_ground_truth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, run: SegmentRun, segment_id: str, ground_truth_uri: str | None, writes_base_rig: bool,
) -> None:
    """``slam-rs-catalog-layer`` decides the clash from the catalog: an MSD segment with a ``gt`` layer keeps
    ``/world/rig_00`` for the ground truth; a RoboCap session (no ``gt``) still has its rig animated by the final run.
    The masks are read from the segment's layers, by the entity name the tool is given."""
    dataset: MagicMock = MagicMock(spec=DatasetEntry)
    expected: str = "robocap" if segment_id.startswith("robocap__") else "dataforge-msd-g2"
    resolved: CatalogSegment = CatalogSegment("rerun+http://catalog", expected, segment_id, dataset, ground_truth_uri)
    requested: list[tuple[CatalogSegment, ...]] = []
    feed: SimpleNamespace = SimpleNamespace(
        export_offset_ns=0, video_time_offset_ns=0, imu=SimpleNamespace(cam_time_offset_ns=0), cameras=(), frame_t_ns=run.estimate.t_ns, camera_positions=(0, 1),
    )
    monkeypatch.setattr(catalog_layer_api, "resolve_catalog_segments", lambda sources: requested.append(tuple(sources)) or (resolved,))
    monkeypatch.setattr(catalog_layer_api, "select_decode_device", lambda _request: "cpu")
    opened: dict[str, object] = {}

    def open_segment(*_args: object, **kwargs: object) -> nullcontext[SimpleNamespace]:
        opened.update(kwargs)
        return nullcontext(feed)

    monkeypatch.setattr(catalog_layer_api, "open_segment", open_segment)
    monkeypatch.setattr(catalog_layer_api, "_core", SimpleNamespace(Calibration=_FakeCalibration, VioConfig=_FakeVioConfig, Vio=_FakeVio))

    def tracked(rec: object, _feed: object, _vio: object, *, animate_base_rig: bool, **_kwargs: object) -> catalog_layer.LayerRun:
        """The driver's stand-in: the layer's poses as ``track_layer`` writes them, with the tool's base-rig decision."""
        catalog_layer.log_layer(rec, run, clock_offset_ns=0, profile="fast", backend="cpu", animate_base_rig=animate_base_rig)  # type: ignore[arg-type]
        return catalog_layer.LayerRun(run=run, stage=None)

    monkeypatch.setattr(catalog_layer_api, "track_layer", tracked)

    catalog_layer_api.main(
        catalog_layer_api.Config(segment=segment_id, output_dir=tmp_path, catalog="rerun+http://catalog", detail="poses", mask_entity="people_mask")
    )
    assert opened["mask_entity"] == "people_mask"
    assert [(source.dataset_name, source.segment_id) for (source,) in requested] == [(expected, segment_id)]

    output: Path = tmp_path / f"{segment_id}.rrd"
    entities: set[str] = {chunk.entity_path for chunk in rrc.RrdReader(output).stream().collect().stream()}
    assert ("/world/rig_00" in entities) is writes_base_rig
    assert {"/world/runs/slam_rs/rig", "/world/runs/slam_rs_vio/rig", "/__properties/run_slam_rs"} <= entities, "the layer carries its run record"
    dataset.register.assert_called_once()
    assert dataset.register.call_args.args == ([output.resolve().as_uri()],)


def test_incomplete_run_does_not_replace_a_previous_result(tmp_path: Path, run: SegmentRun) -> None:
    path: Path = tmp_path / "result.rrd"
    write_layer(path, "session", run, clock_offset_ns=0, profile="fast", backend="cpu")
    previous: bytes = path.read_bytes()
    with pytest.raises(ValueError, match="incomplete"):
        write_layer(path, "session", replace(run, lost=1), clock_offset_ns=0, profile="fast", backend="cpu")
    assert path.read_bytes() == previous


@pytest.mark.parametrize(("stamp", "reason"), [
    (1, DropReason.BEFORE_INITIALIZATION),
    (10_000_000_000, DropReason.IMU_ENDED),
])
def test_explained_boundary_drop_is_written(
    tmp_path: Path, run: SegmentRun, stamp: int,
    reason: DropReason,
) -> None:
    output: Path = tmp_path / "boundary.rrd"
    dropped: DroppedFrameset = DroppedFrameset(stamp, reason)
    write_layer(output, "session", replace(run, framesets=3, lost=1, dropped=(dropped,)), clock_offset_ns=0, profile="fast", backend="cpu")
    drop_batches: list[pa.RecordBatch] = [
        chunk.to_record_batch() for chunk in rrc.RrdReader(output).stream().filter(content="/world/runs/slam_rs/dropped").to_chunks()
    ]
    assert len(drop_batches) == 1
    assert drop_batches[0].column("t_ns").to_pylist() == [[stamp]]
    assert drop_batches[0].column("reasons").to_pylist() == [[reason]]


@pytest.mark.parametrize("masks", [(), ("/world/rig_00/cam_00/pinhole/people_mask", "/world/rig_00/cam_01/pinhole/people_mask")])
def test_the_layer_records_the_masks_its_run_tracked_with(tmp_path: Path, run: SegmentRun, masks: tuple[str, ...]) -> None:
    """A masked run replaces an unmasked one under the same layer name, so the run's metadata says which it was."""
    output: Path = tmp_path / "masks.rrd"
    with atomic_recording(output, application_id="dataforge", recording_id="session", send_properties=False) as rec:
        catalog_layer.log_layer(rec, run, clock_offset_ns=0, profile="fast", backend="cpu", mask_entities=masks)
    batches: list[pa.RecordBatch] = [
        batch for chunk in rrc.RrdReader(output).stream().filter(content="/world/runs/slam_rs").to_chunks()
        if "masked" in (batch := chunk.to_record_batch()).schema.names
    ]
    assert len(batches) == 1
    assert batches[0].column("masked").to_pylist() == [[bool(masks)]]
    listed: list[object] = batches[0].column("mask_entities").to_pylist() if "mask_entities" in batches[0].schema.names else [None]
    assert listed == ([list(masks)] if masks else [None])


def test_explained_interior_gap_still_refuses_the_layer(tmp_path: Path, run: SegmentRun) -> None:
    dropped: DroppedFrameset = DroppedFrameset(8_500_000_000, DropReason.IMU_ENDED)
    with pytest.raises(ValueError, match="incomplete"):
        write_layer(tmp_path / "gap.rrd", "session", replace(run, framesets=3, lost=1, dropped=(dropped,)), clock_offset_ns=0, profile="fast", backend="cpu")


def test_drop_reasons_keep_their_serialized_strings() -> None:
    from dataclasses import dataclass

    from serde import serde
    from serde.json import from_json, to_json

    @serde
    @dataclass(frozen=True, slots=True)
    class Record:
        reason: DropReason
        """Persisted cause of a missing pose."""

    for reason, text in (
        (DropReason.BEFORE_INITIALIZATION, "insufficient stereo support before initialization"),
        (DropReason.IMU_ENDED, "end of stream before IMU coverage"),
    ):
        encoded = to_json(Record(reason))
        assert encoded == '{"reason":"' + text + '"}'
        assert from_json(Record, encoded).reason is reason


class _Resolved(Exception):
    """Raised by the stand-in resolver so ``main`` stops once it knows which dataset to read."""


def test_the_tool_reads_the_named_catalog_dataset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``--dataset`` names the catalog dataset that holds the segment when the catalog names it differently from
    slam.toml (e.g. a ``-small`` copy); the VIO config still follows the segment's prefix."""
    requested: list[CatalogSegment] = []

    def resolve(sources: tuple[CatalogSegment, ...]) -> tuple[CatalogSegment, ...]:
        requested.extend(sources)
        raise _Resolved

    monkeypatch.setattr(catalog_layer_api, "resolve_catalog_segments", resolve)
    segment_id: str = "euroc__MH_01_easy"
    with pytest.raises(_Resolved):
        catalog_layer_api.main(
            catalog_layer_api.Config(segment=segment_id, output_dir=tmp_path, catalog="rerun+http://catalog", dataset="dataforge-euroc-small")
        )
    assert [(source.dataset_name, source.segment_id) for source in requested] == [("dataforge-euroc-small", segment_id)]


def test_the_tools_share_one_feed_choice() -> None:
    """replay and catalog-layer read a dataset alike: slam.toml's section where one exists, ``--cameras`` over it."""
    from slam_rs.catalog_feed import FeedOptions
    from slam_rs.config import load_slam_config

    settings = load_slam_config()
    assert settings.feed_options("dataforge-euroc") == FeedOptions()
    assert settings.feed_options("robocap") == FeedOptions(camera_names=settings.robocap.cameras, downscale=settings.robocap.downscale)
    assert settings.feed_options("dataforge-arkitscenes").imu_noise == settings.arkitscenes.imu_noise
    assert settings.feed_options("dataforge-arkitscenes", ("cam_01",), decode_threads=4) == FeedOptions(
        camera_names=("cam_01",), downscale=3, decode_threads=4, imu_noise=settings.arkitscenes.imu_noise, imu_time_shift_ns=0, capture_start_time_ns=0
    )


def test_an_insta360_segment_feeds_its_two_lenses() -> None:
    """An Insta360 segment also holds the six cube faces (cam_02-cam_07, at the cube's own rate) once its cube layer is
    registered; fed every video camera, replay found 9,261 of 10,291 framesets incomplete and stopped
    (VID_20261207_152048_00_001, 2026-12-19). slam.toml's ``[[dataset]]`` names the two lenses, ``--cameras`` still wins."""
    from slam_rs.config import load_slam_config

    settings = load_slam_config()
    assert settings.feed_options("dataforge-insta360").camera_names == ("cam_00", "cam_01")
    assert settings.feed_options("dataforge-insta360", ("cam_00",)).camera_names == ("cam_00",)
    assert settings.feed_options("dataforge-euroc").camera_names is None


def test_unknown_feed_does_not_silently_select_every_camera() -> None:
    from slam_rs.config import load_slam_config

    with pytest.raises(ValueError, match="dataforge-insta360-small"):
        load_slam_config().feed_options("dataforge-insta360-small")
