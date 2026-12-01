"""Optional sensor calibration survives a real RRD/catalog boundary."""

from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pytest
import rerun as rr

pytest.importorskip("rerun.catalog", reason="rerun.catalog is required by this test module")

from rerun.catalog import CatalogClient, DatasetEntry  # noqa: E402

from simplecv.imu_calibration import CameraImuTimeOffset, Gravity, ImuCalibration, ImuTimeShift  # noqa: E402


@pytest.mark.integration
def test_catalog_preserves_known_zero_and_absent_calibration(tmp_path: Path) -> None:
    path: Path = tmp_path / "imu.rrd"
    calibration: ImuCalibration = ImuCalibration(gyro_noise_density=0.0, rate_hz=200.0, source="factory/imu.yaml")
    with rr.RecordingStream("calibration", recording_id="test") as recording:
        recording.save(path)
        recording.log("/rig/imu_00", calibration, static=True)
        recording.log("/rig/imu_01", rr.AnyValues(kind="imu"), static=True)
    with rr.server.Server(datasets={"test": [path]}) as server:
        client: CatalogClient = server.client()
        dataset: DatasetEntry = client.get_dataset("test")
        table: pa.Table = dataset.filter_contents(["/rig/imu_00", "/rig/imu_01"]).reader(index=None).to_arrow_table()
        assert ImuCalibration.from_catalog(table, "/rig/imu_00") == calibration
        assert ImuCalibration.from_catalog(table, "/rig/imu_01") == ImuCalibration()
        assert not any("accel_noise_density" in name for name in table.column_names)


@pytest.mark.parametrize("noise", [-0.1, float("nan"), float("inf")])
def test_invalid_noise_is_rejected(noise: float) -> None:
    with pytest.raises(ValueError, match="gyro_noise_density"):
        ImuCalibration(gyro_noise_density=noise)


def catalog_table(tmp_path: Path, log: Callable[[rr.RecordingStream], None], entities: list[str]) -> pa.Table:
    """Log one recording through ``log`` and read its statics back from a local catalog."""
    path: Path = tmp_path / "imu.rrd"
    with rr.RecordingStream("calibration", recording_id="test") as recording:
        recording.save(path)
        log(recording)
    with rr.server.Server(datasets={"test": [path]}) as server:
        client: CatalogClient = server.client()
        dataset: DatasetEntry = client.get_dataset("test")
        return dataset.filter_contents(entities).reader(index=None).to_arrow_table()


@pytest.mark.integration
def test_time_shift_survives_the_catalog_as_typed_columns(tmp_path: Path) -> None:
    shift: ImuTimeShift = ImuTimeShift(applied_ns=-14_902_432, source="factory mean of four cameras", spread_ns=725_775)
    table: pa.Table = catalog_table(tmp_path, lambda recording: recording.log("/rig/imu_00", shift, static=True), ["/rig/imu_00"])
    assert ImuTimeShift.from_catalog(table, "/rig/imu_00") == shift
    assert "/rig/imu_00:simplecv.ImuTimeShift:applied_ns" in table.column_names
    assert pa.types.is_int64(table.schema.field("/rig/imu_00:simplecv.ImuTimeShift:applied_ns").type.value_type)


@pytest.mark.integration
def test_time_shift_refuses_the_untyped_columns_of_an_unmigrated_layer(tmp_path: Path) -> None:
    def log(recording: rr.RecordingStream) -> None:
        recording.log("/rig/imu_00", rr.AnyValues(applied_time_shift_ns=-14_902_432, time_shift_source="legacy", time_shift_spread_ns=0), static=True)
        recording.log("/rig/imu_01", rr.AnyValues(kind="imu"), static=True)

    table: pa.Table = catalog_table(tmp_path, log, ["/rig/imu_00", "/rig/imu_01"])
    with pytest.raises(ValueError, match=r"/rig/imu_00.*applied_time_shift_ns.*rewrite.*sensor_metadata"):
        ImuTimeShift.from_catalog(table, "/rig/imu_00")
    assert ImuTimeShift.from_catalog(table, "/rig/imu_01") == ImuTimeShift()


def test_time_shift_rejects_a_negative_spread() -> None:
    with pytest.raises(ValueError, match="spread_ns"):
        ImuTimeShift(applied_ns=0, spread_ns=-1)


def test_a_column_that_is_null_for_this_segment_is_an_unknown_shift() -> None:
    # A query over several segments has the column as soon as one of them states a shift; the others read null.
    column: str = "/rig/imu_00:simplecv.ImuTimeShift:applied_ns"
    table: pa.Table = pa.table({column: pa.array([None], pa.list_(pa.int64()))})
    assert ImuTimeShift.from_catalog(table, "/rig/imu_00") == ImuTimeShift()


@pytest.mark.integration
def test_gravity_is_stated_once_on_the_world_and_read_back(tmp_path: Path) -> None:
    gravity: Gravity = Gravity(magnitude_ms2=9.8, source="synthetic")
    table: pa.Table = catalog_table(tmp_path, lambda recording: recording.log("/world", gravity, static=True), ["/world", "/world/rig_00/imu_00"])
    assert Gravity.from_catalog(table, "/world") == gravity
    assert "/world:simplecv.Gravity:magnitude_ms2" in table.column_names


@pytest.mark.integration
def test_gravity_refuses_the_untyped_imu_column_of_an_unmigrated_layer(tmp_path: Path) -> None:
    def log(recording: rr.RecordingStream) -> None:
        recording.log("/world/rig_00/imu_00", rr.AnyValues(gravity_ms2=9.8), static=True)

    table: pa.Table = catalog_table(tmp_path, log, ["/world", "/world/rig_00/imu_00"])
    with pytest.raises(ValueError, match=r"/world/rig_00/imu_00:gravity_ms2.*rewrite.*sensor_metadata"):
        Gravity.from_catalog(table, "/world")


@pytest.mark.parametrize("magnitude", [0.0, -9.8, float("nan")])
def test_gravity_must_be_finite_and_positive(magnitude: float) -> None:
    with pytest.raises(ValueError, match="magnitude_ms2"):
        Gravity(magnitude_ms2=magnitude)


@pytest.mark.integration
def test_camera_imu_time_offset_survives_the_catalog_and_refuses_unmigrated_layers(tmp_path: Path) -> None:
    offset: CameraImuTimeOffset = CameraImuTimeOffset(offset_ns=1_591_904, reference="/world/rig_00/imu_00", source="camchain.yaml#cam2")

    def log(recording: rr.RecordingStream) -> None:
        recording.log("/world/rig_00/cam_02", offset, static=True)
        recording.log(
            "/world/rig_00/cam_03",
            rr.AnyValues(camera_imu_time_offset_ns=1_000, time_offset_reference="/world/rig_00/imu_00", time_offset_source="legacy"),
            static=True,
        )

    table: pa.Table = catalog_table(tmp_path, log, ["/world/rig_00/cam_02", "/world/rig_00/cam_03"])
    assert CameraImuTimeOffset.from_catalog(table, "/world/rig_00/cam_02") == offset
    assert "/world/rig_00/cam_02:simplecv.CameraImuTimeOffset:offset_ns" in table.column_names
    with pytest.raises(ValueError, match=r"/world/rig_00/cam_03.*camera_imu_time_offset_ns.*rewrite"):
        CameraImuTimeOffset.from_catalog(table, "/world/rig_00/cam_03")


def test_a_typed_record_wins_over_the_untyped_columns_a_base_still_carries() -> None:
    # A rewritten sensor_metadata layer sits over a base that keeps the untyped columns; the typed record is read alone.
    entity: str = "/rig/imu_00"
    table: pa.Table = pa.table({
        f"{entity}:simplecv.ImuTimeShift:applied_ns": pa.array([[0]], pa.list_(pa.int64())),
        f"{entity}:applied_time_shift_ns": pa.array([[-1_000]], pa.list_(pa.int64())),
        f"{entity}:time_shift_source": pa.array([["legacy"]], pa.list_(pa.string())),
        f"{entity}:time_shift_spread_ns": pa.array([[5]], pa.list_(pa.int64())),
    })
    assert ImuTimeShift.from_catalog(table, entity) == ImuTimeShift(applied_ns=0)


def one_cell(column: str, values: pa.Array) -> pa.Table:
    """A one-segment static table holding ``values`` as the single cell of ``column``."""
    return pa.table({column: pa.ListArray.from_arrays(pa.array([0, len(values)], pa.int32()), values)})


@pytest.mark.parametrize(
    "values",
    [pa.array([1], pa.int32()), pa.array([1], pa.uint64()), pa.array([True]), pa.array([1.5]), pa.array([None], pa.int64()), pa.array([1, 2], pa.int64())],
    ids=["int32", "uint64", "bool", "float", "inner-null", "two-values"],
)
def test_a_nanosecond_column_must_hold_one_valid_int64(values: pa.Array) -> None:
    column: str = "/rig/imu_00:simplecv.ImuTimeShift:applied_ns"
    with pytest.raises(ValueError, match=column):
        ImuTimeShift.from_catalog(one_cell(column, values), "/rig/imu_00")


def test_nanosecond_fields_name_their_component_type() -> None:
    types: dict[str, str | None] = {
        batch.component_descriptor().component: batch.component_descriptor().component_type
        for batch in ImuTimeShift(applied_ns=0, source="none", spread_ns=0).as_component_batches()
    }
    assert types == {
        "simplecv.ImuTimeShift:applied_ns": "simplecv.components.Nanoseconds",
        "simplecv.ImuTimeShift:source": "rerun.components.Text",
        "simplecv.ImuTimeShift:spread_ns": "simplecv.components.Nanoseconds",
    }


def test_a_typed_source_alone_does_not_hide_an_untyped_gravity() -> None:
    # The magnitude decides whether the typed record is there; a source-only record over an unmigrated value is refused.
    table: pa.Table = pa.table({
        "/world:simplecv.Gravity:source": pa.array([["synthetic"]], pa.list_(pa.string())),
        "/world/rig_00/imu_00:gravity_ms2": pa.array([[9.8]], pa.list_(pa.float64())),
    })
    with pytest.raises(ValueError, match="gravity_ms2"):
        Gravity.from_catalog(table, "/world")
