"""Import a Basalt sensor model without copying its camera geometry."""

from pathlib import Path

import pytest
import rerun as rr

pytest.importorskip("rerun.catalog", reason="requires the rerun.catalog dependency in this environment")

from rerun.catalog import CatalogClient, DatasetEntry
from simplecv.imu_calibration import ImuCalibration

from slam_rs.apis.import_imu_calibration import Config, main

pytestmark = pytest.mark.integration

def test_imports_original_basalt_noise_as_static_catalog_metadata(tmp_path: Path) -> None:
    base: Path = tmp_path / "base.rrd"
    with rr.RecordingStream("test", recording_id="msd-test") as recording:
        recording.save(base)
        recording.log("/world/rig_00/imu_00", rr.AnyValues(kind="imu"), static=True)
    with rr.server.Server(datasets={"msd": [base]}) as server:
        calibration: Path = Path(__file__).parents[1] / "crates/slam-rs/tests/fixtures/msdmi_calib.json"
        main(Config(catalog=server.url(), dataset="msd", calibration=calibration, output_dir=tmp_path / "metadata", applied_time_shift_ns=0))
        client: CatalogClient = server.client()
        dataset: DatasetEntry = client.get_dataset("msd")
        table = dataset.filter_contents(["/world/rig_00/imu_00"]).reader(index=None).to_arrow_table()
        imu: ImuCalibration = ImuCalibration.from_catalog(table, "/world/rig_00/imu_00")
        assert imu.rate_hz == 1000.0
        assert imu.gyro_noise_density == 0.000282
        assert imu.accel_noise_density == 0.016
        assert imu.gyro_bias_random_walk == 0.0001
        assert imu.accel_bias_random_walk == 0.001
        assert table["/world/rig_00/imu_00:simplecv.ImuTimeShift:applied_ns"].to_pylist() == [[0]]


@pytest.mark.parametrize("fixture", sorted(path.name for path in (Path(__file__).parents[1] / "crates/slam-rs/tests/fixtures").glob("*calib*.json")))
def test_the_backfill_and_the_converters_read_a_basalt_noise_block_the_same_way(fixture: str) -> None:
    from dataforge.basalt import parse_imu_noise

    from slam_rs import _core

    path: Path = Path(__file__).parents[1] / "crates/slam-rs/tests/fixtures" / fixture
    rust: _core.Calibration = _core.Calibration.from_json(path.read_text())
    noise: ImuCalibration = parse_imu_noise(path.read_bytes(), origin=fixture, label="fixture")
    assert (noise.gyro_noise_density, noise.accel_noise_density, noise.gyro_bias_random_walk, noise.accel_bias_random_walk, noise.rate_hz) == (
        rust.gyro_noise_std[0], rust.accel_noise_std[0], rust.gyro_bias_std[0], rust.accel_bias_std[0], rust.imu_update_rate,
    )


def test_the_backfill_fills_only_segments_without_a_layer_and_never_replaces_one(tmp_path: Path) -> None:
    from simplecv.imu_calibration import CameraImuTimeOffset, ImuTimeShift

    bases: list[Path] = []
    for folder in ("base", "existing"):
        (tmp_path / folder).mkdir()
    for segment in ("msd-a", "msd-b"):
        base: Path = tmp_path / "base" / f"{segment}.rrd"
        with rr.RecordingStream("test", recording_id=segment) as recording:
            recording.save(base)
            recording.log("/world/rig_00/imu_00", rr.AnyValues(kind="imu"), static=True)
        bases.append(base)
    richer: Path = tmp_path / "existing" / "msd-a.rrd"  # what a converter wrote: more than this tool states
    with rr.RecordingStream("test", recording_id="msd-a") as recording:
        recording.save(richer)
        recording.log("/world/rig_00/imu_00", ImuTimeShift(applied_ns=-1_221_003, source="factory"), static=True)
        recording.log("/world/rig_00/cam_02", CameraImuTimeOffset(offset_ns=1_591_904), static=True)
    before: bytes = richer.read_bytes()
    calibration: Path = Path(__file__).parents[1] / "crates/slam-rs/tests/fixtures/msdmi_calib.json"
    with rr.server.Server(datasets={"msd": bases}) as server:
        client: CatalogClient = server.client()
        dataset: DatasetEntry = client.get_dataset("msd")
        dataset.register([richer.as_uri()], layer_name="sensor_metadata").wait()
        output: Path = tmp_path / "metadata"
        main(Config(catalog=server.url(), dataset="msd", calibration=calibration, output_dir=output, applied_time_shift_ns=0))
        assert sorted(path.name for path in output.iterdir()) == ["msd-b.rrd"], "the occupied segment is skipped"
        with pytest.raises(ValueError, match="msd-a.*already has a sensor_metadata layer"):
            main(Config(catalog=server.url(), dataset="msd", calibration=calibration, output_dir=output, applied_time_shift_ns=0, segments=("msd-a",)))
        table = dataset.filter_segments(["msd-a"]).filter_contents(["/world/rig_00/cam_02"]).reader(index=None).to_arrow_table()
        assert CameraImuTimeOffset.from_catalog(table, "/world/rig_00/cam_02").offset_ns == 1_591_904
    assert richer.read_bytes() == before


def test_the_backfill_requires_the_noise_block_rust_would_default(tmp_path: Path) -> None:
    # The Rust parser fills omitted noise fields with defaults; stated metadata must be stated, so the backfill refuses.
    import json

    calibration: Path = tmp_path / "calib.json"
    document: dict = json.loads((Path(__file__).parents[1] / "crates/slam-rs/tests/fixtures/msdmi_calib.json").read_text())
    del document["value0"]["gyro_bias_std"]
    calibration.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="noise block"):
        main(Config(catalog="rerun+http://127.0.0.1:1", dataset="msd", calibration=calibration, output_dir=tmp_path / "out", applied_time_shift_ns=0))
