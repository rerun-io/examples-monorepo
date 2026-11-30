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
    from dataforge.basalt import load_imu_noise

    from slam_rs import _core

    path: Path = Path(__file__).parents[1] / "crates/slam-rs/tests/fixtures" / fixture
    rust: _core.Calibration = _core.Calibration.from_json(path.read_text())
    noise: ImuCalibration = load_imu_noise(path, label="fixture")
    assert (noise.gyro_noise_density, noise.accel_noise_density, noise.gyro_bias_random_walk, noise.accel_bias_random_walk, noise.rate_hz) == (
        rust.gyro_noise_std[0], rust.accel_noise_std[0], rust.gyro_bias_std[0], rust.accel_bias_std[0], rust.imu_update_rate,
    )
