"""Normal SLAM configuration is independent of regression definitions."""

from pathlib import Path
from shutil import copytree

import pytest

from slam_rs import _core
from slam_rs.config import SLAM_CONFIG_PATH, SlamConfig, load_slam_config
from slam_rs.tracking import robocap_estimator_files


@pytest.mark.parametrize("benchmark_text", [None, "not valid TOML = ["])
def test_runtime_configuration_needs_no_benchmarks(tmp_path: Path, benchmark_text: str | None) -> None:
    path: Path = tmp_path / "slam.toml"
    path.write_text(SLAM_CONFIG_PATH.read_text())
    copytree(SLAM_CONFIG_PATH.parent / "configs", tmp_path / "configs")
    if benchmark_text is not None:
        (tmp_path / "benchmarks.toml").write_text(benchmark_text)
    settings: SlamConfig = load_slam_config(path)
    assert settings.robocap.cameras == ("left_front", "right_front", "left", "right")
    assert settings.package_root == tmp_path
    calibration: _core.Calibration
    flow: _core.VioConfig
    text: str
    calibration, flow, text = robocap_estimator_files(settings, "fast")
    assert calibration.camera_count == 4
    assert list(calibration.resolution) == [(640, 360)] * 4
    assert text == settings.vio_config_text("dataforge-msd-odyssey", "fast")
    assert flow.optical_flow_image_safe_radius == 388.0


def test_a_segment_reads_from_the_catalog_dataset_dataforge_register_names() -> None:
    """dataforge-register names a dataset dataforge-<segment prefix>; RoboCap keeps the legacy shared catalog's name."""
    from slam_rs.config import segment_dataset

    assert segment_dataset("euroc__V1_01_easy") == "dataforge-euroc"
    assert segment_dataset("msd-g2__MGO_others__MGO09_short_1_updown") == "dataforge-msd-g2"
    assert segment_dataset("robocap__f408193e6447b3b0__s00000001") == "robocap"


def test_arkitscenes_reads_with_its_own_section() -> None:
    """ARKitScenes segments state no IMU noise model or applied time shift; slam.toml's ``[arkitscenes]`` holds the iPad
    replay's values (mono-init-r2's phone noise x0.5, the same doubles) and the mono phone config, outside the gate's
    ``[[dataset]]`` configs."""
    from slam_rs.config import ARKITSCENES_DATASET

    settings: SlamConfig = load_slam_config()
    assert settings.arkitscenes.cameras == ("cam_00",)
    assert settings.arkitscenes.downscale == 3
    assert settings.arkitscenes.imu_noise == (0.0072 * 0.5, 0.0144 * 0.5, 5.1e-6 * 0.5, 2.1e-5 * 0.5)
    assert settings.arkitscenes.imu_time_shift_ns == 0
    assert settings.arkitscenes.capture_start_time_ns == 0
    assert ARKITSCENES_DATASET not in {dataset.name for dataset in settings.datasets}, "the mono config is no gate config"
    _core.VioConfig.from_json(settings.dataset_config_text(ARKITSCENES_DATASET, "fast"))
