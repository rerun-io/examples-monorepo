import struct
from pathlib import Path

import numpy as np
import pytest
from jaxtyping import Float64
from serde import SerdeError
from serde.json import from_json, to_json

from k1_splat.config import CameraCalibConfig, RunMetricsReport, SplatTrainConfig, ThermalBudgetSpec


def test_report_round_trip() -> None:
    run: RunMetricsReport = RunMetricsReport("GB10", "room1", "vio", "stereo", 120, 10_000, 2.0, 15.0, 26.0, 0.91, None, 10, "abc")
    assert from_json(RunMetricsReport, to_json(run)) == run
    with pytest.raises(SerdeError):
        from_json(RunMetricsReport, to_json(run)[:-1] + ',"fps":42}')


def test_strict_configuration() -> None:
    with pytest.raises(SerdeError):
        from_json(SplatTrainConfig, '{"unknown":true}')
    with pytest.raises(ValueError):
        ThermalBudgetSpec(max_duty_cycle=1.1)
    with pytest.raises(ValueError):
        CameraCalibConfig("rt8", 10, 10, 5.0, 5.0, 5.0, 5.0, (0.1,) * 4)


def test_k1_and_tumvi_projection_against_opencv() -> None:
    from k1_splat.calib import project

    rt8: CameraCalibConfig = CameraCalibConfig(
        "rt8",
        1280,
        1088,
        657.61861421,
        657.63771213,
        621.08818933,
        558.18166768,
        (3.8564833, 1.4918849, -0.00021969, -0.00016307, 0.03016509, 4.21940139, 2.76145293, 0.26377124),
    )
    kb4: CameraCalibConfig = CameraCalibConfig(
        "kb4",
        512,
        512,
        190.9784698486328,
        190.9733123779297,
        254.93170166015625,
        256.8974304199219,
        (0.003482389496639371, 0.0007150348392315209, -0.002053236123174429, 0.00020293673151172698),
    )
    assert rt8.brush_dist == (3.8564833, 1.4918849, 0.03016509, 4.21940139, 2.76145293, 0.26377124, -0.00021969, -0.00016307)
    assert kb4.brush_dist == kb4.dist
    points: Float64[np.ndarray, "2 3"] = np.array([[1.6, -0.9, 2.0], [0.0, 0.0, 1.0]])
    for camera, reference in [(rt8, [1040.8889577101738, 321.86433421515665]), (kb4, [378.76393947639866, 187.24367773409992])]:
        np.testing.assert_allclose(project(camera, points), [reference, [camera.cx, camera.cy]], rtol=0, atol=1e-9)
        with pytest.raises(ValueError):
            project(camera, -points)


def test_solid_angle_of_cube_face() -> None:
    from k1_splat.calib import solid_angle_sr

    camera: CameraCalibConfig = CameraCalibConfig("pinhole", 100, 100, 50.0, 50.0, 49.5, 49.5)
    assert solid_angle_sr(camera) == pytest.approx(4 * np.pi / 6, abs=0.004)


def test_x5_binary_and_json(tmp_path: Path) -> None:
    from k1_splat.calib import CalibPayload, load_x5_calib

    path: Path = tmp_path / "calib.bin"
    raw: bytes = (
        struct.pack("<HH24sBB", 1280, 1088, b"rational_polynomial", 8, 8)
        + struct.pack("<24d", 657, 658, 621, 558, *range(8), 660, 661, 600, 540, *range(8, 16))
        + struct.pack("<12d", *np.eye(3).flat, -0.07, 0, 0)
        + struct.pack("<HH5d", 544, 448, 207, 207, 233, 229, 0.07)
        + struct.pack("<16d", *range(16))
    )
    path.write_bytes(raw)
    payload: CalibPayload = load_x5_calib(path)
    assert payload.left_raw.brush_dist == (0, 1, 4, 5, 6, 7, 2, 3)
    assert payload.right_raw.fx == 660
    assert payload.baseline_m == 0.07
    assert payload.rectified.width == 544
    assert payload.extrinsics_t_m[0] == -0.07
    assert payload.q_matrix[2][3] == 11
    path.write_bytes(struct.pack("<II", 0xCA11B42E, 490) + raw)
    assert load_x5_calib(path) == payload
    for bad in (raw[:-1], bytes(8) + raw, raw[:28] + bytes(2) + raw[30:]):
        path.write_bytes(bad)
        with pytest.raises(ValueError, match="calib.bin"):
            load_x5_calib(path)
    decoded: Path = tmp_path / "calib.json"
    decoded.write_text(to_json(payload))
    assert load_x5_calib(decoded) == payload


def test_governor_bands_and_window() -> None:
    from k1_splat.thermal import ThermalBand, ThermalGovernor

    governor: ThermalGovernor = ThermalGovernor()
    assert governor.allowed_steps_in_burst(10.0) == 0
    for temp, band, steps in [
        (82.0, ThermalBand.NORMAL, 15),
        (86.5, ThermalBand.THROTTLED, 12),
        (89.2, ThermalBand.DEFERRED, 0),
        (87.0, ThermalBand.DEFERRED, 0),
        (85.0, ThermalBand.NORMAL, 15),
    ]:
        assert governor.update(temp) == band
        assert governor.allowed_steps_in_burst(10.0) == steps
    governor = ThermalGovernor(ThermalBudgetSpec(max_duty_cycle=0.2))
    governor.update(82.0)
    governor.record_step(175.0)
    assert governor.allowed_steps_in_burst(12.5) == 2
    governor.record_step(30.0)
    assert governor.cooldown_ms() == 820.0
    governor.record_idle(819.0)
    assert governor.cooldown_ms() == 1.0
    governor.record_idle(1.0)
    assert governor.allowed_steps_in_burst(10.0) == 20
    assert governor.update(None) == ThermalBand.DEFERRED


def test_throttled_burst_requires_sleep_even_if_temperatures_drop() -> None:
    from k1_splat.thermal import ThermalGovernor

    governor: ThermalGovernor = ThermalGovernor(ThermalBudgetSpec(max_duty_cycle=0.1))
    governor.update(88.4)
    assert governor.allowed_steps_in_burst(10.0) == 5
    governor.record_step(50.0)
    governor.update(83.0)
    assert governor.allowed_steps_in_burst(1.0) == 0
    assert governor.cooldown_ms() == 950.0
    governor.record_idle(949.0)
    assert governor.allowed_steps_in_burst(1.0) == 0
    governor.record_idle(1.0)
    assert governor.allowed_steps_in_burst(1.0) == 100


def test_cross_host_estimates_and_strict_runs(tmp_path: Path) -> None:
    from k1_splat.budget import GpuBudgetModel, ScalingRow, scaling_table

    path: Path = tmp_path / "runs.json"
    hosts: list[str] = ["RTX 5090", "RTX 3060", "GB10", "M4"]
    reports: list[RunMetricsReport] = [
        RunMetricsReport(host, "room1", "vio", "stereo", 120, 10_000, 2.0, 15.0, 26.0, 0.91, None, 10, "abc") for host in hosts
    ]
    path.write_text(to_json(reports))
    specs: dict[str, GpuBudgetModel] = dict.fromkeys(hosts, GpuBudgetModel(34.0, 335.0))
    specs["M4"] = GpuBudgetModel(3.4, 1340.0)
    table: list[ScalingRow] = scaling_table(path, specs)
    assert len(table) == 12
    assert [row.gaussians for row in table[:3]] == [10_000, 25_000, 50_000]
    assert [row.step_ms for row in table[:3]] == [20.0, 50.0, 100.0]
    assert table[1].steps_per_sec == (2.0, 3.0, 4.0)
    assert table[-1].step_ms == 200.0
    with pytest.raises(ValueError, match="RTX 5090"):
        scaling_table(path, {})
    path.write_text('[{"extra":1}]')
    with pytest.raises(ValueError, match="runs.json"):
        scaling_table(path, specs)


def test_cli_validates_reports_and_propagates_failure(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from subprocess import CalledProcessError

    from k1_splat.apis.run_splat import Config, main

    binary: Path = tmp_path / "k1-splat"
    binary.write_text('#!/bin/sh\n[ "$1" = inspect ] && [ "$2" = --dataset ] && [ -d "$3" ] || exit 2\necho "dataset=$3"\n')
    binary.chmod(0o700)
    report: Path = tmp_path / "runs.json"
    record: RunMetricsReport = RunMetricsReport("GB10", "room1", "vio", "stereo", 120, 10_000, 2.0, 15.0, 26.0, 0.91, None, 10, "abc")
    report.write_text(to_json([record]))
    cfg: Config = Config(dataset=tmp_path, binary=binary, report=report)
    main(cfg)
    assert "GB10" in capsys.readouterr().out
    for bad in ("{}", "bad", '[{"unknown":1}]'):
        report.write_text(bad)
        with pytest.raises(ValueError, match="runs.json"):
            main(cfg)
    with pytest.raises(CalledProcessError):
        main(Config(dataset=tmp_path / "missing", binary=binary))


def test_band_change_reprices_active_burst() -> None:
    from k1_splat.thermal import ThermalGovernor

    governor: ThermalGovernor = ThermalGovernor()
    governor.update(86.0)
    governor.record_step(100.0)
    governor.update(88.0)
    assert governor.allowed_steps_in_burst(1.0) == 0
    assert governor.cooldown_ms() == 1900.0
    governor.update(86.0)
    assert governor.allowed_steps_in_burst(1.0) == 0


def test_gpu_only_and_rolling_duty(tmp_path: Path) -> None:
    from k1_splat.thermal import ThermalBand, ThermalGovernor, read_gpu_temp_c

    for index, (kind, value) in enumerate([("cpuss", 94000), ("cpu-gpu", 95000), ("soc-GPUSS-1", 82000)]):
        zone: Path = tmp_path / f"thermal_zone{index}"
        zone.mkdir()
        (zone / "type").write_text(kind)
        (zone / "temp").write_text(str(value))
    governor: ThermalGovernor = ThermalGovernor()
    assert governor.update(read_gpu_temp_c(tmp_path)) == ThermalBand.NORMAL
    governor.record_step(150.0)
    governor.record_idle(850.0)
    assert governor.added_gpu_duty == 0.15
    governor.update(88.0)
    assert governor.allowed_steps_in_burst(10.0) == 0
    governor.record_idle(100.0)
    assert governor.allowed_steps_in_burst(10.0) == 5
    governor.record_step(50.0)
    assert governor.added_gpu_duty <= governor.allowed_duty_at_temp
