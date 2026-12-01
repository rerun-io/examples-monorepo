"""euroc: EuRoC MAV's raw ASL tree → base, gt and sensor_metadata layers, through the shared ASL path (``dataforge.datasets.asl``).

The unit tests write tiny sequence trees (EuRoC's own sensor.yaml files and csv headers, synthetic 8-bit frames) and
read the layers back the way a consumer does. Encoding needs NVENC, so a whole conversion is an integration test; the
real-tree checks read the raw ASL sequences under ``$DATAFORGE_RAW_ROOT/euroc`` and skip naming them when absent.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pytest
import rerun.chunk as rrc
from conftest import column_rows, raw_asset, read_back, recording_properties, rig_T_cam  # pyrefly: ignore[missing-import]
from jaxtyping import Float64, UInt8
from numpy import ndarray

from dataforge import paths, schema
from dataforge.basalt import CalibratedCamera, Radtan8Intrinsics, follow_frame
from dataforge.datasets.asl import AslDataset, StereoFrames, pair_stereo
from dataforge.datasets.asl_euroc import FOLLOW, EurocConfig, read_imu_sensor, read_sensor_cameras
from dataforge.datasets.registry import dataset_defaults
from dataforge.euroc import read_camera_index
from dataforge.identity import SequenceIdentity

CAM0_SENSOR: str = """# General sensor definitions.
sensor_type: camera
comment: VI-Sensor cam0 (MT9M034)

# Sensor extrinsics wrt. the body-frame.
T_BS:
  cols: 4
  rows: 4
  data: [0.0148655429818, -0.999880929698, 0.00414029679422, -0.0216401454975,
         0.999557249008, 0.0149672133247, 0.025715529948, -0.064676986768,
        -0.0257744366974, 0.00375618835797, 0.999660727178, 0.00981073058949,
         0.0, 0.0, 0.0, 1.0]

# Camera specific definitions.
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [458.654, 457.296, 367.215, 248.375] #fu, fv, cu, cv
distortion_model: radial-tangential
distortion_coefficients: [-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]
"""
"""EuRoC's mav0/cam0/sensor.yaml as every sequence ships it."""
CAM1_SENSOR: str = """sensor_type: camera
comment: VI-Sensor cam1 (MT9M034)
T_BS:
  cols: 4
  rows: 4
  data: [0.0125552670891, -0.999755099723, 0.0182237714554, -0.0198435579556,
         0.999598781151, 0.0130119051815, 0.0251588363115, 0.0453689425024,
        -0.0253898008918, 0.0179005838253, 0.999517347078, 0.00786212447038,
         0.0, 0.0, 0.0, 1.0]
rate_hz: 20
resolution: [752, 480]
camera_model: pinhole
intrinsics: [457.587, 456.134, 379.999, 255.238] #fu, fv, cu, cv
distortion_model: radial-tangential
distortion_coefficients: [-0.28368365,  0.07451284, -0.00010473, -3.55590700e-05]
"""
"""EuRoC's mav0/cam1/sensor.yaml."""
IMU_SENSOR: str = """#Default imu sensor yaml file
sensor_type: imu
comment: VI-Sensor IMU (ADIS16448)

# Sensor extrinsics wrt. the body-frame.
T_BS:
  cols: 4
  rows: 4
  data: [1.0, 0.0, 0.0, 0.0,
         0.0, 1.0, 0.0, 0.0,
         0.0, 0.0, 1.0, 0.0,
         0.0, 0.0, 0.0, 1.0]
rate_hz: 200

# inertial sensor noise model parameters (static)
gyroscope_noise_density: 1.6968e-04     # [ rad / s / sqrt(Hz) ]   ( gyro "white noise" )
gyroscope_random_walk: 1.9393e-05       # [ rad / s^2 / sqrt(Hz) ] ( gyro bias diffusion )
accelerometer_noise_density: 2.0000e-3  # [ m / s^2 / sqrt(Hz) ]   ( accel "white noise" )
accelerometer_random_walk: 3.0000e-3    # [ m / s^3 / sqrt(Hz) ].  ( accel bias diffusion )
"""
"""EuRoC's mav0/imu0/sensor.yaml: the body frame is the IMU's (identity T_BS)."""
EUROC_ROOT: Path = EurocConfig().root
"""The raw ASL sequences, ``<seq>/mav0/``: the converter's default root, ``$DATAFORGE_RAW_ROOT/euroc``."""
STAMPS: tuple[int, ...] = (1413394881555760384, 1413394881605760512, 1413394881655760384)
"""Three stereo stamps on the dataset's own (Unix epoch) clock, 50 ms apart."""
CAM1_ONLY: int = 1413394881580760576
"""A frame cam1 took and cam0 did not, between two pairs: V2_03_difficult's cam1 has 415 of them."""
FRAME_VALUES: tuple[int, ...] = (40, 120, 200)
"""The synthetic 8-bit frames' uniform value per stereo pair."""
GT_HEADER: str = (
    "#timestamp, p_RS_R_x [m], p_RS_R_y [m], p_RS_R_z [m], q_RS_w [], q_RS_x [], q_RS_y [], q_RS_z [], v_RS_R_x [m s^-1], "
    "v_RS_R_y [m s^-1], v_RS_R_z [m s^-1], b_w_RS_S_x [rad s^-1], b_w_RS_S_y [rad s^-1], b_w_RS_S_z [rad s^-1], "
    "b_a_RS_S_x [m s^-2], b_a_RS_S_y [m s^-2], b_a_RS_S_z [m s^-2]\n"
)
GT_ROWS: tuple[str, ...] = (
    "1413394882790760448,-1.053197,0.428061,1.332837,0.604566,0.026558,-0.795388,0.033950,-0.018650,-0.010993,-0.000378,-0.001558,0.024606,0.080515,-0.015406,0.083486,0.036469",
    "1413394882795760384,-1.053289,0.428010,1.332836,0.604566,0.026640,-0.795382,0.034030,-0.018145,-0.009445,-0.000110,-0.001558,0.024606,0.080515,-0.015406,0.083486,0.036469",
)
"""V2_03_difficult's first two state_groundtruth_estimate0 rows: position, quaternion w first, then velocity and biases."""
PAIRS: dict[str, tuple[int, int, int]] = {
    "MH_01_easy": (3682, 0, 0),
    "MH_02_easy": (3040, 0, 0),
    "MH_03_medium": (2700, 0, 0),
    "MH_04_difficult": (2032, 1, 0),
    "MH_05_difficult": (2273, 0, 0),
    "V1_01_easy": (2912, 0, 0),
    "V1_02_medium": (1710, 0, 1),
    "V1_03_difficult": (2149, 0, 0),
    "V2_01_easy": (2280, 0, 0),
    "V2_02_medium": (2348, 0, 0),
    "V2_03_difficult": (1921, 1, 415),
}
"""Stereo pairs and the unpaired cam0, cam1 frames per sequence, counted from the raw cam<N>/data.csv listings by stamp
(a script independent of ``pair_stereo``: nearest-stamp matching within 1 ms, which on EuRoC finds only equal stamps)."""


def write_sensors(mav0: Path) -> Path:
    """The three sensor.yaml files of one sequence under ``mav0``."""
    for name, text in (("cam0", CAM0_SENSOR), ("cam1", CAM1_SENSOR), ("imu0", IMU_SENSOR)):
        (mav0 / name).mkdir(parents=True, exist_ok=True)
        (mav0 / name / "sensor.yaml").write_text(text)
    return mav0


def test_each_camera_is_radtan_posed_in_the_imu_frame_by_its_own_t_bs(tmp_path: Path) -> None:
    cameras: tuple[CalibratedCamera, ...] = read_sensor_cameras(write_sensors(tmp_path / "mav0"))
    assert [camera.index for camera in cameras] == [0, 1]
    assert [camera.camera_model for camera in cameras] == ["pinhole-radtan8", "pinhole-radtan8"]
    # k1 k2 p1 p2 as the file states them; radtan8's rational tail is zero and the validity radius is off (rpmax 0).
    assert cameras[0].model == Radtan8Intrinsics(
        fx=458.654, fy=457.296, cx=367.215, cy=248.375, k1=-0.28340811, k2=0.07395907, p1=0.00019359, p2=1.76187114e-05,
        k3=0.0, k4=0.0, k5=0.0, k6=0.0, rpmax=0.0,
    )  # fmt: skip
    assert cameras[0].distortion_valid_radius is None
    assert cameras[1].resolution == (752, 480)
    # T_BS is body_T_sensor and the body is the IMU, so it is the rig pose as it stands (Kalibr's T_cam_imu is inverted).
    np.testing.assert_allclose(rig_T_cam(cameras[1])[:3, 3], [-0.0198435579556, 0.0453689425024, 0.00786212447038], atol=1e-12)
    np.testing.assert_allclose(rig_T_cam(cameras[0])[:3, 2], [0.00414029679422, 0.025715529948, 0.999660727178], atol=1e-9)
    # The stereo baseline EuRoC states: 11.0 cm, cam1 to the right of cam0 along the image x axis.
    cam0_T_cam1: Float64[ndarray, "4 4"] = np.linalg.inv(rig_T_cam(cameras[0])) @ rig_T_cam(cameras[1])
    assert 0.109 < cam0_T_cam1[0, 3] < 0.111


def test_the_follow_frame_is_the_stereo_pairs_own(tmp_path: Path) -> None:
    derived = follow_frame(read_sensor_cameras(write_sensors(tmp_path / "mav0")))
    np.testing.assert_allclose(derived.forward, FOLLOW.forward, atol=2e-3)
    np.testing.assert_allclose(derived.up, FOLLOW.up, atol=2e-3)


def test_a_camera_with_another_distortion_model_is_refused_naming_the_file(tmp_path: Path) -> None:
    mav0: Path = write_sensors(tmp_path / "mav0")
    (mav0 / "cam1/sensor.yaml").write_text(CAM1_SENSOR.replace("radial-tangential", "equidistant"))
    with pytest.raises(ValueError, match="cam1/sensor.yaml: not an EuRoC camera"):
        read_sensor_cameras(mav0)


def test_the_imu_sensor_yaml_reads_as_the_file_states_it(tmp_path: Path) -> None:
    """Kept readable for the A/B follow-up (docs/euroc.md), though the layer carries Basalt's model."""
    imu = read_imu_sensor(write_sensors(tmp_path / "mav0") / "imu0/sensor.yaml")
    noise: tuple[float, ...] = (
        imu.gyroscope_noise_density,
        imu.gyroscope_random_walk,
        imu.accelerometer_noise_density,
        imu.accelerometer_random_walk,
    )
    assert (*noise, imu.rate_hz) == (1.6968e-04, 1.9393e-05, 2.0e-3, 3.0e-3, 200.0)


def test_an_imu_that_is_not_the_body_frame_is_refused(tmp_path: Path) -> None:
    """The rig frame is the IMU frame, and the cameras' T_BS are against the body: the two must be one frame."""
    path: Path = write_sensors(tmp_path / "mav0") / "imu0/sensor.yaml"
    path.write_text(IMU_SENSOR.replace("data: [1.0, 0.0, 0.0, 0.0,", "data: [1.0, 0.0, 0.0, 0.05,"))
    with pytest.raises(ValueError, match="imu0/sensor.yaml: the IMU is not the body frame"):
        read_imu_sensor(path)


def euroc_sequence(root: Path, name: str = "V2_03_difficult") -> Path:
    """A three-pair EuRoC sequence as the ASL zip extracts it, plus one cam1 frame cam0 lacks; the frames and the
    cameras' resolution are cut to 160x128, above NVENC's minimum."""
    mav0: Path = write_sensors(root / name / "mav0")
    for camera in ("cam0", "cam1"):
        sensor: Path = mav0 / camera / "sensor.yaml"
        sensor.write_text(sensor.read_text().replace("resolution: [752, 480]", "resolution: [160, 128]"))
    for camera, stamps in (("cam0", STAMPS), ("cam1", (STAMPS[0], CAM1_ONLY, *STAMPS[1:]))):
        (mav0 / f"{camera}/data").mkdir(parents=True)
        for stamp in stamps:
            value: int = 255 if stamp == CAM1_ONLY else FRAME_VALUES[STAMPS.index(stamp)]
            frame: UInt8[ndarray, "128 160"] = np.full((128, 160), value, dtype=np.uint8)
            cv2.imwrite(str(mav0 / f"{camera}/data/{stamp}.png"), frame)
        (mav0 / f"{camera}/data.csv").write_text("#timestamp [ns],filename\n" + "".join(f"{stamp},{stamp}.png\n" for stamp in stamps))
    imu_rows: list[str] = [f"{STAMPS[0] - 20_000_000 + 5_000_000 * step},0.02,0.017,0.087,10.15,-0.025,-3.2" for step in range(30)]
    (mav0 / "imu0/data.csv").write_text(
        "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n"
        + "\n".join(imu_rows)
        + "\n"
    )
    (mav0 / "state_groundtruth_estimate0").mkdir()
    (mav0 / "state_groundtruth_estimate0/data.csv").write_text(GT_HEADER + "\n".join(GT_ROWS) + "\n")
    return root / name


def dataset(root: Path) -> AslDataset:
    built = replace(EurocConfig(), root=root).setup()
    assert isinstance(built, AslDataset)
    return built


def rebuild_derived_layers(built: AslDataset, identity: SequenceIdentity, source: Path) -> None:
    """The rebuild path: base is published and the frames are gone, so gt and sensor_metadata come from the small files."""
    base: Path = built.targets(identity)[paths.BASE_LAYER]
    base.parent.mkdir(parents=True)
    base.touch()
    for camera in ("cam0", "cam1"):
        for frame in (source / f"mav0/{camera}/data").iterdir():
            frame.unlink()
    built.convert(identity, source, force=False)


def test_euroc_is_one_catalog_dataset_named_euroc() -> None:
    assert isinstance(dataset_defaults["euroc"], EurocConfig)
    assert EurocConfig().name == "euroc"


def test_discover_finds_complete_sequences_by_their_own_name(tmp_path: Path) -> None:
    euroc_sequence(tmp_path, "V2_03_difficult")
    euroc_sequence(tmp_path, "MH_01_easy")
    (tmp_path / "V1_01_easy/mav0").mkdir(parents=True)
    (tmp_path / "__MACOSX").mkdir()
    found: list[tuple[SequenceIdentity, Path]] = dataset(tmp_path).discover()
    assert [identity.recording_id for identity, _ in found] == ["euroc__MH_01_easy", "euroc__V2_03_difficult"]
    assert found[1][1] == tmp_path / "V2_03_difficult"


def test_a_selection_names_sequences_by_their_own_name_and_download_cannot_select(tmp_path: Path) -> None:
    euroc_sequence(tmp_path, "V2_03_difficult")
    euroc_sequence(tmp_path, "MH_01_easy")
    built = replace(EurocConfig(), root=tmp_path, sequences=("V2_03_difficult",)).setup()
    assert [identity.recording_id for identity in built.sequences()] == ["euroc__V2_03_difficult"]
    assert not built.download_selects, "the raw tree is fetched by hand; dataforge-download only verifies all of it"


def test_gt_is_the_state_estimate_as_world_t_imu_on_the_dataset_clock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    source: Path = euroc_sequence(tmp_path / "raw")
    built: AslDataset = dataset(tmp_path / "raw")
    identity, _ = built.discover()[0]
    rebuild_derived_layers(built, identity, source)
    store: rrc.ChunkStore = read_back(paths.rrd_path(tmp_path / "out", layer=paths.GT_LAYER, identity=identity))
    poses: pa.Table = column_rows(store, f"{schema.rig_path(0)}:Transform3D:translation")
    assert poses.column(schema.TIMELINE).cast(pa.int64()).to_pylist() == [int(row.split(",")[0]) for row in GT_ROWS]
    np.testing.assert_allclose(poses.column(1).to_pylist()[0], [[-1.053197, 0.428061, 1.332837]], rtol=1e-6)
    # The file writes the quaternion w first; the rig node holds it xyzw.
    quaternions: pa.Table = column_rows(store, f"{schema.rig_path(0)}:Transform3D:quaternion")
    np.testing.assert_allclose(quaternions.column(1).to_pylist()[0], [[0.026558, -0.795388, 0.033950, 0.604566]], rtol=1e-6)
    gt: dict[str, object] = recording_properties(store, "gt")
    assert (gt["num_poses"], gt["world_up"], gt["num_sanitized"], gt["num_spans"]) == (2, "+z", 0, 1)
    assert "state_groundtruth_estimate0" in str(gt["source"])


def test_the_gt_trail_is_a_row_per_stereo_pair_not_per_camera_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The follow view's trail steps with the stereo pairs the base layer holds; cam1's unpaired frame gets no row."""
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    source: Path = euroc_sequence(tmp_path / "raw")
    rows: list[str] = [f"{STAMPS[0] - 10_000_000 + 5_000_000 * step},{0.01 * step},0,1,1,0,0,0" + ",0" * 9 for step in range(30)]
    (source / "mav0/state_groundtruth_estimate0/data.csv").write_text(GT_HEADER + "\n".join(rows) + "\n")
    built: AslDataset = dataset(tmp_path / "raw")
    identity, _ = built.discover()[0]
    rebuild_derived_layers(built, identity, source)
    store: rrc.ChunkStore = read_back(paths.rrd_path(tmp_path / "out", layer=paths.GT_LAYER, identity=identity))
    trail: pa.Table = column_rows(store, f"{schema.trail_path(schema.GT_RUN_SOURCE)}:LineStrips3D:strips")
    times: list[int] = trail.column(schema.TIMELINE).cast(pa.int64()).to_pylist()
    # A row closes at the last gt pose (5 ms apart) at or before each frame time.
    assert all(any(0 <= stamp - time < 5_000_000 for time in times) for stamp in STAMPS)
    assert not any(0 <= CAM1_ONLY - time < 5_000_000 for time in times)


def test_sensor_metadata_is_basalts_euroc_model_not_the_sensor_yaml_and_a_zero_time_shift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Basalt's euroc_ds_calib.json sigmas, the model RootSLAM ran; its source says so and why (docs/euroc.md)."""
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    source: Path = euroc_sequence(tmp_path / "raw")
    built: AslDataset = dataset(tmp_path / "raw")
    identity, _ = built.discover()[0]
    rebuild_derived_layers(built, identity, source)
    store: rrc.ChunkStore = read_back(paths.rrd_path(tmp_path / "out", layer=paths.SENSOR_METADATA_LAYER, identity=identity))
    table: pa.Table = store.reader(index=None, contents=f"{schema.imu_path(0, 0)}/**").to_arrow_table()
    from simplecv.imu_calibration import ImuCalibration

    imu: ImuCalibration = ImuCalibration.from_catalog(table, schema.imu_path(0, 0))
    assert (imu.gyro_noise_density, imu.accel_noise_density, imu.gyro_bias_random_walk, imu.accel_bias_random_walk, imu.rate_hz) == (
        0.000282,
        0.016,
        0.0001,
        0.001,
        200.0,
    )
    assert imu.source is not None
    for named in (
        "euroc_ds_calib.json",
        "sha256=ad8c5a18c48c55dacf61d18ebbc18cd7d4f3acccd5840bd5a5cd8646adb6271c",
        "imu0/sensor.yaml",
        "docs/euroc.md",
    ):
        assert named in imu.source
    assert table.column(f"{schema.imu_path(0, 0)}:simplecv.ImuTimeShift:applied_ns").to_pylist()[0] == [0]


def test_a_forced_refresh_with_a_bad_camera_replaces_no_layer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    source: Path = euroc_sequence(tmp_path / "raw")
    built: AslDataset = dataset(tmp_path / "raw")
    identity, _ = built.discover()[0]
    rebuild_derived_layers(built, identity, source)
    published: dict[str, bytes] = {layer: target.read_bytes() for layer, target in built.targets(identity).items()}
    (source / "mav0/cam0/sensor.yaml").write_text(CAM0_SENSOR.replace("radial-tangential", "equidistant"))
    monkeypatch.setattr(AslDataset, "write_base", lambda *_: pytest.fail("base was rewritten before the cameras were read"))
    with pytest.raises(ValueError, match="cam0/sensor.yaml: not an EuRoC camera"):
        built.convert(identity, source, force=True)
    assert {layer: target.read_bytes() for layer, target in built.targets(identity).items()} == published


@pytest.mark.integration
def test_a_sequence_converts_to_the_base_schema_on_its_stereo_pairs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvenc_ffmpeg: Path) -> None:
    """The cut fixture: a three-pair sequence with one cam1 frame cam0 lacks, converted, and its base rrd read back."""
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    euroc_sequence(tmp_path / "raw")
    built: AslDataset = dataset(tmp_path / "raw")
    identity, source = built.discover()[0]
    store: rrc.ChunkStore = read_back(built.convert(identity, source, force=False))
    for camera in (0, 1):
        video: pa.Table = column_rows(store, f"{schema.video_path(0, camera)}:VideoStream:sample")
        assert video.column(schema.TIMELINE).cast(pa.int64()).to_pylist() == list(STAMPS), "only the stereo pairs, unshifted"
    static: dict[str, list[list[float]]] = store.reader(index=None, contents="/world/**").to_arrow_table().to_pylist()[0]
    assert static[f"{schema.cam_path(0, 1)}/pinhole:simplecv.components.DistortionModel"] == ["brown_conrady"]
    assert static[f"{schema.cam_path(0, 0)}:camera_model"] == ["pinhole-radtan8"]
    rig: dict[str, object] = store.reader(index=None, contents=schema.rig_path(0)).to_arrow_table().to_pylist()[0]
    assert rig[f"{schema.rig_path(0)}:reference"] == ["imu_00"]
    accel: pa.Table = column_rows(store, f"{schema.accel_path(0, 0)}:Scalars:scalars")
    assert accel.num_rows == 30
    np.testing.assert_allclose(accel.column(1).to_pylist()[0], [10.15, -0.025, -3.2])
    capture: dict[str, object] = recording_properties(store, "capture")
    assert (capture["num_cameras"], capture["num_frames"], capture["start_time_ns"]) == (2, 3, STAMPS[0])
    assert (capture["unpaired_cam0"], capture["unpaired_cam1"]) == (0, 1)
    assert str(capture["clock_source"]).startswith("the dataset's own cam<N>/imu0/state_groundtruth_estimate0 nanosecond stamps")


@pytest.mark.integration
@pytest.mark.parametrize("sequence", sorted(PAIRS))
def test_the_real_cameras_pair_every_frame_both_took(sequence: str) -> None:
    """V2_03_difficult keeps 1921 pairs (VSLAM-LAB's row pairing fed slam-rs 1626 of them), MH_04 2032."""
    mav0: Path = EUROC_ROOT / sequence / "mav0"
    indexes = [read_camera_index(raw_asset(f"EuRoC {sequence} cam{camera} index", mav0 / f"cam{camera}/data.csv").read_bytes()) for camera in (0, 1)]
    stereo: StereoFrames = pair_stereo(indexes[0], indexes[1])
    assert (stereo.times_ns.size, *stereo.unpaired) == PAIRS[sequence]
