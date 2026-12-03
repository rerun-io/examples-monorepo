"""The lens field limit (``simplecv.components.MaxHalfFieldAngle``): checked when made, read back strictly, applied by projection."""

import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from jaxtyping import Bool, Float64
from numpy import ndarray

rr = pytest.importorskip("rerun", reason="rerun-sdk is required by this test module")

from simplecv.camera_parameters import Extrinsics, Fisheye62Parameters, Intrinsics, KannalaBrandtDistortion, PinholeParameters  # noqa: E402
from simplecv.catalog_calibration import CatalogCameraCalibration, camera_models_from_static_table, read_camera_models_from_store  # noqa: E402
from simplecv.rerun_custom_types import MaxHalfFieldAngleBatch, PinholeWithDistortion  # noqa: E402
from simplecv.sensors.camera.brown_conrady import project_brown_conrady_diagonal, project_brown_conrady_grid  # noqa: E402
from simplecv.sensors.camera.fisheye62 import project_fisheye62, project_kannala_brandt_diagonal, project_kannala_brandt_grid  # noqa: E402

HALF_FIELD_RAD: float = 1.7016960206944713
"""97.5 degrees written out: TartanAir's 195 degree image circle."""
SCALE: float = 1000 / (2 * HALF_FIELD_RAD)
"""Pixels per radian of the 1000 px equidistant fisheye."""
ENTITY: str = "/world/rig_00/cam_00"
COLUMN: str = f"{ENTITY}/pinhole:simplecv.components.MaxHalfFieldAngle"
LEGACY_COLUMN: str = f"{ENTITY}:distortion_valid_radius"
RPMAX: float = 2.7276372909545898
"""MSD Reverb G2 cam0's basalt ``rpmax``: atan(rpmax) is about 1.219 rad (69.87 degrees)."""


def _fisheye(name: str, max_half_field_rad: float | None, coefficients: tuple[float, ...] = (0.0,) * 8) -> Fisheye62Parameters:
    """A 1000 px equidistant fisheye at the origin, TartanAir's by default, with its coefficients ``[k1..k6, p1, p2]``."""
    return Fisheye62Parameters(
        name=name,
        extrinsics=Extrinsics(world_R_cam=np.eye(3), world_t_cam=np.zeros(3)),
        intrinsics=Intrinsics.from_focal_principal_point(camera_conventions="RDF", fl_x=SCALE, fl_y=SCALE, cx=499.5, cy=499.5, width=1000, height=1000),
        distortion=KannalaBrandtDistortion(
            k1=coefficients[0], k2=coefficients[1], k3=coefficients[2], k4=coefficients[3],
            k5=coefficients[4], k6=coefficients[5], p1=coefficients[6], p2=coefficients[7],
        ),
        max_half_field_rad=max_half_field_rad,
    )  # fmt: skip


def _plain_pinhole(name: str, max_half_field_rad: float | None) -> PinholeParameters:
    """A pinhole with no distortion at all."""
    return PinholeParameters(
        name=name,
        extrinsics=Extrinsics(world_R_cam=np.eye(3), world_t_cam=np.zeros(3)),
        intrinsics=Intrinsics.from_focal_principal_point(camera_conventions="RDF", fl_x=300.0, fl_y=300.0, cx=319.5, cy=239.5, width=640, height=480),
        max_half_field_rad=max_half_field_rad,
    )


def _record(tmp_path: Path, cameras: dict[str, Fisheye62Parameters | PinholeParameters], legacy_radius: dict[str, float]) -> Path:
    """Write each camera's node and pinhole, and the legacy MSD radius on the given nodes, as dataforge does."""
    path: Path = tmp_path / "segment.rrd"
    with rr.RecordingStream("lens-field", recording_id="segment") as recording:
        recording.save(path)
        for entity, camera in cameras.items():
            rr.log(entity, rr.Transform3D(translation=[0.0, 0.0, 0.0], mat3x3=np.eye(3)), static=True, recording=recording)
            rr.log(f"{entity}/pinhole", PinholeWithDistortion.from_camera(camera), static=True, recording=recording)
        for entity, radius in legacy_radius.items():
            rr.log(entity, rr.AnyValues(distortion_valid_radius=radius), static=True, recording=recording)
    return path


def _read(path: Path, entities: list[str]) -> dict[str, CatalogCameraCalibration]:
    import rerun.chunk as rrc

    return read_camera_models_from_store(rrc.RrdReader(path).store(), entities, str(path))


def _static_table(tmp_path: Path) -> pa.Table:
    """The static table of one camera without a field limit, for tests that set the limit columns by hand."""
    import rerun.chunk as rrc

    path: Path = _record(tmp_path, {ENTITY: _fisheye("cam_00", None)}, {})
    return rrc.ChunkStore.from_chunks(list(rrc.RrdReader(path).stream())).reader(index=None).to_arrow_table()


def _with_column(table: pa.Table, column: str, batch: list[float | None], value_type: pa.DataType) -> pa.Table:
    """``table`` with ``column`` holding ``batch`` in its one row."""
    array: pa.Array = pa.array([batch], type=pa.list_(value_type))
    if column in table.column_names:
        return table.set_column(table.column_names.index(column), column, array)
    return table.append_column(column, array)


def _ray(theta_deg: float, azimuth_deg: float) -> list[float]:
    theta_rad: float = math.radians(theta_deg)
    azimuth_rad: float = math.radians(azimuth_deg)
    return [math.sin(theta_rad) * math.cos(azimuth_rad), math.sin(theta_rad) * math.sin(azimuth_rad), math.cos(theta_rad)]


def test_two_cameras_in_one_table_keep_their_own_limit_and_an_absent_one_stays_none(tmp_path: Path) -> None:
    cameras: dict[str, Fisheye62Parameters | PinholeParameters] = {
        "/world/rig_00/cam_00": _fisheye("cam_00", HALF_FIELD_RAD),
        "/world/rig_00/cam_01": _fisheye("cam_01", 1.2),
        "/world/rig_00/cam_02": _fisheye("cam_02", None),
    }
    models: dict[str, CatalogCameraCalibration] = _read(_record(tmp_path, cameras, {}), list(cameras))
    limits: dict[str, float | None] = {entity: model.pinhole.max_half_field_rad for entity, model in models.items()}
    assert limits == {"/world/rig_00/cam_00": HALF_FIELD_RAD, "/world/rig_00/cam_01": 1.2, "/world/rig_00/cam_02": None}  # float64: exact


def test_a_plain_pinhole_without_distortion_carries_its_limit_through_a_recording(tmp_path: Path) -> None:
    model: CatalogCameraCalibration = _read(_record(tmp_path, {ENTITY: _plain_pinhole("cam_00", 1.2)}, {}), [ENTITY])[ENTITY]
    assert model.distortion is None
    assert model.pinhole.max_half_field_rad == 1.2


def test_a_legacy_msd_radius_reads_as_its_angle(tmp_path: Path) -> None:
    model: CatalogCameraCalibration = _read(_record(tmp_path, {ENTITY: _fisheye("cam_00", None)}, {ENTITY: RPMAX}), [ENTITY])[ENTITY]
    angle_rad: float | None = model.pinhole.max_half_field_rad
    assert angle_rad is not None
    assert angle_rad == pytest.approx(math.atan(RPMAX), abs=1e-15)
    assert math.tan(angle_rad) == pytest.approx(RPMAX, rel=1e-15)


def test_the_component_wins_over_a_legacy_msd_radius_even_when_it_is_wider(tmp_path: Path) -> None:
    # 1.5 rad is wider than atan(RPMAX) ~ 1.219 rad: a reader that took the smaller of the two would return 1.219.
    model: CatalogCameraCalibration = _read(_record(tmp_path, {ENTITY: _fisheye("cam_00", 1.5)}, {ENTITY: RPMAX}), [ENTITY])[ENTITY]
    assert model.pinhole.max_half_field_rad == 1.5


@pytest.mark.parametrize("rpmax", [math.inf, 0.0, -1.0])
def test_a_legacy_radius_that_is_not_finite_and_positive_states_no_limit(rpmax: float, tmp_path: Path) -> None:
    table: pa.Table = _with_column(_static_table(tmp_path), LEGACY_COLUMN, [rpmax], pa.float64())
    assert camera_models_from_static_table(table, [ENTITY], "test")[ENTITY].pinhole.max_half_field_rad is None


@pytest.mark.parametrize(
    ("batch", "value_type"),
    [
        ([97.5], pa.float64()),  # degrees
        ([2 * math.pi], pa.float64()),
        ([0.0], pa.float64()),
        ([-0.1], pa.float64()),
        ([math.nan], pa.float64()),
        ([math.inf], pa.float64()),
        ([1.2], pa.float32()),
        ([1.2, 99.0], pa.float64()),
        ([1.2, None], pa.float64()),
        ([None], pa.float64()),
        ([], pa.float64()),
    ],
)
def test_a_malformed_component_is_refused_on_read_naming_its_column(batch: list[float | None], value_type: pa.DataType, tmp_path: Path) -> None:
    table: pa.Table = _with_column(_static_table(tmp_path), COLUMN, batch, value_type)
    with pytest.raises(ValueError, match="cam_00/pinhole:simplecv.components.MaxHalfFieldAngle"):
        camera_models_from_static_table(table, [ENTITY], "test")


@pytest.mark.parametrize("angle", [97.5, 2 * math.pi, math.radians(195.0), 0.0, -0.1, math.nan, math.inf])
def test_an_angle_outside_zero_to_pi_is_refused_when_it_is_made(angle: float) -> None:
    with pytest.raises(ValueError, match=r"\(0, pi\]"):
        MaxHalfFieldAngleBatch(angle)
    with pytest.raises(ValueError, match=r"\(0, pi\]"):
        PinholeWithDistortion(rr.Pinhole(focal_length=300.0, width=640, height=480), None, max_half_field_rad=angle)
    with pytest.raises(ValueError, match=r"\(0, pi\]"):
        _fisheye("bad", angle)
    with pytest.raises(ValueError, match=r"\(0, pi\]"):
        _plain_pinhole("bad", angle)


def test_pi_is_the_widest_limit_allowed() -> None:
    assert MaxHalfFieldAngleBatch(math.pi).as_arrow_array().to_pylist() == [math.pi]


ZERO_TERMS: tuple[float, ...] = (0.0,) * 8
TANGENTIAL: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0005, -0.0004)
TIGHT_FOLD: tuple[float, ...] = (-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
"""theta_d = theta - theta^3 folds at sqrt(1/3) rad, about 33.2 degrees."""


@pytest.mark.parametrize(
    ("coefficients", "max_half_field_rad", "theta_deg", "azimuth_deg", "accepted"),
    [
        (ZERO_TERMS, None, 95.0, 0.0, True),  # KB4: its domain runs past 90 degrees
        (ZERO_TERMS, HALF_FIELD_RAD, 95.0, 0.0, True),
        (ZERO_TERMS, None, 100.0, 45.0, True),  # pixel ~ (862, 862): inside the frame
        (ZERO_TERMS, HALF_FIELD_RAD, 100.0, 45.0, False),  # the cap drops it
        (TANGENTIAL, HALF_FIELD_RAD, 94.0, 0.0, False),  # Fisheye62: front hemisphere only; the wide cap does not widen it
        (TANGENTIAL, HALF_FIELD_RAD, 89.0, 0.0, True),
        (TIGHT_FOLD, HALF_FIELD_RAD, 40.0, 0.0, False),  # the fold (33.2 deg) wins over the 97.5 deg cap
        (TIGHT_FOLD, HALF_FIELD_RAD, 30.0, 0.0, True),
    ],
)
def test_the_field_follows_the_model_and_the_cap_only_narrows_it(
    coefficients: tuple[float, ...], max_half_field_rad: float | None, theta_deg: float, azimuth_deg: float, accepted: bool
) -> None:
    """The expected answers follow the lens viewer's rule (``contract.rs``): KB4 runs to its fold, up to pi; Fisheye62 runs to
    its fold, below pi/2; the stated limit cuts either. The checked grid and diagonal projections agree with ``project_fisheye62``."""
    camera: Fisheye62Parameters = _fisheye("cam", max_half_field_rad, coefficients)
    point: Float64[ndarray, "1 3"] = np.array([_ray(theta_deg, azimuth_deg)])
    pixels: Float64[ndarray, "1 2"] = project_fisheye62(point, camera)
    grid: Float64[ndarray, "1 1 1 2"] = project_kannala_brandt_grid(point[None], [camera])
    diagonal: Float64[ndarray, "1 1 2"] = project_kannala_brandt_diagonal(point[None], [camera])
    kept: Bool[ndarray, "3"] = np.array([np.isfinite(pixels).all(), np.isfinite(grid).all(), np.isfinite(diagonal).all()])
    assert kept.tolist() == [accepted] * 3
    if accepted:
        np.testing.assert_allclose(grid[0, 0], pixels, atol=1e-9)
        np.testing.assert_allclose(diagonal[0], pixels, atol=1e-9)


def test_a_95_degree_ray_lands_where_the_equidistant_model_puts_it() -> None:
    pixels: Float64[ndarray, "1 2"] = project_fisheye62(np.array([_ray(95.0, 0.0)]), _fisheye("cam", HALF_FIELD_RAD))
    np.testing.assert_allclose(pixels[0], [986.6794871794872, 499.5], atol=1e-9)  # 499.5 + 1000 * 95 / 195


@pytest.mark.parametrize(("max_half_field_rad", "kept"), [(None, [True, True]), (1.0, [True, False])])
def test_a_pinhole_limit_cuts_the_brown_conrady_projections_too(max_half_field_rad: float | None, kept: list[bool]) -> None:
    """A 1.0 rad (57.3 deg) limit keeps a 50 deg ray and drops a 60 deg one, though both land inside the 640 x 480 image."""
    camera: PinholeParameters = _plain_pinhole("cam", max_half_field_rad)
    camera.intrinsics = Intrinsics.from_focal_principal_point(camera_conventions="RDF", fl_x=150.0, fl_y=150.0, cx=319.5, cy=239.5, width=640, height=480)
    camera.compute_projection_matrix()
    points: Float64[ndarray, "1 2 3"] = np.array([[_ray(50.0, 0.0), _ray(60.0, 0.0)]])
    grid: Float64[ndarray, "1 1 2 2"] = project_brown_conrady_grid(points, [camera])
    diagonal: Float64[ndarray, "1 2 2"] = project_brown_conrady_diagonal(points, [camera])
    assert np.isfinite(grid[0, 0]).all(axis=1).tolist() == kept
    assert np.isfinite(diagonal[0]).all(axis=1).tolist() == kept
