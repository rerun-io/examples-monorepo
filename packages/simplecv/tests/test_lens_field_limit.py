"""The lens field limit (``simplecv.components.MaxHalfFieldAngle``): checked on write, read back typed, applied by projection."""

import math
from pathlib import Path

import numpy as np
import pytest

rr = pytest.importorskip("rerun", reason="rerun-sdk is required by this test module")

from simplecv.camera_parameters import Extrinsics, Fisheye62Parameters, Intrinsics, KannalaBrandtDistortion  # noqa: E402
from simplecv.catalog_calibration import CatalogCameraCalibration, read_camera_models_from_store  # noqa: E402
from simplecv.rerun_custom_types import CameraDistortion, MaxHalfFieldAngleBatch, PinholeWithDistortion  # noqa: E402
from simplecv.sensors.camera.fisheye62 import project_fisheye62, unproject_fisheye62  # noqa: E402

HALF_FIELD_RAD: float = 1.7016960206944713
"""97.5 degrees written out: TartanAir's 195 degree image circle."""
SCALE: float = 1000 / (2 * HALF_FIELD_RAD)
"""Pixels per radian of the 1000 px equidistant fisheye."""


def _fisheye(name: str, max_half_field_rad: float | None) -> Fisheye62Parameters:
    """TartanAir's zero-coefficient 195 degree equidistant fisheye, with or without its field limit."""
    return Fisheye62Parameters(
        name=name,
        extrinsics=Extrinsics(world_R_cam=np.eye(3), world_t_cam=np.zeros(3)),
        intrinsics=Intrinsics.from_focal_principal_point(camera_conventions="RDF", fl_x=SCALE, fl_y=SCALE, cx=499.5, cy=499.5, width=1000, height=1000),
        distortion=KannalaBrandtDistortion(k1=0.0, k2=0.0, k3=0.0, k4=0.0, k5=0.0, k6=0.0, p1=0.0, p2=0.0),
        max_half_field_rad=max_half_field_rad,
    )


def _read_back(tmp_path: Path, cameras: dict[str, Fisheye62Parameters], legacy_radius: dict[str, float]) -> dict[str, CatalogCameraCalibration]:
    import rerun.chunk as rrc

    path: Path = tmp_path / "segment.rrd"
    with rr.RecordingStream("lens-field", recording_id="segment") as recording:
        recording.save(path)
        for entity, camera in cameras.items():
            rr.log(entity, rr.Transform3D(translation=[0.0, 0.0, 0.0], mat3x3=np.eye(3)), static=True, recording=recording)
            rr.log(f"{entity}/pinhole", PinholeWithDistortion.from_camera(camera), static=True, recording=recording)
        for entity, radius in legacy_radius.items():
            rr.log(entity, rr.AnyValues(distortion_valid_radius=radius), static=True, recording=recording)
    return read_camera_models_from_store(rrc.RrdReader(path).store(), list(cameras), str(path))


def _ray(theta_deg: float, azimuth_deg: float) -> list[float]:
    theta, azimuth = math.radians(theta_deg), math.radians(azimuth_deg)
    return [math.sin(theta) * math.cos(azimuth), math.sin(theta) * math.sin(azimuth), math.cos(theta)]


def test_two_cameras_in_one_table_keep_their_own_limit_and_an_absent_one_stays_none(tmp_path: Path) -> None:
    cameras: dict[str, Fisheye62Parameters] = {
        "/world/rig_00/cam_00": _fisheye("cam_00", HALF_FIELD_RAD),
        "/world/rig_00/cam_01": _fisheye("cam_01", 1.2),
        "/world/rig_00/cam_02": _fisheye("cam_02", None),
    }
    models = _read_back(tmp_path, cameras, {})
    limits = {entity: model.distortion.max_half_field_rad for entity, model in models.items() if model.distortion is not None}
    assert limits == {"/world/rig_00/cam_00": HALF_FIELD_RAD, "/world/rig_00/cam_01": 1.2, "/world/rig_00/cam_02": None}  # float64: exact
    assert models["/world/rig_00/cam_00"].fisheye62().max_half_field_rad == HALF_FIELD_RAD


def test_a_legacy_msd_radius_reads_as_its_angle_and_the_component_wins_over_it(tmp_path: Path) -> None:
    rpmax: float = 2.7276372909545898  # MSD Reverb G2 cam0, basalt's rpmax: about 69.87 degrees
    cameras = {"/world/rig_00/cam_00": _fisheye("cam_00", None), "/world/rig_00/cam_01": _fisheye("cam_01", 1.0), "/world/rig_00/cam_02": _fisheye("cam_02", None)}
    models = _read_back(tmp_path, cameras, {"/world/rig_00/cam_00": rpmax, "/world/rig_00/cam_01": rpmax, "/world/rig_00/cam_02": 0.0})
    legacy = models["/world/rig_00/cam_00"].distortion
    assert legacy is not None and legacy.max_half_field_rad == pytest.approx(math.atan(rpmax), abs=1e-15)
    assert math.tan(legacy.max_half_field_rad) == pytest.approx(rpmax, rel=1e-15)
    explicit = models["/world/rig_00/cam_01"].distortion
    assert explicit is not None and explicit.max_half_field_rad == 1.0
    no_limit = models["/world/rig_00/cam_02"].distortion  # basalt: a non-positive rpmax means no limit
    assert no_limit is not None and no_limit.max_half_field_rad is None


@pytest.mark.parametrize("angle", [97.5, 2 * math.pi, math.radians(195.0), 0.0, -0.1, math.nan, math.inf])
def test_an_angle_outside_zero_to_pi_is_refused_on_write(angle: float) -> None:
    with pytest.raises(ValueError, match=r"\(0, pi\]"):
        MaxHalfFieldAngleBatch(angle)
    with pytest.raises(ValueError, match=r"\(0, pi\]"):
        CameraDistortion("kannala_brandt", np.zeros(8), max_half_field_rad=angle).as_component_batches()
    with pytest.raises(ValueError, match=r"\(0, pi\]"):
        _fisheye("bad", angle)


def test_pi_is_the_widest_limit_allowed() -> None:
    assert MaxHalfFieldAngleBatch(math.pi).as_arrow_array().to_pylist() == [math.pi]


def test_the_capped_camera_keeps_a_95_degree_ray_and_drops_a_100_degree_diagonal_both_ways(tmp_path: Path) -> None:
    models = _read_back(tmp_path, {"/world/rig_00/cam_00": _fisheye("cam_00", HALF_FIELD_RAD), "/world/rig_00/cam_01": _fisheye("cam_01", None)}, {})
    capped: Fisheye62Parameters = models["/world/rig_00/cam_00"].fisheye62()
    uncapped: Fisheye62Parameters = models["/world/rig_00/cam_01"].fisheye62()
    rays = np.array([_ray(95.0, 0.0), _ray(100.0, 45.0)])

    pixels = project_fisheye62(rays, capped)
    np.testing.assert_allclose(pixels[0], [499.5 + SCALE * math.radians(95.0), 499.5], atol=1e-9)  # 487.2 px off centre
    assert np.isnan(pixels[1]).all()  # 100 deg: past the image circle, though its pixel (~862, ~862) is inside the frame

    diagonal_pixel = 499.5 + SCALE * math.radians(100.0) / math.sqrt(2.0)
    back = unproject_fisheye62(np.array([pixels[0], [diagonal_pixel, diagonal_pixel]]), capped)
    np.testing.assert_allclose(back[0], rays[0], atol=1e-12)
    assert np.isnan(back[1]).all()

    # Without a stated limit the model's own domain (the front hemisphere) holds: neither ray projects.
    assert np.isnan(project_fisheye62(rays, uncapped)).all()
    assert np.isnan(unproject_fisheye62(np.array([pixels[0]]), uncapped)).all()


def test_unprojection_inverts_projection_inside_the_field_with_distortion() -> None:
    camera = _fisheye("cam_00", HALF_FIELD_RAD)
    camera.distortion = KannalaBrandtDistortion(k1=0.02, k2=-0.003, k3=0.0002, k4=0.0, k5=0.0, k6=0.0, p1=0.0005, p2=-0.0004)
    rays = np.array([_ray(theta, azimuth) for theta in (0.0, 10.0, 60.0, 89.0, 94.0) for azimuth in (45.0, 135.0, 250.0)])
    pixels = project_fisheye62(rays, camera)
    assert np.isfinite(pixels).all()  # diagonal azimuths keep the widened 94 deg rays inside the 1000 px frame
    back = unproject_fisheye62(pixels, camera)
    np.testing.assert_allclose(back, rays, atol=1e-9)
