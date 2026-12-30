"""Pixel rays of the lens models against simplecv's projections."""

import numpy as np
import pytest
from jaxtyping import Float64
from numpy import ndarray
from simplecv.camera_parameters import BrownConradyDistortion, Extrinsics, Fisheye62Parameters, Intrinsics, KannalaBrandtDistortion, PinholeParameters
from simplecv.catalog_calibration import CatalogCameraCalibration, CatalogDistortion

from posekit.multiview_people.lens import camera_from_catalog, unproject_pixels

POSE = Extrinsics(cam_R_world=np.eye(3), cam_t_world=np.zeros(3))
INTRINSICS: Intrinsics = Intrinsics.from_focal_principal_point(camera_conventions="RDF", fl_x=880.0, fl_y=870.0, cx=950.0, cy=545.0, width=1920, height=1080)
POINTS: Float64[ndarray, "n 3"] = np.array([[x, y, 2.0] for x in (-1.2, 0.0, 0.7) for y in (-0.6, 0.1, 0.5)])


def _angle_deg(rays: Float64[ndarray, "n 3"], points: Float64[ndarray, "n 3"]) -> float:
    cosine: Float64[ndarray, "n"] = (rays * points).sum(axis=1) / np.linalg.norm(rays, axis=1) / np.linalg.norm(points, axis=1)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).max())


def _brown(lens: BrownConradyDistortion) -> Float64[ndarray, "n 2"]:
    import cv2

    k_matrix: Float64[ndarray, "3 3"] = np.asarray(INTRINSICS.k_matrix, dtype=np.float64)
    return cv2.projectPoints(POINTS, np.zeros(3), np.zeros(3), k_matrix, np.array([lens.k1, lens.k2, lens.p1, lens.p2, lens.k3]))[0].reshape(-1, 2)


def _fisheye(lens: KannalaBrandtDistortion) -> Float64[ndarray, "n 2"]:
    rho: Float64[ndarray, "n"] = np.hypot(POINTS[:, 0], POINTS[:, 1])
    theta: Float64[ndarray, "n"] = np.arctan2(rho, POINTS[:, 2])
    bent: Float64[ndarray, "n"] = theta + lens.k1 * theta**3 + lens.k2 * theta**5 + lens.k3 * theta**7 + lens.k4 * theta**9
    return POINTS[:, :2] * (bent / np.maximum(rho, 1e-12))[:, None] * np.array([880.0, 870.0]) + np.array([950.0, 545.0])


def test_rays_undo_each_lens() -> None:
    """Projected points come back as rays through the points."""
    brown = BrownConradyDistortion(k1=0.12, k2=-0.21, p1=0.001, p2=-0.0005, k3=0.07)
    fisheye = KannalaBrandtDistortion(k1=0.04, k2=0.01, k3=-0.008, k4=0.002)
    plain: Float64[ndarray, "n 2"] = POINTS[:, :2] / POINTS[:, 2:] * np.array([880.0, 870.0]) + np.array([950.0, 545.0])
    assert _angle_deg(unproject_pixels(PinholeParameters("a", POSE, INTRINSICS), plain), POINTS) < 1e-3
    assert _angle_deg(unproject_pixels(PinholeParameters("a", POSE, INTRINSICS, distortion=brown), _brown(brown)), POINTS) < 0.02
    assert _angle_deg(unproject_pixels(Fisheye62Parameters("a", POSE, INTRINSICS, distortion=fisheye), _fisheye(fisheye)), POINTS) < 1e-3


def test_catalog_cameras_keep_their_lens_and_take_a_rig_pose() -> None:
    """A Kannala-Brandt node becomes a fisheye camera at the pose of the frame; an unknown lens is an error."""
    pinhole = PinholeParameters("rig_01_cam_00", POSE, INTRINSICS)
    pose: Float64[ndarray, "4 4"] = np.eye(4)
    pose[:3, 3] = [1.0, 2.0, 3.0]
    lens = CatalogDistortion("kannala_brandt", np.array([0.04, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    camera = camera_from_catalog(CatalogCameraCalibration(pinhole, lens), pose)
    assert isinstance(camera, Fisheye62Parameters) and camera.distortion is not None and camera.distortion.k1 == 0.04
    assert np.allclose(camera.extrinsics.world_T_cam, pose)
    with pytest.raises(ValueError, match="double_sphere"):
        camera_from_catalog(CatalogCameraCalibration(pinhole, CatalogDistortion("double_sphere", np.zeros(2))))
