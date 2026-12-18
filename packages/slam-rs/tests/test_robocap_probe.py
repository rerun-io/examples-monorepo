"""RoboCap calibration and recording geometry must agree.

The feed downsamples 1920x1080 images to 640x360 with matching intrinsics.
The probe refuses a calibration for another rig. Separate tests check
frameset matching, IMU pairing and camera selection.
"""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from jaxtyping import Float64
from numpy import ndarray

from slam_rs import _core
from slam_rs.apis.robocap_calibration import ROBOCAP_CALIBRATION_DIR
from slam_rs.catalog_feed import (
    CHILD_FROM_PARENT,
    CameraStatics,
    CatalogSegment,
    FeedOptions,
    camera_calib,
    open_segment,
    scale_principal_point,
)
from slam_rs.config import SlamConfig
from slam_rs.reference import Benchmarks, RobocapSession

ROBOCAP_KB4: tuple[tuple[float, float, float, float], ...] = (
    (0.06166616827249527, -0.0210909266024828, 0.0371633879840374, -0.013518619351089),
    (0.07725944370031357, -0.06258341670036316, 0.08006518334150314, -0.02879575826227665),
    (0.05310669541358948, 0.017954021692276, -0.00536160776391625, 0.00056962034432217),
    (0.07467304170131683, 0.0116525636985898, -0.00467674527317286, 0.00134803401306272),
)
"""Each fed camera's KB4 coefficients as the recording carries them; no downscale touches them."""
ROBOCAP_IMU_T_CAM: tuple[tuple[float, ...], ...] = (
    (0.03477445441432928, 0.00997360635818159, -0.0064599738573613)
    + (-0.9994690418243408, 0.00405994756147265, 0.03232910111546516)
    + (0.03183514997363091, -0.08968588709831238, 0.9954611659049988)
    + (0.0069409841671586, 0.9959618449211121, 0.089509017765522),
    (-0.05141922995087802, 0.0107788254374653, -0.00630683517106816)
    + (-0.999871015548706, -0.01601020060479641, -0.0012666096445173)
    + (-0.00030042274738662, -0.06020709872245789, 0.9981858730316162)
    + (-0.01605741493403912, 0.998057484626770, 0.06019452586770058),
    (0.11399778805101912, -0.08575139322056138, 0.01508625718898565)
    + (0.02437430433928967, -0.10791313648223877, 0.9938614964485168)
    + (0.9846004247665405, 0.17474322021007538, -0.00517362076789141)
    + (-0.17311225831508636, 0.9786825776100159, 0.11051056534051895),
    (-0.12514879125479297, -0.09818661029737424, 0.00357639240882723)
    + (0.02767287567257881, 0.09491033107042313, -0.9951010942459106)
    + (-0.9824655652046204, 0.1861988753080368, -0.00956229493021965)
    + (0.18437914550304413, 0.9779171943664551, 0.09839878976345062),
)
"""Each fed camera's ``imu_T_cam`` as the recording gives it: translation, then the rotation row by row.

Frozen from session 15 the way the intrinsics above are, so the cross-check is
read against the rig rather than against the file it is checking.
"""


def imu_T_cam(camera: int) -> Float64[ndarray, "4 4"]:
    """One fed camera's pose in the IMU frame, from :data:`ROBOCAP_IMU_T_CAM`."""
    pose: Float64[ndarray, "4 4"] = np.eye(4)
    pose[:3, 3] = ROBOCAP_IMU_T_CAM[camera][:3]
    pose[:3, :3] = np.array(ROBOCAP_IMU_T_CAM[camera][3:]).reshape(3, 3)
    return pose


def robocap_statics(
    fx: float = 636.4360961914062,
    fy: float = 634.7124633789062,
    cx: float = 956.2034301757812,
    cy: float = 525.4381103515625,
    camera: int = 0,
) -> CameraStatics:
    """One RoboCap camera's statics as the recording carries them: native 1920x1080, KB4.

    Args:
        fx: Focal length along image x, native pixels.
        fy: Focal length along image y, native pixels.
        cx: Principal point x, native pixels.
        cy: Principal point y, native pixels.
        camera: Which fed camera's frozen distortion and extrinsics to carry.

    Returns:
        The statics as :func:`slam_rs.catalog_feed.read_camera_statics` reads them:
        column-major matrices and the ``ChildFromParent`` relation, so the stored
        transform is ``cam_T_imu`` and the feed inverts it.
    """
    cam_T_imu: Float64[ndarray, "4 4"] = np.linalg.inv(imu_T_cam(camera))
    return CameraStatics(
        distortion_model="kannala_brandt",
        distortion_coefficients=np.array([*ROBOCAP_KB4[camera], 0.0, 0.0, 0.0, 0.0]),
        image_from_camera=np.array([fx, 0.0, 0.0, 0.0, fy, 0.0, cx, cy, 1.0]),
        resolution_wh=np.array([1920.0, 1080.0]),
        transform_mat3x3=cam_T_imu[:3, :3].reshape(-1, order="F"),
        transform_translation=cam_T_imu[:3, 3],
        transform_relation=CHILD_FROM_PARENT,
        distortion_valid_radius=None,
        rolling_shutter_readout_s=None,
    )


# --- the downscale, on both the frames and the intrinsics --------------------


@pytest.mark.golden
def test_downscaling_the_recording_reproduces_basalts_own_calibration(settings: SlamConfig) -> None:
    """Recording statics at downscale three must match the cap's checked-in 640x360 calibration.
    The test statics are Cap A's Kalibr rig, taken apart and scaled by the feed's own path.
    """
    document: Path = settings.package_root / ROBOCAP_CALIBRATION_DIR / f"{settings.robocap.device_id}.json"
    basalt: _core.Calibration = _core.Calibration.from_json(document.read_text())
    assert list(basalt.resolution) == [(640, 360)] * 4

    calib = camera_calib(0, robocap_statics(), 3)
    assert (calib.width, calib.height) == (640, 360)
    written = json.loads(basalt.to_json())["value0"]["intrinsics"][0]["intrinsics"]
    assert calib.fx == pytest.approx(written["fx"], abs=1e-3)
    assert calib.cx == pytest.approx(written["cx"], abs=1e-3)
    assert calib.cy == pytest.approx(written["cy"], abs=1e-3)
    # KB4's coefficients are resolution-invariant, so they are not scaled.
    assert calib.distortion.tolist() == pytest.approx([written[f"k{index}"] for index in (1, 2, 3, 4)], abs=1e-6)


def test_the_principal_point_scales_by_the_pixel_centre() -> None:
    """`(c + 0.5) / d - 0.5`, not `c / d`: the converter's convention, and half a pixel apart."""
    assert scale_principal_point(999.4402, 2) == pytest.approx(499.4701)
    assert scale_principal_point(999.4402, 3) == pytest.approx(332.8134, abs=1e-4)
    assert scale_principal_point(999.4402, 1) == 999.4402


def test_a_downscale_below_one_is_refused() -> None:
    with pytest.raises(ValueError, match="downscale must be at least 1"):
        camera_calib(0, robocap_statics(), 0)


def test_a_downscale_that_leaves_no_frame_is_refused() -> None:
    """A downscale past the frame's own width gives a camera zero pixels wide.

    ``decode_gray`` clamps its target to one pixel, so the calibration and the
    frames would disagree about the size of the image the estimator is given.
    """
    with pytest.raises(ValueError, match=r"downscale 2000 leaves nothing of the 1920x1080 frame"):
        camera_calib(0, robocap_statics(), 2000)


# --- the real rig, behind `integration` ---------------------------------------------


@pytest.mark.integration
def test_the_feed_opens_the_real_robocap_rig(benchmarks: Benchmarks, settings: SlamConfig, require_catalog_segment: Callable[[str, str], None]) -> None:
    """Read four of six cameras at 640x360 with matched clocks and paired IMU.
    This whole-feed integration test needs the catalog's ``robocap`` dataset and is marked integration.
    """
    session: RobocapSession = benchmarks.robocap.session("s00000015")
    require_catalog_segment("robocap", session.segment_id)
    with open_segment(
        CatalogSegment(settings.catalog_url, "robocap", session.segment_id),
        options=FeedOptions(camera_names=settings.robocap.cameras, downscale=settings.robocap.downscale),
    ) as feed:
        assert feed.camera_positions == (0, 1, 4, 5)
        assert feed.rig_cameras == 6
        # The feed keeps the caller's choices as given, so what the settings say and what the feed does are one
        # statement.
        assert feed.options == FeedOptions(camera_names=settings.robocap.cameras, downscale=settings.robocap.downscale)
        assert [(camera.width, camera.height) for camera in feed.cameras] == [(640, 360)] * 4
        assert all(camera.model == "kb4" for camera in feed.cameras)
        assert all(len(camera.distortion) == 4 for camera in feed.cameras)
        # Check frameset count and exact nanosecond timestamps.
        assert len(feed.frame_t_ns) == 1588

        frameset = next(feed.framesets())
        assert int(frameset.t_ns) == 70_258_640_500 + 14_902_432
        assert not feed.has_ground_truth
        assert [image.shape for image in frameset.images] == [(360, 640)] * 4
        assert len(frameset.imu) > 0
        assert frameset.ground_truth is None
        # video_time is the device clock here, so the export adds nothing to it.
        assert feed.export_offset_ns == 0
