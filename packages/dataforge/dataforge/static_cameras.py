"""Fixed cameras calibrated in world metres, with or without the Vicon radial lens: one static rig per camera.

Shared by the datasets that MPI records with IOI cameras (MAMMA, MammaSyn's renders, MOYO).
"""

from dataclasses import dataclass

import numpy as np
import rerun as rr
from jaxtyping import Float64
from numpy import ndarray
from serde import serde
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters
from simplecv.sensors.camera.vicon_radial import VICON_RADIAL_MODEL, ViconRadialLens

from dataforge import projections, schema
from dataforge.logging_toolkit import log_camera_node, log_camera_source, log_rig_node
from dataforge.video_encoding import AV1_CQ, AV1_GOP, halvings


@serde
@dataclass(frozen=True, slots=True)
class StaticCamera:
    """One fixed camera of one sequence, in the release's native pixel grid."""

    name: str
    """The release's camera name (``IOI_XX``, an iPhone's ``A001``, ``YOGI_Cam_XX``)."""
    K: Float64[ndarray, "3 3"]
    """Intrinsics, native pixels."""
    cam_T_world: Float64[ndarray, "4 4"]
    """World to camera (OpenCV axes), metres."""
    width: int
    """Native image width, pixels."""
    height: int
    """Native image height, pixels (portrait cameras upright)."""
    lens: ViconRadialLens | None
    """The Vicon radial lens (``native_wh`` is ``(width, height)``); None for a camera without one."""

    @property
    def world_T_cam(self) -> Float64[ndarray, "4 4"]:
        return np.linalg.inv(self.cam_T_world)

    def project_cam(self, points_cam: Float64[ndarray, "n 3"]) -> Float64[ndarray, "n 2"]:
        """Camera-frame points to native image pixels through the pinhole and lens; points behind the camera are NaN."""
        depth: Float64[ndarray, "n 1"] = points_cam[:, 2:]
        pinhole: Float64[ndarray, "n 2"] = (points_cam @ self.K.T)[:, :2] / np.where(depth > 0, depth, np.nan)
        return pinhole if self.lens is None else self.lens.distort(pinhole)

    def project(self, points: Float64[ndarray, "n 3"]) -> Float64[ndarray, "n 2"]:
        """World points to native image pixels through the pinhole and the lens; points behind the camera are NaN."""
        return self.project_cam(points @ self.cam_T_world[:3, :3].T + self.cam_T_world[:3, 3])


def stored_size(width: int, height: int) -> tuple[int, int]:
    """The size a camera's video is stored at: halved until it has at most ``MAX_STORED_PIXELS``."""
    count: int = halvings(width, height)
    return width >> count, height >> count


def stored_projection(camera: StaticCamera) -> projections.ProjectionCamera:
    """The camera's pose and full lens in stored-image pixels (no image-bounds clip)."""
    scale: float = stored_size(camera.width, camera.height)[0] / camera.width
    return projections.ProjectionCamera(
        pose=projections.StaticPose(cam_T_world=camera.cam_T_world),
        lens=projections.CallableLens(lambda points_cam: camera.project_cam(points_cam) * scale, size=None),
    )


def pinhole(camera: StaticCamera, width: int, height: int) -> PinholeParameters:
    """The camera's pinhole (K and pose) at its stored size; the Vicon lens is not part of a Rerun pinhole."""
    scale: float = width / camera.width
    world_T_cam: Float64[ndarray, "4 4"] = camera.world_T_cam
    return PinholeParameters(
        name=camera.name,
        extrinsics=Extrinsics(world_R_cam=world_T_cam[:3, :3], world_t_cam=world_T_cam[:3, 3]),
        intrinsics=Intrinsics.from_focal_principal_point(
            camera_conventions="RDF",
            fl_x=float(camera.K[0, 0]) * scale,
            fl_y=float(camera.K[1, 1]) * scale,
            cx=float(camera.K[0, 2]) * scale,
            cy=float(camera.K[1, 2]) * scale,
            width=width,
            height=height,
        ),
    )


def log_cameras(
    recording: rr.RecordingStream, cameras: list[StaticCamera], frustum_m: float, *, first_rig: int
) -> tuple[list[str], list[tuple[int, int] | None]]:
    """One rig per camera from ``rig_<first_rig>`` (pinhole at the stored size, the Vicon lens as data where there is one); returns
    each camera's resolution summary and its rescale (None when stored native)."""
    resolutions: list[str] = []
    rescales: list[tuple[int, int] | None] = []
    for rig, camera in enumerate(cameras, start=first_rig):
        size: tuple[int, int] = stored_size(camera.width, camera.height)
        rescale: tuple[int, int] | None = None if size == (camera.width, camera.height) else size
        rescales.append(rescale)
        log_rig_node(recording, rig, reference=None, num_cameras=1, name=camera.name, kind="exo")
        log_camera_node(
            recording,
            rig,
            0,
            pinhole(camera, *size),
            name=camera.name,
            kind="rgb",
            image_plane_distance=frustum_m,
            camera_model="pinhole" if camera.lens is None else VICON_RADIAL_MODEL,
        )
        if camera.lens is not None:  # native pixels: u = c + d (1 + k1 r^2 + k2 r^4 + k3 r^6); simplecv.catalog_calibration.read_lens reads it
            rr.log(
                schema.cam_path(rig, 0),
                rr.AnyValues().with_component_from_data(VICON_RADIAL_MODEL, np.concatenate([camera.lens.centre, camera.lens.radial])),
                static=True,
                recording=recording,
            )
        resolutions.append(
            log_camera_source(
                recording,
                rig,
                0,
                name=camera.name,
                source_width=camera.width,
                source_height=camera.height,
                stored_width=None if rescale is None else rescale[0],
                stored_height=None if rescale is None else rescale[1],
                video_codec="av1",
                cq=AV1_CQ,
                gop=AV1_GOP,
            )
        )
    return resolutions, rescales
