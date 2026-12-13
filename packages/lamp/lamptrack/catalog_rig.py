"""Thin exoego:v2 catalog adapters for LAMP, backed by ``simplecv.catalog_calibration``."""

import numpy as np
from jaxtyping import Float64
from rerun.catalog import DatasetSelection
from simplecv.camera_parameters import Fisheye62Parameters, KannalaBrandtDistortion
from simplecv.catalog_calibration import CatalogCameraCalibration, RigPoses, camera_models_from_static_table
from simplecv.catalog_calibration import read_rig_poses as read_simplecv_rig_poses

TIMELINE = "video_time"
RIG = "world/rig_00"


def read_fisheye_camera(view: DatasetSelection, cam: str) -> Fisheye62Parameters:
    """Read one dataforge exoego:v2 camera whose extrinsics are ``cam_T_rig``."""
    entity: str = f"/{RIG}/{cam}"
    table = view.filter_contents([f"{entity}/**"]).reader(index=None).to_arrow_table()
    entry: CatalogCameraCalibration = camera_models_from_static_table(table, [entity], cam)[entity]
    if entry.distortion is None or entry.distortion.model != "kannala_brandt":
        got: str | None = None if entry.distortion is None else entry.distortion.model
        raise ValueError(f"{RIG}/{cam}/pinhole: expected kannala_brandt distortion, got {got!r}")
    c: Float64[np.ndarray, " n"] = entry.distortion.coefficients
    return Fisheye62Parameters(
        name=entry.node_name or entry.pinhole.name,
        extrinsics=entry.pinhole.extrinsics,
        intrinsics=entry.pinhole.intrinsics,
        distortion=KannalaBrandtDistortion(
            k1=float(c[0]), k2=float(c[1]), k3=float(c[2]), k4=float(c[3]), k5=float(c[4]), k6=float(c[5]), p1=float(c[6]), p2=float(c[7])
        ),
    )


def read_rig_poses(view: DatasetSelection) -> tuple[np.ndarray, Float64[np.ndarray, "n 4 4"]]:
    """Read temporal ``world_T_rig`` timestamps and poses from the SLAM layer."""
    poses: RigPoses = read_simplecv_rig_poses(view, f"/{RIG}", TIMELINE)
    if len(poses.t_ns) == 0:
        raise ValueError(f"{RIG} carries no temporal Transform3D — is the slam layer registered?")
    return poses.t_ns.astype("timedelta64[ns]"), poses.world_from_rig()


__all__ = ("RIG", "TIMELINE", "read_fisheye_camera", "read_rig_poses")
