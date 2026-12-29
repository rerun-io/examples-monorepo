"""Registry and public contract for calibrated multi-camera rig depth."""

from typing import TYPE_CHECKING

import tyro

from monopriors.models.rig_depth.base_rig_depth import BaseRigDepthPredictor, BaseRigDepthPredictorConfig, RigDepthPrediction, unproject
from monopriors.models.rig_depth.dmap_rig import DistortedRigDepthPrediction, DMapRigConfig, DMapRigDepthPredictor
from monopriors.models.rig_depth.rays import camera_type, unit_rays
from monopriors.models.rig_depth.static_background import (
    StaticBackgroundResult,
    apply_persistent_background,
    compute_motion_mask,
    estimate_static_background,
)
from monopriors.models.rig_depth.undistort import (
    DistortedCamera,
    DistortionModelName,
    UndistortedRigViews,
    remap_depth_to_original,
    undistort_rig_views,
)
from monopriors.models.rig_depth.xlens import XLensConfig, XLensPredictor
from monopriors.models.rig_depth.xlens_trt import XLensTrtConfig, XLensTrtPredictor

rig_depth_predictor_defaults: dict[str, BaseRigDepthPredictorConfig] = {
    "xlens": XLensConfig(),
    "xlens-trt": XLensTrtConfig(),
    "dmap": DMapRigConfig(),
}

if TYPE_CHECKING:
    RigDepthPredictorUnion = BaseRigDepthPredictorConfig
else:
    RigDepthPredictorUnion = tyro.extras.subcommand_type_from_defaults(rig_depth_predictor_defaults, prefix_names=False)

AnnotatedRigDepthPredictorUnion = tyro.conf.OmitSubcommandPrefixes[RigDepthPredictorUnion]

__all__: list[str] = [
    "AnnotatedRigDepthPredictorUnion",
    "BaseRigDepthPredictor",
    "BaseRigDepthPredictorConfig",
    "DMapRigConfig",
    "DMapRigDepthPredictor",
    "DistortedCamera",
    "DistortedRigDepthPrediction",
    "DistortionModelName",
    "RigDepthPrediction",
    "RigDepthPredictorUnion",
    "StaticBackgroundResult",
    "UndistortedRigViews",
    "XLensConfig",
    "XLensPredictor",
    "XLensTrtConfig",
    "XLensTrtPredictor",
    "apply_persistent_background",
    "camera_type",
    "compute_motion_mask",
    "estimate_static_background",
    "remap_depth_to_original",
    "rig_depth_predictor_defaults",
    "undistort_rig_views",
    "unit_rays",
    "unproject",
]
