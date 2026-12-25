"""All Marigold V2 outputs of one photo in Rerun: depth, see-through depth, normals, albedo and both point clouds."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Float32, UInt8
from simplecv.rerun_log_utils import RerunTyroConfig
from torch import Tensor

from monopriors.models.albedo import AlbedoPrediction, linear_to_srgb
from monopriors.models.albedo.marigold_v2 import pixels_to_albedo
from monopriors.models.marigold_v2 import (
    DEFAULT_BACKEND,
    DEFAULT_PRECISION,
    MARIGOLD_V2_OUTPUTS,
    MarigoldV2,
    MarigoldV2Backend,
    MarigoldV2Output,
    MarigoldV2Precision,
    shared_marigold_v2,
)
from monopriors.models.relative_depth import RelativeDepthPrediction
from monopriors.models.relative_depth.marigold_v2 import log_depths_to_relative
from monopriors.models.relative_depth.moge_v2 import moge_v2_geometry
from monopriors.models.surface_normal import SurfaceNormalPrediction
from monopriors.models.surface_normal.marigold_v2 import pixels_to_normal
from monopriors.rr_logging_utils import log_depth_map, normals_to_rgb, start_eye, surface_cloud, surface_mask


@dataclass
class MarigoldV2Config:
    """Configuration for the Marigold V2 demo."""

    rr_config: RerunTyroConfig
    """Rerun logging configuration."""
    image_path: Path = Path("data/examples/single-image/room.jpg")
    """Path to the input photo."""
    backend: MarigoldV2Backend = DEFAULT_BACKEND
    """``tensorrt`` is the fastest; its first use on a machine builds an engine for about 10 minutes. ``torch`` starts at once."""
    precision: MarigoldV2Precision = DEFAULT_PRECISION
    """``fp8`` is the faster one, ``nf4`` the arithmetic of the authors and the smaller one (``torch`` only)."""


@dataclass(slots=True)
class MarigoldV2Prediction:
    """All outputs of one photo; both depths share one scale and one camera."""

    depth: RelativeDepthPrediction
    """Depth that stops at glass."""
    see_through_depth: RelativeDepthPrediction
    """Depth of the scene behind glass."""
    normal: SurfaceNormalPrediction
    """Unit normals, x right, y down, z forward."""
    albedo: AlbedoPrediction
    """Linear RGB albedo."""


def predict_marigold_v2(model: MarigoldV2, rgb: UInt8[np.ndarray, "h w 3"], K_33: Float32[np.ndarray, "3 3"] | None = None) -> MarigoldV2Prediction:
    """Run every output on one photo; ``K_33`` is the camera in pixels, None to let MoGe-2 estimate it."""
    pixels: dict[MarigoldV2Output, Float32[Tensor, "3 h w"]] = model.predict_pixels(rgb, MARIGOLD_V2_OUTPUTS)
    depths: dict[MarigoldV2Output, RelativeDepthPrediction] = log_depths_to_relative(pixels, moge_v2_geometry(model.moge, rgb, K_33))
    return MarigoldV2Prediction(
        depth=depths["depth"],
        see_through_depth=depths["see_through_depth"],
        normal=pixels_to_normal(pixels["normals"]),
        albedo=pixels_to_albedo(pixels["albedo"]),
    )


def create_marigold_v2_blueprint(parent_log_path: Path, median_depth: float) -> rrb.Blueprint:
    """Both point clouds in tabs beside the photo and the four maps (matches ``log_marigold_v2_pred``)."""
    pinhole_path: Path = parent_log_path / "camera" / "pinhole"

    def cloud_view(name: str, output: str) -> rrb.Spatial3DView:
        return rrb.Spatial3DView(
            origin=f"{parent_log_path}",
            contents=[f"{pinhole_path}", f"{pinhole_path}/image", f"{parent_log_path}/{output}/**"],
            name=name,
            eye_controls=start_eye(median_depth),
        )

    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Tabs(cloud_view("3D depth", "depth"), cloud_view("3D see-through depth", "see_through_depth"), active_tab=0),
            rrb.Vertical(
                rrb.Spatial2DView(origin=f"{pinhole_path}/image", name="photo"),
                rrb.Horizontal(
                    rrb.Spatial2DView(origin=f"{pinhole_path}/depth", name="depth"),
                    rrb.Spatial2DView(origin=f"{pinhole_path}/see_through_depth", name="see-through depth"),
                ),
                rrb.Horizontal(
                    rrb.Spatial2DView(origin=f"{pinhole_path}/normals", name="normals"),
                    rrb.Spatial2DView(origin=f"{pinhole_path}/albedo", name="albedo"),
                ),
            ),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )


def log_marigold_v2_pred(parent_log_path: Path, pred: MarigoldV2Prediction, rgb_hw3: UInt8[np.ndarray, "h w 3"], jpeg_quality: int = 90) -> None:
    """Log the photo and its maps under ``camera/pinhole``, and one coloured point cloud for each depth beside it."""
    pinhole_path: Path = parent_log_path / "camera" / "pinhole"
    height, width, _ = rgb_hw3.shape
    K_33: Float32[np.ndarray, "3 3"] = pred.depth.K_33
    depths: dict[str, Float32[np.ndarray, "h w"]] = {"depth": pred.depth.depth, "see_through_depth": pred.see_through_depth.depth}
    finite: Float32[np.ndarray, "n"] = np.concatenate([depth[np.isfinite(depth)] for depth in depths.values()])
    near, median, far = (float(value) for value in np.percentile(finite, (2.0, 50.0, 98.0)))
    rr.send_blueprint(create_marigold_v2_blueprint(parent_log_path, median))

    rr.log(f"{parent_log_path}", rr.ViewCoordinates.RDF, static=True)
    rr.log(
        f"{pinhole_path}",
        rr.Pinhole(
            image_from_camera=K_33, width=width, height=height, camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.2 * median
        ),
        static=True,
    )
    pictures: dict[str, UInt8[np.ndarray, "h w 3"]] = {
        "image": rgb_hw3,
        "normals": normals_to_rgb(pred.normal.normal_hw3),
        "albedo": linear_to_srgb(pred.albedo.albedo_hw3),
    }
    for name, picture in pictures.items():
        rr.log(f"{pinhole_path}/{name}", rr.Image(picture).compress(jpeg_quality=jpeg_quality), static=True)

    for name, depth in depths.items():
        log_depth_map(pinhole_path / name, depth, depth_range=(near, far))
        rr.log(f"{parent_log_path}/{name}/point_cloud", surface_cloud(depth, K_33, rgb_hw3, surface_mask(depth)), static=True)


def marigold_v2_from_img(config: MarigoldV2Config) -> None:
    """Predict and log all outputs of one photo."""
    bgr_hw3: UInt8[np.ndarray, "h w 3"] | None = cv2.imread(str(config.image_path))
    if bgr_hw3 is None:
        raise FileNotFoundError(f"Failed to read image {config.image_path}")
    rgb_hw3: UInt8[np.ndarray, "h w 3"] = cv2.cvtColor(bgr_hw3, cv2.COLOR_BGR2RGB)
    model: MarigoldV2 = shared_marigold_v2("cuda", config.backend, config.precision)
    log_marigold_v2_pred(Path("world"), predict_marigold_v2(model, rgb_hw3), rgb_hw3)
