"""Multi-view geometry prediction node.

Provides a self-contained API for running a multi-view geometry predictor
(VGGT, gravity-aligned G3T, looped LoopMap, DMap, or MapAnything) to produce oriented camera
poses, depths, confidences, and intrinsics from a list of RGB images.
This is the first node in the multi-view calibration pipeline.

The network genuinely takes a list — it processes all views jointly to
produce consistent multi-view geometry. This is the only node where list
input matches the network's actual contract.

Also provides a CLI entry point (``main``) for standalone usage with tyro.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

import numpy as np
from jaxtyping import UInt8
from numpy import ndarray
from simplecv.rerun_log_utils import RerunTyroConfig

from monopriors.models.multiview.multiview_model import MultiviewPred, robust_filter_confidences
from monopriors.models.multiview.multiview_predictor import (
    CenterMethod,
    ImagePreprocessingMode,
    MultiviewPredictor,
    MultiviewPredictorConfig,
)

MAX_POINT_CLOUD_POINTS: Final[int] = 150_000
"""Points of the calibration's cloud, from which it also takes the bounds of its mesh."""
MAX_SCENE_POINTS: Final[int] = 1_000_000
"""Points of the scene that the viewer shows. It copies them to the GPU on every frame, so their number sets the frame rate."""


@dataclass(frozen=True, slots=True)
class MultiviewGeometryConfig:
    """Configuration for multi-view geometry prediction."""

    keep_top_percent: int | float = 30.0
    """Percentage of high-confidence pixels retained after filtering.
    Value in [1, 100]; e.g. 30 keeps the top 30% and uses up to 30% of the
    bounded point-cloud budget. A backend without confidence (LoopMap, DMap) keeps
    its valid pixels and only the point-cloud budget changes."""
    preprocessing_mode: ImagePreprocessingMode = "pad"
    """Image preprocessing strategy for this inference run; no effect with dmap, which reads the photos themselves, and mapanything, which crops them to their mean shape."""
    center_method: CenterMethod = "none"
    """How to center canonicalized camera poses after backend inference."""
    verbose: bool = False
    """Emit per-camera detail logging when True."""

    def __post_init__(self) -> None:
        if not 1 <= self.keep_top_percent <= 100:
            raise ValueError(f"keep_top_percent must be in [1, 100], got {self.keep_top_percent}")

    @property
    def point_cloud_budget(self) -> int:
        """Maximum point count after confidence filtering."""
        return max(1, round(MAX_POINT_CLOUD_POINTS * float(self.keep_top_percent) / 100.0))

    @property
    def scene_point_budget(self) -> int:
        """Points of the scene in the viewer."""
        return max(1, round(MAX_SCENE_POINTS * float(self.keep_top_percent) / 100.0))


@dataclass
class MultiviewGeometryResult:
    """Output of multi-view geometry prediction."""

    mv_pred_list: list[MultiviewPred]
    """Oriented multi-view predictions (poses, depths, confidences, intrinsics)."""
    depth_confidences: list[UInt8[ndarray, "H W"]]
    """Binary masks (0 or 255) of the pixels kept for geometry (``depth_keep_mask``): the top confidence
    percentile within the backend's valid pixels, or, for a backend without confidence (LoopMap, DMap), every
    valid pixel."""


def depth_keep_mask(mv_pred: MultiviewPred, *, keep_top_percent: int | float) -> UInt8[ndarray, "H W"]:
    """Binary mask (0 or 255) of the pixels to keep: the top confidence percentile within the backend's valid pixels.

    Without a confidence map no percentile is taken: every valid pixel is kept.
    """
    mask: UInt8[ndarray, "H W"] = (
        np.full(mv_pred.depth_map.shape, 255, dtype=np.uint8)
        if mv_pred.confidence_mask is None
        else robust_filter_confidences(mv_pred.confidence_mask, keep_top_percent=keep_top_percent)
    )
    if mv_pred.valid_mask is not None:
        mask[~mv_pred.valid_mask] = 0
    return mask


def run_multiview_geometry(
    *,
    rgb_list: list[UInt8[ndarray, "H W 3"]],
    multiview_predictor: MultiviewPredictor,
    config: MultiviewGeometryConfig,
) -> MultiviewGeometryResult:
    """Run multi-view geometry prediction.

    Runs the selected backend on all views jointly, canonicalizes the resulting poses,
    and computes the masks of pixels to keep (``depth_keep_mask``).

    Args:
        rgb_list: Ordered RGB frames across cameras.
        multiview_predictor: Pre-initialised backend-neutral predictor.
        config: Geometry prediction configuration.

    Returns:
        MultiviewGeometryResult with oriented predictions and confidence masks.
    """
    mv_pred_list: list[MultiviewPred] = multiview_predictor(
        rgb_list,
        preprocessing_mode=config.preprocessing_mode,
        center_method=config.center_method,
    )

    depth_confidences: list[UInt8[ndarray, "H W"]] = [
        depth_keep_mask(mv_pred, keep_top_percent=config.keep_top_percent) for mv_pred in mv_pred_list
    ]

    return MultiviewGeometryResult(
        mv_pred_list=mv_pred_list,
        depth_confidences=depth_confidences,
    )


@dataclass
class MultiviewGeometryCLIConfig:
    """CLI configuration for multi-view geometry prediction."""

    rr_config: RerunTyroConfig
    """Rerun logging configuration."""
    image_dir: Path = Path("data/examples/multiview/car_landscape_12")
    """Directory containing input images."""
    predictor_config: MultiviewPredictorConfig = field(default_factory=MultiviewPredictorConfig)
    """Model construction configuration."""
    geometry_config: MultiviewGeometryConfig = field(default_factory=lambda: MultiviewGeometryConfig(verbose=True))
    """Multi-view geometry prediction configuration."""


def main(config: MultiviewGeometryCLIConfig) -> None:
    """CLI entry point for multi-view geometry prediction with Rerun visualization."""
    import rerun as rr
    import rerun.blueprint as rrb

    from monopriors.apis.multiview_calibration import (
        PARENT_LOG_PATH,
        SUPPORTED_IMAGE_EXTENSIONS,
        load_rgb_images,
    )
    from monopriors.rr_logging_utils import log_multiview_scene

    # Load images
    image_paths: list[Path] = []
    for ext in SUPPORTED_IMAGE_EXTENSIONS:
        image_paths.extend(config.image_dir.glob(f"*{ext}"))
    image_paths = sorted(image_paths)
    assert len(image_paths) > 0, f"No images found in {config.image_dir}"
    rgb_list: list[UInt8[ndarray, "H W 3"]] = load_rgb_images(image_paths)

    # Init predictor
    multiview_predictor: MultiviewPredictor = MultiviewPredictor(config.predictor_config)

    # Run geometry
    result: MultiviewGeometryResult = run_multiview_geometry(
        rgb_list=rgb_list,
        multiview_predictor=multiview_predictor,
        config=config.geometry_config,
    )

    # Setup Rerun blueprint
    from monopriors.gradio_ui.multiview_geometry_ui import create_multiview_blueprint

    final_view: rrb.ContainerLike = create_multiview_blueprint(parent_log_path=PARENT_LOG_PATH, num_images=len(rgb_list))
    blueprint: rrb.Blueprint = rrb.Blueprint(final_view, collapse_panels=True)
    rr.send_blueprint(blueprint=blueprint)
    rr.log(f"{PARENT_LOG_PATH}", rr.ViewCoordinates.RFU, static=True)

    log_multiview_scene(
        PARENT_LOG_PATH,
        result.mv_pred_list,
        result.depth_confidences,
        point_budget=config.geometry_config.scene_point_budget,
        pictures=True,
    )
