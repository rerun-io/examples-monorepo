from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import UInt8
from monopriors.models.relative_depth import MoGeV1Predictor, RelativeDepthPrediction
from monopriors.rr_logging_utils import log_relative_pred
from numpy import ndarray
from PIL import Image
from simplecv.rerun_log_utils import RerunTyroConfig

from vistadream.api.single_img_pipeline import load_photo
from vistadream.ops.flux import FluxInpainting, FluxInpaintingConfig
from vistadream.resize_utils import add_border_and_mask, process_image


@dataclass
class FluxOutpaintingConfig:
    """
    Configuration for Flux Outpainting.
    """

    rr_config: RerunTyroConfig
    image_path: Path
    offload: bool = True
    num_steps: int = 25
    guidance: float = 30.0
    expansion_percent: float = 0.2


def main(config: FluxOutpaintingConfig) -> None:
    """
    Main function to run the Flux Outpainting process.
    """
    parent_log_path: Path = Path("/world")
    cam_log_path: Path = parent_log_path / "camera"
    pinhole_path: Path = cam_log_path / "pinhole"

    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                contents=[
                    "+ $origin/**",
                    f"- {pinhole_path}/mask",
                    f"- {pinhole_path}/confidence",
                    f"- {pinhole_path}/confidence_mask",
                ]
            ),
            rrb.Grid(
                rrb.Spatial2DView(
                    origin=f"{pinhole_path}/mask",
                ),
                rrb.Spatial2DView(
                    origin=f"{pinhole_path}/input_image",
                ),
                rrb.Spatial2DView(
                    origin=f"{pinhole_path}/image",
                ),
                rrb.Spatial2DView(
                    origin=f"{pinhole_path}/depth",
                ),
            ),
        ),
        collapse_panels=True,
    )
    rr.send_blueprint(blueprint=blueprint)
    rr.set_time("time", sequence=0)
    rr.log("/", rr.ViewCoordinates.RDF, static=True)

    flux_inpainter: FluxInpainting = FluxInpainting(
        FluxInpaintingConfig(offload=config.offload, num_steps=config.num_steps, guidance=config.guidance)
    )

    photo: Image.Image = process_image(load_photo(config.image_path))
    per_side: float = config.expansion_percent / 2.0
    canvas, mask = add_border_and_mask(photo, zoom_left=per_side, zoom_right=per_side, zoom_up=per_side, zoom_down=per_side)
    rr.log(f"{pinhole_path}/input_image", rr.Image(canvas, color_model=rr.ColorModel.RGB))
    rr.log(f"{pinhole_path}/mask", rr.Image(mask, color_model=rr.ColorModel.L))

    outpainted: UInt8[ndarray, "h w 3"] = np.array(flux_inpainter(rgb_hw3=np.array(canvas), mask=np.array(mask)).convert("RGB"))
    relative_pred: RelativeDepthPrediction = MoGeV1Predictor(device="cuda")(rgb=outpainted, K_33=None)
    log_relative_pred(parent_log_path, relative_pred, outpainted, depth_edge_threshold=0.01)
