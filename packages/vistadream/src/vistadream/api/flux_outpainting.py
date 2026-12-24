from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import tyro
from jaxtyping import UInt8
from monopriors.models.relative_depth import MoGeV1Predictor, RelativeDepthPrediction
from monopriors.rr_logging_utils import log_relative_pred
from numpy import ndarray
from PIL import Image
from simplecv.rerun_log_utils import RerunTyroConfig

from vistadream.api.single_img_pipeline import load_photo
from vistadream.ops.flux import FluxInpainting, FluxInpaintingConfig
from vistadream.resize_utils import Bordered, add_border, process_image


@dataclass
class FluxOutpaintingConfig:
    """
    Configuration for Flux Outpainting.
    """

    rr_config: RerunTyroConfig
    image_path: Path
    flux: Annotated[FluxInpaintingConfig, tyro.conf.arg(name="")] = field(default_factory=FluxInpaintingConfig)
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

    flux_inpainter: FluxInpainting = FluxInpainting(config.flux)

    photo: Image.Image = process_image(load_photo(config.image_path))
    canvas: Bordered = add_border(np.array(photo), config.expansion_percent / 2.0)
    rr.log(f"{pinhole_path}/input_image", rr.Image(canvas.rgb, color_model=rr.ColorModel.RGB))
    rr.log(f"{pinhole_path}/mask", rr.Image(canvas.border.astype(np.uint8) * 255, color_model=rr.ColorModel.L))

    outpainted: UInt8[ndarray, "h w 3"] = flux_inpainter(canvas.rgb, canvas.border)
    relative_pred: RelativeDepthPrediction = MoGeV1Predictor(device="cuda")(rgb=outpainted, K_33=None)
    log_relative_pred(parent_log_path, relative_pred, outpainted, depth_edge_threshold=0.01)
