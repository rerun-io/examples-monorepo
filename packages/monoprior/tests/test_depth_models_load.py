"""Every depth model that the comparison app offers loads and predicts, with the packages of this environment."""

import gc

import cv2
import numpy as np
import pytest
import torch
from jaxtyping import Float32, UInt8
from marigold_v2_assets import PHOTO_PATH, skip_unless_it_can_run

from monopriors.gradio_ui.depth_compare_ui import MODEL_NAMES, PREDICTOR_CONFIGS
from monopriors.models.metric_depth import MetricDepthPrediction
from monopriors.models.relative_depth import MarigoldV2RelativeConfig, RelativeDepthPrediction


@pytest.mark.integration
@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_of_the_app_loads_and_predicts(name: str) -> None:
    if not PHOTO_PATH.is_file():
        pytest.skip(f"{PHOTO_PATH} is missing (run _monoprior-download-single-image)")
    cuda: bool = torch.cuda.is_available()
    config = PREDICTOR_CONFIGS[name]
    if isinstance(config, MarigoldV2RelativeConfig):
        skip_unless_it_can_run(config.backend, config.precision)
    elif name.startswith("moge-v2") and not cuda:
        pytest.skip(f"{name} needs CUDA")
    gc.collect()
    image = cv2.imread(str(PHOTO_PATH))
    assert image is not None
    rgb: UInt8[np.ndarray, "h w 3"] = np.asarray(cv2.cvtColor(cv2.resize(image, (600, 400)), cv2.COLOR_BGR2RGB), dtype=np.uint8)
    predictor = config.setup(device="cuda" if cuda else "cpu")
    prediction = predictor(rgb, None)
    assert isinstance(prediction, MetricDepthPrediction | RelativeDepthPrediction)
    depth: Float32[np.ndarray, "h w"] = prediction.depth_meters if isinstance(prediction, MetricDepthPrediction) else prediction.depth
    assert depth.shape == rgb.shape[:2]
    assert (np.isfinite(depth) & (depth > 0.0)).mean() > 0.9  # a room: nearly every pixel has a surface
