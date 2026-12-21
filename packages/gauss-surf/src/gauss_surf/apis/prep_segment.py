"""Prepare one segment without modifying the input catalog."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from monopriors.models.moge_v2 import DEFAULT_IMAGE_HW, MoGeV2TrtPredictor

from gauss_surf.apis import frame_selection, moge_normals, ultrawide_signals
from gauss_surf.catalog import DEFAULT_CATALOG_URL, DEFAULT_DATASET_NAME, SegmentReader
from gauss_surf.contracts import (
    FRAME_SELECTION_LAYER,
    LAYERS,
    MOGE_INFERENCE_BATCH_SIZE,
    MOGE_NORMALS_LAYER,
    PROMPTDA_LAYER,
    ULTRAWIDE_DEPTH_LAYER,
    ULTRAWIDE_NORMALS_LAYER,
)


@dataclass(frozen=True, slots=True)
class Config:
    """Local preparation from a segment with a registered PromptDA mesh."""

    video_id: str
    """Exact catalog segment ID."""
    catalog_url: str = DEFAULT_CATALOG_URL
    """Read-only source catalog."""
    dataset_name: str = DEFAULT_DATASET_NAME
    """Dataset containing both cameras and the PromptDA layer."""
    output_dir: Path = Path("data")
    """Root for the four standard layer paths."""
    window_size: int = 6
    """Consecutive wide packets per window."""
    min_chosen: int = 200
    """Reject segments with fewer wide winners."""
    score_batch_size: int = 32
    """Frames scored together."""


def prepare_segment(config: Config, reader: SegmentReader, predictor: MoGeV2TrtPredictor, *, device: torch.device) -> dict[str, Path]:
    """Use one reader and one dynamic MoGe runtime, returning local recordings by layer name."""
    if reader.video_id != config.video_id:
        raise ValueError("The segment reader and requested video ID disagree")
    reader.require_layers((PROMPTDA_LAYER,))
    reader.require_zero_orientation("MoGe normal inference")
    layers: tuple[str, ...] = (FRAME_SELECTION_LAYER, MOGE_NORMALS_LAYER, ULTRAWIDE_DEPTH_LAYER, ULTRAWIDE_NORMALS_LAYER)
    paths: dict[str, Path] = {layer: config.output_dir / Path(LAYERS[layer].format(video_id=config.video_id)).relative_to("data") for layer in layers}
    selection: frame_selection.Config = frame_selection.Config(
        video_id=config.video_id, window_size=config.window_size, min_chosen=config.min_chosen, score_batch_size=config.score_batch_size
    )
    start: float = perf_counter()
    chosen: frame_selection.ChosenTimes = frame_selection.select_segment(reader, selection, paths[FRAME_SELECTION_LAYER], device, cache_dense=True)
    wide_start: float = perf_counter()
    moge_normals.write_layer(reader, predictor, paths[MOGE_NORMALS_LAYER], device=device, timestamps=chosen.wide)
    uw_start: float = perf_counter()
    ultrawide_signals.write_layers(
        reader, predictor, paths[ULTRAWIDE_DEPTH_LAYER], paths[ULTRAWIDE_NORMALS_LAYER], device=device, timestamps=chosen.ultrawide
    )
    print(f"selection {wide_start - start:.3f}s, wide {uw_start - wide_start:.3f}s, ultrawide {perf_counter() - uw_start:.3f}s")
    return paths


def main(config: Config) -> dict[str, Path]:
    """Write the four layer files without registering them."""
    if not torch.cuda.is_available():
        raise SystemExit("segment preparation requires CUDA for NVDEC and TensorRT")
    reader: SegmentReader = SegmentReader.open(config.catalog_url, config.dataset_name, config.video_id)
    predictor: MoGeV2TrtPredictor = MoGeV2TrtPredictor(
        heads="normal", network_hw_options=(DEFAULT_IMAGE_HW, ultrawide_signals.ULTRAWIDE_IMAGE_HW), batch_size=MOGE_INFERENCE_BATCH_SIZE
    )
    paths: dict[str, Path] = prepare_segment(config, reader, predictor, device=torch.device("cuda"))
    for layer, path in paths.items():
        print(f"{layer}: {path}")
    return paths
