"""The real pipeline on the office photo: MoGe and gsplat on the GPU, no FLUX."""

from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import torch
from jaxtyping import Float, UInt8
from numpy import ndarray
from rerun.chunk import RrdReader

OFFICE_PHOTO: Path = Path(__file__).parents[1] / "data" / "office" / "IMG_4029.jpg"


@pytest.mark.integration
def test_the_photos_splats_show_the_photo_from_its_camera(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from vistadream.api.single_img_pipeline import SPLATS_ENTITY, SceneConfig, SceneResult, SingleImagePipeline

    rrd: Path = tmp_path / "office.rrd"
    messages: list[str] = []
    with rr.RecordingStream("vistadream-test") as recording:
        recording.save(rrd)
        pipeline: SingleImagePipeline = SingleImagePipeline(SceneConfig(image_path=OFFICE_PHOTO, output_dir=tmp_path), messages.append)
        result: SceneResult = pipeline()
    recording.disconnect()

    photo: UInt8[ndarray, "h w 3"] = (pipeline.photo_frame.rgb * 255).astype(np.uint8)
    assert result.num_splats > 0.9 * photo.shape[0] * photo.shape[1]  # one splat per pixel, less the occlusion edges
    assert result.num_filled == 0 and result.ply.stat().st_size > 0
    assert messages[0] == "Loading models" and messages[-1] == "Saving the splats"

    chunks = RrdReader(rrd).stream().to_chunks()
    entities: set[str] = {str(chunk.entity_path) for chunk in chunks}
    assert {SPLATS_ENTITY, "/photo", "/live/training", "/live/loss", "/world/flight/pinhole/rgb"} <= entities
    splats = [chunk for chunk in chunks if str(chunk.entity_path) == SPLATS_ENTITY]
    assert sum(chunk.num_rows for chunk in splats) == 2  # when they appear, and when they are trained
    assert "flight" in {name for chunk in splats for name in chunk.timeline_names}  # the finished layout's clock shows them

    with torch.no_grad():
        rendered: Float[torch.Tensor, "h w 3"] = pipeline.scene._render_RGBD(pipeline.photo_frame)[0]
    error: float = float(np.mean((rendered.cpu().numpy() - pipeline.photo_frame.rgb) ** 2))
    assert -10.0 * np.log10(error) > 25.0  # PSNR in dB
