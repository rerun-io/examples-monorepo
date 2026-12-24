"""The real pipeline on the office photo: MoGe and gsplat on the GPU, no FLUX."""

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import torch
from jaxtyping import UInt8
from numpy import ndarray
from PIL import Image
from rerun.chunk import RrdReader

OFFICE_PHOTO: Path = Path(__file__).parents[1] / "data" / "office" / "IMG_4029.jpg"


@pytest.mark.integration
def test_the_photos_splats_show_the_photo_from_its_camera(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from vistadream.api.single_img_pipeline import SPLATS_ENTITY, SceneConfig, SceneResult, SingleImagePipeline
    from vistadream.ops.gs.basic import render_rgb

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
    assert {SPLATS_ENTITY, "/photo", "/start/training", "/loss", "/world/flight/pinhole/rgb"} <= entities
    splats = [chunk for chunk in chunks if str(chunk.entity_path) == SPLATS_ENTITY]
    full: list[int] = [chunk.num_rows for chunk in splats if any("SogSplats3D" in name for name in chunk.to_record_batch().schema.names)]
    assert sum(full) == 2  # when they appear, and when they are trained
    assert result.sog.stat().st_size < 0.2 * result.ply.stat().st_size
    assert "flight" in {name for chunk in splats for name in chunk.timeline_names}  # the finished layout's clock shows them

    rendered: UInt8[ndarray, "h w 3"] = render_rgb(pipeline.scene.activated(), pipeline.photo_frame.camera)
    error: float = float(np.mean((rendered / 255.0 - pipeline.photo_frame.rgb) ** 2))
    assert -10.0 * np.log10(error) > 25.0  # PSNR in dB


class Stopped(Exception):
    pass


@pytest.mark.integration
def test_a_run_can_be_stopped_in_the_middle_of_training(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from vistadream.api.single_img_pipeline import SceneConfig, SingleImagePipeline

    messages: list[str] = []
    checks: list[str] = []

    def check_stop() -> None:
        checks.append(messages[-1] if messages else "")
        if checks.count("Training splats") == 3:
            raise Stopped

    with pytest.raises(Stopped), rr.RecordingStream("vistadream-test") as recording:
        recording.save(tmp_path / "stopped.rrd")
        SingleImagePipeline(SceneConfig(image_path=OFFICE_PHOTO, output_dir=tmp_path), messages.append, check_stop)()
    assert messages[-1] == "Training splats" and not (tmp_path / "scene.ply").exists()


@pytest.mark.integration
def test_a_filled_scene_shows_the_diffusion_and_the_candidate_cameras(tmp_path: Path) -> None:
    """FLUX with few steps: the point is what gets logged, not the picture."""
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 27 * 2**30:
        pytest.skip("needs a CUDA GPU with 27 GB free")
    from huggingface_hub import try_to_load_from_cache

    if not isinstance(try_to_load_from_cache("black-forest-labs/FLUX.1-Fill-dev", "model_index.json"), str):
        pytest.skip("needs the black-forest-labs/FLUX.1-Fill-dev weights in the Hugging Face cache")
    from vistadream.api.single_img_pipeline import SceneConfig, SingleImagePipeline
    from vistadream.ops.flux import FluxInpaintingConfig

    rrd: Path = tmp_path / "filled.rrd"
    with rr.RecordingStream("vistadream-test") as recording:
        recording.save(rrd)
        config: SceneConfig = SceneConfig(image_path=OFFICE_PHOTO, output_dir=tmp_path, stage="coarse", n_frames=3, flux=FluxInpaintingConfig(num_steps=4))
        assert SingleImagePipeline(config, lambda _message: None)().num_filled == 1
    recording.disconnect()

    rows: dict[str, int] = {}
    sizes: dict[str, set[tuple[int, int]]] = {}
    for chunk in RrdReader(rrd).stream().to_chunks():
        entity: str = str(chunk.entity_path)
        rows[entity] = rows.get(entity, 0) + chunk.num_rows
        batch = chunk.to_record_batch()
        for name in batch.schema.names:
            if name.endswith("Image:blob"):
                for row in batch.column(name).to_pylist():
                    sizes.setdefault(entity, set()).add(Image.open(BytesIO(bytes(row[0]))).size)
    assert {entity: size for entity, size in sizes.items() if len(size) > 1} == {}  # the viewer refuses a size change
    for part in ("border", "view"):
        assert rows[f"/{part}/noisy"] == 4
        assert rows[f"/{part}/prediction"] == 4  # none after the first step, then the finished picture
    assert rows["/border/noise_level"] == 4 and rows["/border/change"] == 2
    assert not {"/view/change", "/view/noise_level", "/world/view/pinhole/rgb"} & set(rows)  # no layout shows them
    assert rows["/world/candidates"] == 1
    assert "/world/flight/pinhole/depth" not in rows  # 40 MB that no view shows
