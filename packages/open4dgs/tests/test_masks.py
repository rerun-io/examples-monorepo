"""Pure logic of the foreground masks: entity paths, person crop boxes, gap filling, and shared resampling."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_mask_entity_sits_under_the_pinhole() -> None:
    from open4dgs.masks import mask_entity

    assert mask_entity("rig_03/cam_00") == "/world/rig_03/cam_00/pinhole/people_matte"


def test_matte_leaf_is_posekits() -> None:
    """open4dgs keeps a copy of posekit's leaf name (posekit is not in the open4dgs envs); where posekit imports, they match."""
    from open4dgs.masks import MATTE_NAME

    assert MATTE_NAME == "people_matte"
    mask_layer = pytest.importorskip("posekit.mask_layer", reason="posekit is not in this env")
    assert mask_layer.MATTE_NAME == MATTE_NAME


def _camera() -> tuple[np.ndarray, np.ndarray]:
    K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return np.eye(4, dtype=np.float32), K


def test_person_box_pads_and_clips() -> None:
    from open4dgs.masks import person_boxes

    world_T_cam, K = _camera()
    # Two points at z=2: x = +-0.2 -> u = 50 +- 10; y = 0 / 0.4 -> v = 40 / 60.
    vertices = np.array([[[-0.2, 0.0, 2.0], [0.2, 0.4, 2.0]]], dtype=np.float32)
    boxes = person_boxes(vertices, world_T_cam, K, (100, 80), pad_fraction=0.5, pad_px=2.0)
    np.testing.assert_allclose(boxes[0], [40 - 12, 40 - 12, 60 + 12, 60 + 12], atol=1e-4)
    clipped = person_boxes(vertices, world_T_cam, K, (100, 80), pad_fraction=5.0, pad_px=0.0)
    np.testing.assert_allclose(clipped[0], [0, 0, 100, 80], atol=1e-4)


def test_person_box_is_nan_without_points_in_front() -> None:
    from open4dgs.masks import person_boxes

    world_T_cam, K = _camera()
    vertices = np.array([[[0.0, 0.0, -1.0]], [[np.nan, np.nan, np.nan]]], dtype=np.float32)
    assert np.isnan(person_boxes(vertices, world_T_cam, K, (100, 80), 0.1, 1.0)).all()


def test_fill_missing_boxes_takes_the_union_of_neighbours() -> None:
    from open4dgs.masks import fill_missing_boxes

    nan = [np.nan] * 4
    boxes = np.array([[0, 0, 10, 10], nan, nan, [5, 2, 20, 8], nan], dtype=np.float32)
    filled = fill_missing_boxes(boxes)
    np.testing.assert_array_equal(filled[1], [0, 0, 20, 10])
    np.testing.assert_array_equal(filled[2], [0, 0, 20, 10])
    np.testing.assert_array_equal(filled[4], [5, 2, 20, 8])
    np.testing.assert_array_equal(filled[0], boxes[0])


def test_masks_and_frames_share_one_resampling() -> None:
    """A mask resampled with resample_images lands on the same pixels as the frame resampled with resample_frames."""
    from simplecv.sensors.camera.vicon_radial import ViconRadialLens

    from open4dgs.catalog_clip import resample_frames, resample_images, undistortion_grid

    lens = ViconRadialLens(centre=np.array([31.5, 23.5]), radial=np.array([2e-5, 0.0, 0.0]), native_wh=(64, 48))
    grid = undistortion_grid(lens, (64, 48), torch.device("cpu"))
    square = torch.zeros((1, 1, 48, 64))
    square[..., 10:30, 20:44] = 1.0
    frame = (square.repeat(1, 3, 1, 1) * 255).to(torch.uint8)
    mask = resample_images(square, grid, (32, 24))
    rgb = resample_frames(frame, grid, (32, 24))
    np.testing.assert_allclose(mask[0, 0].numpy() * 255, rgb[0, 0].float().numpy(), atol=0.5)


def _lens() -> object:
    from simplecv.sensors.camera.vicon_radial import ViconRadialLens

    return ViconRadialLens(centre=np.array([40.3, 29.1]), radial=np.array([3e-5, -2e-10, 1e-15]), native_wh=(80, 60))


def _soft_mattes(frames: int, height: int, width: int) -> torch.Tensor:
    rng = np.random.default_rng(0)
    blobs = np.zeros((frames, height, width), dtype=np.float32)
    ys, xs = np.mgrid[0:height, 0:width]
    for t in range(frames):
        cx, cy = rng.uniform(0.3, 0.7) * width, rng.uniform(0.3, 0.7) * height
        blobs[t] = np.clip(1.5 - np.hypot(xs - cx, ys - cy) / (0.2 * width), 0.0, 1.0)
    return torch.from_numpy((blobs * 255).round().astype(np.uint8))


def test_grid_cache_returns_the_same_tensor() -> None:
    from simplecv.sensors.camera.vicon_radial import ViconRadialLens

    from open4dgs.catalog_clip import clear_grid_cache, undistortion_grid

    clear_grid_cache()
    lens = _lens()
    first = undistortion_grid(lens, (80, 60), torch.device("cpu"))
    equal_lens = ViconRadialLens(centre=lens.centre.copy(), radial=lens.radial.copy(), native_wh=(80, 60))
    assert undistortion_grid(equal_lens, (80, 60), torch.device("cpu")) is first
    other = ViconRadialLens(centre=lens.centre, radial=lens.radial * 2.0, native_wh=(80, 60))
    assert undistortion_grid(other, (80, 60), torch.device("cpu")) is not first
    assert undistortion_grid(lens, (40, 30), torch.device("cpu")) is not first
    clear_grid_cache()
    rebuilt = undistortion_grid(lens, (80, 60), torch.device("cpu"))
    assert rebuilt is not first and torch.equal(rebuilt, first)


def test_grid_cache_evicts_past_its_byte_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    import open4dgs.catalog_clip as catalog_clip

    catalog_clip.clear_grid_cache()
    monkeypatch.setattr(catalog_clip, "GRID_CACHE_BYTES", 80 * 60 * 2 * 4 + 1)  # one 80x60 grid
    first = catalog_clip.undistortion_grid(_lens(), (80, 60), torch.device("cpu"))
    catalog_clip.undistortion_grid(_lens(), (40, 30), torch.device("cpu"))
    assert len(catalog_clip._GRID_CACHE) == 1
    assert catalog_clip.undistortion_grid(_lens(), (80, 60), torch.device("cpu")) is not first
    catalog_clip.clear_grid_cache()


def test_roi_grid_is_cached_per_virtual_camera() -> None:
    from open4dgs.catalog_clip import clear_grid_cache, roi_grid
    from open4dgs.roi_cameras import fit_virtual_camera

    clear_grid_cache()
    K = np.array([[60.0, 0.0, 39.5], [0.0, 60.0, 29.5], [0.0, 0.0, 1.0]])
    points = np.array([[0.1, 0.0, 2.0], [0.3, 0.2, 2.1]], dtype=np.float32)
    camera = fit_virtual_camera(points, K, np.eye(4), (80, 60), 0.15, None)
    grid = roi_grid(_lens(), camera, torch.device("cpu"))
    assert roi_grid(_lens(), camera, torch.device("cpu")) is grid
    assert roi_grid(None, camera, torch.device("cpu")) is not grid
    clear_grid_cache()


def test_chunked_mask_resample_equals_one_shot() -> None:
    """resample_masks (chunked, any output dtype) equals resample_images over the whole stack."""
    from open4dgs.catalog_clip import RESAMPLE_CHUNK, clear_grid_cache, resample_images, undistortion_grid
    from open4dgs.masks import resample_masks

    clear_grid_cache()
    stored = _soft_mattes(RESAMPLE_CHUNK + 5, 60, 80)
    grid = undistortion_grid(_lens(), (80, 60), torch.device("cpu"))
    cpu = torch.device("cpu")
    expected = resample_images(stored[:, None].float() / 255.0, grid, (40, 30))[:, 0].clamp(0.0, 1.0)
    got = resample_masks(stored, grid, (40, 30), cpu, cpu, torch.float32)
    assert got.dtype == torch.float32 and got.shape == (RESAMPLE_CHUNK + 5, 30, 40)
    assert torch.equal(got, expected)
    assert torch.equal(resample_masks(stored, grid, (40, 30), cpu, cpu, torch.float16), expected.half())
    clear_grid_cache()


@pytest.mark.integration
def test_gpu_masks_match_cpu_masks_within_one_level() -> None:
    """Grid built and masks resampled on the GPU agree with the CPU path to 1/255 (needs a GPU)."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from open4dgs.catalog_clip import clear_grid_cache, undistortion_grid
    from open4dgs.masks import resample_masks

    clear_grid_cache()
    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    stored = _soft_mattes(20, 60, 80)
    cpu_grid = undistortion_grid(_lens(), (80, 60), cpu)
    gpu_grid = undistortion_grid(_lens(), (80, 60), cuda)
    assert gpu_grid.is_cuda
    torch.testing.assert_close(gpu_grid.cpu(), cpu_grid, atol=1e-6, rtol=0.0)
    on_cpu = resample_masks(stored, cpu_grid, (40, 30), cpu, cpu, torch.float32)
    on_gpu = resample_masks(stored, gpu_grid, (40, 30), cuda, cpu, torch.float32)
    assert not on_gpu.is_cuda
    assert float((on_gpu - on_cpu).abs().max()) <= 1.0 / 255.0
    resident = resample_masks(stored, gpu_grid, (40, 30), cuda, cuda, torch.float16)
    assert resident.is_cuda and resident.dtype == torch.float16
    clear_grid_cache()


def test_threaded_png_decode_equals_serial() -> None:
    import cv2

    from open4dgs.masks import decode_mask_pngs

    stored = _soft_mattes(24, 60, 80).numpy()
    blobs = [cv2.imencode(".png", image)[1].tobytes() for image in stored] + [b"not a png"]
    serial = decode_mask_pngs(blobs, threads=1)
    threaded = decode_mask_pngs(blobs, threads=8)
    assert serial[-1] is None and threaded[-1] is None
    for a, b, original in zip(serial[:-1], threaded[:-1], stored, strict=True):
        assert a is not None and b is not None
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, original)


class _BoxMatte(torch.nn.Module):
    """A stand-in BiRefNet: logits from the crop's mean brightness, so a matte depends on where the box falls."""

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        return [x.mean(dim=1, keepdim=True).float() * 4.0 - 1.0]


def test_clip_mattes_is_the_per_camera_box_and_matte_pipeline() -> None:
    """``clip_mattes`` = per camera: boxes of the camera's points, gaps filled, BiRefNet in the box (what the three callers did)."""
    from open4dgs.catalog_clip import MultiViewClip
    from open4dgs.masks import clip_mattes, fill_missing_boxes, person_boxes, predict_mattes

    world_T_cam, K = _camera()
    gen = torch.Generator().manual_seed(0)
    frames = tuple(torch.randint(0, 255, (3, 80, 100, 3), dtype=torch.uint8, generator=gen) for _ in range(2))
    clip = MultiViewClip(
        camera_names=("rig_00/cam_00", "rig_01/cam_00"),
        frames=frames,
        valid=tuple(torch.ones(80, 100, dtype=torch.bool) for _ in frames),
        K=torch.from_numpy(K).expand(2, 3, 3).clone(),
        world_T_cam=torch.from_numpy(world_T_cam).expand(2, 4, 4).clone(),
        fps=30.0,
        frame_indices=torch.arange(3),
        people=None,
    )
    points = {
        0: np.array([[[0.0, 0.0, 2.0], [0.2, 0.1, 2.0]]] * 3, dtype=np.float32),
        1: np.array([[[-0.3, 0.0, 2.0], [0.1, 0.2, 2.5]], [[np.nan] * 3] * 2, [[-0.2, 0.1, 2.0], [0.0, 0.2, 2.0]]], dtype=np.float32),
    }
    model, cpu = _BoxMatte(), torch.device("cpu")
    got = clip_mattes(clip, lambda cam: points[cam], model, 0.1, 4.0, cpu, batch_size=2)
    for cam in range(2):
        boxes = fill_missing_boxes(person_boxes(points[cam], world_T_cam, K, (100, 80), 0.1, 4.0))
        assert torch.equal(got[cam], predict_mattes(model, frames[cam], boxes, cpu, 2))
    assert got[1][1].any()  # the frame without points takes its neighbours' box


def _per_frame_mattes(model: torch.nn.Module, frames: torch.Tensor, boxes: np.ndarray, batch_size: int) -> torch.Tensor:
    """The per-frame upload / per-frame host-return matte loop ``predict_mattes`` replaced: its reference output."""
    import torch.nn.functional as F

    from open4dgs.masks import IMAGENET_MEAN, IMAGENET_STD, MODEL_SIZE

    height, width = frames.shape[1], frames.shape[2]
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    out = torch.zeros((len(frames), height, width), dtype=torch.uint8)
    crops = [
        (0, 0, width, height) if not np.isfinite(b).all() else (int(np.floor(b[0])), int(np.floor(b[1])), int(np.ceil(b[2])), int(np.ceil(b[3])))
        for b in boxes
    ]
    todo = [i for i, (x0, y0, x1, y1) in enumerate(crops) if x1 - x0 >= 8 and y1 - y0 >= 8]
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        inputs = []
        for i in batch:
            x0, y0, x1, y1 = crops[i]
            crop = frames[i, y0:y1, x0:x1].permute(2, 0, 1)[None].float() / 255.0
            inputs.append(F.interpolate(crop, size=(MODEL_SIZE, MODEL_SIZE), mode="bilinear", antialias=True, align_corners=False))
        probs = model(((torch.cat(inputs) - mean) / std).half())[-1].float().sigmoid()
        for slot, i in enumerate(batch):
            x0, y0, x1, y1 = crops[i]
            matte = F.interpolate(probs[slot : slot + 1], size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=False)[0, 0]
            out[i, y0:y1, x0:x1] = (matte * 255.0).round().clamp(0, 255).to(torch.uint8)
    return out


@pytest.mark.parametrize("batch_size", [1, 2, 3, 8])
def test_predict_mattes_equals_the_per_frame_loop(batch_size: int) -> None:
    """The device-resident matte loop (one upload, mattes kept on the device, one host copy) gives the per-frame loop's bytes:
    NaN boxes take the whole frame, boxes under 8 px stay zero, the rest is BiRefNet inside the box."""
    from open4dgs.masks import predict_mattes

    gen = torch.Generator().manual_seed(1)
    frames = torch.randint(0, 255, (5, 40, 60, 3), dtype=torch.uint8, generator=gen)
    boxes = np.array(
        [[3.2, 4.7, 40.1, 33.0], [np.nan] * 4, [10.0, 10.0, 14.0, 30.0], [0.0, 0.0, 60.0, 40.0], [20.5, 1.5, 59.5, 39.5]], dtype=np.float32
    )
    got = predict_mattes(_BoxMatte(), frames, boxes, torch.device("cpu"), batch_size)
    assert got.device.type == "cpu" and got.dtype == torch.uint8
    assert torch.equal(got, _per_frame_mattes(_BoxMatte(), frames, boxes, batch_size))
    assert not got[2].any()


def test_identity_mask_resample_is_the_8bit_conversion() -> None:
    """No lens and the stored size: resample_masks is the 8-bit -> [0, 1] conversion alone, on the output device, with the
    bytes of the general path (resample_images on the compute device)."""
    from open4dgs.catalog_clip import RESAMPLE_CHUNK, resample_images
    from open4dgs.masks import resample_masks

    stored = _soft_mattes(RESAMPLE_CHUNK + 3, 30, 40)
    cpu = torch.device("cpu")
    expected = resample_images(stored[:, None].float() / 255.0, None, (40, 30))[:, 0].clamp(0.0, 1.0)
    got = resample_masks(stored, None, (40, 30), torch.device("meta"), cpu, torch.float32)  # never touches the compute device
    assert got.device == cpu and got.is_contiguous()
    assert torch.equal(got, expected)
    assert torch.equal(resample_masks(stored, None, (40, 30), torch.device("meta"), cpu, torch.float16), expected.half())


def test_the_matte_layer_carries_the_run_record_of_the_run_that_wrote_it(tmp_path) -> None:
    """A flow runner reads the layer's record from the catalog to tell this run's mattes from older ones."""
    from rerun.chunk import RrdReader
    from simplecv.run_record import start_run

    from open4dgs.masks import MATTE_LAYER, write_mask_layer
    from open4dgs.properties import MatteLayerProperties

    path = tmp_path / "seg.people_matte.rrd"
    properties = MatteLayerProperties(model="m", frame_start=0, num_frames=2, source_catalog="u", source_dataset="d", source_segment="seg", crop="c")
    mattes = [torch.zeros((2, 4, 6), dtype=torch.uint8)]
    write_mask_layer(path, "seg", ["rig_00/cam_00"], np.arange(2, dtype=np.int64), mattes, properties, run=start_run(None, source=Path(__file__)))
    cells: dict[str, object] = {}
    for chunk in RrdReader(path).stream().filter(content=f"/__properties/run_{MATTE_LAYER}", is_static=True).to_chunks():
        batch = chunk.to_record_batch()
        cells |= {name: batch.column(name).to_pylist()[0] for name in batch.schema.names if not name.startswith("rerun.")}
    assert (cells["layer"], cells["segment"]) == ([MATTE_LAYER], ["seg"])


def test_matte_layer_stores_each_frame_as_an_exact_greyscale_png(tmp_path: Path) -> None:
    from rerun.chunk import RrdReader

    from open4dgs.masks import decode_mask_pngs, mask_entity, write_mask_layer
    from open4dgs.properties import MatteLayerProperties

    mattes = (_soft_mattes(3, 30, 40) * 255).round().to(torch.uint8)
    properties = MatteLayerProperties(
        model="test", frame_start=0, num_frames=3, source_catalog="none", source_dataset="none", source_segment="seg", crop="test"
    )
    path = tmp_path / "seg.people_matte.rrd"
    write_mask_layer(path, "seg", ["rig_00/cam_00"], np.arange(3, dtype=np.int64), [mattes], properties)
    chunks = [chunk for chunk in RrdReader(path).store().stream() if str(chunk.entity_path) == mask_entity("rig_00/cam_00")]
    blobs = [bytes(cell[0]) for c in chunks if "EncodedImage:blob" in (b := c.to_record_batch()).schema.names for cell in b.column("EncodedImage:blob").to_pylist() if cell]
    decoded = decode_mask_pngs(blobs, threads=1)
    assert len(decoded) == 3
    for image, original in zip(decoded, mattes.numpy(), strict=True):
        assert image is not None and image.dtype == np.uint8
        np.testing.assert_array_equal(image, original)


def test_a_coarse_matte_keeps_a_sharp_edge() -> None:
    """A smaller input side enlarges the logits, not the probabilities: the soft edge stays as narrow as the model's."""
    from open4dgs.masks import predict_mattes

    def model(images: torch.Tensor) -> list[torch.Tensor]:
        size = images.shape[-1]
        assert size == 64
        return [torch.linspace(-32.0, 32.0, size).expand(len(images), 1, size, size)]  # one logit a pixel, the edge in the middle

    frames = torch.zeros((2, 256, 256, 3), dtype=torch.uint8)
    mattes = predict_mattes(model, frames, np.full((2, 4), np.nan, dtype=np.float32), torch.device("cpu"), model_size=64)
    soft = ((mattes > 12) & (mattes < 243)).sum(dim=-1)
    assert mattes.shape == (2, 256, 256) and mattes[0, 0, 0] == 0 and mattes[0, 0, -1] == 255
    assert soft.unique().tolist() == [pytest.approx(19, abs=2)], "logits of +-3 at 1.25 times 0.25 a pixel"
