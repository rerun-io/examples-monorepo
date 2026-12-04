"""letterbox_pool_uint8: a letterbox and a box mean in one step where the blocks are whole source pixels, two steps elsewhere (CPU)."""

import torch
import torch.nn.functional as F

from simplecv.ops.gpu_image import letterbox_pool_uint8


def _two_steps(images: torch.Tensor, scale: float, pad_xy: tuple[int, int], size_hw: tuple[int, int], pool: int) -> torch.Tensor:
    """The letterbox rounded to uint8, the zero bars, then the rounded mean: the order the two-step path follows."""
    height, width = round(images.shape[-2] * scale), round(images.shape[-1] * scale)
    resized = images[:, None].float()
    if scale != 1.0:
        resized = F.interpolate(resized, size=(height, width), mode="bilinear", antialias=True, align_corners=False).round()
    canvas = F.pad(resized.to(torch.uint8), (pad_xy[0], size_hw[1] - width - pad_xy[0], pad_xy[1], size_hw[0] - height - pad_xy[1]))
    return F.avg_pool2d(canvas.float(), pool)[:, 0].round().to(torch.uint8)


def test_a_1080p_camera_is_one_12_by_12_mean_between_zero_bars() -> None:
    images = torch.randint(0, 256, (2, 1080, 1920), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))
    pooled = letterbox_pool_uint8(images, 1.0 / 3.0, (0, 60), (480, 640), 4)
    assert pooled.shape == (2, 120, 160)
    assert pooled[:, :15].eq(0).all() and pooled[:, 105:].eq(0).all()
    blocks = images.float().reshape(2, 90, 12, 160, 12).mean(dim=(2, 4)).round().to(torch.uint8)
    assert torch.equal(pooled[:, 15:105], blocks)


def test_a_1080p_camera_stays_within_seven_levels_of_the_two_step_letterbox() -> None:
    # Rounding once instead of twice; on real camera frames the difference was max 7, p99 2, mean 0.18 (2026-12-03 profile).
    images = torch.randint(0, 256, (2, 1080, 1920), dtype=torch.uint8, generator=torch.Generator().manual_seed(1))
    images = F.avg_pool2d(images[:, None].float(), 9, stride=1, padding=4)[:, 0].round().to(torch.uint8)  # smooth like a photo
    difference = (letterbox_pool_uint8(images, 1.0 / 3.0, (0, 60), (480, 640), 4).int() - _two_steps(images, 1.0 / 3.0, (0, 60), (480, 640), 4).int()).abs()
    assert int(difference.max()) <= 7 and float(difference.float().mean()) < 0.5


def test_a_net_sized_camera_takes_the_same_values_on_either_path() -> None:
    # Scale 1: the letterbox is the image itself, so the one-step mean and the two-step mean round the same sums.
    images = torch.randint(0, 256, (3, 480, 640), dtype=torch.uint8, generator=torch.Generator().manual_seed(2))
    assert torch.equal(letterbox_pool_uint8(images, 1.0, (0, 0), (480, 640), 4), _two_steps(images, 1.0, (0, 0), (480, 640), 4))


def test_geometries_whose_blocks_are_not_whole_pixels_take_the_two_steps() -> None:
    generator = torch.Generator().manual_seed(3)
    for shape, scale, pad in (((480, 636), 1.0, (2, 0)), ((1300, 1600), 0.36, (32, 6)), ((1280, 1024), 0.375, (128, 0))):
        images = torch.randint(0, 256, (2, *shape), dtype=torch.uint8, generator=generator)
        assert torch.equal(letterbox_pool_uint8(images, scale, pad, (480, 640), 4), _two_steps(images, scale, pad, (480, 640), 4)), shape
