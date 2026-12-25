"""Box and slot bookkeeping of the EgoHand RT-DETR batch augmentation (fixed hand slots, NaN = no target)."""
import math

import torch

NAN: list[float] = [math.nan] * 4


def test_flip_mirrors_boxes_and_swaps_the_hand_slots() -> None:
    from handtrack.train.rtdetr_augment import hflip

    pixels = torch.rand(2, 3, 8, 8)
    targets = torch.tensor([[[0.2, 0.3, 0.1, 0.2], NAN], [[0.2, 0.3, 0.1, 0.2], [0.7, 0.5, 0.2, 0.2]]])
    visible = torch.tensor([[7, 0], [5, 9]])
    out_pixels, out_targets, out_visible = hflip(pixels, targets, visible, torch.tensor([True, False]))
    torch.testing.assert_close(out_targets[0], torch.tensor([NAN, [0.8, 0.3, 0.1, 0.2]]), equal_nan=True)  # the left hand becomes a right hand
    assert out_visible[0].tolist() == [0, 7]
    torch.testing.assert_close(out_pixels[0], pixels[0].flip(-1))
    torch.testing.assert_close(out_targets[1], targets[1])  # not selected: untouched
    torch.testing.assert_close(out_pixels[1], pixels[1])


def test_zoom_moves_pixels_and_boxes_together() -> None:
    """A white square at the box, zoomed in 2x about (0.25, 0.25), lands where the transformed box says."""
    from handtrack.train.rtdetr_augment import zoom

    size = 64
    pixels = torch.zeros(1, 3, size, size)
    pixels[:, :, 24:32, 24:32] = 1.0  # box x, y in [0.375, 0.5]
    out_pixels, out_targets = zoom(pixels, torch.tensor([[[0.4375, 0.4375, 0.125, 0.125], NAN]]), torch.tensor([2.0]), torch.tensor([[0.25, 0.25]]), 2.0)
    torch.testing.assert_close(out_targets[0, 0], torch.tensor([0.375, 0.375, 0.25, 0.25]))
    assert torch.isnan(out_targets[0, 1]).all()
    bright = (out_pixels[0, 0] > 0.75).nonzero().float()
    torch.testing.assert_close(bright.min(0).values / size, torch.tensor([0.25, 0.25]), atol=1.5 / size, rtol=0)
    torch.testing.assert_close((bright.max(0).values + 1) / size, torch.tensor([0.5, 0.5]), atol=1.5 / size, rtol=0)


def test_a_crop_clips_boxes_and_drops_small_or_mostly_outside_ones() -> None:
    from handtrack.train.rtdetr_augment import zoom

    targets = torch.tensor([[[0.1, 0.1, 0.1, 0.1], [0.55, 0.55, 0.2, 0.2]],  # outside the [0.25, 0.75] crop / inside
                            [[0.75, 0.5, 0.2, 0.2], [0.85, 0.5, 0.25, 0.2]],  # half inside: kept, clipped / 10 % inside: dropped
                            [[0.5, 0.5, 0.04, 0.2], NAN]])  # 2.6 px wide before the 2x crop, 5 px after: kept
    out = zoom(torch.rand(3, 3, 64, 64), targets, torch.tensor([2.0, 2.0, 2.0]), torch.full((3, 2), 0.25), min_box_px=4.0, min_area_kept=0.25)[1]
    present = torch.isfinite(out).all(-1)
    assert present.tolist() == [[False, True], [True, False], [True, False]]
    torch.testing.assert_close(torch.cat([out[1, 0, :2] - out[1, 0, 2:] / 2, out[1, 0, :2] + out[1, 0, 2:] / 2]), torch.tensor([0.8, 0.3, 1.0, 0.7]))


def test_the_crop_filter_leaves_uncropped_images_alone() -> None:
    """An image the zoom did not crop keeps its small box whatever its batch partner drew."""
    from handtrack.train.rtdetr_augment import zoom

    small = [[0.5, 0.5, 0.04, 0.2], NAN]  # 2.6 px wide at 64 px
    out = zoom(torch.rand(2, 3, 64, 64), torch.tensor([small, small]), torch.tensor([1.2, 1.0]), torch.tensor([[0.05, 0.05], [0.0, 0.0]]), min_box_px=4.0)[1]
    assert torch.isnan(out[0, 0]).all()  # cropped: the 3.1 px box stops being a target
    torch.testing.assert_close(out[1, 0], torch.tensor(small[0]))


def test_augment_changes_colours_only_when_photometric_is_on() -> None:
    from handtrack.train.rtdetr_augment import AugmentSettings, augment

    pixels = torch.rand(4, 3, 16, 16) * 0.5 + 0.25
    targets = torch.tensor([[[0.3, 0.5, 0.2, 0.3], NAN]] * 4)
    visible = torch.tensor([[8, 0]] * 4)
    still = AugmentSettings(flip_p=0.0, zoom_p=0.0, photometric_p=0.0)
    out_pixels, out_targets, out_visible = augment(pixels, targets, visible, still, torch.Generator().manual_seed(0))
    assert torch.equal(out_pixels, pixels) and torch.equal(out_targets.nan_to_num(), targets.nan_to_num()) and torch.equal(out_visible, visible)
    jitter = AugmentSettings(flip_p=0.0, zoom_p=0.0, photometric_p=1.0)
    jittered = augment(pixels, targets, visible, jitter, torch.Generator().manual_seed(0))[0]
    assert (jittered - pixels).abs().mean() > 0.01 and float(jittered.min()) >= 0.0 and float(jittered.max()) <= 1.0
