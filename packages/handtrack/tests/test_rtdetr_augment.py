"""Box bookkeeping of the EgoHand RT-DETR batch augmentation."""
import torch


def make_batch(boxes: list[list[float]], classes: list[int], size: int = 64):
    from handtrack.train.rtdetr_augment import DetectorBatch

    pixels = torch.rand(1, 3, size, size)
    return DetectorBatch(pixels, [{"class_labels": torch.tensor(classes, dtype=torch.int64), "boxes": torch.tensor(boxes, dtype=torch.float32)}],
                         [torch.tensor([5 + i for i in range(len(classes))], dtype=torch.int64)])


def test_flip_swaps_side_and_mirrors_box() -> None:
    from handtrack.train.rtdetr_augment import hflip

    batch = make_batch([[0.2, 0.3, 0.1, 0.2], [0.7, 0.5, 0.2, 0.2]], [1, 2])
    out = hflip(batch, torch.tensor([True]))
    assert out.labels[0]["class_labels"].tolist() == [2, 1]
    torch.testing.assert_close(out.labels[0]["boxes"], torch.tensor([[0.8, 0.3, 0.1, 0.2], [0.3, 0.5, 0.2, 0.2]]))
    torch.testing.assert_close(out.pixel_values, batch.pixel_values.flip(-1))
    assert hflip(batch, torch.tensor([False])).labels[0]["class_labels"].tolist() == [1, 2]


def test_zoom_moves_pixels_and_boxes_together() -> None:
    """A white square at the box, zoomed in 2x about (0.25, 0.25), lands where the transformed box says."""
    from handtrack.train.rtdetr_augment import DetectorBatch, zoom

    size = 64
    pixels = torch.zeros(1, 3, size, size)
    pixels[:, :, 24:32, 24:32] = 1.0  # box x,y in [0.375, 0.5]
    batch = DetectorBatch(pixels, [{"class_labels": torch.tensor([1]), "boxes": torch.tensor([[0.4375, 0.4375, 0.125, 0.125]])}],
                          [torch.tensor([10])])
    out = zoom(batch, torch.tensor([2.0]), torch.tensor([[0.25, 0.25]]), min_box_px=2.0)
    box = out.labels[0]["boxes"][0]
    torch.testing.assert_close(box, torch.tensor([0.375, 0.375, 0.25, 0.25]))
    bright = (out.pixel_values[0, 0] > 0.75).nonzero().float()
    torch.testing.assert_close(bright.min(0).values / size, torch.tensor([0.25, 0.25]), atol=1.5 / size, rtol=0)
    torch.testing.assert_close((bright.max(0).values + 1) / size, torch.tensor([0.5, 0.5]), atol=1.5 / size, rtol=0)


def test_zoom_in_clips_and_drops_boxes_outside() -> None:
    from handtrack.train.rtdetr_augment import zoom

    batch = make_batch([[0.1, 0.1, 0.1, 0.1], [0.55, 0.55, 0.2, 0.2], [0.75, 0.5, 0.2, 0.2], [0.85, 0.5, 0.25, 0.2]], [1, 2, 1, 2])
    out = zoom(batch, torch.tensor([2.0]), torch.tensor([[0.25, 0.25]]), min_box_px=2.0, min_area_kept=0.25)
    # The first box leaves the [0.25, 0.75] crop; the third is cut to the right edge (half kept); the fourth keeps 10 % (< 25 %).
    assert out.labels[0]["class_labels"].tolist() == [2, 1]
    assert out.visible[0].tolist() == [6, 7]
    boxes = out.labels[0]["boxes"]
    xyxy = torch.cat([boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], 1)
    assert bool((xyxy >= 0).all()) and bool((xyxy <= 1 + 1e-6).all())
    torch.testing.assert_close(xyxy[1], torch.tensor([0.8, 0.3, 1.0, 0.7]))


def test_zoom_out_keeps_boxes_and_greys_the_border() -> None:
    from handtrack.train.rtdetr_augment import zoom

    batch = make_batch([[0.5, 0.5, 0.2, 0.2]], [2])
    out = zoom(batch, torch.tensor([0.5]), torch.tensor([[-0.5, -0.5]]), min_box_px=2.0)
    torch.testing.assert_close(out.labels[0]["boxes"], torch.tensor([[0.5, 0.5, 0.1, 0.1]]))
    torch.testing.assert_close(out.pixel_values[0, :, 0, 0], torch.full((3,), 0.5))


def test_zoom_drops_boxes_below_min_size() -> None:
    from handtrack.train.rtdetr_augment import zoom

    batch = make_batch([[0.5, 0.5, 0.05, 0.3]], [1], size=64)  # 3.2 px wide, 1.6 px after a 0.5 zoom-out
    out = zoom(batch, torch.tensor([0.5]), torch.tensor([[-0.5, -0.5]]), min_box_px=2.0)
    assert out.labels[0]["boxes"].shape == (0, 4)
    assert out.visible[0].numel() == 0


def test_augment_keeps_the_contract() -> None:
    from handtrack.train.rtdetr_augment import AugmentSettings, DetectorBatch, augment

    generator = torch.Generator().manual_seed(0)
    pixels = torch.rand(8, 3, 64, 64)
    labels = [{"class_labels": torch.tensor([1, 2]), "boxes": torch.tensor([[0.3, 0.5, 0.2, 0.3], [0.7, 0.5, 0.2, 0.3]])} for _ in range(8)]
    out = augment(DetectorBatch(pixels, labels, [torch.tensor([5, 21])] * 8), AugmentSettings(zoom_p=1.0, zoom_min=0.6), generator)
    assert out.pixel_values.shape == pixels.shape and out.pixel_values.dtype == torch.float32
    assert float(out.pixel_values.min()) >= 0.0 and float(out.pixel_values.max()) <= 1.0
    for target, visible in zip(out.labels, out.visible, strict=True):
        assert target["boxes"].shape[0] == target["class_labels"].shape[0] == visible.shape[0]
        assert target["class_labels"].dtype == torch.int64 and target["boxes"].dtype == torch.float32


def test_the_crop_filter_leaves_uncropped_images_alone() -> None:
    """An image the zoom did not crop keeps its small box whatever its batch partner drew."""
    from handtrack.train.rtdetr_augment import DetectorBatch, zoom

    small = {"class_labels": torch.tensor([1]), "boxes": torch.tensor([[0.5, 0.5, 0.04, 0.2]])}  # 2.6 px wide at 64 px
    batch = DetectorBatch(torch.rand(2, 3, 64, 64), [small, small], [torch.tensor([9]), torch.tensor([9])])
    out = zoom(batch, torch.tensor([1.2, 1.0]), torch.tensor([[0.05, 0.05], [0.0, 0.0]]), min_box_px=4.0)
    assert out.labels[0]["class_labels"].numel() == 0  # cropped image: the sanitizer drops the 3.1 px box
    assert out.labels[1]["class_labels"].tolist() == [1] and out.visible[1].tolist() == [9]
