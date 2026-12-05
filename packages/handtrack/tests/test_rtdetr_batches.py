"""The RT-DETR batch contract: the contract batch and the per-dataset mix (no catalog, no GPU)."""

import math

import torch


def _images(count: int, dataset: int, targets: torch.Tensor | None = None):
    from handtrack.data.rtdetr_batches import DetectorImages

    return DetectorImages(images=torch.full((count, 3, 640, 640), dataset, dtype=torch.uint8),
                          targets=torch.full((count, 2, 4), math.nan) if targets is None else targets, visible=torch.zeros((count, 2), dtype=torch.int64),
                          camera=torch.zeros(count, dtype=torch.int64), keys=[("s", i) for i in range(count)])


def test_to_batch_keeps_target_hands_with_classes_and_negatives() -> None:
    from handtrack.data.rtdetr_batches import to_batch

    targets = torch.full((2, 2, 4), math.nan)
    targets[0, 1] = torch.tensor([0.5, 0.5, 0.2, 0.3])
    images = _images(2, 0, targets)
    images.visible[0, 1] = 7
    batch = to_batch(images)
    assert batch.pixel_values.dtype == torch.float32 and batch.pixel_values.shape == (2, 3, 640, 640) and float(batch.pixel_values.max()) <= 1.0
    assert batch.labels[0]["class_labels"].tolist() == [2] and torch.allclose(batch.labels[0]["boxes"], targets[0, 1:])
    assert batch.labels[1]["class_labels"].numel() == 0 and batch.labels[1]["boxes"].shape == (0, 4)  # a negative image
    assert batch.visible[0].tolist() == [7]


def test_batches_mix_datasets_by_share_and_stop_when_a_source_ends() -> None:
    from handtrack.data.rtdetr_batches import RtdetrBatches

    first = iter([_images(4, 0) for _ in range(3)])
    second = iter([_images(4, 1) for _ in range(3)])
    batches = RtdetrBatches([first, second], batch_size=4, pool=4, seed=0)
    try:
        seen = [(batch.pixel_values.flatten(1).max(1).values * 255).round().tolist() for batch in batches]
    finally:
        batches.close()
    assert len(seen) >= 3 and all(sorted(d) == [0, 0, 1, 1] for d in seen)


def test_batches_reraise_a_producer_error() -> None:
    import pytest

    from handtrack.data.rtdetr_batches import RtdetrBatches

    def failing():
        yield _images(2, 0)
        raise RuntimeError("catalog gone")

    batches = RtdetrBatches([failing()], batch_size=2, pool=4)
    with pytest.raises(RuntimeError, match="catalog gone"):
        list(batches)
    batches.close()
