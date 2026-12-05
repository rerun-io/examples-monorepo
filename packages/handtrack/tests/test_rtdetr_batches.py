"""RtdetrBatches: the per-dataset mix, error hand-off and cancellation (no catalog, no GPU)."""

import math

import torch


def _images(count: int, dataset: int, targets: torch.Tensor | None = None):
    from handtrack.data.rtdetr_batches import DetectorImages

    return DetectorImages(images=torch.full((count, 3, 640, 640), dataset, dtype=torch.uint8),
                          targets=torch.full((count, 2, 4), math.nan) if targets is None else targets, visible=torch.zeros((count, 2), dtype=torch.int64),
                          camera=torch.zeros(count, dtype=torch.int64), keys=[("s", i) for i in range(count)])


def test_batches_draw_every_image_once_half_from_each_source() -> None:
    from handtrack.data.rtdetr_batches import RtdetrBatches

    def source(dataset: int):
        for chunk in range(3):
            targets = torch.full((4, 2, 4), math.nan)
            targets[:, 0] = torch.tensor([0.5, 0.5, 0.2, 0.2])
            images = _images(4, dataset, targets)
            images.visible[:, 0] = torch.arange(4) + 4 * chunk + 100 * dataset  # an identity per image
            yield images

    batches = RtdetrBatches([source(0), source(1)], batch_size=4, pool=4, seed=0)
    try:
        drawn = [int(v) for batch in batches for v in batch.visible[:, 0]]
    finally:
        batches.close()
    assert sorted(drawn) == list(range(12)) + list(range(100, 112))  # six batches, no image twice or lost
    assert all(sum(v >= 100 for v in drawn[k:k + 4]) == 2 for k in range(0, 24, 4))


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


def test_close_ends_producers_blocked_on_a_full_queue() -> None:
    import time

    from handtrack.data.rtdetr_batches import RtdetrBatches

    def endless():
        while True:
            yield _images(2, 0)

    batches = RtdetrBatches([endless()], batch_size=2, pool=2)
    time.sleep(0.5)  # the queue fills and the producer blocks on put
    started = time.monotonic()
    batches.close()
    assert time.monotonic() - started < 5 and not any(thread.is_alive() for thread in batches.threads)
