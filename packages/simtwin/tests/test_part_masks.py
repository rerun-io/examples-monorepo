from pathlib import Path

import numpy as np

from simtwin.part_masks import combine, overlay, read_masks, write_masks


def test_priority_and_fill():
    mask = np.array([[True] * 7 + [False]])
    parts = {i: np.arange(8)[None, :] >= k for k, i in enumerate((1, 3, 4, 5, 2, 6), 1)}
    assert combine(mask, parts).tolist() == [[1, 1, 3, 4, 5, 2, 6, 0]]


def test_roundtrip(tmp_path: Path):
    path = tmp_path / "front.h5"
    labels = np.ones((2, 10, 12), np.uint8)
    write_masks(path, [1, 4], labels)
    frames, data = read_masks(path)
    assert frames.tolist() == [1, 4]
    np.testing.assert_array_equal(data, labels)


def test_overlay():
    image = np.zeros((40, 300, 3), np.uint8)
    result = overlay(image, np.ones(image.shape[:2], np.uint8))
    assert result.shape[1] == 600 and result[0, 300:].any() and result[40:].any()
