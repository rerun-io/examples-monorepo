"""The parts of the skinned training that need no GPU."""

import numpy as np
import pytest
import torch

pytest.importorskip("gsplat")

from studiorecon.skinned import between, multiply, people_box, spread_colours, turn_back  # noqa: E402


def test_corrections_lie_on_straight_lines_between_their_frames() -> None:
    values = between(torch.tensor([[0.0], [8.0], [0.0]]), 4, 9)
    np.testing.assert_allclose(values[:, 0], [0, 2, 4, 6, 8, 6, 4, 2, 0], atol=1e-6)


def test_the_box_holds_the_people_and_stays_in_the_picture() -> None:
    mask = torch.zeros(720, 1280, dtype=torch.bool)
    assert people_box(mask, 24) is None
    mask[700:718, 5:300] = True
    x0, y0, x1, y1 = people_box(mask, 24)
    assert (x0, y1) == (0, 720) and x1 >= 324 and y0 <= 676
    assert (x1 - x0) % 16 == 0 and (y1 - y0) % 16 == 0


def test_turning_back_undoes_a_quarter_turn() -> None:
    quarter = torch.tensor([[np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]], dtype=torch.float32)  # about z: x goes to y
    np.testing.assert_allclose(turn_back(quarter, torch.tensor([[0.0, 1.0, 0.0]])), [[1.0, 0.0, 0.0]], atol=1e-6)
    np.testing.assert_allclose(multiply(quarter, quarter), [[0.0, 0.0, 0.0, 1.0]], atol=1e-6)


def test_start_colours_are_what_was_seen_and_the_nearest_seen_skin_elsewhere() -> None:
    points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.2, 0.0, 0.0], [5.0, 0.0, 0.0]])
    sums = torch.tensor([[0.2, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    times = torch.tensor([1.0, 4.0, 0.0, 0.0])
    expected = [[0.2, 0.0, 0.0], [0.0, 0.75, 0.0], [0.0, 0.75, 0.0], [0.0, 0.75, 0.0]]
    np.testing.assert_allclose(spread_colours(points, sums, times), expected, atol=1e-6)
    np.testing.assert_allclose(spread_colours(points, sums * 0, times * 0), np.full((4, 3), 0.5))  # nothing seen: grey
