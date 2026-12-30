"""Coverage of visible person pixels (synthetic shapes)."""

import numpy as np

from posekit.eval.people_coverage import Coverage, mask_coverage


def test_a_missing_hand_shows_as_a_hole() -> None:
    """A body with a hand; the mask holds the body only: the hand is one uncovered piece, growing does not reach it all."""
    visible = np.zeros((100, 100), dtype=bool)
    visible[20:80, 30:50] = True
    visible[40:50, 50:70] = True
    mask = visible.copy()
    mask[:, 50:] = False
    plain: Coverage = mask_coverage(mask, visible, grow_px=0)
    assert (plain.visible_px, plain.uncovered_px, plain.largest_hole_px, plain.spill_px) == (1400, 200, 200, 0)
    assert mask_coverage(mask, visible, grow_px=5).uncovered_px == 150


def test_spill_counts_mask_far_from_people() -> None:
    """A mask blob on the background is spill; a rim of a few pixels is not."""
    visible = np.zeros((100, 100), dtype=bool)
    visible[20:40, 20:40] = True
    mask = np.zeros_like(visible)
    mask[17:43, 17:43] = True
    mask[80:90, 80:90] = True
    result: Coverage = mask_coverage(mask, visible, grow_px=0)
    assert (result.uncovered_px, result.spill_px) == (0, 100)


def test_growing_is_the_same_in_all_directions() -> None:
    """A pixel at (2, 1) or (1, 2) is 2.24 away: outside a margin of 2 px, inside one of 3 px."""
    for offset in ((2, 1), (1, 2)):
        mask, visible = np.zeros((9, 9), bool), np.zeros((9, 9), bool)
        mask[4, 4], visible[4 + offset[0], 4 + offset[1]] = True, True
        assert mask_coverage(mask, visible, grow_px=2).uncovered_px == 1
        assert mask_coverage(mask, visible, grow_px=3).uncovered_px == 0
