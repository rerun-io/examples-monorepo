"""How completely masks cover the visible parts of people, at full image size: the question a person remover asks.

Mean IoU hides a missing hand. Here the uncovered pixels count by themselves: how many remain after the mask is grown a
little, and how large the largest uncovered piece is.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from jaxtyping import Bool, UInt8
from numpy import ndarray

from posekit.multiview_people.layer import grow_mask


@dataclass(frozen=True, slots=True)
class Coverage:
    """One image."""

    visible_px: int
    """Reference person pixels."""
    uncovered_px: int
    """Reference pixels outside the grown mask."""
    largest_hole_px: int
    """Pixels of the largest connected uncovered piece (a hand or a head is a few hundred at 1080p)."""
    spill_px: int
    """Mask pixels (not grown) farther than ``spill_margin_px`` from any reference pixel."""


def mask_coverage(mask: Bool[ndarray, "h w"], visible: Bool[ndarray, "h w"], *, grow_px: int, spill_margin_px: int = 8) -> Coverage:
    """Compare a mask with the visible person pixels.

    Args:
        mask: The mask a remover would get, before growing.
        visible: Reference pixels.
        grow_px: Radius by which the remover grows the mask.
        spill_margin_px: Mask pixels this close to the reference are not spill.

    Returns:
        The image's counts.
    """
    uncovered: Bool[ndarray, "h w"] = visible & ~grow_mask(mask, grow_px)
    pieces: UInt8[ndarray, "h w"] = uncovered.astype(np.uint8)
    areas: ndarray = cv2.connectedComponentsWithStats(pieces, connectivity=8)[2][1:, cv2.CC_STAT_AREA]
    return Coverage(
        visible_px=int(visible.sum()),
        uncovered_px=int(uncovered.sum()),
        largest_hole_px=int(areas.max()) if len(areas) else 0,
        spill_px=int((mask & ~grow_mask(visible, spill_margin_px)).sum()),
    )
