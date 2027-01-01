"""Which of the found shadows belong to a person: the ones that start at the feet, in one direction through the clip."""

from typing import Any

import numpy as np
import pytest
import torch
from jaxtyping import Bool
from numpy import ndarray

from h3_edit import shadow as module
from h3_edit.shadow import own_shadows, with_shadow

SIZE: tuple[int, int] = (120, 200)


def box(top: int, bottom: int, left: int, right: int) -> Bool[ndarray, "h w"]:
    mask: Bool[ndarray, "h w"] = np.zeros(SIZE, dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def clip(frames: int = 12) -> tuple[Bool[ndarray, "n h w"], list[list[Bool[ndarray, "h w"]]]]:
    """A person who walks to the right; the shadow lies to the right of the feet."""
    person: list[ndarray] = [box(20, 80, 40 + 2 * index, 60 + 2 * index) for index in range(frames)]
    return np.stack(person), [[box(76, 84, 60 + 2 * index, 110 + 2 * index)] for index in range(frames)]


def test_a_shadow_at_the_feet_is_the_persons() -> None:
    person, found = clip()
    mine: Bool[ndarray, "n h w"] = own_shadows(person, np.zeros_like(person), found).mask
    assert all(mine[index][found[index][0]].all() for index in range(12))


def test_shadows_elsewhere_are_not() -> None:
    """The first lies far away. The second touches the feet for a moment, on the side where the person's shadow never is."""
    person, found = clip()
    tree, branch = box(100, 116, 0, 50), box(76, 84, 5, 46)
    for shadows in found:
        shadows.append(tree)
    found[3].append(branch)
    mine: Bool[ndarray, "n h w"] = own_shadows(person, np.zeros_like(person), found).mask
    assert not mine[:, tree].any() and not mine[3][branch & ~box(60, 95, 30, 80)].any()


def test_a_frame_without_a_shadow_takes_it_from_its_neighbours() -> None:
    """It moves with the feet."""
    person, found = clip()
    right: Bool[ndarray, "h w"] = found[5][0]
    found[5] = []
    found[8] = [box(76, 84, 76, 80)]  # only a piece of it
    mine: Bool[ndarray, "n h w"] = own_shadows(person, np.zeros_like(person), found).mask
    assert mine[5][right].mean() > 0.95 and mine[8].sum() > 0.8 * mine[7].sum()


def test_a_ball_in_the_mask_is_not_the_feet() -> None:
    person, found = clip()
    person[4] |= box(110, 114, 150, 154)
    mine: Bool[ndarray, "n h w"] = own_shadows(person, np.zeros_like(person), found).mask
    assert mine[4][found[4][0]].all() and not mine[4][105:].any()


def test_the_shadow_of_a_person_who_stays_stays() -> None:
    person, found = clip()
    other: Bool[ndarray, "n h w"] = np.repeat(box(20, 80, 140, 160)[None], 12, axis=0)
    theirs: Bool[ndarray, "h w"] = box(76, 84, 160, 195)
    for shadows in found:
        shadows[:] = [shadows[0] & ~box(0, 120, 125, 200), theirs]
    assert not own_shadows(person, other, found).mask[:, theirs].any()


def test_without_any_shadow_only_the_ground_at_the_shoes_is_added() -> None:
    person, _ = clip()
    mine: Bool[ndarray, "n h w"] = own_shadows(person, np.zeros_like(person), [[] for _ in range(12)]).mask
    assert mine[0, 80:84, 40:60].all() and not mine[0, 100:].any() and not mine[0, :50].any()


def test_a_clip_without_the_person_stays_as_it_is() -> None:
    nobody: Bool[ndarray, "n h w"] = np.zeros((3, *SIZE), dtype=bool)
    assert not own_shadows(nobody, nobody, [[box(76, 84, 60, 110)]] * 3).mask.any()


def test_a_large_video_gets_a_mask_of_its_own_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """SAM 3 looks at a smaller picture."""
    person, found = clip()
    seen: list[tuple[int, ...]] = []

    def fake(video: torch.Tensor, _on_stage: Any) -> list[list[ndarray]]:
        seen.append(tuple(video.shape))
        return found

    monkeypatch.setattr(module, "find_shadows", fake)
    monkeypatch.setattr(module, "WIDTH", 200)
    large: torch.Tensor = torch.from_numpy(person).repeat_interleave(3, 1).repeat_interleave(3, 2)
    lines: list[str] = []
    mask: torch.Tensor = with_shadow(torch.zeros(12, 3, 360, 600, dtype=torch.uint8), large, torch.zeros_like(large), lines.append)
    assert seen == [(12, 3, 120, 200)] and mask.shape == (12, 360, 600)
    assert (mask | ~large).all() and mask[0, 3 * 80, 3 * 100] and "12 of 12" in lines[-1]


def test_when_one_of_two_people_leaves_the_shadow_does_not_jump() -> None:
    """The middle of the feet of two people is not a place that moves with them."""
    left, right = box(20, 80, 20, 40), box(20, 80, 120, 140)
    person: Bool[ndarray, "n h w"] = np.stack([left | right] * 5 + [left] * 7)
    found: list[list[Bool[ndarray, "h w"]]] = [[box(76, 84, 40, 70), box(76, 84, 140, 170)] for _ in range(5)] + [[box(76, 84, 40, 70)] for _ in range(7)]
    found[5] = []
    mine: Bool[ndarray, "n h w"] = own_shadows(person, np.zeros_like(person), found).mask
    assert mine[5][box(76, 84, 40, 70)].all() and not mine[5, :, 75:].any()


def test_a_filled_gap_leaves_the_ground_of_a_person_who_stays() -> None:
    """For one frame the other person steps onto the end of the shadow."""
    person, found = clip()
    other: Bool[ndarray, "n h w"] = np.zeros_like(person)
    other[5] = box(20, 80, 112, 124)
    found[5] = []
    mine: Bool[ndarray, "n h w"] = own_shadows(person, other, found).mask
    assert mine[5][box(77, 83, 72, 85)].all() and not mine[5][box(0, 120, 105, 200)].any()


def test_the_frames_with_a_shadow_are_counted() -> None:
    person, found = clip()
    assert own_shadows(person, np.zeros_like(person), found).frames == 12
    assert own_shadows(person, np.zeros_like(person), [[] for _ in found]).frames == 0
