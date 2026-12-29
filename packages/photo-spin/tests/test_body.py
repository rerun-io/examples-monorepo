"""Whether a body fits a photo, and the turntable of a simple body."""

import math

import numpy as np
import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError
from jaxtyping import Bool, Float32
from numpy import ndarray

from photo_spin.body import Body, BodyModel, fit_problem
from photo_spin.matte import CutOut
from photo_spin.spin import Models, follow_body
from photo_spin.turntable import Stage

pytest.importorskip("open3d", reason="open3d is only in the photo-spin environments")
SIZE: tuple[int, int] = (96, 168)


def box_body() -> Body:
    """A tall box with a peg to the picture's right, 3 m away; every joint is in its middle."""
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float32)
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    trunk = corners * (0.4, 1.6, 0.4) + (-0.2, -0.8, 2.8)
    peg = corners * (0.3, 0.1, 0.1) + (0.2, -0.05, 2.95)
    joints: Float32[ndarray, "70 3"] = np.tile(np.array([[0.0, 0.0, 3.0]], dtype=np.float32), (70, 1))
    pixels: Float32[ndarray, "70 2"] = np.tile(np.array([[48.0, 84.0]], dtype=np.float32), (70, 1))
    return Body(np.concatenate([trunk, peg]).astype(np.float32), np.concatenate([faces, faces + 8]).astype(np.int64), joints, pixels, 200.0)


def outline(stage: Stage, turn: float) -> Bool[ndarray, "h w"]:
    return np.isfinite(stage.depth(turn))


def test_the_right_side_of_the_person_comes_first_and_the_turn_closes() -> None:
    stage: Stage = Stage(box_body(), SIZE)
    columns = np.nonzero(outline(stage, 0.0).any(axis=0))[0]
    assert columns.max() - 48 > 48 - columns.min() + 5  # the peg points right
    # The front goes to the right of the picture, so what was on the right goes away from the camera.
    row = stage.depth(0.25)[84]
    assert np.isfinite(row).any() and row[48] == pytest.approx(stage.axis[2] - 0.2, abs=0.02)
    assert stage.turned(np.array([[0.5, 0.0, stage.axis[2]]]), 0.25)[0, 2] > stage.axis[2]
    assert np.array_equal(outline(stage, 0.0), outline(stage, 1.0))


def test_a_body_ends_where_the_photo_ends_but_not_for_a_few_pixels() -> None:
    stage: Stage = Stage(box_body(), SIZE)
    whole: Bool[ndarray, "h w"] = outline(stage, 0.0)
    lowest: int = int(np.nonzero(whole.any(axis=1))[0].max())
    assert stage.floor(whole, whole) == math.inf
    cut: Bool[ndarray, "h w"] = whole.copy()
    cut[lowest - 30 :] = False
    level: float = stage.floor(whole, cut)
    shown = np.nonzero(np.isfinite(stage.depth(0.0, level)).any(axis=1))[0]
    assert shown.max() == pytest.approx(lowest - 31, abs=2)


def test_only_a_body_that_lies_on_the_person_fits() -> None:
    body: Body = box_body()
    shape: Bool[ndarray, "h w"] = outline(Stage(body, SIZE), 0.0)
    assert fit_problem(shape, body.joints_xy, shape) == ""
    beside: Bool[ndarray, "h w"] = np.roll(shape, 25, axis=1)
    assert "does not fit" in fit_problem(shape, body.joints_xy, beside)
    knees_only: Bool[ndarray, "h w"] = shape.copy()
    knees_only[110:] = False
    assert fit_problem(shape, body.joints_xy, knees_only) == ""


def test_a_person_too_faint_for_a_body_gets_the_video_without_it() -> None:
    cut: CutOut = CutOut(torch.zeros(1, 3, 40, 20, dtype=torch.uint8), torch.full((1, 40, 20), 76, dtype=torch.uint8))
    answer = follow_body(Models(), np.zeros((1344, 768, 3), dtype=np.uint8), cut, "portrait", lambda _: None)
    assert isinstance(answer, str) and "faint" in answer


def test_without_access_to_the_body_model_the_video_is_made_without_it(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_weights(_self: BodyModel) -> None:
        raise LocalEntryNotFoundError("not in the cache")

    monkeypatch.setattr(BodyModel, "__init__", no_weights)
    cut: CutOut = CutOut(torch.zeros(1, 3, 40, 20, dtype=torch.uint8), torch.full((1, 40, 20), 255, dtype=torch.uint8))
    answer = follow_body(Models(), np.zeros((1344, 768, 3), dtype=np.uint8), cut, "portrait", lambda _: None)
    assert isinstance(answer, str) and "request access" in answer
