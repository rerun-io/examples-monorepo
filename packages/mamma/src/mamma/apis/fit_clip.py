"""The bodies of a short clip from a saved request (``posekit.body_fit``): landmarks on the caller's own masks, triangulation, and the
sliding-window fitter. Nobody is tracked here: the masks say who is who."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import tyro
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from numpy import ndarray
from posekit.body_fit import BodyFits, BodyRequest, FittedPerson, read_request, write_fits
from posekit.multiview_people.tracks import TrackedObject

from mamma.calibration.npz_contract import CameraCalibration
from mamma.fitting.stage import FittingStage, TickFitOutput
from mamma.fitting.window_fitter import FitResult, FitterConfig
from mamma.landmarks.estimator import LandmarkEstimator

MIN_MASK_PX: int = 200
"""A person with fewer pixels in a camera is not looked at there."""
RUN_UP: int = 20
"""Frames from the clip's start that are played backwards first. The fitter goes forward in time and is poor in its first frames."""


@dataclass
class FitClipConfig:
    """Fit the bodies of one request."""

    request: tyro.conf.Positional[Path]
    """Folder with ``request.json``, ``frames`` and ``masks``; ``fits.json`` is written into it."""
    weights: Path = Path("data/weights/ma_2d/mamma_mask_full_cvpr.safetensors")
    """Landmark network."""
    body_models: Path = Path("data/body_models")
    """Folder with ``smplx/SMPLX_NEUTRAL.npz`` and ``downsampled_verts/verts_512.pkl``."""


def main(config: FitClipConfig) -> None:
    request: BodyRequest = read_request(config.request)
    cameras: list[CameraCalibration] = [
        CameraCalibration(name=c.name, k_matrix=c.K, world_to_cam=np.linalg.inv(c.world_T_cam), width=c.size_wh[0], height=c.size_wh[1])
        for c in request.cameras
    ]
    network = LandmarkEstimator(config.weights)
    # The floor of a request need not be at z = 0, so the two floor terms are off.
    fitter = FitterConfig(
        smplx_model_dir=config.body_models, downsampled_verts_pkl=config.body_models / "downsampled_verts/verts_512.pkl",
        emit_stride=1, weight_floor=0.0, weight_floor_contact=0.0, compile_iter=False,
    )  # fmt: skip
    stage = FittingStage(cameras, fitter)
    order: list[int] = with_run_up(len(request.frame_indices), RUN_UP)
    lead: int = len(order) - len(request.frame_indices)
    found: dict[int, dict[int, FitResult]] = {person: {} for person in request.people}

    def keep(output: TickFitOutput) -> None:
        for person, fit in output.fits.items():
            if fit.frame_idx >= lead:
                found[person][fit.frame_idx - lead] = fit

    anchors: dict[int, list[int]] = {person: [0] * len(request.frame_indices) for person in request.people}
    for tick, row in enumerate(order):
        number: int = int(request.frame_indices[row])
        frames: list[UInt8[torch.Tensor, "3 h w"]] = []
        people: list[dict[int, TrackedObject]] = []
        for camera in cameras:
            picture, ids = (read_png(config.request / kind / camera.name / f"{number:06d}.png") for kind in ("frames", "masks"))
            frames.append(torch.from_numpy(picture[..., ::-1].copy()).permute(2, 0, 1).cuda())
            people.append(people_in(ids, request.people, torch.device("cuda")))
        output: TickFitOutput = stage.step(tick, network.estimate(frames, people))
        for person, (_, valid) in output.triangulated.items():
            anchors[person][row] = int(valid.sum())
        keep(output)
    for output in (*stage.drain_head(), *stage.drain()):
        keep(output)
    model = np.load(config.body_models / "smplx/SMPLX_NEUTRAL.npz", allow_pickle=True)
    parents: Int64[ndarray, " bones"] = model["kintree_table"][0].astype(np.int64)
    parents[0] = -1
    fits = BodyFits(
        faces=model["f"].astype(np.int64),
        weights=model["weights"].astype(np.float32),
        parents=parents,
        people=tuple(fitted_person(person, rows, model) for person, rows in found.items() if rows),
    )
    write_fits(config.request, fits)
    for person, points in anchors.items():
        middle, fewest = int(np.median(points)), int(np.argmin(points))
        print(
            f"person {person}: fitted in {len(found[person])} of {len(points)} frames; surface points that two cameras agree on: {middle} in the middle frame, "
            f"fewest {points[fewest]} at frame {request.frame_indices[fewest]}"
        )


def with_run_up(frames: int, run_up: int) -> list[int]:
    """The rows of a clip in the order in which the fitter sees them: its first ones backwards, then all of them forwards."""
    return [*range(min(run_up, frames - 1), 0, -1), *range(frames)]


def people_in(ids: UInt8[ndarray, "h w"], people: tuple[int, ...], device: torch.device) -> dict[int, TrackedObject]:
    """The people of one picture with their boxes, from its id image."""
    seen: dict[int, TrackedObject] = {}
    for person in people:
        mask: Bool[ndarray, "h w"] = ids == person + 1
        if mask.sum() < MIN_MASK_PX:
            continue
        rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        box: Float32[ndarray, "4"] = np.array([columns[0], rows[0], columns[-1] + 1, rows[-1] + 1], dtype=np.float32)
        seen[person] = TrackedObject(obj_id=person, mask=torch.from_numpy(mask).to(device), bbox_xyxy=box, score=1.0)
    return seen


def fitted_person(person: int, fits: dict[int, FitResult], model: Mapping[str, ndarray]) -> FittedPerson:
    """One person's fits in the terms of plain skinning: a rest skin of their own shape, and turns in which a zero hand is flat."""
    rows: list[int] = sorted(fits)
    betas: Float64[ndarray, " nb"] = np.median(np.stack([fits[row].betas for row in rows]), axis=0).astype(np.float64)
    skin: Float64[ndarray, "v 3"] = model["v_template"] + model["shapedirs"][:, :, : len(betas)] @ betas
    poses: Float32[ndarray, "found 55 3"] = np.stack([fits[row].pose for row in rows]).reshape(len(rows), 55, 3).astype(np.float32)
    for side, bones in (("l", slice(25, 40)), ("r", slice(40, 55))):  # the fitter's zero is the model's mean hand
        poses[:, bones] += model[f"hands_mean{side}"].reshape(15, 3).astype(np.float32)
    return FittedPerson(
        person=person,
        frames=np.array(rows, dtype=np.int64),
        rest_vertices=skin.astype(np.float32),
        rest_joints=(model["J_regressor"] @ skin).astype(np.float32),
        poses=poses,
        places=np.stack([fits[row].trans for row in rows]).astype(np.float32),
    )


def read_png(path: Path) -> UInt8[ndarray, "h w *c"]:
    picture: ndarray | None = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if picture is None:
        raise FileNotFoundError(path)
    return picture
