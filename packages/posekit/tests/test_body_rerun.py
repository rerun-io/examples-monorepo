"""What ``log_people`` sends for a still image versus a frame of a video logged once as a VideoStream (CPU-only)."""

import gc
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
import pytest
import rerun as rr
import torch
from jaxtyping import Bool, Float32, UInt8
from numpy import ndarray
from torch import Tensor

from posekit import body_rerun
from posekit.apis.body3d import Body3dFrame, log_body3d_frame
from posekit.body_rerun import PeopleLogger, log_people
from posekit.models.sam3d_body import MHR_PARAMETER_WIDTHS, ROOT_INDICES, Sam3dBodyReconstruction
from posekit.predictions import BoxDetections, Keypoints3d
from posekit.skeletons import MHR_70

HEIGHT: int = 48
WIDTH: int = 64
ROOT: Path = Path("/world")


def one_person(count: int = 1) -> Sam3dBodyReconstruction:
    """``count`` identical synthetic people inside a 64x48 frame."""

    def zeros(*shape: int) -> Tensor:
        return torch.zeros(count, *shape, dtype=torch.float32)

    return Sam3dBodyReconstruction(
        keypoints=Keypoints3d(
            torch.full((count, 70, 2), 10.0), zeros(70), torch.ones(count, 70), torch.zeros(count, dtype=torch.int64), MHR_70, ROOT_INDICES, zeros(70, 3) + 1.0
        ),
        boxes=torch.tensor([[4.0, 4.0, 20.0, 30.0]]).repeat(count, 1),
        vertices=torch.rand(count, 6, 3),
        faces=torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int64),
        translation=zeros(3),
        focal_length=torch.full((count,), 80.0),
        global_rotation=zeros(3),
        **{name: zeros(width) for name, width in MHR_PARAMETER_WIDTHS.items()},
        joint_coordinates=zeros(4, 3),
        joint_rotations=zeros(4, 3, 3),
        left_hand_boxes=None,
        right_hand_boxes=None,
    )


def person_mask() -> Bool[ndarray, "1 h w"]:
    mask: Bool[ndarray, "1 h w"] = np.zeros((1, HEIGHT, WIDTH), dtype=bool)
    mask[0, 4:30, 4:20] = True
    return mask


@pytest.fixture
def logged(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Entity path -> last archetype logged there."""
    sent: dict[str, Any] = {}
    monkeypatch.setattr(body_rerun, "_RECORDING_LOGGERS", WeakKeyDictionary())
    monkeypatch.setattr(body_rerun, "_GLOBAL_RECORDING", (None, {}))
    monkeypatch.setattr(rr, "log", lambda entity_path, archetype, **_kwargs: sent.__setitem__(str(entity_path), archetype))
    return sent


def segmentation_hw(archetype: Any) -> tuple[int, int]:
    batches: dict[str, Any] = {batch.component_descriptor().component: batch for batch in archetype.as_component_batches()}
    image_format: dict[str, Any] = batches["SegmentationImage:format"].as_arrow_array().to_pylist()[0]
    return int(image_format["height"]), int(image_format["width"])


def test_still_image_logs_the_frame(logged: dict[str, Any]) -> None:
    rgb: UInt8[ndarray, "h w 3"] = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    log_people(one_person(), rgb, ROOT, masks=person_mask())
    assert "/world/cam/pinhole/image" in logged
    assert segmentation_hw(logged["/world/cam/pinhole/pred/segmentation_ids"]) == (HEIGHT, WIDTH)


def test_video_frame_logs_overlays_without_the_frame(logged: dict[str, Any]) -> None:
    log_people(one_person(), (HEIGHT, WIDTH), ROOT, masks=person_mask())
    assert "/world/cam/pinhole/image" not in logged, "the source video is logged once as a VideoStream, not per frame"
    for entity in (
        "/world/cam/pinhole",
        "/world/cam/pinhole/pred/bbox_0",
        "/world/cam/pinhole/pred/uv_0",
        "/world/pred/kpts3d_0",
        "/world/pred/mesh_0",
    ):
        assert entity in logged, entity
    assert segmentation_hw(logged["/world/cam/pinhole/pred/segmentation_ids"]) == (HEIGHT, WIDTH)


def test_depth_clouds_need_the_frame() -> None:
    depth: Float32[ndarray, "h w"] = np.ones((HEIGHT, WIDTH), dtype=np.float32)
    with pytest.raises(ValueError, match="Depth clouds need the frame"):
        log_people(one_person(), (HEIGHT, WIDTH), ROOT, depth_meters=depth, depth_confidence=depth, depth_intrinsics=np.eye(3, dtype=np.float32))


def test_a_frame_with_fewer_people_clears_the_rest_flat(logged: dict[str, Any]) -> None:
    log_people(one_person(2), (HEIGHT, WIDTH), ROOT, masks=np.concatenate([person_mask(), person_mask()]))
    assert not isinstance(logged["/world/pred/mesh_1"], rr.Clear)
    log_people(one_person(), (HEIGHT, WIDTH), ROOT, masks=person_mask())
    for entity in ("/world/cam/pinhole/pred/bbox_1", "/world/cam/pinhole/pred/uv_1", "/world/pred/kpts3d_1", "/world/pred/mesh_1"):
        assert isinstance(logged[entity], rr.Clear), entity
        assert logged[entity].is_recursive.as_arrow_array().to_pylist() == [False]
    assert not isinstance(logged["/world/pred/mesh_0"], rr.Clear)


def test_a_frame_without_people_clears_the_segmentation(logged: dict[str, Any]) -> None:
    log_people(one_person(), (HEIGHT, WIDTH), ROOT, masks=person_mask())
    log_people(one_person(0), (HEIGHT, WIDTH), ROOT)
    assert isinstance(logged["/world/cam/pinhole/pred/segmentation_ids"], rr.Clear)
    assert isinstance(logged["/world/pred/mesh_0"], rr.Clear)


def test_another_parent_path_clears_nothing(logged: dict[str, Any]) -> None:
    log_people(one_person(2), (HEIGHT, WIDTH), ROOT)
    log_people(one_person(), (HEIGHT, WIDTH), Path("/other"))
    assert not any(isinstance(archetype, rr.Clear) for archetype in logged.values())


def test_twenty_to_zero_to_zero_clears_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """After 20 people disappear, a second empty frame emits zero slot clears and zero mask clears."""
    events: list[tuple[str, Any]] = []
    monkeypatch.setattr(rr, "log", lambda entity_path, archetype, **_kwargs: events.append((str(entity_path), archetype)))
    logger: PeopleLogger = PeopleLogger(ROOT)

    masks_20: Bool[ndarray, "20 h w"] = np.repeat(person_mask(), 20, axis=0)
    logger.log(one_person(20), (HEIGHT, WIDTH), masks=masks_20)
    assert not any(isinstance(a, rr.Clear) for _, a in events)

    events.clear()
    logger.log(one_person(0), (HEIGHT, WIDTH))
    clears_frame_1 = [path for path, a in events if isinstance(a, rr.Clear)]
    assert len(clears_frame_1) == 20 * 4 + 1
    assert "/world/cam/pinhole/pred/segmentation_ids" in clears_frame_1

    events.clear()
    logger.log(one_person(0), (HEIGHT, WIDTH))
    clears_frame_2 = [path for path, a in events if isinstance(a, rr.Clear)]
    assert clears_frame_2 == []


def test_two_recordings_keep_independent_people_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Separate recordings never leak clears into each other."""
    events: list[tuple[str, Any]] = []
    monkeypatch.setattr(body_rerun, "_RECORDING_LOGGERS", WeakKeyDictionary())
    monkeypatch.setattr(body_rerun, "_GLOBAL_RECORDING", (None, {}))
    monkeypatch.setattr(rr, "log", lambda entity_path, archetype, **_kwargs: events.append((str(entity_path), archetype)))

    with rr.RecordingStream("rec-a", recording_id="rec-a"):
        log_people(one_person(3), (HEIGHT, WIDTH), ROOT, masks=np.repeat(person_mask(), 3, axis=0))
    events.clear()
    with rr.RecordingStream("rec-b", recording_id="rec-b"):
        log_people(one_person(0), (HEIGHT, WIDTH), ROOT)
    assert not any(isinstance(a, rr.Clear) for _, a in events), "recording B must not clear slots logged in recording A"


def test_log_body3d_frame_clears_across_repeated_calls_without_explicit_logger(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated log_body3d_frame calls on one recording share recording state and emit clears."""
    events: list[tuple[str, Any]] = []
    monkeypatch.setattr(body_rerun, "_RECORDING_LOGGERS", WeakKeyDictionary())
    monkeypatch.setattr(body_rerun, "_GLOBAL_RECORDING", (None, {}))
    monkeypatch.setattr(rr, "log", lambda entity_path, archetype, **_kwargs: events.append((str(entity_path), archetype)))
    rgb: UInt8[ndarray, "h w 3"] = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    masks_2: Tensor = torch.from_numpy(np.repeat(person_mask(), 2, axis=0))
    det_2: BoxDetections = BoxDetections(
        xyxy=torch.tensor([[4.0, 4.0, 20.0, 30.0], [4.0, 4.0, 20.0, 30.0]]),
        scores=torch.ones(2),
        frame_indices=torch.zeros(2, dtype=torch.int64),
        masks=masks_2,
    )
    det_0: BoxDetections = BoxDetections(
        xyxy=torch.zeros((0, 4)),
        scores=torch.zeros(0),
        frame_indices=torch.zeros(0, dtype=torch.int64),
        masks=None,
    )
    with rr.RecordingStream("body3d-rec", recording_id="body3d-rec"):
        log_body3d_frame(Body3dFrame(one_person(2), det_2, None, None, None), rgb, log_depth=False)
        events.clear()
        log_body3d_frame(Body3dFrame(one_person(0), det_0, None, None, None), rgb, log_depth=False)
    clears: list[str] = [path for path, archetype in events if isinstance(archetype, rr.Clear)]
    assert len(clears) == 2 * 4 + 1
    assert "/world/cam/pinhole/pred/segmentation_ids" in clears


def test_live_recordings_keep_state_and_closed_recordings_are_collected(monkeypatch: pytest.MonkeyPatch) -> None:
    """35 live recordings and >32 live roots keep their state; closing and GC drops their entries."""
    events: list[tuple[str, Any]] = []
    monkeypatch.setattr(body_rerun, "_RECORDING_LOGGERS", WeakKeyDictionary())
    monkeypatch.setattr(body_rerun, "_GLOBAL_RECORDING", (None, {}))
    monkeypatch.setattr(rr, "log", lambda entity_path, archetype, **_kwargs: events.append((str(entity_path), archetype)))
    first_root: Path = Path("/world/root_00")

    recs: list[rr.RecordingStream] = [rr.RecordingStream(f"live-{idx}", recording_id=f"live-{idx}") for idx in range(35)]
    for idx, rec in enumerate(recs):
        with rec:
            log_people(one_person(2), (HEIGHT, WIDTH), first_root, masks=np.repeat(person_mask(), 2, axis=0))
            if idx == 0:
                for root_idx in range(1, 35):
                    log_people(one_person(1), (HEIGHT, WIDTH), Path(f"/world/root_{root_idx:02d}"), masks=person_mask())
    assert len(body_rerun._RECORDING_LOGGERS) == 35

    events.clear()
    with recs[0]:
        log_people(one_person(0), (HEIGHT, WIDTH), first_root)
    clears: list[str] = [path for path, archetype in events if isinstance(archetype, rr.Clear)]
    assert len(clears) == 2 * 4 + 1
    assert f"{first_root}/cam/pinhole/pred/segmentation_ids" in clears
    assert f"{first_root}/pred/mesh_0" in clears
    assert f"{first_root}/pred/mesh_1" in clears

    del rec, recs
    gc.collect()
    assert len(body_rerun._RECORDING_LOGGERS) == 0
