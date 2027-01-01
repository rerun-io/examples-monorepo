"""What the stages hand to each other: layer and file names, the joints, and the score report. No stage logic."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

from jaxtyping import Float32, Int64
from numpy import ndarray
from serde import serde

CLIP_LAYER: str = "clip"
"""The clip recording's name; it is the base of the layers that the other stages write."""
JOINTS_LAYER: str = "joints"
"""Triangulated COCO-133 joints per person."""
BODIES_LAYER: str = "bodies"
"""Every person's fitted body: its shape once, its pose per frame."""
HELD_LAYER: str = "held"
"""One straight thing in each person's hand, such as a sword, and the pixels that show it."""
ROOM_LAYER: str = "room"
"""Plates, their depth and normals; the trained room beside it as a checkpoint."""
GENERATED_ROOM_LAYER: str = "generated_room"
"""Generated pictures of the room between the input cameras, their asked and fitted cameras, and the people in them."""
REFINED_ROOM_LAYER: str = "refined_room"
"""Pictures of the half-trained room along a path, cleaned, that the second half of its training looks at; that room beside them as a checkpoint."""
PEOPLE_LAYER: str = "people"
"""Trained people, one layer per window (``window_layer``), each with a checkpoint."""
SCENE_LAYER: str = "scene"
"""Room and people as one animated splat clip, one layer per window."""
PRED_ROOT: str = "/world/pred/studiorecon"
"""Root of the package's 3D entities."""
ROOM_SPLATS: str = f"{PRED_ROOT}/room/splats"
"""The room alone, one static ``GaussianSplats3D``: for a view without people. All windows of a room hold the same one."""
WINDOW: int = 0
"""A scene has one window of people so far."""

Method: TypeAlias = Literal["ours", "ours_clean_room", "nearest_camera", "mean_colour"]
"""Who made the scored picture: this pipeline, the same with its people drawn over the cleaned picture of the room
(``clean_up.clean_view``), a copy of the nearest input camera's frame, or one flat colour."""
Region: TypeAlias = Literal["full", "people"]
"""The whole frame against the original pixels, or the padded box of the people in it."""


def window_layer(layer: str, window: int) -> str:
    """The layer of one window, e.g. ``people_w000``."""
    return f"{layer}_w{window:03d}"


def splats_entity(window: int) -> str:
    """The one entity that holds room and people of a window: a viewer sorts only the splats of one entity."""
    return f"{PRED_ROOT}/window_{window:03d}/splats"


def people_splats_entity(window: int) -> str:
    """The people of a window alone, one ``AnimatedSogSplats3D``: for a view without the room. Do not show it together with ``splats_entity``."""
    return f"{PRED_ROOT}/window_{window:03d}/people_splats"


def layer_file(folder: Path, layer: str, segment: str) -> Path:
    """Where a scene folder holds one layer of its segment."""
    return folder / layer / f"{segment}.rrd"


def checkpoint_file(folder: Path, layer: str, segment: str) -> Path:
    """Where a scene folder holds a layer's trained model (``TrainedClip.save``)."""
    return folder / layer / f"{segment}.pt"


@dataclass(frozen=True, slots=True)
class Joints:
    """World joints of the people to reconstruct, metres."""

    people: tuple[int, ...]
    """The ids of ``ClipPeople.people``, in the order of the first axis."""
    frame_indices: Int64[ndarray, " frames"]
    """``frame_index`` of each frame."""
    xyz: Float32[ndarray, "people frames 133 3"]
    """COCO-133. NaN where fewer than two cameras agree for longer than 0.5 s (shorter gaps are bridged), where a joint breaks
    the length of its bones, and for the 68 face landmarks (23 to 90)."""
    confidence: Float32[ndarray, "people frames 133"]
    """0 where ``xyz`` is NaN."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Score:
    """One method on one held-out camera, the mean over the frames that show the region."""

    camera: str
    method: Method
    region: Region
    psnr: float
    ssim: float
    lpips: float
    frames: int
    """Number of those frames: a frame without people has no people score."""
    mask_iou: float | None
    """People drawn against the people of the scorer's own masks; None for the baselines and the full frame."""
    warp_l2: float | None
    """Steadiness: L2 between a picture and the one before it after optical flow; None where it was not computed."""
    nearest_input: str
    """The input camera with the smallest angle around the people."""
    angle_deg: float
    """That angle."""
    distance_m: float
    """Distance between the two cameras."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Report:
    """The scores of one run on one scene."""

    scene: str
    commit: str
    """The commit that trained the room and the people (both when they differ), ``-dirty`` with uncommitted changes; empty without a model."""
    seed: int
    frames: int
    size_wh: tuple[int, int]
    people: tuple[int, ...]
    """People in the model."""
    left_out: dict[int, str]
    """People to reconstruct who are not in the model, and why. Posekit's doubtful people are not among them."""
    seconds: dict[str, float]
    """Wall time per layer from its run record (the clip has none), and of the scorer."""
    scores: tuple[Score, ...]
    authors_camera: tuple[Score, ...] = ()
    """Scores of the camera whose video the authors publish, on the part of the picture that they show; not among ``scores``."""
