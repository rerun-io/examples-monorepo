"""HO-Cap (``dataforge-hocap``) as a test set of the DetNet and KeyNet evaluations: never trained on, every segment unseen.

Eight fixed RealSense cameras (``/world/rig_00..07/cam_00``, 640x480 AV1, stored upright, posed in the world frame: their rigs carry
no transform); ``rig_08`` is the moving HoloLens and is not used. Labels are the MANO joints as COCO-133 keypoints, in the world
(``/world/gt/coco133_xyz``) and projected per camera (``<camera>/pinhole/coco133_uv``, confidence 1 inside the image, else 0).
HO-Cap fits MANO only to the hands a task uses (``mano_sides``), so a hand without a fit on a frame
(no finite ``/world/gt/hands/<side>/mano:translation`` on that frame) can still be in view: it is labelled PARTIAL (scored neither present nor absent)
and the image still scores the other hand.
"""

import dataclasses

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Bool, Float32, Int64
from numpy import ndarray
from torch import Tensor

from handtrack.data.keynet_holdout_cuts import HoldoutCut
from handtrack.data.label_fields import HANDS, dense_rows
from handtrack.data.rerun_source import SIDES, FrameLabels, SourceSpec, _empty_labels, camera_letterbox
from handtrack.geometry.letterbox import Letterbox
from handtrack.labels.coco2d import Coco2dHands, coco133_hands
from handtrack.labels.validity import HandLabel

HOCAP: str = "dataforge-hocap"
HOCAP_UV: str = "coco133_uv"
"""The per-camera keypoint entity under ``<camera>/pinhole`` (the other 2D-keypoint datasets store ``coco133_uv_projected``)."""

HOCAP_HOLDOUT_SEGMENTS: tuple[str, ...] = (
    "hocap__subject_1__20231025_170105", "hocap__subject_2__20231022_202617", "hocap__subject_2__20231023_164242",
    "hocap__subject_3__20231024_154531", "hocap__subject_3__20231024_161209", "hocap__subject_3__20231024_162028",
    "hocap__subject_3__20231024_162327", "hocap__subject_4__20231026_162155", "hocap__subject_4__20231026_162248",
    "hocap__subject_4__20231026_163223", "hocap__subject_5__20231027_113202", "hocap__subject_7__20231022_193506",
    "hocap__subject_7__20231022_193630", "hocap__subject_7__20231022_193809", "hocap__subject_8__20231024_180111",
    "hocap__subject_8__20231024_181413",
)
"""The KeyNet holdout's segments: ``random.Random(0).sample`` of the 64 sorted segment ids, 16 of them, sorted."""
HOCAP_HOLDOUT_CUTS: tuple[HoldoutCut, ...] = tuple(HoldoutCut(s, c, range(40, 440, 25)) for s in range(len(HOCAP_HOLDOUT_SEGMENTS)) for c in range(8))
"""Every camera of every holdout segment at 16 frames 25 apart (the shortest segment has 446 frames)."""


def mano_present(table: pa.Table) -> Bool[ndarray, "f 2"]:
    """Per row and side (left, right): the frame has a MANO fit of that hand, i.e. a finite ``mano:translation`` on that row
    (``mano:present`` is a static per-segment flag, so it cannot say which frames are fitted)."""
    out: Bool[ndarray, "f 2"] = np.zeros((table.num_rows, 2), dtype=bool)
    for side, name in enumerate(SIDES):
        column: str = f"{HANDS}/{name}/mano:translation"
        if column in table.column_names:
            values, has = dense_rows(table[column], 1, inner=3)
            out[:, side] = has & np.isfinite(values).all(axis=(1, 2))
    return out


def hocap_hands(uv: Float32[Tensor, "n 133 2"], confidence: Float32[Tensor, "n 133"], present: Bool[Tensor, "n 2"], letterbox: Letterbox) -> Coco2dHands:
    """``coco133_hands`` with every image valid and a hand without a MANO fit PARTIAL, instead of dropping the image."""
    hands: Coco2dHands = coco133_hands(uv, confidence, torch.ones_like(present), letterbox)
    return dataclasses.replace(hands, hand_label=torch.where(present, hands.hand_label, torch.full_like(hands.hand_label, int(HandLabel.PARTIAL))))


def hocap_labels(dataset, spec: SourceSpec, segment: str) -> FrameLabels:
    """DetNet labels of one segment: ``rerun_source.coco133_labels`` with HO-Cap's keypoint entity and MANO-fit trust."""
    statics: pa.Table = dataset.filter_segments([segment]).filter_contents([f"{c}/pinhole" for c in spec.cameras]).reader(index=None).to_arrow_table()
    entities: list[str] = [f"{c}/pinhole/{HOCAP_UV}" for c in spec.cameras] + [f"{HANDS}/{s}/mano" for s in SIDES]
    table: pa.Table = dataset.filter_segments([segment]).filter_contents(entities).reader(index="frame_index").to_arrow_table()
    frames: Int64[ndarray, "f"] = np.asarray(table["frame_index"].to_numpy(zero_copy_only=False), dtype=np.int64)
    out: FrameLabels = _empty_labels(int(frames.max()) + 1 if len(frames) else 0, len(spec.cameras))
    present: Bool[Tensor, "f 2"] = torch.from_numpy(mano_present(table))
    at: Tensor = torch.from_numpy(frames)
    for c, camera in enumerate(spec.cameras):
        width, height = (int(v) for v in statics[f"{camera}/pinhole:Pinhole:resolution"][0].as_py()[0])
        uv, has_points = dense_rows(table[f"{camera}/pinhole/{HOCAP_UV}:Points2D:positions"], 133, inner=2)
        weight, has_weight = dense_rows(table[f"{camera}/pinhole/{HOCAP_UV}:simplecv.KeypointConfidence2D:confidences"], 133)
        usable: Bool[ndarray, "f"] = has_points & has_weight
        uv[~usable] = np.nan
        weight = np.where(usable[:, None], weight, np.float32(0.0))
        hands: Coco2dHands = hocap_hands(torch.from_numpy(uv), torch.from_numpy(weight), present, camera_letterbox(spec, c, width, height))
        out.image_valid[at, c] = hands.image_valid & torch.from_numpy(usable)
        out.hand_label[at, c] = hands.hand_label
        out.circles[at, c] = hands.circles
        out.net_xy[at, c] = hands.net_xy
        out.in_front[at, c] = hands.in_front
    return out
