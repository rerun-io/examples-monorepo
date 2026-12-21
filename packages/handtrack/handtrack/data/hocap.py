"""HO-Cap (``dataforge.full.hocap``) as a test set of the DetNet and KeyNet evaluations: never trained on, every segment unseen.

Eight fixed RealSense cameras (``/world/rig_00..07/cam_00``, 640x480 AV1, stored upright, posed in the world frame: their rigs carry
no transform); ``rig_08`` is the moving HoloLens and is not used. Labels are the MANO joints as COCO-133 keypoints, in the world
(``/world/gt/coco133_xyz``) and projected per camera (``<camera>/pinhole/coco133_uv``, confidence 1 inside the image, else 0).
HO-Cap fits MANO only to the hands a task uses (``mano_sides``), so a hand without a fit on a frame
(no finite ``/world/gt/hands/<side>/mano:translation`` on that frame) can still be in view: it is labelled PARTIAL (scored neither present nor absent)
and the image still scores the other hand. Its label kind is ``coco133_mano`` (``rerun_source.coco133_row_labels``,
``keynet_rerun.coco3d_row_truth``; columns in ``label_fields.label_columns``).
"""

import dataclasses

import torch
from jaxtyping import Bool, Float32
from torch import Tensor

from handtrack.data.keynet_holdout_cuts import HoldoutCut
from handtrack.geometry.letterbox import Letterbox
from handtrack.labels.coco2d import Coco2dHands, coco133_hands
from handtrack.labels.validity import HandLabel

HOCAP: str = "dataforge.full.hocap"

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


def hocap_hands(uv: Float32[Tensor, "n 133 2"], confidence: Float32[Tensor, "n 133"], present: Bool[Tensor, "n 2"], letterbox: Letterbox) -> Coco2dHands:
    """``coco133_hands`` with every image valid and a hand without a MANO fit PARTIAL, instead of dropping the image."""
    hands: Coco2dHands = coco133_hands(uv, confidence, torch.ones_like(present), letterbox)
    return dataclasses.replace(hands, hand_label=torch.where(present, hands.hand_label, torch.full_like(hands.hand_label, int(HandLabel.PARTIAL))))
