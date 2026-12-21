"""HO-Cap labels (``data.hocap``): a hand without a MANO fit is PARTIAL and the image still scores the other hand."""

import math

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Bool, Float32
from torch import Tensor

from handtrack.data.hocap import HOCAP_HOLDOUT_CUTS, HOCAP_HOLDOUT_SEGMENTS, hocap_hands
from handtrack.data.label_fields import LabelColumns, hand_trust, rows_from_samples, rows_from_table
from handtrack.geometry.letterbox import letterbox_for
from handtrack.labels.coco2d import COCO_SLOTS
from handtrack.labels.validity import HandLabel


def _image(left: tuple[float, float] | None, right: tuple[float, float] | None) -> tuple[Float32[Tensor, "1 133 2"], Float32[Tensor, "1 133"]]:
    """One image with each given hand as a ring of its 20 COCO keypoints (radius 10 px), confidence 1; other slots NaN, confidence 0."""
    uv: Float32[Tensor, "1 133 2"] = torch.full((1, 133, 2), math.nan)
    confidence: Float32[Tensor, "1 133"] = torch.zeros((1, 133))
    for offset, centre in ((0, left), (21, right)):
        if centre is None:
            continue
        for k, slot in enumerate(sorted(COCO_SLOTS)):
            angle: float = 2 * math.pi * k / len(COCO_SLOTS)
            uv[0, slot + offset] = torch.tensor([centre[0] + 10.0 * math.cos(angle), centre[1] + 10.0 * math.sin(angle)])
            confidence[0, slot + offset] = 1.0
    return uv, confidence


def test_a_hand_without_a_mano_fit_is_partial_and_the_image_stays_valid() -> None:
    uv, confidence = _image(None, (300.0, 200.0))
    present: Bool[Tensor, "1 2"] = torch.tensor([[False, True]])
    hands = hocap_hands(uv, confidence, present, letterbox_for(640, 480))
    assert hands.image_valid.tolist() == [True]
    assert hands.hand_label.tolist() == [[int(HandLabel.PARTIAL), int(HandLabel.PRESENT)]]
    torch.testing.assert_close(hands.circles[0, 1], torch.tensor([300.0, 200.0, 10.0]), atol=0.05, rtol=0.0)


def test_a_fitted_hand_outside_every_keypoint_is_absent() -> None:
    uv, confidence = _image(None, (300.0, 200.0))
    hands = hocap_hands(uv, confidence, torch.tensor([[True, True]]), letterbox_for(640, 480))
    assert hands.hand_label.tolist() == [[int(HandLabel.ABSENT), int(HandLabel.PRESENT)]]


def test_mano_trust_is_a_finite_per_frame_translation_not_the_static_flag() -> None:
    xyz = pa.list_(pa.list_(pa.float32(), 3))
    table = pa.table({
        "frame_index": pa.array([0, 1, 2], pa.int64()),
        "/world/gt/hands/left/mano:present": pa.array([[True], [True], [True]], type=pa.list_(pa.bool_())),  # static: says nothing per frame
        "/world/gt/hands/left/mano:translation": pa.array([[[0.0, 0.1, 0.5]], [[float("nan")] * 3], None], type=xyz),
        "/world/gt/hands/right/mano:translation": pa.array([[[0.2, 0.1, 0.5]], [[0.2, 0.1, 0.5]], [[0.2, 0.1, 0.5]]], type=xyz),
    })
    mano = ("/world/gt/hands/left/mano:translation", "/world/gt/hands/right/mano:translation")
    columns = LabelColumns(uv=(), uv_weight=(), confidence=None, score=None, mano=mano, xyz=None, xyz_weight=None, rig_translation=None, rig_rotation=None, meshes=None)
    assert hand_trust(rows_from_table(table, list(mano)), columns, None).tolist() == [[True, True], [False, True], [False, True]]
    # Through the dataloader every row has three values, a NaN translation included (rows_from_samples): it is still no fit.
    samples = [{m: (np.asarray(v, dtype=np.float32),) for m, v in zip(mano, values, strict=True)}
               for values in (([0.0, 0.1, 0.5], [0.2, 0.1, 0.5]), ([float("nan")] * 3, [0.2, 0.1, 0.5]))]
    assert hand_trust(rows_from_samples([0, 1], samples, list(mano), {}), columns, None).tolist() == [[True, True], [False, True]]


def test_the_keynet_holdout_cuts_every_camera_of_every_segment() -> None:
    assert len(HOCAP_HOLDOUT_SEGMENTS) == len(set(HOCAP_HOLDOUT_SEGMENTS)) == 16
    assert {(cut.segment, cut.camera) for cut in HOCAP_HOLDOUT_CUTS} == {(s, c) for s in range(16) for c in range(8)}
    assert all(max(cut.frames) < 446 for cut in HOCAP_HOLDOUT_CUTS)  # the shortest segment's frame count


def _hocap_columns() -> LabelColumns:
    from handtrack.data.rerun_source import DATASET_SPECS

    cameras = DATASET_SPECS["dataforge.full.hocap"][0]
    return LabelColumns(uv=tuple(f"{c}/pinhole/coco133_uv:Points2D:positions" for c in cameras),
                        uv_weight=tuple(f"{c}/pinhole/coco133_uv:simplecv.KeypointConfidence2D:confidences" for c in cameras), confidence=None, score=None,
                        mano=("/world/gt/hands/left/mano:translation", "/world/gt/hands/right/mano:translation"), xyz=None, xyz_weight=None,
                        rig_translation=None, rig_rotation=None, meshes=None)


def test_hocap_row_labels_keep_an_unfitted_hand_partial_and_drop_a_camera_without_keypoints() -> None:
    from handtrack.data.rerun_source import coco133_row_labels, source_spec

    spec = source_spec("dataforge.full.hocap", 0)
    columns = _hocap_columns()
    uv, confidence = _image(None, (300.0, 200.0))
    empty = np.zeros(0, dtype=np.float32)
    samples = []
    for frame in range(2):
        sample = {columns.mano[0]: (np.full(3, np.nan, dtype=np.float32),), columns.mano[1]: (np.array([0.2, 0.1, 0.5], dtype=np.float32),)}
        for c, (points, weights) in enumerate(zip(columns.uv, columns.uv_weight, strict=True)):
            gap: bool = frame == 1 and c == 3  # HO-Cap has frames without keypoints in one camera
            sample[points] = (empty if gap else uv[0].numpy().reshape(-1),)
            sample[weights] = (empty if gap else confidence[0].numpy(),)
        samples.append(sample)
    statics = pa.table({f"{c}/pinhole:Pinhole:resolution": [[[640.0, 480.0]]] for c in spec.cameras})
    labels = coco133_row_labels(spec, columns, rows_from_samples([0, 1], samples, columns.all(), {}), statics, None)
    assert bool((labels.hand_label[..., 0] == int(HandLabel.PARTIAL)).all())  # no MANO fit of the left hand: PARTIAL, not ABSENT
    assert bool((labels.hand_label[0, :, 1] == int(HandLabel.PRESENT)).all())
    assert labels.image_valid.tolist() == [[True] * 8, [c != 3 for c in range(8)]]
