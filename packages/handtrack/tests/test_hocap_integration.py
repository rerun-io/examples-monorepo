"""HO-Cap labels from the catalog: DetNet labels (``coco133_row_labels`` of the segment's rows, as the producer labels its ``Field``
values) and KeyNet truth (``coco3d_truth``) of one segment."""

import pytest
import torch
from beartype.roar import BeartypeException

pytestmark = pytest.mark.integration

rr = pytest.importorskip("rerun", reason="needs rerun-sdk")

from handtrack.data.catalog import CATALOG_URL  # noqa: E402
from handtrack.data.hocap import HOCAP  # noqa: E402
from handtrack.data.rerun_source import FrameLabels, SourceSpec, source_spec  # noqa: E402
from handtrack.labels.validity import HandLabel  # noqa: E402

SEGMENT: str = "hocap__subject_2__20231022_203100"
"""1,284 frames; MANO fits the right hand only (``mano_sides`` = right)."""


def _dataset():
    try:
        return rr.catalog.CatalogClient(CATALOG_URL).get_dataset(HOCAP)
    except BeartypeException:
        raise
    except Exception as error:  # any connection failure means the asset is absent
        pytest.skip(f"catalog {CATALOG_URL} dataset {HOCAP} unreachable: {error}")


def _detnet_labels(spec: SourceSpec) -> FrameLabels:
    from handtrack.data.label_fields import label_columns, rows_from_table, segment_statics
    from handtrack.data.rerun_source import coco133_row_labels, frame_rows, static_entities

    dataset = _dataset()
    columns = label_columns(dataset, spec.cameras, spec.labels, spec.min_score, keynet=False)
    rows = rows_from_table(frame_rows(dataset, SEGMENT, sorted({c.split(":")[0] for c in columns.all()})), columns.all())
    return coco133_row_labels(spec, columns, rows, segment_statics(dataset, [SEGMENT], static_entities(spec))[SEGMENT], None)


def test_detnet_labels_score_the_fitted_right_hand_and_leave_the_left_partial() -> None:
    labels = _detnet_labels(source_spec(HOCAP, 0, upright=True))
    assert labels.image_valid.shape == (1284, 8)
    assert bool(labels.image_valid.all())
    assert bool((labels.hand_label[..., 0] == int(HandLabel.PARTIAL)).all())
    right = labels.hand_label[..., 1]
    assert float((right == int(HandLabel.PRESENT)).float().mean()) > 0.8
    circles = labels.circles[..., 1, :][right == int(HandLabel.PRESENT)]
    assert bool(((circles[:, :2] > 0) & (circles[:, :2] < torch.tensor([640.0, 480.0]))).all())
    assert bool(((circles[:, 2] > 5) & (circles[:, 2] < 200)).all())


def test_keynet_truth_projects_the_world_keypoints_onto_the_stored_ones() -> None:
    from handtrack.data.catalog import _generic_model
    from handtrack.data.keynet_rerun import coco3d_truth, palm_coefficients

    rest = _generic_model().landmark_rest_positions.float()
    truth = coco3d_truth(_dataset(), HOCAP, SEGMENT, palm_coefficients(rest), rest)
    assert truth.valid[:, 0].sum() == 0 and float(truth.valid[:, 1].float().mean()) > 0.9
    labels = _detnet_labels(source_spec(HOCAP, 0))
    both = truth.truth.in_front[:, :, 1, :20] & labels.in_front[:, :, 1, :20]
    error = (truth.truth.net_xy[:, :, 1, :20] - labels.net_xy[:, :, 1, :20]).norm(dim=-1)[both]
    assert float(error.median()) < 1.0  # the stored uv is the pinhole projection of the world keypoints (about 1 px of rounding)
