"""Labels read as dataloader ``Field``s equal the per-segment reads they replace, on real GSI RoboCap-10k segments.

DetNet: ``coco133_sample_labels`` against ``coco133_labels``; KeyNet: ``coco3d_sample_truth`` (the window rows, phi given) against
``coco3d_truth`` (every row of the segment). Both through a ``RerunIterableDataset`` over a curation that keeps ``WINDOW_REACH`` frames
free at each segment start, as training builds it.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("rerun.experimental.dataloader", reason="rerun.experimental.dataloader is required by this test module")
pytestmark = pytest.mark.integration

GSI_ROOT: Path = Path("/mnt/nas/ssd-8tb/datasets/dataforge/gsi-robocap")
SEGMENTS: tuple[str, ...] = ("gsi-robocap__ep_000abc4cec7a72d202b0bbed", "gsi-robocap__ep_001580e58bedc60c34cc031d")
LAYERS: tuple[str, ...] = ("base", "pose", "projections")
NAME: str = "dataforge-gsi-robocap"


@pytest.fixture(scope="module")
def server():
    import rerun as rr

    files = [GSI_ROOT / layer / f"{segment}.rrd" for segment in SEGMENTS for layer in LAYERS]
    if not all(f.is_file() for f in files):
        pytest.skip(f"needs the GSI RoboCap-10k layer files of {SEGMENTS} under {GSI_ROOT} (NAS)")
    with rr.server.Server(datasets={}) as running:
        dataset = running.client().create_dataset(NAME)
        for layer in LAYERS:
            dataset.register([(GSI_ROOT / layer / f"{segment}.rrd").as_uri() for segment in SEGMENTS], layer_name=layer).wait()
        yield running


def _samples(dataset, fields: dict, curation) -> list[tuple[tuple[str, int], dict]]:
    """Every curated sample's (segment, frame_index) and Field values."""
    from rerun.experimental.dataloader import ColumnDecoder, DataSource, Field, NoShuffle, RerunIterableDataset

    class Key(ColumnDecoder):
        def decode(self, batch, requests):
            return [(r.segment_id, int(r.index_value)) for r in requests]

    path: str = next(iter(fields.values())).path
    stream = RerunIterableDataset(DataSource(dataset, curation=curation), "frame_index", {**fields, "key": Field(path, decode=Key())},
                                  shuffle_strategy=NoShuffle(), max_consecutive_skipped_samples=None)
    return [(sample["key"], sample) for sample in stream]


def test_field_labels_equal_the_per_segment_reads(server, tmp_path: Path) -> None:
    from rerun.experimental.spans import Curation

    from handtrack.data.catalog import _generic_model
    from handtrack.data.keynet_rerun import coco3d_sample_truth, coco3d_truth, palm_coefficients
    from handtrack.data.label_fields import WINDOW_REACH, label_columns, label_fields, segment_statics
    from handtrack.data.rerun_source import (
        coco133_labels,
        coco133_sample_labels,
        curated_frames,
        curation_path,
        sampled_curation,
        source_spec,
        static_entities,
    )

    dataset = server.client().get_dataset(NAME)
    curation = Curation.from_parquet(dataset, sampled_curation(dataset, SEGMENTS, curation_path(tmp_path, NAME, SEGMENTS, 0, WINDOW_REACH), reach=WINDOW_REACH))
    wanted = curated_frames(curation)
    spec = source_spec(NAME, 0, upright=True)
    statics = segment_statics(dataset, SEGMENTS, static_entities(spec))

    columns = label_columns(dataset, spec.cameras, spec.labels, spec.min_score, keynet=False)
    samples = _samples(dataset, label_fields(columns, keynet=False), curation)
    assert sorted(key for key, _ in samples) == sorted((s, int(f)) for s in SEGMENTS for f in wanted[s])
    per_segment = {s: coco133_labels(dataset, spec, s, wanted[s]) for s in SEGMENTS}
    for ((segment, frame), _), (labels, row) in zip(samples, coco133_sample_labels(spec, columns, statics, None, [k for k, _ in samples], [v for _, v in samples]), strict=True):
        reference = per_segment[segment]
        for name in ("image_valid", "hand_label", "circles", "net_xy", "in_front"):
            torch.testing.assert_close(getattr(labels, name)[row], getattr(reference, name)[frame], rtol=0, atol=0, equal_nan=True)

    rest = _generic_model().landmark_rest_positions.float()
    coefficients = palm_coefficients(rest)
    columns = label_columns(dataset, spec.cameras, spec.labels, spec.min_score, keynet=True)
    samples = _samples(dataset, label_fields(columns, keynet=True), curation)
    for segment in SEGMENTS:
        reference = coco3d_truth(dataset, NAME, segment, coefficients, rest)
        mine = [(frame, values) for (owner, frame), values in samples if owner == segment]
        truth = coco3d_sample_truth(NAME, columns, statics[segment], coefficients, rest, reference.phi, [f for f, _ in mine], [v for _, v in mine], wanted[segment])
        frames = np.asarray([f for f, _ in mine])
        ours, theirs = torch.from_numpy(truth.row_of_frame[frames]), torch.from_numpy(reference.row_of_frame[frames])
        for name, a, b in (("image_valid", truth.image_valid, reference.image_valid), ("hand_label", truth.hand_label, reference.hand_label), ("valid", truth.valid, reference.valid),
                           ("net_xy", truth.truth.net_xy, reference.truth.net_xy), ("extrapolated", truth.priors.extrapolated.net_xy, reference.priors.extrapolated.net_xy),
                           ("stale", truth.priors.stale.net_xy, reference.priors.stale.net_xy), ("stale_valid", truth.priors.stale_valid, reference.priors.stale_valid)):
            torch.testing.assert_close(a[ours], b[theirs], rtol=0, atol=0, equal_nan=True, msg=f"{segment} {name}")
