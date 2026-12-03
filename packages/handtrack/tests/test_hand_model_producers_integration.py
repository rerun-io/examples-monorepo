"""UmeTrack and SHOW3D through label ``Field``s (``data.label_fields``): the KeyNet truth of the fetched window rows equals the
whole-segment truth the holdout reads, priors included (SHOW3D's tracker step is 2 frames), and both producers yield labelled output."""

from pathlib import Path

import pytest
import torch
from beartype.roar import BeartypeException

pytestmark = pytest.mark.integration

rr = pytest.importorskip("rerun", reason="needs rerun-sdk")
pytest.importorskip("rerun.experimental.dataloader", reason="needs the rerun dataloader extra")

from handtrack.data.catalog import CATALOG_URL  # noqa: E402

SEGMENTS: dict[str, str] = {
    "dataforge-umetrack": "umetrack__real__hand_hand__training__user_00__recording_01",
    "dataforge-show3d": "show3d__PCW023__keyboard_inspecting_73f9",
}


def _dataset(name: str, gpu: bool = True):
    if gpu and not torch.cuda.is_available():
        pytest.skip("the producers decode on NVDEC")
    try:
        dataset = rr.catalog.CatalogClient(CATALOG_URL).get_dataset(name)
        if SEGMENTS[name] not in dataset.segment_ids():
            pytest.skip(f"catalog {CATALOG_URL} {name} lacks {SEGMENTS[name]}")
    except BeartypeException:
        raise
    except Exception as error:  # any connection failure means the asset is absent
        pytest.skip(f"catalog {CATALOG_URL} dataset {name} unreachable: {error}")
    return dataset


@pytest.mark.parametrize("name", sorted(SEGMENTS))
def test_the_hand_model_producers_label_a_segment_from_its_fields(name: str, tmp_path: Path) -> None:
    from rerun.experimental.spans import Curation

    from handtrack.data.keynet_rerun import stream_cuts
    from handtrack.data.label_fields import window_reach
    from handtrack.data.rerun_source import nvdec_producer, sampled_curation, source_spec
    from handtrack.data.stream import KeyNetAugment

    dataset = _dataset(name)
    segment: str = SEGMENTS[name]
    device = torch.device("cuda")
    detnet = next(nvdec_producer(source_spec(name, 0, upright=True), [segment], dataset=dataset, device=device, fetch_block_size=64, chunk=16)(0))
    assert bool(detnet.presence_mask.any()) and bool((detnet.circle_mask & (detnet.presence > 0.5)).any())
    curation = Curation.from_parquet(dataset, sampled_curation(dataset, [segment], tmp_path / "curation.spans.parquet", reach=window_reach(name)))
    crops, _, _ = next(stream_cuts(name, 0, [segment], dataset=dataset, device=device, augments=[KeyNetAugment()], seed=0, fetch_block_size=64, chunk=16,
                                   curation=curation)(0))
    assert crops.crops.shape[0] > 0 and bool((crops.presence > 0.5).any())


@pytest.mark.parametrize("name", sorted(SEGMENTS))
def test_field_truth_equals_the_whole_segment_truth(name: str, tmp_path: Path) -> None:
    from rerun.experimental.spans import Curation
    from test_label_fields_integration import _samples

    from handtrack.data.catalog import hand_columns, layout_for, segment_infos, segment_table
    from handtrack.data.keynet_rerun import hand_model_sample_truth, hand_model_truth
    from handtrack.data.label_fields import hand_statics, keynet_window, label_fields, window_reach
    from handtrack.data.rerun_source import sampled_curation

    dataset = _dataset(name, gpu=False)
    segment: str = SEGMENTS[name]
    columns = hand_columns(layout_for(name))
    curation = Curation.from_parquet(dataset, sampled_curation(dataset, [segment], tmp_path / "curation.spans.parquet", reach=window_reach(name)))
    samples = _samples(dataset, label_fields(columns, keynet_window(name)), curation)
    frames: list[int] = [frame for (_, frame), _ in samples]
    truth = hand_model_sample_truth(name, columns, hand_statics(dataset, name, [segment], None)[segment], frames, [values for _, values in samples])
    reference = hand_model_truth(dataset, name, segment, {i.segment_id: i for i in segment_infos(name, segment_table(dataset))})
    ours, theirs = torch.from_numpy(truth.row_of_frame[frames]), torch.from_numpy(reference.row_of_frame[frames])
    for key, a, b in (("image_valid", truth.image_valid, reference.image_valid), ("hand_label", truth.hand_label, reference.hand_label),
                      ("valid", truth.valid, reference.valid), ("in_front", truth.truth.in_front, reference.truth.in_front),
                      ("extrapolated_valid", truth.priors.extrapolated_valid, reference.priors.extrapolated_valid),
                      ("stale_valid", truth.priors.stale_valid, reference.priors.stale_valid)):
        assert torch.equal(a[ours], b[theirs]), key
    assert bool(truth.priors.extrapolated_valid[ours].any()) and bool(truth.priors.stale_valid[ours].any())
    for key, a, b, front in (("net_xy", truth.truth, reference.truth, truth.truth.in_front), ("extrapolated", truth.priors.extrapolated, reference.priors.extrapolated,
                             truth.priors.extrapolated.in_front), ("stale", truth.priors.stale, reference.priors.stale, truth.priors.stale.in_front)):
        mask = front[ours][..., None].expand_as(a.net_xy[ours])  # behind the camera a projection is meaningless and float32 noise dominates
        torch.testing.assert_close(a.net_xy[ours][mask], b.net_xy[theirs][mask], atol=1e-3, rtol=0, msg=key)
