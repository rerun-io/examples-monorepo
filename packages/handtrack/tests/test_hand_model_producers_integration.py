"""The DetNet and KeyNet producers read UmeTrack and SHOW3D through label ``Field``s (``data.label_fields``): each yields labelled
output on a real segment, KeyNet's from a curation that keeps the dataset's window reach (SHOW3D's tracker step is 2 frames)."""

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


def _dataset(name: str):
    if not torch.cuda.is_available():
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
