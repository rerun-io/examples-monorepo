"""The frozen KeyNet holdout is a cut list in code (``data.keynet_holdout_cuts``), cut from the catalog at the start of each run."""
import dataclasses
import hashlib

import pytest
import torch
from beartype.roar import BeartypeException

from handtrack.data.catalog import CATALOG_URL
from handtrack.data.keynet_holdout import HOLDOUT_DATASETS, KeyNetHoldout, load_holdout
from handtrack.data.keynet_holdout_cuts import HOLDOUT_CUTS, HOLDOUT_SEGMENTS
from handtrack.data.rerun_source import DATASET_SPECS
from handtrack.data.stream import KeyNetSamples

SAMPLES_SHA256: dict[str, tuple[int, str]] = {
    "dataforge.full.umetrack": (4106, "fb243ae973a1f53c180c473a6b0a02e9c03835e68906c878abb3b2226289e890"),
    "dataforge.full.show3d": (4101, "de1b31b9f3e29400fc5f3cdcf0de6cf220faa57de33263e714227561d35bbf70"),
    "dataforge.full.hot3d-quest3": (4145, "c02b8cf5245d83f9413abaab14a619c56808d34918d3ed126ce8d17e4e123f5d"),
    "gsi-six-view": (4079, "d5ee3cc204a86dd7ff320f92c99a265310e0481160ff25c238ddc47d92731c24"),
    "dataforge.full.gen-humanego-subset": (4109, "5af65972c44c51176cc17632f03c22f6fe675fdf4b5fddb3d9215bddd4e4cdb2"),
}
"""Rows and sha256 of each dataset's samples (every ``KeyNetSamples`` field, then camera and variant) as ``load_holdout`` cut them on
pablo-dl-server (RTX 5090), 2026-12-02 (after ``other_inside`` left ``KeyNetSamples``: every other field byte-identical to the
cut before, gsi-six-view read from gsi-six-view-v2); float fields are bit-exact on that host only."""


def samples_sha256(holdout: KeyNetHoldout, index: int) -> tuple[int, str]:
    chosen = holdout.samples.dataset == index
    digest = hashlib.sha256()
    for name in [f.name for f in dataclasses.fields(KeyNetSamples)]:
        digest.update(getattr(holdout.samples, name)[chosen].contiguous().numpy().tobytes())
    digest.update(holdout.camera[chosen].numpy().tobytes() + holdout.variant[chosen].numpy().tobytes())
    return int(chosen.sum()), digest.hexdigest()


def test_every_cut_names_a_held_segment_a_camera_and_frames() -> None:
    assert tuple(HOLDOUT_CUTS) == tuple(HOLDOUT_SEGMENTS) == HOLDOUT_DATASETS
    for name in HOLDOUT_DATASETS:
        cuts = HOLDOUT_CUTS[name]
        assert {cut.segment for cut in cuts} == set(range(len(HOLDOUT_SEGMENTS[name]))), name
        assert all(0 <= cut.camera < len(DATASET_SPECS[name][0]) and len(cut.frames) > 0 for cut in cuts), name


@pytest.mark.golden
def test_the_catalog_cuts_the_recorded_crops() -> None:
    if not torch.cuda.is_available():
        pytest.skip("the holdout decodes on NVDEC")
    import rerun as rr

    try:
        rr.catalog.CatalogClient(CATALOG_URL).get_dataset(HOLDOUT_DATASETS[0])
    except BeartypeException:
        raise
    except Exception as error:  # any connection failure means the asset is absent
        pytest.skip(f"catalog {CATALOG_URL} unreachable: {error}")
    holdout = load_holdout(CATALOG_URL, torch.device("cuda"))
    assert {name: samples_sha256(holdout, index) for index, name in enumerate(HOLDOUT_DATASETS)} == SAMPLES_SHA256


def test_the_holdout_refuses_a_cpu_cut() -> None:
    with pytest.raises(ValueError, match="cut on CUDA"):
        load_holdout(CATALOG_URL, torch.device("cpu"))
