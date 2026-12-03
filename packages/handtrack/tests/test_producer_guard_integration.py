"""An endless NVDEC producer whose decoded frames all lose their labels raises after its first pass instead of waiting forever."""

import dataclasses
import threading

import pytest
import torch
from beartype.roar import BeartypeException

pytestmark = pytest.mark.integration

rr = pytest.importorskip("rerun", reason="needs rerun-sdk")
pytest.importorskip("rerun.experimental.dataloader", reason="needs the rerun dataloader extra")

from handtrack.data.catalog import CATALOG_URL  # noqa: E402

DATASET: str = "dataforge-gen-humanego-subset"
SEGMENT: str = "gen-humanego__0019a3c2ae424ba3bd89441c89f0acdb"
PASS_LIMIT_S: float = 600.0
"""A pass over one segment takes seconds; a producer still running after this has passed the guard and would loop forever."""


def test_an_endless_detnet_producer_whose_every_frame_loses_its_labels_raises_with_the_dataset() -> None:
    from handtrack.data.rerun_source import nvdec_producer, source_spec

    if not torch.cuda.is_available():
        pytest.skip("the producer decodes on NVDEC")
    try:
        entry = rr.catalog.CatalogClient(CATALOG_URL).get_dataset(DATASET)
        if SEGMENT not in entry.segment_ids():
            pytest.skip(f"catalog {CATALOG_URL} {DATASET} lacks {SEGMENT}")
    except BeartypeException:
        raise
    except Exception as error:  # any connection failure means the asset is absent
        pytest.skip(f"catalog {CATALOG_URL} dataset {DATASET} unreachable: {error}")
    # pred_score_quality lies in [0, 1]: with a threshold of 2 no hand is trusted, so DetNet keeps no image although every frame decodes.
    spec = dataclasses.replace(source_spec(DATASET, 0), min_score=2.0)
    produce = nvdec_producer(spec, [SEGMENT], dataset=entry, device=torch.device("cuda"), endless=True, fetch_block_size=256)
    outcome: list[BaseException | object] = []

    def first_output() -> None:
        try:
            outcome.append(next(produce(0)))
        except BaseException as error:  # handed to the test thread below, beartype violations included
            outcome.append(error)

    worker = threading.Thread(target=first_output, daemon=True)
    worker.start()
    worker.join(PASS_LIMIT_S)
    assert outcome, f"the endless producer still ran after {PASS_LIMIT_S:.0f} s: the empty-pass guard did not fire"
    assert isinstance(outcome[0], ValueError), f"expected the empty-pass ValueError, got {outcome[0]!r}"
    assert f"{DATASET}: " in str(outcome[0]) and "no training sample" in str(outcome[0]) and SEGMENT in str(outcome[0])
