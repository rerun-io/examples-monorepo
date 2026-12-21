"""An endless NVDEC producer whose decoded frames all lose their labels (DetNet) or crops (KeyNet) raises after its first pass
instead of waiting forever.

Each producer runs in a child process with a time limit, so a guard wired in the wrong place fails the test and the child is
killed, rather than a thread spinning on the GPU for the rest of the session (beartype does not check inside the child)."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
from beartype.roar import BeartypeException

pytestmark = pytest.mark.integration

rr = pytest.importorskip("rerun", reason="needs rerun-sdk")
pytest.importorskip("rerun.experimental.dataloader", reason="needs the rerun dataloader extra")

from handtrack.data.catalog import CATALOG_URL  # noqa: E402

DATASET: str = "dataforge.full.gen-humanego-subset"
SEGMENT: str = "gen-humanego__0019a3c2ae424ba3bd89441c89f0acdb"
PASS_LIMIT_S: float = 600.0
"""A pass over one segment takes seconds; a producer still running after this has passed the guard and would loop forever."""

# pred_score_quality lies in [0, 1]: with a threshold of 2 no hand is trusted, so every frame decodes and none reaches training.
_DETNET: str = """
import dataclasses, sys, torch, rerun as rr
from handtrack.data.rerun_source import nvdec_producer, source_spec
url, name, segment = sys.argv[1:4]
client = rr.catalog.CatalogClient(url)
spec = dataclasses.replace(source_spec(name, 0), min_score=2.0)
next(nvdec_producer(spec, [segment], dataset=client.get_dataset(name), device=torch.device("cuda"), endless=True, fetch_block_size=64)(0))
"""
_KEYNET: str = """
import sys, torch, rerun as rr
from pathlib import Path
from rerun.experimental.spans import Curation
from handtrack.data import rerun_source
from handtrack.data.keynet_rerun import KeyNetAugment, stream_cuts
from handtrack.data.label_fields import window_reach
url, name, segment, curation_path = sys.argv[1:5]
rerun_source.DATASET_SPECS[name] = (*rerun_source.DATASET_SPECS[name][:4], 2.0)
client = rr.catalog.CatalogClient(url)
entry = client.get_dataset(name)
curation = Curation.from_parquet(entry, rerun_source.sampled_curation(entry, [segment], Path(curation_path), reach=window_reach(name)))
cuts = stream_cuts(name, 0, [segment], dataset=entry, device=torch.device("cuda"), augments=[KeyNetAugment()], seed=0, endless=True,
                   fetch_block_size=64, chunk=16, curation=curation)
next(cuts(0))
"""


def _require_segment() -> None:
    if not torch.cuda.is_available():
        pytest.skip("the producers decode on NVDEC")
    try:
        if SEGMENT not in rr.catalog.CatalogClient(CATALOG_URL).get_dataset(DATASET).segment_ids():
            pytest.skip(f"catalog {CATALOG_URL} {DATASET} lacks {SEGMENT}")
    except BeartypeException:
        raise
    except Exception as error:  # any connection failure means the asset is absent
        pytest.skip(f"catalog {CATALOG_URL} dataset {DATASET} unreachable: {error}")


def _first_output_fails(script: str, *args: str) -> str:
    """The stderr of a child that asks the producer for its first output; fails the test if the child outlives ``PASS_LIMIT_S``."""
    try:
        done = subprocess.run([sys.executable, "-c", script, CATALOG_URL, DATASET, SEGMENT, *args], capture_output=True, text=True, timeout=PASS_LIMIT_S)
    except subprocess.TimeoutExpired:
        pytest.fail(f"the endless producer still ran after {PASS_LIMIT_S:.0f} s: the empty-pass guard did not fire")
    assert done.returncode != 0, "the producer yielded a training sample although no hand is trusted"
    return done.stderr


def _assert_empty_pass_error(stderr: str) -> None:
    last: str = stderr.strip().splitlines()[-1]
    assert last.startswith("ValueError: ") and f"{DATASET}: " in last and "no training sample" in last and SEGMENT in last, stderr[-2000:]


def test_an_endless_detnet_producer_whose_every_frame_loses_its_labels_raises_with_the_dataset() -> None:
    _require_segment()
    _assert_empty_pass_error(_first_output_fails(_DETNET))


def test_an_endless_keynet_producer_whose_every_crop_is_rejected_raises_with_the_dataset(tmp_path: Path) -> None:
    _require_segment()
    _assert_empty_pass_error(_first_output_fails(_KEYNET, str(tmp_path / "curation.spans.parquet")))
