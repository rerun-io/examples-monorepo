"""The convert side of ``dataforge-ingest`` (``dataforge.apis.ingest``): what its convert workers run.

The ingest's forkserver imports this module once, before any worker forks, so every worker starts with the converter
already imported. It stays light on purpose: no GPU fit (somafit) and no catalog code, which only the parent runs. A worker
is set up by ``conversion.start_worker``; each task is ``convert`` of one downloaded episode, which carries the manifest row
the parent parsed (no worker opens the manifest) and the staged paths of the layers the parent's plan found missing.
"""

from pathlib import Path

from dataforge import conversion
from dataforge.datasets.gsi_robocap import GsiRobocapDataset
from dataforge.datasets.gsi_robocap_source import DownloadedEpisode
from dataforge.identity import SequenceIdentity
from dataforge.timing import ConvertRecord


def ready() -> None:
    """Do nothing: one such task per worker starts the workers, and their set-up, before the first episode lands."""


def convert(identity: SequenceIdentity, episode: DownloadedEpisode, targets: dict[str, Path], version: str) -> ConvertRecord:
    """Write exactly the layers of ``targets`` (``GsiRobocapDataset.convert_layers``), each to its staged path; the timing record
    of ``timing/convert.jsonl``, with the bytes of those files and an individual failure."""
    dataset = conversion.WORKER_DATASET[0]
    assert isinstance(dataset, GsiRobocapDataset)

    def work() -> None:
        dataset.convert_layers(identity, episode, targets)
        missing: list[str] = [layer for layer, target in targets.items() if not target.is_file()]
        if missing:
            raise RuntimeError(f"convert wrote no {missing} layer for {identity.sequence_key}")

    return conversion.timed_record(dataset, identity, targets, version, work)
