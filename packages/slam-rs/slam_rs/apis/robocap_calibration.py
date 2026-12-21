"""Write each RoboCap cap's live calibration from the catalog, or check the checked-in ones against it.

The catalog holds each cap's factory Kalibr calibration (dataforge's RoboCap ingestion). Replay, the fleet and the probe
read it from there; the caps cannot reach a catalog, so robocap-live and the recorder embed one document per cap,
``configs/robocap/<device serial>.json``. This tool makes those documents with the same converter replay uses
(``Calibration.from_catalog``), so live and replay run one calibration.
"""

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from rerun.catalog import CatalogClient

from slam_rs import _core
from slam_rs.catalog_feed import CatalogSegment, FeedOptions, open_segment
from slam_rs.config import SlamConfig, load_slam_config

ROBOCAP_CALIBRATION_DIR: Path = Path("configs/robocap")
"""The per-cap documents, relative to the package root."""


@dataclass(frozen=True, slots=True)
class Config:
    dataset: str = "dataforge-robocap-small"
    """Catalog dataset with RoboCap segments (``robocap__<serial>__<session>``); the small tier holds both caps."""
    catalog: str | None = None
    """Catalog URL; defaults to slam.toml's."""
    check: bool = False
    """Compare the checked-in documents with the catalog instead of writing them."""


def cap_serial(segment_id: str) -> str:
    """The cap's device serial in a RoboCap segment id, ``robocap__<serial>__<session>``.

    Raises:
        ValueError: If ``segment_id`` is not a RoboCap segment id.
    """
    parts: list[str] = segment_id.split("__")
    if len(parts) != 3 or parts[0] != "robocap" or not parts[1]:
        raise ValueError(f"{segment_id!r} is not a RoboCap segment id (robocap__<serial>__<session>)")
    return parts[1]


def documents_per_cap(documents: Iterable[tuple[str, str]]) -> dict[str, str]:
    """One calibration document per cap from ``(segment id, document)`` pairs.

    Raises:
        ValueError: If two segments of one cap state different calibrations, or there is no segment.
    """
    per_cap: dict[str, str] = {}
    sources: dict[str, str] = {}
    for segment_id, document in documents:
        serial: str = cap_serial(segment_id)
        if per_cap.setdefault(serial, document) != document:
            raise ValueError(f"{segment_id} and {sources[serial]} state different calibrations for cap {serial}")
        sources.setdefault(serial, segment_id)
    if not per_cap:
        raise ValueError("no RoboCap segment")
    return per_cap


def catalog_calibrations(settings: SlamConfig, catalog: str, dataset: str) -> dict[str, str]:
    """Each cap's calibration document from every one of its segments, at slam.toml's RoboCap cameras and downscale.

    Opening a segment reads its statics and video index, not its frames: intrinsics can be per frame, and then they
    come from the video window, so the feed is the reader that knows where the calibration is.
    """

    def documents() -> Iterator[tuple[str, str]]:
        options = FeedOptions(camera_names=settings.robocap.cameras, downscale=settings.robocap.downscale)
        for segment_id in sorted(CatalogClient(catalog).get_dataset(dataset).segment_ids()):
            cap_serial(segment_id)
            with open_segment(CatalogSegment(catalog, dataset, segment_id), options=options) as feed:
                yield segment_id, _core.Calibration.from_catalog(feed.cameras, feed.imu).to_json()

    try:
        return documents_per_cap(documents())
    except ValueError as error:
        raise ValueError(f"{dataset} on {catalog}: {error}") from error


def main(config: Config) -> None:
    settings: SlamConfig = load_slam_config()
    catalog: str = config.catalog or settings.catalog_url
    folder: Path = settings.package_root / ROBOCAP_CALIBRATION_DIR
    stale: list[str] = []
    for serial, document in catalog_calibrations(settings, catalog, config.dataset).items():
        path: Path = folder / f"{serial}.json"
        if config.check:
            if not path.is_file() or json.loads(path.read_text()) != json.loads(document):
                stale.append(serial)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        path.write_text(document + "\n")
        print(f"wrote {path}")
    if stale:
        raise ValueError(f"configs/robocap differs from {config.dataset} for caps {', '.join(stale)}: rerun without --check")
    if config.check:
        print(f"configs/robocap matches {config.dataset} on {catalog}")
