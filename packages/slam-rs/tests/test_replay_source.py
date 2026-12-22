"""Which recording the replay tool opens: the settings’ files, a file of the caller's, or a catalog server.

The catalog case is what a machine with no NAS mount uses, so it is pinned
without a network: the segment is resolved and the source built before
:func:`slam_rs.catalog_feed.open_segment` is reached, which the test replaces.
"""

from pathlib import Path

import pytest
from simplecv.rerun_log_utils import RerunTyroConfig

from slam_rs.apis import replay
from slam_rs.apis.replay import Config, main
from slam_rs.catalog_feed import CatalogSegment, LocalSegment, SegmentSource
from slam_rs.config import SlamConfig
from slam_rs.reference import SMOKE_SEGMENTS, Benchmarks

CATALOG: str = "rerun+http://127.0.0.1:51235"
UNLISTED: str = "msd-g2__MGO_others__MGO11_short_3_backandforth"
"""A catalog segment of a known dataset that the reference set does not list."""


class _Opened(Exception):
    """Raised by the stand-in feed so ``main`` stops once the source is chosen."""


def _capture_source(monkeypatch: pytest.MonkeyPatch) -> list[SegmentSource]:
    seen: list[SegmentSource] = []

    def opened(source: SegmentSource, *_args: object, **_kwargs: object) -> None:
        seen.append(source)
        raise _Opened

    monkeypatch.setattr(replay, "open_segment", opened)
    return seen


def test_a_catalog_url_replaces_the_manifests_file_paths(benchmarks: Benchmarks, monkeypatch: pytest.MonkeyPatch) -> None:
    """``--catalog`` opens the segment by id on the server, ground truth included, with no file path involved."""
    seen: list[SegmentSource] = _capture_source(monkeypatch)
    segment = benchmarks.by_id(SMOKE_SEGMENTS[1])
    with pytest.raises(_Opened):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment=segment.segment_id, catalog=CATALOG))
    assert seen == [CatalogSegment(url=CATALOG, dataset_name=segment.dataset_name, segment_id=segment.segment_id)]


def test_without_an_override_the_manifest_catalog_is_used(benchmarks: Benchmarks, settings: SlamConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """The default source is the catalog URL in the settings."""
    seen: list[SegmentSource] = _capture_source(monkeypatch)
    segment = benchmarks.by_id(SMOKE_SEGMENTS[1])
    with pytest.raises(_Opened):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment=segment.segment_id))
    assert seen == [CatalogSegment(settings.catalog_url, segment.dataset_name, segment.segment_id)]


def test_a_catalog_and_a_file_are_two_sources_and_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``--catalog`` with ``--rrd`` would silently pick one; the run stops with a sentence instead."""
    seen: list[SegmentSource] = _capture_source(monkeypatch)
    with pytest.raises(ValueError, match="two sources"):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment=SMOKE_SEGMENTS[1], catalog=CATALOG, rrd=tmp_path / "base.rrd"))
    assert seen == []


def test_an_unlisted_catalog_segment_opens_without_a_benchmark_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Any segment of a known dataset replays from the catalog with that dataset's VIO configuration; no settings entry is needed."""
    seen: list[SegmentSource] = _capture_source(monkeypatch)
    with pytest.raises(_Opened):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment=UNLISTED, catalog=CATALOG))
    assert seen == [CatalogSegment(url=CATALOG, dataset_name="dataforge.full.msd-g2", segment_id=UNLISTED)]


def test_an_unlisted_segment_uses_the_default_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unlisted segments use the catalog and their dataset configuration."""
    seen: list[SegmentSource] = _capture_source(monkeypatch)
    with pytest.raises(_Opened):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment=UNLISTED))
    assert seen == [CatalogSegment(CATALOG, "dataforge.full.msd-g2", UNLISTED)]


def test_a_catalog_segment_of_an_unknown_dataset_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dataset the settings has no VIO config for cannot be replayed, catalog or not."""
    seen: list[SegmentSource] = _capture_source(monkeypatch)
    with pytest.raises(ValueError, match="'dataforge.full.msd-nowhere' has no runtime settings"):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment="msd-nowhere__X__Y", catalog=CATALOG))
    assert seen == []


@pytest.mark.parametrize("with_gt", [False, True])
def test_explicit_local_recording_pair_is_preserved(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, with_gt: bool) -> None:
    seen: list[SegmentSource] = _capture_source(monkeypatch)
    base: Path = tmp_path / "base.rrd"
    truth: Path | None = tmp_path / "truth.rrd" if with_gt else None
    with pytest.raises(_Opened):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment=SMOKE_SEGMENTS[1], rrd=base, gt_rrd=truth))
    assert seen == [LocalSegment(base, truth)]


def test_a_local_recording_needs_its_segment_id(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``--rrd`` without ``--segment`` would replay the file with the smoke segment's dataset config (a G2 file got the
    Index config); the run stops with a sentence instead."""
    seen: list[SegmentSource] = _capture_source(monkeypatch)
    with pytest.raises(ValueError, match="--rrd needs --segment"):
        main(Config(rr_config=RerunTyroConfig(headless=True), rrd=tmp_path / "base.rrd"))
    assert seen == []


def test_unlisted_odyssey_opens_without_a_segment_row(settings: SlamConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[SegmentSource] = _capture_source(monkeypatch)
    identifier: str = "msd-odyssey__MOO_others__MOO15_seated_screen"
    with pytest.raises(_Opened):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment=identifier))
    assert seen == [CatalogSegment(settings.catalog_url, "dataforge.full.msd-odyssey", identifier)]


def test_a_robocap_segment_replays_with_the_robocap_rig(monkeypatch: pytest.MonkeyPatch) -> None:
    """RoboCap is slam.toml's ``[robocap]`` section, not a ``[[dataset]]``: its segments open with the four of six
    cameras and the downscale it states, as the catalog layer opens them, instead of being refused as an unknown dataset."""
    from slam_rs.catalog_feed import FeedOptions

    profiles: list[object] = []

    def opened(source: SegmentSource, *_args: object, options: object, **_kwargs: object) -> None:
        profiles.append(options)
        raise _Opened

    monkeypatch.setattr(replay, "open_segment", opened)
    segment: str = "robocap__fe6fede545c972fa__s00000028"
    with pytest.raises(_Opened):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment=segment, catalog=CATALOG, config_overlay='{"config.vio_max_iterations": 5}'))
    assert profiles == [FeedOptions(camera_names=("left_front", "right_front", "left", "right"), downscale=3)]


def test_a_named_dataset_opens_a_catalog_with_other_dataset_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--dataset`` names the catalog dataset that holds the segment (e.g. a ``-small`` copy); the VIO config still
    follows the segment's own dataset in slam.toml."""
    seen: list[SegmentSource] = _capture_source(monkeypatch)
    with pytest.raises(_Opened):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment=UNLISTED, catalog=CATALOG, dataset="dataforge.small.msd-g2"))
    assert seen == [CatalogSegment(url=CATALOG, dataset_name="dataforge.small.msd-g2", segment_id=UNLISTED)]


def test_a_named_dataset_needs_a_catalog_source(tmp_path: Path) -> None:
    """A local recording has no catalog dataset; naming one would be ignored, so the run stops instead."""
    with pytest.raises(ValueError, match="--dataset"):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment=UNLISTED, rrd=tmp_path / "base.rrd", dataset="dataforge.small.msd-g2"))


def _capture_options(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    seen: list[object] = []

    def opened(_source: SegmentSource, *_args: object, options: object, **_kwargs: object) -> None:
        seen.append(options)
        raise _Opened

    monkeypatch.setattr(replay, "open_segment", opened)
    return seen


def test_an_arkitscenes_segment_replays_with_its_section(settings: SlamConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """ARKitScenes is a slam.toml ``[[dataset]]`` whose segments leave the camera and the IMU model open: replay takes
    them from ``[arkitscenes]``, so the mono-inertial run needs no flags."""
    from slam_rs.catalog_feed import FeedOptions

    seen: list[object] = _capture_options(monkeypatch)
    with pytest.raises(_Opened):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment="arkitscenes__40777079", catalog=CATALOG, dataset="dataforge.small.arkitscenes"))
    arkit = settings.arkitscenes
    assert seen == [
        FeedOptions(
            camera_names=arkit.cameras,
            downscale=arkit.downscale,
            imu_noise=arkit.imu_noise,
            imu_time_shift_ns=arkit.imu_time_shift_ns,
            capture_start_time_ns=arkit.capture_start_time_ns,
        )
    ]


def test_cameras_picks_the_fed_cameras(monkeypatch: pytest.MonkeyPatch) -> None:
    """``--cameras`` feeds one camera of a stereo rig (mono with its IMU), by ``cam_NN`` id or ``name`` static."""
    seen: list[object] = _capture_options(monkeypatch)
    with pytest.raises(_Opened):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment=UNLISTED, catalog=CATALOG, cameras=("cam_00",)))
    assert [options.camera_names for options in seen] == [("cam_00",)]  # type: ignore[attr-defined]


def test_the_sensor_metadata_layer_beside_a_dataforge_base_file_is_stacked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A ``base/<segment>.rrd`` takes its ``sensor_metadata`` sibling; an explicit ``--layer-rrd`` replaces the guess."""
    seen: list[SegmentSource] = _capture_source(monkeypatch)
    name: str = f"{SMOKE_SEGMENTS[1]}.rrd"
    base: Path = tmp_path / "base" / name
    metadata: Path = tmp_path / "sensor_metadata" / name
    for path in (base, metadata):
        path.parent.mkdir()
        path.touch()
    other: Path = tmp_path / "other.rrd"
    for layers, expected in (((), (metadata,)), ((other,), (other,))):
        with pytest.raises(_Opened):
            main(Config(rr_config=RerunTyroConfig(headless=True), segment=SMOKE_SEGMENTS[1], rrd=base, layer_rrd=layers))
        assert seen.pop() == LocalSegment(base, None, None, expected)
    loose: Path = tmp_path / "loose.rrd"
    with pytest.raises(_Opened):
        main(Config(rr_config=RerunTyroConfig(headless=True), segment=SMOKE_SEGMENTS[1], rrd=loose))
    assert seen.pop() == LocalSegment(loose)


@pytest.mark.integration
def test_a_local_base_reads_the_time_shift_from_its_stacked_sensor_metadata_layer(live_catalog: None, settings: SlamConfig, smoke_dataset: str) -> None:
    """The base layer of an MSD recording states no IMU time shift; the sensor_metadata layer does.

    The files are the ones the shared catalog registers for the smoke segment, opened locally.
    """
    from urllib.parse import unquote, urlparse

    from rerun.catalog import CatalogClient

    from slam_rs.catalog_feed import open_segment

    client: CatalogClient = CatalogClient(settings.catalog_url)
    # The table reads through the client's session, so the client outlives it.
    rows: list[dict] = client.get_dataset(smoke_dataset).segment_table().select("rerun_segment_id", "rerun_layer_names", "rerun_storage_urls").to_arrow_table().to_pylist()
    layers: dict[str, Path] = {
        name: Path(unquote(urlparse(url).path))
        for row in rows if row["rerun_segment_id"] == SMOKE_SEGMENTS[1]
        for name, url in zip(row["rerun_layer_names"], row["rerun_storage_urls"], strict=True)
    }
    base: Path | None = layers.get("base")
    metadata: Path | None = layers.get("sensor_metadata")
    if base is None or metadata is None or not (base.is_file() and metadata.is_file()):
        pytest.skip(f"{smoke_dataset} on {settings.catalog_url}: base and sensor_metadata files of {SMOKE_SEGMENTS[1]} not readable here ({layers})")
    with pytest.raises(ValueError, match="imu_00 states no applied time shift"), open_segment(LocalSegment(base), include_ground_truth=False):
        pass
    with open_segment(LocalSegment(base, layer_rrds=(metadata,)), include_ground_truth=False) as feed:
        assert len(feed.cameras) == 2
        assert len(feed.frame_t_ns) > 0
