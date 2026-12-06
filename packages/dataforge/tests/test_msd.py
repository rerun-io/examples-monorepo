"""Monado SLAM Datasets: the device table, the verbs, the skip rules and the blueprints.

Nothing here touches the network — the HF listing helper, ``hf_fetch`` and the
revision lookup are stubbed onto ``msd_hub``'s synthetic sequence, so a convert
exercises the real archive reader, the real AV1 encoder and the real writers with
only the transport faked. ``build_hub`` runs ``download`` first and then refuses every
Hub request, so each convert below also proves that ``convert`` stays offline. What each layer *wrote* is read back next door in
``test_msd_layers``; what is not MSD-specific is tested in ``test_archives``
(the readers), ``test_basalt`` (the calibration) and ``test_euroc`` (the csvs).
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
from conftest import calibration_fixture, column_rows, eye_vector, read_back, recording_properties
from hub_fake import HubStore
from jaxtyping import Float64
from msd_hub import REVISION_SHA, SEQUENCE, FakeHub, build_hub
from numpy import ndarray
from simplecv.imu_calibration import ImuCalibration, ImuTimeShift

from dataforge import blueprints, paths, schema, transports
from dataforge.basalt import FollowFrame, follow_frame, load_calibration
from dataforge.datasets import msd, msd_layers
from dataforge.datasets.msd import (
    MSD_DEVICES,
    REPO_ID,
    MsdConfig,
    MsdDataset,
    MsdDevice,
    MsdDeviceChoice,
    MsdSource,
    build_blueprint,
)
from dataforge.identity import SequenceIdentity
from dataforge.world_up import WORLD_UP_VIEW_COORDINATES
from dataforge.writing import blueprint_views


def test_every_device_is_one_catalog_dataset_named_after_it() -> None:
    devices: tuple[MsdDeviceChoice, ...] = ("index", "g2", "odyssey")
    assert [MsdConfig(device=device).name for device in devices] == ["msd-index", "msd-g2", "msd-odyssey"]
    # The calibration collections (MIC/MGC/MOC) are deliberately not convertible sequences.
    assert not any(collection.endswith("C_calibration") for device in MSD_DEVICES.values() for collection in device.collections)


def test_every_device_declares_a_world_up_axis_and_names_its_gt_source() -> None:
    for device, profile in MSD_DEVICES.items():
        assert profile.world_up in WORLD_UP_VIEW_COORDINATES, device
    # The Index is tracked by SteamVR Lighthouse; the other two by a MoCap rig.
    assert MSD_DEVICES["index"].gt_source == "lighthouse"
    assert {MSD_DEVICES[device].gt_source for device in ("g2", "odyssey")} == {"mocap"}


def test_discover_reads_the_listing_download_wrote_grouping_split_parts_by_collection_then_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    listing: dict[str, list[tuple[str, int]]] = {
        "M_monado_datasets/MI_valve_index/MIO_others": [
            ("M_monado_datasets/MI_valve_index/MIO_others/MIO10_short_2_panorama.zip", 20),
            ("M_monado_datasets/MI_valve_index/MIO_others/MIO09_short_1_updown.zip", 10),
            ("M_monado_datasets/MI_valve_index/MIO_others/README.md", 5),
        ],
        "M_monado_datasets/MI_valve_index/MIP_playing/MIPB_beat_saber": [
            ("M_monado_datasets/MI_valve_index/MIP_playing/MIPB_beat_saber/MIPB08_long.zip", 4),
            ("M_monado_datasets/MI_valve_index/MIP_playing/MIPB_beat_saber/MIPB08_long.z02", 2),
            ("M_monado_datasets/MI_valve_index/MIP_playing/MIPB_beat_saber/MIPB08_long.z01", 1),
        ],
    }
    store: HubStore = HubStore({REPO_ID: REVISION_SHA})
    for files in listing.values():
        for path, size in files:
            store.add(REPO_ID, path, bytes(size))
    store.install(monkeypatch, msd, transports)
    dataset: MsdDataset = MsdDataset(MsdConfig(device="index", root=tmp_path, revision=REVISION_SHA))
    dataset.download()
    store.refused[REPO_ID] = AssertionError("discover reached the Hub")

    discovered: list[tuple[SequenceIdentity, MsdSource]] = dataset.discover()
    keys: list[str] = [identity.sequence_key for identity, _ in discovered]
    assert keys[:3] == ["MIO_others/MIO09_short_1_updown", "MIO_others/MIO10_short_2_panorama", "MIPB_beat_saber/MIPB08_long"]
    assert discovered[0][0].recording_id == "msd-index__MIO_others__MIO09_short_1_updown"

    split: MsdSource = discovered[2][1]
    # Parts first, ascending, then the closing .zip — the order 7z needs the volumes in.
    assert [Path(path).suffix for path in split.archive_paths] == [".z01", ".z02", ".zip"]
    assert split.archive_bytes == 7
    assert split.sequence == "MIPB08_long"
    assert split.collection == "MIPB_beat_saber"


def test_discover_ignores_collections_of_other_devices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store: HubStore = HubStore({REPO_ID: REVISION_SHA})
    store.install(monkeypatch, msd, transports)
    dataset: MsdDataset = MsdDataset(MsdConfig(device="g2", root=tmp_path, revision=REVISION_SHA))
    dataset.download()
    assert dataset.discover() == []
    assert [call.paths for call in store.calls if call.kind == "list"] == [("M_monado_datasets/MG_reverb_g2/MGO_others",)]


def test_discover_without_a_listing_names_the_download_to_run(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="dataforge-download msd --device g2"):
        MsdDataset(MsdConfig(device="g2", root=tmp_path)).discover()


def test_a_listing_of_another_revision_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The archives on disk are the listed revision's; converting them under another one would record the wrong tree."""
    store: HubStore = HubStore({REPO_ID: REVISION_SHA})
    store.install(monkeypatch, msd, transports)
    MsdDataset(MsdConfig(device="g2", root=tmp_path, revision=REVISION_SHA)).download()
    with pytest.raises(ValueError, match=REVISION_SHA):
        MsdDataset(MsdConfig(device="g2", root=tmp_path, revision="f" * 40)).discover()



def test_the_follow_eye_chases_the_headset_from_behind_and_above() -> None:
    """A chase camera: back along forward, up along up, aimed just ahead of the rig.

    The Index's frame goes in, so the numbers are readable by hand: 0.9 m back
    along +z and 0.45 m up along -x is (-0.45, 0, -0.9), looking at 0.3 m ahead.
    """
    eye: rrb.EyeControls3D = blueprints.follow_eye_controls((0.0, 0.0, 1.0), (-1.0, 0.0, 0.0))

    assert eye_vector(eye.position) == pytest.approx([-0.45, 0.0, -0.9], abs=1e-6)
    assert eye_vector(eye.look_target) == pytest.approx([0.0, 0.0, 0.3], abs=1e-6)
    assert eye_vector(eye.eye_up) == pytest.approx([-1.0, 0.0, 0.0], abs=1e-6)
    kind: rrb.components.Eye3DKindBatch | None = eye.kind
    spin_speed: rrb.components.AngularSpeedBatch | None = eye.spin_speed
    assert kind is not None and spin_speed is not None
    assert kind.as_arrow_array().to_pylist() == [rrb.Eye3DKind.Orbital.value]
    assert spin_speed.as_arrow_array().to_pylist() == [0.0]



FOLLOW_FRAME_AGREEMENT_DEG: float = 0.05
"""How far a declared ``MSD_DEVICES`` axis may sit from the real calibration's.

Far tighter than ``convert``'s 5 deg warning tolerance: the constants were read
off these very files, so the only gap left is the three decimals they are
rounded to.
"""


# ── download ──────────────────────────────────────────────────────────────


def test_download_fetches_the_calibration_and_every_archive_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    hub: FakeHub = build_hub(tmp_path, monkeypatch, download=False)
    MsdDataset(hub.config).download()
    output: str = capsys.readouterr().out
    assert hub.fetched == [
        ("M_monado_datasets/MI_valve_index/extras/calibration.json",),
        (f"M_monado_datasets/MI_valve_index/MIO_others/{SEQUENCE}.zip",),
    ]
    assert (hub.root / "M_monado_datasets/MI_valve_index/extras/calibration.json").is_file()
    assert hub.archives[0].is_file()
    assert "msd-index: 1 of 1 sequence(s)" in output


def test_download_fetches_only_the_selected_sequences_and_lists_them_all(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub: FakeHub = build_hub(tmp_path, monkeypatch, download=False)
    other: str = "M_monado_datasets/MI_valve_index/MIO_others/MIO10_short_2_panorama.zip"
    hub.store.add(REPO_ID, other, b"zip")
    MsdDataset(replace(hub.config, sequences=(SEQUENCE,))).download()

    assert hub.archives[0].is_file()
    assert not (hub.root / other).exists()
    hub.store.refused[REPO_ID] = AssertionError("discover reached the Hub")
    assert [source.sequence for _, source in MsdDataset(hub.config).discover()] == [SEQUENCE, "MIO10_short_2_panorama"]


def test_download_honours_a_selection() -> None:
    assert MsdDataset.download_selects


# ── convert ───────────────────────────────────────────────────────────────


@pytest.mark.integration
def test_one_resolved_commit_serves_the_listing_the_fetches_and_the_rrd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvenc_ffmpeg: Path
) -> None:
    """Every Hub call and the recording carry the configured full SHA."""
    hub: FakeHub = build_hub(tmp_path, monkeypatch, download=False)
    dataset: MsdDataset = MsdDataset(replace(hub.config, revision=REVISION_SHA))
    dataset.download()
    identity, source = dataset.discover()[0]

    target: Path = dataset.convert(identity, source, force=False)

    assert hub.revisions, "the listing and both fetches all go through the hub"
    assert set(hub.revisions) == {REVISION_SHA}, f"a call used something other than the sha: {hub.revisions}"
    assert recording_properties(read_back(target), "capture")["hf_revision"] == REVISION_SHA


@pytest.mark.integration
def test_unpinned_revision_stops_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a sha there is no tree to name, so the conversion has nothing honest to record."""
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="no-such-branch"):
        replace(hub.config, revision="no-such-branch")




@pytest.mark.integration
@pytest.mark.parametrize("device", ["index", "g2"])
def test_convert_writes_one_replayable_recording_and_names_the_archive_as_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: MsdDeviceChoice, nvenc_ffmpeg: Path
) -> None:
    hub: FakeHub = build_hub(tmp_path, monkeypatch, device=device)
    dataset: MsdDataset = MsdDataset(hub.config)
    discovered: list[tuple[SequenceIdentity, MsdSource]] = dataset.discover()
    identity, source = discovered[0]

    target: Path = dataset.convert(identity, source, force=False)

    assert target.is_file()
    assert target.name == f"msd-{device}__{MSD_DEVICES[device].collections[0]}__{SEQUENCE}.rrd"
    store: rrc.ChunkStore = read_back(target)
    profile: MsdDevice = MSD_DEVICES[device]

    # t0 is gt's first stamp: it is earlier than every other stream in the fixture.
    start_time_ns: int = hub.clocks.firsts["gt"]
    assert start_time_ns == min(hub.clocks.firsts.values())
    for index in range(profile.num_cameras):
        samples: pa.Table = column_rows(store, f"{schema.video_path(0, index)}:VideoStream:sample")
        assert samples.num_rows == 6, f"cam{index} lost samples"
        first_ns: int = samples.column(schema.TIMELINE).combine_chunks().cast(pa.int64()).to_pylist()[0]
        assert first_ns == hub.clocks.firsts[f"cam{index}"] - start_time_ns

    assert column_rows(store, f"{schema.gyro_path(0, 0)}:Scalars:scalars").num_rows == 60
    assert column_rows(store, f"{schema.accel_path(0, 0)}:Scalars:scalars").num_rows == 60
    if profile.has_magnetometer:
        assert column_rows(store, f"{schema.field_path(0, 0)}:Scalars:scalars").num_rows == 6

    capture: dict[str, object] = recording_properties(store, "capture")
    assert capture["start_time_ns"] == start_time_ns
    assert capture["num_cameras"] == profile.num_cameras
    assert capture["num_frames"] == 6
    assert capture["device"] == device
    assert capture["device_label"] == profile.label
    assert capture["collection"] == profile.collections[0]
    assert capture["hf_revision"] == REVISION_SHA
    assert capture["duration_ns"] == max(hub.clocks.lasts.values()) - start_time_ns

    # The temp mp4s are gone; the archive is dataforge-convert's to delete (raw_files), the calibration stays for rebuilds.
    assert not list(hub.root.rglob("*.mp4"))
    assert hub.archives[0].is_file()
    assert dataset.raw_files(identity, source) == tuple(hub.archives)
    assert (hub.root / "M_monado_datasets" / profile.hf_dir / "extras" / "calibration.json").is_file()


def test_raw_files_are_the_archive_volumes_and_not_the_calibration(tmp_path: Path) -> None:
    dataset: MsdDataset = MsdDataset(MsdConfig(root=tmp_path))
    source: MsdSource = MsdSource("MIPB_beat_saber", "MIPB08_long", ("a/MIPB08_long.z01", "a/MIPB08_long.zip"), 7)
    identity: SequenceIdentity = SequenceIdentity("msd-index", ("MIPB_beat_saber", "MIPB08_long"))
    assert dataset.raw_files(identity, source) == (tmp_path / "a/MIPB08_long.z01", tmp_path / "a/MIPB08_long.zip")


@pytest.mark.integration
def test_a_sequence_whose_archives_were_not_downloaded_is_refused_with_the_download_to_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvenc_ffmpeg: Path
) -> None:
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    hub.archives[0].unlink()
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    with pytest.raises(FileNotFoundError, match=f"dataforge-download msd --device index --sequences MIO_others/{SEQUENCE}"):
        dataset.convert(identity, source, force=False)
    assert not paths.rrd_path(paths.output_root(), layer=paths.BASE_LAYER, identity=identity).exists()


@pytest.mark.integration
def test_a_failed_encode_keeps_the_archive_and_clears_the_scratch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    hub: FakeHub = build_hub(tmp_path, monkeypatch)

    def explode(*arguments: object, **keywords: object) -> int:
        raise RuntimeError("nvenc fell over")

    # The encoder is the layer module's now, so that is where the failure is injected.
    monkeypatch.setattr(msd_layers, "encode_frames_to_mp4", explode)
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    with pytest.raises(RuntimeError, match="nvenc fell over"):
        dataset.convert(identity, source, force=False)

    # The download is the expensive half, so it survives; the scratch does not.
    assert hub.archives[0].is_file()
    assert not (hub.root / "work" / SEQUENCE).exists()
    assert not paths.rrd_path(paths.output_root(), layer=paths.BASE_LAYER, identity=identity).exists()
    assert "kept the archive" in capsys.readouterr().out


@pytest.mark.integration
def test_a_machine_that_cannot_encode_av1_fails_before_it_reads_anything(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing GPU encoder must cost a second, not a multi-gigabyte extraction."""
    hub: FakeHub = build_hub(tmp_path, monkeypatch)

    def refuse(_ffmpeg: Path) -> None:
        raise RuntimeError("no av1_nvenc here")

    monkeypatch.setattr(msd, "require_av1_nvenc", refuse)
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]

    with pytest.raises(RuntimeError, match="no av1_nvenc here"):
        dataset.convert(identity, source, force=False)

    assert not (hub.root / "work").exists(), "the encoder check comes before the archive is opened"
    assert not paths.rrd_path(paths.output_root(), layer=paths.BASE_LAYER, identity=identity).exists()


@pytest.mark.integration
def test_a_sequence_with_every_layer_already_written_is_skipped_without_fetching(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    target: Path = paths.rrd_path(paths.output_root(), layer=paths.BASE_LAYER, identity=identity)
    for layer in (paths.BASE_LAYER, paths.GT_LAYER, paths.SENSOR_METADATA_LAYER):
        written: Path = paths.rrd_path(paths.output_root(), layer=layer, identity=identity)
        written.parent.mkdir(parents=True, exist_ok=True)
        written.write_bytes(b"already done")

    assert dataset.convert(identity, source, force=False) == target
    assert hub.fetched == []


@pytest.mark.integration
def test_a_world_up_the_data_disagrees_with_is_announced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], nvenc_ffmpeg: Path
) -> None:
    """A declared axis is a claim about the data; convert re-measures it every sequence."""
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    monkeypatch.setitem(MSD_DEVICES, "index", replace(MSD_DEVICES["index"], world_up="+z"))
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    dataset.convert(identity, source, force=False)

    output: str = capsys.readouterr().out
    assert "declares world_up +z" in output
    assert "measured +y" in output


@pytest.mark.integration
def test_a_follow_frame_the_calibration_disagrees_with_is_announced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], nvenc_ffmpeg: Path
) -> None:
    """A declared follow frame is a claim about the calibration; convert re-derives it."""
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    rolled: FollowFrame = FollowFrame(forward=MSD_DEVICES["index"].follow.forward, up=(0.0, 1.0, 0.0))
    monkeypatch.setitem(MSD_DEVICES, "index", replace(MSD_DEVICES["index"], follow=rolled))
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    dataset.convert(identity, source, force=False)

    output: str = capsys.readouterr().out
    assert "follow frame" in output
    assert "up off by 90.0 deg" in output, "a quarter-turn roll is what the tolerance exists to catch"


@pytest.mark.integration
def test_a_follow_frame_the_calibration_agrees_with_stays_quiet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], nvenc_ffmpeg: Path
) -> None:
    """The synthetic calibration is built from the Index's declared frame, so nothing is said."""
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    dataset.convert(identity, source, force=False)

    assert "follow frame" not in capsys.readouterr().out


# ── the layer rule ────────────────────────────────────────────────────────


def gt_rows(gt_rrd: Path) -> tuple[list[int], list[list[float]]]:
    """Every pose time and translation in a gt rrd, index-sorted.

    What a gt rebuild has to reproduce exactly: same clock, same positions.
    Read through the public reader, so it is what a consumer sees.
    """
    poses: pa.Table = column_rows(read_back(gt_rrd), f"{schema.rig_path(0)}:Transform3D:translation")
    times_ns: list[int] = poses.column(schema.TIMELINE).combine_chunks().cast(pa.int64()).to_pylist()
    return times_ns, [row[0] for row in poses.column(1).to_pylist()]


@pytest.mark.integration
def test_a_convert_publishes_the_gt_csv_verbatim_beside_the_two_rrds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvenc_ffmpeg: Path
) -> None:
    """The archive is deleted, so the one member gt still needs is kept as a sidecar."""
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    dataset.convert(identity, source, force=False)

    sidecar: Path = paths.sidecar_path(paths.output_root(), identity, msd.GT_SIDECAR_NAME)
    assert sidecar.is_file(), f"no sidecar at {sidecar}"
    assert sidecar == paths.output_root() / paths.SIDECAR_DIR / identity.recording_id / "gt.csv"
    # Verbatim: byte for byte what the archive shipped, not re-serialized columns.
    assert sidecar.read_bytes() == (tmp_path / "tree" / SEQUENCE / "mav0" / "gt" / "data.csv").read_bytes()


@pytest.mark.integration
def test_a_missing_gt_layer_is_rebuilt_from_the_sidecar_without_fetching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvenc_ffmpeg: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """This is what the sidecar is for: ``rm gt/*.rrd`` and a convert, no network, no encode.

    The rebuilt layer has to be the *same* layer — it reads the same csv and the
    same base rrd — so its rows are compared against the ones the full
    conversion wrote, not merely counted.
    """
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    base_target: Path = dataset.convert(identity, source, force=False)
    gt_target: Path = paths.rrd_path(paths.output_root(), layer=paths.GT_LAYER, identity=identity)
    before: tuple[list[int], list[list[float]]] = gt_rows(gt_target)
    base_bytes: bytes = base_target.read_bytes()
    fetches: int = len(hub.fetched)
    capsys.readouterr()

    gt_target.unlink()
    assert dataset.convert(identity, source, force=False) == base_target

    assert len(hub.fetched) == fetches, "base and the sidecar are on disk, so the archive is not fetched again"
    assert gt_rows(gt_target) == before, "a rebuilt gt layer is the same layer"
    assert base_target.read_bytes() == base_bytes, "rebuilding gt must not touch the base rrd"
    assert "no fetch" in capsys.readouterr().out


def imu_metadata(rrd: Path) -> tuple[ImuCalibration, ImuTimeShift]:
    """The noise model and the applied shift a sensor_metadata rrd states for the headset IMU, read as a catalog reads them."""
    table: pa.Table = read_back(rrd).reader(index=None, contents=schema.imu_path(0, 0)).to_arrow_table()
    assert f"{schema.imu_path(0, 0)}:simplecv.ImuTimeShift:applied_ns" in table.column_names, "typed, not the legacy AnyValues"
    return ImuCalibration.from_catalog(table, schema.imu_path(0, 0)), ImuTimeShift.from_catalog(table, schema.imu_path(0, 0))


@pytest.mark.integration
@pytest.mark.parametrize("device", ["index", "g2"])
def test_convert_states_the_headset_imu_noise_and_an_unshifted_clock_as_sensor_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: MsdDeviceChoice, nvenc_ffmpeg: Path
) -> None:
    hub: FakeHub = build_hub(tmp_path, monkeypatch, device=device)
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    dataset.convert(identity, source, force=False)

    noise, shift = imu_metadata(paths.rrd_path(paths.output_root(), layer=paths.SENSOR_METADATA_LAYER, identity=identity))
    # The values slam-rs-import-imu-calibration registered for every MSD headset, from this same file.
    assert (noise.gyro_noise_density, noise.accel_noise_density, noise.gyro_bias_random_walk, noise.accel_bias_random_walk, noise.rate_hz) == (
        0.000282, 0.016, 0.0001, 0.001, 1000.0,
    )
    assert noise.source is not None and "extras/calibration.json" in noise.source
    assert shift.applied_ns == 0, "every MSD stream shares one device clock; the IMU is not shifted against the cameras"
    assert shift.source is not None and shift.spread_ns is None


@pytest.mark.integration
def test_missing_gt_and_sensor_metadata_are_rebuilt_without_fetching_an_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvenc_ffmpeg: Path
) -> None:
    """``rm gt/*.rrd sensor_metadata/*.rrd`` and a convert: the sidecar and the few-kilobyte calibration suffice."""
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    base_target: Path = dataset.convert(identity, source, force=False)
    gt_target: Path = paths.rrd_path(paths.output_root(), layer=paths.GT_LAYER, identity=identity)
    metadata_target: Path = paths.rrd_path(paths.output_root(), layer=paths.SENSOR_METADATA_LAYER, identity=identity)
    before: tuple[ImuCalibration, ImuTimeShift] = imu_metadata(metadata_target)
    base_bytes: bytes = base_target.read_bytes()
    fetches: int = len(hub.fetched)

    gt_target.unlink()
    metadata_target.unlink()
    hub.archives[0].unlink()  # as dataforge-convert leaves it: the archive is gone, the calibration stays
    assert dataset.convert(identity, source, force=False) == base_target

    assert hub.fetched[fetches:] == []
    assert gt_target.is_file()
    assert imu_metadata(metadata_target) == before
    assert base_target.read_bytes() == base_bytes


@pytest.mark.integration
def test_a_missing_calibration_is_refused_with_the_download_to_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvenc_ffmpeg: Path) -> None:
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    dataset.convert(identity, source, force=False)
    paths.rrd_path(paths.output_root(), layer=paths.SENSOR_METADATA_LAYER, identity=identity).unlink()
    (hub.root / dataset.calibration_path).unlink()
    with pytest.raises(FileNotFoundError, match=f"dataforge-download msd --device index --sequences MIO_others/{SEQUENCE}"):
        dataset.convert(identity, source, force=False)


@pytest.mark.integration
def test_an_imu_noise_that_differs_per_axis_stops_the_convert_before_the_archive_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvenc_ffmpeg: Path
) -> None:
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    calibration: Path = hub.root / dataset.calibration_path
    document: dict = json.loads(calibration.read_text())
    document["value0"]["gyro_noise_std"] = [0.000282, 0.000282, 0.0003]
    calibration.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="gyro_noise_std"):
        dataset.convert(identity, source, force=False)
    assert not (hub.root / "work").exists(), "the calibration is checked before the multi-gigabyte archive is opened"


@pytest.mark.integration
def test_a_missing_gt_layer_with_no_sidecar_falls_back_to_the_archive_and_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvenc_ffmpeg: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Without the sidecar there is nothing to rebuild from, and the downloaded archive is the only option."""
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    base_target: Path = dataset.convert(identity, source, force=False)
    gt_target: Path = paths.rrd_path(paths.output_root(), layer=paths.GT_LAYER, identity=identity)
    sidecar: Path = paths.sidecar_path(paths.output_root(), identity, msd.GT_SIDECAR_NAME)
    capsys.readouterr()

    gt_target.unlink()
    sidecar.unlink()
    assert dataset.convert(identity, source, force=False) == base_target

    assert gt_target.is_file() and sidecar.is_file(), "the fallback re-reads the archive and republishes both"
    assert "cannot be rebuilt" in capsys.readouterr().out


@pytest.mark.integration
def test_both_layers_and_the_sidecar_are_skipped_when_all_three_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvenc_ffmpeg: Path
) -> None:
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    base_target: Path = dataset.convert(identity, source, force=False)
    fetches: int = len(hub.fetched)

    assert dataset.convert(identity, source, force=False) == base_target
    assert len(hub.fetched) == fetches, "everything exists, so nothing is downloaded"


@pytest.mark.integration
def test_force_republishes_both_layers_and_the_sidecar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nvenc_ffmpeg: Path) -> None:
    """``--force`` bypasses the skip checks and nothing else: all three come back."""
    hub: FakeHub = build_hub(tmp_path, monkeypatch)
    dataset: MsdDataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    base_target: Path = dataset.convert(identity, source, force=False)
    gt_target: Path = paths.rrd_path(paths.output_root(), layer=paths.GT_LAYER, identity=identity)
    sidecar: Path = paths.sidecar_path(paths.output_root(), identity, msd.GT_SIDECAR_NAME)
    before: tuple[list[int], list[list[float]]] = gt_rows(gt_target)

    assert dataset.convert(identity, source, force=True) == base_target

    for published in (base_target, gt_target, sidecar):
        assert published.is_file(), f"{published} was not republished"
        assert not list(published.parent.glob("*.tmp")), f"a staged temp survived beside {published}"
    assert gt_rows(gt_target) == before, "the same inputs give the same layer"




# ── blueprints ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("device", ["index", "g2", "odyssey"])
def test_both_blueprints_serialize_for_every_device_layout(tmp_path: Path, device: MsdDeviceChoice) -> None:
    dataset: MsdDataset = MsdDataset(MsdConfig(device=device))
    default_path: Path = tmp_path / f"{device}.rbl"
    table_path: Path = tmp_path / f"{device}-table.rbl"

    dataset.default_blueprint().save(f"msd-{device}", str(default_path))
    dataset.table_blueprint().save(f"msd-{device}", str(table_path))

    assert default_path.stat().st_size > 0
    assert table_path.stat().st_size > 0


@pytest.mark.parametrize("device", ["index", "g2", "odyssey"])
def test_every_declared_follow_frame_is_two_orthogonal_unit_vectors(device: MsdDeviceChoice) -> None:
    """The constants are typed in by hand from a calibration, so the invariant is checked here."""
    follow: FollowFrame = MSD_DEVICES[device].follow
    assert np.linalg.norm(follow.forward) == pytest.approx(1.0, abs=1e-3)
    assert np.linalg.norm(follow.up) == pytest.approx(1.0, abs=1e-3)
    assert float(np.dot(follow.forward, follow.up)) == pytest.approx(0.0, abs=1e-3)


@pytest.mark.golden
@pytest.mark.parametrize("device", ["index", "g2", "odyssey"])
def test_every_declared_follow_frame_is_the_real_calibration_own(device: MsdDeviceChoice) -> None:
    """The constants exist only because ``register`` has no sequence to derive them from.

    That makes them a copy of a derivation, and a copy can rot: this reads the
    device's **real** ``calibration.json`` and re-derives the pair. ``convert``
    re-checks the same thing per sequence but only warns past 5 deg; here the two
    must agree to 0.05 deg, because nothing but the constants' three decimals
    separates them.
    """
    declared: FollowFrame = MSD_DEVICES[device].follow
    derived: FollowFrame = follow_frame(load_calibration(calibration_fixture(device), expected_cameras=MSD_DEVICES[device].num_cameras))

    for axis, (stated, real) in (("forward", (declared.forward, derived.forward)), ("up", (declared.up, derived.up))):
        stated_xyz: Float64[ndarray, "3"] = np.asarray(stated, dtype=np.float64)
        cosine: float = float(np.dot(stated_xyz, real) / np.linalg.norm(stated_xyz))
        deviation_deg: float = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
        assert deviation_deg < FOLLOW_FRAME_AGREEMENT_DEG, f"{device}'s declared {axis} is {deviation_deg:.3f} deg off its calibration"


@pytest.mark.parametrize("device", ["index", "g2", "odyssey"])
def test_both_follow_views_are_oriented_by_the_device_own_frame(device: MsdDeviceChoice) -> None:
    """Every headset carries its IMU differently, so one shared eye would tilt two of three."""
    follow: FollowFrame = MSD_DEVICES[device].follow
    dataset: MsdDataset = MsdDataset(MsdConfig(device=device))

    for blueprint in (dataset.default_blueprint(), dataset.table_blueprint()):
        view: rrb.View = next(each for each in blueprint_views(blueprint) if each.name == "Follow")
        eye: object = view.properties["EyeControls3D"]
        assert isinstance(eye, rrb.EyeControls3D)
        assert eye_vector(eye.eye_up) == pytest.approx(list(follow.up), abs=1e-6)
        assert eye_vector(eye.look_target) == pytest.approx([0.3 * axis for axis in follow.forward], abs=1e-6)
        # Behind the headset and above it: the eye leans against forward and with up.
        position: list[float] = eye_vector(eye.position)
        assert float(np.dot(position, follow.forward)) < 0.0
        assert float(np.dot(position, follow.up)) > 0.0


UPRIGHT_FOLLOW: FollowFrame = FollowFrame(forward=(0.0, 0.0, 1.0), up=(0.0, -1.0, 0.0))
"""A stand-in frame for the layout tests, which are about panes and not orientation."""


def test_only_a_magnetometer_device_gets_the_third_plot_pane() -> None:
    with_magnetometer: list[rrb.View] = blueprint_views(build_blueprint(4, has_magnetometer=True, follow=UPRIGHT_FOLLOW))
    without: list[rrb.View] = blueprint_views(build_blueprint(2, has_magnetometer=False, follow=UPRIGHT_FOLLOW))

    assert [view.name for view in with_magnetometer if isinstance(view, rrb.TimeSeriesView)] == [
        "Gyroscope",
        "Accelerometer",
        "Magnetometer",
    ]
    assert [view.name for view in without if isinstance(view, rrb.TimeSeriesView)] == ["Gyroscope", "Accelerometer"]
    assert [view.name for view in with_magnetometer if isinstance(view, rrb.Spatial2DView)] == ["cam0", "cam1", "cam2", "cam3"]
    assert [view.name for view in without if isinstance(view, rrb.Spatial2DView)] == ["cam0", "cam1"]
    magnetometer_pane: rrb.View = next(view for view in with_magnetometer if view.name == "Magnetometer")
    assert str(magnetometer_pane.contents) == schema.field_path(0, 0)

    # The gt overrides are inert in a base-only rrd but must already name the gt paths.
    follow: rrb.View = next(view for view in without if view.name == "Follow")
    assert set(follow.visualizer_overrides) == {schema.trajectory_path("gt"), schema.trail_path("gt")}
    rig: rrb.View = next(view for view in without if view.name == "Rig")
    assert set(rig.visualizer_overrides) == {schema.trail_path("gt"), schema.rig_path(0)}, "hidden trail plus the rig's pose marker"


def test_the_two_3d_views_are_complementary_views_of_one_path() -> None:
    """The overview hides the trail; the Follow view keeps the whole path as dim context.

    Hiding the trajectory in the Follow view left the highlighted trail floating
    with nothing to place it against, so the path stays and is overridden thin and
    dim instead — context behind the highlight rather than a competing stroke.
    """
    views: list[rrb.View] = blueprint_views(build_blueprint(2, has_magnetometer=False, follow=UPRIGHT_FOLLOW))
    rig: rrb.View = next(view for view in views if view.name == "Rig")
    follow: rrb.View = next(view for view in views if view.name == "Follow")

    assert rig.visualizer_overrides[schema.trail_path("gt")] == rrb.EntityBehavior(visible=False), "the overview still hides the trail"

    dimmed: object = follow.visualizer_overrides[schema.trajectory_path("gt")]
    assert isinstance(dimmed, rr.LineStrips3D), "the Follow view styles the path rather than hiding it"
    assert dimmed.radii is not None and dimmed.colors is not None
    assert dimmed.radii.as_arrow_array().to_pylist() == [-blueprints.DIM_TRAJECTORY_RADIUS_UI_POINTS], "thin, and in ui points"
    packed: int = dimmed.colors.as_arrow_array().to_pylist()[0]
    assert ((packed >> 24) & 0xFF, (packed >> 16) & 0xFF, (packed >> 8) & 0xFF) == blueprints.DIM_TRAJECTORY_COLOR
    trail_override: object = follow.visualizer_overrides[schema.trail_path("gt")]
    assert isinstance(trail_override, rrb.VisibleTimeRanges), "the trail is still the cursor-relative window"


@pytest.mark.integration
@pytest.mark.parametrize("device", ["index", "g2"])
def test_cameras_read_independent_archives_at_the_same_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: MsdDeviceChoice, nvenc_ffmpeg: Path
) -> None:
    import threading

    from dataforge.archives import ZipMemberReader

    hub: FakeHub = build_hub(tmp_path, monkeypatch, device=device)
    barrier = threading.Barrier(min(3, MSD_DEVICES[device].num_cameras), timeout=3.0)
    original = ZipMemberReader.iter_members
    readers: list[ZipMemberReader] = []

    def gated(reader: ZipMemberReader, members):
        readers.append(reader)
        if len(readers) <= barrier.parties:
            barrier.wait()
        yield from original(reader, members)

    monkeypatch.setenv("DATAFORGE_NVENC_SLOTS", "3")
    monkeypatch.setattr(ZipMemberReader, "iter_members", gated)
    dataset = MsdDataset(hub.config)
    identity, source = dataset.discover()[0]
    assert dataset.convert(identity, source, force=False).is_file()
    assert len({id(reader.archive) for reader in readers}) == MSD_DEVICES[device].num_cameras


def test_prefetch_and_convert_read_downloaded_archives_without_the_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext

    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "output"))
    root: Path = tmp_path / "raw"
    dataset: MsdDataset = MsdDataset(MsdConfig(root=root))
    identity: SequenceIdentity = SequenceIdentity("msd-index", ("collection", "next"))
    source: MsdSource = MsdSource("collection", "next", ("next.zip",), 4)
    root.mkdir()
    (root / "next.zip").write_bytes(b"data")
    (root / dataset.calibration_path).parent.mkdir(parents=True)
    (root / dataset.calibration_path).write_bytes(calibration_fixture("index").read_bytes())

    def offline(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("reached the network")

    def read(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("synthetic reader reached")

    monkeypatch.setattr(msd.transports, "hf_fetch", offline)
    monkeypatch.setattr(msd, "list_collection_files", offline)
    monkeypatch.setattr(msd, "require_av1_nvenc", lambda _: None)
    monkeypatch.setattr(msd, "resolve_ffmpeg", lambda: Path("ffmpeg"))
    monkeypatch.setattr(MsdDataset, "warn_on_follow_frame", lambda *_args: None)
    monkeypatch.setattr(msd, "open_member_reader", lambda *_args: nullcontext(None))
    monkeypatch.setattr(msd, "read_sequence", read)
    dataset.prefetch_next(identity, source, current_source=MsdSource("collection", "current", (), 0), force=False)
    with pytest.raises(RuntimeError, match="synthetic reader reached"):
        dataset.convert(identity, source, force=False)
    assert (root / "next.zip").read_bytes() == b"data", "a failed convert keeps the archive"
