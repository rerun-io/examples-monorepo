"""Backfill augments existing catalog recordings without replacing their base."""

import hashlib
from pathlib import Path

import pytest
import rerun as rr

pytest.importorskip("rerun.catalog", reason="calibration backfill tests need the Rerun catalog dependencies")

from rerun.catalog import CatalogClient, DatasetEntry  # noqa: E402
from rerun.chunk import RrdReader  # noqa: E402
from robocap_factory import write_factory  # noqa: E402
from simplecv.imu_calibration import ImuTimeShift  # noqa: E402

from dataforge.apis.register import Config as RegisterConfig  # noqa: E402
from dataforge.apis.register import main as register  # noqa: E402
from dataforge.apis.robocap_calibration import Config, main  # noqa: E402

pytestmark = pytest.mark.integration


def test_backfill_adds_only_static_metadata_and_preserves_base(tmp_path: Path) -> None:
    device: str = "f408193e6447b3b0"
    segment: str = f"robocap__{device}__s00000015"
    write_factory(tmp_path, device)
    base: Path = tmp_path / "base.rrd"
    with rr.RecordingStream("dataforge", recording_id=segment) as recording:
        recording.save(base)
        recording.send_property("capture", rr.AnyValues(schema="dataforge:v1"))
        recording.log("/world/rig_00/cam_04", rr.AnyValues(name="left"), static=True)
        recording.set_time("video_time", duration=1.0)
        recording.log("/world/rig_00/imu_00/gyro", rr.Scalars([1.0, 2.0, 3.0]))
    before: str = hashlib.sha256(base.read_bytes()).hexdigest()
    with rr.server.Server(datasets={"robocap": [base]}) as server:
        client: CatalogClient = server.client()
        dataset: DatasetEntry = client.get_dataset("robocap")
        for _ in range(2):
            main(Config(catalog_url=server.url(), root=tmp_path, output_dir=tmp_path / "calibration", segments=(segment,)))
        rows = dataset.segment_table().select("rerun_layer_names").to_arrow_table().to_pylist()
        assert [sorted(row["rerun_layer_names"]) for row in rows] == [["base", "sensor_metadata"]]
        table = dataset.filter_contents(["/world/rig_00/imu_00"]).reader(index=None).to_arrow_table()
        assert table["/world/rig_00/imu_00:simplecv.ImuTimeShift:applied_ns"].to_pylist() == [[-14_902_432]]
    assert hashlib.sha256(base.read_bytes()).hexdigest() == before
    # A layer must not restate the segment's recording properties (rerun-data-model gotcha 7).
    layer_entities: set[str] = {str(chunk.entity_path) for chunk in RrdReader(tmp_path / "calibration" / f"{segment}.rrd").stream()}
    assert "/__properties" not in layer_entities
    assert "/world/rig_00/imu_00" in layer_entities


def write_base(path: Path, segment: str, shift: rr.AsComponents | None) -> None:
    """A dataforge:v1 base recording with one named camera; ``shift`` None leaves the IMU statics out."""
    with rr.RecordingStream("dataforge", recording_id=segment) as recording:
        recording.save(path)
        recording.send_property("capture", rr.AnyValues(schema="dataforge:v1"))
        recording.log("/world/rig_00/cam_04", rr.AnyValues(name="left"), static=True)
        if shift is not None:
            recording.log("/world/rig_00/imu_00", shift, static=True)


@pytest.mark.parametrize(
    ("factory_shift", "refusal"),
    [
        (ImuTimeShift(applied_ns=-1_221_003, source="factory"), "states an applied IMU shift of -1221003 ns, not the legacy -14902432"),
        (rr.AnyValues(applied_time_shift_ns=-1_221_003), "s00000028: .*applied_time_shift_ns as untyped columns .*rewrite this segment's sensor_metadata"),
    ],
    ids=["typed", "unmigrated-untyped"],
)
def test_backfill_leaves_recordings_converted_with_their_factory_shift_alone(tmp_path: Path, factory_shift: rr.AsComponents, refusal: str) -> None:
    device: str = "fe6fede545c972fa"
    write_factory(tmp_path, device)
    legacy: str = f"robocap__{device}__s00000022"
    factory: str = f"robocap__{device}__s00000028"
    write_base(tmp_path / "legacy.rrd", legacy, None)
    write_base(tmp_path / "factory.rrd", factory, factory_shift)
    with rr.server.Server(datasets={"robocap": [tmp_path / "legacy.rrd", tmp_path / "factory.rrd"]}) as server:
        main(Config(catalog_url=server.url(), root=tmp_path, output_dir=tmp_path / "calibration"))
        assert sorted(path.name for path in (tmp_path / "calibration").iterdir()) == [f"{legacy}.rrd"]
        with pytest.raises(ValueError, match=refusal):
            main(Config(catalog_url=server.url(), root=tmp_path, output_dir=tmp_path / "calibration", segments=(factory,)))


def test_registration_restores_saved_sensor_metadata_after_a_catalog_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    segment: str = "robocap__f408193e6447b3b0__s00000015"
    for layer in ("base", "sensor_metadata"):
        folder: Path = tmp_path / layer
        folder.mkdir()
        with rr.RecordingStream("dataforge", recording_id=segment) as recording:
            recording.save(folder / f"{segment}.rrd")
            metadata: rr.AnyValues = rr.AnyValues(kind="imu") if layer == "base" else rr.AnyValues(applied_time_shift_ns=-14_902_432)
            recording.log("/world/rig_00/imu_00", metadata, static=True)
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    with rr.server.Server() as server:
        register(RegisterConfig(catalog_url=server.url()))
        client: CatalogClient = server.client()
        entry: DatasetEntry = client.get_dataset("dataforge.full.robocap")
        table = entry.filter_contents(["/world/rig_00/imu_00"]).reader(index=None).to_arrow_table()
        assert table["/world/rig_00/imu_00:applied_time_shift_ns"].to_pylist() == [[-14_902_432]]


def test_the_backfill_refuses_its_own_untyped_layer_and_leaves_it_registered(tmp_path: Path) -> None:
    """No fallback, not even for the backfill: a session its previous release wrote untyped is reconverted."""
    device: str = "f408193e6447b3b0"
    segment: str = f"robocap__{device}__s00000015"
    write_factory(tmp_path, device)
    write_base(tmp_path / "base.rrd", segment, None)
    old_layer: Path = tmp_path / "old" / f"{segment}.rrd"
    old_layer.parent.mkdir()
    with rr.RecordingStream("dataforge", recording_id=segment) as recording:
        recording.save(old_layer)
        recording.log("/world/rig_00/imu_00", rr.AnyValues(applied_time_shift_ns=-14_902_432, time_shift_source="legacy"), static=True)
    with rr.server.Server(datasets={"robocap": [tmp_path / "base.rrd"]}) as server:
        client: CatalogClient = server.client()
        dataset: DatasetEntry = client.get_dataset("robocap")
        dataset.register([old_layer.as_uri()], layer_name="sensor_metadata").wait()
        with pytest.raises(ValueError, match=rf"{segment}: .*applied_time_shift_ns.*rewrite"):
            main(Config(catalog_url=server.url(), root=tmp_path, output_dir=tmp_path / "calibration", segments=(segment,)))
        table = dataset.filter_contents(["/world/rig_00/imu_00"]).reader(index=None).to_arrow_table()
        assert table["/world/rig_00/imu_00:applied_time_shift_ns"].to_pylist() == [[-14_902_432]]
        assert not (tmp_path / "calibration").exists()

