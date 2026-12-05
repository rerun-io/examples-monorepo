"""The RT-DETR fine-tune's split goes through the shared ``apis.train.training_segments``: held episodes, whole GSI shards and whole
Gen-HumanEgo sessions stay out of training, including episodes registered after the freeze and episodes without provenance."""

import datetime

import pyarrow as pa
import pytest

pytest.importorskip("rerun.catalog", reason="the split reads catalog segment tables (handtrack-dev)")

DAY_NS: int = int(datetime.datetime(2026, 5, 1, 12, tzinfo=datetime.UTC).timestamp() * 1e9)
OTHER_DAY_NS: int = DAY_NS + 86_400 * 10**9


def fake_dataset(key: str, table: pa.Table, meshed: list[str]):
    """A catalog ``DatasetEntry`` answering the two calls ``training_segments`` makes: its (cached) segment table and the hand_mesh layer."""
    from rerun.catalog import DatasetEntry

    from handtrack.data import catalog

    class FakeDataset(DatasetEntry):
        def __init__(self) -> None:  # no catalog connection
            pass

        @property
        def id(self) -> str:  # pyrefly: ignore[bad-override]
            return key

        def layer(self, name: str):  # pyrefly: ignore[bad-override]
            assert name == "hand_mesh"
            return type("Layer", (), {"segment_ids": lambda _self: meshed})()

    catalog._SEGMENT_TABLES[key] = table
    return FakeDataset()


def test_a_new_episode_of_a_held_out_session_stays_out_of_training() -> None:
    from handtrack.apis.train import DetectorHoldout, training_segments

    holdout = DetectorHoldout(note="", segments={"dataforge-gen-humanego": ["h1"]}, held_sessions={"dataforge-gen-humanego": [f"kitchen@{datetime.date(2026, 5, 1)}"]})
    ids = ["h1", "same-session-later", "same-scene-other-day", "no-session", "other"]
    table = pa.table({"rerun_segment_id": ids, "rerun_layer_names": [["base", "hand_mesh"]] * 5,
                      "property:episode:sst": [["kitchen"], ["kitchen"], ["kitchen"], None, ["garage"]],
                      "property:RecordingInfo:start_time": [[DAY_NS], [DAY_NS + 3600 * 10**9], [OTHER_DAY_NS], [DAY_NS], [DAY_NS]]})
    dataset = fake_dataset("test-ghe-sessions", table, meshed=ids)
    assert training_segments(dataset, "dataforge-gen-humanego", holdout) == ["other", "same-scene-other-day"]


def test_gsi_training_drops_held_shards_and_unknown_provenance_and_needs_a_split() -> None:
    from handtrack.apis.train import DetectorHoldout, training_segments

    ids = ["g1", "held-shard-later", "no-shard", "two-shards", "kept"]
    table = pa.table({"rerun_segment_id": ids, "rerun_layer_names": [["base"]] * 5,
                      "property:gsi_provenance:hf_shard": [["shard-1"], ["shard-9"], None, ["shard-1", "shard-2"], ["shard-2"]]})
    dataset = fake_dataset("test-gsi-shards", table, meshed=[])
    holdout = DetectorHoldout(note="", segments={"dataforge-gsi-robocap": ["g1"]}, held_shards={"dataforge-gsi-robocap": ["shard-9"]})
    assert training_segments(dataset, "dataforge-gsi-robocap", holdout) == ["kept"]
    with pytest.raises(ValueError, match="no held-out episodes"):
        training_segments(dataset, "dataforge-gsi-robocap", DetectorHoldout(note="", segments={}))


def test_validation_frames_must_come_from_held_out_episodes() -> None:
    from handtrack.apis.train import DetectorHoldout

    with pytest.raises(ValueError, match="not held out"):
        DetectorHoldout(note="", segments={"dataforge-gsi-robocap": ["g1"]}, validation={"dataforge-gsi-robocap": {"g2": [0, 1]}})


def test_the_rtdetr_holdout_in_the_repo_loads() -> None:
    from pathlib import Path

    from serde.json import from_json

    from handtrack.apis.train import DetectorHoldout

    holdout = from_json(DetectorHoldout, (Path(__file__).parents[1] / "configs" / "detector_holdout_rtdetr.json").read_text())
    assert len(holdout.segments["dataforge-gsi-robocap"]) == 468 and len(holdout.held_shards["dataforge-gsi-robocap"]) == 17
    assert len(holdout.held_sessions["dataforge-gen-humanego"]) == 37 and set(holdout.validation) == {"dataforge-gsi-robocap", "dataforge-gen-humanego"}
