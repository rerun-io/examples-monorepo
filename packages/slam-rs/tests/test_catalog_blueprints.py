"""Check the named layouts at the catalog file boundary."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import MagicMock
from urllib.parse import unquote, urlparse

import pytest

pytest.importorskip("rerun", reason="requires the Rerun SDK")


def test_named_blueprints_leave_activation_to_the_catalog(tmp_path: Path) -> None:
    from simplecv.rerun_blueprints import save_named_blueprint

    from slam_rs.catalog_blueprints import OVERVIEW, catalog_blueprints

    layouts = dict(catalog_blueprints((0, 1, 4, 5), tuple(range(6))))
    assert tuple(layouts) == (
        "Overview",
        "Front end",
        "IMU preintegration",
        "Local estimator",
        "Loop closure",
        "Final map & global BA",
        "Sensors & timing",
    )
    output = tmp_path / "overview.rbl"
    save_named_blueprint(layouts[OVERVIEW], "robocap", output)
    dump = subprocess.run(["rerun", "rrd", "print", "-vvv", str(output)], check=True, capture_output=True, text=True).stdout
    assert "BlueprintActivationCommand" not in dump
    assert "robocap" in dump
    assert "/world/rig_00/cam_04/pinhole/keypoints" in dump
    assert "/world/rig_00/cam_04/pinhole/video" in dump
    assert "/world/rig_00/cam_04/pinhole/slam_sync_video" in dump
    assert "VideoFrameReference:draw_order" in dump
    assert "/world/runs/slam_rs/framing" not in dump
    assert "/world/rig_00/cam_02/pinhole/keypoints" not in dump


NAMES = ("Overview", "Front end", "IMU preintegration", "Local estimator", "Loop closure", "Final map & global BA", "Sensors & timing")


def _catalog(names: tuple[str, ...] = NAMES[:2]) -> tuple[MagicMock, dict[str, Any]]:
    """A catalog double with unique names, immutable IDs and independently failing operations."""
    import rerun.chunk as rrc
    from rerun.catalog import DatasetEntry, RegisteredBlueprint

    dataset = MagicMock(spec=DatasetEntry)
    dataset.name, dataset.id = "robocap", "dataset-entry"
    state: dict[str, Any] = {"blueprints": {}, "active": "old-0", "failure": None}

    def add(blueprint_id: str, name: str, uri: str = "") -> MagicMock:
        blueprint = MagicMock(spec=RegisteredBlueprint)
        blueprint.id, blueprint.name, blueprint.kind, blueprint.uri = blueprint_id, name, "recording", uri

        def rename(plain: str) -> MagicMock:
            assert all(b.name != plain or b.id == blueprint_id for b in state["blueprints"].values())
            failure = state["failure"]
            if failure == ("rename", plain, False):
                raise OSError("rename failed")
            replacement = add(blueprint_id, plain, uri)
            if failure == ("rename", plain, True):
                raise OSError("rename response failed")
            return replacement

        blueprint.rename.side_effect = rename
        state["blueprints"][blueprint_id] = blueprint
        return blueprint

    for index, name in enumerate(names):
        add(f"old-{index}", name)

    def register(uri: str, name: str, *, set_default: bool) -> MagicMock:
        assert not set_default and all(b.name != name for b in state["blueprints"].values())
        if state["failure"] == "register" and name.startswith("Front end"):
            raise OSError("register failed")
        path = Path(unquote(urlparse(uri).path))
        return add(rrc.RrdReader(path).blueprints()[0].recording_id, name, uri)

    def activate(blueprint: MagicMock) -> None:
        generation_dir = blueprint.uri.rsplit("/", 1)[0] + "/"
        assert sum(b.uri.startswith(generation_dir) for b in state["blueprints"].values()) == len(names)
        if state["failure"] == "activate":
            raise OSError("activate failed")
        state["active"] = blueprint.id
        if state["failure"] == "response":
            raise OSError("response failed")

    def retire(*, segments_to_drop: list[str], layers_to_drop: list[str]) -> MagicMock:
        assert not layers_to_drop
        assert state["active"] not in segments_to_drop
        if state["failure"] == "retire":
            raise OSError("retire failed")
        for blueprint_id in segments_to_drop:
            state["blueprints"].pop(blueprint_id)
        return MagicMock()

    def default() -> MagicMock:
        if state["failure"] == "verify":
            raise OSError("verify failed")
        return state["blueprints"][state["active"]]

    dataset.blueprint_dataset.return_value = MagicMock(spec=DatasetEntry)
    dataset.blueprints.side_effect = lambda: list(state["blueprints"].values())
    dataset.default_blueprint.side_effect = default
    dataset.register_blueprint.side_effect = register
    dataset.set_default_blueprint.side_effect = activate
    dataset.blueprint_dataset.return_value.unregister.side_effect = retire
    return dataset, state


def _files(root: Path, names: tuple[str, ...] = NAMES[:2]) -> dict[str, Path]:
    import rerun.blueprint as rrb
    from simplecv.rerun_blueprints import save_named_blueprint

    files = {name: root / f"{index}.rbl" for index, name in enumerate(names)}
    for name, path in files.items():
        save_named_blueprint(rrb.Blueprint(rrb.Spatial3DView(name=name)), "robocap", path)
    return files


@pytest.mark.parametrize("failure", ["register", "activate", "response", "verify", "retire", None])
def test_layout_rollout_keeps_a_complete_default(tmp_path: Path, failure: str | None) -> None:
    from slam_rs.apis.catalog_blueprints import publish_layouts

    dataset, state = _catalog()
    state["failure"] = failure
    args = (dataset, _files(tmp_path / "publisher"), "first")
    kwargs = {"catalog": "rerun+http://test:51235", "lock_dir": tmp_path / "locks"}
    if failure is None:
        publish_layouts(*args, **kwargs)
        assert len(state["blueprints"]) == 2
        assert dataset.default_blueprint().name == "Overview"
    else:
        with pytest.raises(OSError, match=f"{failure} failed"):
            publish_layouts(*args, **kwargs)
        assert {"old-0", "old-1"} <= state["blueprints"].keys()
        assert len(state["blueprints"]) == (2 if failure == "register" else 4)
    assert state["active"] in state["blueprints"]
    if failure is None:
        assert {b.name for b in dataset.blueprints()} == set(NAMES[:2])


def test_publishers_with_distinct_output_dirs_take_turns(tmp_path: Path) -> None:
    from slam_rs.apis.catalog_blueprints import publish_layouts

    dataset, state = _catalog()
    a_staged, allow_a_activation, b_started = Event(), Event(), Event()
    activate = dataset.set_default_blueprint.side_effect
    files = {version: _files(tmp_path / version) for version in ("a", "b")}

    def pause_before_activation(blueprint: MagicMock) -> None:
        if "/a/" in blueprint.uri:
            a_staged.set()
            assert allow_a_activation.wait(5)
        activate(blueprint)

    dataset.set_default_blueprint.side_effect = pause_before_activation

    def publish(version: str, started: Event | None = None) -> None:
        if started is not None:
            started.set()
        publish_layouts(dataset, files[version], version, catalog="rerun+http://test:51235", lock_dir=tmp_path / "locks")

    with ThreadPoolExecutor(max_workers=2) as executor:
        a = executor.submit(publish, "a")
        try:
            assert a_staged.wait(5)
            b = executor.submit(publish, "b", b_started)
            assert b_started.wait(5)
            with pytest.raises(TimeoutError):
                b.result(timeout=0.1)
            assert all("/b/" not in b.uri for b in dataset.blueprints())
        finally:
            allow_a_activation.set()
        a.result(timeout=5)
        b.result(timeout=5)
    assert len(state["blueprints"]) == 2
    assert "/b/" in dataset.default_blueprint().uri
    assert dataset.default_blueprint().name == "Overview"


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("committed", [False, True], ids=["before-commit", "reply-lost"])
def test_retry_cleans_every_name_after_a_rename_failure(
    tmp_path: Path, name: str, committed: bool, caplog: pytest.LogCaptureFixture,
) -> None:
    from slam_rs.apis.catalog_blueprints import publish_layouts

    dataset, state = _catalog(NAMES)
    files = _files(tmp_path / "first", NAMES)
    args = (dataset, files, "first")
    kwargs = {"catalog": "rerun+http://test:51235", "lock_dir": tmp_path / "locks"}
    state["failure"] = ("rename", name, committed)
    with pytest.raises(OSError, match="rename .*failed|rename failed"):
        publish_layouts(*args, **kwargs)

    generation_ids = set(state["blueprints"])
    overview_id = dataset.default_blueprint().id
    assert len(generation_ids) == len(NAMES)
    assert not any(key.startswith("old-") for key in generation_ids)
    first_unrenamed = NAMES.index(name) + int(committed)
    assert {bp.name for bp in dataset.blueprints()} == set(NAMES[:first_unrenamed]) | {
        f"{item} · SLAM first" for item in NAMES[first_unrenamed:]
    }
    assert name in caplog.text and overview_id in caplog.text
    assert "Re-run" in caplog.text

    state["failure"] = None
    publish_layouts(*args, **kwargs)
    assert dataset.default_blueprint().id == overview_id
    assert dataset.default_blueprint().name == "Overview"
    assert {b.name for b in dataset.blueprints()} == set(NAMES)
    assert set(state["blueprints"]) == generation_ids
    assert dataset.register_blueprint.call_count == len(NAMES)


@pytest.mark.integration
def test_real_catalog_retires_the_legacy_generation_after_activating_the_new_one(tmp_path: Path) -> None:
    import rerun as rr
    import rerun.blueprint as rrb
    from simplecv.rerun_blueprints import save_named_blueprint

    from slam_rs.apis.catalog_blueprints import publish_layouts

    with rr.server.Server() as server:
        dataset = server.client().create_dataset("robocap")
        old = tmp_path / "legacy.rbl"
        save_named_blueprint(rrb.Blueprint(rrb.Spatial3DView(name="legacy")), "robocap", old)
        initial = dataset.register_blueprint(old.as_uri(), "Overview")
        next_files = _files(tmp_path)
        publish_layouts(dataset, next_files, "next", catalog=server.url(), lock_dir=tmp_path / "locks")
        active = dataset.default_blueprint()
        assert active is not None and active.id != initial.id and active.name == "Overview"
        complete = {blueprint.name: blueprint.id for blueprint in dataset.blueprints()}
        assert complete.keys() == {"Overview", "Front end"}
        front = dataset.get_blueprint_by_name("Front end")
        assert front is not None
        front.rename("Front end · SLAM next")
        publish_layouts(dataset, next_files, "next", catalog=server.url(), lock_dir=tmp_path / "locks")
        repaired_default = dataset.default_blueprint()
        assert repaired_default is not None and repaired_default.id == active.id
        assert {blueprint.name: blueprint.id for blueprint in dataset.blueprints()} == complete
