"""Check the named layouts at the catalog file boundary."""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from typing import Any
from unittest.mock import MagicMock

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


def _catalog() -> tuple[MagicMock, dict[str, Any]]:
    """A catalog double with unique names, immutable IDs and independently failing operations."""
    from rerun.catalog import DatasetEntry, RegisteredBlueprint

    def add(blueprint_id: str, name: str) -> MagicMock:
        blueprint = MagicMock(spec=RegisteredBlueprint)
        blueprint.id, blueprint.name, blueprint.kind = blueprint_id, name, "recording"
        return blueprint

    dataset = MagicMock(spec=DatasetEntry)
    dataset.name, dataset.id = "robocap", "dataset-entry"
    previous = {"old-overview": add("old-overview", "Overview"), "old-front": add("old-front", "Front end")}
    state: dict[str, Any] = {"blueprints": previous.copy(), "active": previous["old-overview"], "failure": None}

    def register(uri: str, name: str, *, set_default: bool) -> MagicMock:
        assert not set_default and all(b.name != name for b in state["blueprints"].values())
        if state["failure"] == "register" and name.startswith("Front end"):
            raise OSError("register failed")
        blueprint = add(uri, name)
        state["blueprints"][uri] = blueprint
        return blueprint

    def activate(blueprint: MagicMock) -> None:
        assert sum(b.name.endswith(blueprint.name.removeprefix("Overview")) for b in state["blueprints"].values()) == 2
        if state["failure"] == "activate":
            raise OSError("activate failed")
        state["active"] = blueprint
        if state["failure"] == "response":
            raise OSError("response failed")

    def retire(*, segments_to_drop: list[str], layers_to_drop: list[str]) -> MagicMock:
        assert not layers_to_drop
        assert state["active"].id not in segments_to_drop
        if state["failure"] == "retire":
            raise OSError("retire failed")
        for blueprint_id in segments_to_drop:
            state["blueprints"].pop(blueprint_id)
        return MagicMock()

    dataset.blueprint_dataset.return_value = MagicMock(spec=DatasetEntry)
    dataset.blueprints.side_effect = lambda: list(state["blueprints"].values())
    def default() -> MagicMock:
        if state["failure"] == "verify":
            raise OSError("verify failed")
        return state["active"]

    dataset.default_blueprint.side_effect = default
    dataset.register_blueprint.side_effect = register
    dataset.set_default_blueprint.side_effect = activate
    dataset.blueprint_dataset.return_value.unregister.side_effect = retire
    return dataset, state


def _files(root: Path) -> dict[str, Path]:
    return {"Overview": root / "0.rbl", "Front end": root / "1.rbl"}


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
        assert state["active"].name.startswith("Overview")
    else:
        with pytest.raises(OSError, match=f"{failure} failed"):
            publish_layouts(*args, **kwargs)
        assert {"old-overview", "old-front"} <= state["blueprints"].keys()
        assert len(state["blueprints"]) == (2 if failure == "register" else 4)
    assert state["active"].id in state["blueprints"]
    for blueprint in state["blueprints"].values():
        blueprint.rename.assert_not_called()


def test_publishers_with_distinct_output_dirs_take_turns(tmp_path: Path) -> None:
    from slam_rs.apis.catalog_blueprints import publish_layouts

    dataset, state = _catalog()
    a_staged, allow_a_activation, b_started = Event(), Event(), Event()
    activate = dataset.set_default_blueprint.side_effect

    def pause_before_activation(blueprint: MagicMock) -> None:
        if "/a/" in blueprint.id:
            a_staged.set()
            assert allow_a_activation.wait(5)
        activate(blueprint)

    dataset.set_default_blueprint.side_effect = pause_before_activation

    def publish(version: str, started: Event | None = None) -> None:
        if started is not None:
            started.set()
        publish_layouts(dataset, _files(tmp_path / version), version, catalog="rerun+http://test:51235", lock_dir=tmp_path / "locks")

    with ThreadPoolExecutor(max_workers=2) as executor:
        a = executor.submit(publish, "a")
        try:
            assert a_staged.wait(5)
            b = executor.submit(publish, "b", b_started)
            assert b_started.wait(5)
            with pytest.raises(TimeoutError):
                b.result(timeout=0.1)
            assert all("/b/" not in blueprint_id for blueprint_id in state["blueprints"])
        finally:
            allow_a_activation.set()
        a.result(timeout=5)
        b.result(timeout=5)
    assert len(state["blueprints"]) == 2
    assert "/b/" in state["active"].id
    assert state["active"].id in state["blueprints"]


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
        for name, path in next_files.items():
            save_named_blueprint(rrb.Blueprint(rrb.Spatial3DView(name=name)), "robocap", path)
        publish_layouts(dataset, next_files, "next", catalog=server.url(), lock_dir=tmp_path / "locks")
        active = dataset.default_blueprint()
        assert active is not None and active.id != initial.id and active.name == "Overview · SLAM next"
        assert {blueprint.name for blueprint in dataset.blueprints()} == {"Overview · SLAM next", "Front end · SLAM next"}
