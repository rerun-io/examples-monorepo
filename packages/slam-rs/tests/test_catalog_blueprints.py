"""Check the named layouts at the catalog file boundary."""

import subprocess
from pathlib import Path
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
    assert "/world/rig_00/cam_02/pinhole/keypoints" not in dump


def test_layout_rollout_activates_the_complete_set_before_retiring_the_old_one(tmp_path: Path) -> None:
    from rerun.catalog import DatasetEntry, RegisteredBlueprint

    from slam_rs.apis.catalog_blueprints import publish_layouts

    dataset: MagicMock = MagicMock(spec=DatasetEntry)
    old: MagicMock = MagicMock(spec=RegisteredBlueprint, name="old")
    old.name, old.id = "Overview", "old-overview"
    overview: MagicMock = MagicMock(spec=RegisteredBlueprint)
    overview.id = "new-overview"
    frontend: MagicMock = MagicMock(spec=RegisteredBlueprint)
    frontend.id = "new-frontend"
    dataset.blueprints.return_value = [old]
    dataset.register_blueprint.side_effect = [overview, frontend]
    dataset.default_blueprint.return_value = overview
    publish_layouts(dataset, {"Overview": tmp_path / "0.rbl", "Front end": tmp_path / "1.rbl"}, "test")

    calls: list[str] = [call[0] for call in dataset.mock_calls]
    assert calls.count("register_blueprint") == 2
    assert calls.index("set_default_blueprint") > max(i for i, call in enumerate(calls) if call == "register_blueprint")
    assert calls.index("blueprint_dataset().unregister") > calls.index("default_blueprint")
    dataset.blueprint_dataset.return_value.unregister.assert_called_once_with(segments_to_drop=["old-overview"], layers_to_drop=[])
    overview.rename.assert_called_once_with("Overview")
    frontend.rename.assert_called_once_with("Front end")


def test_failed_layout_staging_keeps_the_previous_default(tmp_path: Path) -> None:
    from rerun.catalog import DatasetEntry, RegisteredBlueprint

    from slam_rs.apis.catalog_blueprints import publish_layouts

    dataset: MagicMock = MagicMock(spec=DatasetEntry)
    dataset.blueprint_dataset.return_value = MagicMock(spec=DatasetEntry)
    old: MagicMock = MagicMock(spec=RegisteredBlueprint)
    old.name, old.id = "Overview", "old-overview"
    pending: MagicMock = MagicMock(spec=RegisteredBlueprint)
    pending.id = "pending-overview"
    dataset.blueprints.return_value = [old]
    dataset.register_blueprint.side_effect = [pending, ValueError("unreadable blueprint")]
    with pytest.raises(ValueError, match="unreadable blueprint"):
        publish_layouts(dataset, {"Overview": tmp_path / "0.rbl", "Front end": tmp_path / "missing.rbl"}, "test")
    dataset.set_default_blueprint.assert_not_called()
    old.rename.assert_not_called()
    dataset.blueprint_dataset.return_value.unregister.assert_called_once_with(segments_to_drop=["pending-overview"], layers_to_drop=[])
