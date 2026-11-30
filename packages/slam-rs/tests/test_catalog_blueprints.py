"""Check the named layouts at the catalog file boundary."""

import subprocess
from pathlib import Path

import pytest

pytest.importorskip("rerun", reason="requires the Rerun SDK")


def test_named_blueprints_leave_activation_to_the_catalog(tmp_path: Path) -> None:
    from slam_rs.catalog_blueprints import OVERVIEW, catalog_blueprints, save_named_blueprint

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
