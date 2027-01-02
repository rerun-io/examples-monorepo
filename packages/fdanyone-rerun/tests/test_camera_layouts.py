"""The app's camera layouts and the recording that previews them, without a GPU."""

import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from rerun.chunk import RrdReader

from fdanyone_rerun.gradio_ui.camera_layouts import (
    LAYOUT_TIMELINE,
    PREVIEW_CAMERAS,
    hint_js,
    layout_cameras,
    preview_js,
    steps_js,
    write_preview,
)
from fdanyone_rerun.layouts import CAMERA_LAYOUTS
from fdanyone_rerun.person4d import PersonConfig

SIX, ORBIT, THREE_RINGS, FRONT_HALF = CAMERA_LAYOUTS


def _in_the_browser(script: str) -> list:
    """The value of the script's last expression, evaluated by node."""
    node: str | None = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    setup, _, last = script.rpartition("; ")
    return json.loads(subprocess.run([node, "-e", f"{setup}; console.log(JSON.stringify({last}))"], capture_output=True, text=True, check=True).stdout)


@pytest.mark.parametrize(
    ("name", "yaws", "pitches"),
    [
        (SIX, [0, 60, 120, 180, 240, 300], [15]),
        (ORBIT, [15 * index for index in range(24)], [15]),
        (THREE_RINGS, [22.5 * index for index in range(16)], [-10, 15, 35]),
        (FRONT_HALF, [-90 + 15 * index for index in range(12)], [0, 30]),
    ],
)
def test_a_layout_puts_its_cameras_where_its_name_says(name: str, yaws: list[float], pitches: list[int]) -> None:
    """From the cameras' positions around the person, who faces +Z: yaw 0 is in front, the pitch is the height."""
    cameras = layout_cameras(CAMERA_LAYOUTS[name].layout)
    seen: list[tuple[float, float]] = []
    for camera in cameras:
        x, y, z = camera.position
        seen.append((math.degrees(math.atan2(x, z)) % 360, math.degrees(math.atan2(y - 1.0, math.hypot(x, z)))))
    # Upstream counts the yaw the other way round from atan2(x, z); the set of places is what the layout means.
    wanted: list[tuple[float, float]] = [(-yaw % 360, pitch) for pitch in pitches for yaw in yaws]
    np.testing.assert_allclose(np.exp(1j * np.radians([yaw for yaw, _ in seen])), np.exp(1j * np.radians([yaw for yaw, _ in wanted])), atol=1e-9)
    np.testing.assert_allclose([pitch for _, pitch in seen], [pitch for _, pitch in wanted], atol=1e-9)


def test_the_preview_holds_every_layout_whole_at_its_own_step(tmp_path: Path) -> None:
    """One frustum per camera at the layout's step, in one entity: a step replaces the one before, so none is left over."""
    write_preview(tmp_path / "layouts.rrd")
    frustums: dict[int, int] = {}
    for chunk in RrdReader(tmp_path / "layouts.rrd").stream().to_chunks():
        if str(chunk.entity_path) != PREVIEW_CAMERAS:
            continue
        table = chunk.to_record_batch().to_pydict()
        strips = next(values for column, values in table.items() if column.endswith("LineStrips3D:strips"))
        frustums |= {step: len(row) for step, row in zip(table[LAYOUT_TIMELINE], strips, strict=True) if row is not None}
    assert frustums == {0: 6, 1: 24, 2: 48, 3: 24}


def test_a_pick_says_how_long_the_layout_takes() -> None:
    picks = _in_the_browser(f"const pick = {hint_js()}; {json.dumps([ORBIT, FRONT_HALF, THREE_RINGS])}.map(pick)")
    for pick, time in zip(picks, ("about 5 min with training", "about 5.5 min with training", "about 10 min with training"), strict=True):
        assert time in pick["info"]


def test_a_pick_moves_the_preview_and_leaves_a_run_alone() -> None:
    """Runs the browser's own function: the viewer's time command for the layout, and no command once a run shows."""
    before_run, after_run = _in_the_browser(f"const pick = {preview_js()}; [pick({json.dumps(THREE_RINGS)}, false), pick({json.dumps(ORBIT)}, true)]")
    command = before_run["_command"]
    assert (command["timeline"], command["kind"], command["time"], command["play"]) == (LAYOUT_TIMELINE, "sequence", "2", False)
    assert "_command" not in after_run


def test_a_pick_sets_the_steps_of_the_layout_unless_the_user_typed_them() -> None:
    picks = _in_the_browser(f"const pick = {steps_js(5_000)}; [...{json.dumps(list(CAMERA_LAYOUTS))}.map((name) => pick(name, false)), pick({json.dumps(THREE_RINGS)}, true)]")
    assert [pick.get("value") for pick in picks] == [5_000, 5_000, 20_000, 5_000, None]


def test_the_cli_trains_48_views_as_the_app_does_and_keeps_what_the_user_asked_for() -> None:
    from fdanyone_rerun.apis.run import layout_training

    default = PersonConfig()
    assert layout_training(default, CAMERA_LAYOUTS[THREE_RINGS].layout) == PersonConfig().with_steps(20_000)
    assert layout_training(default, CAMERA_LAYOUTS[THREE_RINGS].layout).train.horizon == 20_000
    for name in (SIX, ORBIT, FRONT_HALF):
        assert layout_training(default, CAMERA_LAYOUTS[name].layout) == default
    typed = PersonConfig().with_steps(3_000)
    assert layout_training(typed, CAMERA_LAYOUTS[THREE_RINGS].layout) == typed
