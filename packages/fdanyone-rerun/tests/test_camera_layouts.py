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
    CAMERA_LAYOUTS,
    LAYOUT_TIMELINE,
    PREVIEW_CAMERAS,
    VIEWS_ONLY,
    layout_cameras,
    preview_js,
    settings_js,
    write_preview,
)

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


def test_up_to_24_views_train_and_a_pick_locks_the_checkbox_for_48() -> None:
    assert [name for name, choice in CAMERA_LAYOUTS.items() if choice.trains] == [SIX, ORBIT, FRONT_HALF]
    picks = _in_the_browser(f"const pick = {settings_js()}; {json.dumps([SIX, ORBIT, FRONT_HALF, THREE_RINGS])}.map(pick)")
    for _, checkbox in picks[:3]:
        assert (checkbox["value"], checkbox["interactive"], checkbox["info"]) == (True, True, None)
    for layout, _ in picks[1:3]:
        assert "about 8 min with training, about 5 min views only" in layout["info"]
    layout, checkbox = picks[3]
    assert (checkbox["value"], checkbox["interactive"], checkbox["info"]) == (False, False, VIEWS_ONLY)
    assert "about 9 to 11 min" in layout["info"] and "training does not fit yet" in layout["info"], "the note is in sight without opening the settings"


def test_a_pick_moves_the_preview_and_leaves_a_run_alone() -> None:
    """Runs the browser's own function: the viewer's time command for the layout, and no command once a run shows."""
    before_run, after_run = _in_the_browser(f"const pick = {preview_js()}; [pick({json.dumps(THREE_RINGS)}, false), pick({json.dumps(ORBIT)}, true)]")
    command = before_run["_command"]
    assert (command["timeline"], command["kind"], command["time"], command["play"]) == (LAYOUT_TIMELINE, "sequence", "2", False)
    assert "_command" not in after_run
