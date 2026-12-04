"""A hover, then a click, in the headless viewer selects the entity under the pointer.

The proof of ``rerun-0.44.0-headless-render-every-step.patch``: without it the headless viewer draws only for
screenshots, GPU picking reads readback slots no draw wrote, and these clicks select nothing or another point.
"""

from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Bool, Int64, UInt8

from canonical_viewer.pixels import ViewerUi, capture, spawn_viewer

pytestmark = pytest.mark.integration

COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255),
    (255, 128, 0), (128, 0, 255), (0, 128, 255), (255, 0, 128), (128, 255, 0), (0, 255, 128),
)  # fmt: skip
"""One saturated colour per point, so each point's pixels can be found in a screenshot."""
NAMES: tuple[str, ...] = tuple(f"p{index:02d}" for index in range(len(COLORS)))
CLICK_ORDER: tuple[int, ...] = (5, 0, 11, 6, 1, 10, 3, 8, 2, 9, 4, 7)
"""Every point once, never twice in a row: a pick that returns the previous target fails."""


def write_points(path: Path) -> None:
    """Save 12 one-point ``Points2D`` entities on a 4 x 3 grid, each its own colour, in one 2D view."""
    recording: rr.RecordingStream = rr.RecordingStream("canonical-viewer-headless-picking", recording_id="headless-picking")
    recording.save(path)
    view: rrb.Spatial2DView = rrb.Spatial2DView(origin="/", name="points", visual_bounds=rrb.VisualBounds2D(x_range=[-60, 360], y_range=[-60, 260]))
    recording.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
    for index, (name, color) in enumerate(zip(NAMES, COLORS, strict=True)):
        recording.log(f"/{name}", rr.Points2D([[(index % 4) * 100.0, (index // 4) * 100.0]], radii=20.0, colors=[color]), static=True)
    recording.flush()
    recording.disconnect()


def centre_of(pixels: UInt8[np.ndarray, "h w 3"], color: tuple[int, int, int]) -> tuple[float, float]:
    """The mean position, in window points, of the pixels within a small distance of ``color``."""
    close: Bool[np.ndarray, "h w"] = np.abs(pixels.astype(np.int32) - np.array(color)).sum(axis=-1) < 10
    rows_cols: tuple[Int64[np.ndarray, "n"], Int64[np.ndarray, "n"]] = np.nonzero(close)
    ys: Int64[np.ndarray, "n"] = rows_cols[0]
    xs: Int64[np.ndarray, "n"] = rows_cols[1]
    assert xs.size > 200, f"the point coloured {color} is not on screen ({xs.size} pixels)"
    return float(xs.mean()), float(ys.mean())


def test_hover_then_click_selects_the_point_under_the_pointer(canonical_viewer: Path, tmp_path: Path) -> None:
    recording_path: Path = tmp_path / "headless-picking.rrd"
    write_points(recording_path)
    with spawn_viewer(canonical_viewer, tmp_path / "state") as viewer:
        viewer.open(str(recording_path))
        window: UInt8[np.ndarray, "h w 3"] = capture(viewer, None, tmp_path / "window.png")
        centres: list[tuple[float, float]] = [centre_of(window, color) for color in COLORS]
        with ViewerUi(canonical_viewer, viewer) as ui:
            for index in CLICK_ORDER:
                centre: tuple[float, float] = centres[index]
                selected: list[str] = ui.click(centre[0], centre[1], viewer, expect=f"/{NAMES[index]}")
                picked: list[str] = [name for name in NAMES if any(f"/{name}" in item for item in selected)]
                assert picked == [NAMES[index]], f"the click on {NAMES[index]} selected {selected}"
