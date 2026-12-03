"""The canonical viewer's own defaults, which differ from stock Rerun's on purpose.

2D and 3D views without a background in their blueprint show the dark gradient, so a wrong render (an opaque black
surface, a missing image) stands out. Stock Rerun shows a solid colour there.
"""

from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Float64, UInt8

from canonical_viewer.pixels import capture, spawn_viewer

pytestmark = pytest.mark.golden


def corner_spread(pixels: UInt8[np.ndarray, "h w 3"]) -> int:
    """How much the four corners of a view differ in colour: 0 for a solid background, more for a gradient."""
    h, w = pixels.shape[:2]
    corners: Float64[np.ndarray, "4 3"] = np.array(
        [
            pixels[8:24, 8:24].mean(axis=(0, 1)),
            pixels[8:24, w - 24 : w - 8].mean(axis=(0, 1)),
            pixels[h - 24 : h - 8, 8:24].mean(axis=(0, 1)),
            pixels[h - 24 : h - 8, w - 24 : w - 8].mean(axis=(0, 1)),
        ],
        dtype=np.float64,
    )
    return int(round(float(np.abs(corners - corners.mean(axis=0)).max())))


def test_views_without_a_background_show_the_dark_gradient(canonical_viewer: Path, tmp_path: Path) -> None:
    """A 2D and a 3D view whose blueprints set no background: each shows a gradient (corners differ) that is dark
    (every corner darker than mid-grey). A solid background, stock's default, has identical corners."""
    path: Path = tmp_path / "defaults.rrd"
    views: list[rrb.View] = [rrb.Spatial3DView(origin="/world", name="3d"), rrb.Spatial2DView(origin="/image", name="2d")]
    rec: rr.RecordingStream = rr.RecordingStream("canonical-viewer-defaults", recording_id="defaults")
    rec.save(path)
    rec.send_blueprint(rrb.Blueprint(rrb.Horizontal(*views), collapse_panels=True))
    # Small content away from the corners, so each view has something to frame.
    rec.log("/world/points", rr.Points3D([[0.0, 0.0, 0.0]], radii=0.01), static=True)
    rec.log("/image", rr.Points2D([[50.0, 50.0]], radii=1.0), static=True)
    rec.flush()
    rec.disconnect()
    with spawn_viewer(canonical_viewer, tmp_path / "state") as viewer:
        viewer.open(str(path))
        shots: list[UInt8[np.ndarray, "h w 3"]] = [capture(viewer, view, tmp_path / f"{view.name}.png") for view in views]
    for view, shot in zip(views, shots, strict=True):
        spread: int = corner_spread(shot)
        assert spread >= 3, f"{view.name}: corners differ by {spread} (a solid background, not the gradient)"
        assert int(shot[8:24, 8:24].max()) < 128, f"{view.name}: the background is not dark"
