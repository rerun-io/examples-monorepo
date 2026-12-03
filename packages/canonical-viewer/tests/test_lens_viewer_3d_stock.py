"""rerun-canonical: what stock Rerun still draws for a lens camera in a 3D view.

A lens camera is drawn once in 3D: `LensFrustum` draws its frustum on the lens surface, so stock's straight frustum
steps aside, and stock's 2D shapes in its image (points, lines, ...) are not put on stock's flat pinhole plane, where
they would land off their true rays. A blueprint that picks a stock visualizer for the entity still gets it.

The scene: an equidistant lens (``kannala_brandt`` without distortion, f = 50 px) on a 200 x 200 sensor at the world
origin, looking along +z, with its image plane 1 m out. Each view looks from (0, 0, -4) along +z. The lens surface (the
unit sphere) stays within 17 degrees of the view's centre; stock's flat plane at z = 1 m reaches 21.8 degrees (its
corners are at x, y = +-2 m). So anything drawn more than 17 degrees from the centre is stock's flat drawing.
"""

from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Bool, Int64, UInt8
from lens_golden import lens_batches

from canonical_viewer.pixels import capture, spawn_viewer

pytestmark = pytest.mark.golden

SIZE = 200
CAMERA = "/world/cam"
MARKS = "/world/cam/marks"
SKELETON = "/world/skeleton"
SKELETON_POINTS: list[list[float]] = [[-0.6, 0.4, 2.0], [-0.2, 0.1, 2.0], [0.2, 0.3, 2.0], [0.5, -0.2, 2.0]]
"""A 3D line strip in front of the camera, inside the lens surface's 17 degrees."""


def outside_surface(shape: tuple[int, ...]) -> Bool[np.ndarray, "h w"]:
    """Screen pixels more than 17 degrees from the view's centre (the view is 55 degrees tall)."""
    h, w = shape[:2]
    focal_px: float = (h / 2) / np.tan(np.radians(55.0) / 2)
    rows: Int64[np.ndarray, "h 1"] = np.arange(h)[:, None]
    cols: Int64[np.ndarray, "1 w"] = np.arange(w)[None, :]
    return np.hypot(rows - (h - 1) / 2, cols - (w - 1) / 2) > focal_px * np.tan(np.radians(17.0))


def red(pixels: UInt8[np.ndarray, "h w 3"]) -> Bool[np.ndarray, "h w"]:
    return (pixels[..., 0] > 150) & (pixels[..., 1] < 80) & (pixels[..., 2] < 80)


def green(pixels: UInt8[np.ndarray, "h w 3"]) -> Bool[np.ndarray, "h w"]:
    return (pixels[..., 1] > 150) & (pixels[..., 0] < 80) & (pixels[..., 2] < 80)


def view3d(name: str, contents: list[str], overrides: dict[str, rrb.Visualizer] | None = None) -> rrb.Spatial3DView:
    return rrb.Spatial3DView(
        name=name,
        origin="/world",
        contents=contents,
        background=[0, 0, 0],
        line_grid=rrb.LineGrid3D(visible=False),
        eye_controls=rrb.EyeControls3D(position=[0.0, 0.0, -4.0], look_target=[0.0, 0.0, 1.0], eye_up=[0.0, -1.0, 0.0]),
        overrides=overrides or {},
    )


def capture_views(binary: Path, tmp_path: Path, name: str, views: list[rrb.Spatial3DView], lens: bool = True) -> list[UInt8[np.ndarray, "h w 3"]]:
    """Log the scene (with or without the lens components), open it, and capture each view."""
    scene: Path = tmp_path / f"{name}.rrd"
    rec: rr.RecordingStream = rr.RecordingStream("lens-3d-stock", recording_id=f"lens-3d-stock-{name}")
    rec.save(scene)
    rec.log(CAMERA, rr.Pinhole(focal_length=50.0, principal_point=[99.5, 99.5], width=SIZE, height=SIZE, image_plane_distance=1.0), static=True)
    if lens:
        rec.log(CAMERA, lens_batches("kannala_brandt", [0.0] * 4), static=True)
    rec.log(MARKS, rr.LineStrips2D([[[10.0, 10.0], [60.0, 10.0]]], colors=[255, 0, 0], radii=2.0), static=True)
    rec.log(SKELETON, rr.LineStrips3D([SKELETON_POINTS], colors=[0, 255, 0], radii=0.01), static=True)
    rec.send_blueprint(rrb.Blueprint(rrb.Grid(*views), collapse_panels=True))
    rec.flush()
    with spawn_viewer(binary, tmp_path / f"state-{name}") as viewer:
        viewer.open(str(scene))
        return [capture(viewer, v, tmp_path / f"{name}-{i}.png", blank_ok=True) for i, v in enumerate(views)]


def test_a_lens_camera_has_one_frustum_unless_the_blueprint_picks_stocks(canonical_viewer: Path, tmp_path: Path) -> None:
    """The view's own visualizers draw the frustum once, on the lens surface. A blueprint that picks ``Cameras`` alone gets
    stock's straight frustum, which reaches past the lens surface to the flat plane's corners."""
    default, stock = capture_views(
        canonical_viewer,
        tmp_path,
        "frustum",
        [view3d("default", [CAMERA]), view3d("stock frustum", [CAMERA], {CAMERA: rrb.Visualizer("Cameras")})],
    )
    lit_default: int = int(((default.max(axis=2) > 30) & outside_surface(default.shape)).sum())
    lit_stock: int = int(((stock.max(axis=2) > 30) & outside_surface(stock.shape)).sum())
    assert (default.max(axis=2) > 30).sum() >= 200, "the lens frustum is not drawn"
    assert lit_default <= 20, f"the default view also draws stock's straight frustum ({lit_default} px past the lens surface)"
    assert lit_stock >= 100, f"a blueprint that picks Cameras gets no stock frustum ({lit_stock} px past the lens surface)"


def test_a_lens_cameras_2d_shapes_stay_out_of_3d_unless_the_blueprint_picks_them(canonical_viewer: Path, tmp_path: Path) -> None:
    """A red 2D line from (10, 10) to (60, 10) in the lens camera's image. Stock would draw it on its flat plane at
    x from -1.79 to -0.79 m, but those pixels look along rays 63 to 107 degrees off the axis: up to 44 degrees off.
    With the view's own visualizers, no red may appear. A blueprint that picks ``Lines2D`` for it still gets it.
    Without the lens components (a plain pinhole), stock draws it as always: the negative control.

    The green 3D skeleton must draw pixel for pixel the same with and without the lens components."""
    views: list[rrb.Spatial3DView] = [
        view3d("default", [CAMERA, MARKS, SKELETON]),
        view3d("stock 2D line", [CAMERA, MARKS], {MARKS: rrb.Visualizer("Lines2D")}),
    ]
    with_lens: list[UInt8[np.ndarray, "h w 3"]] = capture_views(canonical_viewer, tmp_path, "shapes-lens", views)
    pinhole: list[UInt8[np.ndarray, "h w 3"]] = capture_views(canonical_viewer, tmp_path, "shapes-pinhole", views, lens=False)

    assert int(red(pinhole[0]).sum()) >= 50, "the negative control (no lens) must draw stock's 2D line in 3D"
    assert int(red(with_lens[0]).sum()) == 0, f"a lens camera's 2D line is drawn in 3D on stock's flat plane ({int(red(with_lens[0]).sum())} red px)"
    assert int(red(with_lens[1]).sum()) >= 50, "a blueprint that picks Lines2D for a lens camera's 2D line gets nothing"
    assert int(green(pinhole[0]).sum()) >= 200, "the 3D skeleton is not drawn"
    differ: int = int((green(with_lens[0]) != green(pinhole[0])).sum())
    assert differ <= 10, f"the 3D skeleton draws differently next to a lens camera ({differ} px differ)"
