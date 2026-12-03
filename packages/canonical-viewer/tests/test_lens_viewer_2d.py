"""Stock 3D archetypes in a lens camera's 2D view go through the lens (plan 6B, synthetic goldens).

Each lens is one camera at the world origin (its 3D frame is the world frame), logged as a stock ``Pinhole`` plus the
simplecv lens components, with a dark grey image (value 25) under it and five white ``Points2D`` control dots. Every
pass is one 2D view whose origin is the pinhole entity (``/world/cam``), bounds = the full image, and whose 3D content
is drawn by the stock visualizers only (explicit ``rrb.Visualizer`` overrides). One viewer per lens; each pass opens its
own small recording in it and takes one full-window screenshot. The control dots fit ``screen = s * image + o`` per axis
(2D content is never warped), so every drawn pixel can be read back in Rerun image coordinates.

Lenses (``LENSES``): KB4 195 degrees (TartanAir fisheye numbers), Fisheye62 (UmeTrack cam_02 numbers), double sphere
about 205 degrees, Mei V3 about 196 degrees, Brown-Conrady with all 14 terms, and KB4 with anisotropic K and
``camera_xyz = RUB`` (case 11).

The oracle and the harness (one pixel convention, solids, screen maps, masks) are in ``lens_golden.py``. Solids are
compared with an inverse-ray reference: each image pixel (4 x 4 subsamples) is unprojected through the oracle (Newton on
the forward map) and the ray is hit-tested against the analytic shape.

Set ``LENS_2D_EVIDENCE=<dir>`` to keep the scenes, screenshots and a JSON of every measurement under
``<dir>/<binary name>/``.
"""

import contextlib
import dataclasses
import json
import math
import os
from collections.abc import Iterator
from pathlib import Path
from typing import TypeAlias

import numpy as np
import pytest
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Bool, Float64, Int64, UInt8
from lens_golden import (
    RGB,
    Colour,
    FlatColour,
    Instance,
    Json,
    Lens,
    PassResult,
    Reference,
    ScreenMap,
    Silhouette,
    Solid,
    Target,
    axis_angle,
    calibrate,
    colour_mask,
    control_dots,
    curve_errors,
    deepest_pixel,
    direction,
    field_limit,
    flat_png,
    hover_label,
    hue_colour,
    hue_mask,
    image_pixels,
    inside,
    lens_batches,
    nearest,
    pixel_centres,
    reference,
    sample_segment,
    silhouette,
    xyzw_from_matrix,
)
from rerun.experimental import SelectedEntity, ViewerClient

from canonical_viewer.pixels import ViewerUi, capture, spawn_viewer

pytestmark = pytest.mark.golden

CAMERA = "/world/cam"
IMAGE = f"{CAMERA}/image"
CONTROL = f"{CAMERA}/control"
IMAGE_GREY = 25
CONTROL_FRACTIONS: Float64[np.ndarray, "5 2"] = np.array([(0.06, 0.06), (0.94, 0.06), (0.94, 0.94), (0.06, 0.94), (0.5, 0.04)])
VIEW_COORDINATES: dict[str, rr.components.ViewCoordinates] = {"RDF": rr.ViewCoordinates.RDF, "RUB": rr.ViewCoordinates.RUB}


KB4_F = 1000.0 / math.radians(195.0)
LENSES: dict[str, Lens] = {
    lens.name: lens
    for lens in [
        Lens(
            "kb4-195",
            "kannala_brandt",
            (0.0,) * 8,
            (1000, 1000),
            (KB4_F, KB4_F, 499.5, 499.5),
            points=((0, 0, 3), (25, 30, 3), (45, 120, 3), (70, 200, 3), (89, 300, 1), (91, 60, 1), (95, 160, 3)),
            outside=(110.0, 0.0),
            wide=69.0,
        ),
        Lens(
            "fisheye62",
            "kannala_brandt",
            (-0.0166551, 0.0859638, -0.0620953, 0.0152333, -0.00315647, 0.000653011, 0.00192903, -0.000241623),
            (636, 480),
            (238.429, 237.849, 317.186, 240.955),
            points=((0, 0, 2), (20, 30, 2), (35, 100, 2), (45, 200, 2), (55, 330, 2), (65, 0, 2), (65, 180, 2)),
            outside=(95.0, 0.0),
            wide=60.0,
        ),
        Lens(
            "double-sphere-205",
            "double_sphere",
            (-0.5, 0.6),
            (800, 800),
            (167.73, 167.73, 399.5, 399.5),
            points=((0, 0, 3), (25, 30, 3), (45, 120, 3), (70, 200, 3), (89, 300, 1), (91, 60, 1), (95, 160, 3)),
            outside=(110.0, 0.0),
            wide=69.0,
        ),
        Lens(
            "mei-196",
            "mei_v3",
            (0.9, math.radians(98.0), -0.02, 0.005, 0.0, 1e-4, -2e-4),
            (800, 800),
            (278.43, 278.43, 399.5, 399.5),
            points=((0, 0, 3), (25, 30, 3), (45, 120, 3), (70, 200, 3), (89, 300, 1), (91, 60, 1), (95, 160, 3)),
            outside=(100.0, 0.0),
            wide=69.0,
        ),
        Lens(
            "brown14",
            "brown_conrady",
            (-0.12, 0.03, 4e-4, -3e-4, -0.002, 0.05, 0.004, 0.0002, 1e-4, -5e-5, -1e-4, 6e-5, 0.002, -0.0015),
            (1280, 960),
            (420.0, 415.0, 645.2, 470.8),
            points=((0, 0, 3), (15, 30, 3), (30, 100, 3), (40, 200, 3), (50, 330, 3), (55, 0, 3), (55, 180, 3)),
            outside=(75.0, 0.0),
            wide=45.0,
        ),
        Lens(
            "kb4-aniso-rub",
            "kannala_brandt",
            (0.0,) * 4,
            (800, 600),
            (200.0, 160.0, 399.5, 299.5),
            points=((0, 0, 3), (25, 30, 3), (45, 120, 3), (70, 200, 3), (95, 0, 3), (95, 90, 3)),
            outside=(130.0, 0.0),
            wide=69.0,
            camera_xyz="RUB",
        ),
    ]
}
WIDE: list[str] = ["kb4-195", "fisheye62", "double-sphere-205", "mei-196", "brown14"]
NARROW: Lens = Lens("narrow-4deg", "kannala_brandt", (0.0,) * 4, (800, 800), (5000.0, 5000.0, 399.5, 399.5))
"""A long lens (f = 5000 px) with a logged field limit of ``NARROW_LIMIT_DEG``: its field edge (349 px from the centre)
lies inside its 800 x 800 image."""
NARROW_LIMIT_DEG = 4.0


# ------------------------------------------------------------------------------------------------------------- fixtures


def point_set(lens: Lens) -> tuple[Float64[np.ndarray, "n 3"], list[str]]:
    """The points pass: the lens's in-field points, one at 600 m (20 degrees), one outside the field (last)."""
    rows: list[Float64[np.ndarray, "3"]] = [direction(t, p) * r for t, p, r in lens.points]
    rows += [direction(20.0, 250.0) * 600.0, direction(*lens.outside) * 3.0]
    names: list[str] = [f"{t:g}deg@{p:g}" for t, p, _ in lens.points] + ["600m", "outside"]
    return np.array(rows), names


Segment: TypeAlias = tuple[Float64[np.ndarray, "3"], Float64[np.ndarray, "3"]]
BAR: Segment = (np.array([-1.6, 0.5, 1.0]), np.array([1.6, 0.5, 1.0]))
RECEDING: Segment = (np.array([0.12, -0.08, 0.1]), np.array([1.5, -1.0, 20.0]))
THROUGH: Segment = (np.array([-0.35, -0.3, 2.0]), np.array([-0.35, -0.3, -2.0]))
LINES: list[tuple[str, FlatColour, Segment]] = [("bar", "green", BAR), ("receding", "orange", RECEDING), ("through", "magenta", THROUGH)]
METRIC_LINE: Segment = (direction(3.65, 0.0) * 5.0, direction(4.33, 0.0) * 0.05)
"""From 5 m at 3.65 degrees (inside NARROW's field) to 0.05 m at 4.33 degrees (outside): one piece (0.68 degrees, under
NARROW's 0.72-degree cut), trimmed where it leaves the field. The oracle puts that edge point 0.096 m from the camera,
about twice the outside end's 0.05 m."""
METRIC_RADIUS_M = 1e-4
"""A positive radius: metres, so the drawn width is 2 * radius * f / range, from the range at each end."""
ARROWS: list[tuple[FlatColour, Float64[np.ndarray, "3"], Float64[np.ndarray, "3"]]] = [
    ("yellow", np.array([-0.5, -0.3, 1.0]), np.array([1.0, 0.0, 0.0])),
    ("cyan", np.array([-0.4, 0.45, 1.2]), np.array([0.9, -0.1, 0.3])),
]
ARROW_RADIUS = -2.5
"""UI points: a 5 px shaft; stock's head is 4 radii long and 2 radii wide on each side (10 px)."""


def box_solids(lens: Lens) -> list[Solid]:
    """Instance 0 at 30 degrees; instance 1 (the one picked) with a face at the lens's wide angle (69 degrees where the
    lens has it), turned 20 degrees; a wire box at 35 degrees."""
    return [
        Solid("/world/box_solid", "box", "green", direction(30.0, 135.0) * 1.5, np.eye(3), np.full(3, 0.12), instance=0),
        Solid("/world/box_solid", "box", "green", direction(lens.wide, 0.0) * 1.2, axis_angle((0.0, 1.0, 0.0), 20.0), np.full(3, 0.12), instance=1),
        Solid("/world/box_wire", "box", "orange", direction(35.0, 250.0) * 1.5, np.eye(3), np.full(3, 0.15)),
    ]


def box_corners(box: Solid) -> Float64[np.ndarray, "8 3"]:
    """An axis-aligned box's corners; corner i and j share an edge when i ^ j has one bit set."""
    signs: Float64[np.ndarray, "8 3"] = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    return signs * box.half + box.centre


def round_solids(lens: Lens) -> list[Solid]:
    """An ellipsoid and a long capsule (its axis spans about 74 degrees: its sides must bend)."""
    a: Float64[np.ndarray, "3"] = np.array([-0.6, 0.35, 0.8])
    b: Float64[np.ndarray, "3"] = np.array([0.6, 0.35, 0.8])
    if lens.model == "brown_conrady" or lens.name == "fisheye62":
        a, b = np.array([-0.55, 0.3, 1.0]), np.array([0.55, 0.3, 1.0])
    return [
        Solid(
            "/world/ellipsoid", "ellipsoid", "magenta", direction(30.0, 200.0) * 1.5, axis_angle((0.0, 0.0, 1.0), 30.0), np.array([0.15, 0.1, 0.08])
        ),
        Solid("/world/capsule", "capsule", "cyan", a, axis_angle((0.0, 1.0, 0.0), 90.0), radius=0.05, length=float(np.linalg.norm(b - a))),
    ]


BIG_TRIANGLE: Float64[np.ndarray, "1 3 3"] = np.array([[[-0.7, -0.6, 1.2], [0.8, -0.4, 2.4], [-0.1, 0.7, 1.0]]])
BEHIND_TRIANGLE: Float64[np.ndarray, "1 3 3"] = np.array([[[0.55, 0.25, 0.9], [0.9, 0.0, 1.2], [0.7, 0.3, -0.8]]])
OCCLUDER_DIR: tuple[float, float] = (25.0, 45.0)


def occluder() -> Solid:
    """A 0.8 m square at 2 m, square to the ray at 25 degrees."""
    centre: Float64[np.ndarray, "3"] = direction(*OCCLUDER_DIR) * 2.0
    n: Float64[np.ndarray, "3"] = centre / np.linalg.norm(centre)
    u: Float64[np.ndarray, "3"] = np.cross(n, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v: Float64[np.ndarray, "3"] = np.cross(n, u)
    c: list[Float64[np.ndarray, "3"]] = [centre + 0.4 * (sx * u + sy * v) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return Solid("/world/occluder", "triangles", "blue", triangles=np.array([[c[0], c[1], c[2]], [c[0], c[2], c[3]]]))


OCCLUSION_POINTS: Float64[np.ndarray, "2 3"] = np.array([direction(*OCCLUDER_DIR) * 1.2, direction(28.0, 40.0) * 3.0])
"""Instance 0 in front of the occluder (green), instance 1 behind it (red)."""
LABEL_TEXT = ["W0", "W1", "W2", "W3"]
"""One label per instance (a single label on a batch is drawn once, at the batch's centre)."""


def label_points(lens: Lens) -> tuple[Float64[np.ndarray, "4 3"], list[Colour]]:
    """Three labelled points (30 degrees, the wide angle, 95 degrees or the outside point) and the outside one last."""
    far: float = 95.0 if lens.wide >= 69.0 else lens.wide + 10.0
    p: Float64[np.ndarray, "4 3"] = np.array(
        [direction(30.0, 30.0) * 2.0, direction(lens.wide, 200.0) * 2.0, direction(far, 0.0) * 2.0, direction(*lens.outside) * 2.0]
    )
    return p, [RGB["red"], RGB["green"], RGB["cyan"], RGB["yellow"]]


def hover_theta(lens: Lens) -> float:
    """Far enough off the axis that the lens and pinhole markers (each with its text) cannot overlap (Brown: 205 px)."""
    return 80.0 if lens.wide >= 69.0 else 60.0


def control_uv(lens: Lens) -> Float64[np.ndarray, "5 2"]:
    """The control dots' image positions."""
    return CONTROL_FRACTIONS * np.array(lens.size, dtype=np.float64)


# ----------------------------------------------------------------------------------------------------------- recording


def log_pass(rec: rr.RecordingStream, lens: Lens, pass_name: str) -> dict[str, str]:
    """Log one pass's fixtures; return {entity: stock visualizer} for the view's overrides."""
    if pass_name == "points":
        p, _ = point_set(lens)
        colours: list[Colour] = [hue_colour(i, len(p)) for i in range(len(p))]
        rec.log("/world/points", rr.Points3D(lens.to_logged(p), colors=colours, radii=[-5.0]), static=True)
        return {"/world/points": "Points3D"}
    if pass_name == "lines":
        rec.log(
            "/world/lines",
            rr.LineStrips3D([np.array(seg) for _, _, seg in LINES], colors=[RGB[c] for _, c, _ in LINES], radii=[-1.0]),
            static=True,
        )
        return {"/world/lines": "Lines3D"}
    if pass_name == "metric_line":
        rec.log(CAMERA, field_limit(math.radians(NARROW_LIMIT_DEG)), static=True)
        rec.log("/world/metric_line", rr.LineStrips3D([np.array(METRIC_LINE)], colors=[RGB["green"]], radii=[METRIC_RADIUS_M]), static=True)
        return {"/world/metric_line": "Lines3D"}
    if pass_name == "boxes":
        boxes: list[Solid] = box_solids(lens)
        solid: list[Solid] = boxes[:2]
        wire: Solid = boxes[2]
        rec.log(
            "/world/box_solid",
            rr.Boxes3D(
                centers=[s.centre for s in solid],
                half_sizes=[s.half for s in solid],
                quaternions=[rr.Quaternion(xyzw=xyzw_from_matrix(s.rotation)) for s in solid],
                colors=[RGB["green"]],
                fill_mode="solid",
            ),
            static=True,
        )
        rec.log(
            "/world/box_wire",
            rr.Boxes3D(centers=[wire.centre], half_sizes=[wire.half], colors=[RGB["orange"]], radii=[-1.0], fill_mode="majorwireframe"),
            static=True,
        )
        return {"/world/box_solid": "Boxes3D", "/world/box_wire": "Boxes3D"}
    if pass_name == "round":
        ell, cap = round_solids(lens)
        rec.log(
            "/world/ellipsoid",
            rr.Ellipsoids3D(
                centers=[ell.centre],
                half_sizes=[ell.half],
                quaternions=[rr.Quaternion(xyzw=xyzw_from_matrix(ell.rotation))],
                colors=[RGB["magenta"]],
                fill_mode="solid",
            ),
            static=True,
        )
        rec.log(
            "/world/capsule",
            rr.Capsules3D(
                lengths=[cap.length],
                radii=[cap.radius],
                translations=[cap.centre],
                quaternions=[rr.Quaternion(xyzw=xyzw_from_matrix(cap.rotation))],
                colors=[RGB["cyan"]],
                fill_mode="solid",
            ),
            static=True,
        )
        return {"/world/ellipsoid": "Ellipsoids3D", "/world/capsule": "Capsules3D"}
    if pass_name == "arrows":
        rec.log(
            "/world/arrows",
            rr.Arrows3D(
                origins=[o for _, o, _ in ARROWS], vectors=[v for _, _, v in ARROWS], colors=[RGB[c] for c, _, _ in ARROWS], radii=[ARROW_RADIUS]
            ),
            static=True,
        )
        return {"/world/arrows": "Arrows3D"}
    if pass_name in ("mesh", "mesh_behind"):
        tri: Float64[np.ndarray, "1 3 3"] = BIG_TRIANGLE if pass_name == "mesh" else BEHIND_TRIANGLE
        entity: str = "/world/mesh_big" if pass_name == "mesh" else "/world/mesh_behind"
        colour: FlatColour = "magenta" if pass_name == "mesh" else "green"
        rec.log(entity, rr.Mesh3D(vertex_positions=tri[0], triangle_indices=[[0, 1, 2]], albedo_factor=[*RGB[colour], 255]), static=True)
        return {entity: "Mesh3D"}
    if pass_name == "occlusion":
        occ: Solid = occluder()
        rec.log(
            occ.entity,
            rr.Mesh3D(vertex_positions=occ.triangles.reshape(-1, 3), triangle_indices=[[0, 1, 2], [3, 4, 5]], albedo_factor=[*RGB["blue"], 255]),
            static=True,
        )
        rec.log("/world/occ_points", rr.Points3D(OCCLUSION_POINTS, colors=[RGB["green"], RGB["red"]], radii=[-6.0]), static=True)
        return {occ.entity: "Mesh3D", "/world/occ_points": "Points3D"}
    if pass_name == "labels3d":
        p, colours = label_points(lens)
        rec.log("/world/labelled", rr.Points3D(p, colors=colours, radii=[-1.0], labels=LABEL_TEXT, show_labels=True), static=True)
        return {"/world/labelled": "Points3D"}
    if pass_name == "labels2d":
        p, colours = label_points(lens)
        uv, valid = lens.project(p)
        keep: Bool[np.ndarray, " n"] = valid & inside(uv, lens.size, 0.0)
        rec.log(
            f"{CAMERA}/labelled2d",
            rr.Points2D(
                uv[keep],
                colors=[c for c, k in zip(colours, keep, strict=True) if k],
                radii=[-1.0],
                labels=[t for t, k in zip(LABEL_TEXT, keep, strict=True) if k],
                show_labels=True,
            ),
            static=True,
        )
        return {}
    if pass_name == "hover_dot":
        rec.log("/world/hover_point", rr.Points3D([direction(hover_theta(lens), 0.0) * 1.5], colors=[RGB["orange"]], radii=[-8.0]), static=True)
        # Only the 3D view shows the point: in the 2D view its hover outline would change pixels where the marker goes.
        return {}
    raise AssertionError(pass_name)


# --------------------------------------------------------------------------------------------------------- screen maps


def image_rect_map(shot: UInt8[np.ndarray, "h w 3"], lens: Lens) -> ScreenMap:
    """Screen map from the grey image's edges: each edge column/row's grey coverage (0 black, 1 full grey) gives the edge
    to a fraction of a pixel. The residual is reported as 0.5 (the edge method's accuracy, not a fit)."""
    q: Float64[np.ndarray, "h w 3"] = shot.astype(np.float64)
    grey: Bool[np.ndarray, "h w"] = (np.abs(q - IMAGE_GREY) <= 1.0).all(axis=2)
    grey[:40] = False
    grey[-25:] = False
    rows: Int64[np.ndarray, " r"] = np.nonzero(grey.sum(axis=1) > 0.5 * grey.sum(axis=1).max())[0]
    cols: Int64[np.ndarray, " c"] = np.nonzero(grey.sum(axis=0) > 0.5 * grey.sum(axis=0).max())[0]
    mid_r: int = int(rows[len(rows) // 2])
    mid_c: int = int(cols[len(cols) // 2])
    # Partial coverage of the pixel just outside each edge, against the black view background.
    cover: Float64[np.ndarray, "h w"] = np.clip(q.mean(axis=2) / IMAGE_GREY, 0.0, 1.0)
    x0: float = float(cols.min() - cover[mid_r, max(cols.min() - 1, 0)])
    x1: float = float(cols.max() + 1 + cover[mid_r, min(cols.max() + 1, shot.shape[1] - 1)])
    y0: float = float(rows.min() - cover[max(rows.min() - 1, 0), mid_c])
    y1: float = float(rows.max() + 1 + cover[min(rows.max() + 1, shot.shape[0] - 1), mid_c])
    return ScreenMap((x1 - x0) / lens.size[0], x0, (y1 - y0) / lens.size[1], y0, 0.5)


def screen_map(shot: UInt8[np.ndarray, "h w 3"], lens: Lens, x_range: tuple[int, int] | None = None) -> ScreenMap:
    """Fit the screen map on the control dots inside ``x_range``; under a RUB pinhole, where the Points2D dots do not
    show (stock 1311012 too), on the image rectangle instead."""
    dots: Float64[np.ndarray, "n 2"] = control_dots(shot, x_range)
    if len(dots) < 3 and lens.camera_xyz != "RDF":
        return image_rect_map(shot, lens)
    return calibrate(shot, dots, control_uv(lens), lens.size, lens.name, x_range)


# ------------------------------------------------------------------------------------------------------------- the runs


class Runs:
    """One viewer at a time, for the lens under test; each pass opens its own recording there and is run once.

    The tests are grouped by lens (``scope="module"`` on the ``lens`` parameter), so a lens's viewer is closed before the
    next lens's opens: one viewer holds GPU memory at a time, not one per lens.
    """

    def __init__(self, binary: Path, root: Path, stack: contextlib.ExitStack) -> None:
        self.binary: Path = binary
        self.root: Path = root
        self.stack: contextlib.ExitStack = stack
        self.current: tuple[str, ViewerClient, ViewerUi, contextlib.ExitStack] | None = None
        self.results: dict[tuple[str, str], PassResult] = {}
        self.report: dict[str, Json] = {"binary": str(binary), "calibration": {}}

    def viewer(self, lens: Lens) -> tuple[ViewerClient, ViewerUi]:
        if self.current is None or self.current[0] != lens.name:
            if self.current is not None:
                self.current[3].close()
            own: contextlib.ExitStack = self.stack.enter_context(contextlib.ExitStack())
            viewer: ViewerClient = own.enter_context(spawn_viewer(self.binary, self.root / f"state-{lens.name}"))
            ui: ViewerUi = own.enter_context(ViewerUi(self.binary, viewer))
            self.current = (lens.name, viewer, ui, own)
        return self.current[1], self.current[2]

    def scene(self, lens: Lens, pass_name: str) -> Path:
        path: Path = self.root / f"{lens.name}-{pass_name}.rrd"
        app: str = f"lens2d-{lens.name}-{pass_name}"
        rec: rr.RecordingStream = rr.RecordingStream(app, recording_id=app)
        rec.save(path)
        rec.log(
            CAMERA,
            rr.Pinhole(
                focal_length=[lens.k[0], lens.k[1]],
                principal_point=[lens.k[2], lens.k[3]],
                width=lens.size[0],
                height=lens.size[1],
                camera_xyz=VIEW_COORDINATES[lens.camera_xyz],
            ),
            static=True,
        )
        rec.log(CAMERA, lens_batches(lens.model, list(lens.coefficients)), static=True)
        rec.log(IMAGE, rr.EncodedImage(contents=flat_png(lens.size, IMAGE_GREY), media_type="image/png"), static=True)
        rec.log(CONTROL, rr.Points2D(control_uv(lens), colors=[[255, 255, 255]], radii=[-7.0]), static=True)
        overrides: dict[str, str] = log_pass(rec, lens, pass_name)
        contents: list[str] = [IMAGE, CONTROL, *overrides]
        if pass_name == "labels2d":
            contents.append(f"{CAMERA}/labelled2d")
        view2d: rrb.Spatial2DView = rrb.Spatial2DView(
            name=f"{lens.name}-{pass_name}",
            origin=CAMERA,
            contents=contents,
            background=[0, 0, 0],
            visual_bounds=rrb.VisualBounds2D(x_range=[0.0, float(lens.size[0])], y_range=[0.0, float(lens.size[1])]),
            overrides={entity: rrb.Visualizer(visualizer) for entity, visualizer in overrides.items()},
        )
        layout: rrb.Container | rrb.View = view2d
        if pass_name == "hover_dot":
            view3d: rrb.Spatial3DView = rrb.Spatial3DView(
                origin="/world",
                contents=["/world/hover_point", CAMERA],
                background=[0, 0, 0],
                line_grid=rrb.LineGrid3D(visible=False),
                eye_controls=rrb.EyeControls3D(position=[0.3, -1.2, -1.5], look_target=[0.6, 0.0, 0.6], eye_up=[0.0, -1.0, 0.0]),
                # The lens frustum replaces stock Cameras, so the 2D hover marker must come from LensFrustum's cameras.
                overrides={CAMERA: rrb.Visualizer("LensFrustum")},
            )
            layout = rrb.Horizontal(view3d, view2d)
        rec.send_blueprint(rrb.Blueprint(layout, collapse_panels=True))
        rec.flush()
        rec.disconnect()
        return path

    def run(self, lens: Lens, pass_name: str, targets: list[Target] | None = None) -> PassResult:
        key: tuple[str, str] = (lens.name, pass_name)
        if key in self.results:
            return self.results[key]
        viewer, ui = self.viewer(lens)
        scene: Path = self.scene(lens, pass_name)
        if viewer.get_state().recordings:
            viewer.close("all")
        viewer.open(str(scene))
        shot: UInt8[np.ndarray, "h w 3"] = capture(viewer, None, self.root / f"{lens.name}-{pass_name}.png")
        half: int = shot.shape[1] // 2
        result: PassResult = PassResult(shot, screen_map(shot, lens, (half, shot.shape[1]) if pass_name == "hover_dot" else None))
        if targets:
            away_y: float = float(shot.shape[0] - 60)
            result.away = ui.hover(20.0, away_y, self.root / f"{lens.name}-{pass_name}-away.png")
            for target in targets:
                x, y = (float(c) for c in result.screen.to_screen(target.uv[None])[0])
                result.hovers[target.label] = ui.hover(x, y, self.root / f"{lens.name}-{pass_name}-hover-{target.label}.png")
                ui.tool("ui_press_key", {"key": "Escape"})
                ui.click(x, y, viewer, expect=hover_label(target.entity, target.instance))
                result.clicks[target.label] = [(i.entity_path, i.instance) for i in viewer.get_selection().items if isinstance(i, SelectedEntity)]
                ui.hover(20.0, away_y, self.root / "unhover.png")
        self.results[key] = result
        calibration: Json = self.report["calibration"]
        assert isinstance(calibration, dict)
        calibration[f"{lens.name}-{pass_name}"] = {
            "scale": [round(result.screen.sx, 5), round(result.screen.sy, 5)],
            "control_residual_px": round(result.screen.residual_px, 3),
        }
        return result


@pytest.fixture(scope="module")
def runs(canonical_viewer: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Runs]:
    evidence: str | None = os.environ.get("LENS_2D_EVIDENCE")
    root: Path = Path(evidence) / canonical_viewer.name if evidence else tmp_path_factory.mktemp("lens2d")
    root.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        state: Runs = Runs(canonical_viewer, root, stack)
        yield state
        (root / "measurements.json").write_text(json.dumps(state.report, indent=1, default=str))


def report(runs: Runs, case: str, lens: Lens, value: Json) -> None:
    cases: Json = runs.report.setdefault(case, {})
    assert isinstance(cases, dict)
    cases[lens.name] = value


# ------------------------------------------------------------------------------------------------------------- targets


def point_targets(lens: Lens) -> list[Target]:
    p, _ = point_set(lens)
    uv: Float64[np.ndarray, "n 2"] = lens.project(p)[0]
    targets: list[Target] = [Target("point-1", uv[1], "/world/points", 1)]
    widest: int = int(np.argmax([t for t, _, _ in lens.points]))
    if widest != 1:
        targets.append(Target(f"point-{widest}", uv[widest], "/world/points", widest))
    # Where a stock pinhole would put the 45-degree-ish point (index 3): nothing of ours may be picked there.
    pin, ok = lens.pinhole(p[3:4])
    if ok[0] and inside(pin, lens.size, 20.0)[0] and nearest(pin, uv[:-1])[0] > 25.0:
        targets.append(Target("pinhole-position", pin[0], None, None))
    return targets


def line_targets(lens: Lens) -> list[Target]:
    a, b = RECEDING
    for t in (0.5, 0.3, 0.7):
        uv, ok = lens.project((a + t * (b - a))[None])
        if ok[0] and inside(uv, lens.size, 20.0)[0]:
            return [Target("receding-strip", uv[0], "/world/lines", 1)]
    return []


def solid_target(lens: Lens, label: str, solids: list[Solid], entity: str, instance: Instance) -> list[Target]:
    """The reference pixel deepest inside the silhouette, at least 15 px inside the image (none when there is none)."""
    uv: Float64[np.ndarray, "2"] | None = deepest_pixel(lens, reference(lens, solids), 15.0)
    return [] if uv is None else [Target(label, uv, entity, instance)]


def box_targets(lens: Lens) -> list[Target]:
    solids: list[Solid] = box_solids(lens)
    targets: list[Target] = solid_target(lens, "box-1", [solids[1]], "/world/box_solid", 1)
    targets += solid_target(lens, "box-0", [solids[0]], "/world/box_solid", 0)
    corners: Float64[np.ndarray, "8 3"] = box_corners(solids[2])
    edge: Float64[np.ndarray, "n 2"] = sample_segment(lens, corners[0], corners[4], 20.0)
    if len(edge):
        targets.append(Target("box-wire", edge[len(edge) // 2], "/world/box_wire", "single"))
    return targets


def round_targets(lens: Lens) -> list[Target]:
    ell, cap = round_solids(lens)
    return solid_target(lens, "ellipsoid", [ell], "/world/ellipsoid", "single") + solid_target(lens, "capsule", [cap], "/world/capsule", "single")


def arrow_targets(lens: Lens) -> list[Target]:
    targets: list[Target] = []
    for i in (1, 0):
        _, o, v = ARROWS[i]
        uv, ok = lens.project((o + 0.4 * v)[None])
        if ok[0] and inside(uv, lens.size, 20.0)[0]:
            targets.append(Target(f"arrow-{i}", uv[0], "/world/arrows", i))
    return targets


def mesh_targets(lens: Lens) -> list[Target]:
    return solid_target(lens, "mesh", [Solid("/world/mesh_big", "triangles", "magenta", triangles=BIG_TRIANGLE)], "/world/mesh_big", None)


def occlusion_targets(lens: Lens) -> list[Target]:
    return [Target("front-point", lens.project(OCCLUSION_POINTS[:1])[0][0], "/world/occ_points", 0)]


# --------------------------------------------------------------------------------------------------------------- tests


def lens_params(names: list[str]) -> list[pytest.ParameterSet]:
    return [pytest.param(LENSES[n], id=n) for n in names]


def drawn_centre(mask: Bool[np.ndarray, "h w"], screen: ScreenMap) -> Float64[np.ndarray, "2"]:
    """The centroid of a drawn blob, in image coordinates."""
    return screen.to_image(pixel_centres(mask).mean(axis=0)[None])[0]


@pytest.mark.parametrize("lens", lens_params([*WIDE, "kb4-aniso-rub"]), scope="module")
def test_1_points_land_on_the_lens_pixel_and_outside_points_draw_nothing(runs: Runs, lens: Lens) -> None:
    """Case 1 (and 11 for kb4-aniso-rub, 12 for the 600 m point): each point's centroid within 0.5 px of the oracle,
    including 89, 91 and 95 degrees on the wide lenses; the point outside the field draws no pixel anywhere."""
    result: PassResult = runs.run(lens, "points", point_targets(lens) if lens.name in WIDE else None)
    p, names = point_set(lens)
    uv, valid = lens.project(p)
    rows: dict[str, Json] = {}
    failures: list[str] = []
    for i, name in enumerate(names):
        mask: Bool[np.ndarray, "h w"] = colour_mask(result.shot, hue_colour(i, len(p)))
        count: int = int(mask.sum())
        row: dict[str, Json] = {"expected_px": uv[i].round(2).tolist() if valid[i] else None, "drawn_px_count": count}
        if name == "outside":
            if count:
                failures.append(f"outside point ({lens.outside[0]:g} deg): {count} px drawn")
        elif count < 10:
            failures.append(f"{name}: not drawn (expected at {uv[i].round(1).tolist()})")
        else:
            centre: Float64[np.ndarray, "2"] = drawn_centre(mask, result.screen)
            err: float = float(np.linalg.norm(centre - uv[i]))
            row.update(drawn_px=centre.round(3).tolist(), error_px=round(err, 3))
            # Under RUB the screen map comes from the image edges (about 0.5 px), not the control dots: 1 px there.
            if err > (0.5 if lens.camera_xyz == "RDF" else 1.0):
                failures.append(f"{name}: drawn at {centre.round(2).tolist()}, expected {uv[i].round(2).tolist()} ({err:.2f} px)")
        rows[name] = row
    report(runs, "1_points", lens, {"control_residual_px": result.screen.residual_px, "rows": rows})
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("lens", lens_params(WIDE), scope="module")
def test_2_line_strips_follow_the_lens_curve_and_stop_at_the_field(runs: Runs, lens: Lens) -> None:
    """Case 2: two-vertex segments (a straight bar, a line receding from 0.1 m to 20 m, a line from 2 m in front to 2 m
    behind the camera). Every oracle sample has a drawn pixel within 1 px and every drawn pixel lies within 2.5 px of the
    curve (1 px, plus the line's 1 px half-width, plus one anti-aliased edge pixel): no straight chord, no streak toward the centre."""
    result: PassResult = runs.run(lens, "lines", line_targets(lens))
    rows: dict[str, Json] = {}
    failures: list[str] = []
    for label, colour, (a, b) in LINES:
        curve: Float64[np.ndarray, "n 2"] = sample_segment(lens, a, b, -3.0)
        drawn: Float64[np.ndarray, "m 2"] = image_pixels(hue_mask(result.shot, colour), result.screen, lens.size)
        to_drawn, to_curve = curve_errors(drawn, curve, lens.size)
        row: dict[str, Json] = {
            "samples": len(curve),
            "drawn_px": len(drawn),
            "sample_to_drawn_max_px": round(to_drawn, 3),
            "drawn_to_curve_max_px": round(to_curve, 3),
        }
        if len(curve) == 0 and len(drawn):
            failures.append(f"{label}: {len(drawn)} px drawn, the oracle has no visible part")
        if len(curve) and (to_drawn > 1.0 or to_curve > 2.5):
            failures.append(f"{label}: sample-to-drawn {to_drawn:.2f} px, drawn-to-curve {to_curve:.2f} px")
        if label == "through" and len(drawn):
            closest: float = float(np.linalg.norm(drawn - lens.centre, axis=1).min())
            front_r: float = float(np.linalg.norm(lens.project(a[None])[0][0] - lens.centre))
            row.update(closest_to_centre_px=round(closest, 2), front_vertex_from_centre_px=round(front_r, 2))
            if closest < front_r - 1.5:
                failures.append(f"through: drawn {closest:.1f} px from the centre, its front vertex is at {front_r:.1f} px (a streak)")
        rows[label] = row
    report(runs, "2_lines", lens, rows)
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("lens", lens_params(WIDE), scope="module")
def test_3_boxes_wire_edges_and_solid_silhouettes_match_the_lens(runs: Runs, lens: Lens) -> None:
    """Case 3: the solid boxes' silhouettes (one with a face at the lens's wide angle) within 1 px of the inverse-ray
    reference; the wire box's 12 edges as for lines."""
    result: PassResult = runs.run(lens, "boxes", box_targets(lens))
    solids: list[Solid] = box_solids(lens)
    failures: list[str] = []
    ref: Reference | None = reference(lens, solids[:2])
    assert ref is not None and ref.mask.any(), f"{lens.name}: layout: no solid box in the image"
    row: Silhouette = silhouette(result.shot, result.screen, lens, ref, "green")
    if row.max_error_px > 1.0 or row.drawn_px < 0.5 * row.reference_px:
        failures.append(f"box_solid: silhouette off by up to {row.max_error_px} px ({row})")
    corners: Float64[np.ndarray, "8 3"] = box_corners(solids[2])
    edges: list[tuple[int, int]] = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
    curve: Float64[np.ndarray, "n 2"] = np.concatenate([sample_segment(lens, corners[i], corners[j], -3.0) for i, j in edges])
    drawn: Float64[np.ndarray, "m 2"] = image_pixels(hue_mask(result.shot, "orange"), result.screen, lens.size)
    to_drawn, to_curve = curve_errors(drawn, curve, lens.size)
    if to_drawn > 1.0 or to_curve > 2.5:
        failures.append(f"box_wire: edges sample-to-drawn {to_drawn:.2f} px, drawn-to-edge {to_curve:.2f} px")
    wire_row: dict[str, Json] = {"edge_samples": len(curve), "sample_to_drawn_max_px": round(to_drawn, 3), "drawn_to_edge_max_px": round(to_curve, 3)}
    report(runs, "3_boxes", lens, {"box_solid": dataclasses.asdict(row), "box_wire": wire_row})
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("lens", lens_params(WIDE), scope="module")
def test_4_ellipsoid_and_long_capsule_silhouettes_bend_with_the_lens(runs: Runs, lens: Lens) -> None:
    """Case 4: a solid ellipsoid and a long solid capsule (the capsule's sides are lens curves) within 1 px of the
    inverse-ray reference."""
    result: PassResult = runs.run(lens, "round", round_targets(lens))
    rows: dict[str, Json] = {}
    failures: list[str] = []
    for solid in round_solids(lens):
        ref: Reference | None = reference(lens, [solid])
        assert ref is not None and ref.mask.any(), f"{lens.name}: layout: {solid.entity} is not in the image"
        row: Silhouette = silhouette(result.shot, result.screen, lens, ref, solid.colour)
        rows[solid.entity] = dataclasses.asdict(row)
        if row.max_error_px > 1.0 or row.drawn_px < 0.5 * row.reference_px:
            failures.append(f"{solid.entity}: silhouette off by up to {row.max_error_px} px ({row})")
    report(runs, "4_round", lens, rows)
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("lens", lens_params(WIDE), scope="module")
def test_5_each_arrow_has_one_head_and_its_tip_on_the_lens_pixel(runs: Runs, lens: Lens) -> None:
    """Case 5: an arrow cut into pieces for the lens keeps exactly one head (one place along the shaft where the drawing
    is wider than the shaft), and its tip is within 1 px of the oracle's end point."""
    result: PassResult = runs.run(lens, "arrows", arrow_targets(lens))
    rows: dict[str, Json] = {}
    failures: list[str] = []
    for i, (colour, o, v) in enumerate(ARROWS):
        mask: Bool[np.ndarray, "h w"] = hue_mask(result.shot, colour)
        tip_uv, ok = lens.project((o + v)[None])
        assert ok[0] and inside(tip_uv, lens.size, 10.0)[0], f"{lens.name}: layout: arrow {i}'s tip is not in the image"
        # Heads: drawn pixels 3.5 to 12 window px from the shaft's lens curve (wider than the 2.5 px half-shaft), grouped
        # by where along the shaft they sit (both sides of one head share a place). One head = one group.
        t: Float64[np.ndarray, " k"] = np.linspace(0.0, 1.0, 4001)
        curve_uv, curve_ok = lens.project(o[None] + t[:, None] * v[None])
        curve: Float64[np.ndarray, "k 2"] = result.screen.to_screen(curve_uv[curve_ok])
        px: Float64[np.ndarray, "n 2"] = pixel_centres(mask)
        dist: Float64[np.ndarray, " n"] = nearest(px, curve)
        wide: Float64[np.ndarray, "m 2"] = px[(dist > 3.5) & (dist < 12.0)]
        place: Int64[np.ndarray, " m"] = np.sort(np.array([int(np.argmin(np.linalg.norm(curve - q, axis=1))) for q in wide], dtype=np.int64))
        groups: list[Int64[np.ndarray, " g"]] = np.split(place, np.nonzero(np.diff(place) > 40)[0] + 1) if len(place) else []
        heads: list[Int64[np.ndarray, " g"]] = [g for g in groups if len(g) >= 3]
        drawn: Float64[np.ndarray, "d 2"] = image_pixels(mask, result.screen, lens.size)
        # Tip: the drawn pixel farthest along the curve's end tangent, among those near the end.
        near_end: Float64[np.ndarray, "2"] = lens.project((o + 0.97 * v)[None])[0][0]
        tangent: Float64[np.ndarray, "2"] = (tip_uv[0] - near_end) / np.linalg.norm(tip_uv[0] - near_end)
        close: Float64[np.ndarray, "c 2"] = drawn[np.linalg.norm(drawn - tip_uv[0], axis=1) < 20.0]
        row: dict[str, Json] = {"heads": len(heads), "head_places": [int(g.mean()) for g in heads]}
        rows[f"arrow-{i}"] = row
        if len(close) == 0:
            failures.append(f"arrow {i}: nothing drawn near its tip {tip_uv[0].round(1).tolist()}")
            continue
        apex: Float64[np.ndarray, "2"] = close[int(np.argmax((close - tip_uv[0]) @ tangent))]
        tip_err: float = max(0.0, float(np.linalg.norm(apex - tip_uv[0])) - 0.5)
        row.update(tip_error_px=round(tip_err, 3), apex_px=apex.round(2).tolist(), expected_tip_px=tip_uv[0].round(2).tolist())
        if len(heads) != 1:
            failures.append(f"arrow {i}: {len(heads)} heads")
        if tip_err > 1.0:
            failures.append(f"arrow {i}: tip {tip_err:.2f} px from {tip_uv[0].round(1).tolist()}")
    report(runs, "5_arrows", lens, rows)
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("lens", lens_params(WIDE), scope="module")
@pytest.mark.xfail(strict=True, reason="large Mesh3D triangles are not refined in lens views: phase 2 (plan section 4)")
def test_6a_a_big_slanted_triangle_matches_the_lens(runs: Runs, lens: Lens) -> None:
    """Case 6, first half: a big slanted triangle within 1 px of the inverse-ray reference (its edges are lens curves)."""
    big: PassResult = runs.run(lens, "mesh", mesh_targets(lens))
    ref: Reference | None = reference(lens, [Solid("/world/mesh_big", "triangles", "magenta", triangles=BIG_TRIANGLE)])
    assert ref is not None
    row: Silhouette = silhouette(big.shot, big.screen, lens, ref, "magenta")
    report(runs, "6a_mesh_big", lens, dataclasses.asdict(row))
    assert row.max_error_px <= 1.0 and row.drawn_px >= 0.5 * row.reference_px, (
        f"{lens.name}: mesh_big silhouette off by up to {row.max_error_px} px ({row})"
    )


@pytest.mark.parametrize("lens", lens_params(WIDE), scope="module")
def test_6b_a_triangle_with_a_corner_behind_the_camera_draws_no_shard(runs: Runs, lens: Lens) -> None:
    """Case 6, second half: a triangle with one corner behind the camera draws nothing more than 1.5 px (one
    anti-aliased pixel) outside its true visible region (no shard; missing parts are allowed: a triangle with a corner
    outside the lens's domain may vanish whole)."""
    behind: PassResult = runs.run(lens, "mesh_behind")
    ref: Reference | None = reference(lens, [Solid("/world/mesh_behind", "triangles", "green", triangles=BEHIND_TRIANGLE)])
    drawn: Float64[np.ndarray, "n 2"] = image_pixels(hue_mask(behind.shot, "green"), behind.screen, lens.size)
    row: dict[str, Json] = {"reference_px": 0, "drawn_px": len(drawn)}
    spill: float = math.inf if len(drawn) else 0.0
    if ref is not None and ref.mask.any():
        covered: Float64[np.ndarray, "m 2"] = ref.centres(True)
        spill = float((nearest(drawn, covered) - 0.5).max()) if len(drawn) else 0.0
        reached: float = float((nearest(covered, drawn) < 1.0).mean()) if len(drawn) else 0.0
        row = {"reference_px": len(covered), "drawn_px": len(drawn), "spill_max_px": round(spill, 3), "covered_fraction": round(reached, 3)}
    report(runs, "6b_mesh_behind", lens, row)
    assert spill <= 1.5, f"{lens.name}: drawn up to {spill:.1f} px outside its visible region (a shard)"


@pytest.mark.parametrize("lens", lens_params(WIDE), scope="module")
def test_7_a_point_in_front_of_a_mesh_shows_and_wins_the_click_a_point_behind_is_hidden(runs: Runs, lens: Lens) -> None:
    """Case 7: real 3D depth. The front point (1.2 m, green) is seen over the 2 m square and a click on it selects it;
    the back point (3 m, red) is hidden by the square."""
    result: PassResult = runs.run(lens, "occlusion", occlusion_targets(lens))
    uv: Float64[np.ndarray, "2 2"] = lens.project(OCCLUSION_POINTS)[0]
    front: Float64[np.ndarray, "f 2"] = image_pixels(colour_mask(result.shot, RGB["green"]), result.screen, lens.size)
    back: Float64[np.ndarray, "b 2"] = image_pixels(colour_mask(result.shot, RGB["red"]), result.screen, lens.size)
    occluder_px: Float64[np.ndarray, "o 2"] = image_pixels(hue_mask(result.shot, "blue"), result.screen, lens.size)
    near_front: int = int((np.linalg.norm(front - uv[0], axis=1) <= 8).sum()) if len(front) else 0
    click: list[tuple[str, int | None]] = result.clicks.get("front-point", [])
    ours: list[tuple[str, int | None]] = [c for c in click if c[0].startswith("/world/")]
    report(
        runs, "7_occlusion", lens, {"front_px": near_front, "back_px": len(back), "occluder_px": len(occluder_px), "click": [list(c) for c in click]}
    )
    assert len(occluder_px) > 200, f"{lens.name}: the occluding square is not drawn"
    assert near_front >= 20, f"{lens.name}: the front point is not seen ({near_front} px at {uv[0].round(1).tolist()})"
    assert len(back) == 0, f"{lens.name}: the point behind the square shows {len(back)} px"
    assert ours == [("/world/occ_points", 0)], f"{lens.name}: clicking the front point selected {click}"


@pytest.mark.parametrize("lens", lens_params(WIDE), scope="module")
def test_8_2d_content_is_not_moved(runs: Runs, lens: Lens) -> None:
    """Case 8: the Points2D control dots fit one affine map (residual 0.3 px), and the image's edges sit where that map
    puts (0, 0) and (W, H), within 1 px: 2D content is drawn as stock draws it, under the 3D content."""
    result: PassResult = runs.run(lens, "points")
    grey: Bool[np.ndarray, "h w"] = (np.abs(result.shot.astype(np.int64) - IMAGE_GREY) <= 3).all(axis=2)
    grey[:40] = False
    grey[-25:] = False
    cols: Int64[np.ndarray, " c"] = np.nonzero(grey.sum(axis=0) > 0.5 * grey.sum(axis=0).max())[0]
    rows: Int64[np.ndarray, " r"] = np.nonzero(grey.sum(axis=1) > 0.5 * grey.sum(axis=1).max())[0]
    # The edges of the grey pixel run: the first pixel's left/top edge (its index), the last pixel's right/bottom (+1).
    drawn: Float64[np.ndarray, "2 2"] = np.array([[cols.min(), rows.min()], [cols.max() + 1, rows.max() + 1]], dtype=np.float64)
    want: Float64[np.ndarray, "2 2"] = result.screen.to_screen(np.array([[0.0, 0.0], [float(lens.size[0]), float(lens.size[1])]]))
    err: float = float(np.abs(drawn - want).max())
    report(runs, "8_2d", lens, {"control_residual_px": round(result.screen.residual_px, 3), "image_edge_error_px": round(err, 3)})
    assert result.screen.residual_px <= 0.3, f"{lens.name}: the control dots do not fit one affine map ({result.screen.residual_px:.2f} px)"
    assert err <= 1.0, f"{lens.name}: the image edges are {err:.2f} px from where the control dots put them"


def label_boxes(
    shot: UInt8[np.ndarray, "h w 3"], screen: ScreenMap, anchors: Float64[np.ndarray, "n 2"], colours: list[Colour]
) -> list[list[float] | None]:
    """Each label's text box (x0, y0, x1, y1, window px) in its colour, searched 3 to 40 px below its anchor."""
    out: list[list[float] | None] = []
    for anchor, colour in zip(screen.to_screen(anchors), colours, strict=True):
        mask: Bool[np.ndarray, "h w"] = colour_mask(shot, colour, tolerance=60)
        x: int = math.floor(anchor[0])
        y: int = math.floor(anchor[1])
        region: Bool[np.ndarray, "h w"] = np.zeros_like(mask)
        region[max(y + 3, 0) : y + 40, max(x - 60, 0) : x + 60] = True
        ys, xs = np.nonzero(mask & region)
        out.append([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] if len(xs) >= 5 else None)
    return out


@pytest.mark.parametrize("lens", lens_params(WIDE), scope="module")
def test_9_labels_of_3d_points_sit_at_the_lens_pixel(runs: Runs, lens: Lens) -> None:
    """Case 9: each Points3D label's text box matches, within 1 px, the box of the same label on a Points2D at the
    oracle pixel (the stock 2D label rule); the label of the point outside the field is not drawn."""
    l3: PassResult = runs.run(lens, "labels3d")
    l2: PassResult = runs.run(lens, "labels2d")
    p, colours = label_points(lens)
    uv, valid = lens.project(p)
    keep: Bool[np.ndarray, " n"] = valid & inside(uv, lens.size, 0.0)
    kept: list[Colour] = [c for c, k in zip(colours, keep, strict=True) if k]
    boxes3: list[list[float] | None] = label_boxes(l3.shot, l3.screen, uv[keep], kept)
    boxes2: list[list[float] | None] = label_boxes(l2.shot, l2.screen, uv[keep], kept)
    rows: dict[str, Json] = {}
    failures: list[str] = []
    for i, (b3, b2) in enumerate(zip(boxes3, boxes2, strict=True)):
        assert b2 is not None, f"{lens.name}: label {i}: the 2D reference label was not found"
        err: float | None = None if b3 is None else float(np.abs(np.array(b3) - np.array(b2)).max())
        rows[f"label-{i}"] = {"box_3d": b3, "box_2d": b2, "error_px": err}
        if err is None or err > 1.0:
            failures.append(f"label {i}: 3D label box {b3}, 2D reference {b2}")
    stray: int = int(colour_mask(l3.shot, colours[-1], tolerance=60).sum())
    rows["outside_label_px"] = stray
    if not keep[-1] and stray:
        failures.append(f"the outside point's label is drawn ({stray} px)")
    report(runs, "9_labels", lens, rows)
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


def outline_change(result: PassResult, label: str, uv: Float64[np.ndarray, "2"]) -> int:
    """Pixels the hover changed within 14 px of the target, leaving out the pointer and the tooltip's quadrant."""
    assert result.away is not None
    x, y = (math.floor(c) for c in result.screen.to_screen(uv[None])[0])
    on: Int64[np.ndarray, "29 29 3"] = result.hovers[label].astype(np.int64)[y - 14 : y + 15, x - 14 : x + 15]
    off: Int64[np.ndarray, "29 29 3"] = result.away.astype(np.int64)[y - 14 : y + 15, x - 14 : x + 15]
    changed: Bool[np.ndarray, "29 29"] = np.abs(on - off).sum(axis=2) > 40
    changed[11:18, 11:18] = False
    changed[20:, 20:] = False
    return int(changed.sum())


@pytest.mark.parametrize("lens", lens_params(WIDE), scope="module")
def test_10_hover_outlines_and_click_selects_entity_and_instance_for_every_archetype(runs: Runs, lens: Lens) -> None:
    """Case 10: hovering each archetype at its lens pixel outlines it, and a click selects the entity and instance
    (points, arrows, boxes and strips per instance, instance 1 included; Mesh3D the whole entity). A click where a stock
    pinhole would draw a point selects none of the fixtures."""
    plans: dict[str, list[Target]] = {
        "points": point_targets(lens),
        "lines": line_targets(lens),
        "boxes": box_targets(lens),
        "round": round_targets(lens),
        "arrows": arrow_targets(lens),
        "mesh": mesh_targets(lens),
    }
    rows: dict[str, Json] = {}
    failures: list[str] = []
    for pass_name, targets in plans.items():
        result: PassResult = runs.run(lens, pass_name, targets)
        for target in targets:
            got: list[tuple[str, int | None]] = result.clicks.get(target.label, [])
            ours: list[tuple[str, int | None]] = [(path, inst) for path, inst in got if path.startswith("/world/") and not path.startswith(CAMERA)]
            outline: int = outline_change(result, target.label, target.uv) if target.label in result.hovers else 0
            rows[f"{pass_name}/{target.label}"] = {"want": [target.entity, target.instance], "got": [list(g) for g in got], "outline_px": outline}
            if target.entity is None:
                if ours:
                    failures.append(f"{target.label}: the click at the stock pinhole position selected {ours}")
                continue
            if target.instance == "single":
                good: bool = ours in ([(target.entity, None)], [(target.entity, 0)])
            else:
                good = ours == [(target.entity, target.instance)]
            if not good:
                failures.append(f"{pass_name}/{target.label}: selected {got}, want {target.entity} instance {target.instance}")
            if outline <= 10:
                failures.append(f"{pass_name}/{target.label}: hovering changed {outline} px around it (no outline)")
    report(runs, "10_picking", lens, rows)
    assert rows, f"{lens.name}: nothing to click"
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("lens", lens_params(WIDE), scope="module")
def test_12_a_point_at_600_m_draws_over_the_image(runs: Runs, lens: Lens) -> None:
    """Case 12: the 600 m point (beyond the stock 2D view's 500 m image plane) is drawn over the image, at its pixel."""
    result: PassResult = runs.run(lens, "points")
    p, names = point_set(lens)
    i: int = names.index("600m")
    uv: Float64[np.ndarray, "1 2"] = lens.project(p[i : i + 1])[0]
    mask: Bool[np.ndarray, "h w"] = colour_mask(result.shot, hue_colour(i, len(p)))
    assert mask.sum() >= 10, f"{lens.name}: the 600 m point is not drawn"
    err: float = float(np.linalg.norm(drawn_centre(mask, result.screen) - uv[0]))
    report(runs, "12_600m", lens, {"error_px": round(err, 3)})
    assert err <= 0.5, f"{lens.name}: the 600 m point is {err:.2f} px from its lens pixel"


@pytest.mark.parametrize("lens", lens_params(WIDE), scope="module")
def test_13_hovering_a_point_in_3d_puts_the_2d_hover_marker_at_the_lens_pixel(runs: Runs, lens: Lens) -> None:
    """Case 13: stock draws, in a 2D camera view, a marker (a dot with a "Depth: ..." text under it) where a point hovered
    in a 3D view projects. With a lens the text must appear under the lens pixel, not under the pinhole pixel. The 3D
    view draws the camera with LensFrustum instead of stock Cameras, so the marker must also work with LensFrustum."""
    result: PassResult = runs.run(lens, "hover_dot")
    _, ui = runs.viewer(lens)
    shot: UInt8[np.ndarray, "h w 3"] = result.shot
    half: int = shot.shape[1] // 2
    mask: Bool[np.ndarray, "h w"] = colour_mask(shot, RGB["orange"])
    mask[:, half:] = False
    assert mask.sum() >= 5, f"{lens.name}: the point is not drawn in the 3D view"
    dot: Float64[np.ndarray, "2"] = pixel_centres(mask).mean(axis=0)
    away_y: float = float(shot.shape[0] - 60)
    away: Int64[np.ndarray, "h w 3"] = ui.hover(20.0, away_y, runs.root / f"{lens.name}-hover_dot-away.png").astype(np.int64)
    changed: Bool[np.ndarray, "h w"] = np.zeros(shot.shape[:2], dtype=bool)
    for attempt in range(4):  # the headless viewer's GPU pick lands a frame late: rest the pointer again until it hovers
        on: Int64[np.ndarray, "h w 3"] = ui.hover(float(dot[0]), float(dot[1]), runs.root / f"{lens.name}-hover_dot-on.png").astype(np.int64)
        changed = np.abs(on - away).sum(axis=2) > 40
        changed[:, : half + 5] = False
        if changed.sum() > 20 or attempt == 3:
            break
        ui.hover(20.0, away_y, runs.root / "unhover.png")
    p: Float64[np.ndarray, "1 3"] = direction(hover_theta(lens), 0.0)[None] * 1.5
    lens_uv: Float64[np.ndarray, "1 2"] = lens.project(p)[0]
    pin_uv, pin_ok = lens.pinhole(p)

    def text_change(uv: Float64[np.ndarray, "2"]) -> int:
        x, y = (math.floor(c) for c in result.screen.to_screen(uv[None])[0])
        if not (0 <= x < shot.shape[1] and 0 <= y < shot.shape[0]):
            return 0
        return int(changed[max(y + 9, 0) : y + 26, max(x - 25, 0) : x + 26].sum())

    at_lens: int = text_change(lens_uv[0])
    at_pin: int = text_change(pin_uv[0]) if pin_ok[0] and float(np.linalg.norm(pin_uv[0] - lens_uv[0])) > 40 else 0
    report(
        runs,
        "13_hover_dot",
        lens,
        {"lens_px": lens_uv[0].round(2).tolist(), "text_px_at_lens": at_lens, "text_px_at_pinhole": at_pin, "changed_px_in_2d": int(changed.sum())},
    )
    assert at_lens >= 15, f"{lens.name}: no hover marker under the lens pixel {lens_uv[0].round(1).tolist()} ({at_lens} px changed there)"
    assert at_pin == 0, f"{lens.name}: a hover marker appears under the stock pinhole pixel ({at_pin} px)"
