"""The app's camera layouts, and the recording that shows in 3D where each one puts its cameras before anything runs.

The preview is one small recording that the viewer loads with the page. Each layout is one step of
:data:`LAYOUT_TIMELINE`, so a pick only moves the viewer's time cursor (:func:`preview_js`): it runs in the browser and
needs no request to the server, and a step replaces the cameras of the one before.
"""

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from gradio_rerun.commands import set_time
from jaxtyping import Float64
from numpy import ndarray

from fdanyone.config import FRAMING, INFERENCE
from fdanyone.geometry.cameras import Camera, camera_grid, reference_intrinsics
from fdanyone_rerun.core import ViewLayout
from fdanyone_rerun.rerun_log import camera_color


@dataclass(frozen=True, slots=True)
class CameraLayout:
    """One choice of the app's layout dropdown."""

    layout: ViewLayout
    """The run's camera rig."""
    time: str = ""
    """What is known of a run's time (the example clip, RTX 5090)."""
    trains: bool = False
    """The app trains the 4D person on these views. Off where a measured run's training ran out of GPU memory."""

    @property
    def hint(self) -> str:
        """What the app says under the dropdown when this layout is picked."""
        said: list[str] = ["The viewer shows where the new cameras stand."]
        if self.time:
            said.append(f"Time: {self.time}.")
        if not self.trains:
            said.append(VIEWS_ONLY)
        return " ".join(said)


VIEWS_ONLY: str = "Views only: training does not fit yet."
"""Said of the layouts the app does not train on."""


TIME_OF_24: str = "about 8 min with training, about 5 min views only, for the example clip on an RTX 5090"
"""Measured on both 24-view layouts with the app's settings (481 s and 475 s; the views alone 305 s)."""

CAMERA_LAYOUTS: dict[str, CameraLayout] = {
    "6 views, full circle": CameraLayout(ViewLayout(views_per_layer=6), trains=True),
    "24 views, full circle": CameraLayout(ViewLayout(views_per_layer=24), time=TIME_OF_24, trains=True),
    "48 views, full circle at three heights": CameraLayout(
        ViewLayout(views_per_layer=16, layer_pitches=(-10, 15, 35)), time="about 9 to 11 min for the example clip on an RTX 5090"
    ),
    "24 views, front half at two heights": CameraLayout(
        ViewLayout(views_per_layer=12, layer_pitches=(0, 30), start_yaw=-90, yaw_span=180), time=TIME_OF_24, trains=True
    ),
}
"""Upstream's four example layouts by name (https://github.com/robbyant-research/4DAnyone#inference); the first is the app's default."""
DEFAULT_LAYOUT: str = next(iter(CAMERA_LAYOUTS))

LAYOUT_TIMELINE: str = "layout"
"""The preview's one timeline: step k shows the k-th of :data:`CAMERA_LAYOUTS`."""
PREVIEW_CAMERAS: str = "/layout/cameras"
PREVIEW_RINGS: str = "/layout/rings"
PREVIEW_INPUT: str = "/layout/input"
PREVIEW_CENTRE: str = "/layout/centre"
FRUSTUM_DEPTH: float = 0.28
"""Metres from a camera to the far end of its frustum."""
INPUT_DISTANCE: float = 1.45
"""The input camera's distance from the centre, in ring radii: outside the ring, so it hides no generated camera."""


def layout_cameras(layout: ViewLayout, radius: float = FRAMING.reference_radius) -> tuple[Camera, ...]:
    """The cameras a run makes for ``layout`` (upstream's own :func:`camera_grid`), around a person at the origin who
    faces +Z. A run fits the ring's radius and height to the person in the clip; here they are upstream's reference values."""
    return camera_grid(
        center=np.array([0.0, FRAMING.reference_target_height, 0.0]),
        front_direction=np.array([0.0, 0.0, -1.0]),
        K=reference_intrinsics(INFERENCE.height, INFERENCE.width),
        image_height=INFERENCE.height,
        image_width=INFERENCE.width,
        radius=radius,
        views_per_layer=layout.views_per_layer,
        layer_pitches=layout.layer_pitches,
        start_yaw=layout.start_yaw,
        yaw_span=layout.yaw_span,
    )


def frustum(camera: Camera, depth: float = FRUSTUM_DEPTH) -> Float64[ndarray, "10 3"]:
    """One line strip that draws the camera's frustum: each corner ray from the centre, and the image's four sides."""
    K: Float64[ndarray, "3 3"] = np.asarray(camera.K, dtype=np.float64)
    world_T_cam: Float64[ndarray, "4 4"] = np.asarray(camera.camera_to_world, dtype=np.float64)
    width, height = float(camera.image_width), float(camera.image_height)
    corners_px: Float64[ndarray, "4 3"] = np.array([[0.0, 0.0, 1.0], [width, 0.0, 1.0], [width, height, 1.0], [0.0, height, 1.0]])
    corners: Float64[ndarray, "4 3"] = (np.linalg.inv(K) @ corners_px.T).T * depth @ world_T_cam[:3, :3].T + world_T_cam[:3, 3]
    a, b, c, d = corners
    eye: Float64[ndarray, " 3"] = world_T_cam[:3, 3]
    return np.stack([a, b, c, d, a, eye, b, c, eye, d])


def _rings(cameras: Sequence[Camera], layout: ViewLayout) -> list[Float64[ndarray, "n 3"]]:
    """The arc each ring's cameras stand on, over the layout's whole yaw span."""
    arcs: list[Float64[ndarray, "n 3"]] = []
    for first in cameras[:: layout.views_per_layer]:
        x, y, z = first.position
        radius: float = math.hypot(x, z)
        last: float = layout.yaw_span * (1.0 if layout.yaw_span == 360 else 1.0 - 1.0 / layout.views_per_layer)
        angles: Float64[ndarray, " n"] = math.atan2(z, x) + np.radians(np.linspace(0.0, last, 97))
        arcs.append(np.stack([radius * np.cos(angles), np.full_like(angles, y), radius * np.sin(angles)], axis=1))
    return arcs


def preview_blueprint() -> rrb.Blueprint:
    """The 3D view alone: no pane for a view that does not exist yet. One eye for all layouts, so a pick moves only cameras."""
    # It looks below the rings: on an iPad the page cuts off the viewer's lower part, so they belong in the upper one.
    return rrb.Blueprint(
        rrb.Spatial3DView(
            origin="/layout",
            name="Camera positions",
            eye_controls=rrb.EyeControls3D(position=(3.2, 5.4, 8.6), look_target=(0.0, -0.6, 1.2), eye_up=(0.0, 1.0, 0.0)),
        ),
        rrb.TimePanel(timeline=LAYOUT_TIMELINE, state="collapsed"),
        collapse_panels=True,
    )


def write_preview(path: Path) -> None:
    """Write the preview recording: every layout's cameras at its step, and the input camera."""
    recording: rr.RecordingStream = rr.RecordingStream("fdanyone-layouts", recording_id="layouts")
    recording.save(path, default_blueprint=preview_blueprint())
    recording.log("/layout", rr.ViewCoordinates.RIGHT_HAND_Y_UP, static=True)
    height: float = FRAMING.reference_target_height
    recording.log(PREVIEW_CENTRE, rr.Points3D([[0.0, height, 0.0]], radii=0.05, colors=[(200, 200, 200)], labels=["person"]), static=True)
    source: Camera = layout_cameras(ViewLayout(layer_pitches=(0,)), radius=INPUT_DISTANCE * FRAMING.reference_radius)[0]
    recording.log(
        PREVIEW_INPUT,
        rr.LineStrips3D([frustum(source, 2.0 * FRUSTUM_DEPTH)], radii=0.02, colors=[(255, 255, 255)], labels=["your video"], show_labels=True),
        static=True,
    )
    for step, choice in enumerate(CAMERA_LAYOUTS.values()):
        cameras: tuple[Camera, ...] = layout_cameras(choice.layout)
        recording.set_time(LAYOUT_TIMELINE, sequence=step)
        recording.log(PREVIEW_CAMERAS, rr.LineStrips3D([frustum(camera) for camera in cameras], radii=0.012, colors=[camera_color(camera.yaw_degrees) for camera in cameras]))
        recording.log(PREVIEW_RINGS, rr.LineStrips3D(_rings(cameras, choice.layout), radii=0.004, colors=[(110, 110, 110)]))
    recording.flush()
    recording.disconnect()


def settings_js() -> str:
    """The browser's function for a pick, ``layout name -> updates of the dropdown and the training checkbox``: the
    layout's hint, and the training on where the app trains, off and locked elsewhere."""
    updates: dict[str, list[dict[str, object]]] = {
        name: [
            {"__type__": "update", "info": choice.hint},
            {"__type__": "update", "value": choice.trains, "interactive": choice.trains, "info": None if choice.trains else VIEWS_ONLY},
        ]
        for name, choice in CAMERA_LAYOUTS.items()
    }
    return f"(name) => ({json.dumps(updates)})[name]"


def preview_js() -> str:
    """The browser's function for a pick, ``(layout name, a run shows) -> update of the viewer``: it moves the preview's
    time cursor. The viewer applies a time command to the recording on screen, so there is none once a run shows."""
    commands: dict[str, object] = {name: set_time(LAYOUT_TIMELINE, sequence=step)["_command"] for step, name in enumerate(CAMERA_LAYOUTS)}
    # The viewer ignores a command id it has seen, so every pick gets a new one.
    return (
        "(name, runShows) => runShows ? {__type__: 'update'} : "
        f"{{__type__: 'update', _command: {{...({json.dumps(commands)})[name], id: crypto.randomUUID()}}}}"
    )
