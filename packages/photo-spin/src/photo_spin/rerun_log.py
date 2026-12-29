"""What a run shows in Rerun: only the parts that are switched on, each as soon as it is ready."""

from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import UInt8
from numpy import ndarray
from simplecv.catalog_layers import atomic_recording
from simplecv.rerun_log_utils import log_video

from photo_spin.h3 import FPS
from photo_spin.scene import Scene
from photo_spin.steps import StepName

TIMELINE: str = "video_time"


def blueprint(shown: list[StepName]) -> rrb.Blueprint:
    """The views of the parts in ``shown``; the photo while there is no part yet. With 3D, the flat views stand in a grid beside it."""
    flat: dict[StepName, rrb.View] = {
        "cut_out": rrb.Spatial2DView(origin="reference", name="Cut-out"),
        "video": rrb.Spatial2DView(origin="video", name="Turntable"),
        "masks": rrb.Spatial2DView(origin="cut_out", name="Without background"),
    }
    views: list[rrb.View] = [flat[name] for name in shown if name in flat]
    layout: rrb.Container = rrb.Horizontal(*(views or [rrb.Spatial2DView(origin="photo", name="Photo")]))
    if "scene" in shown:
        eye: rrb.EyeControls3D = rrb.EyeControls3D(position=(1.0, -0.9, -1.5), look_target=(0.0, 0.0, 0.0), eye_up=(0.0, -1.0, 0.0))
        beside: list[rrb.View] = [*views, rrb.Spatial2DView(origin="depth", name="Depth")]
        scene: rrb.View = rrb.Spatial3DView(origin="scene", name="3D", line_grid=False, eye_controls=eye)
        layout = rrb.Horizontal(rrb.Grid(*beside, grid_columns=min(2, len(beside))), scene, column_shares=[1, 1] if len(beside) > 1 else [1, 3])
    return rrb.Blueprint(layout, rrb.TimePanel(state="collapsed", timeline=TIMELINE, loop_mode="all"), collapse_panels=True)


def log_photo(photo: UInt8[ndarray, "h w 3"]) -> None:
    """Show the photo as soon as the run starts."""
    rr.send_blueprint(blueprint([]))
    rr.log("photo", rr.Image(photo).compress(jpeg_quality=90), static=True)


def log_reference(reference: UInt8[ndarray, "h w 3"], shown: list[StepName]) -> None:
    """Show the person on grey, which is what H3 sees."""
    rr.log("reference", rr.Image(np.ascontiguousarray(reference)).compress(jpeg_quality=90), static=True)
    rr.send_blueprint(blueprint(shown))


def log_video_part(video: Path, entity: str, shown: list[StepName]) -> None:
    """Show a finished video: the turntable or the one without its background."""
    log_video(video, Path(entity), TIMELINE)
    rr.send_blueprint(blueprint(shown))


def _log_scene_data(scene: Scene) -> None:
    """The cameras around the person, each with its frame, the points, the depth, and in orange the camera of the current frame."""
    rr.log("scene", rr.ViewCoordinates.RDF, static=True)
    rr.log("scene/points", rr.Points3D(scene.points, colors=scene.colours, radii=0.001), static=True)
    height, width = scene.depth.shape[1:]
    near, far = np.percentile(scene.depth[scene.depth > 0], [1, 99])
    for index, pose, k_matrix, picture, depth in zip(scene.frames, scene.world_T_cam, scene.k_matrices, scene.pictures, scene.depth, strict=True):
        distance: float = 0.16 * float(k_matrix[0, 0]) / max(height, width)  # the longer side of each picture is 0.16
        camera: rr.Pinhole = rr.Pinhole(
            image_from_camera=k_matrix, resolution=(width, height), image_plane_distance=distance, color=(110, 110, 110), line_width=-0.7
        )  # a negative width is in points
        image: rr.EncodedImage | rr.Image = rr.Image(picture).compress(jpeg_quality=80)
        entity: str = f"scene/cameras/{index:04d}"
        rr.log(entity, rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3]), camera, rr.TransformAxes3D(0.0), image, static=True)
        rr.set_time(TIMELINE, duration=index / FPS)
        rr.log("scene/now", rr.Points3D(pose[None, :3, 3], colors=(255, 140, 0), radii=0.02))
        rr.log("depth", rr.DepthImage(depth, meter=1.0, depth_range=(near, far)))
    rr.reset_time()


def log_scene(scene: Scene, shown: list[StepName]) -> None:
    """Show the 3D part."""
    _log_scene_data(scene)
    rr.send_blueprint(blueprint(shown))


def save_scene(scene: Scene, path: Path) -> Path:
    """Write the 3D part to its own recording, for download."""
    with atomic_recording(path, application_id="photo-spin-3d", recording_id=path.stem, default_blueprint=blueprint(["scene"]), optimize=True):
        _log_scene_data(scene)
    return path
