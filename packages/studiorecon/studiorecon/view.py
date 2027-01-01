"""A scene folder as one recording with its layout: what a person opens."""

from pathlib import Path

import numpy as np
import rerun.blueprint as rrb
from dataforge.blueprints import CAMERA_GRID_COLUMNS, RIG_COLUMN_SHARES
from jaxtyping import Float64
from numpy import ndarray
from open4dgs.catalog_clip import FRAME_TIMELINE
from posekit.apis.multiview_people import pick_cameras
from posekit.multiview_people import layer
from posekit.multiview_people.clip import ClipSource
from posekit.multiview_people.rays import FAN_RAYS, RayFan, meeting_point
from rerun.blueprint.components import AbsoluteTimeRange
from rerun.chunk import RrdReader
from simplecv.catalog_layers import atomic_recording, segment_properties
from simplecv.rerun_eye_controls import eye_controls_from_pose

from studiorecon.clip import serve_clip
from studiorecon.contract import GENERATED_ROOM_LAYER, PRED_ROOT, REFINED_ROOM_LAYER, splats_entity


def scene_blueprint(cameras: dict[str, Float64[ndarray, "4 4"]], fps: float, window: int, frames: tuple[int, int]) -> rrb.Blueprint:
    """The 3D scene from the first camera beside the input videos with the people's masks; it plays ``frames`` in a loop.

    The 3D view shows the splats and the joints, not the start clouds of the training, which would hang in front of the
    splats. A layer that does not exist yet leaves its place empty. The splats need ``rerun-canonical``: a stock viewer shows one
    still pose of them.

    Args:
        cameras: Name (``rig_01/cam_00``) and ``world_T_cam`` of every input camera.
        fps: Frame rate of the clip.
        window: Index of the window whose splats to show.
        frames: ``frame_index`` range to play, the end excluded.
    """
    first: Float64[ndarray, "4 4"] = next(iter(cameras.values()))
    # Where the cameras look; a metre ahead when they look in parallel.
    target: Float64[ndarray, "3"] | None = meeting_point([RayFan(pose[:3, 3], np.tile(pose[:3, 2], (FAN_RAYS, 1))) for pose in cameras.values()])
    x, y, z = (first[:3, 3] + first[:3, 2] if target is None else target).tolist()
    eye: rrb.EyeControls3D = eye_controls_from_pose(tuple(first[:3, 3].tolist()), (x, y, z), tuple((-first[:3, 1]).tolist()))
    scene = rrb.Spatial3DView(
        name="Scene",
        origin="/world",
        # Of a camera only the frustum: its pictures would hang in front of the splats.
        contents=[splats_entity(window), f"{PRED_ROOT}/people/**", *(f"/world/{name}/pinhole" for name in cameras)],
        line_grid=False,  # the floor is not at zero
        eye_controls=eye,
    )
    videos: list[rrb.Spatial2DView] = [
        rrb.Spatial2DView(name=name, origin=f"/world/{name}/pinhole", contents=["$origin/video", layer.segmentation_entity(name)]) for name in cameras
    ]
    return rrb.Blueprint(
        rrb.Horizontal(scene, rrb.Grid(*videos, grid_columns=CAMERA_GRID_COLUMNS), column_shares=RIG_COLUMN_SHARES),
        rrb.TimePanel(
            timeline=FRAME_TIMELINE, fps=fps, loop_mode="selection", time_selection=AbsoluteTimeRange(frames[0], frames[1] - 1), state="collapsed"
        ),
        collapse_panels=True,
    )


def write_view(folder: Path, window: int, frames: tuple[int, int]) -> Path:
    """Merge the clip and the layers of a scene folder into ``<folder>/<segment>.rrd`` with the layout; returns the file. The
    generated and the cleaned views stay out: the layout does not show them, and they are most of the bytes."""
    with serve_clip(folder) as local:
        source: ClipSource = ClipSource.open(local.dataset, local.segment, pick_cameras(local.dataset, local.segment, ()))
        capture: dict[str, list[object]] = segment_properties(local.dataset, local.segment, "capture")
    cameras: dict[str, Float64[ndarray, "4 4"]] = {
        camera.name: np.asarray(calibration.pinhole.extrinsics.world_T_cam, dtype=np.float64)
        for camera, calibration in zip(source.cameras, source.calibrations, strict=True)
    }
    path: Path = folder / f"{local.segment}.rrd"
    layout: rrb.Blueprint = scene_blueprint(cameras, float(np.asarray(capture["fps"])[0]), window, frames)
    with atomic_recording(
        path, application_id="studiorecon", recording_id=local.segment, default_blueprint=layout, send_properties=False, optimize=True
    ) as recording:
        for part in sorted(folder.glob(f"*/{local.segment}.rrd")):
            if part.parent.name not in (GENERATED_ROOM_LAYER, REFINED_ROOM_LAYER):
                recording.send_chunks(RrdReader(part).stream())
    return path
