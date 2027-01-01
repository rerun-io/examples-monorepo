"""Videos of a window from cameras that need not exist: the scene as it is, and its people over a cleaned room.

The room stands still, so ArtiFixer cleans it once per camera (``clean_up.clean_rooms``); the picture stays beside the room and
serves every window that uses this room. The people never go through the model. No picture of such a camera is read, and nothing is scored.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from jaxtyping import Float32, Int64, UInt8
from numpy import ndarray
from open4dgs.trigs_adapter import TrainedClip, camera_config
from posekit.apis.multiview_people import pick_cameras
from posekit.multiview_people.clip import ClipSource
from rerun import AnyValues
from simplecv.catalog_layers import atomic_recording
from simplecv.run_record import RunStart, start_run, write_run_record
from torch import Tensor

from studiorecon.clean_up import clean_rooms
from studiorecon.clip import HALF_PIXEL, ViewCamera, layer_file, log_frames, serve_clip
from studiorecon.contract import NOVEL_VIEWS_LAYER, PEOPLE_LAYER, ROOM_LAYER, checkpoint_file, window_layer
from studiorecon.scene import draw_frame, join_models


def novel_view_entity(camera: str, kind: str) -> str:
    """Where a camera (``rig_90/cam_00``) holds its ``cleaned`` or ``uncleaned`` video."""
    return f"/world/{camera}/pinhole/pred/studiorecon/novel_views/{kind}"


def build_novel_views(
    folder: Path, segment: str, window: int, frames: tuple[int, int], cameras: Sequence[ViewCamera], caption: str, room: Path | None = None
) -> None:
    """Write the layer ``novel_views_wNNN``: every frame of the window from every camera, cleaned and uncleaned. Needs the GPU.

    Args:
        folder: The scene folder, with its clip and the people of the window.
        segment: Its segment.
        window: Index of the window.
        frames: ``frame_index`` range of the window, the end excluded.
        cameras: What to draw, at the image size of the clip.
        caption: What the scene shows, for the clean-up.
        room: Checkpoint of a room that was built from other frames of the same cameras; None takes the folder's own. The cleaned
            pictures are read from and written to the scene folder that this checkpoint lies in.

    Raises:
        ValueError: If there is no camera to draw, or the people were trained on another number of frames.
    """
    if not cameras:
        raise ValueError("no camera to draw: name some in the scene's novel_views")
    room = checkpoint_file(folder, ROOM_LAYER, segment) if room is None else room
    run: RunStart = start_run({"window": window, "frames": frames, "room": room, "cameras": tuple(cameras), "caption": caption}, source=Path(__file__))
    device: torch.device = torch.device("cuda")
    people: TrainedClip = TrainedClip.load(checkpoint_file(folder, window_layer(PEOPLE_LAYER, window), segment), device)
    if people.num_frames != frames[1] - frames[0]:
        raise ValueError(f"{segment}: the people of window {window} have {people.num_frames} frames, the window {frames} has {frames[1] - frames[0]}")
    clean: dict[str, UInt8[Tensor, "h w 3"]] = clean_rooms(room, cameras, caption)
    models: tuple[TrainedClip, TrainedClip] = (join_models(TrainedClip.load(room, device), people), people)
    lenses: Float32[Tensor, "c 3 3"] = torch.from_numpy(np.stack([camera.lens + HALF_PIXEL for camera in cameras])).float()
    poses: Float32[Tensor, "c 4 4"] = torch.from_numpy(np.stack([camera.pose for camera in cameras])).float()
    raster = camera_config(poses, lenses, people.meta.sizes[:1] * len(cameras), device)
    frame_indices: Int64[ndarray, " t"] = np.arange(*frames, dtype=np.int64)
    with serve_clip(folder) as local:
        source: ClipSource = ClipSource.open(local.dataset, local.segment, pick_cameras(local.dataset, local.segment, ()))
        rows: Int64[ndarray, " t"] = np.searchsorted(np.asarray(source.clocks["frame_index"][0].times), frame_indices).astype(np.int64)
        times_ns: Int64[ndarray, " t"] = np.asarray(source.streams[0].t_ns, dtype=np.int64)[rows]
    layer: str = window_layer(NOVEL_VIEWS_LAYER, window)
    with atomic_recording(layer_file(folder, layer, segment), application_id="studiorecon", recording_id=segment, send_properties=False) as recording:
        for c, camera in enumerate(cameras):
            room_rgb: Float32[Tensor, "h w 3"] = clean[camera.name].to(device).float() / 255.0
            drawn: UInt8[Tensor, "t kinds h w 3"] = torch.stack(
                [(draw_frame(models, raster, c, frame, room_rgb) * 255.0).round().to(torch.uint8).cpu() for frame in range(len(frame_indices))]
            )
            for slot, kind in enumerate(("uncleaned", "cleaned")):
                log_frames(recording, drawn[:, slot], people.fps, novel_view_entity(camera.name, kind), times_ns, frame_indices)
            # Not as a Pinhole: in a layer of the source recording it would replace the camera's own calibration.
            recording.log(novel_view_entity(camera.name, "camera"), AnyValues(image_from_camera=camera.lens.ravel(), world_T_cam=camera.pose.ravel()), static=True)
        write_run_record(recording, run.finish(layer, segment))
