"""The scene of a window: room and people as one animated splat clip."""

import dataclasses
import math
from pathlib import Path

import rerun as rr
import torch
from gsplat_rust_renderer.asog_decode import parse_asog
from gsplat_rust_renderer.sog3d import log_asog
from open4dgs.asog import AsogSettings, encode_asog
from open4dgs.fused_deform import DEFORM_KEYS
from open4dgs.splat_export import FrameSplats, splats_at
from open4dgs.trigs_adapter import TrainedClip
from simplecv.catalog_layers import atomic_recording
from simplecv.run_record import RunStart, start_run, write_run_record
from torch import Tensor

from studiorecon.clip import layer_file
from studiorecon.contract import (
    PEOPLE_LAYER,
    ROOM_LAYER,
    ROOM_SPLATS,
    SCENE_LAYER,
    checkpoint_file,
    people_splats_entity,
    splats_entity,
    window_layer,
)


def join_models(room: TrainedClip, people: TrainedClip) -> TrainedClip:
    """One model of the room's static rows and the people's rows, with the people's cameras, clock and device.

    What only the trainer reads (relocation flags, the cameras' learned exposure and time offsets) is left out.
    """
    device: torch.device = people.params["means"].device
    rows: tuple[int, int] = (len(room.params["means"]), len(people.params["means"]))
    params: dict[str, Tensor] = {name: torch.cat([room.params[name].to(device), people.params[name]]) for name in DEFORM_KEYS}
    # TRiGS holds a static row at the middle of the clip for the length of the clip; the room was trained on another clip.
    length_s: float = (people.num_frames - 1) / people.fps
    params["times"][: rows[0]] = 0.5 * length_s
    params["log_durations"][: rows[0]] = math.log(length_s)
    moving: Tensor = torch.zeros((rows[1], 1), device=device)
    params["is_static"] = torch.cat([torch.ones((rows[0], 1), device=device), people.params.get("is_static", moving)])
    sh_degree: int = max(room.sh_degree, people.sh_degree)
    if sh_degree > 0:
        params["shN"] = torch.zeros((sum(rows), (sh_degree + 1) ** 2 - 1, 3), device=device)
        for model, part in ((room, slice(None, rows[0])), (people, slice(rows[0], None))):
            if "shN" in model.params:
                params["shN"][part, : model.params["shN"].shape[1]] = model.params["shN"].to(device)
    return TrainedClip.from_params(params, dataclasses.replace(people.meta, sh_degree=sh_degree), device)


def build_scene(folder: Path, segment: str, window: int, frames: tuple[int, int], room: Path | None = None) -> None:
    """Write the scene layer of a window from the checkpoints of its room and people: both as one entity, and each alone. A full scene
    needs a GPU for the SH palette.

    Args:
        folder: The scene folder.
        segment: Its segment.
        window: Index of the window.
        frames: ``frame_index`` range of the window, the end excluded: the checkpoints count from 0.
        room: Checkpoint of a room that was built from other frames of the same cameras; None takes the folder's own.

    Raises:
        ValueError: If the people were trained on another number of frames.
    """
    settings = AsogSettings()
    room = checkpoint_file(folder, ROOM_LAYER, segment) if room is None else room
    run: RunStart = start_run({"window": window, "frames": frames, "room": room, "asog": settings}, source=Path(__file__))
    layer: str = window_layer(SCENE_LAYER, window)
    cpu: torch.device = torch.device("cpu")
    people: TrainedClip = TrainedClip.load(checkpoint_file(folder, window_layer(PEOPLE_LAYER, window), segment), cpu)
    if people.num_frames != frames[1] - frames[0]:
        raise ValueError(f"{segment}: the people of window {window} have {people.num_frames} frames, the window {frames} has {frames[1] - frames[0]}")
    background: TrainedClip = TrainedClip.load(room, cpu)
    scene: TrainedClip = join_models(background, people)
    data, stats = encode_asog(dict(scene.params), scene.fps, scene.num_frames, settings)
    people_data, _ = encode_asog(dict(people.params), people.fps, people.num_frames, settings)
    still: FrameSplats = splats_at(background, 0.0)  # an .asog clip cannot be without motion
    path: Path = layer_file(folder, layer, segment)
    with atomic_recording(path, application_id="studiorecon", recording_id=segment, send_properties=False) as recording:
        log_asog(splats_entity(window), parse_asog(data, f"{segment} {layer}"), frame_origin=float(frames[0]), recording=recording)
        log_asog(people_splats_entity(window), parse_asog(people_data, f"{segment} {layer} people"), frame_origin=float(frames[0]), recording=recording)
        recording.log(
            ROOM_SPLATS, rr.GaussianSplats3D(centers=still.centers, scales=still.scales, quaternions=still.quaternions, colors=still.colors), static=True
        )
        write_run_record(recording, run.finish(layer, segment))
    print(f"{layer}: {stats.count:,} Gaussians, {len(data) / 1e6:.1f} MB")
