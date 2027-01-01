"""A few cameras of a recording to a 4D scene: run the stages of a scene folder in order, skip those that are done."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias, get_args

import numpy as np
import torch
from open4dgs.catalog_clip import MultiViewClip
from open4dgs.properties import rrd_cells
from open4dgs.trigs_adapter import CheckpointMeta, TrainedClip
from posekit.multiview_people.layer import LAYER as MASKS_LAYER
from rerun.chunk import RrdReader

from studiorecon.benchmark_file import read_scene
from studiorecon.clip import CLIP_LAYER, HALF_PIXEL, Scene, camera_positions, check_clip, layer_file, read_cameras, serve_clip, write_clip
from studiorecon.contract import (
    GENERATED_ROOM_LAYER,
    JOINTS_LAYER,
    PEOPLE_LAYER,
    REFINED_ROOM_LAYER,
    ROOM_LAYER,
    SCENE_LAYER,
    checkpoint_file,
    window_layer,
)
from studiorecon.masks import read_people, write_people_masks
from studiorecon.view import write_view

StageName: TypeAlias = Literal["clip", "masks", "joints", "views", "refine", "room", "people", "scene"]
"""The stages in the order in which they run."""
WINDOW: int = 0
"""A scene has one window of people so far."""


@dataclass
class Config:
    """Reconstruct one scene, or run a part of its stages."""

    scene: str
    """Name of the scene."""
    benchmark: Path
    """The scene file, e.g. ``benchmarks/public.toml``: recording, input cameras, frames, image size and seed."""
    data: Path
    """Folder that the file's recordings are relative to."""
    output_dir: Path
    """The scene folder is ``<output_dir>/<scene>``."""
    stages: tuple[StageName, ...] = get_args(StageName)
    """Stages to run. A process per stage frees the GPU between them. To repeat a stage and those after it, delete its layer."""
    generated_room: bool = True
    """Train the room on views from ViewNeXt too (the stage ``views``, which needs about 110 GB of RAM)."""
    refine_room: bool = True
    """Train the second half of the room on views of its first half that ArtiFixer cleaned too (the stage ``refine``); only with ``generated_room``."""
    room: Path | None = None
    """A finished room to use as it is, ``<scene folder>/room/<segment>.pt``, built from any frames of the same cameras: the stages
    ``views``, ``refine`` and ``room`` do not run. After a change to another room, delete the scene folder's ``scene_w000``."""


@dataclass(frozen=True, slots=True)
class Stage:
    """One stage of a scene folder."""

    name: StageName
    outputs: tuple[Path, ...]
    """The files that say that the stage is done."""
    run: Callable[[], None]
    given: tuple[Path, ...] = ()
    """Files from outside the scene folder that only this stage reads; they make no other stage old."""


def scene_stages(scene: Scene, seed: int, folder: Path, segment: str, generated_room: bool, given_room: Path | None = None, refine: bool = True) -> tuple[Stage, ...]:
    """The stages of a scene, without the views when ``generated_room`` is False, and without those of the room when there is a ``given_room``;
    ``refine`` cleans views of the half-trained room, which needs the generated ones.
    Each one loads its own module: the models of one are not needed by the others."""
    people_layer: str = window_layer(PEOPLE_LAYER, WINDOW)

    def clip() -> None:
        write_clip(layer_file(folder, CLIP_LAYER, segment), read_cameras(scene.rrd, scene.cameras, scene.frames, scene.max_side))

    def joints() -> None:
        from studiorecon.joints import write_joints

        write_joints(folder, segment)

    def views() -> None:
        from studiorecon.generated_room import build_generated_room

        build_generated_room(folder, segment, camera_positions(scene.rrd), scene.caption, seed)

    def refine_views() -> None:
        from studiorecon.room import RoomConfig, ViewsConfig, refine_room

        refine_room(folder, segment, RoomConfig(views=ViewsConfig()), seed, scene.caption)

    def room() -> None:
        from studiorecon.room import RoomConfig, ViewsConfig, build_room

        views_config: ViewsConfig = ViewsConfig() if refine else ViewsConfig(refine=None)
        build_room(folder, segment, RoomConfig(views=views_config if generated_room else None), seed)

    def people() -> None:
        from studiorecon.people import PeopleConfig, build_people

        build_people(folder, segment, WINDOW, scene.window, PeopleConfig(), seed)

    def join() -> None:
        from studiorecon.scene import build_scene

        build_scene(folder, segment, WINDOW, scene.window, given_room)

    room_stages: tuple[Stage, ...] = (
        *((Stage("views", (layer_file(folder, GENERATED_ROOM_LAYER, segment),), views),) if generated_room else ()),
        *(
            (Stage("refine", (layer_file(folder, REFINED_ROOM_LAYER, segment), checkpoint_file(folder, REFINED_ROOM_LAYER, segment)), refine_views),)
            if generated_room and refine
            else ()
        ),
        Stage("room", (layer_file(folder, ROOM_LAYER, segment), checkpoint_file(folder, ROOM_LAYER, segment)), room),
    )
    return (
        Stage("clip", (layer_file(folder, CLIP_LAYER, segment),), clip),
        Stage("masks", (layer_file(folder, MASKS_LAYER, segment),), lambda: write_people_masks(folder, segment, scene.people)),
        Stage("joints", (layer_file(folder, JOINTS_LAYER, segment),), joints),
        *(room_stages if given_room is None else ()),
        Stage("people", (layer_file(folder, people_layer, segment), checkpoint_file(folder, people_layer, segment)), people),
        Stage("scene", (layer_file(folder, window_layer(SCENE_LAYER, WINDOW), segment),), join, () if given_room is None else (given_room,)),
    )


def run_stages(stages: Sequence[Stage], wanted: Sequence[StageName]) -> list[StageName]:
    """Run the wanted stages that are not done, in the order of ``stages``; returns those that ran.

    A stage is done when all its outputs exist and none is older than an output of an earlier stage or one of its given files."""
    ran: list[StageName] = []
    newest: float = 0.0
    for stage in stages:
        written: list[float] = [path.stat().st_mtime for path in stage.outputs if path.exists()]
        done: bool = len(written) == len(stage.outputs) and min(written) >= max([newest, *(path.stat().st_mtime for path in stage.given)])
        if stage.name in wanted and done:
            print(f"{stage.name}: done before ({stage.outputs[0]})")
        elif stage.name in wanted:
            for path in stage.outputs:
                path.unlink(missing_ok=True)
            torch.cuda.empty_cache()  # what the stage before held: ViewNeXt is another process
            started: float = time.perf_counter()
            stage.run()
            print(f"{stage.name}: {time.perf_counter() - started:.0f} s")
            ran.append(stage.name)
            written = [path.stat().st_mtime for path in stage.outputs]
        newest = max([newest, *written])
    return ran


def check_folder(folder: Path, segment: str, scene: Scene, seed: int) -> None:
    """Refuse a scene folder that was made for another scene: a camera that is held out now may be in its clip or its models.

    Raises:
        ValueError: If the clip, the room or the people were made from other cameras, frames, another image size or another seed than
            the scene's, or if there are layers without a clip.
    """
    if not any(folder.glob(f"*/{segment}.*")):
        return
    cameras: MultiViewClip = read_cameras(scene.rrd, tuple(sorted(scene.cameras)), (scene.frames[0], scene.frames[0] + 1), scene.max_side).clip
    check_clip(folder, scene.cameras, scene.frames, cameras.sizes[0])
    for layer, frames in ((ROOM_LAYER, scene.frames), (window_layer(PEOPLE_LAYER, WINDOW), scene.window)):
        file, checkpoint = layer_file(folder, layer, segment), checkpoint_file(folder, layer, segment)
        if file.exists() and (held := rrd_cells(RrdReader(file), layer).get("frames")) != list(frames):
            raise ValueError(f"{file} was made from other frames, {held}, not {list(frames)}: delete the folder or use another one")
        if not checkpoint.exists():
            continue
        # Also a model without its layer: the scene stage reads only the models.
        meta: CheckpointMeta = TrainedClip.load(checkpoint, torch.device("cpu")).meta
        if meta.train.seed != seed:
            raise ValueError(f"{checkpoint} was trained with seed {meta.train.seed}, not {seed}: delete the folder or use another one")
        if not _trained_on(meta, cameras):
            raise ValueError(f"{checkpoint} was trained on other cameras than {sorted(scene.cameras)} at {cameras.sizes[0]}: delete the folder or use another one")


def check_given_room(room: Path, folder: Path, segment: str, scene: Scene) -> None:
    """Refuse a room from elsewhere that does not fit a scene; the frames and the seed it was made from are free.

    Raises:
        ValueError: If there is no such checkpoint, if it was trained on other cameras, lenses or image sizes than the scene's, or
            if the scene folder has a room of its own.
    """
    if room.suffix != ".pt" or not room.is_file():
        raise ValueError(f"{room} is not the checkpoint of a room: give <scene folder>/{ROOM_LAYER}/<segment>.pt, which the stage room writes")
    own: Path = checkpoint_file(folder, ROOM_LAYER, segment)
    if own.exists():
        raise ValueError(f"{folder} has a room of its own: delete {own.parent} or leave out --room")
    cameras: MultiViewClip = read_cameras(scene.rrd, tuple(sorted(scene.cameras)), (scene.frames[0], scene.frames[0] + 1), scene.max_side).clip
    if not _trained_on(TrainedClip.load(room, torch.device("cpu")).meta, cameras):
        raise ValueError(f"{room} was trained on other cameras than {sorted(scene.cameras)} at {cameras.sizes[0]}: a room serves only its own cameras")


def _trained_on(meta: CheckpointMeta, cameras: MultiViewClip) -> bool:
    """Whether a model saw exactly these cameras; it holds the rasterizer's intrinsics (``room.raster_clip``)."""
    return (
        meta.sizes == cameras.sizes
        and np.allclose(meta.world_T_cam, cameras.world_T_cam, atol=1e-3)
        and np.allclose(meta.K, cameras.K.numpy() + HALF_PIXEL, atol=1e-2)
    )


def main(config: Config) -> None:
    """Run the stages, say who is in the model and who is not, and write the recording to open.

    Raises:
        ValueError: If the folder was made for another scene (``check_folder``), or the given room was (``check_given_room``).
    """
    scene, seed = read_scene(config.benchmark, config.data, config.scene)
    folder: Path = config.output_dir / scene.name
    segment: str = RrdReader(scene.rrd).recordings()[0].recording_id
    check_folder(folder, segment, scene, seed)
    if config.room is not None:
        check_given_room(config.room, folder, segment, scene)
    run_stages(scene_stages(scene, seed, folder, segment, config.generated_room, config.room, config.refine_room), config.stages)
    if layer_file(folder, MASKS_LAYER, segment).exists():
        with serve_clip(folder, (MASKS_LAYER,)) as local:
            _, doubtful = read_people(local)
        for person, frames in sorted(doubtful.items()):
            print(f"person_{person:02d} is doubtful; seen in {frames} frames, not reconstructed")
    if layer_file(folder, window_layer(PEOPLE_LAYER, WINDOW), segment).exists():
        from studiorecon.people import read_people_layer

        people, left_out = read_people_layer(folder, segment, WINDOW)
        print(f"people in the model: {', '.join(map(str, people))}")
        for person, why in left_out.items():
            print(f"person_{person:02d} is not in the model: {why}")
    print(f"open with rerun-canonical: {write_view(folder, WINDOW, scene.window)}")
