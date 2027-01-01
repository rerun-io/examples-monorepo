"""The synthetic scene as a scene folder: its clip, and its ids as the ``people_masks`` layer that posekit writes."""

from pathlib import Path

import numpy as np
from synthetic_scene import SyntheticScene

SEGMENT: str = "synthetic"


def write_scene_folder(folder: Path, scene: SyntheticScene, doubtful: tuple[int, ...] = (), bystanders: dict[int, np.ndarray] | None = None) -> None:
    """Clip and masks of ``scene``; the people in ``doubtful`` carry posekit's doubtful mark and are in half of the frames.

    ``bystanders`` are people whom a test painted into the ids, with their 3D tracks.
    """
    from dataforge.logging_toolkit import frame_index_column, time_column
    from posekit.multiview_people import layer
    from simplecv.catalog_layers import atomic_recording
    from simplecv.run_record import start_run, write_run_record
    from simplecv.segmentation_media import encode_segmentation_png

    from studiorecon.clip import CameraFrames, write_clip
    from studiorecon.contract import CLIP_LAYER, layer_file

    clip = scene.clip
    frames = clip.frame_indices.numpy()
    times = np.round(np.arange(len(frames)) * 1e9 / clip.fps).astype(np.int64)
    write_clip(layer_file(folder, CLIP_LAYER, SEGMENT), CameraFrames(clip=clip, segment=SEGMENT, times_ns=times))
    indexes = [time_column(times), frame_index_column(frames)]
    records = {
        person: layer.PersonRecord(person=person, frames=len(frames) // (2 if person in doubtful else 1), cameras=clip.camera_names, confidence=0.9, doubtful=person in doubtful)
        for person in (*scene.people.people, *(bystanders or {}))
    }
    tracks = {person: scene.joints.xyz[person].mean(axis=1) for person in scene.people.people} | (bystanders or {})
    with atomic_recording(layer_file(folder, layer.LAYER, SEGMENT), application_id="synthetic", recording_id=SEGMENT, send_properties=False) as recording:
        layer.log_people(recording, clip.camera_names, records)
        layer.log_records(recording, records)
        layer.log_unsure(recording, np.zeros(len(frames), dtype=np.int64), indexes)
        write_run_record(recording, start_run("synthetic", source=Path(__file__)).finish(layer.LAYER, SEGMENT))
        for person, track in tracks.items():
            layer.log_positions(recording, person, track, indexes)
        for camera, ids in zip(clip.camera_names, scene.people.ids, strict=True):
            layer.log_id_images(recording, camera, [encode_segmentation_png(image) for image in ids.numpy()], indexes)


def write_benchmark(
    root: Path,
    *,
    cameras: tuple[int, ...] = (0, 1),
    held_out: tuple[int, ...] = (2,),
    authors_camera: int | None = None,
    window: str = "[0, 8]",
    frames: str = "[0, 8]",
    max_side: int = 192, seed: int = 0,
) -> Path:
    """A benchmark file with the one scene ``take``, the rigs of ``source.rrd`` that go in and that are held out; the authors' camera sees half of the width and height."""
    inputs, held = ([f"rig_{rig:02d}/cam_00" for rig in rigs] for rigs in (cameras, held_out))
    authors: str = "" if authors_camera is None else f'authors_camera = {{ name = "rig_{authors_camera:02d}/cam_00", field_of_view = [0.5, 0.5] }}\n'
    file = root / "benchmark.toml"
    file.write_text(
        f'seed = {seed}\n[[scene]]\nname = "take"\nrrd = "source.rrd"\ncameras = {inputs}\nheld_out = {held}\nframes = {frames}\nwindow = {window}\nmax_side = {max_side}\n{authors}'
    )
    return file
