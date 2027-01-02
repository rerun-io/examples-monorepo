"""The stage ``bodies``: every person's SMPL-X body in every frame, from the input cameras alone.

mamma fits them (``packages/mamma``: surface landmarks on our masks, triangulation, a sliding window). It has an environment of its own, so
this module writes it a request (``posekit.body_fit``), runs its task ``mamma-fit-clip``, and takes the answer into the ``bodies`` layer."""

import dataclasses
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import rerun as rr
import torch
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from numpy import ndarray
from open4dgs.catalog_clip import FRAME_TIMELINE, MultiViewClip
from posekit.body_fit import BodyFits, BodyRequest, FitCamera, FittedPerson, read_fits, write_request
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation
from simplecv.catalog_layers import LocalSegment, atomic_recording
from simplecv.process_utils import child_environment
from simplecv.run_record import RunStart, start_run, write_run_record
from torch import Tensor

from studiorecon.body import Body, BoneMotion, bone_motion, move_points
from studiorecon.clip import NEAR_M, clip_frames, layer_rows, read_clip, serve_clip
from studiorecon.contract import BODIES_LAYER, PRED_ROOT, layer_file
from studiorecon.generated_room import pixi_manifest
from studiorecon.masks import MASKS_LAYER, ClipPeople, read_people_masks

MANIFEST_VARIABLE: str = "MAMMA_MANIFEST"
"""Environment variable with the path of a ``pixi.toml`` that has the environment ``mamma`` and its task ``mamma-fit-clip``."""
MEDIAN_FRAMES: int = 5
"""Smoothing as in StudioRecon's code: a median over this many frames takes out jumps, then a Gaussian of one frame."""
PER_FRAME: tuple[str, ...] = ("poses", "places", "present")
"""The fields of a ``Body`` that change over time."""


def body_entity(person: int) -> str:
    """The entity of a person's body: its shape once, its pose per frame."""
    return f"{PRED_ROOT}/bodies/person_{person}"


def build_bodies(folder: Path, segment: str) -> None:
    """Fit the people of a scene folder and write the ``bodies`` layer. Needs the clip, the people masks and the GPU.

    Raises:
        ValueError: If nobody could be fitted.
    """
    run: RunStart = start_run({"median_frames": MEDIAN_FRAMES}, source=Path(__file__))
    with serve_clip(folder, (MASKS_LAYER,)) as local:
        clip: MultiViewClip = read_clip(local, clip_frames(local))
        people: ClipPeople = read_people_masks(local, clip)
    with tempfile.TemporaryDirectory(dir=folder, prefix=f"{BODIES_LAYER}-") as exchange:  # holds a copy of the clip's pictures
        save_request(Path(exchange), clip, people)
        run_fitter(Path(exchange))
        fits: BodyFits = read_fits(Path(exchange))
    if not fits.people:
        raise ValueError(f"{segment}: nobody could be fitted")
    bodies: list[Body] = [smooth_body(body) for body in bodies_from_fits(fits, len(clip.frame_indices))]
    with atomic_recording(
        layer_file(folder, BODIES_LAYER, segment), application_id="studiorecon", recording_id=segment, send_properties=False
    ) as recording:
        log_bodies(recording, bodies, rr.TimeColumn(FRAME_TIMELINE, sequence=clip.frame_indices.numpy()))
        write_run_record(recording, run.finish(BODIES_LAYER, segment))


def save_request(exchange: Path, clip: MultiViewClip, people: ClipPeople) -> None:
    """The clip's pictures, cameras and masks as the fitter wants them, in an empty folder."""
    names: list[str] = [name.replace("/", "_") for name in clip.camera_names]
    numbers: list[int] = clip.frame_indices.tolist()
    jobs: list[tuple[Path, UInt8[ndarray, "h w *c"]]] = []
    for name, frames, ids in zip(names, clip.frames, people.ids, strict=True):
        for kind, pictures in (("frames", frames), ("masks", ids)):
            (exchange / kind / name).mkdir(parents=True)
            jobs += [(exchange / kind / name / f"{number:06d}.png", picture.cpu().numpy()) for number, picture in zip(numbers, pictures, strict=True)]

    def save(job: tuple[Path, UInt8[ndarray, "h w *c"]]) -> None:
        path, picture = job
        if not cv2.imwrite(str(path), picture if picture.ndim == 2 else cv2.cvtColor(picture, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
            raise OSError(f"{path} could not be written")

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(save, jobs))
    K: Float64[ndarray, "c 3 3"] = clip.K.double().numpy()
    world_T_cam: Float64[ndarray, "c 4 4"] = clip.world_T_cam.double().numpy()
    cameras: tuple[FitCamera, ...] = tuple(
        FitCamera(name=name, K=K[c], world_T_cam=world_T_cam[c], size_wh=clip.sizes[c]) for c, name in enumerate(names)
    )
    write_request(exchange, BodyRequest(cameras=cameras, frame_indices=clip.frame_indices.numpy().astype(np.int64), people=people.people))


def run_fitter(exchange: Path) -> None:
    """Have mamma answer a saved request; ``fits.json`` goes into the same folder.

    Raises:
        FileNotFoundError: If mamma's environment is not known (``pixi_manifest``).
        CalledProcessError: If the fit fails.
    """
    pixi: list[str] = ["pixi", "run", "--manifest-path", str(pixi_manifest(MANIFEST_VARIABLE, "mamma")), "-e", "mamma", "--frozen"]
    subprocess.run([*pixi, "mamma-fit-clip", str(exchange.resolve())], env=child_environment(os.environ), check=True)


def bodies_from_fits(fits: BodyFits, frames: int) -> list[Body]:
    """The fitted people on all frames of the request; a frame without a fit takes the nearest pose and is not ``present``."""
    every: Int64[ndarray, " frames"] = np.arange(frames)

    def body(person: FittedPerson) -> Body:
        nearest: Int64[ndarray, " frames"] = np.abs(every[:, None] - person.frames[None]).argmin(axis=1)
        return Body(
            person=person.person,
            rest_vertices=torch.from_numpy(person.rest_vertices),
            faces=torch.from_numpy(fits.faces),
            weights=torch.from_numpy(fits.weights),
            rest_joints=torch.from_numpy(person.rest_joints),
            parents=torch.from_numpy(fits.parents),
            poses=torch.from_numpy(person.poses[nearest]),
            places=torch.from_numpy(person.places[nearest]),
            present=torch.from_numpy(np.isin(every, person.frames)),
        )

    return [body(person) for person in fits.people]


def smooth_body(body: Body) -> Body:
    """The body with its jumps and its trembling taken out of pose and place. Turns are smoothed as quaternions."""
    frames, bones = body.poses.shape[:2]
    turns: Float64[ndarray, "frames bones 4"] = Rotation.from_rotvec(body.poses.reshape(-1, 3).double().numpy()).as_quat().reshape(frames, bones, 4)
    for frame in range(1, frames):  # q and -q are the same turn: stay on the side of the frame before
        turns[frame] *= np.where((turns[frame] * turns[frame - 1]).sum(axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
    places: Float64[ndarray, "frames 3"] = body.places.double().numpy()
    turns = gaussian_filter1d(median_filter(turns, size=(MEDIAN_FRAMES, 1, 1), mode="nearest"), 1.0, axis=0, mode="nearest")
    places = gaussian_filter1d(median_filter(places, size=(MEDIAN_FRAMES, 1), mode="nearest"), 1.0, axis=0, mode="nearest")
    poses: Float64[ndarray, "frames bones 3"] = Rotation.from_quat(turns.reshape(-1, 4)).as_rotvec().reshape(frames, bones, 3)
    return dataclasses.replace(body, poses=torch.from_numpy(poses).float(), places=torch.from_numpy(places).float())


def log_bodies(recording: rr.RecordingStream, bodies: list[Body], frames: rr.TimeColumn) -> None:
    """Shape and skeleton once per person, ``PER_FRAME`` per frame; all as flat numbers, row by row."""
    for body in bodies:
        numbers: dict[str, ndarray] = {f.name: getattr(body, f.name).numpy() for f in dataclasses.fields(body) if f.name != "person"}
        moving: dict[str, ndarray] = {name: numbers.pop(name) for name in PER_FRAME}
        recording.log(body_entity(body.person), rr.AnyValues(drop_untyped_nones=True, **{name: values.ravel() for name, values in numbers.items()}), static=True)
        for name, values in moving.items():
            columns = rr.AnyValues.columns(drop_untyped_nones=True, **{name: values.ravel()}).partition([values[0].size] * len(values))
            recording.send_columns(body_entity(body.person), indexes=[frames], columns=columns)


def read_bodies(local: LocalSegment, clip: MultiViewClip) -> list[Body]:
    """The ``bodies`` layer of a served clip, on the clip's frames.

    Raises:
        ValueError: If the layer lacks one of the frames.
    """
    table: pa.Table = layer_rows(local, clip, f"{PRED_ROOT}/bodies/**")
    suffix: str = ":poses"
    people: list[int] = sorted(int(name.removesuffix(suffix).rpartition("_")[2]) for name in table.column_names if name.endswith(suffix))

    def body(person: int) -> Body:
        def read(name: str, kind: type, *shape: int) -> Tensor:
            column: pa.ChunkedArray = table.column(f"{body_entity(person)}:{name}")
            values: list = column.to_pylist() if name in PER_FRAME else column[0].as_py()
            return torch.from_numpy(np.array(values, dtype=kind).reshape(shape))

        parents: Int64[Tensor, " bones"] = read("parents", np.int64, -1)
        return Body(
            person=person,
            rest_vertices=read("rest_vertices", np.float32, -1, 3),
            faces=read("faces", np.int64, -1, 3),
            weights=read("weights", np.float32, -1, len(parents)),
            rest_joints=read("rest_joints", np.float32, -1, 3),
            parents=parents,
            poses=read("poses", np.float32, -1, len(parents), 3),
            places=read("places", np.float32, -1, 3),
            present=read("present", np.bool_, -1),
        )

    return [body(person) for person in people]


def denied_by(body: Body, clip: MultiViewClip, people: ClipPeople) -> str | None:
    """The camera that proves a body wrong, if there is one.

    Two far cameras can take two people for one, and the body then stands where nobody is. A camera denies the body when it stands nearer to it
    than every camera whose masks show the person, has at least half of the skin in its picture in most frames, not behind somebody else, and
    never shows the person itself. A camera farther away denies nothing: something may stand in between.
    """
    frames: list[int] = torch.nonzero(body.present).flatten().tolist()
    frames = frames[:: max(len(frames) // 12, 1)]
    motion: BoneMotion = bone_motion(body.rest_joints, body.parents, body.poses, body.places)
    skin: Float32[Tensor, "some v 3"] = torch.stack([move_points(body.rest_vertices, body.weights, motion, frame)[0] for frame in frames])
    world_T_cam: Float32[Tensor, "c 4 4"] = clip.world_T_cam.float()
    distance_m: list[float] = [float((skin.mean(dim=1) - pose[:3, 3]).norm(dim=-1).median()) for pose in world_T_cam]
    sees: list[bool] = [bool(people.mask(camera, (body.person,)).any()) for camera in range(len(world_T_cam))]
    nearest_m: float = min((d for d, seen in zip(distance_m, sees, strict=True) if seen), default=np.inf)
    for camera, pose in enumerate(world_T_cam):
        if sees[camera] or distance_m[camera] >= nearest_m:
            continue
        local: Float32[Tensor, "some v 3"] = (skin - pose[:3, 3]) @ pose[:3, :3]
        pixels: Float32[Tensor, "some v 3"] = local @ clip.K[camera].float().T
        uv: Float32[Tensor, "some v 2"] = pixels[..., :2] / pixels[..., 2:].clamp(min=1e-6)
        inside: Bool[Tensor, "some v"] = (local[..., 2] > NEAR_M) & (uv >= 0.0).all(dim=-1) & (uv < torch.tensor(clip.sizes[camera])).all(dim=-1)
        at: Int64[Tensor, "some v 2"] = torch.where(inside[..., None], uv, 0.0).long()
        inside &= people.ids[camera][torch.tensor(frames)[:, None], at[..., 1], at[..., 0]] == 0  # nobody in front
        if (inside.float().mean(dim=1) >= 0.5).float().mean() >= 0.5:
            return clip.camera_names[camera]
    return None
