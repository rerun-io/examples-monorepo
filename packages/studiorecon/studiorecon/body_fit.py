"""The stage ``bodies``: every person's SMPL-X body in every frame, from the input cameras alone.

mamma fits them (``packages/mamma``: surface landmarks on our masks, triangulation, a sliding window). It has an environment of its own, so
this module writes it a request (``posekit.body_fit``), runs its task ``mamma-fit-clip``, and takes the answer into the ``bodies`` layer."""

import os
import shutil
import subprocess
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
from simplecv.run_record import RunStart, start_run, write_run_record
from torch import Tensor

from studiorecon.body import Body, BoneMotion, bone_motion, move_points
from studiorecon.clip import NEAR_M, clip_frames, read_clip, serve_clip
from studiorecon.contract import BODIES_LAYER, PRED_ROOT, layer_file
from studiorecon.masks import MASKS_LAYER, ClipPeople, read_people_masks

MANIFEST_VARIABLE: str = "MAMMA_MANIFEST"
"""Environment variable with the path of a ``pixi.toml`` that has the environment ``mamma`` and its task ``mamma-fit-clip``."""
CHECKOUT_MANIFEST: Path = Path(__file__).parents[3] / "pixi.toml"
"""The repository's own manifest, when this package runs from a checkout."""
MEDIAN_FRAMES: int = 5
"""Smoothing as in StudioRecon's code: a median over this many frames takes out jumps, then a Gaussian of one frame."""


def body_entity(person: int) -> str:
    """The entity of a person's body: its shape once, its pose per frame."""
    return f"{PRED_ROOT}/bodies/person_{person}"


def build_bodies(folder: Path, segment: str) -> None:
    """Fit the people of a scene folder and write the ``bodies`` layer. Needs the clip, the people masks and the GPU.

    Raises:
        ValueError: If the answer belongs to another request, or nobody could be fitted.
    """
    run: RunStart = start_run({"median_frames": MEDIAN_FRAMES}, source=Path(__file__))
    with serve_clip(folder, (MASKS_LAYER,)) as local:
        clock: pa.Table = (
            local.dataset.filter_segments(segment)
            .filter_contents(["/**"])
            .reader(index=FRAME_TIMELINE)
            .select("video_time", FRAME_TIMELINE)
            .to_arrow_table()
        )
        clip: MultiViewClip = read_clip(local, clip_frames(local))
        people: ClipPeople = read_people_masks(local, clip)
    times: dict[int, int] = dict(
        zip(clock.column(FRAME_TIMELINE).to_pylist(), clock.column("video_time").to_numpy().astype(np.int64).tolist(), strict=True)
    )
    exchange: Path = folder / BODIES_LAYER / "exchange"
    request: BodyRequest = save_request(exchange, clip, people)
    run_fitter(exchange)
    fits: BodyFits = read_fits(exchange)
    if not same_request(fits.request, request):
        raise ValueError(f"{exchange} holds the answer to another request: delete it")
    if not fits.people:
        raise ValueError(f"{segment}: nobody could be fitted")
    bodies: tuple[Body, ...] = tuple(smooth_body(body) for body in bodies_from_fits(fits))
    frames: Int64[ndarray, " frames"] = clip.frame_indices.numpy()
    with atomic_recording(
        layer_file(folder, BODIES_LAYER, segment), application_id="studiorecon", recording_id=segment, send_properties=False
    ) as recording:
        log_bodies(
            recording,
            bodies,
            [
                rr.TimeColumn("video_time", duration=np.array([times[int(f)] for f in frames], "timedelta64[ns]")),
                rr.TimeColumn(FRAME_TIMELINE, sequence=frames),
            ],
        )
        write_run_record(recording, run.finish(BODIES_LAYER, segment))
    shutil.rmtree(exchange)  # a copy of the clip's pictures


def save_request(exchange: Path, clip: MultiViewClip, people: ClipPeople) -> BodyRequest:
    """The clip's pictures, cameras and masks as the fitter wants them, in a folder that holds nothing else."""
    if exchange.exists():
        shutil.rmtree(exchange)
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
    request = BodyRequest(cameras=cameras, frame_indices=clip.frame_indices.numpy().astype(np.int64), people=people.people)
    write_request(exchange, request)
    return request


def run_fitter(exchange: Path) -> None:
    """Have mamma answer a saved request; ``fits.json`` goes into the same folder.

    Raises:
        FileNotFoundError: If mamma's environment is not known.
        CalledProcessError: If the fit fails.
    """
    named: str | None = os.environ.get(MANIFEST_VARIABLE)
    manifest: Path = Path(named).expanduser().resolve() if named else CHECKOUT_MANIFEST
    if not manifest.is_file():
        raise FileNotFoundError(
            f"mamma's pixi environment was not found: {manifest} is not a file. Set {MANIFEST_VARIABLE} to the pixi.toml of a checkout of examples-monorepo"
        )
    outside: dict[str, str] = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("PIXI_", "CONDA_")) and name not in ("PYTHONPATH", "PYTHONHOME", "PACKAGE_DIR")
    }
    subprocess.run(
        ["pixi", "run", "--manifest-path", str(manifest), "-e", "mamma", "--frozen", "mamma-fit-clip", str(exchange.resolve())],
        env=outside,
        check=True,
    )


def same_request(answered: BodyRequest, asked: BodyRequest) -> bool:
    """Whether an answer was made for these cameras, frames and people."""
    return (
        tuple(camera.name for camera in answered.cameras) == tuple(camera.name for camera in asked.cameras)
        and np.array_equal(answered.frame_indices, asked.frame_indices)
        and answered.people == asked.people
        and all(np.allclose(a.K, b.K) and np.allclose(a.world_T_cam, b.world_T_cam) for a, b in zip(answered.cameras, asked.cameras, strict=True))
    )


def bodies_from_fits(fits: BodyFits) -> tuple[Body, ...]:
    """The fitted people on all frames of the request; a frame without a fit takes the nearest pose and is not ``present``."""
    every: Int64[ndarray, " frames"] = np.arange(len(fits.request.frame_indices))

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

    return tuple(body(person) for person in fits.people)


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
    return Body(
        person=body.person, rest_vertices=body.rest_vertices, faces=body.faces, weights=body.weights, rest_joints=body.rest_joints, parents=body.parents,
        poses=torch.from_numpy(poses).float(), places=torch.from_numpy(places).float(), present=body.present,
    )  # fmt: skip


def log_bodies(recording: rr.RecordingStream, bodies: tuple[Body, ...], indexes: list[rr.TimeColumn]) -> None:
    """Shape and skeleton once per person, pose and place per frame; all as flat numbers, row by row."""
    for body in bodies:
        shape = rr.AnyValues(
            rest_vertices=body.rest_vertices.numpy().ravel(),
            faces=body.faces.numpy().ravel(),
            weights=body.weights.numpy().ravel(),
            rest_joints=body.rest_joints.numpy().ravel(),
            parents=body.parents.numpy(),
        )
        recording.log(body_entity(body.person), shape, static=True)
        frames: int = len(body.poses)
        columns = rr.AnyValues.columns(poses=body.poses.numpy().ravel()).partition([body.poses[0].numel()] * frames)
        places = rr.AnyValues.columns(places=body.places.numpy().ravel()).partition([3] * frames)
        present = rr.AnyValues.columns(present=body.present.numpy())
        recording.send_columns(body_entity(body.person), indexes=indexes, columns=[*columns, *places, *present])


def read_bodies(local: LocalSegment, clip: MultiViewClip) -> tuple[Body, ...]:
    """The ``bodies`` layer of a served clip, on the clip's frames.

    Raises:
        ValueError: If the layer lacks one of the frames.
    """
    table: pa.Table = (
        local.dataset.filter_segments(local.segment).filter_contents(f"{PRED_ROOT}/bodies/**").reader(index=FRAME_TIMELINE).to_arrow_table()
    )
    suffix: str = ":poses"
    people: list[int] = sorted(int(name.removesuffix(suffix).rpartition("_")[2]) for name in table.column_names if name.endswith(suffix))
    wanted: Int64[ndarray, " frames"] = clip.frame_indices.numpy()
    held: Int64[ndarray, " rows"] = table.column(FRAME_TIMELINE).to_numpy().astype(np.int64)
    missing: list[int] = np.setdiff1d(wanted, held).tolist()
    if missing:
        raise ValueError(f"{local.segment}: no bodies at the frames {missing}")
    table = table.take(np.searchsorted(held, wanted))

    def body(person: int) -> Body:
        def rows(name: str) -> ndarray:
            return np.array(table.column(f"{body_entity(person)}:{name}").to_pylist())

        def shape(name: str) -> ndarray:
            return np.array(table.column(f"{body_entity(person)}:{name}")[0].as_py())

        joints: Float32[ndarray, "bones 3"] = shape("rest_joints").astype(np.float32).reshape(-1, 3)
        return Body(
            person=person,
            rest_vertices=torch.from_numpy(shape("rest_vertices").astype(np.float32).reshape(-1, 3)),
            faces=torch.from_numpy(shape("faces").astype(np.int64).reshape(-1, 3)),
            weights=torch.from_numpy(shape("weights").astype(np.float32).reshape(-1, len(joints))),
            rest_joints=torch.from_numpy(joints),
            parents=torch.from_numpy(shape("parents").astype(np.int64)),
            poses=torch.from_numpy(rows("poses").astype(np.float32).reshape(len(wanted), len(joints), 3)),
            places=torch.from_numpy(rows("places").astype(np.float32).reshape(len(wanted), 3)),
            present=torch.from_numpy(rows("present").astype(bool).reshape(len(wanted))),
        )

    return tuple(body(person) for person in people)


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
    distance_m: list[float] = []
    sees: list[bool] = []
    must_see: list[bool] = []
    for camera, pose in enumerate(clip.world_T_cam.float()):
        local: Float32[Tensor, "some v 3"] = (skin - pose[:3, 3]) @ pose[:3, :3]
        pixels: Float32[Tensor, "some v 3"] = local @ clip.K[camera].float().T
        uv: Float32[Tensor, "some v 2"] = pixels[..., :2] / pixels[..., 2:].clamp(min=1e-6)
        inside: Bool[Tensor, "some v"] = (local[..., 2] > NEAR_M) & (uv >= 0.0).all(dim=-1) & (uv < torch.tensor(clip.sizes[camera])).all(dim=-1)
        at: Int64[Tensor, "some v 2"] = torch.where(inside[..., None], uv, 0.0).long()
        anybody: UInt8[Tensor, "some v"] = people.ids[camera][torch.tensor(frames)[:, None], at[..., 1], at[..., 0]]
        inside &= (anybody == 0) | (anybody == body.person + 1)
        must_see.append(bool((inside.float().mean(dim=1) >= 0.5).float().mean() >= 0.5))
        sees.append(bool(people.mask(camera, (body.person,)).any()))
        distance_m.append(float((skin.mean(dim=1) - pose[:3, 3]).norm(dim=-1).median()))
    nearest: float = min((d for d, seen in zip(distance_m, sees, strict=True) if seen), default=np.inf)
    for name, d, seen, must in zip(clip.camera_names, distance_m, sees, must_see, strict=True):
        if must and not seen and d < nearest:
            return name
    return None
