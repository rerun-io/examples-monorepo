"""The room: what the fixed cameras see without the people, its depth, and static Gaussians trained on it.

open4dgs trains it, as it trains the people. Its static rows do not move and live as long as the clip, so the room is a
"clip" of two equal frames: one picture per camera, the plate.

With the layer ``generated_room`` the plates get company: generated views of the places between the input cameras
(``add_views``). They are more cameras of the same room, drawn more often and trusted less than the plates.
"""

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import depth_png
import numpy as np
import rerun as rr
import torch
from einops import repeat
from jaxtyping import Bool, Float16, Float32, Float64, Int64, UInt8, UInt16
from monopriors.models.moge_v2 import MoGeV2TorchPredictor
from monopriors.models.rig_depth import DMapRigConfig, DMapRigDepthPredictor, RigDepthPrediction
from monopriors.models.rig_depth.undistort import DistortedCamera, UndistortedRigViews, undistort_rig_views
from numpy import ndarray
from open4dgs.catalog_clip import MultiViewClip, scale_intrinsics
from open4dgs.init_cloud import InitCloud
from open4dgs.prior import ClipPriors, MonoPriorLoss, PriorConfig, depth_edges
from open4dgs.prior_layer import compute_clip_priors
from open4dgs.trigs_adapter import CheckpointMeta, TrainConfig, TrainedClip, train_clip
from posekit.apis.people_masks import MaskOptions
from posekit.ops.people_masks import dilate_masks
from simplecv.catalog_layers import atomic_recording
from simplecv.run_record import RunStart, start_run, write_run_record
from torch import Tensor

from studiorecon.canvas import fit_canvas
from studiorecon.clip import HALF_PIXEL, clip_frames, layer_file, read_clip, serve_clip
from studiorecon.contract import GENERATED_ROOM_LAYER, ROOM_LAYER, checkpoint_file
from studiorecon.generated_room import GeneratedRoom, find, read_generated_room
from studiorecon.masks import ClipPeople, read_people_masks

POINT_SIZE: float = 0.8
"""Standard deviation of a start point, in steps between a plate's neighbouring points."""
STICKS: MaskOptions = MaskOptions(prompt="stick", score_threshold=0.3, tiles=2)
"""Finds what the people hold, so far swords. The word "sword" finds them in half of the views; "stick" in nearly all, with a
line on the floor now and then, which the other views show. Whole pictures instead of tiles are too coarse for a thing so thin."""
MIN_POINTS: int = 30
"""A generated view with fewer matched points has no known camera and is left out."""
MAX_ERROR_PX: float = 4.0
"""So is a view whose points lie further off."""


@dataclass(frozen=True, slots=True)
class ViewsConfig:
    """How the room is trained on generated views. Shares and weights are those of StudioRecon's code, whose real pictures
    weigh 5 and its generated views 3 to 1; here a plate weighs 1, so that the depth and normal losses keep their size."""

    share: float = 0.7
    """How much of the training looks at generated views; the rest looks at the plates."""
    weight_near: float = 0.6
    """Weight of a view that stands at an input camera."""
    weight_far: float = 0.2
    """Weight of a view half way between two input cameras of an even loop, and beyond."""
    grow_px: int = 10
    """Growth of the masks of what a view shows and the room must not: people, sticks, near things, the generator's mark."""
    near_m: float = 1.4
    """What is nearer than this to a view's camera is left out: the loop looks past the tripods of cameras that are not inputs,
    of which the generator draws dark shapes. The floor at the lower edge of a picture is 1.7 m away on Sword. A shape that
    is only a shadow has the depth of the floor and stays in."""
    steps: int = 3500
    """Training steps, in place of the plates' own number: with two pictures a step as many as the authors' 7,000."""
    start_every: int = 12
    """Every how many views one gives start points: most of what only the views see has no point from a plate."""
    start_points: int = 8_000
    """Start points of each of these views."""


@dataclass(frozen=True, slots=True)
class RoomConfig:
    """Plates, start cloud and training of the room."""

    grow_px: int = 12
    """Growth of the people's masks: hair, blur and a soft edge must not end up on the wall."""
    min_views: int = 3
    """Frames in which a pixel must be free of people."""
    points_per_camera: int = 40_000
    """Start points lifted from each plate."""
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            steps=1000,
            cameras_per_step=2,
            sh_degree=0,
            outside_mask="ignore",
            lambda_alpha_mask=0.0,
            lambda_alpha_outside_mask=0.0,
            relocate_start_step=1000,
            lr_means=1.6e-5,
            learn_appearance=True,
        )
    )
    """Trainer settings: the start points already lie on the surfaces, so the centres move little and none is relocated.
    Chosen without held-out cameras: over 12 rooms built without one input camera (three takes, 1280x720), 2,000 steps gave the same score at that camera."""
    prior: PriorConfig = field(default_factory=lambda: PriorConfig(lambda_depth=0.25, lambda_normal=0.25, start_fraction=0.0, ramp_end_fraction=0.1))
    """MoGe-2 depth and normal losses: most of a room is seen by one camera, and only they hold its surface there. The plates have them, generated views do not: other views hold what they see."""
    views: ViewsConfig | None = None
    """Train on the views of the layer ``generated_room`` too; None leaves the layer alone."""


@dataclass(frozen=True, slots=True)
class Plates:
    """One picture per camera of the room without people."""

    rgb: tuple[UInt8[Tensor, "h w 3"], ...]
    """Median over the frames in which nobody covers the pixel; over all frames where that never happens."""
    seen: tuple[Bool[Tensor, "h w"], ...]
    """Pixels free of people often enough."""


def make_plates(clip: MultiViewClip, people: ClipPeople, config: RoomConfig, device: torch.device) -> Plates:
    """The temporal median of every camera's pixels that show no person."""
    rgb: list[UInt8[Tensor, "h w 3"]] = []
    seen: list[Bool[Tensor, "h w"]] = []
    for camera, frames in enumerate(clip.frames):
        covered: Bool[Tensor, "t h w"] = dilate_masks(people.mask(camera).to(device), config.grow_px)
        free: Int64[Tensor, "h w"] = (~covered).sum(dim=0)
        use: Bool[Tensor, "t h w"] = ~covered | (free < config.min_views)
        # Unused samples sort behind every colour, so the median of the used ones is at half their count.
        rows: list[UInt8[Tensor, "part w 3"]] = []
        for part_rgb, part_use in zip(frames.to(device).split(120, dim=1), use.split(120, dim=1), strict=True):
            ordered: Tensor = torch.where(part_use[..., None], part_rgb.short(), 256).sort(dim=0).values
            middle: Int64[Tensor, "part w"] = (part_use.sum(dim=0) - 1) // 2
            rows.append(ordered.gather(0, repeat(middle, "h w -> 1 h w c", c=3))[0].to(torch.uint8))
        rgb.append(torch.cat(rows).cpu())
        seen.append((free >= config.min_views).cpu() & clip.valid[camera])
    return Plates(rgb=tuple(rgb), seen=tuple(seen))


def room_clip(clip: MultiViewClip, plates: Plates) -> MultiViewClip:
    """The plates as a clip of two equal frames."""
    return dataclasses.replace(clip, frames=tuple(repeat(image, "h w c -> t h w c", t=2) for image in plates.rgb), frame_indices=clip.frame_indices[:2])


def room_depth(clip: MultiViewClip, plates: Plates) -> RigDepthPrediction:
    """Metric depth of the plates from the calibrated cameras (DMap; it falls back to scaled LoopMap depth by itself)."""
    images: UInt8[ndarray, "c h w 3"] = torch.stack(plates.rgb).numpy()
    k_half: Float64[ndarray, "c 3 3"] = clip.K.numpy().astype(np.float64) + HALF_PIXEL
    height, width = images.shape[1:3]
    views: UndistortedRigViews = undistort_rig_views(images, [DistortedCamera(k, width, height) for k in k_half])
    predictor = DMapRigDepthPredictor("cuda", DMapRigConfig())
    try:
        return predictor(views.images, views.rays, views.cam_types, clip.world_T_cam.numpy().astype(np.float64))
    finally:
        predictor.close()


def pick_cameras(clip: MultiViewClip, plates: Plates, cameras: Sequence[int]) -> tuple[MultiViewClip, Plates]:
    """Some cameras of a clip with their plates."""
    part: MultiViewClip = dataclasses.replace(
        clip,
        camera_names=tuple(clip.camera_names[c] for c in cameras),
        frames=tuple(clip.frames[c] for c in cameras),
        valid=tuple(clip.valid[c] for c in cameras),
        K=clip.K[list(cameras)],
        world_T_cam=clip.world_T_cam[list(cameras)],
    )
    return part, Plates(rgb=tuple(plates.rgb[c] for c in cameras), seen=tuple(plates.seen[c] for c in cameras))


def lift_plates(
    clip: MultiViewClip, plates: Plates, depth_m: Float32[Tensor, "c h w"], config: RoomConfig, seed: int, points: Sequence[int] = ()
) -> InitCloud:
    """Static start points: a random share of every plate's pixels at their depth, in the plate's colours, wide enough to
    close the surface. Pixels beside a depth step give none: they float between two surfaces. ``points`` is their number for
    each camera, by default ``points_per_camera`` for all."""
    generator: torch.Generator = torch.Generator().manual_seed(seed)
    positions: list[Float32[Tensor, "n 3"]] = []
    colors: list[Float32[Tensor, "n 3"]] = []
    scales: list[Float32[Tensor, "n 1"]] = []
    for camera, (image, seen) in enumerate(zip(plates.rgb, plates.seen, strict=True)):
        depth: Float32[Tensor, "h w"] = depth_m[camera].nan_to_num(0.0, 0.0, 0.0)
        rows, columns = torch.nonzero(seen & (depth > 0) & ~depth_edges(depth, config.prior.depth_edge_max), as_tuple=True)
        pick: Int64[Tensor, " n"] = torch.randperm(len(rows), generator=generator)[: points[camera] if points else config.points_per_camera]
        v, u = rows[pick], columns[pick]
        z: Float32[Tensor, "n 1"] = depth[v, u, None]
        rays: Float32[Tensor, "n 3"] = torch.stack([u, v, torch.ones_like(u)], dim=-1).float() @ torch.linalg.inv(clip.K[camera]).T
        world_T_cam: Float32[Tensor, "4 4"] = clip.world_T_cam[camera]
        positions.append((rays * z) @ world_T_cam[:3, :3].T + world_T_cam[:3, 3])
        colors.append(image[v, u].float() / 255.0)
        scales.append(POINT_SIZE * math.sqrt(len(rows) / max(len(pick), 1)) * z / clip.K[camera, 0, 0])
    xyz: Float32[ndarray, "n 3"] = torch.cat(positions).numpy()
    n: int = len(xyz)
    return InitCloud(
        positions=xyz,
        velocities=np.zeros((n, 3), dtype=np.float32),
        colors=torch.cat(colors).numpy(),
        times=np.zeros((n, 1), dtype=np.float32),
        frames=np.zeros(n, dtype=np.int32),
        frame_start=0,
        frame_end=1,
        keyframe_step=1,
        fps=clip.fps,
        source_frame_start=int(clip.frame_indices[0]),
        dataset="",
        segment_id="",
        method="plates",
        scales=torch.cat(scales).numpy(),
        is_static=np.ones(n, dtype=bool),
        dynamic_allowed=np.zeros(n, dtype=bool),
    )


def raster_clip(clip: MultiViewClip) -> MultiViewClip:
    """The clip for the rasterizer, which puts the first pixel centre at 0.5."""
    return dataclasses.replace(clip, K=clip.K + torch.from_numpy(HALF_PIXEL).float())


def train_room(
    clip: MultiViewClip, plates: Plates, cloud: InitCloud, config: RoomConfig, trust: tuple[float, ...] = ()
) -> tuple[TrainedClip, ClipPriors]:
    """Train the static Gaussians on the plates; returns them and the MoGe-2 maps they were held to.

    ``trust`` belongs to generated views: the last cameras of ``clip`` and ``plates`` are these, one weight each
    (``add_views``). They are no cameras of the returned model.
    """
    inputs: int = len(plates.rgb) - len(trust)
    room: MultiViewClip = room_clip(clip, plates)
    priors: ClipPriors = compute_clip_priors(room, room.camera_names[:inputs], MoGeV2TorchPredictor())
    torch.cuda.empty_cache()
    masks: tuple[Float32[Tensor, "t h w"], ...] = tuple(repeat(seen.float(), "h w -> t h w", t=2) for seen in plates.seen)
    raster: MultiViewClip = raster_clip(room)
    loss = MonoPriorLoss(config.prior.at_steps(config.train.horizon), priors, masks[:inputs], tuple(range(inputs)), raster.K)
    if config.views is None:
        return train_clip(raster, masks, cloud, config.train, holdout_names=(), prior=loss), priors
    shares: tuple[float, ...] = ((1.0 - config.views.share) / inputs,) * inputs + (config.views.share / len(trust),) * len(trust)
    model: TrainedClip = train_clip(
        raster, masks, cloud, config.train, holdout_names=(), prior=loss, camera_weights=(1.0,) * inputs + trust, camera_shares=shares
    )
    own: MultiViewClip = pick_cameras(raster, plates, range(inputs))[0]
    meta: CheckpointMeta = CheckpointMeta.for_clip(own, config.train, model.sh_degree, cloud.keyframe_step, (), render_depth=True)
    params: dict[str, Tensor] = {name: value[:inputs] if name in ("cam_gain", "cam_bias") else value for name, value in model.params.items()}
    return dataclasses.replace(
        TrainedClip.from_params(params, meta, model.params["means"].device, scalars=model.scalars),
        train_seconds=model.train_seconds,
        peak_gpu_bytes=model.peak_gpu_bytes,
    ), priors


def plate_entity(camera: str, kind: str) -> str:
    """Where a camera (``rig_01/cam_00``) holds its ``plate``, ``seen`` mask, ``depth`` or ``normals`` of the room, or the ``clean`` picture of it."""
    return f"/world/{camera}/pinhole/pred/studiorecon/room/{kind}"


def write_room(path: Path, segment: str, clip: MultiViewClip, plates: Plates, depth_m: Float32[Tensor, "c h w"], priors: ClipPriors, run: RunStart) -> None:
    """The room layer: static pictures under each camera, and the run record. Depth is 16-bit millimetres, 0 where unknown."""
    with atomic_recording(path, application_id="studiorecon", recording_id=segment, send_properties=False) as recording:
        for camera, rgb, seen, depth, normals in zip(clip.camera_names, plates.rgb, plates.seen, depth_m, priors.normals, strict=True):
            for kind, image in (("plate", rgb), ("normals", normals[0])):
                png: UInt8[ndarray, " n"] = cv2.imencode(".png", image.numpy()[..., ::-1])[1]
                recording.log(plate_entity(camera, kind), rr.EncodedImage(contents=png.tobytes(), media_type="image/png"), static=True)
            millimetres: UInt16[ndarray, "h w"] = (depth.nan_to_num(0.0, 0.0, 0.0) * 1000.0).round().clamp(0, 65535).cpu().numpy().astype(np.uint16)
            recording.log(
                plate_entity(camera, "depth"),
                rr.EncodedDepthImage(blob=depth_png.encode(millimetres), media_type="image/png", meter=1000.0),
                static=True,
            )
            recording.log(plate_entity(camera, "seen"), rr.AnnotationContext([(0, "covered", (255, 0, 0)), (1, "seen", (0, 0, 0, 0))]), static=True)
            recording.log(plate_entity(camera, "seen"), rr.SegmentationImage(seen.numpy().astype(np.uint8)), static=True)
        recording.send_property(ROOM_LAYER, rr.AnyValues(frames=[int(clip.frame_indices[0]), int(clip.frame_indices[-1]) + 1]))
        write_run_record(recording, run.finish(ROOM_LAYER, segment))


def view_depth(clip: MultiViewClip) -> Float16[Tensor, "n h w"]:
    """MoGe-2's metric depth of the first frame of every camera; 0 where it has none. Needs the GPU."""
    return torch.cat(compute_clip_priors(clip, clip.camera_names, MoGeV2TorchPredictor()).depth)


def add_views(clip: MultiViewClip, plates: Plates, views: GeneratedRoom, config: ViewsConfig) -> tuple[MultiViewClip, Plates, tuple[float, ...]]:
    """The input cameras with their plates and, after them, the generated views in the size of the plates, at the cameras
    that they were made with; and the views' weights.

    A view counts where it shows the room: without people, sticks, things beside the loop, the generator's mark, the
    rim beside the bars of its canvas, and the edge that an input picture lacks, because the generator copies its black. Needs the GPU.

    Raises:
        ValueError: If no view has a camera.
    """
    good: Int64[ndarray, " n"] = np.flatnonzero((views.fitted.points >= MIN_POINTS) & (views.fitted.error_px <= MAX_ERROR_PX))
    print(f"generated views with a camera: {len(good)} of {len(views.rgb)}")
    if not len(good):
        raise ValueError("no generated view shows enough of the room to find its camera: run with --no-generated-room")
    rgb: UInt8[ndarray, "n view_h view_w 3"] = views.rgb[good]
    size_wh: tuple[int, int] = clip.sizes[0]
    inside: Bool[Tensor, "h w"] = torch.stack(clip.valid).all(dim=0)
    loop: MultiViewClip = dataclasses.replace(
        clip,
        camera_names=tuple(f"view_{view:03d}" for view in good),
        frames=tuple(torch.from_numpy(cv2.resize(image, size_wh, interpolation=cv2.INTER_AREA))[None] for image in rgb),
        valid=(inside,) * len(good),
        K=torch.from_numpy(np.stack([scale_intrinsics(k, (rgb.shape[2], rgb.shape[1]), size_wh) for k in views.asked.K[good]])).float(),
        world_T_cam=torch.from_numpy(views.fitted.world_T_cam[good]).float(),
        frame_indices=clip.frame_indices[:1],
    )
    left_out: Bool[ndarray, "n view_h view_w"] = views.people[good] | find(rgb, STICKS)
    left_out |= fit_canvas(size_wh).spoiled()
    scaled: UInt8[ndarray, "n h w"] = np.stack([cv2.resize(mask.astype(np.uint8), size_wh, interpolation=cv2.INTER_NEAREST) for mask in left_out])
    depth_m: Float16[Tensor, "n h w"] = view_depth(loop)
    covered: Bool[Tensor, "n h w"] = dilate_masks(torch.from_numpy(scaled).bool() | ((depth_m > 0) & (depth_m < config.near_m)), config.grow_px)

    # The loop stops at every input camera: the views count their steps from there.
    to_input: Float64[ndarray, "all c"] = np.linalg.norm(views.asked.world_T_cam[:, None, :3, 3] - clip.world_T_cam[:, :3, 3].numpy(), axis=-1)
    stops: Int64[ndarray, " k"] = np.flatnonzero(to_input.min(axis=1) < 1e-3)
    steps: Int64[ndarray, " n"] = np.abs(good[:, None] - stops).min(axis=1)
    half_way: float = (len(views.rgb) - 1) / (2 * len(clip.camera_names))
    nearness: Float64[ndarray, " n"] = 0.5 + 0.5 * np.cos(np.pi * np.minimum(steps / half_way, 1.0))
    joined: MultiViewClip = dataclasses.replace(
        clip,
        camera_names=clip.camera_names + loop.camera_names,
        frames=clip.frames + loop.frames,
        valid=clip.valid + loop.valid,
        K=torch.cat([clip.K, loop.K]),
        world_T_cam=torch.cat([clip.world_T_cam, loop.world_T_cam]),
    )
    pictures = Plates(rgb=(*plates.rgb, *(frames[0] for frames in loop.frames)), seen=(*plates.seen, *(inside & ~covered)))
    return joined, pictures, tuple((config.weight_far + (config.weight_near - config.weight_far) * nearness).tolist())


def build_room(folder: Path, segment: str, config: RoomConfig, seed: int) -> None:
    """Build the room of a scene folder from its clip and people masks, and with ``config.views`` from its generated views;
    writes the ``room`` layer and its checkpoint."""
    config = dataclasses.replace(config, train=dataclasses.replace(config.train, seed=seed))
    if config.views is not None:
        config = dataclasses.replace(config, train=dataclasses.replace(config.train, steps=config.views.steps, relocate_start_step=config.views.steps))
    run: RunStart = start_run(config, source=Path(__file__))
    with serve_clip(folder, ("people_masks",)) as local:
        clip: MultiViewClip = read_clip(local, clip_frames(local))
        people: ClipPeople = read_people_masks(local, clip)
    plates: Plates = make_plates(clip, people, config, torch.device("cuda"))
    depth_m: Float32[Tensor, "c h w"] = room_depth(clip, plates).depth_m.cpu()
    if config.views is None:
        model, priors = train_room(clip, plates, lift_plates(clip, plates, depth_m, config, seed), config)
    else:
        with serve_clip(folder, (GENERATED_ROOM_LAYER,)) as local:
            every, pictures, trust = add_views(clip, plates, read_generated_room(local), config.views)
        inputs: range = range(len(plates.rgb))
        starts: range = range(len(inputs), len(pictures.rgb), config.views.start_every)
        some: tuple[MultiViewClip, Plates] = pick_cameras(every, pictures, [*inputs, *starts])
        depth: Float32[Tensor, "n h w"] = torch.cat([depth_m, room_depth(*some).depth_m.cpu()[len(inputs) :]])
        points: list[int] = [config.points_per_camera] * len(inputs) + [config.views.start_points] * len(starts)
        model, priors = train_room(every, pictures, lift_plates(*some, depth, config, seed, points), config, trust)
    model.save(checkpoint_file(folder, ROOM_LAYER, segment))
    write_room(layer_file(folder, ROOM_LAYER, segment), segment, clip, plates, depth_m, priors, run)
