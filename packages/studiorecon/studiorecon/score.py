"""Score a scene on its held-out cameras: the pipeline's splats and two pictures that cost nothing.

Only this stage reads the held-out cameras. It decodes them from the source segment, so scores compare with the original
pixels, and it keeps what it makes in a folder of its own that no other stage reads.

- Truth of the people: posekit's masks of the held-out and the input cameras together, made here. More cameras give surer
  masks than the held-out ones alone, and a single held-out camera could not place anybody in 3D. The pipeline's masks play no part.
- Who counts: the people on the stage (``Truth.people``), not the bystanders in the back of the room.
- ``full``: every pixel of the frame that the source image covers. ``people``: the padded box of the people of that frame.
- ``warp_l2``: root mean square, in [0, 1] colours, between a picture and the one before it, moved along the optical flow
  (RAFT) of the TRUE frames. StudioRecon's Warp-L2 "measures the L2 error between consecutive frames after optical flow
  warping"; the paper says neither the flow's network (it uses RAFT elsewhere), nor on which frames it is computed, nor the
  norm. Ours is the same for every method, but it compares only our own rows. Pixels that appear between two frames count
  in it, so the true frames do not score zero either, and one flat colour scores best: read it beside the other metrics.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from jaxtyping import Bool, Float32, Float64, UInt8
from numpy import ndarray
from open4dgs.catalog_clip import FRAME_TIMELINE, MultiViewClip, resample_images, valid_mask
from open4dgs.evaluate import MASK_THRESHOLD, Metrics, PairScores, cameras_up, mask_box, score_pairs
from open4dgs.trigs_adapter import camera_config
from posekit.multiview_people import layer
from simplecv.catalog_layers import LocalSegment
from torch import Tensor
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
from trigs.core.camera import CameraConfig

from studiorecon.clip import NEAR_M, CameraFrames, Scene, check_clip, raster_clip, read_cameras, rig_focus, serve_clip, write_clip
from studiorecon.contract import CLIP_LAYER, Method, Region, Report, Score, layer_file
from studiorecon.masks import MASKS_LAYER, ClipPeople, read_people_masks, write_people_masks

FLOW_BATCH: int = 4
"""Frame pairs per call of the flow network."""
MIN_BOX_PX: int = 32
"""A frame whose people box is narrower or lower has no people score: LPIPS cannot take a smaller picture."""


@runtime_checkable
class DrawnClip(Protocol):
    """A model of the window that can be drawn: free splats (``TrainedClip``) or people on bodies, with the room or without."""

    @property
    def num_frames(self) -> int: ...

    def render(self, cameras: CameraConfig, cam: int, frame: int, *, near_m: float = ...) -> tuple[Float32[Tensor, "h w 3"], Float32[Tensor, "h w 1"]]: ...


@dataclass(frozen=True, slots=True)
class Truth:
    """What the held-out cameras saw."""

    clip: MultiViewClip
    """The held-out cameras, then the input cameras: original pixels, undistorted and scaled like the pipeline's."""
    held_out: int
    """Number of held-out cameras."""
    people: ClipPeople
    """Everybody in ``clip``; ``people.people`` are those on the stage: placed in 3D in half of the frames or more, and on
    average less than half way from the point that the cameras look at to the cameras. The others are bystanders, dummies,
    reflections and false finds."""
    centre: Float64[ndarray, "3"]
    """Mean position of the people on the stage, metres, world."""


@dataclass(frozen=True, slots=True)
class PictureScores:
    """Scores of some methods on one camera, the mean over the frames; NaN where no frame has the region."""

    psnr: Float64[ndarray, " methods"]
    ssim: Float64[ndarray, " methods"]
    lpips: Float64[ndarray, " methods"]
    warp_l2: Float64[ndarray, " methods"]
    frames: int
    """Frames that have the region."""


def read_truth(scene: Scene, held_out: tuple[str, ...], folder: Path) -> Truth:
    """Decode the held-out and the input cameras, and find the people in them.

    Args:
        scene: The scene; ``scene.window`` is what gets scored.
        held_out: The held-out cameras.
        folder: The scorer's own folder for this scene; layers that exist there are used again.

    Raises:
        ValueError: If a held-out camera is an input camera, the folder was made for other cameras, frames or another image size, or nobody stands on the stage.
    """
    if set(held_out) & set(scene.cameras):
        raise ValueError(f"{scene.name}: {sorted(set(held_out) & set(scene.cameras))} are held out and input cameras")
    source: CameraFrames = read_cameras(scene.rrd, held_out + scene.cameras, scene.window, scene.max_side)
    if any(folder.glob("*/*.rrd")):
        check_clip(folder, held_out + scene.cameras, scene.window, source.clip.sizes[0])
    else:
        write_clip(layer_file(folder, CLIP_LAYER, source.segment), source)
    if not layer_file(folder, MASKS_LAYER, source.segment).exists():
        write_people_masks(folder, source.segment, scene.people)
    with serve_clip(folder, (MASKS_LAYER,)) as local:
        everybody: ClipPeople = read_people_masks(local, source.clip)  # not the clip read back: a catalog sorts its cameras by name
        places: dict[int, Float64[ndarray, "3"]] = mean_positions(local)

    poses: Float64[ndarray, "c 4 4"] = source.clip.world_T_cam.numpy().astype(np.float64)
    eyes: Float64[ndarray, "c 3"] = poses[:, :3, 3]
    focus: Float64[ndarray, "3"] = rig_focus(poses)
    radius: float = float(np.linalg.norm(eyes - focus, axis=1).mean())
    stage: tuple[int, ...] = tuple(person for person, place in sorted(places.items()) if np.linalg.norm(place - focus) < radius / 2)
    if not stage:
        raise ValueError(f"{scene.name}: nobody stands where the cameras look; the people found stand at {places}")
    return Truth(
        clip=source.clip,
        held_out=len(held_out),
        people=ClipPeople(ids=everybody.ids, people=stage),
        centre=np.mean([places[person] for person in stage], axis=0),
    )


def mean_positions(local: LocalSegment) -> dict[int, Float64[ndarray, "3"]]:
    """The mean of every person's 3D track (posekit's), metres, for those whom two cameras saw together in half of the frames or more."""
    tracks = local.dataset.filter_segments(local.segment).filter_contents(f"{layer.WORLD_ROOT}/people/**")
    table: pa.Table = tracks.reader(index=FRAME_TIMELINE).to_arrow_table()
    places: dict[int, Float64[ndarray, "3"]] = {}
    for name in table.column_names:
        entity, _, component = name.partition(":")
        rows: list[list[float]] = [cell[0] for cell in table.column(name).to_pylist() if cell] if component == "Points3D:positions" else []
        if 2 * len(rows) >= table.num_rows and rows:
            places[int(entity.rpartition("_")[2])] = np.asarray(rows, dtype=np.float64).mean(axis=0)
    return places


def angles_around(world_T_cam: Float32[Tensor, "c 4 4"], centre: Float64[ndarray, "3"]) -> Float64[ndarray, "c c"]:
    """The angle between every two cameras seen from ``centre``, in the horizontal plane, degrees."""
    up: Float64[ndarray, "3"] = cameras_up(world_T_cam).numpy().astype(np.float64)
    offsets: Float64[ndarray, "c 3"] = world_T_cam[:, :3, 3].numpy().astype(np.float64) - centre
    flat: Float64[ndarray, "c 3"] = offsets - (offsets @ up)[:, None] * up
    flat /= np.linalg.norm(flat, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(flat @ flat.T, -1.0, 1.0)))


def flow_to_previous(network: torch.nn.Module, frames: UInt8[Tensor, "t h w 3"], device: torch.device) -> Float32[Tensor, "pairs h w 2"]:
    """RAFT (``network``): from a pixel of frame ``f + 1`` to the same point in frame ``f``, in pixels."""
    height, width = frames.shape[1:3]
    pairs: list[Float32[Tensor, "n h w 2"]] = []
    for start in range(0, len(frames) - 1, FLOW_BATCH):
        part: Float32[Tensor, "n 3 h w"] = rearrange(frames[start : start + FLOW_BATCH + 1].to(device), "n h w c -> n c h w").float() / 127.5 - 1.0
        padded: Float32[Tensor, "n 3 h2 w2"] = F.pad(part, (0, -width % 8, 0, -height % 8), mode="replicate")  # RAFT works on 8 px cells
        with torch.no_grad():
            flow: Float32[Tensor, "m 2 h2 w2"] = network(padded[1:], padded[:-1])[-1]
        pairs.append(rearrange(flow[..., :height, :width], "m c h w -> m h w c"))
    return torch.cat(pairs)


def score_pictures(
    metrics: Metrics,
    pictures: Callable[[int], Float32[Tensor, "methods h w 3"]],
    truth: UInt8[Tensor, "t h w 3"],
    valid: Bool[Tensor, "h w"],
    boxes: list[tuple[int, int, int, int] | None],
    flow: Float32[Tensor, "pairs h w 2"],
    area: tuple[int, int, int, int],
) -> dict[Region, PictureScores]:
    """Score several methods on one camera, frame by frame.

    Args:
        metrics: The LPIPS network and the device.
        pictures: Every method's picture of a frame, colours in [0, 1].
        truth: The camera's true frames.
        valid: The pixels that the source image covers; the others are made black in the truth and in the pictures.
        boxes: ``(x0, y0, x1, y1)`` of the people per frame, or None where there are none.
        flow: ``flow_to_previous`` of the true frames.
        area: ``(x0, y0, x1, y1)`` of the part of the picture that counts; the boxes are cut to it.
    """
    device: torch.device = metrics.device
    height, width = truth.shape[1:3]
    size: Float32[Tensor, "2"] = torch.tensor([width, height], dtype=torch.float32, device=device)
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
    covered: Bool[Tensor, "h w 1"] = valid.to(device)[..., None]
    pixels: Float32[Tensor, "h w 2"] = torch.stack([x, y], dim=-1).float()
    rows: dict[Region, list[Float64[Tensor, "metrics methods"]]] = {"full": [], "people": []}
    before: Float32[Tensor, "methods h w 3"] | None = None
    for frame, box in enumerate(boxes):
        now: Float32[Tensor, "methods h w 3"] = pictures(frame) * covered
        target: Float32[Tensor, "methods h w 3"] = repeat(truth[frame].to(device).float() / 255.0 * covered, "h w c -> m h w c", m=len(now))
        jump: Float32[Tensor, "methods h w"] | None = None
        if before is not None:
            grid: Float32[Tensor, "1 h w 2"] = ((pixels + flow[frame - 1] + 0.5) / size * 2.0 - 1.0)[None]
            warped: Tensor = rearrange(resample_images(rearrange(before, "m h w c -> m c h w"), grid, (width, height)), "m c h w -> m h w c")
            inside: Bool[Tensor, "h w"] = (valid_mask(grid, (width, height), (width, height)) & valid).to(device)
            jump = torch.where(inside, ((now - warped) ** 2).mean(dim=-1), torch.nan)
        regions: dict[Region, tuple[int, int, int, int] | None] = {"full": area, "people": box}
        for region, part in regions.items():
            if part is None:
                continue
            x0, y0, x1, y1 = max(part[0], area[0]), max(part[1], area[1]), min(part[2], area[2]), min(part[3], area[3])
            if min(x1 - x0, y1 - y0) < MIN_BOX_PX:
                continue
            cut: tuple[slice, slice, slice] = (slice(None), slice(y0, y1), slice(x0, x1))
            scores: PairScores = score_pairs(metrics, now[cut], target[cut])
            steady: Tensor = torch.full_like(scores.psnr, torch.nan) if jump is None else jump[cut].nanmean(dim=(1, 2)).sqrt().double()
            rows[region].append(torch.stack([scores.psnr, scores.ssim, scores.lpips, steady]))
        before = now
    out: dict[Region, PictureScores] = {}
    for region, values in rows.items():
        if values:
            out[region] = PictureScores(*torch.stack(values).nanmean(dim=0).cpu().numpy(), frames=len(values))
    return out


def mask_overlap(drawn: Bool[Tensor, "t h w"], people: Bool[Tensor, "t h w"], others: Bool[Tensor, "t h w"]) -> float:
    """Intersection over union of drawn and true people, the mean over the frames with true people; pixels of ``others`` do not count.

    A frame without true people has no people score either: posekit misses a person now and then, and that is not the model's fault.
    """
    drawn = drawn & ~others
    overlap: Tensor = (drawn & people).sum(dim=(1, 2)) / (drawn | people).sum(dim=(1, 2)).double()
    return float(overlap[people.any(dim=(1, 2))].mean())


def score_scene(
    scene: Scene,
    held_out: tuple[str, ...],
    folder: Path,
    *,
    seed: int,
    models: tuple[DrawnClip, DrawnClip] | None = None,
    clean_room: Callable[[str, Float32[Tensor, "3 3"], Float32[Tensor, "4 4"]], UInt8[Tensor, "h w 3"]] | None = None,
    only: str | None = None,
    field_of_view: tuple[float, float] = (1.0, 1.0),
) -> Report:
    """Score the baselines, and the pipeline when it gives its models, on the held-out cameras.

    With models, the middle frame of each scored camera goes to ``<folder>/<camera>.jpg``: the truth, and beside it ours, then
    ours over the clean room.

    Args:
        scene: The scene; ``scene.window`` is what gets scored.
        held_out: The held-out cameras.
        folder: The scorer's own folder for this scene.
        seed: The seed of the run, for the report.
        models: Room and people joined, and the people alone, both over ``scene.window``. The second one gives the drawn
            people for ``mask_iou``: in the joined model nothing tells a person from the wall. It draws them without the
            room, so what the room hides wrongly shows in the colour scores only.
        clean_room: Name, lens and pose of a camera to its cleaned picture of the room, called once per scored camera. It never
            gets a picture of that camera. The people alone are drawn over it.
        only: Score this one of the held-out cameras. The others still help to find the people: with fewer cameras posekit
            loses some of them. Default: score all.
        field_of_view: The centred part of the width and of the height that gets scored, in the truth and in every method's picture.

    Returns:
        The report. What the pipeline did (its commit, its people, the seconds of its stages) is the caller's to fill in.
    """
    begin: float = time.perf_counter()
    truth: Truth = read_truth(scene, held_out, folder)
    masked: float = time.perf_counter()
    clip: MultiViewClip = truth.clip
    frames: int = len(clip.frame_indices)
    metrics = Metrics(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    device: torch.device = metrics.device
    raft = raft_large(weights=Raft_Large_Weights.DEFAULT, progress=False).eval().to(device)
    cameras = camera_config(clip.world_T_cam, raster_clip(clip).K, clip.sizes, device)
    if models is not None and any(model.num_frames != frames for model in models):
        raise ValueError(f"{scene.name}: the models have {[model.num_frames for model in models]} frames, the window has {frames}")
    ours: tuple[Method, ...] = () if models is None else ("ours",) if clean_room is None else ("ours", "ours_clean_room")
    methods: tuple[Method, ...] = (*ours, "nearest_camera", "mean_colour")
    inputs: range = range(truth.held_out, len(clip.camera_names))
    flat: Float32[Tensor, "t 3"] = torch.stack([(clip.frames[c].sum(dim=(1, 2), dtype=torch.float64) / clip.valid[c].sum() / 255.0).float() for c in inputs]).mean(dim=0)
    angles: Float64[ndarray, "c c"] = angles_around(clip.world_T_cam, truth.centre)
    width, height = clip.sizes[0]
    left, top = round(width * (1.0 - field_of_view[0]) / 2), round(height * (1.0 - field_of_view[1]) / 2)
    seen: tuple[slice, slice, slice] = (slice(None), slice(top, height - top), slice(left, width - left))
    scores: list[Score] = []
    for camera, name in enumerate(held_out):
        if only not in (None, name):
            continue
        nearest: int = min(inputs, key=lambda c: angles[camera, c])
        people: Bool[Tensor, "t h w"] = truth.people.mask(camera, truth.people.people)
        room: Float32[Tensor, "h w 3"] | None = None
        if models is not None and clean_room is not None:
            room = clean_room(name, clip.K[camera], clip.world_T_cam[camera]).to(device).float() / 255.0

        # The people alone in every frame: they go over the clean room, and their opacity is the drawn mask.
        figures: list[tuple[Tensor, Tensor]] = [] if models is None else [models[1].render(cameras, camera, frame, near_m=NEAR_M) for frame in range(frames)]

        def pictures(frame: int, camera: int = camera, nearest: int = nearest, room: Tensor | None = room, figures: list[tuple[Tensor, Tensor]] = figures) -> Float32[Tensor, "methods h w 3"]:
            near: Float32[Tensor, "h w 3"] = clip.frames[nearest][frame].to(device).float() / 255.0
            drawn: list[Tensor] = [] if models is None else [models[0].render(cameras, camera, frame, near_m=NEAR_M)[0]]
            if room is not None:
                rgb, opacity = figures[frame]
                drawn.append(rgb + (1.0 - opacity) * room)
            return torch.stack([*drawn, near, flat[frame].to(device).expand_as(near)])

        by_region: dict[Region, PictureScores] = score_pictures(
            metrics,
            pictures,
            clip.frames[camera],
            clip.valid[camera],
            [mask_box(mask) for mask in people],
            flow_to_previous(raft, clip.frames[camera], device),
            (left, top, width - left, height - top),
        )
        overlap: float | None = None
        if models is not None:
            alpha: Tensor = torch.stack([opacity[..., 0].cpu() for _, opacity in figures])
            overlap = mask_overlap((alpha > MASK_THRESHOLD)[seen], people[seen], (truth.people.mask(camera) & ~people)[seen])
            middle: int = frames // 2
            drawn: UInt8[Tensor, "ours h w 3"] = (pictures(middle)[: len(ours)] * 255.0).round().to(torch.uint8).cpu()
            row: UInt8[Tensor, "h w2 3"] = torch.cat([picture[seen[1:]] for picture in (clip.frames[camera][middle], *drawn)], dim=1)
            cv2.imwrite(str(folder / f"{name.replace('/', '_')}.jpg"), row.numpy()[..., ::-1])
        for region, values in by_region.items():
            for slot, method in enumerate(methods):
                scores.append(
                    Score(
                        camera=name,
                        method=method,
                        region=region,
                        psnr=float(values.psnr[slot]),
                        ssim=float(values.ssim[slot]),
                        lpips=float(values.lpips[slot]),
                        frames=values.frames,
                        mask_iou=overlap if method in ours and region == "people" else None,
                        warp_l2=None if np.isnan(values.warp_l2[slot]) else float(values.warp_l2[slot]),
                        nearest_input=clip.camera_names[nearest],
                        angle_deg=float(angles[camera, nearest]),
                        distance_m=float(torch.linalg.norm(clip.world_T_cam[camera, :3, 3] - clip.world_T_cam[nearest, :3, 3])),
                    )
                )
    return Report(
        scene=scene.name,
        commit="",
        seed=seed,
        frames=frames,
        size_wh=clip.sizes[0],
        people=(),
        left_out={},
        seconds={"score_truth": masked - begin, "score": time.perf_counter() - masked},
        scores=tuple(scores),
    )
