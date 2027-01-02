"""The clip: a few fixed cameras of an exoego:v2 segment as undistorted, scaled frames, in memory and as a small recording.

The clip recording holds the input cameras only, and every later stage reads its pictures from nothing else: those of a
held-out camera cannot reach them. One stage also gets the positions of all cameras (``camera_positions``). The scorer reads the held-out cameras with the same ``read_cameras``, straight from the source, so scores compare
with the original pixels and not with the clip's H.264 copy.

Intrinsics in this package have pixel centres at integers (OpenCV, ``open4dgs.catalog_clip``).
"""

import dataclasses
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pyarrow as pa
import torch
from dataforge import schema
from dataforge.logging_toolkit import log_camera_node, log_rig_node, log_video_stream
from einops import rearrange
from jaxtyping import Float32, Float64, Int64, UInt8
from monopriors.models.rig_depth.undistort import DistortedCamera, UndistortedRigViews, undistort_rig_views
from numpy import ndarray
from open4dgs.catalog_clip import FRAME_TIMELINE, MultiViewClip, fit_max_side, read_catalog_clip, resample_frames, scale_intrinsics, valid_mask
from open4dgs.splat_export import up_view_coordinates
from posekit.apis.multiview_people import pick_cameras
from posekit.multiview_people.clip import ClipSource, segment_cameras
from rerun import AnyValues
from serde import coerce, serde
from simplecv.camera_orient_utils import focus_of_attention
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters
from simplecv.catalog_calibration import CatalogCameraCalibration, read_camera_calibration
from simplecv.catalog_layers import LocalSegment, atomic_recording, serve_local_segment
from simplecv.catalog_video_decode import PrefetchedChunks
from simplecv.catalog_video_reader import CatalogVideoReader, select_decode_device
from simplecv.video_encoder import encode_h264
from torch import Tensor

from studiorecon.contract import CLIP_LAYER, layer_file

DATASET: str = "studiorecon"
"""Dataset of the private catalog that serves a clip and its layers to a stage."""
NEAR_M: float = 0.3
"""Nothing nearer to a camera is drawn: its housing and the head of its stand. The other cameras see them, so they are in the
model, and a picture from inside them is black."""
DECODE_CHUNK: int = 16
"""Frames per camera and decoder call."""
HALF_PIXEL: Float64[ndarray, "3 3"] = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]])
"""Added to an intrinsics matrix with pixel centres at integers, it gives the one with the first centre at 0.5."""


def raster_clip(clip: MultiViewClip) -> MultiViewClip:
    """The clip for the rasterizer, which puts the first pixel centre at 0.5."""
    return dataclasses.replace(clip, K=clip.K + torch.from_numpy(HALF_PIXEL).float())


def rig_focus(world_T_cam: Float64[ndarray, "c 4 4"]) -> Float64[ndarray, "3"]:
    """The point that OpenCV cameras look at (``focus_of_attention`` takes OpenGL ones, which look along -z)."""
    return focus_of_attention(world_T_cam * np.array([1.0, -1.0, -1.0, 1.0]), world_T_cam[:, :3, 3].mean(axis=0))


@serde(type_check=coerce, deny_unknown_fields=True)
@dataclasses.dataclass(frozen=True, slots=True)
class Scene:
    """One recording and what the pipeline may use of it. Frame ranges are ``frame_index`` values, the end excluded."""

    name: str
    """Short name; the outputs go to a folder of this name."""
    rrd: Path
    """Base recording of the exoego:v2 segment."""
    cameras: tuple[str, ...]
    """Input cameras, e.g. ``rig_01/cam_00``: fixed, synchronized and of one image size."""
    frames: tuple[int, int]
    """Frames of the masks and the room."""
    window: tuple[int, int]
    """Frames of the people; inside ``frames``."""
    people: int | None = None
    """People in view, bystanders included, when known. After a change, delete the scene folder's ``people_masks``."""
    max_side: int = 960
    """Longer side of the images, pixels."""
    caption: str = "A photo of an indoor room interior."
    """What the room looks like, for the generator of the views (``generated_room``) and for ``clean_up``: the generator's model was trained with about 300 words."""

    def __post_init__(self) -> None:
        if len(set(self.cameras)) != len(self.cameras) or len(self.cameras) < 2:
            raise ValueError(f"{self.name}: needs two or more different cameras, got {self.cameras}")
        if not self.frames[0] <= self.window[0] < self.window[1] <= self.frames[1]:
            raise ValueError(f"{self.name}: the window {self.window} is not inside the frames {self.frames}")


@dataclasses.dataclass(frozen=True, slots=True)
class CameraFrames:
    """Undistorted, scaled frames of some cameras, with their clock."""

    clip: MultiViewClip
    """Frames on the CPU; ``valid`` marks the pixels that the source image covers."""
    segment: str
    """The source segment."""
    times_ns: Int64[ndarray, " frames"]
    """``video_time`` of each frame, from the first camera."""


def _distorted_camera(calibration: CatalogCameraCalibration) -> DistortedCamera:
    """The catalog's lens for ``undistort_rig_views``, which puts the first pixel centre at 0.5."""
    intrinsics: Intrinsics = calibration.pinhole.intrinsics
    k_matrix: Float64[ndarray, "3 3"] = np.asarray(intrinsics.k_matrix, dtype=np.float64) + HALF_PIXEL
    if calibration.distortion is None:
        return DistortedCamera(k_matrix, intrinsics.width, intrinsics.height)
    model: str = calibration.distortion.model
    coefficients: Float64[ndarray, " n"] = calibration.distortion.coefficients
    if model == "brown_conrady":
        # Logged in OpenCV's order, but OpenCV takes 4, 5, 8, 12 or 14 of them.
        return DistortedCamera(k_matrix, intrinsics.width, intrinsics.height, "brown_conrady", np.pad(coefficients, (0, 14 - len(coefficients))))
    if model == "kannala_brandt" and not np.any(coefficients[4:]):
        return DistortedCamera(k_matrix, intrinsics.width, intrinsics.height, "kannala_brandt", coefficients[:4])
    raise ValueError(f"{calibration.pinhole.name}: cannot undistort the lens {model} {coefficients.tolist()}")


def read_cameras(rrd: Path, cameras: tuple[str, ...], frames: tuple[int, int], max_side: int) -> CameraFrames:
    """Decode, undistort and scale ``cameras`` of a segment over ``frames`` (``frame_index``, the end excluded).

    Raises:
        ValueError: If a camera moves, is not synchronized with the others, has another image size or lacks a frame.
    """
    device: torch.device = torch.device(select_decode_device())
    with serve_local_segment(rrd, {}, dataset=DATASET) as local:
        source: ClipSource = ClipSource.open(local.dataset, local.segment, pick_cameras(local.dataset, local.segment, cameras))
        if any(path is not None for path in source.poses):
            raise ValueError(f"{local.segment}: a camera of {cameras} is on a moving rig")
        wanted: Int64[ndarray, " t"] = np.arange(*frames, dtype=np.int64)
        rows: Int64[ndarray, " t"] = np.searchsorted(np.asarray(source.clocks["frame_index"][0].times), wanted).astype(np.int64)
        for name, stream in zip(cameras, source.clocks["frame_index"], strict=True):
            numbers: Int64[ndarray, " n"] = np.asarray(stream.times, dtype=np.int64)
            if rows[-1] >= len(numbers) or not np.array_equal(numbers[rows], wanted):
                raise ValueError(f"{local.segment}: {name} does not hold all of the frames {frames[0]} to {frames[1] - 1}; it has {numbers[0]} to {numbers[-1]}")
        sizes: set[tuple[int, int]] = {(c.pinhole.intrinsics.width, c.pinhole.intrinsics.height) for c in source.calibrations}
        if len(sizes) != 1:
            raise ValueError(f"{local.segment}: the cameras have different image sizes {sorted(sizes)}")
        stored_wh: tuple[int, int] = sizes.pop()
        width, height = fit_max_side(*stored_wh, max_side)
        target_wh: tuple[int, int] = (width // 2 * 2, height // 2 * 2)  # H.264 4:2:0 takes even sides
        # The images are not needed for the maps; one zero frame per camera states their size.
        views: UndistortedRigViews = undistort_rig_views(
            np.zeros((len(cameras), stored_wh[1], stored_wh[0], 3), dtype=np.uint8), [_distorted_camera(c) for c in source.calibrations]
        )
        maps: Float32[ndarray, "c h w 2"] = np.stack([views.map_x, views.map_y], axis=-1)
        grids: Float32[Tensor, "c h w 2"] = torch.from_numpy((maps + 0.5) / np.array(stored_wh, dtype=np.float32) * 2.0 - 1.0).to(device)
        out: list[UInt8[Tensor, "t h w 3"]] = [torch.empty((len(wanted), target_wh[1], target_wh[0], 3), dtype=torch.uint8) for _ in cameras]
        chunks: list[list[int]] = [rows[i : i + DECODE_CHUNK].tolist() for i in range(0, len(rows), DECODE_CHUNK)]
        reader = CatalogVideoReader(source.dataset, source.segment, source.streams, source.timeline)
        for part, batches in enumerate(PrefetchedChunks(reader, chunks, str(device))):
            start: int = part * DECODE_CHUNK
            for camera, batch in enumerate(batches):
                scaled: UInt8[Tensor, "n 3 h w"] = resample_frames(rearrange(batch, "n h w c -> n c h w"), grids[camera : camera + 1], target_wh)
                out[camera][start : start + len(batch)] = rearrange(scaled, "n c h w -> n h w c").cpu()
        return CameraFrames(
            clip=MultiViewClip(
                camera_names=cameras,
                frames=tuple(out),
                valid=tuple(valid_mask(grid[None], stored_wh, target_wh) for grid in grids),
                K=torch.from_numpy(np.stack([scale_intrinsics(k - HALF_PIXEL, stored_wh, target_wh) for k in views.k_pinhole]).astype(np.float32)),
                world_T_cam=torch.from_numpy(
                    np.stack([np.asarray(c.pinhole.extrinsics.world_T_cam) for c in source.calibrations]).astype(np.float32)
                ),
                fps=1e9 / float(np.median(np.diff(source.streams[0].t_ns))),
                frame_indices=torch.from_numpy(wanted),
                people=None,
            ),
            segment=local.segment,
            times_ns=np.asarray(source.streams[0].t_ns, dtype=np.int64)[rows],
        )


def camera_positions(rrd: Path) -> Float64[ndarray, "n 3"]:
    """Where all fixed cameras of a segment stand, in the world of the calibration. Reads no picture."""
    with serve_local_segment(rrd, {}, dataset=DATASET) as local:
        entities: list[str] = [camera.transform_entity for camera in segment_cameras(local.dataset, local.segment) if not camera.rig_is_moving]
        cameras: dict[str, PinholeParameters] = read_camera_calibration(local.dataset, local.segment, entities)
    return np.stack([np.asarray(cameras[entity].extrinsics.world_T_cam, dtype=np.float64)[:3, 3] for entity in entities])


def write_clip(path: Path, source: CameraFrames) -> None:
    """Write the cameras as an exoego:v2 recording under the source's segment id: pinholes without a lens, H.264 videos."""
    clip: MultiViewClip = source.clip
    device: str = select_decode_device()
    with (
        tempfile.TemporaryDirectory(prefix="studiorecon-clip-") as scratch,
        atomic_recording(path, application_id="studiorecon", recording_id=source.segment) as recording,
    ):
        recording.log("/world", up_view_coordinates(clip.world_T_cam.numpy()), static=True)
        recording.send_property("capture", AnyValues(fps=clip.fps))
        for name, frames, k_matrix, world_T_cam in zip(clip.camera_names, clip.frames, clip.K.numpy(), clip.world_T_cam.numpy(), strict=True):
            rig, cam = (int(part.rpartition("_")[2]) for part in name.split("/"))
            camera = PinholeParameters(
                name=name,
                intrinsics=Intrinsics(camera_conventions="RDF", k_matrix=k_matrix.astype(np.float64), width=frames.shape[2], height=frames.shape[1]),
                extrinsics=Extrinsics(world_R_cam=world_T_cam[:3, :3].astype(np.float64), world_t_cam=world_T_cam[:3, 3].astype(np.float64)),
            )
            log_rig_node(recording, rig, reference=None, num_cameras=1, name=name, kind="exo")
            log_camera_node(recording, rig, cam, camera, name=name, kind="rgb", image_plane_distance=0.3)
            video: Path = encode_h264(rearrange(frames, "t h w c -> t c h w").to(device), clip.fps, Path(scratch) / f"{rig}_{cam}.mp4", cpu_threads=4)
            log_video_stream(recording, video, schema.video_path(rig, cam), times_ns=source.times_ns, frame_indices=clip.frame_indices.numpy())


@contextmanager
def serve_clip(folder: Path, layers: tuple[str, ...] = ()) -> Generator[LocalSegment]:
    """Serve a scene folder's clip and the named layers of it on a private catalog."""
    clips: list[Path] = sorted((folder / CLIP_LAYER).glob("*.rrd"))
    if len(clips) != 1:
        raise ValueError(f"{folder} must hold one clip, it has {[path.name for path in clips]}")
    with serve_local_segment(clips[0], {layer: layer_file(folder, layer, clips[0].stem) for layer in layers}, dataset=DATASET) as local:
        yield local


def clip_frames(local: LocalSegment) -> tuple[int, int]:
    """The ``frame_index`` range of a served clip, the end excluded."""
    ranges: pa.Table = local.dataset.filter_segments(local.segment).get_index_ranges().to_arrow_table()
    return ranges[f"{FRAME_TIMELINE}:start"][0].as_py(), ranges[f"{FRAME_TIMELINE}:end"][0].as_py() + 1


def check_clip(folder: Path, cameras: tuple[str, ...], frames: tuple[int, int], size_wh: tuple[int, int]) -> None:
    """Refuse a scene folder whose clip was made for other cameras, frames or another image size.

    Raises:
        ValueError: If one of them differs, or the folder holds no clip.
    """
    with serve_clip(folder) as local:
        held: tuple[int, int] = clip_frames(local)
        source: ClipSource = ClipSource.open(local.dataset, local.segment, pick_cameras(local.dataset, local.segment, ()))
    held_cameras: list[str] = [camera.name for camera in source.cameras]
    held_size: tuple[int, int] = (source.calibrations[0].pinhole.intrinsics.width, source.calibrations[0].pinhole.intrinsics.height)
    if (set(held_cameras), held, held_size) != (set(cameras), frames, size_wh):
        raise ValueError(
            f"{folder} holds a clip of {sorted(held_cameras)}, frames {held}, size {held_size}, "
            f"not of {sorted(cameras)}, frames {frames}, size {size_wh}: delete the folder or use another one"
        )


def read_clip(local: LocalSegment, frames: tuple[int, int], *, step: int = 1) -> MultiViewClip:
    """Every ``step``-th frame of a served clip."""
    return read_catalog_clip(local.url, DATASET, local.segment, frames[0], len(range(frames[0], frames[1], step)), frame_step=step)


def layer_rows(local: LocalSegment, clip: MultiViewClip, entities: str) -> pa.Table:
    """What a served layer holds of some entities, one row per frame of the clip.

    Raises:
        ValueError: If one of the frames is missing.
    """
    table: pa.Table = local.dataset.filter_segments(local.segment).filter_contents(entities).reader(index=FRAME_TIMELINE).to_arrow_table()
    wanted: Int64[ndarray, " frames"] = clip.frame_indices.numpy()
    held: Int64[ndarray, " rows"] = table.column(FRAME_TIMELINE).to_numpy().astype(np.int64)
    missing: list[int] = np.setdiff1d(wanted, held).tolist()
    if missing:
        raise ValueError(f"{local.segment}: nothing in {entities} at the frames {missing}")
    return table.take(np.searchsorted(held, wanted))
