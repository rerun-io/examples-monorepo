"""The clip: a few fixed cameras of an exoego:v2 segment as undistorted, scaled frames, in memory and as a small recording.

The clip recording holds the input cameras only, and every later stage reads its pictures from nothing else: those of a
held-out camera cannot reach them. One stage also gets the positions of all cameras (``camera_positions``). The scorer reads the held-out cameras with the same ``read_cameras``, straight from the source, so scores compare
with the original pixels and not with the clip's H.264 copy.

Intrinsics in this package have pixel centres at integers (OpenCV, ``open4dgs.catalog_clip``).
"""

import dataclasses
import re
import tempfile
from collections.abc import Iterator, Sequence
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
from rerun import AnyValues, RecordingStream
from serde import coerce, serde
from simplecv.camera_orient_utils import focus_of_attention
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters
from simplecv.catalog_calibration import CatalogCameraCalibration, read_camera_calibration
from simplecv.catalog_layers import LocalSegment, atomic_recording, serve_local_segment
from simplecv.catalog_video_decode import PrefetchedChunks
from simplecv.catalog_video_reader import CatalogVideoReader, select_decode_device
from simplecv.video_encoder import encode_h264
from torch import Tensor

CLIP_LAYER: str = "clip"
"""The clip recording's name; it is the base of the layers that the other stages write."""
DATASET: str = "studiorecon"
"""Dataset of the private catalog that serves a clip and its layers to a stage."""
DECODE_CHUNK: int = 16
"""Frames per camera and decoder call."""
HALF_PIXEL: Float64[ndarray, "3 3"] = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0]])
"""Added to an intrinsics matrix with pixel centres at integers, it gives the one with the first centre at 0.5."""



def rig_focus(world_T_cam: Float64[ndarray, "c 4 4"]) -> Float64[ndarray, "3"]:
    """The point that OpenCV cameras look at (``focus_of_attention`` takes OpenGL ones, which look along -z)."""
    return focus_of_attention(world_T_cam * np.array([1.0, -1.0, -1.0, 1.0]), world_T_cam[:, :3, 3].mean(axis=0))


@serde(type_check=coerce, deny_unknown_fields=True)
@dataclasses.dataclass(frozen=True, slots=True)
class NovelView:
    """A camera to draw the finished scene from (``novel_views``); no picture of it is ever read."""

    name: str
    """``rig_NN/cam_MM``: a camera of the recording, or any other number with ``K`` and ``world_T_cam``."""
    K: list[list[float]] | None = None
    """3x3 lens without distortion for pictures of the clip's size, pixel centres at integers. Default: that of the recording's camera."""
    world_T_cam: list[list[float]] | None = None
    """4x4 pose, OpenCV axes, metres. Default: that of the recording's camera."""

    def __post_init__(self) -> None:
        if re.fullmatch(r"rig_\d+/cam_\d+", self.name) is None:
            raise ValueError(f"{self.name}: a camera to draw is named rig_NN/cam_MM")
        if (self.K is None) != (self.world_T_cam is None):
            raise ValueError(f"{self.name}: give both K and world_T_cam, or neither")
        if self.K is not None and self.world_T_cam is not None and (np.shape(self.K), np.shape(self.world_T_cam)) != ((3, 3), (4, 4)):
            raise ValueError(f"{self.name}: K must be 3x3 and world_T_cam 4x4")


@dataclasses.dataclass(frozen=True, slots=True)
class ViewCamera:
    """Pose and lens of a camera to draw."""

    name: str
    """``rig_NN/cam_MM``."""
    lens: Float64[ndarray, "3 3"]
    """For pictures of the clip's size, pixel centres at integers."""
    pose: Float64[ndarray, "4 4"]
    """world_T_cam, OpenCV axes, metres."""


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
    novel_views: tuple[NovelView, ...] = ()
    """The cameras that the stage ``novel_views`` draws from. They have nothing to do with the scorer's held-out cameras."""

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
        stored_wh, target_wh, views = _undistortion(source, max_side)
        lenses: list[ViewCamera] = _view_cameras(source, cameras, stored_wh, target_wh, views)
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
                K=torch.from_numpy(np.stack([camera.lens for camera in lenses]).astype(np.float32)),
                world_T_cam=torch.from_numpy(np.stack([camera.pose for camera in lenses]).astype(np.float32)),
                fps=1e9 / float(np.median(np.diff(source.streams[0].t_ns))),
                frame_indices=torch.from_numpy(wanted),
                people=None,
            ),
            segment=local.segment,
            times_ns=np.asarray(source.streams[0].t_ns, dtype=np.int64)[rows],
        )


def _undistortion(source: ClipSource, max_side: int) -> tuple[tuple[int, int], tuple[int, int], UndistortedRigViews]:
    """The stored image size, the size of our pictures, and the lenses and maps without distortion.

    Raises:
        ValueError: If the cameras have different image sizes.
    """
    sizes: set[tuple[int, int]] = {(c.pinhole.intrinsics.width, c.pinhole.intrinsics.height) for c in source.calibrations}
    if len(sizes) != 1:
        raise ValueError(f"{source.segment}: the cameras have different image sizes {sorted(sizes)}")
    stored_wh: tuple[int, int] = sizes.pop()
    width, height = fit_max_side(*stored_wh, max_side)
    # The images are not needed for the maps; one zero frame per camera states their size.
    views: UndistortedRigViews = undistort_rig_views(
        np.zeros((len(source.calibrations), stored_wh[1], stored_wh[0], 3), dtype=np.uint8), [_distorted_camera(c) for c in source.calibrations]
    )
    return stored_wh, (width // 2 * 2, height // 2 * 2), views  # H.264 4:2:0 takes even sides


def _view_cameras(
    source: ClipSource, names: Sequence[str], stored_wh: tuple[int, int], target_wh: tuple[int, int], views: UndistortedRigViews
) -> list[ViewCamera]:
    """Lens and pose of every camera for our pictures."""
    return [
        ViewCamera(name, scale_intrinsics(k - HALF_PIXEL, stored_wh, target_wh), np.asarray(calibration.pinhole.extrinsics.world_T_cam, dtype=np.float64))
        for name, k, calibration in zip(names, views.k_pinhole, source.calibrations, strict=True)
    ]


def read_lenses(rrd: Path, cameras: tuple[str, ...], max_side: int) -> list[ViewCamera]:
    """The cameras of ``read_cameras`` without their pictures: nothing is decoded."""
    with serve_local_segment(rrd, {}, dataset=DATASET) as local:
        source: ClipSource = ClipSource.open(local.dataset, local.segment, pick_cameras(local.dataset, local.segment, cameras))
        stored_wh, target_wh, views = _undistortion(source, max_side)
        return _view_cameras(source, cameras, stored_wh, target_wh, views)


def view_cameras(scene: Scene) -> list[ViewCamera]:
    """The cameras that ``novel_views`` of a scene names, in its order; the calibration of the recording fills in what the scene leaves out."""
    named: tuple[str, ...] = tuple(view.name for view in scene.novel_views if view.K is None)
    known: dict[str, ViewCamera] = {camera.name: camera for camera in read_lenses(scene.rrd, named, scene.max_side)} if named else {}
    return [
        known[view.name] if view.K is None else ViewCamera(view.name, np.array(view.K, dtype=np.float64), np.array(view.world_T_cam, dtype=np.float64))
        for view in scene.novel_views
    ]


def camera_positions(rrd: Path) -> Float64[ndarray, "n 3"]:
    """Where all fixed cameras of a segment stand, in the world of the calibration. Reads no picture."""
    with serve_local_segment(rrd, {}, dataset=DATASET) as local:
        entities: list[str] = [camera.transform_entity for camera in segment_cameras(local.dataset, local.segment) if not camera.rig_is_moving]
        cameras: dict[str, PinholeParameters] = read_camera_calibration(local.dataset, local.segment, entities)
    return np.stack([np.asarray(cameras[entity].extrinsics.world_T_cam, dtype=np.float64)[:3, 3] for entity in entities])


def write_clip(path: Path, source: CameraFrames) -> None:
    """Write the cameras as an exoego:v2 recording under the source's segment id: pinholes without a lens, H.264 videos."""
    clip: MultiViewClip = source.clip
    with atomic_recording(path, application_id="studiorecon", recording_id=source.segment) as recording:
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
            log_frames(recording, frames, clip.fps, schema.video_path(rig, cam), source.times_ns, clip.frame_indices.numpy())


def log_frames(
    recording: RecordingStream, frames: UInt8[Tensor, "t h w 3"], fps: float, entity: str, times_ns: Int64[ndarray, " t"], frame_indices: Int64[ndarray, " t"]
) -> None:
    """Pictures as an H.264 video stream on both timelines of the clip."""
    with tempfile.TemporaryDirectory(prefix="studiorecon-video-") as scratch:
        video: Path = encode_h264(rearrange(frames, "t h w c -> t c h w").to(select_decode_device()), fps, Path(scratch) / "video.mp4", cpu_threads=4)
        log_video_stream(recording, video, entity, times_ns=times_ns, frame_indices=frame_indices)


def layer_file(folder: Path, layer: str, segment: str) -> Path:
    """Where a scene folder holds one layer of its segment."""
    return folder / layer / f"{segment}.rrd"


@contextmanager
def serve_clip(folder: Path, layers: tuple[str, ...] = ()) -> Iterator[LocalSegment]:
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
        clip: MultiViewClip = read_clip(local, (held[0], held[0] + 1))
    if (set(clip.camera_names), held, clip.sizes[0]) != (set(cameras), frames, size_wh):
        raise ValueError(
            f"{folder} holds a clip of {sorted(clip.camera_names)}, frames {held}, size {clip.sizes[0]}, "
            f"not of {sorted(cameras)}, frames {frames}, size {size_wh}: delete the folder or use another one"
        )


def read_clip(local: LocalSegment, frames: tuple[int, int], *, step: int = 1) -> MultiViewClip:
    """Every ``step``-th frame of a served clip."""
    return read_catalog_clip(local.url, DATASET, local.segment, frames[0], len(range(frames[0], frames[1], step)), frame_step=step)
