"""Log ViewNeXt inputs, camera trajectories, rendered stills, and videos into Rerun."""

import functools
import importlib.util
import re
from pathlib import Path
from types import ModuleType

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Float64, Int
from numpy import ndarray
from PIL import Image
from serde.json import from_json
from simplecv.rerun_log_utils import log_video

from viewnext_rerun.records import CamerasPayload
from viewnext_rerun.studio import Mode, space_dir

IMAGE_PLANE_DISTANCE: float = 0.25
"""Visual frustum depth for logged pinhole cameras, metres."""


def make_pinhole(
    intrinsics_33: Float64[ndarray, "3 3"],
    width: int,
    height: int,
    *,
    image_plane_distance: float = IMAGE_PLANE_DISTANCE,
) -> rr.Pinhole:
    """Build a Rerun pinhole archetype from a 3x3 pixel intrinsics matrix.

    Args:
        intrinsics_33: Camera intrinsics matrix with shape ``(3, 3)``.
        width: Image width in pixels.
        height: Image height in pixels.
        image_plane_distance: Frustum plane depth in metres.

    Returns:
        Configured ``rr.Pinhole`` archetype.
    """
    focal_xy: tuple[float, float] = (float(intrinsics_33[0, 0]), float(intrinsics_33[1, 1]))
    principal_xy: tuple[float, float] = (float(intrinsics_33[0, 2]), float(intrinsics_33[1, 2]))
    return rr.Pinhole(
        focal_length=focal_xy,
        principal_point=principal_xy,
        width=width,
        height=height,
        image_plane_distance=image_plane_distance,
        camera_xyz=rr.ViewCoordinates.RDF,
    )


def log_camera_pose(
    entity_path: str,
    world_T_cam: Float64[ndarray, "4 4"],
    intrinsics_33: Float64[ndarray, "3 3"],
    width: int,
    height: int,
    *,
    static: bool,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Log camera extrinsics (world_T_cam) and pinhole intrinsics at ``entity_path``.

    Args:
        entity_path: Rerun entity path for the camera transform.
        world_T_cam: OpenCV camera-to-world 4x4 transform matrix.
        intrinsics_33: Pixel intrinsics 3x3 matrix.
        width: Image width in pixels.
        height: Image height in pixels.
        static: Whether the transform and intrinsics are static across timelines.
        recording: Target Rerun recording stream.
    """
    rotation: Float64[ndarray, "3 3"] = world_T_cam[:3, :3]
    translation: Float64[ndarray, "3"] = world_T_cam[:3, 3]
    rr.log(entity_path, rr.Transform3D(translation=translation, mat3x3=rotation), static=static, recording=recording)
    rr.log(f"{entity_path}/pinhole", make_pinhole(intrinsics_33, width, height), static=static, recording=recording)


def image_media_type(blob: bytes) -> rr.components.MediaType:
    """PNG or JPEG from the magic bytes: the inputs keep the template's bytes under a `.jpg` name."""
    if blob.startswith(b"\x89PNG\r\n\x1a\n"):
        return rr.MediaType.PNG
    if blob.startswith(b"\xff\xd8\xff"):
        return rr.MediaType.JPEG
    raise ValueError(f"neither PNG nor JPEG (first bytes {blob[:8]!r})")


@functools.cache
def _space_cameras() -> ModuleType:
    """The Space's `viewnext/cameras.py` (numpy only), for the camera mapping the server renders with."""
    spec = importlib.util.spec_from_file_location("viewnext_space_cameras", space_dir() / "viewnext" / "cameras.py")
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canvas_intrinsics(intrinsics_33: Float64[ndarray, "3 3"], width: int, height: int, canvas_wh: tuple[int, int]) -> Float64[ndarray, "3 3"]:
    """`intrinsics_33` of a `width` x `height` path camera on the canvas the Space renders it at.

    The Space cover-resizes and centre-crops the path camera to its canvas (`viewnext.cameras.cover_K`), so a 4:3
    path at 1024x768 renders at 640x480 for 480p, and a 16:9 path at 1280x720 loses 10 px a side at 832x480.
    """
    return np.asarray(_space_cameras().cover_K(intrinsics_33, width, height, *canvas_wh), dtype=np.float64)


def default_blueprint(mode: Mode) -> rrb.BlueprintLike:
    """Create the default 3D-scene + rendered-view layout for ViewNeXt runs.

    Args:
        mode: Render mode (``image`` or ``video``).

    Returns:
        Rerun blueprint pairing the 3D camera frustums with the rendered target view.
    """
    target_origin: str = "/world/target/pinhole/video" if mode == "video" else "/world/target/pinhole"
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="/world", name="3D Scene"),
            rrb.Spatial2DView(origin=target_origin, name="Rendered View"),
            column_shares=[1, 1],
        ),
        rrb.TimePanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
    )


def log_run(
    out_dir: Path,
    *,
    mode: Mode,
    prompt: str | None = None,
    recording: rr.RecordingStream | None = None,
    send_blueprint: bool = True,
) -> int:
    """Log inputs, camera trajectory, prompt, and rendered stills/video from ``out_dir`` to Rerun.

    Args:
        out_dir: Directory containing ``cameras.json``, ``input-*.jpg``, and ``view-*.jpg`` or ``video.mp4``.
        mode: Render mode (``image`` or ``video``).
        prompt: Optional scene prompt or generated caption to log under ``/prompt``.
        recording: Target Rerun recording stream (uses active thread/global recording if ``None``).
        send_blueprint: Whether to attach :func:`default_blueprint` to the recording.

    Returns:
        Number of rendered frames or stills logged.
    """
    cameras: CamerasPayload = from_json(CamerasPayload, (out_dir / "cameras.json").read_text())
    if send_blueprint:
        rr.send_blueprint(default_blueprint(mode), recording=recording)
    rr.log("world", rr.ViewCoordinates.RDF, static=True, recording=recording)

    if prompt:
        rr.log("prompt", rr.TextDocument(prompt), static=True, recording=recording)

    for idx, inp in enumerate(cameras.inputs):
        world_T_cam: Float64[ndarray, "4 4"] = np.asarray(inp.c2w, dtype=np.float64)
        k_mat: Float64[ndarray, "3 3"] = np.asarray(inp.K, dtype=np.float64)
        entity: str = f"world/inputs/cam_{idx:02d}"
        log_camera_pose(entity, world_T_cam, k_mat, inp.width, inp.height, static=True, recording=recording)
        input_path: Path = out_dir / f"input-{idx:02d}.jpg"
        if input_path.is_file():
            blob: bytes = input_path.read_bytes()
            rr.log(f"{entity}/pinhole", rr.EncodedImage(contents=blob, media_type=image_media_type(blob)), static=True, recording=recording)

    target_c2ws: list[Float64[ndarray, "4 4"]] = [np.asarray(m, dtype=np.float64) for m in cameras.targets.path.c2w]
    path_ks: list[Float64[ndarray, "3 3"]] = [np.asarray(k, dtype=np.float64) for k in cameras.targets.path.K]
    path_wh: tuple[int, int] = (cameras.targets.path.width, cameras.targets.path.height)

    if target_c2ws:
        positions: Float64[ndarray, "n 3"] = np.stack([pose[:3, 3] for pose in target_c2ws], axis=0)
        rr.log("world/trajectory", rr.LineStrips3D([positions], colors=[(255, 190, 90)]), static=True, recording=recording)

    # The pinholes take the size of what the server rendered, not the studio's path size (`path_wh`).
    if mode == "video":
        video_path: Path = out_dir / "video.mp4"
        video_info: rr.experimental.Mp4Info = rr.experimental.Mp4Reader(video_path).info()
        canvas_wh: tuple[int, int] = (video_info.width, video_info.height)
        timestamps_ns: Int[ndarray, "num_frames"] = log_video(
            video_source=video_path,
            video_log_path=Path("world/target/pinhole/video"),
            timeline="video_time",
            recording=recording,
        )
        frame_count: int = min(len(timestamps_ns), len(target_c2ws))
        for idx in range(frame_count):
            rr.set_time("video_time", duration=int(timestamps_ns[idx]) * 1e-9, recording=recording)
            rr.set_time("frame_index", sequence=idx, recording=recording)
            k_canvas: Float64[ndarray, "3 3"] = canvas_intrinsics(path_ks[idx], *path_wh, canvas_wh)
            log_camera_pose("world/target", target_c2ws[idx], k_canvas, *canvas_wh, static=False, recording=recording)
        return frame_count

    view_paths: list[Path] = sorted(out_dir.glob("view-*.jpg"))
    count: int = min(len(view_paths), len(target_c2ws))
    for idx in range(count):
        with Image.open(view_paths[idx]) as image:
            view_wh: tuple[int, int] = image.size
        k_view: Float64[ndarray, "3 3"] = canvas_intrinsics(path_ks[idx], *path_wh, view_wh)
        view: rr.EncodedImage = rr.EncodedImage(path=view_paths[idx])
        static_entity: str = f"world/targets/view_{idx:02d}"
        log_camera_pose(static_entity, target_c2ws[idx], k_view, *view_wh, static=True, recording=recording)
        rr.log(f"{static_entity}/pinhole", view, static=True, recording=recording)
        rr.set_time("frame_index", sequence=idx, recording=recording)
        log_camera_pose("world/target", target_c2ws[idx], k_view, *view_wh, static=False, recording=recording)
        rr.log("world/target/pinhole", view, recording=recording)
    return count


def logged_views(rrd: Path) -> list[bytes]:
    """The encoded rendered views that `log_run` stored in `rrd`, in view order."""
    from rerun.chunk import RrdReader

    views: dict[int, bytes] = {}
    for chunk in RrdReader(rrd).stream():
        if (match := re.fullmatch(r"/world/targets/view_(\d+)/pinhole", chunk.entity_path)) is None:
            continue
        batch = chunk.to_record_batch()
        if "EncodedImage:blob" in batch.schema.names:
            views[int(match.group(1))] = batch.column("EncodedImage:blob").flatten().flatten().to_numpy().tobytes()
    return [views[i] for i in sorted(views)]
