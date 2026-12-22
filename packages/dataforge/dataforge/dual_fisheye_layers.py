"""The derived layers of a dual-fisheye base recording: its two lens cameras, the six-face cube rig and the AV1 encode.

A base holds one rig (``dual_fisheye_cube.RIG``) with lens 0 at ``cam_00`` and lens 1 at ``cam_01``, each with a Mei
(Insta360's own clips) or KB4 (Hilti 2026) model. ``cameras_from_recording`` reads them back, ``face_rig`` adds the lens
videos and the six faces with their tables, ``log_face_cameras`` logs the face cameras ``cam_02 .. cam_07`` and
``encode_faces`` their videos, so a layer can be added beside an existing base.
"""

from __future__ import annotations

import contextlib
import functools
import io
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import insta360_io
import numpy as np
import rerun as rr
import rerun.chunk as rrc
import torch
from jaxtyping import Float64, Int64, UInt8
from numpy import ndarray
from simplecv.camera_parameters import MeiParameters
from simplecv.catalog_calibration import CatalogCameraCalibration, read_camera_models_from_store
from simplecv.video_io import bind_cuda_device
from torch import Tensor

from dataforge import dual_fisheye_cube as cube
from dataforge import schema
from dataforge.dual_fisheye_cube import FACE_CAMS, FIRST_FACE_CAM, RIG
from dataforge.dual_fisheye_video import LENS_FPS, BaseLensVideos, lens_pictures, read_base_lens_videos
from dataforge.logging_toolkit import log_video_stream
from dataforge.video_encoding import NVENC_PRESET, nvenc_av1_options, nvenc_slot, work_dir

CUBE_LAYER: str = "cube"
"""The cubemap: six faces per frameset, ``cam_02 .. cam_07`` (Insta360 writes it only under ``--cube``)."""
LENS_BATCH_PIXELS: int = 16 * 1920 * 1920
"""Lens pixels the cube and panorama layers decode, join and encode per step: 16 framesets at 1920, 4 at 3840."""


@dataclass(frozen=True, slots=True)
class LensCameras:
    """The two lens cameras of a base recording as written (float32 statics)."""

    cameras: list[cube.LensProjector]
    """Lens 0 and lens 1."""
    lens_from_rig: list[Float64[ndarray, "4 4"]]
    """``T_lens_imu`` of each lens, as the ``ChildFromParent`` ``Transform3D`` states it."""
    size: tuple[int, int]
    """Lens image width and height."""

    @property
    def lens1_from_lens0(self) -> Float64[ndarray, "3 3"]:
        """Lens 1's rotation from lens 0."""
        return self.lens_from_rig[1][:3, :3] @ self.lens_from_rig[0][:3, :3].T


def cameras_from_recording(base: Path) -> LensCameras:
    """A base recording's ``cam_00`` and ``cam_01``, read through simplecv's calibration decoder: each its Mei or KB4
    model and pose.

    Raises:
        ValueError: If a camera is neither Mei nor four-term KB4, or its statics are missing.
    """
    nodes: list[str] = [schema.cam_path(RIG, cam) for cam in range(2)]
    models: dict[str, CatalogCameraCalibration] = read_camera_models_from_store(rrc.RrdReader(base).store(), nodes, str(base))
    cameras: list[cube.LensProjector] = []
    for node in nodes:
        cal: CatalogCameraCalibration = models[node]
        # The typed model reads either Mei name: gamma from the Pinhole (mei_v6) or from the coefficients (mei_v6_unified,
        # whose Pinhole is the viewer's paraxial focal).
        mei: MeiParameters | None = cal.mei
        if mei is not None:
            cameras.append(insta360_io.MeiCamera(mei.model, mei.gamma_x, mei.gamma_y, mei.cx, mei.cy, mei.sphere_coefficients()))
            continue
        if cal.distortion is None or cal.distortion.model != "kannala_brandt":
            raise ValueError(f"{base}: {node} has neither a Mei nor a KB4 distortion model")
        k1, k2, k3, k4, *further = cal.distortion.coefficients.tolist()  # simplecv writes k1 .. k6, p1, p2
        if any(further):
            raise ValueError(f"{base}: {node} has Kannala-Brandt terms beyond k4 {further}, which the cube's projector does not model")
        k_mat: Float64[ndarray, "3 3"] = np.asarray(cal.pinhole.intrinsics.k_matrix, dtype=np.float64)
        cameras.append(cube.Kb4Camera(fx=float(k_mat[0, 0]), fy=float(k_mat[1, 1]), cx=float(k_mat[0, 2]), cy=float(k_mat[1, 2]), k=(k1, k2, k3, k4)))
    lens_from_rig: list[Float64[ndarray, "4 4"]] = [np.asarray(models[node].pinhole.extrinsics.cam_T_world, dtype=np.float64) for node in nodes]
    intrinsics = models[nodes[0]].pinhole.intrinsics
    return LensCameras(cameras=cameras, lens_from_rig=lens_from_rig, size=(int(intrinsics.width), int(intrinsics.height)))


@dataclass(frozen=True, slots=True)
class FaceRig:
    """What both cube layers join faces from: the base's lens videos and cameras, and the six faces with their tables."""

    source: BaseLensVideos
    """The base's lens videos."""
    lenses: LensCameras
    """The base's lens cameras."""
    size: int
    """Face side, pixels."""
    faces: list[cube.CubeFace]
    """The six faces, in ``FACE_CAMS`` order."""
    tables: list[cube.FaceTable]
    """Each face's lens lookup."""


def face_rig(base: Path, face_size: int | None) -> FaceRig:
    """The base's lens videos and cameras, and the six faces with their tables; ``face_size`` None = ``default_face_size``."""
    lenses: LensCameras = cameras_from_recording(base)
    size: int = cube.default_face_size(lenses.size[0]) if face_size is None else face_size
    faces: list[cube.CubeFace] = cube.cube_faces(size)
    tables: list[cube.FaceTable] = [cube.face_table(face, lenses.cameras, lenses.lens1_from_lens0, lenses.size) for face in faces]
    return FaceRig(source=read_base_lens_videos(base), lenses=lenses, size=size, faces=faces, tables=tables)


def log_face_cameras(recording: rr.RecordingStream, rig: FaceRig) -> None:
    """Each face's node (name, an RGB pinhole camera with AV1 video), static pose and ``Pinhole``: what both cube layers
    log, so either one draws the faces. The encoders' quality is on each layer's recording property (``cube``, ``cube_view``)."""
    for cam, face in zip(FACE_CAMS, rig.faces, strict=True):
        node: str = schema.cam_path(RIG, cam)
        rr.log(node, rr.AnyValues(name=face.name, kind="rgb", camera_model="pinhole", video_codec="av1"), static=True, recording=recording)
        face_T_rig: Float64[ndarray, "4 4"] = cube.face_from_rig(face, rig.lenses.lens_from_rig)
        rr.log(
            node,
            rr.Transform3D(translation=face_T_rig[:3, 3], mat3x3=face_T_rig[:3, :3], relation=rr.TransformRelation.ChildFromParent),
            static=True,
            recording=recording,
        )
        rr.log(
            schema.pinhole_path(RIG, cam),
            rr.Pinhole(image_from_camera=face.intrinsics, width=rig.size, height=rig.size, camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.05),
            static=True,
            recording=recording,
        )


def log_cube_property(recording: rr.RecordingStream, rig: FaceRig, indices: Int64[ndarray, " k"], *, stride: int, cq: int, gop: int) -> None:
    """The ``cube`` recording property: the faces, the framesets ``indices`` they sample and how they are encoded. posekit
    reads ``stride`` from it and monoprior ``faces``."""
    recording.send_property(
        CUBE_LAYER,
        rr.AnyValues(
            face_size=rig.size,
            stride=stride,
            framesets=int(indices.size),
            first_cam=FIRST_FACE_CAM,
            faces=[face.name for face in rig.faces],
            cq=cq,
            gop=gop,
        ),
    )


def layer_device(choice: Literal["cuda", "cpu"] | None) -> torch.device:
    """A layer's device: the configured one, else ``cuda``; the CPU only when configured, never as a fallback.

    Raises:
        ValueError: If ``cuda`` is the device and NVDEC is unavailable (no torchcodec, or torch sees no CUDA device).
    """
    from simplecv.catalog_video_reader import select_decode_device

    return torch.device("cpu") if choice == "cpu" else torch.device(select_decode_device("cuda"))


def cube_indices(frames: int, stride: int, limit: int | None) -> Int64[ndarray, " k"]:
    """Framesets the cube layer samples: ``0, stride, 2 stride, ...``, the first ``limit`` of them.

    Raises:
        ValueError: If ``stride`` or ``limit`` is not positive.
    """
    if stride < 1 or (limit is not None and limit < 1):
        raise ValueError(f"cube stride {stride} and limit {limit} must be positive")
    return np.arange(0, frames, stride, dtype=np.int64)[:limit]


SVTAV1_PRESET: int = 10
"""SVT-AV1 preset of the software face encode (0 slowest .. 13 fastest)."""


@functools.cache
def av1_nvenc_encodes() -> bool:
    """Whether NVENC encodes AV1 on this host: one frame through torchcodec, in an encoder slot (a listed encoder is not
    enough: a missing driver or an older GPU fails only when the session opens)."""
    from torchcodec.encoders import Encoder

    encoder = Encoder()
    stream = encoder.add_video(height=256, width=256, frame_rate=1, device="cpu", codec="av1_nvenc")
    try:
        with nvenc_slot(), encoder.open_file_like(io.BytesIO(), format="mp4"):
            stream.add_frames(torch.zeros((1, 3, 256, 256), dtype=torch.uint8))
    except RuntimeError:
        return False
    return True


def av1_codec() -> Literal["av1_nvenc", "libsvtav1"]:
    """The AV1 encoder of a layer: NVENC where the host's NVENC encodes AV1, else SVT-AV1. A CUDA GPU is not enough:
    NVENC encodes AV1 from Ada (RTX 40xx) on, so an Ampere card such as the RTX 3060 joins on ``cuda`` and encodes in
    software (``encode_videos`` then feeds the encoder from host memory)."""
    return "av1_nvenc" if av1_nvenc_encodes() else "libsvtav1"


def encode_videos(
    batches: Iterable[UInt8[Tensor, "f b 3 h w"]],
    videos: list[Path],
    *,
    width: int,
    height: int,
    gop: int,
    cq: int,
    device: torch.device,
    codec: Literal["av1_nvenc", "libsvtav1"],
) -> int:
    """Encode batches of ``width`` x ``height`` RGB pictures into one AV1 mp4 per stream (a cube face, the panorama;
    yuv420p, a keyframe every ``gop``), fed from ``device``.

    ``av1_nvenc``: one NVENC session per stream (preset p4, vbr at ``cq``), every encoder slot reserved before the first
    encoder opens, so a busy host waits for all of them at once instead of opening some and stalling the rest.
    ``libsvtav1``: the software encoder at CRF ``cq``, for a host whose NVENC does not encode AV1; pictures on a CUDA
    ``device`` are copied to host memory for it.

    Returns:
        Frames each encoder took.

    Raises:
        ValueError: If ``DATAFORGE_NVENC_SLOTS`` is below the number of streams.
    """
    from torchcodec.encoders import Encoder

    settings: dict[str, object] = (
        {"preset": NVENC_PRESET, "extra_options": nvenc_av1_options(gop=gop, cq=cq)} if codec == "av1_nvenc" else {"preset": SVTAV1_PRESET, "crf": cq, "extra_options": {"g": gop}}
    )
    feed: torch.device = device if codec == "av1_nvenc" else torch.device("cpu")
    fed: int = 0
    parallel_nvenc: bool = codec == "av1_nvenc" and len(videos) > 1
    with nvenc_slot(len(videos)) if codec == "av1_nvenc" else contextlib.nullcontext(), contextlib.ExitStack() as opened:
        video_streams = []
        for video in videos:
            encoder = Encoder()
            video_streams.append(encoder.add_video(height=height, width=width, frame_rate=LENS_FPS, device=feed, codec=codec, **settings))  # pyrefly: ignore[bad-argument-type]
            opened.enter_context(encoder.open_file(video))
        if parallel_nvenc:
            # Overlap the producer's decode and join of batch t + 1 with the parallel NVENC of batch t.
            with ThreadPoolExecutor(len(video_streams), initializer=bind_cuda_device, initargs=(str(feed),)) as pool:
                pending: list[Future[None]] = []
                for batch in batches:
                    batch_on_feed: UInt8[Tensor, "f b 3 h w"] = batch.to(feed)
                    if feed.type == "cuda":
                        # Ensure producer GPU kernels finish writing batch_on_feed before encoder threads read it.
                        torch.cuda.current_stream(feed).synchronize()
                    for future in pending:
                        future.result()
                    pending = [pool.submit(stream.add_frames, pictures) for stream, pictures in zip(video_streams, batch_on_feed, strict=True)]
                    fed += batch_on_feed.shape[1]
                for future in pending:
                    future.result()
        else:
            for batch in batches:
                for video_stream, pictures in zip(video_streams, batch, strict=True):
                    video_stream.add_frames(pictures.to(feed))
                fed += batch.shape[1]
    return fed


def encode_and_log(
    recording: rr.RecordingStream,
    batches: Iterable[UInt8[Tensor, "f b 3 h w"]],
    entities: list[str],
    times_ns: Int64[ndarray, " n"],
    *,
    width: int,
    height: int,
    gop: int,
    cq: int,
    device: torch.device,
) -> None:
    """Encode the streams of ``batches`` (``encode_videos``, the host's AV1 encoder) and log stream ``k`` at
    ``entities[k]`` as a ``VideoStream`` on ``times_ns``, one picture per stamp.

    Raises:
        ValueError: If an encoder takes or a stream holds another number of pictures than ``times_ns`` has stamps.
    """
    with work_dir("dual-fisheye-encode-") as work:
        videos: list[Path] = [work / f"stream{k}.mp4" for k in range(len(entities))]
        fed: int = encode_videos(batches, videos, width=width, height=height, gop=gop, cq=cq, device=device, codec=av1_codec())
        if fed != times_ns.size:
            raise ValueError(f"the encoders took {fed} pictures for {times_ns.size} stamps ({entities[0]} ...)")
        for entity, video in zip(entities, videos, strict=True):
            samples: int = log_video_stream(recording, video, entity, times_ns=times_ns)
            if samples != times_ns.size:
                raise ValueError(f"{entity} holds {samples} pictures for {times_ns.size} stamps")


def encode_faces(
    recording: rr.RecordingStream,
    rig: FaceRig,
    indices: Int64[ndarray, " k"],
    entities: list[str],
    *,
    cq: int,
    gop: int,
    device: torch.device,
    threads: int,
) -> None:
    """Join the framesets ``indices`` into the six faces and log face ``k`` as AV1 on the frameset's stamp at ``entities[k]``.

    On ``device``: both lenses decoded batch by batch (``decode_runs``; PyAV with ``threads`` on the CPU), each face one
    remap of the stacked pair, six encoders fed from the device (``cuda``: no host copy of a picture).
    """
    join = cube.CubeJoin(rig.tables, rig.lenses.size, device)
    batch: int = max(1, LENS_BATCH_PIXELS // (rig.lenses.size[0] * rig.lenses.size[1]))
    pictures = lens_pictures(rig.source, indices, device, batch=batch, threads=threads)
    encode_and_log(
        recording,
        (join.faces(lens0, lens1) for lens0, lens1 in pictures),
        entities,
        rig.source.times_ns[indices],
        width=rig.size,
        height=rig.size,
        gop=gop,
        cq=cq,
        device=device,
    )
