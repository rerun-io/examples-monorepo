"""Meta XRStereo (Hugging Face ``facebook/xrstereo``): synthetic stereo video with dense metric depth for both views.

17,922 sequences x 5 stereo frames at 1024x1024 RGB, FOV 50-130 deg, baseline 40-120 mm, shipped across 72 tar shards
(372.8 GB). Each sequence provides ``calibration.json`` (``f``, ``cx``, ``cy``, ``baseline_m``), ``poses_left.npy``
(``(5, 4, 4)`` float64 ``world_T_cam`` in Blender camera axes: x right, y up, z backward; world is Z-up), and five
``frame_XXXX.npz`` files with ``image_left``, ``image_right`` (uint8 RGB) and ``disparity_left``, ``disparity_right``
(float16, ``<= 0`` invalid).

Design choices (measured on shard ``train-00000-of-00072.tar``):

* **Depth encoding:** lossless 16-bit greyscale PNG ``EncodedDepthImage`` via ``depth-png`` at ``DEPTH_METER = 5000.0``
  (0.2 mm per unit, max range 13.107 m; invalid or out-of-range pixels stored as 0). At 1 mm (``meter=1000``) the
  disparity -> depth -> disparity p99 round-trip error on valid pixels is 0.250 px (exceeding 0.05 px); at 0.2 mm
  (``meter=5000``) p50 = 0.0008 px, p95 = 0.0167 px, p99 = 0.0357 px (<= 0.05 px), with 0.65 % of valid pixels beyond
  13.107 m marked 0.
* **RGB encoding:** AV1 ``VideoStream`` (SVT-AV1 low-delay ``pred-struct=1``, CRF 30, GOP 5, zero B-frames). Every
  5-frame sequence begins on a keyframe (``frame_index % 5 == 0``), allowing fast random seeks and exact 5-frame clip
  reads without inter-sequence prediction.
* **Segment granularity:** sequences are grouped by ``(shard, split)`` (~144 segments: 72 train + up to 72 val) rather
  than 17,922 5-frame segments. This avoids 35,844 ffmpeg process launches and ~18k tiny catalog files while keeping
  every segment homogeneous in its ``split`` recording property (deterministic 2 % SHA-256 holdout). Per-sequence
  intrinsics (``Pinhole``), stereo baseline (``cam_01`` ``Transform3D``), ``world_T_rig`` poses and ``sequence_id`` are
  logged temporally on ``video_time`` and ``frame_index``.
* **Axes:** Blender camera axes map to OpenCV RDF via right-multiplication by ``diag(1, -1, -1, 1)``. World is Z-up
  (``WORLD_UP_VIEW_COORDINATES["+z"]``). The rig frame coincides with the left camera (``cam_00``); ``cam_01`` sits at
  ``(+baseline_m, 0, 0)`` in the rig frame.
"""

from __future__ import annotations

import hashlib
import io
import os
import subprocess
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal, TypeAlias

import depth_png
import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Bool, Float32, Float64, Int64, UInt8, UInt16
from numpy import ndarray
from scipy.spatial.transform import Rotation
from serde import SerdeError, serde
from serde.json import from_json

from dataforge import blueprints, paths, schema, writing
from dataforge.datasets.base import DataforgeDataset, DataforgeDatasetConfig, RemoteSequence
from dataforge.identity import SequenceIdentity
from dataforge.logging_toolkit import (
    IDENTITY_TRANSFORM,
    frame_index_column,
    log_camera_source,
    log_pose_track,
    log_rig_node,
    log_video_stream,
    resolve_ffmpeg,
    time_column,
)
from dataforge.video_encoding import work_dir
from dataforge.world_up import WORLD_UP_VIEW_COORDINATES

HF_REPO: str = "facebook/xrstereo"
"""Hugging Face dataset repository."""
HF_REVISION: str = "3cb3a474247b500059b0fb566756909cce7aa1af"
"""Pinned revision of ``facebook/xrstereo``."""
HF_BASE_URL: str = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}"
"""Direct resolve URL base (streaming download without duplicating blobs into the HF cache)."""

NUM_SHARDS: int = 72
"""Total tar shards in the release."""
FRAMES_PER_SEQUENCE: int = 5
"""Consecutive stereo frames in every XRStereo sequence."""
IMAGE_WIDTH: int = 1024
"""Image width in pixels."""
IMAGE_HEIGHT: int = 1024
"""Image height in pixels."""
RIG: int = 0
"""Single stereo rig per recording."""
LEFT_CAM: int = 0
"""Left stereo camera index (rig reference)."""
RIGHT_CAM: int = 1
"""Right stereo camera index (translated +baseline_m along +x)."""
FRAME_PERIOD_NS: int = 200_000_000
"""Synthetic 5 Hz frame spacing (1 s per 5-frame sequence) on ``video_time``."""

DEPTH_METER: float = 5000.0
"""Depth codes per metre (0.2 mm resolution, max 13.107 m; p99 disparity round-trip error 0.036 px <= 0.05 px)."""
DEPTH_PNG_LEVEL: int = 4
"""zlib compression level for ``depth_png.encode``."""
AV1_CRF: int = 30
"""SVT-AV1 constant quality factor (~0.27 MB/seq for both cameras)."""
AV1_PRESET: int = 8
"""SVT-AV1 speed preset (80+ fps on 4 CPU cores)."""
AV1_GOP: int = FRAMES_PER_SEQUENCE
"""One keyframe at the start of every 5-frame sequence (``frame_index % 5 == 0``)."""

VAL_MODULUS: int = 50
"""Deterministic 1-in-50 (2 %) validation holdout modulus over SHA-256(sequence_id)."""
BLENDER_TO_OPENCV: Float64[ndarray, "4 4"] = np.diag([1.0, -1.0, -1.0, 1.0])
"""Right-multiplication converting Blender camera axes (x right, y up, z back) to OpenCV RDF (x right, y down, z forward)."""

SplitName: TypeAlias = Literal["train", "val"]
"""Deterministic split assigned per sequence and stored as a segment recording property."""


@serde
@dataclass(frozen=True, slots=True)
class XRStereoShardMeta:
    """One tar shard entry from ``manifest.json``."""

    path: str
    """Repo-relative shard path, e.g. ``data/train-00000-of-00072.tar``."""
    size_bytes: int
    """Exact archive size in bytes."""
    sha256: str
    """Expected SHA-256 hex digest."""
    num_sequences: int
    """Number of 5-frame sequences packed in this shard."""


@serde
@dataclass(frozen=True, slots=True)
class XRStereoManifest:
    """Subset of ``manifest.json`` consumed by the XRStereo downloader and converter."""

    num_sequences: int
    """Total sequences across all shards."""
    shards: list[XRStereoShardMeta]
    """Ordered shard inventory."""


@serde
@dataclass(frozen=True, slots=True)
class XRStereoCalibration:
    """``calibration.json`` for one XRStereo sequence."""

    f: float
    """Focal length in pixels (shared fx = fy)."""
    cx: float
    """Principal point x in pixels."""
    cy: float
    """Principal point y in pixels."""
    baseline_m: float
    """Stereo baseline in metres (right camera at +baseline_m along left +x)."""

    def __post_init__(self) -> None:
        if self.f <= 0.0 or self.baseline_m <= 0.0:
            raise ValueError(f"Expected positive focal length and baseline, got f={self.f}, baseline_m={self.baseline_m}")


@dataclass(frozen=True, slots=True)
class ShardSplitSource:
    """One ``(tar_path, shard_index, split)`` work item handed from ``discover()`` to ``convert()``."""

    tar_path: Path
    """Local path to ``train-XXXXX-of-00072.tar``."""
    shard_index: int
    """Zero-based shard index (0..71)."""
    split: SplitName
    """Split slice of sequences extracted from ``tar_path``."""


def is_val_sequence(sequence_id: str) -> bool:
    """Deterministic ~2 % validation split from SHA-256 of the sequence id."""
    digest: bytes = hashlib.sha256(sequence_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % VAL_MODULUS == 0


def sequence_split(sequence_id: str) -> SplitName:
    """Assign ``"val"`` (~2 %) or ``"train"`` (~98 %) deterministically from ``sequence_id``."""
    return "val" if is_val_sequence(sequence_id) else "train"


def shard_segment_key(shard_index: int, split: SplitName) -> str:
    """Segment key ``shard_XXXXX_<split>`` for one shard-split slice."""
    return f"shard_{shard_index:05d}_{split}"


def blender_poses_to_opencv(poses_blender: Float64[ndarray, "n 4 4"]) -> tuple[Float64[ndarray, "n 3"], Float64[ndarray, "n 4"]]:
    """Convert Blender ``world_T_cam`` poses to OpenCV RDF translations and scalar-last quaternions."""
    if poses_blender.ndim != 3 or poses_blender.shape[1:] != (4, 4):
        raise ValueError(f"Expected poses shape (n, 4, 4), got {poses_blender.shape}")
    world_T_cam: Float64[ndarray, "n 4 4"] = poses_blender @ BLENDER_TO_OPENCV
    translations: Float64[ndarray, "n 3"] = np.ascontiguousarray(world_T_cam[:, :3, 3], dtype=np.float64)
    quaternions: Float64[ndarray, "n 4"] = np.ascontiguousarray(Rotation.from_matrix(world_T_cam[:, :3, :3]).as_quat(), dtype=np.float64)
    return translations, quaternions


def disparity_to_depth_u16(
    disparity_hw: Float32[ndarray, "h w"],
    *,
    focal_px: float,
    baseline_m: float,
    meter: float = DEPTH_METER,
) -> UInt16[ndarray, "h w"]:
    """Convert pixel disparity (``<= 0`` invalid) to uint16 depth codes at ``meter`` units per metre.

    Pixels with non-finite or ``<= 0`` disparity, or metric depth outside ``[1/meter, 65535/meter]``, map to ``0``
    (invalid) rather than saturating to a biased depth value.
    """
    valid: Bool[ndarray, "h w"] = np.isfinite(disparity_hw) & (disparity_hw > 0.0)
    fb: float = focal_px * baseline_m
    safe_disp: Float32[ndarray, "h w"] = np.where(valid, disparity_hw, 1.0)
    depth_m: Float32[ndarray, "h w"] = np.where(valid, fb / safe_disp, 0.0)
    codes_f: Float32[ndarray, "h w"] = np.rint(depth_m * np.float32(meter))
    in_range: Bool[ndarray, "h w"] = valid & (codes_f >= 1.0) & (codes_f <= 65535.0)
    depth_u16: UInt16[ndarray, "h w"] = np.where(in_range, np.clip(codes_f, 0.0, 65535.0), 0.0).astype(np.uint16)
    return np.ascontiguousarray(depth_u16)


def depth_u16_to_disparity(
    depth_u16: UInt16[ndarray, "h w"],
    *,
    focal_px: float,
    baseline_m: float,
    meter: float = DEPTH_METER,
) -> Float32[ndarray, "h w"]:
    """Invert ``disparity_to_depth_u16`` back to pixel disparity (``0.0`` where ``depth_u16 == 0``)."""
    valid: Bool[ndarray, "h w"] = depth_u16 > 0
    fb_meter: float = focal_px * baseline_m * meter
    safe_u16: Float32[ndarray, "h w"] = np.where(valid, depth_u16.astype(np.float32), 1.0)
    return np.where(valid, fb_meter / safe_u16, 0.0).astype(np.float32)


def load_manifest(path: Path) -> XRStereoManifest:
    """Parse ``manifest.json`` into a typed ``XRStereoManifest``."""
    try:
        return from_json(XRStereoManifest, path.read_text(encoding="utf-8"))
    except (SerdeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def download_file_direct(url: str, target: Path, *, expected_sha256: str | None = None, expected_size: int | None = None) -> Path:
    """Stream one file directly to ``target`` (via ``.part`` atomic rename) without touching the HF cache."""
    if (
        target.exists()
        and (expected_size is None or target.stat().st_size == expected_size)
        and (expected_sha256 is None or _file_sha256(target) == expected_sha256)
    ):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part: Path = target.with_suffix(target.suffix + ".part")
    hasher = hashlib.sha256()
    total: int = 0
    with urllib.request.urlopen(url, timeout=120) as response, part.open("wb") as out:
        while True:
            chunk: bytes = response.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            hasher.update(chunk)
            total += len(chunk)
    if expected_size is not None and total != expected_size:
        part.unlink(missing_ok=True)
        raise ValueError(f"{url}: downloaded {total} bytes, expected {expected_size}")
    if expected_sha256 is not None and hasher.hexdigest() != expected_sha256:
        part.unlink(missing_ok=True)
        raise ValueError(f"{url}: sha256 mismatch (got {hasher.hexdigest()}, expected {expected_sha256})")
    os.replace(part, target)
    return target


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk: bytes = handle.read(4 * 1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


class _SvtAv1Pipe:
    """Streaming SVT-AV1 low-delay (zero B-frame) encoder writing raw RGB24 frames to an MP4."""

    def __init__(self, output_mp4: Path, *, width: int, height: int, fps: int, gop: int, crf: int, preset: int, threads: int) -> None:
        self.output_mp4: Path = output_mp4
        self.width: int = width
        self.height: int = height
        svt_params: str = f"lp={max(1, threads)}:keyint={gop}:pred-struct=1:enable-overlays=0:scd=0"
        cmd: list[str] = [
            str(resolve_ffmpeg()),
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libsvtav1",
            "-crf",
            str(crf),
            "-preset",
            str(preset),
            "-g",
            str(gop),
            "-svtav1-params",
            svt_params,
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
        self._proc: subprocess.Popen[bytes] = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, rgb_hw3: UInt8[ndarray, "h w 3"]) -> None:
        if rgb_hw3.shape != (self.height, self.width, 3) or rgb_hw3.dtype != np.uint8:
            raise ValueError(f"Expected ({self.height}, {self.width}, 3) uint8 RGB, got {rgb_hw3.shape} {rgb_hw3.dtype}")
        assert self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(rgb_hw3).tobytes())

    def finish(self) -> Path:
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        stderr_bytes: bytes = self._proc.stderr.read() if self._proc.stderr is not None else b""
        rc: int = self._proc.wait()
        if rc != 0:
            raise RuntimeError(f"SVT-AV1 encode failed (rc={rc}) for {self.output_mp4}: {stderr_bytes.decode(errors='replace')}")
        return self.output_mp4


def _parse_shard_index(tar_path: Path) -> int | None:
    stem: str = tar_path.stem
    if not stem.startswith("train-") or "-of-" not in stem:
        return None
    part: str = stem.removeprefix("train-").split("-of-", 1)[0]
    return int(part) if part.isdigit() else None


def _index_tar_sequences(tf: tarfile.TarFile) -> dict[str, dict[str, tarfile.TarInfo]]:
    """Map ``seq_XXXXXX`` -> filename -> ``TarInfo`` for every sequence in a shard tar."""
    grouped: dict[str, dict[str, tarfile.TarInfo]] = {}
    for member in tf.getmembers():
        if not member.isfile():
            continue
        parts: list[str] = member.name.split("/")
        if len(parts) == 3 and parts[0] == "sequences":
            grouped.setdefault(parts[1], {})[parts[2]] = member
    return grouped


@dataclass
class XRStereoConfig(DataforgeDatasetConfig):
    """Meta XRStereo (``facebook/xrstereo``): synthetic stereo pairs with lossless metric depth for both views."""

    command: ClassVar[str] = "xrstereo"
    """Registry key and CLI subcommand."""
    _target: type = field(default_factory=lambda: XRStereoDataset)
    """Dataset class instantiated by ``setup()``."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "xrstereo")
    """Raw tree holding ``manifest.json`` and ``data/train-XXXXX-of-00072.tar`` shards."""
    shards: tuple[int, ...] | None = None
    """Optional subset of shard indices ``0..71``; ``None`` selects every shard present / listed."""
    encode_threads: int = 4
    """CPU threads per encoder / depth-png worker pool (keep <= 4 while sharing the host)."""

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """Shard 0 train + val slices cover both splits cleanly."""
        return (shard_segment_key(0, "val"), shard_segment_key(0, "train"))


class XRStereoDataset(DataforgeDataset[XRStereoConfig, ShardSplitSource]):
    """Converts ``facebook/xrstereo`` tar shards into ``(shard, split)`` base RRD segments."""

    layers: tuple[str, ...] = (paths.BASE_LAYER,)
    final_per_raw: ClassVar[float] = 0.14
    """Measured ~0.71 GB of AV1 + u16 depth-png RRD per 5.1 GB raw tar shard (~0.14x)."""
    download_selects: ClassVar[bool] = True

    def manifest_path(self) -> Path:
        return self.config.root / "manifest.json"

    def ensure_manifest(self) -> XRStereoManifest:
        path: Path = self.manifest_path()
        if not path.exists():
            download_file_direct(f"{HF_BASE_URL}/manifest.json", path)
        return load_manifest(path)

    def _selected_shard_indices(self) -> list[int]:
        if self.config.shards is not None:
            return sorted(set(self.config.shards))
        if self.config.sequences is not None:
            indices: set[int] = set()
            for entry in self.config.sequences:
                tail: str = entry.removeprefix(f"{self.config.name}__")
                if tail.startswith("shard_"):
                    num: str = tail.removeprefix("shard_").split("_", 1)[0]
                    if num.isdigit():
                        indices.add(int(num))
            if indices:
                return sorted(indices)
        return list(range(NUM_SHARDS))

    def download(self) -> None:
        """Download selected tar shards directly into ``config.root`` with SHA-256 verification."""
        manifest: XRStereoManifest = self.ensure_manifest()
        by_index: dict[int, XRStereoShardMeta] = {i: shard for i, shard in enumerate(manifest.shards)}
        for shard_index in self._selected_shard_indices():
            meta: XRStereoShardMeta = by_index[shard_index]
            target: Path = self.config.root / meta.path
            download_file_direct(f"{HF_BASE_URL}/{meta.path}", target, expected_sha256=meta.sha256, expected_size=meta.size_bytes)

    def remote_sequences(self) -> list[RemoteSequence]:
        """List all 144 ``(shard, split)`` segments from ``manifest.json``."""
        manifest: XRStereoManifest = self.ensure_manifest()
        rows: list[RemoteSequence] = []
        for idx, meta in enumerate(manifest.shards):
            val_share: int = max(1, round(meta.size_bytes / VAL_MODULUS))
            rows.append(RemoteSequence(shard_segment_key(idx, "train"), meta.size_bytes - val_share, (meta.path,), group="train"))
            rows.append(RemoteSequence(shard_segment_key(idx, "val"), val_share, (meta.path,), group="val"))
        return rows

    def raw_files(self, identity: SequenceIdentity, source: ShardSplitSource) -> tuple[Path, ...]:
        """Each raw tar shard is shared by its train and val slices; dataforge removes it after both finish."""
        return (source.tar_path,)

    def discover(self) -> list[tuple[SequenceIdentity, ShardSplitSource]]:
        """Discover downloaded tar shards under ``config.root/data/`` and emit ``train`` and ``val`` sources."""
        data_dir: Path = self.config.root / "data"
        if not data_dir.exists():
            return []
        allowed: set[int] | None = set(self.config.shards) if self.config.shards is not None else None
        found: list[tuple[SequenceIdentity, ShardSplitSource]] = []
        for tar_path in sorted(data_dir.glob("train-*-of-*.tar")):
            shard_index: int | None = _parse_shard_index(tar_path)
            if shard_index is None or (allowed is not None and shard_index not in allowed):
                continue
            for split in ("train", "val"):
                split_name: SplitName = split
                identity: SequenceIdentity = SequenceIdentity(self.config.name, (shard_segment_key(shard_index, split_name),))
                found.append((identity, ShardSplitSource(tar_path=tar_path, shard_index=shard_index, split=split_name)))
        return found

    def convert(self, identity: SequenceIdentity, source: ShardSplitSource, *, force: bool) -> Path:
        """Convert one ``(shard, split)`` slice from ``source.tar_path`` into its atomic base RRD."""
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        if pending:
            self.write_layers(
                identity,
                targets,
                pending,
                {paths.BASE_LAYER: lambda recording: self.write_base(recording, identity, source)},
            )
        return targets[paths.BASE_LAYER]

    def write_base(self, recording: rr.RecordingStream, identity: SequenceIdentity, source: ShardSplitSource) -> None:
        """Encode RGB streams, lossless 0.2 mm depth PNGs, temporal pinholes, stereo baselines and poses."""
        rr.log("/", WORLD_UP_VIEW_COORDINATES["+z"], static=True, recording=recording)
        log_rig_node(recording, RIG, reference=schema.CAM0_REFERENCE, num_cameras=2, name="xrstereo", kind="ego")

        # Static camera metadata & left=rig identity; right camera baseline varies per sequence so logged temporally.
        rr.log(schema.cam_path(RIG, LEFT_CAM), rr.AnyValues(name="left", kind="rgb", camera_model="pinhole"), IDENTITY_TRANSFORM, static=True, recording=recording)
        rr.log(schema.cam_path(RIG, RIGHT_CAM), rr.AnyValues(name="right", kind="rgb", camera_model="pinhole"), static=True, recording=recording)
        for cam_idx, cam_name in ((LEFT_CAM, "left"), (RIGHT_CAM, "right")):
            rr.log(
                schema.pinhole_path(RIG, cam_idx),
                rr.Pinhole.from_fields(camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.1),
                static=True,
                recording=recording,
            )
            rr.log(
                schema.depth_path(RIG, cam_idx),
                rr.EncodedDepthImage.from_fields(
                    media_type="image/png",
                    meter=DEPTH_METER,
                    depth_range=(0.0, 65535.0),
                    colormap="turbo",
                ),
                static=True,
                recording=recording,
            )
            log_camera_source(
                recording,
                RIG,
                cam_idx,
                name=cam_name,
                source_width=IMAGE_WIDTH,
                source_height=IMAGE_HEIGHT,
                video_codec="av1",
                cq=AV1_CRF,
                gop=AV1_GOP,
            )

        left_pngs: list[bytes] = []
        right_pngs: list[bytes] = []
        intrinsics_k: list[Float32[ndarray, "3 3"]] = []
        baselines_xyz: list[tuple[float, float, float]] = []
        translations_list: list[Float64[ndarray, "5 3"]] = []
        quaternions_list: list[Float64[ndarray, "5 4"]] = []
        seq_ids_per_frame: list[str] = []
        kept_sequences: list[str] = []

        enc_threads: int = max(1, min(self.config.encode_threads, 4))
        depth_workers: int = max(1, self.config.encode_threads)

        def encode_pair(
            disp_l: Float32[ndarray, "h w"], disp_r: Float32[ndarray, "h w"], focal: float, baseline: float
        ) -> tuple[bytes, bytes]:
            u16_l: UInt16[ndarray, "h w"] = disparity_to_depth_u16(disp_l, focal_px=focal, baseline_m=baseline)
            u16_r: UInt16[ndarray, "h w"] = disparity_to_depth_u16(disp_r, focal_px=focal, baseline_m=baseline)
            return (
                depth_png.encode(u16_l, level=DEPTH_PNG_LEVEL, threads=1),
                depth_png.encode(u16_r, level=DEPTH_PNG_LEVEL, threads=1),
            )

        with work_dir(f"{identity.recording_id}-") as work, tarfile.open(source.tar_path, "r") as tf:
            grouped: dict[str, dict[str, tarfile.TarInfo]] = _index_tar_sequences(tf)
            selected_seqs: list[str] = [seq for seq in sorted(grouped) if sequence_split(seq) == source.split]
            if not selected_seqs:
                raise ValueError(f"{source.tar_path}: contains zero sequences for split={source.split!r}")

            left_mp4: Path = work / "cam_00.mp4"
            right_mp4: Path = work / "cam_01.mp4"
            pipe_l: _SvtAv1Pipe = _SvtAv1Pipe(
                left_mp4, width=IMAGE_WIDTH, height=IMAGE_HEIGHT, fps=FRAMES_PER_SEQUENCE, gop=AV1_GOP, crf=AV1_CRF, preset=AV1_PRESET, threads=enc_threads
            )
            pipe_r: _SvtAv1Pipe = _SvtAv1Pipe(
                right_mp4, width=IMAGE_WIDTH, height=IMAGE_HEIGHT, fps=FRAMES_PER_SEQUENCE, gop=AV1_GOP, crf=AV1_CRF, preset=AV1_PRESET, threads=enc_threads
            )

            with ThreadPoolExecutor(max_workers=depth_workers) as pool:
                for seq_id in selected_seqs:
                    members: dict[str, tarfile.TarInfo] = grouped[seq_id]
                    calib_file = tf.extractfile(members["calibration.json"])
                    poses_file = tf.extractfile(members["poses_left.npy"])
                    assert calib_file is not None and poses_file is not None
                    calib: XRStereoCalibration = from_json(XRStereoCalibration, calib_file.read().decode("utf-8"))
                    poses_blender: Float64[ndarray, "5 4 4"] = np.load(io.BytesIO(poses_file.read()))
                    if poses_blender.shape != (FRAMES_PER_SEQUENCE, 4, 4):
                        raise ValueError(f"{seq_id}: expected poses shape ({FRAMES_PER_SEQUENCE}, 4, 4), got {poses_blender.shape}")
                    t_xyz, q_xyzw = blender_poses_to_opencv(poses_blender)
                    translations_list.append(t_xyz)
                    quaternions_list.append(q_xyzw)

                    k_33: Float32[ndarray, "3 3"] = np.array(
                        [[calib.f, 0.0, calib.cx], [0.0, calib.f, calib.cy], [0.0, 0.0, 1.0]], dtype=np.float32
                    )
                    kept_sequences.append(seq_id)

                    seq_disps: list[tuple[Float32[ndarray, "h w"], Float32[ndarray, "h w"]]] = []
                    for frame_i in range(FRAMES_PER_SEQUENCE):
                        npz_member = members[f"frame_{frame_i:04d}.npz"]
                        npz_file = tf.extractfile(npz_member)
                        assert npz_file is not None
                        with np.load(io.BytesIO(npz_file.read())) as z:
                            pipe_l.write(z["image_left"])
                            pipe_r.write(z["image_right"])
                            seq_disps.append((z["disparity_left"].astype(np.float32), z["disparity_right"].astype(np.float32)))
                        intrinsics_k.append(k_33)
                        baselines_xyz.append((calib.baseline_m, 0.0, 0.0))
                        seq_ids_per_frame.append(seq_id)

                    encoded_pairs: list[tuple[bytes, bytes]] = list(
                        pool.map(
                            lambda pair, focal=calib.f, base=calib.baseline_m: encode_pair(pair[0], pair[1], focal, base),
                            seq_disps,
                        )
                    )
                    for png_l, png_r in encoded_pairs:
                        left_pngs.append(png_l)
                        right_pngs.append(png_r)

            pipe_l.finish()
            pipe_r.finish()

            n_frames: int = len(seq_ids_per_frame)
            frame_indices: Int64[ndarray, "n"] = np.arange(n_frames, dtype=np.int64)
            times_ns: Int64[ndarray, "n"] = frame_indices * FRAME_PERIOD_NS
            indexes: list[rr.TimeColumn] = [time_column(times_ns), frame_index_column(frame_indices)]

            # Video streams (AV1, GOP=5, zero B-frames).
            log_video_stream(recording, left_mp4, schema.video_path(RIG, LEFT_CAM), times_ns=times_ns, frame_indices=frame_indices)
            log_video_stream(recording, right_mp4, schema.video_path(RIG, RIGHT_CAM), times_ns=times_ns, frame_indices=frame_indices)

            # Temporal intrinsics and stereo baseline.
            k_stack: Float32[ndarray, "n 3 3"] = np.stack(intrinsics_k, axis=0)
            resolutions: list[tuple[int, int]] = [(IMAGE_WIDTH, IMAGE_HEIGHT)] * n_frames
            for cam_idx in (LEFT_CAM, RIGHT_CAM):
                rr.send_columns(
                    schema.pinhole_path(RIG, cam_idx),
                    indexes=indexes,
                    columns=rr.Pinhole.columns(image_from_camera=k_stack, resolution=resolutions),
                    recording=recording,
                )
            identity_rots: Float32[ndarray, "n 3 3"] = np.broadcast_to(np.eye(3, dtype=np.float32), (n_frames, 3, 3)).copy()
            rr.send_columns(
                schema.cam_path(RIG, RIGHT_CAM),
                indexes=indexes,
                columns=rr.Transform3D.columns(
                    translation=np.asarray(baselines_xyz, dtype=np.float32),
                    mat3x3=identity_rots,
                ),
                recording=recording,
            )

            # World-from-rig (left camera) poses and per-frame sequence_id metadata.
            all_t: Float64[ndarray, "n 3"] = np.concatenate(translations_list, axis=0)
            all_q: Float64[ndarray, "n 4"] = np.concatenate(quaternions_list, axis=0)
            log_pose_track(recording, schema.rig_path(RIG), times_ns=times_ns, translations_xyz=all_t, quaternions_xyzw=all_q, frame_indices=frame_indices)
            rr.send_columns(
                f"{schema.rig_path(RIG)}/sequence_id",
                indexes=indexes,
                columns=rr.AnyValues.columns(sequence_id=seq_ids_per_frame),
                recording=recording,
            )

            # Lossless 16-bit PNG depth for both cameras (chunked in groups of 50 frames to keep RRD chunks compact).
            chunk_step: int = 50
            for start in range(0, n_frames, chunk_step):
                stop: int = min(n_frames, start + chunk_step)
                sub_idx: list[rr.TimeColumn] = [time_column(times_ns[start:stop]), frame_index_column(frame_indices[start:stop])]
                rr.send_columns(
                    schema.depth_path(RIG, LEFT_CAM),
                    indexes=sub_idx,
                    columns=rr.EncodedDepthImage.columns(blob=left_pngs[start:stop]),
                    recording=recording,
                )
                rr.send_columns(
                    schema.depth_path(RIG, RIGHT_CAM),
                    indexes=sub_idx,
                    columns=rr.EncodedDepthImage.columns(blob=right_pngs[start:stop]),
                    recording=recording,
                )

            self.timer.capture_s = float(times_ns[-1] - times_ns[0]) / 1e9 if n_frames > 1 else 0.0
            writing.send_capture_properties(
                recording,
                identity,
                num_cameras=2,
                num_frames=n_frames,
                start_time_ns=0,
                duration_s=self.timer.capture_s,
                split=source.split,
                shard=source.tar_path.stem,
                shard_index=source.shard_index,
                num_sequences=len(kept_sequences),
                frames_per_sequence=FRAMES_PER_SEQUENCE,
                first_sequence=kept_sequences[0],
                last_sequence=kept_sequences[-1],
                depth_meter=DEPTH_METER,
                clock_source="synthetic: 5 Hz (5 frames per sequence, AV1 GOP=5 keyframe per sequence); frame_index: ordinal within shard-split segment",
                source_resolution=pa.array([f"left:{IMAGE_WIDTH}x{IMAGE_HEIGHT}", f"right:{IMAGE_WIDTH}x{IMAGE_HEIGHT}"]),
                hf_revision=HF_REVISION,
            )

    def default_blueprint(self) -> rrb.Blueprint:
        """Left/right RGB + depth 2D views beside a 3D world view."""
        left_rgb: rrb.Spatial2DView = blueprints.camera_view("left_rgb", RIG, LEFT_CAM, contents=[schema.video_path(RIG, LEFT_CAM)])
        right_rgb: rrb.Spatial2DView = blueprints.camera_view("right_rgb", RIG, RIGHT_CAM, contents=[schema.video_path(RIG, RIGHT_CAM)])
        left_depth: rrb.Spatial2DView = blueprints.camera_view("left_depth", RIG, LEFT_CAM, contents=[schema.depth_path(RIG, LEFT_CAM)])
        right_depth: rrb.Spatial2DView = blueprints.camera_view("right_depth", RIG, RIGHT_CAM, contents=[schema.depth_path(RIG, RIGHT_CAM)])
        view_3d: rrb.Spatial3DView = rrb.Spatial3DView(
            origin=schema.WORLD,
            name="3D",
            contents=[f"{schema.rig_path(RIG)}/**"],
            line_grid=rrb.archetypes.LineGrid3D(visible=True),
        )
        return rrb.Blueprint(
            rrb.Horizontal(
                view_3d,
                rrb.Vertical(rrb.Horizontal(left_rgb, right_rgb), rrb.Horizontal(left_depth, right_depth)),
                column_shares=[1.2, 1.8],
            ),
            blueprints.time_panel(),
            rrb.BlueprintPanel(state="collapsed"),
            rrb.SelectionPanel(state="collapsed"),
        )

    def table_blueprint(self) -> rrb.Blueprint:
        """Cheap segment-table card decoding only the left camera RGB stream."""
        return rrb.Blueprint(
            blueprints.camera_view("left", RIG, LEFT_CAM, contents=[schema.video_path(RIG, LEFT_CAM)]),
            rrb.BlueprintPanel(state="collapsed"),
            rrb.SelectionPanel(state="collapsed"),
            rrb.TimePanel(state="collapsed"),
        )

    def table_fields(self) -> writing.TableFields:
        """Segment-table columns showing split, shard, sequence count and frame count."""
        fields: tuple[writing.TableField, ...] = (
            writing.TableField("property:capture:split", "split"),
            writing.TableField("property:capture:shard", "shard"),
            writing.TableField("property:capture:num_sequences", "sequences"),
            writing.TableField("property:capture:num_frames", "frames"),
            writing.TableField("property:capture:depth_meter", "depth_meter"),
        )
        return writing.TableFields(cards=fields, table=fields, sort_by="property:capture:shard")
