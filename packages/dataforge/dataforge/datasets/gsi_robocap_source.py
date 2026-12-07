"""GSI RoboCap-10k, reading side: the public manifest, and what an episode ships beyond its cameras, SLAM and hands.

A RoboCap-10k episode is one rrd that holds what GSI's partner release split into ``hands.rrd`` and ``slam.rrd`` (read by
``dataforge.gsi.source.read_episode``), minus the hand vertices, plus timed captions, a
dense-caption record, a per-frame yield index, provenance and calibration JSON, and a SLAM clip report. This module
types those extras at the door and checks the ones dataforge drops against what it keeps. See docs/gsi-robocap.md.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rerun.chunk as rrc
from jaxtyping import Bool, Int64
from numpy import ndarray
from serde import SerdeError, from_dict, serde
from serde.json import from_json

from dataforge.gsi.source import SIDES, VIEWS, Episode, static_value

EPISODE_ID_RE: re.Pattern[str] = re.compile(r"[A-Za-z0-9_-]+")
"""A GSI episode id (``ep_<24 hex>`` in the release): one file-name component that no glob or path can widen."""


@serde
@dataclass(frozen=True, slots=True)
class ManifestRow:
    """One episode of the public manifest (``manifest.parquet``, 1,378,462 rows), the columns dataforge reads."""

    episode_id: str
    """GSI's episode id, the rrd's recording id."""
    rrd_key: str
    """Object key under the public bucket."""
    rrd_bytes: int
    """Exact size."""
    rrd_sha256: str
    """Content hash of the rrd."""
    duration_s: float
    """Episode length."""
    task: str
    """The episode's high-level task."""
    hf_shard: str
    """GSI's Hugging Face shard of the episode."""
    hf_episode_index: int
    """The episode's index inside that shard."""

    def __post_init__(self) -> None:
        """A row names a nonempty rrd by a sha256 hex digest, under an id that is one literal file name (no separator, no glob
        character, no dot first): the id names the episode's files, and a cleanup matches ``<id>.rrd.part*``."""
        if EPISODE_ID_RE.fullmatch(self.episode_id) is None:
            raise ValueError(f"{self.episode_id!r} is not a GSI episode id (letters, digits, '_' and '-' only)")
        if self.rrd_bytes <= 0 or len(self.rrd_sha256) != 64 or not all(char in "0123456789abcdef" for char in self.rrd_sha256):
            raise ValueError(f"{self.episode_id}: rrd_bytes {self.rrd_bytes} and rrd_sha256 {self.rrd_sha256!r} do not name an rrd")


@dataclass(frozen=True, slots=True)
class DownloadedEpisode:
    """One verified episode on disk and its manifest row: what download yields and convert takes. The manifest is read
    once per run (``discover``, ``iter_download``) and each worker gets its rows, so no worker opens the 200 MB manifest."""

    rrd: Path
    """The episode as shipped: ``<raw root>/episodes/<episode_id>.rrd``, or a staging directory's copy."""
    row: ManifestRow
    """Its manifest row."""

    @property
    def episode_id(self) -> str:
        """GSI's episode id."""
        return self.row.episode_id


MANIFEST_COLUMNS: tuple[str, ...] = ("episode_id", "rrd_key", "rrd_bytes", "rrd_sha256", "duration_s", "task", "hf_shard", "hf_episode_index")


def manifest_rows(manifest: Path, episodes: Sequence[str] | None) -> list[ManifestRow]:
    """The manifest rows of ``episodes`` (every row when None), in manifest order.

    Pushes ``episode_id`` filtering into ``pyarrow.parquet.read_table`` so pyarrow prunes row groups
    whose statistics exclude ``episodes`` and materializes only the needed columns and matching rows.

    Raises:
        ValueError: A selected row has a null or mistyped field, or does not name an rrd.
    """
    if episodes is not None:
        unique_ids: list[str] = list(dict.fromkeys(episodes))
        if not unique_ids:
            return []
        table: pa.Table = pq.read_table(manifest, columns=list(MANIFEST_COLUMNS), filters=[("episode_id", "in", unique_ids)])
    else:
        table = pq.read_table(manifest, columns=list(MANIFEST_COLUMNS))
    rows: list[ManifestRow] = []
    for row in table.to_pylist():
        try:
            rows.append(from_dict(ManifestRow, row))
        except (SerdeError, ValueError) as error:  # ValueError: __post_init__
            raise ValueError(f"{manifest}: the row of {row['episode_id']} does not decode as a ManifestRow: {error}") from error
    return rows


@serde
@dataclass(frozen=True, slots=True)
class DenseUnit:
    """One timed caption unit, half-open in frames and in device-clock ns."""

    start_frame: int
    end_frame: int
    start_ns: int
    end_ns: int
    task_id: str
    low_level_task: str
    high_level_task: str


@serde
@dataclass(frozen=True, slots=True)
class DenseTask:
    """One high-level task of the episode."""

    task_id: str
    high_level_task: str


@serde
@dataclass(frozen=True, slots=True)
class DenseCaptions:
    """``/__properties/dense_captions:json`` (schema ``oss-10k.dense_captions.v1``), the fields dataforge reads."""

    schema: str
    episode_id: str
    n_frames: int
    episode_start_ns: int
    caption_mode: str
    caption: str
    scene: str
    tasks: list[DenseTask]
    units: list[DenseUnit]


@serde
@dataclass(frozen=True, slots=True)
class ProvenanceFile:
    """One upstream file the episode was built from."""

    sha256: str
    size_bytes: int


@serde
@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    """The release's manifest record of the episode."""

    release: str


@serde
@dataclass(frozen=True, slots=True)
class ProvenanceConverter:
    """GSI's script that wrote the rrd."""

    script: str
    script_sha256: str


@serde
@dataclass(frozen=True, slots=True)
class Provenance:
    """``/episode/provenance:json``, the fields dataforge keeps."""

    manifest_record: ProvenanceRecord
    files: dict[str, ProvenanceFile]
    converter: ProvenanceConverter


@serde
@dataclass(frozen=True, slots=True)
class SlamCoverage:
    """How much of the episode GSI's SLAM covers."""

    cover_frac: float
    frames_with_pose: int
    frames_without_pose: int
    n_gaps: int
    gap_max_s: float
    matched_frac: float


@serde
@dataclass(frozen=True, slots=True)
class SlamClip:
    """``/slam/clip_manifest:json`` (schema ``oss-10k.slam_clip.v1``), the fields dataforge keeps."""

    schema: str
    policy: str
    coverage: SlamCoverage


@serde
@dataclass(frozen=True, slots=True)
class SideCamera:
    """One side camera of ``/episode/calibration_six_view:json``."""

    intrinsics: list[float]
    T_cam_imu: list[list[float]]
    resolution: list[int]
    timeshift_cam_imu: float


@serde
@dataclass(frozen=True, slots=True)
class CalibrationSixView:
    """``/episode/calibration_six_view:json``: the side cameras, which ``/meta/calibration`` also holds."""

    side_cameras: dict[str, SideCamera]


@dataclass(frozen=True, slots=True)
class Extras:
    """What a RoboCap-10k episode ships beyond its cameras, SLAM and hands, typed and checked."""

    captions: DenseCaptions
    """The dense-caption record; its units are the shipped ``/captions`` rows (checked)."""
    provenance: Provenance
    """The upstream files and GSI's converter."""
    slam: SlamClip
    """The SLAM clip report."""
    gop: int
    """The videos' GOP length, from the yield index."""


def json_record[T](store: rrc.ChunkStore, entity: str, component: str, cls: type[T], source: Path) -> T:
    """A JSON blob GSI logs as one static string, decoded into ``cls``.

    Raises:
        ValueError: The blob does not decode into ``cls``.
    """
    text: str = static_value(store, entity, component)[0]
    try:
        return from_json(cls, text)
    except SerdeError as error:
        raise ValueError(f"{source}: {entity}:{component} does not decode as {cls.__name__}: {error}") from error


def read_extras(store: rrc.ChunkStore, rrd: Path, track: Episode, manifest: ManifestRow) -> Extras:
    """The extras of one episode, from its ``shipped_store``, after checking the dropped ones against what is kept.

    Args:
        store: The episode's ``shipped_store``.
        rrd: The episode rrd, named in errors.
        track: The episode read column-wise (``read_episode``).
        manifest: The episode's manifest row.

    Raises:
        ValueError: ``/captions`` differs from the dense-caption units; the yield index differs from the frames, capture
            times or ``is_usable`` flags; ``/episode/calibration_six_view`` differs from ``/meta/calibration``; or the rrd
            is not the manifest's episode.
    """
    captions: DenseCaptions = json_record(store, "/__properties/dense_captions", "json", DenseCaptions, rrd)
    if captions.episode_id != manifest.episode_id or captions.n_frames != len(track.frames):
        raise ValueError(
            f"{rrd}: dense captions name {captions.episode_id} with {captions.n_frames} frames, not {manifest.episode_id} with {len(track.frames)}"
        )
    shipped: pa.Table = store.reader(index="frame", contents="/captions").to_arrow_table().sort_by("frame")
    shipped_units: list[DenseUnit] = [
        DenseUnit(**{name: row[f"/captions:{name}"][0] for name in DenseUnit.__dataclass_fields__}) for row in shipped.to_pylist()
    ]
    if shipped_units != captions.units:
        raise ValueError(f"{rrd}: /captions differs from the dense-caption units")
    check_yield_index(store, track, rrd)
    check_calibration(store, rrd)
    gop: list[int] = static_value(store, "/meta/yield_index", "gop")
    return Extras(
        captions=captions,
        provenance=json_record(store, "/episode/provenance", "json", Provenance, rrd),
        slam=json_record(store, "/slam/clip_manifest", "json", SlamClip, rrd),
        gop=int(gop[0]),
    )


def check_yield_index(store: rrc.ChunkStore, track: Episode, rrd: Path) -> None:
    """The yield index repeats the frame clock and the usable flags; raise where it does not."""
    start_ns: int = int(static_value(store, "/__properties/episode", "start_ns")[0])
    source_start: int = int(static_value(store, "/__properties/episode", "source_frame_start")[0])
    frames: Int64[ndarray, "f"] = np.asarray(static_value(store, "/meta/yield_index", "frame_idx"), dtype=np.int64)
    capture: Int64[ndarray, "f"] = np.asarray(static_value(store, "/meta/yield_index", "t_ns"), dtype=np.int64)
    source: Int64[ndarray, "f"] = np.asarray(static_value(store, "/meta/yield_index", ":source_frame"), dtype=np.int64)  # ":": not the timeline
    usable: Bool[ndarray, "f 2"] = np.stack(
        [np.asarray(static_value(store, "/meta/yield_index", f"{side}_usable"), dtype=bool) for side in SIDES], axis=1
    )
    if not (
        np.array_equal(frames, track.frames)
        and np.array_equal(capture - start_ns, track.times_ns)
        and np.array_equal(source, track.frames + source_start)
        and np.array_equal(usable, track.usable)
    ):
        raise ValueError(f"{rrd}: /meta/yield_index differs from the frames, capture times or usable flags it repeats")


def check_calibration(store: rrc.ChunkStore, rrd: Path) -> None:
    """``/episode/calibration_six_view`` repeats ``/meta/calibration``'s side cameras; raise where it does not."""
    six_view: CalibrationSixView = json_record(store, "/episode/calibration_six_view", "json", CalibrationSixView, rrd)
    intrinsics: list[int | float] = static_value(store, "/meta/calibration", "K")
    resolution: list[int | float] = static_value(store, "/meta/calibration", "resolution")
    for name, camera in six_view.side_cameras.items():
        view: int = VIEWS.index(name)
        k: np.ndarray = np.asarray(intrinsics, dtype=np.float64).reshape(len(VIEWS), 3, 3)[view]
        same: bool = bool(
            np.allclose([k[0, 0], k[1, 1], k[0, 2], k[1, 2]], camera.intrinsics, rtol=0.0, atol=1e-6)
            and np.allclose(
                np.asarray(static_value(store, "/meta/calibration", f"{name}_T_cam_imu"), dtype=np.float64),
                np.asarray(camera.T_cam_imu).reshape(-1),
                atol=1e-9,
            )
            and np.isclose(
                float(np.asarray(static_value(store, "/meta/calibration", f"{name}_timeshift_cam_imu")).reshape(-1)[0]),
                camera.timeshift_cam_imu,
                atol=1e-12,
            )
            and [int(value) for value in np.asarray(resolution).reshape(len(VIEWS), 2)[view]] == camera.resolution
        )
        if not same:
            raise ValueError(f"{rrd}: /episode/calibration_six_view's {name} differs from /meta/calibration")
