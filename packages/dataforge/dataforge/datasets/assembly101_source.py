"""Assembly101 JSON boundaries and columnar hand streams."""

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias, TypeVar

import numpy as np
import orjson
from jaxtyping import Float32, Float64, Int64
from numpy import ndarray
from serde import from_dict, serde
from simplecv.data.skeleton.assembly_hands import assembly21_to_coco133_batch

from dataforge.hands import ROWS_PER_2D_BATCH, ROWS_PER_3D_BATCH, coco133_from_hands, coco133_scores_from_hands
from dataforge.records import read_csv_float_matrix, read_json

FRAME_RATE: int = 60
ANNOTATION_RATE: int = 30
EGO_RIG: int = 8
EXO_SERIALS: tuple[str, ...] = ("C10095", "C10115", "C10118", "C10119", "C10379", "C10390", "C10395", "C10404")
MIRROR_REPO: str = "pablovela5620/assembly101-720p"
MIRROR_REVISION: str = "001839131530cee9b2deb9ca66c025998d10cba4"
OFFICIAL_REPO: str = "cvml-nus/assembly101"
OFFICIAL_REVISION: str = "bfc15ea5e3f0bc8f8c232af6c1b45aa137a9d967"
SOURCE_REVISION: str = f"mirror {MIRROR_REVISION}; official {OFFICIAL_REVISION}"
VIDEO_DIR: str = "videos/av1-720-new"
CLOCK_SOURCE: str = "frame_index/60: documented 60 fps; AssemblyPoses timestamp = t0 + k/60 (1 ms rounding); mirror PTS CFR 1/60"
SHARED_POSE_MEMBER: str = "camera_extrinsics_fixed"
"""Every sequence's fixed extrinsics stay on disk: calibration resolves a session by matching them."""
POSE_MEMBERS: tuple[str, ...] = ("camera_extrinsics_ego", "landmarks3D", "landmarks2D", "hand_confidences", "timestamp")
"""Per-sequence pose members, deleted with the sequence's videos once it is converted."""
T = TypeVar("T")


def read_record(path: Path, cls: type[T]) -> T:  # noqa: UP047
    """Decode a numpy-valued map through a dataclass root (pyserde needs one for a map), naming decode failures."""
    return read_json(path, cls, text='{"data": ' + path.read_text() + "}")


def pose_path(root: Path, member: str, sequence: str) -> Path:
    """Member location in the release's extracted archive layout."""
    return root / "assembly101_camera_and_hand_poses" / member / f"{sequence}.json"


HandRows: TypeAlias = tuple[Int64[ndarray, "n"], Float32[ndarray, "n 133 d"], Float32[ndarray, "n 133"]]


def read_confidence(path: Path) -> dict[int, Float32[ndarray, "2"]]:
    """Decode a confidence stream once, retaining real frame keys."""
    rows: dict[str, dict[str, float]] = orjson.loads(path.read_bytes())
    try:
        values: Float64[ndarray, "n 2"] = np.asarray([[row["0"], row["1"]] for row in rows.values()], dtype=np.float64).reshape(-1, 2)
    except KeyError as error:
        raise ValueError(f"{path}: missing hand confidence key {error}") from error
    if not ((values >= 0.0) & (values <= 1.0)).all():
        raise ValueError(f"{path}: hand confidence must lie in [0, 1]")
    columns: Float32[ndarray, "n 2"] = values.astype(np.float32)
    return {int(key): columns[index] for index, key in enumerate(rows)}


_CSV_DELETE_COMPACT: bytes = b":[]{} \t\r"
_CSV_DELETE_MULTILINE: bytes = b":[]{} \t\r\n"


def _parse_hand_chunks_csv(chunks: list[bytes], dimensions: int, *, has_newlines: bool) -> Float32[ndarray, "m 21 d"]:
    """Parse raw JSON hand-array byte slices directly in Arrow C++ as float64 -> float32 (exact IEEE parity)."""
    n_cols: int = 21 * dimensions
    if not chunks:
        return np.empty((0, 21, dimensions), dtype=np.float32)
    if has_newlines:
        cleaned: bytes = b";".join(chunks).translate(None, _CSV_DELETE_MULTILINE).replace(b",;", b"\n").replace(b";", b"\n").rstrip(b",")
    else:
        cleaned = b"\n".join(chunks).translate(None, _CSV_DELETE_COMPACT).replace(b",\n", b"\n").rstrip(b",")
    parsed: Float32[ndarray, "m c"] = read_csv_float_matrix(
        cleaned,
        n_cols=n_cols,
        expected_rows=len(chunks),
        allow_nulls=False,
        context=f"expected 21 x {dimensions} hand coordinates",
    ).astype(np.float32)
    return parsed.reshape(-1, 21, dimensions)


def _iter_sorted_frame_batches(
    frame_ids: list[int], batch_size: int
) -> Iterator[tuple[Int64[ndarray, "n"], list[int]]]:
    """Sort scanned numeric frame keys stably and yield ``(frames, source_indices)`` batches."""
    if not frame_ids:
        return
    frames_all: Int64[ndarray, "t"] = np.array(frame_ids, dtype=np.int64)
    order: Int64[ndarray, "t"] = np.argsort(frames_all, kind="mergesort")
    for start in range(0, len(order), batch_size):
        batch_order: Int64[ndarray, "n"] = order[start : start + batch_size]
        yield frames_all[batch_order], batch_order.tolist()


def _scan_hand_arrays(
    path: Path,
    *,
    camera_names: tuple[str, ...] | None,
    frame_limit: int | None,
) -> tuple[list[int], list[list[tuple[int, int, bytes]]], bool]:
    """Scan Assembly101 3D (``camera_names=None``) or 2D landmark JSON once, validating keys, values and cameras."""
    raw: bytes = path.read_bytes()
    has_newlines: bool = b"\n" in raw
    cam_map: dict[bytes, int] | None = (
        {name.encode(): idx for idx, name in enumerate(camera_names)} if camera_names is not None else None
    )
    expected_cams: set[int] = set(range(len(camera_names))) if camera_names is not None else set()
    hand_depth: int = 2 if cam_map is None else 3
    parts: list[bytes] = raw.split(b'"')
    del raw
    if not parts[0].lstrip(b" \t\r\n").startswith(b"{"):
        raise ValueError(f"{path}: expected top-level JSON object")
    frame_ids: list[int] = []
    frame_entries: list[list[tuple[int, int, bytes]]] = []
    keep_frame: bool = False
    cur_frame: int = -1
    cur_cam: int = 0 if cam_map is None else -1
    seen_cams: set[int] = set()
    depth: int = parts[0].count(b"{") - parts[0].count(b"}")

    def check_frame_cameras() -> None:
        if camera_names is not None and keep_frame and seen_cams != expected_cams:
            missing: list[str] = [camera_names[idx] for idx in sorted(expected_cams - seen_cams)]
            raise KeyError(f"{path}: frame {cur_frame} missing camera(s) {missing}")

    for i in range(1, len(parts) - 1, 2):
        key_bytes: bytes = parts[i]
        val_bytes: bytes = parts[i + 1]
        if depth == 1:
            check_frame_cameras()
            try:
                cur_frame = int(key_bytes)
            except ValueError as error:
                raise ValueError(f"{path}: invalid frame key {key_bytes!r}") from error
            keep_frame = frame_limit is None or cur_frame < frame_limit
            if cam_map is not None:
                cur_cam = -1
                seen_cams.clear()
            if keep_frame:
                if not val_bytes.lstrip(b": \t\r\n").startswith(b"{"):
                    raise ValueError(f"{path}: frame {cur_frame}: expected JSON object")
                frame_ids.append(cur_frame)
                frame_entries.append([])
            depth += val_bytes.count(b"{") - val_bytes.count(b"}")
        elif cam_map is not None and depth == 2 and keep_frame:
            cur_cam = cam_map.get(key_bytes, -1)
            if cur_cam >= 0:
                if not val_bytes.lstrip(b": \t\r\n").startswith(b"{"):
                    raise ValueError(f"{path}: frame {cur_frame}, camera {key_bytes!r}: expected JSON object")
                seen_cams.add(cur_cam)
            depth += val_bytes.count(b"{") - val_bytes.count(b"}")
        elif depth == hand_depth and keep_frame and cur_cam >= 0:
            if key_bytes != b"0" and key_bytes != b"1":
                raise ValueError(f"{path}: frame {cur_frame}: unexpected hand key {key_bytes!r}")
            stripped: bytes = val_bytes.lstrip(b": \t\r\n")
            if stripped.startswith(b"["):
                if b"]" not in stripped:
                    raise ValueError(f"{path}: frame {cur_frame}: malformed hand array for key {key_bytes!r}")
                frame_entries[-1].append((cur_cam, 0 if key_bytes == b"0" else 1, val_bytes))
                tail: bytes = val_bytes.rsplit(b"]", 1)[-1]
                depth += tail.count(b"{") - tail.count(b"}")
            elif stripped.startswith(b"null"):
                after_null: bytes = stripped[4:].lstrip(b" \t\r\n")
                if after_null and after_null[0:1] not in (b",", b"}"):
                    raise ValueError(f"{path}: frame {cur_frame}: unexpected hand value for key {key_bytes!r}")
                depth += after_null.count(b"{") - after_null.count(b"}")
            else:
                raise ValueError(f"{path}: frame {cur_frame}: hand key {key_bytes!r} must be list or null")
        else:
            depth += val_bytes.count(b"{") - val_bytes.count(b"}")
    check_frame_cameras()
    if depth != 0:
        raise ValueError(f"{path}: unbalanced braces in landmark JSON")
    return frame_ids, frame_entries, has_newlines


def read_hand_rows(
    path: Path,
    confidence: dict[int, Float32[ndarray, "2"]],
    *,
    dimensions: int,
    scale: float,
    frame_limit: int | None,
) -> Iterator[HandRows]:
    """Read 3D once; sort numeric keys and parse batches directly via Arrow CSV without per-float Python objects."""
    batch_size: int = ROWS_PER_3D_BATCH if dimensions == 3 else ROWS_PER_2D_BATCH
    frame_ids, frame_entries, has_newlines = _scan_hand_arrays(path, camera_names=None, frame_limit=frame_limit)
    scale_f32: np.float32 = np.float32(scale)
    for frames, src_indices in _iter_sorted_frame_batches(frame_ids, batch_size):
        local_f: list[int] = []
        local_h: list[int] = []
        chunks: list[bytes] = []
        for local_idx, src_idx in enumerate(src_indices):
            for _, hand_idx, chunk in frame_entries[src_idx]:
                local_f.append(local_idx)
                local_h.append(hand_idx)
                chunks.append(chunk)
            frame_entries[src_idx] = []
        joints: Float32[ndarray, "n 2 21 d"] = np.full((len(frames), 2, 21, dimensions), np.nan, dtype=np.float32)
        if chunks:
            parsed: Float32[ndarray, "m 21 d"] = _parse_hand_chunks_csv(chunks, dimensions, has_newlines=has_newlines)
            joints[np.array(local_f, dtype=np.intp), np.array(local_h, dtype=np.intp)] = parsed
            joints *= scale_f32
        confidence_batch: Float32[ndarray, "n 2"] = np.stack([confidence[f] for f in frames.tolist()])
        positions, scores = coco133_from_hands(joints, confidence_batch)
        yield frames, positions, scores


def read_pixels(
    path: Path, confidence: dict[int, Float32[ndarray, "2"]], camera_scales: dict[str, float], frame_limit: int | None
) -> Iterator[tuple[str, HandRows]]:
    """Read the large 2D member once; parse each object-store-sized batch via Arrow CSV and share batch scores across cameras."""
    cam_items: list[tuple[str, float]] = list(camera_scales.items())
    camera_names: tuple[str, ...] = tuple(cam for cam, _ in cam_items)
    n_cams: int = len(cam_items)
    frame_ids, frame_entries, has_newlines = _scan_hand_arrays(
        path, camera_names=camera_names, frame_limit=frame_limit
    )
    for frames, src_indices in _iter_sorted_frame_batches(frame_ids, ROWS_PER_2D_BATCH):
        local_c: list[int] = []
        local_f: list[int] = []
        local_h: list[int] = []
        chunks: list[bytes] = []
        for local_idx, src_idx in enumerate(src_indices):
            for cam_idx, hand_idx, chunk in frame_entries[src_idx]:
                local_c.append(cam_idx)
                local_f.append(local_idx)
                local_h.append(hand_idx)
                chunks.append(chunk)
            frame_entries[src_idx] = []
        joints_all: Float32[ndarray, "c n 2 21 2"] = np.full((n_cams, len(frames), 2, 21, 2), np.nan, dtype=np.float32)
        if chunks:
            parsed: Float32[ndarray, "m 21 2"] = _parse_hand_chunks_csv(chunks, 2, has_newlines=has_newlines)
            joints_all[np.array(local_c, dtype=np.intp), np.array(local_f, dtype=np.intp), np.array(local_h, dtype=np.intp)] = parsed
        confidence_batch: Float32[ndarray, "n 2"] = np.stack([confidence[f] for f in frames.tolist()])
        scores: Float32[ndarray, "n 133"] = coco133_scores_from_hands(confidence_batch)
        for cam_idx, (camera, scale) in enumerate(cam_items):
            cam_joints: Float32[ndarray, "n 2 21 2"] = joints_all[cam_idx]
            if scale != 1.0:
                cam_joints *= np.float32(scale)
            yield camera, (frames, assembly21_to_coco133_batch(cam_joints), scores)


def read_transforms(path: Path) -> dict[str, Float64[ndarray, "4 4"]]:
    """Read fixed world-from-camera transforms; translations remain in source mm."""
    return read_record(path, FixedTransforms).data


@serde
@dataclass(frozen=True, slots=True)
class FixedTransforms:
    """Typed envelope for the source's bare camera map."""

    data: dict[str, Float64[ndarray, "4 4"]]
    """World-from-camera transforms, source mm."""


@serde
@dataclass(frozen=True, slots=True)
class EgoTransforms:
    """Typed envelope for the source's frame-keyed headset transforms."""

    data: dict[str, dict[str, Float64[ndarray, "4 4"]]]
    """World-from-camera transforms, source mm."""


@serde
@dataclass(frozen=True, slots=True)
class ManifestRow:
    """Mirror coverage facts distinguish absent poses from incomplete downloads."""

    sequence_name: str
    """Upstream sequence directory."""
    video_only: Literal["True", "False"]
    """CSV boolean spelling."""


def read_manifest(root: Path) -> dict[str, bool]:
    """Return pose expectations when the mirror inventory is present."""
    path: Path = root / "manifests/sequences.csv"
    if not path.is_file():
        return {}
    result: dict[str, bool] = {}
    with path.open(newline="") as handle:
        for raw in csv.DictReader(handle):
            row: ManifestRow = from_dict(ManifestRow, raw)
            result[row.sequence_name] = row.video_only == "False"
    return result
