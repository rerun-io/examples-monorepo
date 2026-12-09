"""Sequential EPFL sidecar readers; no writes to the source tree."""

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import ClassVar, Literal, NoReturn

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
from jaxtyping import Bool, Float32, Float64, Int64
from numpy import ndarray
from serde import SerdeError, coerce, from_dict, serde

from dataforge import hands, schema
from dataforge.records import read_csv_float_matrix, read_json

SOURCE_REVISION: str = "b91f2df8027e4d7e529939e78f856463f64a58cd"
CLOCK_SOURCE: str = "timestamps.txt (Azure Kinect device clock, µs), one row per RGB frame; row i = video frame i = pose row i"
BATCH_SIZE: int = hands.ROWS_PER_3D_BATCH
"""Rows per pose/HoloLens batch: matches ``hands.ROWS_PER_3D_BATCH`` (768) so 3D writes emit one chunk per batch."""
CAMERA_NAMES: tuple[str, ...] = ("output0", *(f"{bank}output{i}" for bank in ("A", "B") for i in range(4)), "hololens")
"""Numeric camera order used by upstream; HoloLens follows nine exo cameras."""
EXO_CAMERAS: tuple[str, ...] = CAMERA_NAMES[:-1]
EXO_RIGS: tuple[int, ...] = tuple(range(len(EXO_CAMERAS)))
EGO_RIG: int = len(EXO_CAMERAS)
EXO_SIZE: tuple[int, int] = (1280, 720)
"""Exo RGB width and height."""
HOLO_SIZE: tuple[int, int] = (896, 504)
"""HoloLens RGB width and height."""
HAND_L2_THRESHOLD: float = 0.06
"""Upstream rejects MANO fits whose residual reaches this value."""
BODY_L2_THRESHOLD: float = 0.09
"""Upstream rejects SMPL fits whose residual reaches this value."""


def read_timestamps(path: Path) -> Int64[ndarray, "n"]:
    """Preserve the unshifted device clock, including skipped device ticks."""
    with path.open() as handle:
        times = np.fromiter((int(line) * 1000 for line in handle), dtype=np.int64)
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError(f"{path}: timestamps must be nonempty and increasing")
    return times


@serde
@dataclass(frozen=True, slots=True)
class ExoCamera:
    """Static RGB calibration; unknown depth fields are outside this port."""

    K: Float64[ndarray, "3 3"]
    """RGB intrinsics."""
    dist: Float64[ndarray, "8"]
    """Full rational distortion coefficients."""
    word2cam: Float64[ndarray, "4 4"]
    """World to static camera, with the release's spelling."""
    size: ClassVar[tuple[int, int]] = EXO_SIZE
    """RGB width and height."""
    camera_model: ClassVar[str] = "OpenCV rational Brown-Conrady (8 coefficients)"
    """Projection model for the shipped distortion."""


@serde
@dataclass(frozen=True, slots=True)
class EgoCamera:
    """HoloLens intrinsics; its moving pose comes from a separate CSV."""

    K: Float64[ndarray, "3 3"]
    """RGB intrinsics."""
    dist: Float64[ndarray, "8"]
    """Shipped zero distortion coefficients."""
    size: ClassVar[tuple[int, int]] = HOLO_SIZE
    """RGB width and height."""
    camera_model: ClassVar[str] = "pinhole"
    """Undistorted HoloLens projection."""


@serde
@dataclass(frozen=True, slots=True)
class CameraMatrixFile:
    """``meta_data/camera_matrix.json``: the nine exo cameras (``EXO_CAMERAS``) and the HoloLens; other entries are allowed."""

    output0: ExoCamera
    Aoutput0: ExoCamera
    Aoutput1: ExoCamera
    Aoutput2: ExoCamera
    Aoutput3: ExoCamera
    Boutput0: ExoCamera
    Boutput1: ExoCamera
    Boutput2: ExoCamera
    Boutput3: ExoCamera
    hololens: EgoCamera


def read_cameras(path: Path) -> tuple[dict[str, ExoCamera], EgoCamera]:
    """Decode the nine static cameras, in ``EXO_CAMERAS`` order, and the separate HoloLens calibration."""
    file: CameraMatrixFile = read_json(path, CameraMatrixFile)
    exo: tuple[ExoCamera, ...] = (
        file.output0,
        file.Aoutput0,
        file.Aoutput1,
        file.Aoutput2,
        file.Aoutput3,
        file.Boutput0,
        file.Boutput1,
        file.Boutput2,
        file.Boutput3,
    )
    return dict(zip(EXO_CAMERAS, exo, strict=True)), file.hololens


@dataclass(frozen=True, slots=True)
class FitSpec:
    """Source layout, rejection rule and destinations of one released fit."""

    name: Literal["left", "right", "body"]
    """Fit name on a pose row."""
    file: Literal["pose3d_mano.csv", "pose3d_smpl.csv"]
    """Source CSV basename."""
    prefix: str
    """Prefix of parameter columns."""
    residual: str
    """Residual column name."""
    pose_size: int
    """Number of axis-angle parameters."""
    threshold: float
    """Residual at which the fit is rejected."""
    coco: slice
    """Destination slots in COCO-133."""
    source: slice
    """Joint rows in the source CSV."""
    parameters_path: str
    """Raw parameter entity."""


# TODO: EPFL logs no meshes (per-frame SMPL and MANO meshes made the preview card read ~5.8 GB per session). Convert
# the SMPL body and the MANO hands to SOMA and log them at the XLO level, as dataforge/soma_x.py and
# dataforge/apis/soma_x.py do for hands (the SOMA-X fit by packages/somafit, logged at soma_x.LOD = "xlo").
FITS: tuple[FitSpec, ...] = (
    FitSpec(
        "left",
        "pose3d_mano.csv",
        "left_",
        "l2_dist_left",
        48,
        HAND_L2_THRESHOLD,
        slice(91, 112),
        slice(0, 21),
        schema.hand_mano_path("left"),
    ),
    FitSpec(
        "right",
        "pose3d_mano.csv",
        "right_",
        "l2_dist_right",
        48,
        HAND_L2_THRESHOLD,
        slice(112, 133),
        slice(21, 42),
        schema.hand_mano_path("right"),
    ),
    FitSpec(
        "body",
        "pose3d_smpl.csv",
        "",
        "l2_dist",
        72,
        BODY_L2_THRESHOLD,
        slice(0, 17),
        slice(0, 17),
        schema.body_path("smpl"),
    ),
)
"""The three independent fits in each matched pair of source rows."""


@serde
@dataclass(frozen=True, slots=True)
class FitParameters:
    """One shipped model fit, preserving its raw parameters and residual."""

    poses: Float32[ndarray, "p"]
    """Full axis-angle pose with root placeholder."""
    Rh: Float32[ndarray, "3"]
    """Root rotation."""
    Th: Float32[ndarray, "3"]
    """Origin-pivot translation in metres."""
    shapes: Float32[ndarray, "10"]
    """Per-row shape coefficients."""
    l2_dist: float
    """Shipped residual, NaN when empty."""


@dataclass(frozen=True, slots=True)
class Fit:
    """Decoded parameters with the source fit specification."""

    parameters: FitParameters
    """Raw source values, including rejected parameters."""
    spec: FitSpec
    """Source layout and rejection rule."""

    @property
    def accepted(self) -> bool:
        """Upstream rejects empty, nonfinite, and threshold-or-larger residuals."""
        return bool(np.isfinite(self.parameters.l2_dist) and self.parameters.l2_dist < self.spec.threshold)


@serde(type_check=coerce)
@dataclass(frozen=True, slots=True)
class Measurements:
    """Typed measurement columns at the CSV boundary."""

    rgb_frameid: int
    """Original capture frame number."""
    kp3ds: Float32[ndarray, "j 3"]
    """Shipped world joints in metres."""
    kp3ds_conf: Float32[ndarray, "j"]
    """Shipped per-joint confidence."""

    def __post_init__(self) -> None:
        if len(self.kp3ds) != len(self.kp3ds_conf):
            raise ValueError("joint and confidence counts differ")


@dataclass(frozen=True, slots=True)
class PoseRow:
    """One matched pair of pose CSV rows."""

    rgb_frameid: int
    """Frame number in the untrimmed capture."""
    positions: Float32[ndarray, "133 3"]
    """Shipped COCO world positions, rejected fits masked."""
    confidence: Float32[ndarray, "133"]
    """Shipped confidence, never residual-derived."""
    left: Fit
    """Left MANO fit."""
    right: Fit
    """Right MANO fit."""
    body: Fit
    """SMPL fit."""


@dataclass(frozen=True, slots=True)
class FitBatch:
    """One contiguous columnar batch of raw parameters for a single fit."""

    poses: Float32[ndarray, "n p"]
    """Full axis-angle poses with root placeholder."""
    Rh: Float32[ndarray, "n 3"]
    """Root rotations."""
    Th: Float32[ndarray, "n 3"]
    """Origin-pivot translations in metres."""
    shapes: Float32[ndarray, "n 10"]
    """Per-row shape coefficients."""
    l2_dist: Float64[ndarray, "n"]
    """Shipped residuals, NaN when empty."""


@dataclass(frozen=True, slots=True)
class PoseBatch:
    """One contiguous columnar batch of matched pose CSV rows."""

    rgb_frameid: Int64[ndarray, "n"]
    """Frame numbers in the untrimmed capture."""
    positions: Float32[ndarray, "n 133 3"]
    """Shipped COCO world positions, rejected fits masked."""
    confidence: Float32[ndarray, "n 133"]
    """Shipped confidence, never residual-derived."""
    fits: dict[Literal["left", "right", "body"], FitBatch]
    """Raw parameter batches keyed by fit name."""

    def __len__(self) -> int:
        return int(self.rgb_frameid.shape[0])

    @classmethod
    def from_rows(cls, rows: list[PoseRow]) -> "PoseBatch":
        """Pack per-row ``PoseRow`` objects into a columnar ``PoseBatch`` (for test comparisons)."""
        def pack(fits: list[Fit]) -> FitBatch:
            return FitBatch(
                poses=np.stack([fit.parameters.poses for fit in fits]),
                Rh=np.stack([fit.parameters.Rh for fit in fits]),
                Th=np.stack([fit.parameters.Th for fit in fits]),
                shapes=np.stack([fit.parameters.shapes for fit in fits]),
                l2_dist=np.array([fit.parameters.l2_dist for fit in fits], dtype=np.float64),
            )

        return cls(
            rgb_frameid=np.array([row.rgb_frameid for row in rows], dtype=np.int64),
            positions=np.stack([row.positions for row in rows]),
            confidence=np.stack([row.confidence for row in rows]),
            fits={
                "left": pack([row.left for row in rows]),
                "right": pack([row.right for row in rows]),
                "body": pack([row.body for row in rows]),
            },
        )


def array_cell(value: str) -> list:
    """CSV arrays are JSON with occasional lowercase nan tokens."""
    return json.loads(value.replace("nan", "NaN"))


def parse_pose_row(mano: dict[str, str], smpl: dict[str, str]) -> PoseRow:
    """Join the two fit streams by rgb_frameid and apply upstream per-fit gates."""
    measurements = [
        from_dict(Measurements, {"rgb_frameid": raw["rgb_frameid"], "kp3ds": array_cell(raw["kp3ds"]), "kp3ds_conf": array_cell(raw["kp3ds_conf"])})
        for raw in (mano, smpl)
    ]
    hand, body = measurements
    frame = hand.rgb_frameid
    if frame != body.rgb_frameid:
        raise ValueError(f"rgb_frameid mismatch: {frame} != {smpl['rgb_frameid']}")
    fits: list[Fit] = []
    xyz: Float32[ndarray, "133 3"] = np.full((133, 3), np.nan, dtype=np.float32)
    confidence: Float32[ndarray, "133"] = np.zeros(133, dtype=np.float32)
    sources = {"pose3d_mano.csv": (mano, hand), "pose3d_smpl.csv": (smpl, body)}
    for file, (_, measurement) in sources.items():
        expected: int = max(spec.source.stop for spec in FITS if spec.file == file)
        if len(measurement.kp3ds) != expected:
            raise ValueError(f"{file}: expected {expected} source joints")
    for spec in FITS:
        raw, measurement = sources[spec.file]
        fields = {name: array_cell(raw[spec.prefix + name]) for name in ("poses", "Rh", "Th", "shapes")}
        residual: str = raw[spec.residual]
        parameters: FitParameters = from_dict(FitParameters, {**fields, "l2_dist": float(residual) if residual.strip() else float("nan")})
        fit: Fit = Fit(parameters, spec)
        if fit.parameters.poses.size != spec.pose_size:
            raise ValueError("incorrect pose parameter count")
        fits.append(fit)
        if fit.accepted:
            xyz[spec.coco] = measurement.kp3ds[spec.source]
            confidence[spec.coco] = np.nan_to_num(measurement.kp3ds_conf[spec.source], nan=0.0)
    confidence[~np.isfinite(xyz).all(axis=1)] = 0.0
    return PoseRow(frame, xyz, confidence, *fits)


_CSV_NULLS: list[str] = ["", " ", "nan", "NaN", "NAN"]
_CSV_READ_OPTS: pacsv.ReadOptions = pacsv.ReadOptions(use_threads=False, block_size=64 * 1024 * 1024)


def _columns_for(file_name: str) -> tuple[str, ...]:
    """Derive CSV column names for one pose CSV from ``FITS``."""
    cols: list[str] = ["rgb_frameid", "kp3ds", "kp3ds_conf"]
    for spec in FITS:
        if spec.file == file_name:
            cols.extend(f"{spec.prefix}{field}" for field in ("poses", "Rh", "Th", "shapes"))
            cols.append(spec.residual)
    return tuple(cols)


_MANO_COLUMNS: tuple[str, ...] = _columns_for("pose3d_mano.csv")
_SMPL_COLUMNS: tuple[str, ...] = _columns_for("pose3d_smpl.csv")
_RESIDUAL_COLUMNS: frozenset[str] = frozenset(spec.residual for spec in FITS)
_SOURCE_JOINTS: dict[str, int] = {
    file_name: max(spec.source.stop for spec in FITS if spec.file == file_name)
    for file_name in ("pose3d_mano.csv", "pose3d_smpl.csv")
}


def _parse_large_string_floats(
    col: pa.LargeStringArray,
    *,
    width: int,
    nested: bool = False,
) -> Float64[ndarray, "n w"]:
    """Parse JSON-array CSV cells into ``[n, width]`` float64 via Arrow C++, validating every cell's width."""
    n_rows: int = len(col)
    if n_rows == 0:
        return np.empty((0, width), dtype=np.float64)
    if col.null_count:
        raise ValueError("unexpected empty float array cell")
    offsets: Int64[ndarray, "o"] = np.frombuffer(col.buffers()[1], dtype=np.int64, count=n_rows + 1, offset=col.offset * 8)
    raw: bytes = memoryview(col.buffers()[2])[int(offsets[0]) : int(offsets[-1])].tobytes()
    compact: bytes = raw.translate(None, b" \t\r\n")
    sep: bytes = b"]][[" if nested else b"]["
    csv_bytes: bytes = compact.replace(sep, b"\n").translate(None, b"[]")
    return read_csv_float_matrix(
        csv_bytes,
        n_cols=width,
        expected_rows=n_rows,
        null_values=_CSV_NULLS,
        allow_nulls=True,
        context="EPFL float cell batch",
    )


def _read_pose_table(path: Path, columns: tuple[str, ...]) -> pa.Table:
    """Read one EPFL pose CSV with Arrow C++ selecting only the needed columns."""
    col_types: dict[str, pa.DataType] = {
        name: pa.int64() if name == "rgb_frameid" else (pa.float64() if name in _RESIDUAL_COLUMNS else pa.large_string())
        for name in columns
    }
    conv: pacsv.ConvertOptions = pacsv.ConvertOptions(
        include_columns=list(columns),
        column_types=col_types,
        null_values=_CSV_NULLS,
        strings_can_be_null=True,
    )
    try:
        return pacsv.read_csv(path, read_options=_CSV_READ_OPTS, convert_options=conv).combine_chunks()
    except (pa.ArrowInvalid, pa.ArrowKeyError) as error:
        raise ValueError(f"{path}: {error}") from error


def _raise_pose_slice_error(root: Path, start: int, stop: int, cause: Exception) -> NoReturn:
    """Run ``parse_pose_row`` over ``[start:stop]`` solely to locate and raise the exact bad row error."""
    mano_path: Path = root / "pose3d_mano.csv"
    smpl_path: Path = root / "pose3d_smpl.csv"
    with mano_path.open(newline="") as mano_handle, smpl_path.open(newline="") as smpl_handle:
        pairs = islice(zip(csv.DictReader(mano_handle), csv.DictReader(smpl_handle), strict=False), start, stop)
        for index, (mano_row, smpl_row) in enumerate(pairs, start=start):
            try:
                parse_pose_row(mano_row, smpl_row)
            except (SerdeError, ValueError, KeyError) as error:
                raise ValueError(f"{root}: invalid pose row {index}: {error}") from error
    raise ValueError(f"{root}: invalid pose batch [{start}:{stop}]: {cause}") from cause


def pose_column_batches(root: Path, count: int, *, total: int | None = None) -> Iterator[PoseBatch]:
    """Read at most ``count`` rows directly into columnar ``PoseBatch`` objects of ``BATCH_SIZE`` rows via Arrow C++."""
    mano_tbl: pa.Table = _read_pose_table(root / "pose3d_mano.csv", _MANO_COLUMNS)
    smpl_tbl: pa.Table = _read_pose_table(root / "pose3d_smpl.csv", _SMPL_COLUMNS)

    n_mano: int = mano_tbl.num_rows
    n_smpl: int = smpl_tbl.num_rows
    if min(n_mano, n_smpl) < count:
        if n_mano != n_smpl:
            raise ValueError(f"{root}: pose CSV row counts differ")
        raise ValueError(f"{root}: pose rows do not match expected count {count}")
    if (total is None or count == total) and (n_mano != count or n_smpl != count):
        if n_mano != n_smpl:
            raise ValueError(f"{root}: pose CSV row counts differ")
        raise ValueError(f"{root}: pose rows do not match expected count {count}")
    if count == 0:
        return

    id_columns: list[pa.Array] = [table["rgb_frameid"].chunk(0).slice(0, count) for table in (mano_tbl, smpl_tbl)]
    for column in id_columns:  # an empty cell is a null, which to_numpy would turn into a float NaN
        if column.null_count:
            raise ValueError(f"{root}: invalid pose row {column.is_null().index(True).as_py()}: empty rgb_frameid")
    mano_ids: Int64[ndarray, "c"] = id_columns[0].to_numpy(zero_copy_only=False)
    smpl_ids: Int64[ndarray, "c"] = id_columns[1].to_numpy(zero_copy_only=False)
    mismatch_idx: Int64[ndarray, "m"] = np.flatnonzero(mano_ids != smpl_ids)
    if mismatch_idx.size:
        bad: int = int(mismatch_idx[0])
        raise ValueError(f"{root}: invalid pose row {bad}: rgb_frameid mismatch: {mano_ids[bad]} != {smpl_ids[bad]}")
    if count > 1:
        non_consec: Int64[ndarray, "k"] = np.flatnonzero(np.diff(mano_ids) != 1)
        if non_consec.size:
            raise ValueError(f"{root}: rgb_frameid is not consecutive at row {int(non_consec[0]) + 1}")

    l2_by_fit: dict[Literal["left", "right", "body"], Float64[ndarray, "c"]] = {
        spec.name: (mano_tbl if spec.file == "pose3d_mano.csv" else smpl_tbl)[spec.residual]
        .chunk(0)
        .slice(0, count)
        .to_numpy(zero_copy_only=False)
        .astype(np.float64, copy=False)
        for spec in FITS
    }
    cols_by_file: dict[str, dict[str, pa.LargeStringArray]] = {
        "pose3d_mano.csv": {name: mano_tbl[name].chunk(0) for name in _MANO_COLUMNS if name != "rgb_frameid" and name not in _RESIDUAL_COLUMNS},
        "pose3d_smpl.csv": {name: smpl_tbl[name].chunk(0) for name in _SMPL_COLUMNS if name != "rgb_frameid" and name not in _RESIDUAL_COLUMNS},
    }

    for start in range(0, count, BATCH_SIZE):
        stop: int = min(start + BATCH_SIZE, count)
        n: int = stop - start
        try:
            kp_by_file: dict[str, Float32[ndarray, "n j 3"]] = {}
            cf_by_file: dict[str, Float32[ndarray, "n j"]] = {}
            for file_name, n_joints in _SOURCE_JOINTS.items():
                file_cols = cols_by_file[file_name]
                kp_by_file[file_name] = (
                    _parse_large_string_floats(file_cols["kp3ds"].slice(start, n), width=n_joints * 3, nested=True)
                    .astype(np.float32)
                    .reshape(n, n_joints, 3)
                )
                cf_by_file[file_name] = _parse_large_string_floats(
                    file_cols["kp3ds_conf"].slice(start, n), width=n_joints
                ).astype(np.float32)

            fit_batches: dict[Literal["left", "right", "body"], FitBatch] = {
                spec.name: FitBatch(
                    poses=_parse_large_string_floats(cols_by_file[spec.file][spec.prefix + "poses"].slice(start, n), width=spec.pose_size).astype(np.float32),
                    Rh=_parse_large_string_floats(cols_by_file[spec.file][spec.prefix + "Rh"].slice(start, n), width=3).astype(np.float32),
                    Th=_parse_large_string_floats(cols_by_file[spec.file][spec.prefix + "Th"].slice(start, n), width=3).astype(np.float32),
                    shapes=_parse_large_string_floats(cols_by_file[spec.file][spec.prefix + "shapes"].slice(start, n), width=10).astype(np.float32),
                    l2_dist=l2_by_fit[spec.name][start:stop],
                )
                for spec in FITS
            }
        except (pa.ArrowInvalid, ValueError) as error:
            _raise_pose_slice_error(root, start, stop, error)

        positions: Float32[ndarray, "n 133 3"] = np.full((n, 133, 3), np.nan, dtype=np.float32)
        confidence: Float32[ndarray, "n 133"] = np.zeros((n, 133), dtype=np.float32)
        for spec in FITS:
            fit_b: FitBatch = fit_batches[spec.name]
            accepted: Bool[ndarray, "n"] = np.isfinite(fit_b.l2_dist) & (fit_b.l2_dist < spec.threshold)
            if np.any(accepted):
                positions[accepted, spec.coco] = kp_by_file[spec.file][accepted, spec.source]
                confidence[accepted, spec.coco] = np.nan_to_num(cf_by_file[spec.file][accepted, spec.source], nan=0.0)
        finite_xyz: Bool[ndarray, "n 133"] = (
            np.isfinite(positions[..., 0]) & np.isfinite(positions[..., 1]) & np.isfinite(positions[..., 2])
        )
        confidence[~finite_xyz] = 0.0
        yield PoseBatch(
            rgb_frameid=mano_ids[start:stop],
            positions=positions,
            confidence=confidence,
            fits=fit_batches,
        )


def holo_batches(path: Path, count: int, *, total: int | None = None) -> Iterator[Float64[ndarray, "n 4 4"]]:
    """Invert cam_T_world; empty poses are NaN. total=None means the whole file."""
    conv: pacsv.ConvertOptions = pacsv.ConvertOptions(
        include_columns=["world2holo"],
        column_types={"world2holo": pa.large_string()},
        null_values=[],
        strings_can_be_null=False,
    )
    tbl: pa.Table = pacsv.read_csv(path, read_options=_CSV_READ_OPTS, convert_options=conv).combine_chunks()
    n_rows: int = tbl.num_rows
    if n_rows < count or ((total is None or count == total) and n_rows != count):
        raise ValueError(f"{path}: HoloLens rows do not match expected count {count}")
    if count == 0:
        return
    col: pa.LargeStringArray = tbl["world2holo"].chunk(0).slice(0, count)
    offsets: Int64[ndarray, "o"] = np.frombuffer(col.buffers()[1], dtype=np.int64, count=count + 1, offset=col.offset * 8)
    lengths: Int64[ndarray, "c"] = np.diff(offsets)
    present_mask: Bool[ndarray, "c"] = lengths > 2  # "[]" has length 2
    transforms: Float64[ndarray, "c 4 4"] = np.full((count, 4, 4), np.nan, dtype=np.float64)
    if np.any(present_mask):
        present_col: pa.LargeStringArray = col.filter(pa.array(present_mask))
        mats: Float64[ndarray, "m 4 4"] = _parse_large_string_floats(
            present_col, width=16, nested=True
        ).reshape(-1, 4, 4)
        transforms[present_mask] = np.linalg.inv(mats)
    for start in range(0, count, BATCH_SIZE):
        yield transforms[start : start + BATCH_SIZE]
