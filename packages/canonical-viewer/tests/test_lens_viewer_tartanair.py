"""3D points in a TartanAir camera's 2D view land where TartanAir's own lens puts them (plan 6C).

Data: the published NAS triple ``ArchVizTinyHouseDay_easy_P006`` (base + gt, per camera set; never mixed with another
trajectory), read only. A test layer (same recording id) logs anchor points under ``/world/lens_review/points`` at fixed
world positions: the gt rig pose at ``T0`` applied to positions in lcam_front's RDF frame (the rig frame). Anchor rays
at 0, +-25, 70, 89, 91, 95 and 98 degrees off the axis at 1, 3 and 8 m, spread in azimuth; one at 110 degrees; one at
600 m; one at 1.5 m for stereo. The camera's black image and a ``Points2D`` control set (2D content is never warped) sit
under the camera's pinhole, ``<pinhole>/lens_review/``. The layer also logs the fisheye's field limit
(``MaxHalfFieldAngle``, 97.5 degrees) on each fisheye pinhole, as the writer will once the dataset is converted again.

Each view is a 2D view whose origin is the camera's pinhole entity, bounds = the full image, over the black image. The
viewer opens base + gt + layer as one recording (one ``.rrd``, chunks of all three plus the pass's blueprint: opening
the three files separately loads the dataset's own blueprint instead).

Two oracles, written here in f64:
(i) the ``Lens::project`` equivalent of the logged camera (fx fy cx cy, model and coefficients read from the base layer;
    KB4 with zero coefficients runs to pi, as the contract does; zero Brown is a plain pinhole), +0.5 to Rerun pixels;
(ii) TartanAir's own law from ``dataforge/datasets/tartanair.py``: fisheye r = (1000 / rad(195)) theta around (500, 500),
    field 195 degrees; pinhole f = 320 around (320, 320); equirect lon/lat * (W / 2pi, H / pi).
Pixel errors are measured against (i); the in-field points of (i) and (ii) must agree.

What every archetype draws through a lens (lines, solids, labels, picking) is the job of ``test_lens_viewer_2d.py``
(its ``kb4-195`` lens has these fisheye numbers); this file keeps what needs TartanAir's own data.

Set ``LENS_TARTANAIR_EVIDENCE=<dir>`` to keep the screenshots and a JSON of per-anchor errors there.
"""

import dataclasses
import json
import math
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
from jaxtyping import Bool, Float64, UInt8
from lens_golden import (
    COEFFICIENTS,
    MODEL,
    Colour,
    Json,
    ScreenMap,
    calibrate,
    colour_mask,
    control_dots,
    direction,
    field_limit,
    flat_png,
    hue_colour,
    image_pixels,
    inside,
    matrix_from_xyzw,
)

from canonical_viewer.pixels import capture, spawn_viewer

pytestmark = pytest.mark.golden

ROOT = Path("/mnt/nas/ssd-8tb/datasets/dataforge/tartanair")
"""The published TartanAir layers (read only)."""
TRAJECTORY = "ArchVizTinyHouseDay_easy_P006"
T0_NS = 4_000_000_000
"""The gt sample whose rig pose places the fixtures (frame 40)."""
LAYER = "/world/lens_review"
POINTS = f"{LAYER}/points"
FISHEYE_F = 1000.0 / math.radians(195.0)
HALF_FIELD = math.radians(97.5)
"""TartanAir's fisheye renders 195 degrees: nothing exists past 97.5 degrees off the axis."""
CONTROL_FRACTIONS: Float64[np.ndarray, "5 2"] = np.array([(0.06, 0.06), (0.94, 0.06), (0.94, 0.94), (0.06, 0.94), (0.5, 0.03)])
CameraSetName: TypeAlias = Literal["pinhole", "fisheye", "equirect"]

ANCHORS: list[tuple[str, float, float, float]] = [
    ("0deg_3m", 0.0, 0.0, 3.0),
    ("25deg_1m", 25.0, 10.0, 1.0),
    ("70deg_1m", 70.0, 40.0, 1.0),
    ("25deg_3m", 25.0, 130.0, 3.0),
    ("25deg_8m", 25.0, 250.0, 8.0),
    ("-25deg_1m", 25.0, 190.0, 1.0),
    ("-25deg_3m", 25.0, 310.0, 3.0),
    ("-25deg_8m", 25.0, 70.0, 8.0),
    ("70deg_3m", 70.0, 160.0, 3.0),
    ("70deg_8m", 70.0, 280.0, 8.0),
    ("89deg_1m", 89.0, 15.0, 1.0),
    ("89deg_3m", 89.0, 135.0, 3.0),
    ("89deg_8m", 89.0, 255.0, 8.0),
    ("91deg_1m", 91.0, 45.0, 1.0),
    ("91deg_3m", 91.0, 165.0, 3.0),
    ("91deg_8m", 91.0, 285.0, 8.0),
    ("95deg_1m", 95.0, 75.0, 1.0),
    ("95deg_3m", 95.0, 195.0, 3.0),
    ("95deg_8m", 95.0, 315.0, 8.0),
    ("98deg_1m", 98.0, 105.0, 1.0),
    ("98deg_3m", 98.0, 225.0, 3.0),
    ("98deg_8m", 98.0, 345.0, 8.0),
    ("110deg_3m", 110.0, 210.0, 3.0),
    ("600m", 20.0, 300.0, 600.0),
    ("triangulate_1.5m", 10.0, 90.0, 1.5),
]
"""Anchor points in the rig frame: (name, degrees off the axis, azimuth in degrees, range in metres)."""
ANCHOR_POINTS: Float64[np.ndarray, "n 3"] = np.array([r * direction(t, a) for _, t, a, r in ANCHORS])
POINT_COLOURS: list[Colour] = [hue_colour(i, len(ANCHORS)) for i in range(len(ANCHORS))]


# -------------------------------------------------------------------------------------------------------------- cameras


@dataclass(frozen=True, slots=True)
class Camera:
    """One logged camera: oracle (i), from the base layer's own numbers."""

    camera_set: CameraSetName
    """The camera set the camera belongs to."""
    index: int
    """The camera's index in the rig (0 left, 1 right)."""
    model: Literal["kannala_brandt", "brown_conrady", "equirectangular"]
    """The logged ``DistortionModel``."""
    size: tuple[int, int]
    """Image width and height, px."""
    k: tuple[float, float, float, float]
    """fx fy cx cy as logged (OpenCV pixel centres at integers)."""
    coefficients: tuple[float, ...]
    """The logged ``DistortionCoefficients``."""
    max_angle: float | None
    """The field limit the test layer logs (``MaxHalfFieldAngle``, radians off the axis), if any."""
    rig_R_cam: Float64[np.ndarray, "3 3"]
    """The camera's rotation in the rig frame."""
    rig_t_cam: Float64[np.ndarray, "3"]
    """The camera's centre in the rig frame."""

    @property
    def pinhole(self) -> str:
        return f"/world/rig_00/cam_{self.index:02d}/pinhole"

    @property
    def name(self) -> str:
        return f"{self.camera_set}-cam{self.index}"

    @property
    def centre(self) -> Float64[np.ndarray, "2"]:
        """The principal point in Rerun image coordinates."""
        return np.array([self.k[2] + 0.5, self.k[3] + 0.5])

    def project(self, p_rig: Float64[np.ndarray, "n 3"]) -> tuple[Float64[np.ndarray, "n 2"], Bool[np.ndarray, " n"]]:
        """``Lens::project``: the Rerun image position and whether the point is in the lens's domain."""
        p: Float64[np.ndarray, "n 3"] = (p_rig - self.rig_t_cam) @ self.rig_R_cam
        fx, fy, cx, cy = self.k
        x: Float64[np.ndarray, " n"] = p[:, 0]
        y: Float64[np.ndarray, " n"] = p[:, 1]
        z: Float64[np.ndarray, " n"] = p[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.model == "kannala_brandt":
                assert not any(self.coefficients), "oracle (i) covers KB4 with zero coefficients only (theta_max = pi)"
                r: Float64[np.ndarray, " n"] = np.hypot(x, y)
                theta: Float64[np.ndarray, " n"] = np.arctan2(r, z)
                scale: Float64[np.ndarray, " n"] = np.where(r > 0, theta / np.where(r > 0, r, 1.0), 1.0 / np.maximum(z, 1e-300))
                uv: Float64[np.ndarray, "n 2"] = np.stack([fx * x * scale + cx, fy * y * scale + cy], axis=1)
                valid: Bool[np.ndarray, " n"] = theta < math.pi
                if self.max_angle is not None:
                    valid = valid & (theta <= self.max_angle)
            elif self.model == "brown_conrady":
                assert not any(self.coefficients), "oracle (i) covers zero Brown only"
                uv = np.stack([fx * x / z + cx, fy * y / z + cy], axis=1)
                valid = z > 0
            else:
                lon: Float64[np.ndarray, " n"] = np.arctan2(x, z)
                lat: Float64[np.ndarray, " n"] = np.arctan2(y, np.hypot(x, z))
                uv = np.stack([fx * lon + cx, fy * lat + cy], axis=1)
                valid = np.ones(len(p), dtype=bool)
        return uv + 0.5, valid & np.isfinite(uv).all(axis=1)

    def unproject(self, uv: Float64[np.ndarray, "n 2"]) -> tuple[Float64[np.ndarray, "n 3"], Bool[np.ndarray, " n"]]:
        """Rays (rig frame, from ``rig_t_cam``) through Rerun image positions."""
        fx, fy, cx, cy = self.k
        mx: Float64[np.ndarray, " n"] = (uv[:, 0] - 0.5 - cx) / fx
        my: Float64[np.ndarray, " n"] = (uv[:, 1] - 0.5 - cy) / fy
        if self.model == "kannala_brandt":
            theta: Float64[np.ndarray, " n"] = np.hypot(mx, my)
            s: Float64[np.ndarray, " n"] = np.where(theta > 0, np.sin(theta) / np.where(theta > 0, theta, 1.0), 1.0)
            d: Float64[np.ndarray, "n 3"] = np.stack([s * mx, s * my, np.cos(theta)], axis=1)
            valid: Bool[np.ndarray, " n"] = theta < math.pi
            if self.max_angle is not None:
                valid = valid & (theta <= self.max_angle)
        elif self.model == "brown_conrady":
            d = np.stack([mx, my, np.ones_like(mx)], axis=1)
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            valid = np.ones(len(uv), dtype=bool)
        else:
            d = np.stack([np.cos(my) * np.sin(mx), np.sin(my), np.cos(my) * np.cos(mx)], axis=1)
            valid = (np.abs(mx) <= math.pi) & (np.abs(my) <= math.pi / 2)
        return d @ self.rig_R_cam.T, valid


def tartanair_project(camera: Camera, p_rig: Float64[np.ndarray, "n 3"]) -> tuple[Float64[np.ndarray, "n 2"], Bool[np.ndarray, " n"]]:
    """Oracle (ii): TartanAir's own camera law and rig (``tartanair.py``), independent of the logged numbers. The flag
    is "inside the camera's field" (195 degrees for the fisheye, in front for the pinhole, everywhere for equirect)."""
    rig_t: Float64[np.ndarray, "3"] = np.array([0.25 * camera.index, 0.0, 0.0])
    rig_R: Float64[np.ndarray, "3 3"] = np.eye(3)
    if camera.camera_set == "equirect":
        rig_R = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    p: Float64[np.ndarray, "n 3"] = (p_rig - rig_t) @ rig_R
    x: Float64[np.ndarray, " n"] = p[:, 0]
    y: Float64[np.ndarray, " n"] = p[:, 1]
    z: Float64[np.ndarray, " n"] = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        if camera.camera_set == "fisheye":
            r: Float64[np.ndarray, " n"] = np.hypot(x, y)
            theta: Float64[np.ndarray, " n"] = np.arctan2(r, z)
            s: Float64[np.ndarray, " n"] = np.where(r > 0, FISHEYE_F * theta / np.where(r > 0, r, 1.0), 0.0)
            return np.stack([500.0 + s * x, 500.0 + s * y], axis=1), theta <= HALF_FIELD
        if camera.camera_set == "pinhole":
            return np.stack([320.0 + 320.0 * x / z, 320.0 + 320.0 * y / z], axis=1), z > 0
        lon: Float64[np.ndarray, " n"] = np.arctan2(x, z)
        lat: Float64[np.ndarray, " n"] = np.arctan2(y, np.hypot(x, z))
        return np.stack([1024.0 + 2048.0 / (2 * math.pi) * lon, 512.0 + 1024.0 / math.pi * lat], axis=1), np.ones(len(p), dtype=bool)


def in_field(camera: Camera, p_rig: Float64[np.ndarray, "n 3"]) -> Bool[np.ndarray, " n"]:
    """Inside the camera's field (oracle ii's flag) and in (i)'s domain."""
    return tartanair_project(camera, p_rig)[1] & camera.project(p_rig)[1]


# ------------------------------------------------------------------------------------------------------------- data


def files(camera_set: CameraSetName) -> list[Path]:
    return [ROOT / layer / f"tartanair-{camera_set}__{TRAJECTORY}.rrd" for layer in ("base", "gt")]


def require(camera_set: CameraSetName) -> None:
    missing: list[str] = [str(path) for path in files(camera_set) if not path.is_file()]
    if missing:
        pytest.skip(f"TartanAir {TRAJECTORY} ({camera_set}) is not on the NAS: {', '.join(missing)}")


def static_cell(chunks: list[rrc.Chunk], entity: str, column: str) -> pa.Scalar:
    """The first static cell of ``column`` on ``entity``."""
    for chunk in chunks:
        if chunk.entity_path == entity and chunk.is_static:
            batch: pa.RecordBatch = chunk.to_record_batch()
            if column in batch.schema.names:
                return batch.column(column)[0]
    raise AssertionError(f"{entity} has no static {column}")


@dataclass(slots=True)
class CameraSet:
    """One camera set's base + gt chunks, its gt rig pose at T0 and its logged cameras."""

    name: CameraSetName
    """The camera set."""
    chunks: list[rrc.Chunk]
    """The base and gt layers' chunks."""
    world_R_rig: Float64[np.ndarray, "3 3"]
    """The gt rig rotation at ``T0``."""
    world_t_rig: Float64[np.ndarray, "3"]
    """The gt rig position at ``T0``."""
    cameras: list[Camera]
    """The rig's cameras."""

    @property
    def recording_id(self) -> str:
        return f"tartanair-{self.name}__{TRAJECTORY}"


def read_set(camera_set: CameraSetName) -> CameraSet:
    base, gt = files(camera_set)
    chunks: list[rrc.Chunk] = rrc.RrdReader(base).stream().to_chunks() + rrc.RrdReader(gt).stream().to_chunks()
    pose: tuple[Float64[np.ndarray, "4"], Float64[np.ndarray, "3"]] | None = None
    for chunk in chunks:
        if chunk.entity_path == "/world/rig_00" and not chunk.is_static and "Transform3D:quaternion" in chunk.to_record_batch().schema.names:
            batch: pa.RecordBatch = chunk.to_record_batch()
            times: list[int] = batch.column("video_time").cast(pa.int64()).to_pylist()
            if T0_NS in times:
                row: int = times.index(T0_NS)
                pose = (
                    np.array(batch.column("Transform3D:quaternion")[row].as_py()[0], dtype=np.float64),
                    np.array(batch.column("Transform3D:translation")[row].as_py()[0], dtype=np.float64),
                )
    assert pose is not None, f"the gt layer has no rig pose at video_time {T0_NS} ns"
    cameras: list[Camera] = []
    for index in range(int(static_cell(chunks, "/world/rig_00", "num_cameras").as_py()[0])):
        node: str = f"/world/rig_00/cam_{index:02d}"
        relation: int = static_cell(chunks, node, "Transform3D:relation").as_py()[0]
        assert relation == rr.TransformRelation.ChildFromParent.value
        cam_R_rig: Float64[np.ndarray, "3 3"] = np.array(static_cell(chunks, node, "Transform3D:mat3x3").as_py()[0], dtype=np.float64).reshape(3, 3).T
        cam_t_rig: Float64[np.ndarray, "3"] = np.array(static_cell(chunks, node, "Transform3D:translation").as_py()[0], dtype=np.float64)
        k: Float64[np.ndarray, "3 3"] = (
            np.array(static_cell(chunks, f"{node}/pinhole", "Pinhole:image_from_camera").as_py()[0], dtype=np.float64).reshape(3, 3).T
        )
        size: list[float] = static_cell(chunks, f"{node}/pinhole", "Pinhole:resolution").as_py()[0]
        cameras.append(
            Camera(
                camera_set=camera_set,
                index=index,
                model=static_cell(chunks, f"{node}/pinhole", MODEL).as_py()[0],
                size=(int(size[0]), int(size[1])),
                k=(float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])),
                coefficients=tuple(float(c) for c in static_cell(chunks, f"{node}/pinhole", COEFFICIENTS).as_py()[0]),
                max_angle=HALF_FIELD if camera_set == "fisheye" else None,
                rig_R_cam=cam_R_rig.T,
                rig_t_cam=-cam_R_rig.T @ cam_t_rig,
            )
        )
    return CameraSet(camera_set, chunks, matrix_from_xyzw(pose[0]), pose[1], cameras)


def control_uv(camera: Camera) -> Float64[np.ndarray, "5 2"]:
    return CONTROL_FRACTIONS * np.array(camera.size, dtype=np.float64)


def write_layer(cs: CameraSet, path: Path) -> None:
    """The test layer: the anchors at their fixed world positions; each camera's black image, 2D control set and, where
    the camera has one, its field limit."""
    rec: rr.RecordingStream = rr.RecordingStream("dataforge", recording_id=cs.recording_id)
    rec.save(path)
    world: Float64[np.ndarray, "n 3"] = ANCHOR_POINTS @ cs.world_R_rig.T + cs.world_t_rig
    rec.log(POINTS, rr.Points3D(world, colors=POINT_COLOURS, radii=[-5.0]), static=True)
    for camera in cs.cameras:
        if camera.max_angle is not None:
            rec.log(camera.pinhole, field_limit(camera.max_angle), static=True)
        rec.log(f"{camera.pinhole}/lens_review/image", rr.EncodedImage(contents=flat_png(camera.size, 0), media_type="image/png"), static=True)
        rec.log(f"{camera.pinhole}/lens_review/control", rr.Points2D(control_uv(camera), colors=[[255, 255, 255]], radii=[-7.0]), static=True)
    rec.flush()
    rec.disconnect()


# ----------------------------------------------------------------------------------------------------------- the runs


@dataclass(frozen=True, slots=True)
class PointRow:
    """One anchor as one camera's view drew it."""

    anchor: str
    """The anchor's name."""
    theta_deg: float
    """Degrees off the rig's axis."""
    expected_px: tuple[float, float] | None
    """Oracle (i)'s image position; ``None`` outside its domain."""
    in_field: bool
    """Inside TartanAir's field and (i)'s domain."""
    drawn_px_count: int
    """Pixels of the anchor's colour inside the image."""
    drawn_px: tuple[float, float] | None
    """The drawn blob's centroid, image coordinates; ``None`` under 10 pixels."""
    from_centre_px: float | None
    """The centroid's distance from the principal point."""
    error_px: float | None
    """The centroid's distance from ``expected_px``."""


class Runs:
    """One viewer run per camera, shared by the tests (the GPU work is the slow part)."""

    def __init__(self, binary: Path, root: Path) -> None:
        self.binary: Path = binary
        self.root: Path = root
        self.sets: dict[CameraSetName, CameraSet] = {}
        self.layers: dict[CameraSetName, list[rrc.Chunk]] = {}
        self.rows: dict[tuple[CameraSetName, int], list[PointRow]] = {}
        self.report: dict[str, Json] = {"binary": str(binary), "calibration": {}}

    def camera_set(self, name: CameraSetName) -> CameraSet:
        require(name)
        if name not in self.sets:
            self.sets[name] = read_set(name)
            layer: Path = self.root / f"lens-review-{name}.rrd"
            write_layer(self.sets[name], layer)
            self.layers[name] = rrc.RrdReader(layer).stream().to_chunks()
        return self.sets[name]

    def camera(self, name: CameraSetName, index: int = 0) -> Camera:
        return self.camera_set(name).cameras[index]

    def points(self, name: CameraSetName, index: int = 0) -> list[PointRow]:
        """Each anchor: expected (oracle i) and drawn position, error, distance from the centre."""
        key: tuple[CameraSetName, int] = (name, index)
        if key in self.rows:
            return self.rows[key]
        cs: CameraSet = self.camera_set(name)
        camera: Camera = cs.cameras[index]
        view: rrb.Spatial2DView = rrb.Spatial2DView(
            name=camera.name,
            origin=camera.pinhole,
            contents=[f"{camera.pinhole}/lens_review/image", f"{camera.pinhole}/lens_review/control", POINTS],
            background=[0, 0, 0],
            visual_bounds=rrb.VisualBounds2D(x_range=[0.0, float(camera.size[0])], y_range=[0.0, float(camera.size[1])]),
            overrides={POINTS: rrb.Visualizer("Points3D")},
        )
        scene: Path = self.root / f"{camera.name}.rrd"
        rec: rr.RecordingStream = rr.RecordingStream("dataforge", recording_id=cs.recording_id)
        rec.save(scene)
        rr.send_chunks(cs.chunks + self.layers[name], recording=rec)
        rec.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
        rec.flush()
        rec.disconnect()
        with spawn_viewer(self.binary, self.root / f"state-{camera.name}") as viewer:
            viewer.open(str(scene))
            deadline: float = time.monotonic() + 60.0
            while (state := viewer.get_state()).loading or state.active_recording is None:
                assert time.monotonic() < deadline, f"{scene} did not load"
                time.sleep(0.1)
            viewer.set_time("video_time", duration=T0_NS / 1e9, play_state="paused")
            shot: UInt8[np.ndarray, "h w 3"] = capture(viewer, None, self.root / f"{camera.name}.png")
        screen: ScreenMap = calibrate(shot, control_dots(shot), control_uv(camera), camera.size, camera.name)
        calibration: Json = self.report["calibration"]
        assert isinstance(calibration, dict)
        calibration[camera.name] = {
            "scale": [screen.sx, screen.sy],
            "offset": [screen.ox, screen.oy],
            "control_residual_px": round(screen.residual_px, 3),
        }
        uv, valid = camera.project(ANCHOR_POINTS)
        field: Bool[np.ndarray, " n"] = in_field(camera, ANCHOR_POINTS)
        rows: list[PointRow] = []
        for i, (name_i, theta, *_) in enumerate(ANCHORS):
            drawn: Float64[np.ndarray, "m 2"] = image_pixels(colour_mask(shot, POINT_COLOURS[i], chrome_rows=(0, 0)), screen, camera.size)
            centre: Float64[np.ndarray, "2"] | None = drawn.mean(axis=0) if len(drawn) >= 10 else None
            rows.append(
                PointRow(
                    anchor=name_i,
                    theta_deg=theta,
                    expected_px=(round(float(uv[i, 0]), 2), round(float(uv[i, 1]), 2)) if valid[i] else None,
                    in_field=bool(field[i]),
                    drawn_px_count=len(drawn),
                    drawn_px=None if centre is None else (float(centre[0]), float(centre[1])),
                    from_centre_px=None if centre is None else round(float(np.linalg.norm(centre - camera.centre)), 3),
                    error_px=None if centre is None or not valid[i] else round(float(np.linalg.norm(centre - uv[i])), 3),
                )
            )
        self.rows[key] = rows
        self.report[f"points/{camera.name}"] = [dataclasses.asdict(row) for row in rows]
        return rows


@pytest.fixture(scope="module")
def runs(canonical_viewer: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Runs]:
    evidence: str | None = os.environ.get("LENS_TARTANAIR_EVIDENCE")
    root: Path = Path(evidence) / canonical_viewer.name if evidence else tmp_path_factory.mktemp("tartanair")
    root.mkdir(parents=True, exist_ok=True)
    state: Runs = Runs(canonical_viewer, root)
    yield state
    (root / "errors.json").write_text(json.dumps(state.report, indent=1, default=str))


# --------------------------------------------------------------------------------------------------------------- tests


def test_the_two_oracles_agree_and_the_layers_hold_tartanairs_cameras(runs: Runs) -> None:
    """Oracle (i) from the logged numbers and oracle (ii) from TartanAir's law agree on every in-field anchor; the gt
    pose at T0 is the same in every camera set (one trajectory)."""
    failures: list[str] = []
    names: tuple[CameraSetName, ...] = ("pinhole", "fisheye", "equirect")
    sets: dict[CameraSetName, CameraSet] = {name: runs.camera_set(name) for name in names}
    for cs in sets.values():
        for camera in cs.cameras:
            uv_i, ok_i = camera.project(ANCHOR_POINTS)
            uv_ii, field_ii = tartanair_project(camera, ANCHOR_POINTS)
            both: Bool[np.ndarray, " n"] = ok_i & field_ii
            worst: float = float(np.linalg.norm(uv_i[both] - uv_ii[both], axis=1).max())
            runs.report[f"oracle_agreement_max_px/{camera.name}"] = worst
            if worst > 0.01:
                failures.append(f"{camera.name}: the oracles differ by {worst:.4f} px on in-field anchors")
            runs.report[f"outside_tartanair_field_but_in_lens_domain/{camera.name}"] = [ANCHORS[i][0] for i in np.nonzero(ok_i & ~field_ii)[0]]
    fisheye_set: CameraSet = sets["fisheye"]
    for name, cs in sets.items():
        if not (np.allclose(cs.world_R_rig, fisheye_set.world_R_rig, atol=1e-6) and np.allclose(cs.world_t_rig, fisheye_set.world_t_rig, atol=1e-6)):
            failures.append(f"{name}: the gt pose at T0 differs from the fisheye set's")
    fisheye: Camera = fisheye_set.cameras[0]
    if abs(fisheye.k[0] - FISHEYE_F) > 1e-3 or fisheye.k[2] != 499.5 or fisheye.model != "kannala_brandt":
        failures.append(f"fisheye camera logged as {fisheye.model} {fisheye.k}, TartanAir says f = {FISHEYE_F:.4f}, c = 499.5")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize(
    "camera_set", ["pinhole", "fisheye", pytest.param("equirect", marks=pytest.mark.xfail(strict=True, reason="equirect is phase 2"))]
)
def test_point_centres_are_on_the_lens_pixel(runs: Runs, camera_set: CameraSetName) -> None:
    """Every in-field anchor inside the image (8 px margin), the 600 m one included, is drawn within 0.5 px of oracle (i)."""
    camera: Camera = runs.camera(camera_set)
    rows: list[PointRow] = runs.points(camera_set)
    expected: list[PointRow] = [
        r for r in rows if r.in_field and r.expected_px is not None and inside(np.array([r.expected_px]), camera.size, 8.0)[0]
    ]
    assert expected, f"{camera.name}: no anchor is in the image"
    bad: list[str] = [
        f"{r.anchor}: error {'not drawn' if r.error_px is None else r.error_px} px (expected {r.expected_px})"
        for r in expected
        if r.error_px is None or r.error_px > 0.5
    ]
    assert not bad, f"{camera.name}: point centres off the lens pixel by more than 0.5 px:\n" + "\n".join(bad)


def test_the_95_degree_points_are_487_px_from_the_centre(runs: Runs) -> None:
    """The 95-degree anchors (inside the 97.5-degree field) sit at f * rad(95) = 487.2 px from the centre."""
    rows: dict[str, PointRow] = {r.anchor: r for r in runs.points("fisheye")}
    radii: dict[str, float | None] = {name: rows[name].from_centre_px for name in ("95deg_1m", "95deg_3m", "95deg_8m")}
    runs.report["95deg_from_centre_px"] = radii
    assert all(r is not None and abs(r - 487.2) <= 0.5 for r in radii.values()), f"95 degree points from the centre: {radii} (want 487.2 +- 0.5)"


@pytest.mark.parametrize("camera_set", ["pinhole", "fisheye"])
def test_points_outside_the_field_are_not_drawn(runs: Runs, camera_set: CameraSetName) -> None:
    """Outside: behind a pinhole or outside its image; past 97.5 degrees on the 195 degree fisheye (98 and 110 degrees),
    placed where oracle (i) without the field limit (KB4 to pi) would still land them inside the image rectangle."""
    camera: Camera = runs.camera(camera_set)
    rows: list[PointRow] = runs.points(camera_set)
    uv, valid = camera.project(ANCHOR_POINTS)
    outside: list[PointRow] = [r for i, r in enumerate(rows) if not (r.in_field and valid[i] and inside(uv[i : i + 1], camera.size, -6.0)[0])]
    runs.report[f"outside_field/{camera.name}"] = [[r.anchor, r.drawn_px_count, r.from_centre_px] for r in outside]
    if camera_set == "fisheye":
        # Layout: without its field limit the lens would put these anchors inside the image, so the limit decides.
        unlimited_uv, unlimited_valid = replace(camera, max_angle=None).project(ANCHOR_POINTS)
        lens_inside: list[str] = [
            r.anchor for i, r in enumerate(rows) if not r.in_field and unlimited_valid[i] and inside(unlimited_uv[i : i + 1], camera.size, 6.0)[0]
        ]
        assert {"98deg_1m", "98deg_3m", "98deg_8m", "110deg_3m"} <= set(lens_inside), f"layout: {lens_inside} must hold the 98/110 degree anchors"
    drawn: list[str] = [f"{r.anchor} ({r.drawn_px_count} px, {r.from_centre_px} px from the centre)" for r in outside if r.drawn_px_count > 3]
    assert not drawn, (
        f"{camera.name}: points outside the camera's field are drawn (TartanAir renders 195 degrees; the logged lens, KB4 with"
        " zero coefficients, sees past it without the logged field limit):\n" + "\n".join(drawn)
    )


def test_the_fisheye_and_the_pinhole_agree_through_the_rotation_alone(runs: Runs) -> None:
    """lcam_front and lcam_fish share one centre: the observed fisheye pixel, unprojected and turned by the rotation
    between them (identity here), projects onto the observed pinhole pixel, with no depth."""
    fisheye: Camera = runs.camera("fisheye")
    pinhole: Camera = runs.camera("pinhole")
    errors: dict[str, float] = {}
    for rf, rp in zip(runs.points("fisheye"), runs.points("pinhole"), strict=True):
        if rf.drawn_px is not None and rp.drawn_px is not None and rp.in_field:
            d, ok = fisheye.unproject(np.array([rf.drawn_px]))  # a rig-frame ray: the rotation is applied here
            uv, valid = pinhole.project(pinhole.rig_t_cam + d)
            if ok[0] and valid[0]:
                errors[rf.anchor] = round(float(np.linalg.norm(uv[0] - np.array(rp.drawn_px))), 3)
    runs.report["cross_camera_px"] = errors
    assert len(errors) >= 4, f"too few anchors seen by both cameras: {errors}"
    assert max(errors.values()) <= 1.0, f"fisheye -> pinhole through the rotation: {errors}"


def test_the_left_and_right_fisheyes_triangulate_the_known_point(runs: Runs) -> None:
    """The observed pixels of the 1.5 m anchor in the left and right fisheyes, unprojected from each camera's centre,
    meet within 5 mm of the known point."""
    index: int = [name for name, *_ in ANCHORS].index("triangulate_1.5m")
    rays: list[tuple[Float64[np.ndarray, "3"], Float64[np.ndarray, "3"]]] = []
    for cam in (0, 1):
        camera: Camera = runs.camera("fisheye", cam)
        row: PointRow = runs.points("fisheye", cam)[index]
        assert row.drawn_px is not None, f"fisheye cam {cam}: the triangulation point is not drawn"
        d: Float64[np.ndarray, "1 3"] = camera.unproject(np.array([row.drawn_px]))[0]
        rays.append((camera.rig_t_cam, d[0] / np.linalg.norm(d[0])))
    (o1, d1), (o2, d2) = rays
    # Midpoint of the shortest segment between the two rays.
    w: Float64[np.ndarray, "3"] = o1 - o2
    a, b, c, dd, e = float(d1 @ d1), float(d1 @ d2), float(d2 @ d2), float(d1 @ w), float(d2 @ w)
    s: float = (b * e - c * dd) / (a * c - b * b)
    t: float = (a * e - b * dd) / (a * c - b * b)
    point: Float64[np.ndarray, "3"] = 0.5 * ((o1 + s * d1) + (o2 + t * d2))
    error_mm: float = float(np.linalg.norm(point - ANCHOR_POINTS[index])) * 1000.0
    runs.report["triangulation_error_mm"] = error_mm
    assert error_mm <= 5.0, f"left/right fisheye triangulation is {error_mm:.1f} mm from the known point at 1.5 m"
