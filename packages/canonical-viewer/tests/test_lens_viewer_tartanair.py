"""Stock 3D archetypes in a TartanAir camera's 2D view land where TartanAir's own lens puts them (plan 6C).

Data: the NAS triple ``ArchVizTinyHouseDay_easy_P006`` (base + gt, per camera set; never mixed with another trajectory).
A test layer (same recording id) logs fixtures under ``/world/lens_review/**`` at fixed world positions: the gt rig pose
at ``T0`` applied to positions in lcam_front's RDF frame (the rig frame). Anchor rays at 0, +-25, 70, 89, 91, 95 and 98
degrees off the axis at 1, 3 and 8 m, spread in azimuth; one point at 600 m; a front/back pair on one ray (2 m, 4 m);
LineStrips3D, Arrows3D, Boxes3D (wire and solid), Ellipsoids3D, Capsules3D and Mesh3D, each in its own flat colour,
drawn by the stock visualizers (explicit overrides). The camera's black image and a ``Points2D`` control set (2D content
is never warped) sit under the camera's pinhole, ``<pinhole>/lens_review/``: 2D content must be below the pinhole.

Each view is a 2D view whose origin is the camera's pinhole entity, bounds = the full image, over the black image. The
viewer opens base + gt + layer as one recording (one ``.rrd``, chunks of all three plus the pass's blueprint: opening
the three files separately loads the dataset's own blueprint instead). The control points fit screen = s * image + o.

Two oracles, written here in f64:
(i) the ``Lens::project`` equivalent of the logged camera (fx fy cx cy, model and coefficients read from the base layer;
    KB4 with zero coefficients runs to pi, as the contract does; zero Brown is a plain pinhole), +0.5 to Rerun pixels;
(ii) TartanAir's own law from ``dataforge/datasets/tartanair.py``: fisheye r = (1000 / rad(195)) theta around (500, 500),
    field 195 degrees; pinhole f = 320 around (320, 320); equirect lon/lat * (W / 2pi, H / pi).
Pixel errors are measured against (i); the in-field points of (i) and (ii) must agree.

Set ``LENS_TARTANAIR_EVIDENCE=<dir>`` to keep the screenshots and a JSON of per-fixture errors there.
"""

import io
import json
import math
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
from jaxtyping import Bool, Float64, UInt8
from PIL import Image

from canonical_viewer.pixels import ViewerUi, capture, spawn_viewer

pytestmark = pytest.mark.golden

ROOT = Path("/mnt/nas/ssd-8tb/datasets/dataforge/tartanair")
FISHEYE_ROOT = Path("/mnt/nas/ssd-8tb/scratch/canonical-fisheye/tartanair-fixture")
"""The fisheye set converted by the writer that logs its 195-degree field (`MaxHalfFieldAngle`), until the published
dataset is converted again; same layout as ``ROOT``."""
TRAJECTORY = "ArchVizTinyHouseDay_easy_P006"
T0_NS = 4_000_000_000
"""The gt sample whose rig pose places the fixtures (frame 40)."""
LAYER = "/world/lens_review"
MODEL = "simplecv.components.DistortionModel"
COEFFICIENTS = "simplecv.components.DistortionCoefficients"
MAX_ANGLE = "simplecv.components.MaxHalfFieldAngle"
FISHEYE_F = 1000.0 / math.radians(195.0)
HALF_FIELD = math.radians(97.5)
"""TartanAir's fisheye renders 195 degrees: nothing exists past 97.5 degrees off the axis."""
WHITE = (255, 255, 255)
CONTROL_FRACTIONS = [(0.06, 0.06), (0.94, 0.06), (0.94, 0.94), (0.06, 0.94), (0.5, 0.03)]
POINT_RADIUS = -5.0
LINE_RADIUS = -1.0

# Anchor points in the rig frame: (name, degrees off the axis, azimuth in degrees, range in metres). Index 1 is in both
# the pinhole and the fisheye (picked as instance 1); index 2 is far off the axis (picked on the fisheye).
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
DEPTH_RAY = (15.0, 220.0)
"""The front/back pair's ray: instance 0 is the back point (4 m), instance 1 the front one (2 m)."""


def hue_colour(i: int, n: int) -> tuple[int, int, int]:
    """A fully saturated, full-value colour; neighbours differ by more than 50 in one channel for n <= 28."""
    h: float = 6.0 * i / n
    sector, frac = int(h) % 6, h - int(h)
    up, down = round(255 * frac), round(255 * (1.0 - frac))
    return [(255, up, 0), (down, 255, 0), (0, 255, up), (0, down, 255), (up, 0, 255), (255, 0, down)][sector]


POINT_COLOURS: list[tuple[int, int, int]] = [hue_colour(i, len(ANCHORS) + 2) for i in range(len(ANCHORS) + 2)]
DEPTH_COLOURS = POINT_COLOURS[-2:]
"""Back, front."""
HUES: dict[str, float] = {"red": 0.0, "orange": 30.0, "yellow": 60.0, "green": 120.0, "cyan": 180.0, "blue": 240.0, "magenta": 300.0}
RGB: dict[str, tuple[int, int, int]] = {
    "red": (255, 0, 0),
    "orange": (255, 128, 0),
    "yellow": (255, 255, 0),
    "green": (0, 255, 0),
    "cyan": (0, 255, 255),
    "blue": (0, 0, 255),
    "magenta": (255, 0, 255),
}


# ---------------------------------------------------------------------------------------------------------------- maths


def direction(theta_deg: float, azimuth_deg: float) -> Float64[np.ndarray, "3"]:
    t, a = math.radians(theta_deg), math.radians(azimuth_deg)
    return np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)])


def quat_matrix(q: Float64[np.ndarray, "4"]) -> Float64[np.ndarray, "3 3"]:
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_quat(m: Float64[np.ndarray, "3 3"]) -> Float64[np.ndarray, "4"]:
    """xyzw."""
    trace: float = float(np.trace(m))
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
        q = [0.0, 0.0, 0.0, (m[k, j] - m[j, k]) / s]
        q[i], q[j], q[k] = 0.25 * s, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s
    return np.array(q, dtype=np.float64)


def axis_angle(axis: tuple[float, float, float], degrees: float) -> Float64[np.ndarray, "3 3"]:
    a: Float64[np.ndarray, "3"] = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    t: float = math.radians(degrees)
    k: Float64[np.ndarray, "3 3"] = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k)


def nearest(a: Float64[np.ndarray, "n 2"], b: Float64[np.ndarray, "m 2"]) -> Float64[np.ndarray, " n"]:
    """For each row of ``a``, the distance to the nearest row of ``b`` (inf when ``b`` is empty)."""
    if len(b) == 0:
        return np.full(len(a), np.inf)
    out: Float64[np.ndarray, " n"] = np.empty(len(a))
    for start in range(0, len(a), 512):
        chunk = a[start : start + 512]
        out[start : start + 512] = np.sqrt(((chunk[:, None, :] - b[None, :, :]) ** 2).sum(axis=2).min(axis=1))
    return out


# -------------------------------------------------------------------------------------------------------------- cameras


@dataclass(frozen=True)
class Camera:
    """One logged camera: oracle (i), from the base layer's own numbers."""

    camera_set: str
    index: int
    model: str
    size: tuple[int, int]
    k: tuple[float, float, float, float]
    """fx fy cx cy as logged (OpenCV pixel centres at integers)."""
    coefficients: tuple[float, ...]
    max_angle: float | None
    """The logged field limit (``MaxHalfFieldAngle``, radians off the axis), if any."""
    rig_R_cam: Float64[np.ndarray, "3 3"]
    rig_t_cam: Float64[np.ndarray, "3"]

    @property
    def pinhole(self) -> str:
        return f"/world/rig_00/cam_{self.index:02d}/pinhole"

    @property
    def name(self) -> str:
        return f"{self.camera_set}-cam{self.index}"

    @property
    def centre(self) -> Float64[np.ndarray, "2"]:
        return np.array([self.k[2] + 0.5, self.k[3] + 0.5])

    def to_cam(self, p_rig: Float64[np.ndarray, "n 3"]) -> Float64[np.ndarray, "n 3"]:
        return (p_rig - self.rig_t_cam) @ self.rig_R_cam

    def project(self, p_rig: Float64[np.ndarray, "n 3"]) -> tuple[Float64[np.ndarray, "n 2"], Bool[np.ndarray, " n"]]:
        """``Lens::project``: the Rerun image position and whether the point is in the lens's domain."""
        p: Float64[np.ndarray, "n 3"] = self.to_cam(p_rig)
        fx, fy, cx, cy = self.k
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.model == "kannala_brandt":
                assert not any(self.coefficients), "oracle (i) covers KB4 with zero coefficients only (theta_max = pi)"
                r: Float64[np.ndarray, " n"] = np.hypot(x, y)
                theta: Float64[np.ndarray, " n"] = np.arctan2(r, z)
                scale: Float64[np.ndarray, " n"] = np.where(r > 0, theta / np.where(r > 0, r, 1.0), 1.0 / np.maximum(z, 1e-300))
                uv = np.stack([fx * x * scale + cx, fy * y * scale + cy], axis=1)
                valid = theta < math.pi
                if self.max_angle is not None:
                    valid = valid & (theta <= self.max_angle)
            elif self.model == "brown_conrady":
                assert not any(self.coefficients), "oracle (i) covers zero Brown only"
                uv = np.stack([fx * x / z + cx, fy * y / z + cy], axis=1)
                valid = z > 0
            elif self.model == "equirectangular":
                lon = np.arctan2(x, z)
                lat = np.arctan2(y, np.hypot(x, z))
                uv = np.stack([fx * lon + cx, fy * lat + cy], axis=1)
                valid = np.ones(len(p), dtype=bool)
            else:
                raise AssertionError(self.model)
        return uv + 0.5, valid & np.isfinite(uv).all(axis=1)

    def stock(self, p_rig: Float64[np.ndarray, "n 3"]) -> tuple[Float64[np.ndarray, "n 2"], Bool[np.ndarray, " n"]]:
        """Where stock Rerun draws a point: the plain pinhole of the same K."""
        p: Float64[np.ndarray, "n 3"] = self.to_cam(p_rig)
        fx, fy, cx, cy = self.k
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.stack([fx * p[:, 0] / p[:, 2] + cx, fy * p[:, 1] / p[:, 2] + cy], axis=1) + 0.5
        return uv, p[:, 2] > 0

    def unproject(self, uv: Float64[np.ndarray, "n 2"]) -> tuple[Float64[np.ndarray, "n 3"], Bool[np.ndarray, " n"]]:
        """Rays (rig frame, from ``rig_t_cam``) through Rerun image positions."""
        fx, fy, cx, cy = self.k
        mx: Float64[np.ndarray, " n"] = (uv[:, 0] - 0.5 - cx) / fx
        my: Float64[np.ndarray, " n"] = (uv[:, 1] - 0.5 - cy) / fy
        if self.model == "kannala_brandt":
            r = np.hypot(mx, my)
            theta = r
            s = np.where(r > 0, np.sin(theta) / np.where(r > 0, r, 1.0), 1.0)
            d = np.stack([s * mx, s * my, np.cos(theta)], axis=1)
            valid = theta < math.pi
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

    def inside(self, uv: Float64[np.ndarray, "n 2"], margin: float) -> Bool[np.ndarray, " n"]:
        w, h = self.size
        return (uv[:, 0] >= margin) & (uv[:, 0] <= w - margin) & (uv[:, 1] >= margin) & (uv[:, 1] <= h - margin)


def tartanair_project(camera: Camera, p_rig: Float64[np.ndarray, "n 3"]) -> tuple[Float64[np.ndarray, "n 2"], Bool[np.ndarray, " n"]]:
    """Oracle (ii): TartanAir's own camera law and rig (``tartanair.py``), independent of the logged numbers. The flag
    is "inside the camera's field" (195 degrees for the fisheye, in front for the pinhole, everywhere for equirect)."""
    rig_t: Float64[np.ndarray, "3"] = np.array([0.25 * camera.index, 0.0, 0.0])
    rig_R: Float64[np.ndarray, "3 3"] = np.eye(3)
    if camera.camera_set == "equirect":
        rig_R = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    p: Float64[np.ndarray, "n 3"] = (p_rig - rig_t) @ rig_R
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        if camera.camera_set == "fisheye":
            r = np.hypot(x, y)
            theta = np.arctan2(r, z)
            s = np.where(r > 0, FISHEYE_F * theta / np.where(r > 0, r, 1.0), 0.0)
            return np.stack([500.0 + s * x, 500.0 + s * y], axis=1), theta <= HALF_FIELD
        if camera.camera_set == "pinhole":
            return np.stack([320.0 + 320.0 * x / z, 320.0 + 320.0 * y / z], axis=1), z > 0
        lon, lat = np.arctan2(x, z), np.arctan2(y, np.hypot(x, z))
        return np.stack([1024.0 + 2048.0 / (2 * math.pi) * lon, 512.0 + 1024.0 / math.pi * lat], axis=1), np.ones(len(p), dtype=bool)


# ------------------------------------------------------------------------------------------------------------- data


def files(camera_set: str) -> list[Path]:
    root: Path = FISHEYE_ROOT if camera_set == "fisheye" else ROOT
    return [root / layer / f"tartanair-{camera_set}__{TRAJECTORY}.rrd" for layer in ("base", "gt")]


def require(camera_set: str) -> None:
    missing: list[str] = [str(path) for path in files(camera_set) if not path.is_file()]
    if missing:
        pytest.skip(f"TartanAir {TRAJECTORY} ({camera_set}) is not on the NAS: {', '.join(missing)}")


def static_cell(chunks: list[rrc.Chunk], entity: str, column: str) -> Any:  # pyarrow `as_py()`
    for chunk in chunks:
        if chunk.entity_path == entity and chunk.is_static:
            batch: pa.RecordBatch = chunk.to_record_batch()
            if column in batch.schema.names:
                return batch.column(column)[0].as_py()
    raise AssertionError(f"{entity} has no static {column}")


def optional_static_cell(chunks: list[rrc.Chunk], entity: str, column: str) -> Any:  # pyarrow `as_py()`
    """The static value of ``column`` on ``entity``, or ``None`` when it was not logged (an optional component)."""
    try:
        return static_cell(chunks, entity, column)
    except AssertionError:
        return None


@dataclass
class CameraSet:
    """One camera set's base + gt chunks, its gt rig pose at T0 and its logged cameras."""

    name: str
    chunks: list[rrc.Chunk]
    world_R_rig: Float64[np.ndarray, "3 3"]
    world_t_rig: Float64[np.ndarray, "3"]
    cameras: list[Camera]

    @property
    def recording_id(self) -> str:
        return f"tartanair-{self.name}__{TRAJECTORY}"


def read_set(camera_set: str) -> CameraSet:
    base, gt = files(camera_set)
    chunks: list[rrc.Chunk] = rrc.RrdReader(base).stream().to_chunks() + rrc.RrdReader(gt).stream().to_chunks()
    pose: tuple[Float64[np.ndarray, "4"], Float64[np.ndarray, "3"]] | None = None
    for chunk in chunks:
        if chunk.entity_path == "/world/rig_00" and not chunk.is_static and "Transform3D:quaternion" in chunk.to_record_batch().schema.names:
            batch = chunk.to_record_batch()
            times: list[int] = batch.column("video_time").cast(pa.int64()).to_pylist()
            if T0_NS in times:
                row: int = times.index(T0_NS)
                pose = (
                    np.array(batch.column("Transform3D:quaternion")[row].as_py()[0], dtype=np.float64),
                    np.array(batch.column("Transform3D:translation")[row].as_py()[0], dtype=np.float64),
                )
    assert pose is not None, f"the gt layer has no rig pose at video_time {T0_NS} ns"
    cameras: list[Camera] = []
    for index in range(int(static_cell(chunks, "/world/rig_00", "num_cameras")[0])):
        node: str = f"/world/rig_00/cam_{index:02d}"
        relation: int = static_cell(chunks, node, "Transform3D:relation")[0]
        assert relation == rr.TransformRelation.ChildFromParent.value
        cam_R_rig: Float64[np.ndarray, "3 3"] = np.array(static_cell(chunks, node, "Transform3D:mat3x3")[0], dtype=np.float64).reshape(3, 3).T
        cam_t_rig: Float64[np.ndarray, "3"] = np.array(static_cell(chunks, node, "Transform3D:translation")[0], dtype=np.float64)
        k: Float64[np.ndarray, "3 3"] = (
            np.array(static_cell(chunks, f"{node}/pinhole", "Pinhole:image_from_camera")[0], dtype=np.float64).reshape(3, 3).T
        )
        size: list[float] = static_cell(chunks, f"{node}/pinhole", "Pinhole:resolution")[0]
        cameras.append(
            Camera(
                camera_set=camera_set,
                index=index,
                model=static_cell(chunks, f"{node}/pinhole", MODEL)[0],
                size=(int(size[0]), int(size[1])),
                k=(float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])),
                coefficients=tuple(float(c) for c in static_cell(chunks, f"{node}/pinhole", COEFFICIENTS)[0]),
                max_angle=None
                if (limit := optional_static_cell(chunks, f"{node}/pinhole", MAX_ANGLE)) is None
                else float(np.asarray(limit).reshape(-1)[0]),
                rig_R_cam=cam_R_rig.T,
                rig_t_cam=-cam_R_rig.T @ cam_t_rig,
            )
        )
    return CameraSet(camera_set, chunks, quat_matrix(pose[0]), pose[1], cameras)


# ----------------------------------------------------------------------------------------------------------- fixtures


@dataclass(frozen=True)
class Solid:
    """A solid (or wire) fixture in the rig frame, with what is needed to cast rays at it."""

    entity: str
    kind: str
    """box, ellipsoid, capsule, triangles"""
    colour: str
    centre: Float64[np.ndarray, "3"] = field(default_factory=lambda: np.zeros(3))
    rotation: Float64[np.ndarray, "3 3"] = field(default_factory=lambda: np.eye(3))
    half: Float64[np.ndarray, "3"] = field(default_factory=lambda: np.zeros(3))
    radius: float = 0.0
    length: float = 0.0
    triangles: Float64[np.ndarray, "t 3 3"] = field(default_factory=lambda: np.zeros((0, 3, 3)))
    instance: int | None = None
    wire: bool = False

    def hit(self, origin: Float64[np.ndarray, "3"], d: Float64[np.ndarray, "n 3"]) -> Bool[np.ndarray, " n"]:
        """Analytic ray hits (rays from ``origin``, directions ``d``, t > 0)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.kind == "box":
                o = (origin - self.centre) @ self.rotation
                dl = d @ self.rotation
                t1, t2 = (-self.half - o) / dl, (self.half - o) / dl
                tmin = np.nan_to_num(np.minimum(t1, t2), nan=-np.inf).max(axis=1)
                tmax = np.nan_to_num(np.maximum(t1, t2), nan=np.inf).min(axis=1)
                return tmax >= np.maximum(tmin, 0.0)
            if self.kind == "ellipsoid":
                o = ((origin - self.centre) @ self.rotation) / self.half
                dl = (d @ self.rotation) / self.half
                a, b, c = (dl * dl).sum(axis=1), 2.0 * (dl @ o), float(o @ o) - 1.0
                disc = b * b - 4 * a * c
                return (disc >= 0) & ((-b + np.sqrt(np.maximum(disc, 0.0))) > 0)
            if self.kind == "capsule":
                p0 = self.centre
                e = self.rotation @ np.array([0.0, 0.0, self.length])
                w = origin - p0
                best = np.full(len(d), np.inf)
                dd, ee, de = (d * d).sum(axis=1), float(e @ e), d @ e
                dw, ew = d @ w, float(e @ w)
                candidates: list[tuple[Any, Any]] = []
                for s_fixed in (0.0, 1.0):  # segment ends: t = argmin over t >= 0
                    t = np.maximum(0.0, (s_fixed * de - dw) / dd)
                    candidates.append((t, np.full(len(d), s_fixed)))
                candidates.append((np.zeros(len(d)), np.full(len(d), min(max(ew / ee, 0.0), 1.0))))  # ray start
                den = dd * ee - de * de
                t_in = (de * ew - ee * dw) / den  # interior of both (Cramer on the two zero derivatives)
                s_in = (dd * ew - de * dw) / den
                ok = (den > 1e-15) & (t_in >= 0) & (s_in >= 0) & (s_in <= 1)
                candidates.append((np.where(ok, t_in, 0.0), np.where(ok, s_in, 0.0)))
                for t, s in candidates:
                    gap = w[None, :] + t[:, None] * d - s[:, None] * e[None, :]
                    best = np.minimum(best, np.linalg.norm(gap, axis=1))
                return best <= self.radius
            hit = np.zeros(len(d), dtype=bool)
            for v0, v1, v2 in self.triangles:
                e1, e2 = v1 - v0, v2 - v0
                pvec = np.cross(d, e2)
                det = pvec @ e1
                inv = 1.0 / det
                tvec = origin - v0
                u = (pvec @ tvec) * inv
                qvec = np.cross(tvec, e1)
                v = (d @ qvec) * inv
                t = float(e2 @ qvec) * inv
                hit |= (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
            return hit

    def surface(self) -> Float64[np.ndarray, "n 3"]:
        """Points on the surface, to bound the shape's image."""
        g = np.linspace(-1.0, 1.0, 41)
        if self.kind in ("box", "ellipsoid"):
            golden = math.pi * (3.0 - math.sqrt(5.0))
            i = np.arange(6000)
            zs = 1.0 - 2.0 * (i + 0.5) / 6000
            unit = np.stack([np.sqrt(1 - zs * zs) * np.cos(golden * i), np.sqrt(1 - zs * zs) * np.sin(golden * i), zs], axis=1)
            if self.kind == "box":
                a, b = np.meshgrid(g, g)
                faces = []
                for axis in range(3):
                    for sign in (-1.0, 1.0):
                        f = np.zeros((a.size, 3))
                        f[:, axis] = sign
                        f[:, (axis + 1) % 3], f[:, (axis + 2) % 3] = a.ravel(), b.ravel()
                        faces.append(f)
                unit = np.concatenate(faces)
            return (unit * self.half) @ self.rotation.T + self.centre
        if self.kind == "capsule":
            s = np.linspace(-0.2, 1.2, 141) * self.length
            a = np.linspace(0, 2 * math.pi, 72)
            ss, aa = np.meshgrid(s, a)
            ring = np.stack([self.radius * np.cos(aa.ravel()), self.radius * np.sin(aa.ravel()), ss.ravel()], axis=1)
            return ring @ self.rotation.T + self.centre
        bary = [(i / 60, j / 60) for i in range(61) for j in range(61 - i)]
        return np.concatenate([np.array([v0 + a * (v1 - v0) + b * (v2 - v0) for a, b in bary]) for v0, v1, v2 in self.triangles])


def anchor_points() -> Float64[np.ndarray, "n 3"]:
    return np.array([r * direction(t, a) for _, t, a, r in ANCHORS])


DEPTH_POINTS: Float64[np.ndarray, "2 3"] = np.array([4.0 * direction(*DEPTH_RAY), 2.0 * direction(*DEPTH_RAY)])
BAR: Float64[np.ndarray, "2 3"] = np.array([[-3.0, 0.6, 1.5], [3.0, 0.6, 1.5]])
"""A straight bar, two vertices only: its lens image is a curve, so the viewer must bend it."""
THROUGH: Float64[np.ndarray, "2 3"] = np.array([[0.4, -0.3, 2.0], [0.4, -0.3, -2.0]])
"""From in front of the camera to behind it."""
ARROW_ORIGINS: Float64[np.ndarray, "2 3"] = np.array([[-0.3, -1.2, 2.0], [-1.0, -0.2, 1.2]])
ARROW_VECTORS: Float64[np.ndarray, "2 3"] = np.array([[0.7, 0.0, 0.0], [0.0, -0.6, 0.3]])
SOLIDS: list[Solid] = [
    Solid(f"{LAYER}/boxes_solid", "box", "red", 2.0 * direction(55.0, 250.0), axis_angle((0, 1, 1), 20.0), np.array([0.2, 0.2, 0.2]), instance=0),
    Solid(f"{LAYER}/boxes_solid", "box", "red", 2.5 * direction(30.0, 160.0), axis_angle((1, 1, 0), 30.0), np.array([0.25, 0.2, 0.3]), instance=1),
    Solid(f"{LAYER}/box_wire", "box", "yellow", 2.5 * direction(30.0, 0.0), axis_angle((0, 0, 1), 25.0), np.array([0.3, 0.25, 0.3]), wire=True),
    Solid(f"{LAYER}/ellipsoid", "ellipsoid", "green", 2.2 * direction(28.0, 75.0), axis_angle((1, 0, 1), 40.0), np.array([0.35, 0.2, 0.25])),
    Solid(f"{LAYER}/capsule", "capsule", "cyan", np.array([-0.8, -0.55, 1.4]), axis_angle((0, 1, 0), 90.0), radius=0.1, length=1.6),
    Solid(f"{LAYER}/mesh_triangle", "triangles", "blue", triangles=np.array([[[0.6, 0.5, 1.0], [1.6, 0.3, 0.4], [0.7, 1.4, 0.6]]])),
    Solid(
        f"{LAYER}/mesh_quad",
        "triangles",
        "magenta",
        triangles=(
            lambda c: np.array(
                [[c + [-0.1, -0.1, 0], c + [0.1, -0.1, 0], c + [0.1, 0.1, 0]], [c + [-0.1, -0.1, 0], c + [0.1, 0.1, 0], c + [-0.1, 0.1, 0]]]
            )
        )(2.0 * direction(15.0, 120.0)),
    ),
]


def black_png(size: tuple[int, int]) -> bytes:
    data = io.BytesIO()
    Image.new("L", size).save(data, format="PNG")
    return data.getvalue()


def control_uv(camera: Camera) -> Float64[np.ndarray, "5 2"]:
    return np.array([[fx * camera.size[0], fy * camera.size[1]] for fx, fy in CONTROL_FRACTIONS])


def write_layer(cs: CameraSet, path: Path) -> None:
    """The test layer: every fixture at its fixed world position, and each camera's black image and 2D control set."""
    rot, t = cs.world_R_rig, cs.world_t_rig

    def world(p: Float64[np.ndarray, "n 3"]) -> Float64[np.ndarray, "n 3"]:
        return p @ rot.T + t

    rec = rr.RecordingStream("dataforge", recording_id=cs.recording_id)
    rec.save(path)
    rec.log(f"{LAYER}/points", rr.Points3D(world(anchor_points()), colors=POINT_COLOURS[: len(ANCHORS)], radii=[POINT_RADIUS]), static=True)
    rec.log(f"{LAYER}/depth_pair", rr.Points3D(world(DEPTH_POINTS), colors=DEPTH_COLOURS, radii=[POINT_RADIUS]), static=True)
    rec.log(f"{LAYER}/lines", rr.LineStrips3D([world(BAR), world(THROUGH)], colors=[RGB["green"], RGB["magenta"]], radii=[LINE_RADIUS]), static=True)
    rec.log(
        f"{LAYER}/arrows", rr.Arrows3D(origins=world(ARROW_ORIGINS), vectors=ARROW_VECTORS @ rot.T, colors=[RGB["orange"]], radii=[-1.5]), static=True
    )
    for entity in sorted({s.entity for s in SOLIDS}):
        shapes: list[Solid] = [s for s in SOLIDS if s.entity == entity]
        first: Solid = shapes[0]
        colour = RGB[first.colour]
        quats = [matrix_quat(rot @ s.rotation) for s in shapes]
        if first.kind == "box":
            fill = rr.components.FillMode.MajorWireframe if first.wire else rr.components.FillMode.Solid
            archetype: Any = rr.Boxes3D(
                centers=world(np.array([s.centre for s in shapes])),
                half_sizes=[s.half for s in shapes],
                quaternions=[rr.Quaternion(xyzw=q) for q in quats],
                colors=[colour],
                radii=[LINE_RADIUS],
                fill_mode=fill,
            )
        elif first.kind == "ellipsoid":
            archetype = rr.Ellipsoids3D(
                centers=world(np.array([first.centre])),
                half_sizes=[first.half],
                quaternions=[rr.Quaternion(xyzw=quats[0])],
                colors=[colour],
                fill_mode=rr.components.FillMode.Solid,
            )
        elif first.kind == "capsule":
            archetype = rr.Capsules3D(
                lengths=[first.length],
                radii=[first.radius],
                translations=world(np.array([first.centre])),
                quaternions=[rr.Quaternion(xyzw=quats[0])],
                colors=[colour],
                fill_mode=rr.components.FillMode.Solid,
            )
        else:
            vertices = world(first.triangles.reshape(-1, 3))
            archetype = rr.Mesh3D(vertex_positions=vertices, triangle_indices=np.arange(len(vertices)).reshape(-1, 3), albedo_factor=colour)
        rec.log(entity, archetype, static=True)
    for camera in cs.cameras:
        rec.log(f"{camera.pinhole}/lens_review/image", rr.EncodedImage(contents=black_png(camera.size), media_type="image/png"), static=True)
        rec.log(f"{camera.pinhole}/lens_review/control", rr.Points2D(control_uv(camera), colors=[WHITE], radii=[-7.0]), static=True)
    rec.flush()
    rec.disconnect()


PASSES: dict[str, dict[str, str]] = {
    "points": {f"{LAYER}/points": "Points3D", f"{LAYER}/depth_pair": "Points3D"},
    "lines": {f"{LAYER}/lines": "Lines3D", f"{LAYER}/arrows": "Arrows3D"},
    "solids": {
        f"{LAYER}/boxes_solid": "Boxes3D",
        f"{LAYER}/box_wire": "Boxes3D",
        f"{LAYER}/ellipsoid": "Ellipsoids3D",
        f"{LAYER}/capsule": "Capsules3D",
        f"{LAYER}/mesh_triangle": "Mesh3D",
        f"{LAYER}/mesh_quad": "Mesh3D",
    },
}
PASSES["proof"] = {**PASSES["points"], **PASSES["lines"], **PASSES["solids"]}


# ---------------------------------------------------------------------------------------------------------- the screen


@dataclass(frozen=True)
class ScreenMap:
    """Window pixel index = s * Rerun image coordinate + o, per axis (fitted on the 2D control points)."""

    sx: float
    ox: float
    sy: float
    oy: float
    residual_px: float

    def to_screen(self, uv: Float64[np.ndarray, "n 2"]) -> Float64[np.ndarray, "n 2"]:
        return np.stack([self.sx * uv[:, 0] + self.ox, self.sy * uv[:, 1] + self.oy], axis=1)

    def to_image(self, xy: Float64[np.ndarray, "n 2"]) -> Float64[np.ndarray, "n 2"]:
        return np.stack([(xy[:, 0] - self.ox) / self.sx, (xy[:, 1] - self.oy) / self.sy], axis=1)


def calibrate(shot: UInt8[np.ndarray, "h w 3"], camera: Camera) -> ScreenMap:
    # Points are drawn shaded (bright centre, darker rim): every grey pixel above 100 counts.
    q = shot.astype(np.int64)
    white: Bool[np.ndarray, "h w"] = (q.min(axis=2) >= 100) & (q.max(axis=2) - q.min(axis=2) <= 12)
    white[:70] = False  # the top panel and the view's tab (grey text and icons)
    white[-40:] = False  # the time panel
    ys, xs = np.nonzero(white)
    pts: Float64[np.ndarray, "n 2"] = np.stack([xs, ys], axis=1).astype(np.float64)
    clusters: list[Float64[np.ndarray, "2"]] = []
    while len(pts):
        near = np.linalg.norm(pts - pts[0], axis=1) < 25
        extent = np.ptp(pts[near], axis=0) if near.any() else np.zeros(2)
        if 60 <= near.sum() <= 600 and (extent >= 8).all() and (extent <= 20).all():  # a round 14 px dot
            clusters.append(pts[near].mean(axis=0))
        pts = pts[~near]
    want: Float64[np.ndarray, "5 2"] = control_uv(camera)
    # First guess: the view (window rows 65 to 1050, full width) fits the image, centred. A stock build may draw a 3D
    # fixture over a control point, so any 3 matched points that span both axes are enough.
    w, h = camera.size
    s0: float = min(shot.shape[1] / w, 985.0 / h)
    guess = want * s0 + [(shot.shape[1] - w * s0) / 2.0, 65.0 + (985.0 - h * s0) / 2.0]
    matched: list[int] = []
    pairs: list[Float64[np.ndarray, "2"]] = []
    for i, g in enumerate(guess):
        d = [float(np.linalg.norm(c - g)) for c in clusters]
        if d and min(d) < 30.0:
            matched.append(i)
            pairs.append(clusters[int(np.argmin(d))])
    assert len(matched) >= 3, f"{camera.name}: matched {len(matched)} of {len(want)} control points ({len(clusters)} dots found)"
    want = want[matched]
    found = np.array(pairs)
    assert np.ptp(want[:, 0]) > 0 and np.ptp(want[:, 1]) > 0, f"{camera.name}: the matched control points do not span both axes"
    sx, ox = np.polyfit(want[:, 0], found[:, 0], 1)
    sy, oy = np.polyfit(want[:, 1], found[:, 1], 1)
    residual = float(np.hypot(found[:, 0] - (sx * want[:, 0] + ox), found[:, 1] - (sy * want[:, 1] + oy)).max())
    return ScreenMap(float(sx), float(ox), float(sy), float(oy), residual)


def colour_mask(shot: UInt8[np.ndarray, "h w 3"], colour: tuple[int, int, int], tolerance: int = 25) -> Bool[np.ndarray, "h w"]:
    """Pixels of one point colour, shaded (the colour scaled down): compared after scaling the brightest channel to 255."""
    q = shot.astype(np.float64)
    top = q.max(axis=2, keepdims=True)
    scaled = q * 255.0 / np.maximum(top, 1.0)
    return (top[..., 0] >= 100) & (np.abs(scaled - np.array(colour)).max(axis=2) <= tolerance)


def hue_mask(shot: UInt8[np.ndarray, "h w 3"], name: str) -> Bool[np.ndarray, "h w"]:
    """Pixels of one flat colour, shaded or anti-aliased against black (hue kept, value lowered)."""
    p = shot.astype(np.float64) / 255.0
    mx, mn = p.max(axis=2), p.min(axis=2)
    delta = mx - mn
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        hue = np.where(mx == r, (60.0 * (g - b) / delta) % 360.0, np.where(mx == g, 60.0 * (b - r) / delta + 120.0, 60.0 * (r - g) / delta + 240.0))
        sat = np.where(mx > 0, delta / mx, 0.0)
    dh = np.abs((hue - HUES[name] + 180.0) % 360.0 - 180.0)
    return (dh <= 18.0) & (sat >= 0.5) & (mx >= 0.16)


def image_pixels(mask: Bool[np.ndarray, "h w"], screen: ScreenMap, camera: Camera) -> Float64[np.ndarray, "n 2"]:
    """Drawn pixels as image coordinates, inside the image only."""
    ys, xs = np.nonzero(mask)
    uv = screen.to_image(np.stack([xs, ys], axis=1).astype(np.float64))
    return uv[camera.inside(uv, 0.0)]


# --------------------------------------------------------------------------------------------------------- the passes


@dataclass
class PassResult:
    camera: Camera
    shot: UInt8[np.ndarray, "h w 3"]
    screen: ScreenMap
    clicks: dict[str, list[tuple[str, int | None]]]


@dataclass(frozen=True)
class Target:
    """A pixel to hover and click, and the selection it must give (``instance`` "single": 0 or the whole entity)."""

    label: str
    uv: Float64[np.ndarray, "2"]
    entity: str | None
    instance: int | None | str


class Runs:
    """Viewer runs, one per camera and pass, run once and shared by the tests (the GPU work is the slow part)."""

    def __init__(self, binary: Path, root: Path) -> None:
        self.binary, self.root = binary, root
        self.sets: dict[str, CameraSet] = {}
        self.layers: dict[str, list[rrc.Chunk]] = {}
        self.results: dict[tuple[str, int, str], PassResult] = {}
        self.report: dict[str, Any] = {"binary": str(binary)}

    def camera_set(self, name: str) -> CameraSet:
        require(name)
        if name not in self.sets:
            self.sets[name] = read_set(name)
            layer: Path = self.root / f"lens-review-{name}.rrd"
            write_layer(self.sets[name], layer)
            self.layers[name] = rrc.RrdReader(layer).stream().to_chunks()
        return self.sets[name]

    def camera(self, name: str, index: int = 0) -> Camera:
        return self.camera_set(name).cameras[index]

    def run(self, name: str, index: int, pass_name: str, targets: list[Target] | None = None) -> PassResult:
        key = (name, index, pass_name)
        if key in self.results:
            return self.results[key]
        cs: CameraSet = self.camera_set(name)
        camera: Camera = cs.cameras[index]
        entities: dict[str, str] = PASSES[pass_name]
        own: list[str] = (
            [f"{camera.pinhole}/video"] if pass_name == "proof" else [f"{camera.pinhole}/lens_review/image", f"{camera.pinhole}/lens_review/control"]
        )
        view = rrb.Spatial2DView(
            name=f"{camera.name}-{pass_name}",
            origin=camera.pinhole,
            contents=[*own, *entities],
            background=[0, 0, 0],
            visual_bounds=rrb.VisualBounds2D(x_range=[0.0, float(camera.size[0])], y_range=[0.0, float(camera.size[1])]),
            overrides={entity: rrb.Visualizer(visualizer) for entity, visualizer in entities.items()},
        )
        scene: Path = self.root / f"{camera.name}-{pass_name}.rrd"
        rec = rr.RecordingStream("dataforge", recording_id=cs.recording_id)
        rec.save(scene)
        rr.send_chunks(cs.chunks + self.layers[name], recording=rec)
        rec.send_blueprint(rrb.Blueprint(view, collapse_panels=True))
        rec.flush()
        rec.disconnect()
        shot_path: Path = self.root / f"{camera.name}-{pass_name}.png"
        clicks: dict[str, list[tuple[str, int | None]]] = {}
        with spawn_viewer(self.binary, self.root / f"state-{camera.name}-{pass_name}") as viewer:
            viewer.open(str(scene))
            deadline: float = time.monotonic() + 60.0
            while (state := viewer.get_state()).loading or state.active_recording is None:
                assert time.monotonic() < deadline, f"{scene} did not load"
                time.sleep(0.1)
            viewer.set_time("video_time", duration=T0_NS / 1e9, play_state="paused")
            if pass_name == "proof":
                deadline = time.monotonic() + 120.0
                while True:
                    shot = capture(viewer, None, shot_path, timeout_s=120.0)
                    spread = shot.max(axis=2).astype(int) - shot.min(axis=2).astype(int)
                    if int((spread > 30).sum()) > 20000 or time.monotonic() > deadline:
                        break
                    time.sleep(1.0)
                result = PassResult(camera, shot, ScreenMap(1, 0, 1, 0, 0), {})
                self.results[key] = result
                return result
            shot = capture(viewer, None, shot_path)
            screen: ScreenMap = calibrate(shot, camera)
            if targets:
                with ViewerUi(self.binary, viewer) as ui:
                    for target in targets:
                        x, y = screen.to_screen(target.uv[None])[0] + 0.5
                        # Rest on an empty corner of the image first: the pick there is the image itself, so a pick
                        # read a frame late can only report the image (which the click retries), never the last target.
                        ex, ey = screen.to_screen(np.array([[4.0, 4.0]]))[0]
                        ui.hover(float(ex), float(ey), self.root / f"{camera.name}-{pass_name}-away.png")
                        ui.hover(float(x), float(y), self.root / f"{camera.name}-{pass_name}-hover-{target.label}.png")
                        # The viewer reads what is under the pointer a frame or more late (more on a busy machine),
                        # so a click can still report the previous target's pick. Click until two clicks in a row
                        # agree (at most 5): a late pick does not repeat, a wrong one does and is reported.
                        got: list[tuple[str, int | None]] = []
                        previous: list[tuple[str, int | None]] | None = None
                        for _ in range(5):
                            ui.tool("ui_press_key", {"key": "Escape"})
                            ui.tool("ui_wait_for", {"min_steps": 5, "timeout_secs": 30})
                            ui.click(float(x), float(y), viewer)
                            got = [(str(item.entity_path), item.instance) for item in viewer.get_selection().items if hasattr(item, "entity_path")]
                            if got == previous:
                                break
                            previous = got
                        clicks[target.label] = got
        result = PassResult(camera, shot, screen, clicks)
        self.results[key] = result
        self.report.setdefault("calibration", {})[f"{camera.name}-{pass_name}"] = {
            "scale": [screen.sx, screen.sy],
            "offset": [screen.ox, screen.oy],
            "control_residual_px": round(screen.residual_px, 3),
        }
        return result


@pytest.fixture(scope="module")
def runs(canonical_viewer: Path, tmp_path_factory: pytest.TempPathFactory) -> Any:
    evidence: str | None = os.environ.get("LENS_TARTANAIR_EVIDENCE")
    root: Path = Path(evidence) / canonical_viewer.name if evidence else tmp_path_factory.mktemp("tartanair")
    root.mkdir(parents=True, exist_ok=True)
    state = Runs(canonical_viewer, root)
    yield state
    (root / "errors.json").write_text(json.dumps(state.report, indent=1, default=str))


# ------------------------------------------------------------------------------------------------------------ targets


def point_targets(camera: Camera) -> list[Target]:
    uv, valid = camera.project(anchor_points())
    ok = valid & camera.inside(uv, 15.0)
    names = [name for name, *_ in ANCHORS]
    targets: list[Target] = [
        Target(f"points-{i}", uv[i], f"{LAYER}/points", i)
        for i in (1, 2, names.index("95deg_3m"))
        if ok[i] and in_field(camera, anchor_points()[i : i + 1])[0]
    ]
    duv, dvalid = camera.project(DEPTH_POINTS)
    if dvalid[1] and camera.inside(duv[1:], 15.0)[0]:
        targets.append(Target("depth-front", duv[1], f"{LAYER}/depth_pair", 1))
    return targets


def line_targets(camera: Camera) -> list[Target]:
    targets: list[Target] = []
    uv, valid = camera.project(np.array([[0.0, 0.6, 1.5], ARROW_ORIGINS[1] + 0.3 * ARROW_VECTORS[1]]))
    ok = valid & camera.inside(uv, 15.0)
    if ok[0]:
        targets.append(Target("bar", uv[0], f"{LAYER}/lines", 0))
    if ok[1]:
        targets.append(Target("arrow-1", uv[1], f"{LAYER}/arrows", 1))
    return targets


def solid_targets(camera: Camera) -> list[Target]:
    targets: list[Target] = []
    for solid in SOLIDS:
        if solid.wire:
            continue
        ref = reference(camera, solid)
        if ref is None or not ref.mask.any():
            continue
        instance: int | None | str = None if solid.kind == "triangles" else (solid.instance if solid.instance is not None else "single")
        label = solid.entity.rsplit("/", 1)[1] + ("" if solid.instance is None else f"-{solid.instance}")
        inner = ref.pixels(True)
        inner = inner[camera.inside(inner, 15.0)]
        if len(inner) == 0:
            continue
        # The pixel deepest inside the silhouette, at least 15 px inside the image.
        targets.append(Target(label, inner[int(np.argmax(nearest(inner, ref.pixels(False))))], solid.entity, instance))
    stock = stock_click(camera)
    if stock is not None:
        targets.append(Target("stock-position-of-box-0", stock, None, None))
    return targets


def in_field(camera: Camera, p_rig: Float64[np.ndarray, "n 3"]) -> Bool[np.ndarray, " n"]:
    """Inside the camera's field (oracle ii's flag) and in (i)'s domain."""
    return tartanair_project(camera, p_rig)[1] & camera.project(p_rig)[1]


# --------------------------------------------------------------------------------------------------------- references


@dataclass(frozen=True)
class Reference:
    """A solid's inverse-ray coverage on the image pixel grid (4 x 4 subsamples per pixel) inside a box."""

    u0: int
    v0: int
    coverage: Float64[np.ndarray, "h w"]

    @property
    def mask(self) -> Bool[np.ndarray, "h w"]:
        return self.coverage >= 0.5

    def pixels(self, inside: bool) -> Float64[np.ndarray, "n 2"]:
        vs, us = np.nonzero(self.mask == inside)
        return np.stack([us + self.u0 + 0.5, vs + self.v0 + 0.5], axis=1).astype(np.float64)


_REFERENCES: dict[tuple[str, int, str, int | None], Reference | None] = {}


def reference(camera: Camera, solid: Solid) -> Reference | None:
    key = (camera.camera_set, camera.index, solid.entity, solid.instance)
    if key in _REFERENCES:
        return _REFERENCES[key]
    uv, valid = camera.project(solid.surface())
    uv = uv[valid & camera.inside(uv, -50.0)]
    if len(uv) == 0:
        _REFERENCES[key] = None
        return None
    w, h = camera.size
    u0, v0 = max(int(math.floor(uv[:, 0].min())) - 4, 0), max(int(math.floor(uv[:, 1].min())) - 4, 0)
    u1, v1 = min(int(math.ceil(uv[:, 0].max())) + 4, w), min(int(math.ceil(uv[:, 1].max())) + 4, h)
    if u1 <= u0 or v1 <= v0:
        _REFERENCES[key] = None
        return None
    sub = (np.arange(4) + 0.5) / 4.0
    us = (np.arange(u0, u1)[:, None] + sub[None, :]).ravel()
    vs = (np.arange(v0, v1)[:, None] + sub[None, :]).ravel()
    uu, vv = np.meshgrid(us, vs)
    d, ok = camera.unproject(np.stack([uu.ravel(), vv.ravel()], axis=1))
    hit = (solid.hit(camera.rig_t_cam, d) & ok).reshape(len(vs), len(us))
    coverage = hit.reshape(v1 - v0, 4, u1 - u0, 4).mean(axis=(1, 3))
    _REFERENCES[key] = Reference(u0, v0, coverage)
    return _REFERENCES[key]


def stock_click(camera: Camera) -> Float64[np.ndarray, "2"] | None:
    """Box instance 0's centre where a stock pinhole draws it, when that pixel is far (> 12 px) from every lens drawing."""
    if camera.model != "kannala_brandt":
        return None
    box: Solid = SOLIDS[0]
    uv, valid = camera.stock(box.centre[None])
    if not (valid[0] and camera.inside(uv, 20.0)[0]):
        return None
    for solid in SOLIDS:
        ref = reference(camera, solid)
        if ref is not None and ref.mask.any() and nearest(uv, ref.pixels(True))[0] < 12.0:
            return None
    return uv[0]


# --------------------------------------------------------------------------------------------------------------- checks


def point_rows(result: PassResult) -> list[dict[str, Any]]:
    """Each anchor: expected (oracle i) and drawn position, error, distance from the centre."""
    camera = result.camera
    p = anchor_points()
    uv, valid = camera.project(p)
    rows: list[dict[str, Any]] = []
    for i, (name, theta, *_) in enumerate(ANCHORS):
        drawn = image_pixels(colour_mask(result.shot, POINT_COLOURS[i]), result.screen, camera)
        row: dict[str, Any] = {
            "anchor": name,
            "theta_deg": theta,
            "expected_px": uv[i].round(2).tolist() if valid[i] else None,
            "in_field": bool(in_field(camera, p[i : i + 1])[0]),
            "drawn_px_count": len(drawn),
        }
        if len(drawn) >= 10:
            centre = drawn.mean(axis=0)
            row["drawn_px"] = centre.round(3).tolist()
            row["from_centre_px"] = round(float(np.linalg.norm(centre - camera.centre)), 3)
            if valid[i]:
                row["error_px"] = round(float(np.linalg.norm(centre - uv[i])), 3)
        rows.append(row)
    return rows


def curve_errors(drawn: Float64[np.ndarray, "n 2"], curve: Float64[np.ndarray, "m 2"], camera: Camera) -> tuple[float, float]:
    """(max distance from a curve sample at least 3 px inside the image to the nearest drawn pixel, max distance from a
    drawn pixel to the curve; the curve runs 3 px past the image edge, so a line drawn to the edge is not penalised)."""
    inner = curve[camera.inside(curve, 3.0)] if len(curve) else curve
    if len(inner) == 0:
        return 0.0, 0.0
    to_drawn = float(nearest(inner, drawn).max())
    to_curve = float(nearest(drawn, curve).max()) if len(drawn) else 0.0
    return to_drawn, to_curve


def sample_segment(
    camera: Camera, a: Float64[np.ndarray, "3"], b: Float64[np.ndarray, "3"], margin: float, upto: float = 1.0
) -> Float64[np.ndarray, "n 2"]:
    """The segment's image through oracle (i) (the logged lens's domain, its logged field limit included), densely
    sampled and thinned to about 0.25 px spacing, inside the image."""
    t = np.linspace(0.0, upto, 40001)
    uv, valid = camera.project(a[None] + t[:, None] * (b - a)[None])
    keep = valid & camera.inside(uv, margin)
    uv = uv[keep]
    if len(uv) == 0:
        return uv
    out = [uv[0]]
    for q in uv[1:]:
        if np.linalg.norm(q - out[-1]) >= 0.25:
            out.append(q)
    return np.array(out)


def silhouette(result: PassResult, solid: Solid) -> dict[str, Any] | None:
    """The drawn silhouette against the inverse-ray reference, on the image pixel grid inside the reference box. A
    mismatched pixel's error is its distance to the nearest pixel on the other side of the reference edge, less half a
    pixel. ``inner`` errors (reference covered, nothing drawn) include the triangulation of curved shapes."""
    camera = result.camera
    ref = reference(camera, solid)
    if ref is None or not ref.mask.any():
        return None
    others = [s for s in SOLIDS if s.entity == solid.entity and s is not solid]
    mask = ref.mask.copy()
    for other in others:  # the same entity's other instances share the colour: count them as reference too
        o = reference(camera, other)
        if o is not None:
            h, w = mask.shape
            sub = np.zeros_like(mask)
            ys, xs = np.nonzero(o.mask)
            ys, xs = ys + o.v0 - ref.v0, xs + o.u0 - ref.u0
            keep = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)
            sub[ys[keep], xs[keep]] = True
            mask |= sub
    h, w = mask.shape
    vs, us = np.mgrid[0:h, 0:w]
    centres = np.stack([us.ravel() + ref.u0 + 0.5, vs.ravel() + ref.v0 + 0.5], axis=1).astype(np.float64)
    xy = np.floor(result.screen.to_screen(centres) + 0.5).astype(int)
    sh, sw = result.shot.shape[:2]
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < sw) & (xy[:, 1] >= 0) & (xy[:, 1] < sh)
    drawn_screen = hue_mask(result.shot, solid.colour)
    drawn = np.zeros(len(centres), dtype=bool)
    drawn[inside] = drawn_screen[xy[inside, 1], xy[inside, 0]]
    drawn = drawn.reshape(h, w)
    in_image = camera.inside(centres, 0.5).reshape(h, w)
    ref_in, ref_out = centres[mask.ravel()], centres[~mask.ravel()]
    spill = centres[(drawn & ~mask & in_image).ravel()]
    gap = centres[(~drawn & mask & in_image).ravel()]
    spill_err = nearest(spill, ref_in) - 0.5 if len(spill) else np.zeros(0)
    gap_err = nearest(gap, ref_out) - 0.5 if len(gap) else np.zeros(0)
    errors = np.concatenate([spill_err, gap_err])
    return {
        "reference_px": int((mask & in_image).sum()),
        "drawn_px": int((drawn & in_image).sum()),
        "max_error_px": round(float(errors.max()), 3) if len(errors) else 0.0,
        "p99_error_px": round(float(np.percentile(errors, 99)), 3) if len(errors) else 0.0,
        "outer_spill_max_px": round(float(spill_err.max()), 3) if len(spill_err) else 0.0,
        "inner_gap_max_px": round(float(gap_err.max()), 3) if len(gap_err) else 0.0,
        "mismatched_px": int(len(errors)),
    }


# --------------------------------------------------------------------------------------------------------------- tests

LENS_SETS = ["pinhole", "fisheye", pytest.param("equirect", marks=pytest.mark.xfail(strict=True, reason="equirect is phase 2"))]


def test_the_logged_field_limit_holds_both_ways_on_the_fisheye() -> None:
    """With the logged 97.5-degree limit, a 95-degree ray has a pixel (487.2 px from the centre) and that pixel has the
    ray back; a 100-degree diagonal ray has none, and its pixel (inside the 1000 px square, outside the image circle)
    has no ray. Without the limit, both directions accept the 100-degree diagonal."""
    require("fisheye")
    camera: Camera = read_set("fisheye").cameras[0]
    assert camera.max_angle is not None and abs(camera.max_angle - math.radians(97.5)) < 1e-9, camera.max_angle

    def ray(theta_deg: float, phi_deg: float) -> Float64[np.ndarray, "1 3"]:
        t, p = math.radians(theta_deg), math.radians(phi_deg)
        cam = np.array([[math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)]])
        return cam @ camera.rig_R_cam.T + camera.rig_t_cam

    unlimited: Camera = replace(camera, max_angle=None)
    for cam, want_100 in ((camera, False), (unlimited, True)):
        uv95, ok95 = cam.project(ray(95.0, 0.0))
        assert ok95[0] and abs(float(np.hypot(*(uv95[0] - camera.centre))) - camera.k[0] * math.radians(95.0)) < 1e-6
        back95, back_ok95 = cam.unproject(uv95)
        assert back_ok95[0]
        uv100, ok100 = cam.project(ray(100.0, 45.0))
        assert bool(ok100[0]) == want_100
        assert camera.inside(unlimited.project(ray(100.0, 45.0))[0], 0.0)[0], "the 100-degree diagonal lands in the image square"
        _, back_ok100 = cam.unproject(unlimited.project(ray(100.0, 45.0))[0])
        assert bool(back_ok100[0]) == want_100


def test_the_two_oracles_agree_and_the_layers_hold_tartanairs_cameras(runs: Runs) -> None:
    """Oracle (i) from the logged numbers and oracle (ii) from TartanAir's law agree on every in-field anchor; the gt
    pose at T0 is the same in every camera set (one trajectory)."""
    failures: list[str] = []
    poses = {}
    for name in ("pinhole", "fisheye", "equirect"):
        cs = runs.camera_set(name)
        poses[name] = (cs.world_R_rig, cs.world_t_rig)
        for camera in cs.cameras:
            p = np.concatenate([anchor_points(), DEPTH_POINTS])
            uv_i, ok_i = camera.project(p)
            uv_ii, field_ii = tartanair_project(camera, p)
            both = ok_i & field_ii
            worst = float(np.linalg.norm(uv_i[both] - uv_ii[both], axis=1).max())
            runs.report.setdefault("oracle_agreement_max_px", {})[camera.name] = worst
            if worst > 0.01:
                failures.append(f"{camera.name}: the oracles differ by {worst:.4f} px on in-field anchors")
            disagree = [ANCHORS[i][0] for i in np.nonzero(ok_i[: len(ANCHORS)] & ~field_ii[: len(ANCHORS)])[0]]
            runs.report.setdefault("outside_tartanair_field_but_in_lens_domain", {})[camera.name] = disagree
    for name, (rot, t) in poses.items():
        if not (np.allclose(rot, poses["fisheye"][0], atol=1e-6) and np.allclose(t, poses["fisheye"][1], atol=1e-6)):
            failures.append(f"{name}: the gt pose at T0 differs from the fisheye set's")
    fisheye = runs.camera("fisheye")
    if abs(fisheye.k[0] - FISHEYE_F) > 1e-3 or fisheye.k[2] != 499.5 or fisheye.model != "kannala_brandt":
        failures.append(f"fisheye camera logged as {fisheye.model} {fisheye.k}, TartanAir says f = {FISHEYE_F:.4f}, c = 499.5")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("camera_set", LENS_SETS)
def test_point_centres_are_on_the_lens_pixel(runs: Runs, camera_set: str) -> None:
    camera = runs.camera(camera_set)
    result = runs.run(camera_set, 0, "points", point_targets(camera))
    rows = point_rows(result)
    runs.report.setdefault("points", {})[camera.name] = rows
    expected = [r for r in rows if r["in_field"] and r["expected_px"] is not None and camera.inside(np.array([r["expected_px"]]), 8.0)[0]]
    assert expected, f"{camera.name}: no anchor is in the image"
    bad = [
        f"{r['anchor']}: error {r.get('error_px', 'not drawn')} px (expected {r['expected_px']})"
        for r in expected
        if r.get("error_px", math.inf) > 0.5
    ]
    assert not bad, f"{camera.name}: point centres off the lens pixel by more than 0.5 px:\n" + "\n".join(bad)


def test_the_95_degree_points_are_487_px_from_the_centre(runs: Runs) -> None:
    result = runs.run("fisheye", 0, "points", point_targets(runs.camera("fisheye")))
    rows = {r["anchor"]: r for r in point_rows(result)}
    radii = {name: rows[name].get("from_centre_px") for name in ("95deg_1m", "95deg_3m", "95deg_8m")}
    runs.report["95deg_from_centre_px"] = radii
    assert all(r is not None and abs(r - 487.2) <= 0.5 for r in radii.values()), f"95 degree points from the centre: {radii} (want 487.2 +- 0.5)"


@pytest.mark.parametrize("camera_set", ["pinhole", "fisheye"])
def test_the_600_m_point_is_drawn(runs: Runs, camera_set: str) -> None:
    result = runs.run(camera_set, 0, "points", point_targets(runs.camera(camera_set)))
    row = next(r for r in point_rows(result) if r["anchor"] == "600m")
    assert row.get("error_px", math.inf) <= 0.5, f"{camera_set}: the 600 m point: {row}"


@pytest.mark.parametrize("camera_set", ["pinhole", "fisheye"])
def test_points_outside_the_field_are_not_drawn(runs: Runs, camera_set: str) -> None:
    """Outside: behind a pinhole or outside its image; past 97.5 degrees on the 195 degree fisheye (98 and 110 degrees),
    placed where oracle (i) (KB4 to pi) would still land them inside the image rectangle."""
    camera = runs.camera(camera_set)
    result = runs.run(camera_set, 0, "points", point_targets(camera))
    rows = point_rows(result)
    p = anchor_points()
    uv, valid = camera.project(p)
    outside = [r for i, r in enumerate(rows) if not (r["in_field"] and valid[i] and camera.inside(uv[i : i + 1], -6.0)[0])]
    runs.report.setdefault("outside_field", {})[camera.name] = [(r["anchor"], r["drawn_px_count"], r.get("from_centre_px")) for r in outside]
    if camera_set == "fisheye":
        # Layout: without its field limit the lens would put these anchors inside the image, so the limit decides.
        unlimited_uv, unlimited_valid = replace(camera, max_angle=None).project(p)
        lens_inside = [
            r["anchor"] for i, r in enumerate(rows) if not r["in_field"] and unlimited_valid[i] and camera.inside(unlimited_uv[i : i + 1], 6.0)[0]
        ]
        assert {"98deg_1m", "98deg_3m", "98deg_8m", "110deg_3m"} <= set(lens_inside), f"layout: {lens_inside} must hold the 98/110 degree anchors"
        # The writer logs the field limit beside the lens; without it the logged lens (KB4, zero terms) sees past it.
        base: list[rrc.Chunk] = rrc.RrdReader(files("fisheye")[0]).stream().to_chunks()
        limit = optional_static_cell(base, camera.pinhole, MAX_ANGLE)
        assert limit is not None and abs(float(np.asarray(limit).reshape(-1)[0]) - HALF_FIELD) < 1e-6, f"logged field limit: {limit}"
    drawn = [f"{r['anchor']} ({r['drawn_px_count']} px, {r.get('from_centre_px')} px from the centre)" for r in outside if r["drawn_px_count"] > 3]
    assert not drawn, (
        f"{camera.name}: points outside the camera's field are drawn (TartanAir renders 195 degrees; the logged lens, KB4 with"
        " zero coefficients, has no field limit of its own):\n" + "\n".join(drawn)
    )


def test_nothing_is_drawn_where_a_stock_pinhole_would_put_an_off_axis_point(runs: Runs) -> None:
    camera = runs.camera("fisheye")
    result = runs.run("fisheye", 0, "points", point_targets(camera))
    p = anchor_points()
    lens_uv, _ = camera.project(p)
    stock_uv, stock_ok = camera.stock(p)
    checked, bad = [], []
    for i, (name, theta, *_) in enumerate(ANCHORS):
        if theta < 20 or not stock_ok[i] or not camera.inside(stock_uv[i : i + 1], 8.0)[0] or np.linalg.norm(stock_uv[i] - lens_uv[i]) < 8.0:
            continue
        checked.append(name)
        drawn = image_pixels(colour_mask(result.shot, POINT_COLOURS[i]), result.screen, camera)
        if len(drawn) and nearest(stock_uv[i : i + 1], drawn)[0] <= 2.0:
            bad.append(f"{name}: drawn at the stock pinhole pixel {stock_uv[i].round(1).tolist()}")
    runs.report["stock_position_negative_control"] = {"checked": checked, "failures": bad}
    assert checked, "no anchor has a stock pinhole position inside the image, away from its lens position"
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("camera_set", LENS_SETS)
def test_lines_follow_the_lens_curve(runs: Runs, camera_set: str) -> None:
    """Each segment sampled densely through oracle (i): every sample has a drawn pixel within 1 px, and every drawn pixel
    lies within 2 px of the curve (1 px plus the line's half-width). Arrow shafts: the first 60 %, samples only."""
    camera = runs.camera(camera_set)
    result = runs.run(camera_set, 0, "lines", line_targets(camera))
    rows: dict[str, Any] = {}
    failures: list[str] = []
    for label, colour, (a, b) in (("bar", "green", BAR), ("through", "magenta", THROUGH)):
        curve = sample_segment(camera, a, b, -3.0)
        drawn = image_pixels(hue_mask(result.shot, colour), result.screen, camera)
        to_drawn, to_curve = curve_errors(drawn, curve, camera)
        rows[label] = {
            "samples": len(curve),
            "drawn_px": len(drawn),
            "sample_to_drawn_max_px": round(to_drawn, 3),
            "drawn_to_curve_max_px": round(to_curve, 3),
        }
        if len(curve) and (to_drawn > 1.0 or to_curve > 2.0):
            failures.append(f"{label}: sample-to-drawn {to_drawn:.2f} px, drawn-to-curve {to_curve:.2f} px")
    drawn = image_pixels(hue_mask(result.shot, "orange"), result.screen, camera)
    for i in range(2):
        curve = sample_segment(camera, ARROW_ORIGINS[i], ARROW_ORIGINS[i] + ARROW_VECTORS[i], 3.0, upto=0.6)
        to_drawn = float(nearest(curve, drawn).max()) if len(curve) else 0.0
        rows[f"arrow-{i}"] = {"samples": len(curve), "sample_to_drawn_max_px": round(to_drawn, 3)}
        if len(curve) and to_drawn > 1.0:
            failures.append(f"arrow {i}: shaft sample-to-drawn {to_drawn:.2f} px")
    runs.report.setdefault("lines", {})[camera.name] = rows
    assert not failures, f"{camera.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("camera_set", ["pinhole", "fisheye"])
def test_a_line_through_the_camera_plane_draws_no_streak(runs: Runs, camera_set: str) -> None:
    """The strip from 2 m in front to 2 m behind: nothing drawn closer to the centre than its front vertex."""
    camera = runs.camera(camera_set)
    result = runs.run(camera_set, 0, "lines", line_targets(camera))
    front_uv, _ = camera.project(THROUGH[:1])
    front_r = float(np.linalg.norm(front_uv[0] - camera.centre))
    drawn = image_pixels(hue_mask(result.shot, "magenta"), result.screen, camera)
    assert len(drawn) > 20, f"{camera.name}: the through-the-camera line is not drawn"
    closest = float(np.linalg.norm(drawn - camera.centre, axis=1).min())
    runs.report.setdefault("through_line", {})[camera.name] = {"front_vertex_from_centre_px": front_r, "closest_drawn_px": closest}
    assert closest >= front_r - 1.5, f"{camera.name}: drawn {closest:.1f} px from the centre, its front vertex is at {front_r:.1f} px: a streak"


@pytest.mark.parametrize("camera_set", ["pinhole", "fisheye"])
def test_solid_silhouettes_match_the_inverse_ray_reference(runs: Runs, camera_set: str) -> None:
    camera = runs.camera(camera_set)
    # Layout precondition: the solids' references stay apart (3 px), so each colour mask holds one fixture only.
    refs = [(s, reference(camera, s)) for s in SOLIDS]
    for i, (a, ra) in enumerate(refs):
        for b, rb in refs[i + 1 :]:
            if ra is not None and rb is not None and ra.mask.any() and rb.mask.any() and a.entity != b.entity:
                gap = float(nearest(ra.pixels(True)[::7], rb.pixels(True)).min())
                assert gap > 3.0, f"layout: {a.entity} and {b.entity} are {gap:.1f} px apart on {camera.name}"
    result = runs.run(camera_set, 0, "solids", solid_targets(camera))
    rows: dict[str, Any] = {}
    failures: list[str] = []
    for solid in SOLIDS:
        label = solid.entity.rsplit("/", 1)[1] + ("" if solid.instance is None else f"-{solid.instance}")
        if solid.wire:
            corners = (
                np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64) * solid.half @ solid.rotation.T
                + solid.centre
            )
            edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
            curve = np.concatenate([sample_segment(camera, corners[i], corners[j], -3.0) for i, j in edges] + [np.zeros((0, 2))])
            drawn = image_pixels(hue_mask(result.shot, solid.colour), result.screen, camera)
            to_drawn, to_curve = curve_errors(drawn, curve, camera)
            rows[label] = {"edge_samples": len(curve), "sample_to_drawn_max_px": round(to_drawn, 3), "drawn_to_edge_max_px": round(to_curve, 3)}
            if len(curve) and (to_drawn > 1.0 or to_curve > 2.0):
                failures.append(f"{label}: edges sample-to-drawn {to_drawn:.2f} px, drawn-to-edge {to_curve:.2f} px")
            continue
        row = silhouette(result, solid)
        if row is None:
            continue
        rows[label] = row
        if label == BIG_TRIANGLE:
            continue  # test_a_large_mesh3d_triangle_bends_through_the_lens
        if row["max_error_px"] > 1.0:
            failures.append(
                f"{label}: silhouette off by up to {row['max_error_px']} px (spill {row['outer_spill_max_px']}, gap {row['inner_gap_max_px']})"
            )
    runs.report.setdefault("solids", {})[camera.name] = rows
    assert rows, f"{camera.name}: no solid is in the image"
    assert not failures, f"{camera.name}:\n" + "\n".join(failures)


BIG_TRIANGLE = "mesh_triangle"
"""The large slanted Mesh3D triangle: its corners go through the lens, its long edges stay straight until Mesh3D
triangles are refined in lens views (plan v2: phase 2). Boxes, ellipsoids and capsules are refined now."""


@pytest.mark.parametrize(
    "camera_set",
    [
        "pinhole",
        pytest.param(
            "fisheye",
            marks=pytest.mark.xfail(strict=True, reason="phase 2 (plan v2): large Mesh3D triangles are not refined in lens views"),
        ),
    ],
)
def test_a_large_mesh3d_triangle_bends_through_the_lens(runs: Runs, camera_set: str) -> None:
    camera = runs.camera(camera_set)
    solid = next(s for s in SOLIDS if s.entity.rsplit("/", 1)[1] == BIG_TRIANGLE)
    result = runs.run(camera_set, 0, "solids", solid_targets(camera))
    row = silhouette(result, solid)
    assert row is not None, f"{camera.name}: the large triangle is not in the image"
    assert row["max_error_px"] <= 1.0, (
        f"{camera.name}: silhouette off by up to {row['max_error_px']} px (spill {row['outer_spill_max_px']}, gap {row['inner_gap_max_px']})"
    )


@pytest.mark.parametrize("camera_set", ["pinhole", "fisheye"])
def test_the_front_point_hides_the_back_point(runs: Runs, camera_set: str) -> None:
    camera = runs.camera(camera_set)
    result = runs.run(camera_set, 0, "points", point_targets(camera))
    uv, _ = camera.project(DEPTH_POINTS[1:])
    back = image_pixels(colour_mask(result.shot, DEPTH_COLOURS[0]), result.screen, camera)
    front = image_pixels(colour_mask(result.shot, DEPTH_COLOURS[1]), result.screen, camera)
    near_front = int((np.linalg.norm(front - uv[0], axis=1) <= 8).sum()) if len(front) else 0
    near_back = int((np.linalg.norm(back - uv[0], axis=1) <= 8).sum()) if len(back) else 0
    runs.report.setdefault("depth", {})[camera.name] = {"front_px": near_front, "back_px": near_back}
    assert near_front >= 20 and near_back == 0, f"{camera.name}: front {near_front} px, back {near_back} px at the pair's pixel"


def test_the_fisheye_and_the_pinhole_agree_through_the_rotation_alone(runs: Runs) -> None:
    """lcam_front and lcam_fish share one centre: the observed fisheye pixel, unprojected and turned by the rotation
    between them (identity here), projects onto the observed pinhole pixel, with no depth."""
    fisheye, pinhole = runs.camera("fisheye"), runs.camera("pinhole")
    rows_f = point_rows(runs.run("fisheye", 0, "points", point_targets(fisheye)))
    rows_p = point_rows(runs.run("pinhole", 0, "points", point_targets(pinhole)))
    errors: dict[str, float] = {}
    for rf, rp in zip(rows_f, rows_p, strict=True):
        if "drawn_px" in rf and "drawn_px" in rp and rp["in_field"]:
            d, ok = fisheye.unproject(np.array([rf["drawn_px"]]))  # a rig-frame ray: the rotation is applied here
            uv, valid = pinhole.project(pinhole.rig_t_cam + d)
            if ok[0] and valid[0]:
                errors[rf["anchor"]] = round(float(np.linalg.norm(uv[0] - np.array(rp["drawn_px"]))), 3)
    runs.report["cross_camera_px"] = errors
    assert len(errors) >= 4, f"too few anchors seen by both cameras: {errors}"
    assert max(errors.values()) <= 1.0, f"fisheye -> pinhole through the rotation: {errors}"


def test_the_left_and_right_fisheyes_triangulate_the_known_point(runs: Runs) -> None:
    index = [name for name, *_ in ANCHORS].index("triangulate_1.5m")
    known = anchor_points()[index]
    rays = []
    for cam in (0, 1):
        camera = runs.camera("fisheye", cam)
        row = point_rows(runs.run("fisheye", cam, "points"))[index]
        assert "drawn_px" in row, f"fisheye cam {cam}: the triangulation point is not drawn"
        d, _ = camera.unproject(np.array([row["drawn_px"]]))
        rays.append((camera.rig_t_cam, d[0] / np.linalg.norm(d[0])))
    (o1, d1), (o2, d2) = rays
    # Midpoint of the shortest segment between the two rays.
    w = o1 - o2
    a, b, c, dd, e = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ w, d2 @ w
    s = (b * e - c * dd) / (a * c - b * b)
    t = (a * e - b * dd) / (a * c - b * b)
    point = 0.5 * ((o1 + s * d1) + (o2 + t * d2))
    error_mm = float(np.linalg.norm(point - known)) * 1000.0
    runs.report["triangulation_error_mm"] = error_mm
    assert error_mm <= 5.0, f"left/right fisheye triangulation is {error_mm:.1f} mm from the known point at 1.5 m"


@pytest.mark.parametrize("camera_set", ["pinhole", "fisheye"])
def test_hover_and_click_select_the_entity_and_instance(runs: Runs, camera_set: str) -> None:
    camera = runs.camera(camera_set)
    plans = {"points": point_targets(camera), "lines": line_targets(camera), "solids": solid_targets(camera)}
    rows: dict[str, Any] = {}
    failures: list[str] = []
    for pass_name, targets in plans.items():
        result = runs.run(camera_set, 0, pass_name, targets)
        for target in targets:
            got = result.clicks.get(target.label, [])
            ours = [(path, inst) for path, inst in got if path.startswith(LAYER)]
            rows[f"{pass_name}/{target.label}"] = {"want": (target.entity, target.instance), "got": got}
            if target.entity is None:
                if ours:
                    failures.append(f"{target.label}: clicking the stock pinhole position selected {ours}")
                continue
            if target.instance == "single":
                good = ours in ([(target.entity, None)], [(target.entity, 0)])
            else:
                good = ours == [(target.entity, target.instance)]
            if not good:
                failures.append(f"{target.label}: selected {got}, want {target.entity} instance {target.instance}")
    runs.report.setdefault("picking", {})[camera.name] = rows
    assert rows, f"{camera.name}: nothing to click"
    assert not failures, f"{camera.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("camera_set", ["pinhole", "fisheye"])
def test_visual_proof_over_the_video(runs: Runs, camera_set: str) -> None:
    """Every fixture over the camera's own video frame at T0 (the screenshot is the proof; the check only asserts that
    the video frame was decoded under the drawings)."""
    result = runs.run(camera_set, 0, "proof")
    spread = result.shot.max(axis=2).astype(int) - result.shot.min(axis=2).astype(int)
    assert int((spread > 30).sum()) > 20000, f"{camera_set}: the video frame did not show"
