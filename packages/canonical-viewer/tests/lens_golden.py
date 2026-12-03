"""The shared harness of the lens viewer's pixel goldens (``test_lens_viewer_2d.py``, ``test_lens_viewer_tartanair.py``).

Pixel convention, the only one in these tests: Rerun draws image pixel i over [i, i + 1], so pixel i's centre is
i + 0.5. The window is read the same way: window pixel (x, y) covers [x, x + 1] x [y, y + 1]. ``ScreenMap`` maps
continuous image coordinates to continuous window coordinates (the pointer takes those directly). A pixel index becomes
a coordinate in one place, ``pixel_centres`` (+ 0.5); a coordinate becomes an index by ``floor``. Calibrations (fx fy
cx cy as logged) put pixel centres at integers, so the f64 oracles add 0.5 to reach Rerun coordinates.

Expected positions come from the oracle only (``Lens``; TartanAir's camera wraps it), never from what the viewer drew.
"""

import io
import math
from dataclasses import dataclass, field
from typing import Literal, TypeAlias

import numpy as np
import pyarrow as pa
import rerun as rr
from jaxtyping import Bool, Float64, Int64, UInt8
from PIL import Image

MODEL = "simplecv.components.DistortionModel"
COEFFICIENTS = "simplecv.components.DistortionCoefficients"
MAX_ANGLE = "simplecv.components.MaxHalfFieldAngle"
Colour: TypeAlias = tuple[int, int, int]
FlatColour: TypeAlias = Literal["red", "orange", "yellow", "green", "cyan", "blue", "magenta"]
RGB: dict[FlatColour, Colour] = {
    "red": (255, 0, 0),
    "orange": (255, 128, 0),
    "yellow": (255, 255, 0),
    "green": (0, 255, 0),
    "cyan": (0, 255, 255),
    "blue": (0, 0, 255),
    "magenta": (255, 0, 255),
}
HUES: dict[FlatColour, float] = {"red": 0.0, "orange": 30.0, "yellow": 60.0, "green": 120.0, "cyan": 180.0, "blue": 240.0, "magenta": 300.0}
CHROME_ROWS: tuple[int, int] = (70, 40)
"""Window rows above (the top panel and the view's tab) and below (the time panel) the view, left out of colour masks."""
LensModel: TypeAlias = Literal["kannala_brandt", "brown_conrady", "double_sphere", "mei_v3"]
SolidKind: TypeAlias = Literal["box", "ellipsoid", "capsule", "triangles"]
Json: TypeAlias = "float | int | str | bool | None | list[Json] | dict[str, Json]"
"""A value of a measurement report (written as JSON evidence; test files are not beartype-checked)."""
Instance: TypeAlias = int | None | Literal["single"]
"""What a click must select: one instance, the whole entity (``None``), or ``"single"`` (instance 0 or the entity)."""


# ---------------------------------------------------------------------------------------------------------------- maths


def direction(theta_deg: float, phi_deg: float) -> Float64[np.ndarray, "3"]:
    """A unit ray in an RDF frame, ``theta`` off the optical axis, ``phi`` around it (0 = +x, 90 = +y down)."""
    t: float = math.radians(theta_deg)
    p: float = math.radians(phi_deg)
    return np.array([math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)])


def axis_angle(axis: tuple[float, float, float], degrees: float) -> Float64[np.ndarray, "3 3"]:
    """The rotation by ``degrees`` about ``axis`` (Rodrigues)."""
    a: Float64[np.ndarray, "3"] = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    t: float = math.radians(degrees)
    k: Float64[np.ndarray, "3 3"] = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k)


def xyzw_from_matrix(m: Float64[np.ndarray, "3 3"]) -> Float64[np.ndarray, "4"]:
    """A rotation matrix's unit quaternion, xyzw (Shepperd: the largest diagonal term picks the stable formula)."""
    trace: float = float(np.trace(m))
    if trace > 0:
        s: float = 2.0 * math.sqrt(trace + 1.0)
        return np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s])
    i: int = int(np.argmax(np.diag(m)))
    j: int = (i + 1) % 3
    k: int = (i + 2) % 3
    s = 2.0 * math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
    q: Float64[np.ndarray, "4"] = np.zeros(4)
    q[i], q[j], q[k], q[3] = 0.25 * s, (m[j, i] + m[i, j]) / s, (m[k, i] + m[i, k]) / s, (m[k, j] - m[j, k]) / s
    return q


def matrix_from_xyzw(q: Float64[np.ndarray, "4"]) -> Float64[np.ndarray, "3 3"]:
    """The rotation matrix of a quaternion, xyzw (normalized first)."""
    x, y, z, w = (float(c) for c in q / np.linalg.norm(q))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def hue_colour(i: int, n: int) -> Colour:
    """A fully saturated, full-value colour; neighbours differ by more than 50 in one channel for n <= 28."""
    h: float = 6.0 * i / n
    sector: int = int(h) % 6
    frac: float = h - int(h)
    up: int = round(255 * frac)
    down: int = round(255 * (1.0 - frac))
    return [(255, up, 0), (down, 255, 0), (0, 255, up), (0, down, 255), (up, 0, 255), (255, 0, down)][sector]


def inside(uv: Float64[np.ndarray, "n 2"], size: tuple[int, int], margin: float) -> Bool[np.ndarray, " n"]:
    """Image positions at least ``margin`` inside an image of ``size`` (w, h); a negative margin reaches past it."""
    w, h = size
    return (uv[:, 0] >= margin) & (uv[:, 0] <= w - margin) & (uv[:, 1] >= margin) & (uv[:, 1] <= h - margin)


def nearest(a: Float64[np.ndarray, "n 2"], b: Float64[np.ndarray, "m 2"]) -> Float64[np.ndarray, " n"]:
    """Distance from each row of ``a`` to the nearest row of ``b`` (chunked; ``inf`` when ``b`` is empty)."""
    if len(b) == 0:
        return np.full(len(a), np.inf)
    out: Float64[np.ndarray, " n"] = np.empty(len(a))
    for i in range(0, len(a), 2048):
        d: Float64[np.ndarray, "k m 2"] = a[i : i + 2048, None, :] - b[None, :, :]
        out[i : i + 2048] = np.sqrt((d * d).sum(axis=2)).min(axis=1)
    return out


# ----------------------------------------------------------------------------------------------------------- the oracle


def angular_peak(k: list[float], limit: float) -> float:
    """End of the increasing branch of ``theta (1 + k1 theta^2 + ...)`` (kornia-staging ``angular::peak``), at most
    ``limit``."""
    t: Float64[np.ndarray, " n"] = np.linspace(0.0, limit, 400001)[1:]
    slope: Float64[np.ndarray, " n"] = 1.0 + sum((2 * i + 3) * ki * t ** (2 * i + 2) for i, ki in enumerate(k))
    bad: Int64[np.ndarray, " m"] = np.nonzero(slope < 0.0)[0]
    return float(t[bad[0]]) if len(bad) else limit


def brown_fold(k: tuple[float, ...]) -> float | None:
    """Where Brown's radial map stops increasing or its denominator reaches zero (contract ``brown_radial_fold``), as a
    radius in the normalized undistorted plane; ``None`` when it increases everywhere."""
    k1, k2, k3, k4, k5, k6 = k[0], k[1], k[4], k[5], k[6], k[7]
    s: Float64[np.ndarray, " n"] = np.logspace(-6, 10, 800001)
    num: Float64[np.ndarray, " n"] = 1 + s * (k1 + s * (k2 + s * k3))
    den: Float64[np.ndarray, " n"] = 1 + s * (k4 + s * (k5 + s * k6))
    g: Float64[np.ndarray, " n"] = num * den + 2 * s * ((k1 + 2 * k2 * s + 3 * k3 * s * s) * den - num * (k4 + 2 * k5 * s + 3 * k6 * s * s))
    bad: Int64[np.ndarray, " m"] = np.nonzero((g <= 0) | (den <= 0))[0]
    return float(math.sqrt(s[bad[0]])) if len(bad) else None


BROWN_MIN_DEPTH = 1e-5
"""Brown's smallest accepted depth (``f64::sophus_epsilon_sqrt()`` in the renderer)."""


def ray_of(w: Float64[np.ndarray, "n 2"]) -> Float64[np.ndarray, "n 3"]:
    """Angle-axis-style parameter (theta cos phi, theta sin phi) to a unit RDF ray; smooth through the axis."""
    t: Float64[np.ndarray, " n"] = np.hypot(w[:, 0], w[:, 1])
    s: Float64[np.ndarray, " n"] = np.sinc(t / math.pi)  # sin(t) / t
    return np.stack([s * w[:, 0], s * w[:, 1], np.cos(t)], axis=1)


@dataclass(frozen=True, slots=True)
class Lens:
    """One logged camera at the origin and its f64 oracle (the ``Lens::project`` equivalent of
    ``lens-viewer/src/contract.rs``)."""

    name: str
    """The pytest id and file prefix."""
    model: LensModel
    """The logged ``DistortionModel``."""
    coefficients: tuple[float, ...]
    """The logged ``DistortionCoefficients``."""
    size: tuple[int, int]
    """Image width and height, px."""
    k: tuple[float, float, float, float]
    """fx fy cx cy as logged (calibration convention: pixel centres at integers)."""
    points: tuple[tuple[float, float, float], ...] = ()
    """(theta, phi, range) of the in-field points; one more at 600 m is added."""
    outside: tuple[float, float] = (180.0, 0.0)
    """(theta, phi) of a point outside the lens's field (or its image)."""
    wide: float = 0.0
    """The widest angle a solid fixture sits at."""
    camera_xyz: Literal["RDF", "RUB"] = "RDF"
    """The pinhole's ``camera_xyz``; the fixtures are logged in this frame."""
    theta_max: float = field(init=False)
    """KB4 / Fisheye62: the end of the increasing branch of the radial map (computed once)."""
    fold: float | None = field(init=False)
    """Brown: the fold radius of the radial map (computed once)."""

    def __post_init__(self) -> None:
        padded: list[float] = (list(self.coefficients) + [0.0] * 14)[:14]
        theta_max: float = angular_peak(padded[:4], math.pi) if self.kb4 else angular_peak(padded[:6], math.pi / 2)
        object.__setattr__(self, "theta_max", theta_max)
        object.__setattr__(self, "fold", brown_fold(tuple(padded)) if self.model == "brown_conrady" else None)

    @property
    def origin(self) -> Float64[np.ndarray, "3"]:
        """The camera centre, where every ray starts."""
        return np.zeros(3)

    @property
    def centre(self) -> Float64[np.ndarray, "2"]:
        """The principal point in Rerun image coordinates."""
        return np.array([self.k[2] + 0.5, self.k[3] + 0.5])

    @property
    def kb4(self) -> bool:
        """``kannala_brandt`` with no Fisheye62 terms."""
        padded: list[float] = (list(self.coefficients) + [0.0] * 8)[:8]
        return self.model == "kannala_brandt" and not any(padded[4:])

    def to_logged(self, p: Float64[np.ndarray, "n 3"]) -> Float64[np.ndarray, "n 3"]:
        """Camera RDF to the frame the fixtures are logged in (the camera entity's own 3D frame)."""
        return p * np.array([1.0, -1.0, -1.0]) if self.camera_xyz == "RUB" else p

    def project(self, p: Float64[np.ndarray, "n 3"]) -> tuple[Float64[np.ndarray, "n 2"], Bool[np.ndarray, " n"]]:
        """``Lens::project`` in f64: camera RDF points to Rerun image positions, and whether each is in the domain."""
        fx, fy, cx, cy = self.k
        x: Float64[np.ndarray, " n"] = p[:, 0]
        y: Float64[np.ndarray, " n"] = p[:, 1]
        z: Float64[np.ndarray, " n"] = p[:, 2]
        c: list[float] = list(self.coefficients)
        with np.errstate(all="ignore"):
            if self.model == "kannala_brandt" and self.kb4:
                k1, k2, k3, k4 = (c + [0.0] * 4)[:4]
                r: Float64[np.ndarray, " n"] = np.hypot(x, y)
                th: Float64[np.ndarray, " n"] = np.arctan2(r, z)
                t2: Float64[np.ndarray, " n"] = th * th
                rt: Float64[np.ndarray, " n"] = ((((k4 * t2 + k3) * t2 + k2) * t2 + k1) * t2 + 1.0) * th
                s: Float64[np.ndarray, " n"] = np.where(r > 0, rt / np.where(r > 0, r, 1.0), 1.0 / np.where(z != 0, z, 1.0))
                mx: Float64[np.ndarray, " n"] = x * s
                my: Float64[np.ndarray, " n"] = y * s
                valid: Bool[np.ndarray, " n"] = (th <= self.theta_max) & ~((r == 0) & (z <= 0))
            elif self.model == "kannala_brandt":
                k8: list[float] = (c + [0.0] * 8)[:8]
                px, py = k8[6], k8[7]
                a: Float64[np.ndarray, " n"] = x / z
                b: Float64[np.ndarray, " n"] = y / z
                n: Float64[np.ndarray, " n"] = np.hypot(a, b)
                th = np.arctan(n)
                poly: Float64[np.ndarray, " n"] = 1.0 + sum(ki * th ** (2 * (i + 1)) for i, ki in enumerate(k8[:6]))
                scale: Float64[np.ndarray, " n"] = np.where(n > 0, th / np.where(n > 0, n, 1.0), 1.0)
                qa: Float64[np.ndarray, " n"] = poly * scale * a
                qb: Float64[np.ndarray, " n"] = poly * scale * b
                rr2: Float64[np.ndarray, " n"] = qa * qa + qb * qb
                temp: Float64[np.ndarray, " n"] = 2 * (qa * px + qb * py)
                mx, my = qa + (temp * qa + rr2 * px), qb + (temp * qb + rr2 * py)
                valid = (z > 0) & (th < self.theta_max)
            elif self.model == "brown_conrady":
                k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tx, ty = (c + [0.0] * 14)[:14]
                a, b = x / z, y / z
                r = a * a + b * b
                radial: Float64[np.ndarray, " n"] = (1 + r * (k1 + r * (k2 + r * k3))) / (1 + r * (k4 + r * (k5 + r * k6)))
                q0: Float64[np.ndarray, " n"] = a * radial + 2 * p1 * a * b + p2 * (r + 2 * a * a) + (s1 * r + s2 * r * r)
                q1: Float64[np.ndarray, " n"] = b * radial + 2 * p2 * a * b + p1 * (r + 2 * b * b) + (s3 * r + s4 * r * r)
                sx, cxt, sy, cyt = math.sin(tx), math.cos(tx), math.sin(ty), math.cos(ty)
                d: Float64[np.ndarray, " n"] = sy * q0 - cyt * sx * q1 + cyt * cxt
                mx, my = cxt * q0 / d, (cyt * q1 - sy * sx * q0) / d
                valid = z >= BROWN_MIN_DEPTH
                if self.fold is not None:
                    valid &= r <= self.fold * self.fold
            elif self.model == "double_sphere":
                xi, alpha = c
                d1: Float64[np.ndarray, " n"] = np.sqrt(x * x + y * y + z * z)
                kk: Float64[np.ndarray, " n"] = xi * d1 + z
                d2: Float64[np.ndarray, " n"] = np.sqrt(x * x + y * y + kk * kk)
                n = alpha * d2 + (1 - alpha) * kk
                mx, my = x / n, y / n
                w1: float = (1 - alpha) / alpha if alpha > 0.5 else alpha / (1 - alpha)
                w2: float = (w1 + xi) / math.sqrt(2 * w1 * xi + xi * xi + 1)
                valid = (d1 > 0) & (z > -w2 * d1)
            else:
                xi, half_field, k1, k2, k3, p1, p2 = c
                norm: Float64[np.ndarray, " n"] = np.sqrt(x * x + y * y + z * z)
                den: Float64[np.ndarray, " n"] = z + xi * norm
                ax: Float64[np.ndarray, " n"] = x / den
                ay: Float64[np.ndarray, " n"] = y / den
                r2: Float64[np.ndarray, " n"] = ax * ax + ay * ay
                gain: Float64[np.ndarray, " n"] = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
                mx = ax * gain + 2 * p1 * ax * ay + p2 * (r2 + 2 * ax * ax)
                my = ay * gain + p1 * (r2 + 2 * ay * ay) + 2 * p2 * ax * ay
                valid = (norm > 0) & (z >= norm * math.cos(half_field))
            uv: Float64[np.ndarray, "n 2"] = np.stack([fx * mx + cx, fy * my + cy], axis=1) + 0.5
        return uv, valid & np.isfinite(uv).all(axis=1)

    def pinhole(self, p: Float64[np.ndarray, "n 3"]) -> tuple[Float64[np.ndarray, "n 2"], Bool[np.ndarray, " n"]]:
        """Where stock Rerun draws a point: the plain pinhole of the same K."""
        fx, fy, cx, cy = self.k
        with np.errstate(all="ignore"):
            uv: Float64[np.ndarray, "n 2"] = np.stack([fx * p[:, 0] / p[:, 2] + cx, fy * p[:, 1] / p[:, 2] + cy], axis=1) + 0.5
        return uv, p[:, 2] > 0

    def unproject(self, uv: Float64[np.ndarray, "n 2"]) -> tuple[Float64[np.ndarray, "n 3"], Bool[np.ndarray, " n"]]:
        """Unit rays through Rerun image positions: Newton on the forward map from a radial first guess; ``False`` where
        it does not converge or the ray is outside the domain."""
        fx, fy, cx, cy = self.k
        mx: Float64[np.ndarray, " n"] = (uv[:, 0] - 0.5 - cx) / fx
        my: Float64[np.ndarray, " n"] = (uv[:, 1] - 0.5 - cy) / fy
        th_tab: Float64[np.ndarray, " t"] = np.linspace(0.0, math.pi, 6001)
        tab: tuple[Float64[np.ndarray, "t 2"], Bool[np.ndarray, " t"]] = self.project(
            np.stack([np.sin(th_tab), np.zeros_like(th_tab), np.cos(th_tab)], axis=1)
        )
        radius: Float64[np.ndarray, " t"] = (tab[0][:, 0] - 0.5 - cx) / fx
        stop: int = len(th_tab)
        for i in range(1, len(th_tab)):
            if not tab[1][i] or radius[i] <= radius[i - 1]:
                stop = i
                break
        th0: Float64[np.ndarray, " n"] = np.interp(np.hypot(mx, my), radius[:stop], th_tab[:stop])
        phi: Float64[np.ndarray, " n"] = np.arctan2(my, mx)
        w: Float64[np.ndarray, "n 2"] = np.stack([th0 * np.cos(phi), th0 * np.sin(phi)], axis=1)
        h: float = 1e-7
        for _ in range(12):
            f0: Float64[np.ndarray, "n 2"] = self.project(ray_of(w))[0]
            fu: Float64[np.ndarray, "n 2"] = self.project(ray_of(w + [h, 0.0]))[0]
            fv: Float64[np.ndarray, "n 2"] = self.project(ray_of(w + [0.0, h]))[0]
            j: Float64[np.ndarray, "n 2 2"] = np.stack([(fu - f0) / h, (fv - f0) / h], axis=2)  # n x 2 (uv) x 2 (w)
            res: Float64[np.ndarray, "n 2"] = f0 - uv
            det: Float64[np.ndarray, " n"] = j[:, 0, 0] * j[:, 1, 1] - j[:, 0, 1] * j[:, 1, 0]
            with np.errstate(all="ignore"):
                step: Float64[np.ndarray, "n 2"] = np.stack(
                    [(j[:, 1, 1] * res[:, 0] - j[:, 0, 1] * res[:, 1]) / det, (-j[:, 1, 0] * res[:, 0] + j[:, 0, 0] * res[:, 1]) / det], axis=1
                )
            w = np.where(np.isfinite(step), w - np.clip(step, -0.2, 0.2), w)
        rays: Float64[np.ndarray, "n 3"] = ray_of(w)
        back: tuple[Float64[np.ndarray, "n 2"], Bool[np.ndarray, " n"]] = self.project(rays)
        return rays, back[1] & (np.linalg.norm(back[0] - uv, axis=1) < 1e-3)


# ----------------------------------------------------------------------------------------------------------- recording


def lens_batches(model: str, coefficients: list[float]) -> list[rr.DescribedComponentBatch]:
    """The simplecv lens components: the model and its float32 coefficients."""
    values: list[rr.AnyBatchValue] = [
        rr.AnyBatchValue(rr.ComponentDescriptor(MODEL, component_type=MODEL), pa.array([model])),
        rr.AnyBatchValue(rr.ComponentDescriptor(COEFFICIENTS, component_type=COEFFICIENTS), pa.array([coefficients], type=pa.list_(pa.float32()))),
    ]
    return [rr.DescribedComponentBatch(value, value.component_descriptor()) for value in values]


def field_limit(radians: float) -> list[rr.DescribedComponentBatch]:
    """The simplecv field limit ``MaxHalfFieldAngle``: radians off the optical axis, float64."""
    value: rr.AnyBatchValue = rr.AnyBatchValue(rr.ComponentDescriptor(MAX_ANGLE, component_type=MAX_ANGLE), pa.array([radians], type=pa.float64()))
    return [rr.DescribedComponentBatch(value, value.component_descriptor())]


def flat_png(size: tuple[int, int], grey: int) -> bytes:
    """A one-value grey PNG of ``size`` (w, h)."""
    data: io.BytesIO = io.BytesIO()
    Image.new("L", size, color=grey).save(data, format="PNG")
    return data.getvalue()


# ------------------------------------------------------------------------------------------------------------- solids


@dataclass(frozen=True, slots=True)
class Solid:
    """A solid (or wire) fixture, with what is needed to cast rays at it."""

    entity: str
    """The entity it is logged on."""
    kind: SolidKind
    """The shape."""
    colour: FlatColour
    """Its flat colour."""
    centre: Float64[np.ndarray, "3"] = field(default_factory=lambda: np.zeros(3))
    """Box and ellipsoid centre, capsule start."""
    rotation: Float64[np.ndarray, "3 3"] = field(default_factory=lambda: np.eye(3))
    """Local axes to the fixture's frame (a capsule runs along local +z)."""
    half: Float64[np.ndarray, "3"] = field(default_factory=lambda: np.zeros(3))
    """Box and ellipsoid half sizes."""
    radius: float = 0.0
    """Capsule radius."""
    length: float = 0.0
    """Capsule length."""
    triangles: Float64[np.ndarray, "t 3 3"] = field(default_factory=lambda: np.zeros((0, 3, 3)))
    """Mesh triangles."""
    instance: int | None = None
    """Its instance in a batch of several."""

    def hit(self, origin: Float64[np.ndarray, "3"], d: Float64[np.ndarray, "n 3"]) -> Bool[np.ndarray, " n"]:
        """Analytic hits of rays from ``origin`` along ``d``, t > 0."""
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.kind == "box":
                o: Float64[np.ndarray, "3"] = (origin - self.centre) @ self.rotation
                dl: Float64[np.ndarray, "n 3"] = d @ self.rotation
                t1: Float64[np.ndarray, "n 3"] = (-self.half - o) / dl
                t2: Float64[np.ndarray, "n 3"] = (self.half - o) / dl
                tmin: Float64[np.ndarray, " n"] = np.nan_to_num(np.minimum(t1, t2), nan=-np.inf).max(axis=1)
                tmax: Float64[np.ndarray, " n"] = np.nan_to_num(np.maximum(t1, t2), nan=np.inf).min(axis=1)
                return tmax >= np.maximum(tmin, 0.0)
            if self.kind == "ellipsoid":
                o = ((origin - self.centre) @ self.rotation) / self.half
                dl = (d @ self.rotation) / self.half
                qa: Float64[np.ndarray, " n"] = (dl * dl).sum(axis=1)
                qb: Float64[np.ndarray, " n"] = 2.0 * (dl @ o)
                disc: Float64[np.ndarray, " n"] = qb * qb - 4 * qa * (float(o @ o) - 1.0)
                return (disc >= 0) & ((-qb + np.sqrt(np.maximum(disc, 0.0))) > 0)
            if self.kind == "capsule":
                # Closest approach of the ray (t >= 0) and the axis segment (0 <= s <= 1): the two segment ends, the
                # ray start, and the interior of both (Cramer on the two zero derivatives).
                e: Float64[np.ndarray, "3"] = self.rotation @ np.array([0.0, 0.0, self.length])
                w: Float64[np.ndarray, "3"] = origin - self.centre
                dd: Float64[np.ndarray, " n"] = (d * d).sum(axis=1)
                de: Float64[np.ndarray, " n"] = d @ e
                dw: Float64[np.ndarray, " n"] = d @ w
                ee: float = float(e @ e)
                ew: float = float(e @ w)
                candidates: list[tuple[Float64[np.ndarray, " n"], Float64[np.ndarray, " n"]]] = [
                    (np.maximum(0.0, (s_end * de - dw) / dd), np.full(len(d), s_end)) for s_end in (0.0, 1.0)
                ]
                candidates.append((np.zeros(len(d)), np.full(len(d), min(max(ew / ee, 0.0), 1.0))))
                den: Float64[np.ndarray, " n"] = dd * ee - de * de
                t_in: Float64[np.ndarray, " n"] = (de * ew - ee * dw) / den
                s_in: Float64[np.ndarray, " n"] = (dd * ew - de * dw) / den
                ok: Bool[np.ndarray, " n"] = (den > 1e-15) & (t_in >= 0) & (s_in >= 0) & (s_in <= 1)
                candidates.append((np.where(ok, t_in, 0.0), np.where(ok, s_in, 0.0)))
                best: Float64[np.ndarray, " n"] = np.full(len(d), np.inf)
                for t, s in candidates:
                    best = np.minimum(best, np.linalg.norm(w[None, :] + t[:, None] * d - s[:, None] * e[None, :], axis=1))
                return best <= self.radius
            hit: Bool[np.ndarray, " n"] = np.zeros(len(d), dtype=bool)
            for v0, v1, v2 in self.triangles:  # Moeller-Trumbore
                e1: Float64[np.ndarray, "3"] = v1 - v0
                e2: Float64[np.ndarray, "3"] = v2 - v0
                pvec: Float64[np.ndarray, "n 3"] = np.cross(d, e2)
                det: Float64[np.ndarray, " n"] = pvec @ e1
                tvec: Float64[np.ndarray, "3"] = origin - v0
                qvec: Float64[np.ndarray, "3"] = np.cross(tvec, e1)
                u: Float64[np.ndarray, " n"] = (pvec @ tvec) / det
                v: Float64[np.ndarray, " n"] = (d @ qvec) / det
                hit |= (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (float(e2 @ qvec) / det > 0)
            return hit

    def surface(self) -> Float64[np.ndarray, "n 3"]:
        """Points on the surface, to bound the shape's image."""
        if self.kind == "box":
            g: Float64[np.ndarray, " g"] = np.linspace(-1.0, 1.0, 41)
            a, b = np.meshgrid(g, g)
            faces: list[Float64[np.ndarray, "k 3"]] = []
            for axis in range(3):
                for sign in (-1.0, 1.0):
                    face: Float64[np.ndarray, "k 3"] = np.zeros((a.size, 3))
                    face[:, axis] = sign
                    face[:, (axis + 1) % 3], face[:, (axis + 2) % 3] = a.ravel(), b.ravel()
                    faces.append(face)
            return (np.concatenate(faces) * self.half) @ self.rotation.T + self.centre
        if self.kind == "ellipsoid":
            golden: float = math.pi * (3.0 - math.sqrt(5.0))
            i: Int64[np.ndarray, " k"] = np.arange(6000)
            zs: Float64[np.ndarray, " k"] = 1.0 - 2.0 * (i + 0.5) / 6000
            unit: Float64[np.ndarray, "k 3"] = np.stack(
                [np.sqrt(1 - zs * zs) * np.cos(golden * i), np.sqrt(1 - zs * zs) * np.sin(golden * i), zs], axis=1
            )
            return (unit * self.half) @ self.rotation.T + self.centre
        if self.kind == "capsule":
            ss, aa = np.meshgrid(np.linspace(-0.2, 1.2, 141) * self.length, np.linspace(0, 2 * math.pi, 72))
            ring: Float64[np.ndarray, "k 3"] = np.stack([self.radius * np.cos(aa.ravel()), self.radius * np.sin(aa.ravel()), ss.ravel()], axis=1)
            return ring @ self.rotation.T + self.centre
        bary: list[tuple[float, float]] = [(i / 80, j / 80) for i in range(81) for j in range(81 - i)]
        return np.concatenate([np.array([v0 + a * (v1 - v0) + b * (v2 - v0) for a, b in bary]) for v0, v1, v2 in self.triangles])


# ---------------------------------------------------------------------------------------------------------- the screen


@dataclass(frozen=True, slots=True)
class ScreenMap:
    """Continuous window coordinate = s * Rerun image coordinate + o, per axis (see the module's pixel convention)."""

    sx: float
    """Window pixels per image pixel along x."""
    ox: float
    """Window x of image u = 0."""
    sy: float
    """Window pixels per image pixel along y."""
    oy: float
    """Window y of image v = 0."""
    residual_px: float
    """The largest control-point residual, window pixels."""

    def to_screen(self, uv: Float64[np.ndarray, "n 2"]) -> Float64[np.ndarray, "n 2"]:
        """Image coordinates to window coordinates."""
        return np.stack([self.sx * uv[:, 0] + self.ox, self.sy * uv[:, 1] + self.oy], axis=1)

    def to_image(self, xy: Float64[np.ndarray, "n 2"]) -> Float64[np.ndarray, "n 2"]:
        """Window coordinates to image coordinates."""
        return np.stack([(xy[:, 0] - self.ox) / self.sx, (xy[:, 1] - self.oy) / self.sy], axis=1)


def pixel_centres(mask: Bool[np.ndarray, "h w"]) -> Float64[np.ndarray, "n 2"]:
    """The window coordinates (x, y) of the centres of ``mask``'s pixels: index + 0.5."""
    ys, xs = np.nonzero(mask)
    return np.stack([xs, ys], axis=1).astype(np.float64) + 0.5


def control_dots(shot: UInt8[np.ndarray, "h w 3"], x_range: tuple[int, int] | None = None) -> Float64[np.ndarray, "n 2"]:
    """Centres of the round white control dots (14 px; drawn shaded, so every grey pixel above 100 counts) inside
    ``x_range`` (default: the whole window), below the top panel and above the time panel."""
    q: Int64[np.ndarray, "h w 3"] = shot.astype(np.int64)
    white: Bool[np.ndarray, "h w"] = (q.min(axis=2) >= 100) & (q.max(axis=2) - q.min(axis=2) <= 12)
    white[: CHROME_ROWS[0]] = False
    white[-CHROME_ROWS[1] :] = False
    x0, x1 = x_range or (0, shot.shape[1])
    white[:, :x0] = False
    white[:, x1:] = False
    pts: Float64[np.ndarray, "n 2"] = pixel_centres(white)
    dots: list[Float64[np.ndarray, "2"]] = []
    while len(pts):
        near: Bool[np.ndarray, " n"] = np.linalg.norm(pts - pts[0], axis=1) < 25
        extent: Float64[np.ndarray, "2"] = np.ptp(pts[near], axis=0)
        if 60 <= near.sum() <= 600 and (extent >= 8).all() and (extent <= 20).all():
            dots.append(pts[near].mean(axis=0))
        pts = pts[~near]
    return np.array(dots).reshape(-1, 2)


def calibrate(
    shot: UInt8[np.ndarray, "h w 3"],
    dots: Float64[np.ndarray, "n 2"],
    control_uv: Float64[np.ndarray, "5 2"],
    size: tuple[int, int],
    name: str,
    x_range: tuple[int, int] | None = None,
) -> ScreenMap:
    """Fit the screen map on the control dots. The first guess comes from the five dots' extent (the four corner dots
    span ``ptp(control_uv)``); with fewer dots found (a stock build may draw over one) the view, rows 65 to h - 45 over
    ``x_range``, fits the image, centred. Any 3 matched dots that span both axes are enough."""
    assert len(dots) >= 3, f"{name}: {len(dots)} control dots found"
    if len(dots) == 5:
        s0: float = max(np.ptp(dots[:, 0]) / np.ptp(control_uv[:, 0]), np.ptp(dots[:, 1]) / np.ptp(control_uv[:, 1]))
        guess: Float64[np.ndarray, "5 2"] = (control_uv - control_uv.mean(axis=0)) * s0 + dots.mean(axis=0)
    else:
        x0, x1 = x_range or (0, shot.shape[1])
        top: float = 65.0
        bottom: float = shot.shape[0] - 45.0
        s0 = min((x1 - x0) / size[0], (bottom - top) / size[1])
        guess = control_uv * s0 + [x0 + (x1 - x0 - size[0] * s0) / 2.0, top + (bottom - top - size[1] * s0) / 2.0]
    matched: list[int] = []
    pairs: list[Float64[np.ndarray, "2"]] = []
    for i, g in enumerate(guess):
        d: Float64[np.ndarray, " n"] = np.linalg.norm(dots - g, axis=1)
        if d.min() < 40.0:
            matched.append(i)
            pairs.append(dots[int(np.argmin(d))])
    assert len(matched) >= 3, f"{name}: matched {len(matched)} of 5 control dots"
    want: Float64[np.ndarray, "m 2"] = control_uv[matched]
    found: Float64[np.ndarray, "m 2"] = np.array(pairs)
    assert np.ptp(want[:, 0]) > 0 and np.ptp(want[:, 1]) > 0, f"{name}: the matched control dots do not span both axes"
    sx, ox = (float(c) for c in np.polyfit(want[:, 0], found[:, 0], 1))
    sy, oy = (float(c) for c in np.polyfit(want[:, 1], found[:, 1], 1))
    residual: float = float(np.hypot(found[:, 0] - (sx * want[:, 0] + ox), found[:, 1] - (sy * want[:, 1] + oy)).max())
    return ScreenMap(sx, ox, sy, oy, residual)


def colour_mask(
    shot: UInt8[np.ndarray, "h w 3"], colour: Colour, tolerance: int = 25, chrome_rows: tuple[int, int] = CHROME_ROWS
) -> Bool[np.ndarray, "h w"]:
    """Pixels of one point colour, shaded (the colour scaled down): compared after scaling the brightest channel to 255.
    ``chrome_rows`` (top, bottom) are left out."""
    q: Float64[np.ndarray, "h w 3"] = shot.astype(np.float64)
    top: Float64[np.ndarray, "h w 1"] = q.max(axis=2, keepdims=True)
    scaled: Float64[np.ndarray, "h w 3"] = q * 255.0 / np.maximum(top, 1.0)
    mask: Bool[np.ndarray, "h w"] = (top[..., 0] >= 100) & (np.abs(scaled - np.array(colour)).max(axis=2) <= tolerance)
    mask[: chrome_rows[0]] = False
    mask[mask.shape[0] - chrome_rows[1] :] = False
    return mask


def hue_mask(shot: UInt8[np.ndarray, "h w 3"], name: FlatColour) -> Bool[np.ndarray, "h w"]:
    """Pixels of one flat colour, shaded or anti-aliased against the dark grey image (hue kept, value lowered); the
    window's chrome rows are left out."""
    p: Float64[np.ndarray, "h w 3"] = shot.astype(np.float64) / 255.0
    mx: Float64[np.ndarray, "h w"] = p.max(axis=2)
    delta: Float64[np.ndarray, "h w"] = mx - p.min(axis=2)
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        hue: Float64[np.ndarray, "h w"] = np.where(
            mx == r, (60.0 * (g - b) / delta) % 360.0, np.where(mx == g, 60.0 * (b - r) / delta + 120.0, 60.0 * (r - g) / delta + 240.0)
        )
        sat: Float64[np.ndarray, "h w"] = np.where(mx > 0, delta / mx, 0.0)
    mask: Bool[np.ndarray, "h w"] = (np.abs((hue - HUES[name] + 180.0) % 360.0 - 180.0) <= 18.0) & (sat >= 0.5) & (mx >= 0.25)
    mask[: CHROME_ROWS[0]] = False
    mask[-CHROME_ROWS[1] :] = False
    return mask


def image_pixels(mask: Bool[np.ndarray, "h w"], screen: ScreenMap, size: tuple[int, int]) -> Float64[np.ndarray, "n 2"]:
    """Drawn pixels (their centres) as image coordinates, inside the image only."""
    uv: Float64[np.ndarray, "n 2"] = screen.to_image(pixel_centres(mask))
    return uv[inside(uv, size, 0.0)]


def sample_segment(
    lens: Lens, a: Float64[np.ndarray, "3"], b: Float64[np.ndarray, "3"], margin: float, upto: float = 1.0
) -> Float64[np.ndarray, "n 2"]:
    """The segment's image through the lens oracle, densely sampled, thinned to about 0.25 px spacing, inside the image."""
    t: Float64[np.ndarray, " k"] = np.linspace(0.0, upto, 40001)
    projected: tuple[Float64[np.ndarray, "k 2"], Bool[np.ndarray, " k"]] = lens.project(a[None] + t[:, None] * (b - a)[None])
    uv: Float64[np.ndarray, "m 2"] = projected[0][projected[1] & inside(projected[0], lens.size, margin)]
    if len(uv) == 0:
        return uv
    out: list[Float64[np.ndarray, "2"]] = [uv[0]]
    for q in uv[1:]:
        if np.linalg.norm(q - out[-1]) >= 0.25:
            out.append(q)
    return np.array(out)


def curve_errors(drawn: Float64[np.ndarray, "n 2"], curve: Float64[np.ndarray, "m 2"], size: tuple[int, int]) -> tuple[float, float]:
    """(max distance from a curve sample at least 3 px inside the image to the nearest drawn pixel, max distance from a
    drawn pixel to the curve; the curve runs past the image edge, so a line drawn to the edge is not penalised)."""
    inner: Float64[np.ndarray, "k 2"] = curve[inside(curve, size, 3.0)] if len(curve) else curve
    to_drawn: float = float(nearest(inner, drawn).max()) if len(inner) else 0.0
    to_curve: float = float(nearest(drawn, curve).max()) if len(drawn) and len(curve) else (0.0 if not len(drawn) else math.inf)
    return to_drawn, to_curve


# ---------------------------------------------------------------------------------------------------------- references


@dataclass(frozen=True, slots=True)
class Reference:
    """A solid's inverse-ray coverage on the image pixel grid (4 x 4 subsamples per pixel) inside a box."""

    u0: int
    """The box's first image column."""
    v0: int
    """The box's first image row."""
    coverage: Float64[np.ndarray, "h w"]
    """The hit fraction of each pixel's subsamples."""

    @property
    def mask(self) -> Bool[np.ndarray, "h w"]:
        """Pixels the shape covers (at least half)."""
        return self.coverage >= 0.5

    def centres(self, covered: bool) -> Float64[np.ndarray, "n 2"]:
        """Image coordinates of the centres of the covered (or uncovered) pixels in the box."""
        vs, us = np.nonzero(self.mask == covered)
        return np.stack([us + self.u0, vs + self.v0], axis=1).astype(np.float64) + 0.5


def reference(lens: Lens, solids: list[Solid]) -> Reference | None:
    """The union of ``solids``' inverse-ray coverage; ``None`` when no part is near the image."""
    projected: tuple[Float64[np.ndarray, "n 2"], Bool[np.ndarray, " n"]] = lens.project(np.concatenate([s.surface() for s in solids]))
    uv: Float64[np.ndarray, "m 2"] = projected[0][projected[1] & inside(projected[0], lens.size, -50.0)]
    if len(uv) == 0:
        return None
    w, h = lens.size
    u0: int = max(math.floor(uv[:, 0].min()) - 4, 0)
    v0: int = max(math.floor(uv[:, 1].min()) - 4, 0)
    u1: int = min(math.ceil(uv[:, 0].max()) + 4, w)
    v1: int = min(math.ceil(uv[:, 1].max()) + 4, h)
    if u1 <= u0 or v1 <= v0:
        return None
    sub: Float64[np.ndarray, "4"] = (np.arange(4) + 0.5) / 4.0
    us: Float64[np.ndarray, " k"] = (np.arange(u0, u1)[:, None] + sub[None, :]).ravel()
    vs: Float64[np.ndarray, " l"] = (np.arange(v0, v1)[:, None] + sub[None, :]).ravel()
    uu, vv = np.meshgrid(us, vs)
    rays: tuple[Float64[np.ndarray, "n 3"], Bool[np.ndarray, " n"]] = lens.unproject(np.stack([uu.ravel(), vv.ravel()], axis=1))
    hit: Bool[np.ndarray, " n"] = np.zeros(len(rays[0]), dtype=bool)
    for s in solids:
        hit |= s.hit(lens.origin, rays[0])
    hit &= rays[1]
    return Reference(u0, v0, hit.reshape(v1 - v0, 4, u1 - u0, 4).mean(axis=(1, 3)))


@dataclass(frozen=True, slots=True)
class Silhouette:
    """A drawn silhouette against its reference, image pixels. A mismatched pixel's error is its distance to the nearest
    pixel on the other side of the reference edge, less half a pixel."""

    reference_px: int
    """Pixels the reference covers, inside the image."""
    drawn_px: int
    """Pixels drawn in the reference box, inside the image."""
    max_error_px: float
    """The largest mismatch error."""
    spill_max_px: float
    """The largest error of a pixel drawn outside the reference."""
    gap_max_px: float
    """The largest error of a reference pixel left undrawn."""
    mismatched_px: int
    """Pixels drawn but not covered, or covered but not drawn."""
    drawn_outside_box_px: int
    """Pixels of the colour drawn anywhere outside the reference box."""


def silhouette(shot: UInt8[np.ndarray, "h w 3"], screen: ScreenMap, lens: Lens, ref: Reference, colour: FlatColour) -> Silhouette:
    """The drawn silhouette (``colour``'s hue) against ``ref`` on the image pixel grid inside the reference box."""
    mask: Bool[np.ndarray, "h w"] = ref.mask
    h, w = mask.shape
    vs, us = np.mgrid[0:h, 0:w]
    centres: Float64[np.ndarray, "n 2"] = np.stack([us.ravel() + ref.u0, vs.ravel() + ref.v0], axis=1).astype(np.float64) + 0.5
    xy: Int64[np.ndarray, "n 2"] = np.floor(screen.to_screen(centres)).astype(np.int64)
    sh, sw = shot.shape[:2]
    on_window: Bool[np.ndarray, " n"] = (xy[:, 0] >= 0) & (xy[:, 0] < sw) & (xy[:, 1] >= 0) & (xy[:, 1] < sh)
    drawn_screen: Bool[np.ndarray, "sh sw"] = hue_mask(shot, colour)
    drawn_flat: Bool[np.ndarray, " n"] = np.zeros(len(centres), dtype=bool)
    drawn_flat[on_window] = drawn_screen[xy[on_window, 1], xy[on_window, 0]]
    drawn: Bool[np.ndarray, "h w"] = drawn_flat.reshape(h, w)
    in_image: Bool[np.ndarray, "h w"] = inside(centres, lens.size, 0.5).reshape(h, w)
    spill: Float64[np.ndarray, "s 2"] = centres[(drawn & ~mask & in_image).ravel()]
    gap: Float64[np.ndarray, "g 2"] = centres[(~drawn & mask & in_image).ravel()]
    spill_err: Float64[np.ndarray, " s"] = nearest(spill, centres[mask.ravel()]) - 0.5 if len(spill) else np.zeros(0)
    gap_err: Float64[np.ndarray, " g"] = nearest(gap, centres[~mask.ravel()]) - 0.5 if len(gap) else np.zeros(0)
    errors: Float64[np.ndarray, " e"] = np.concatenate([spill_err, gap_err])
    return Silhouette(
        reference_px=int((mask & in_image).sum()),
        drawn_px=int((drawn & in_image).sum()),
        max_error_px=round(float(errors.max()), 3) if len(errors) else 0.0,
        spill_max_px=round(float(spill_err.max()), 3) if len(spill_err) else 0.0,
        gap_max_px=round(float(gap_err.max()), 3) if len(gap_err) else 0.0,
        mismatched_px=len(errors),
        drawn_outside_box_px=int(drawn_screen.sum()) - int(drawn.sum()),
    )


# ------------------------------------------------------------------------------------------------------------- picking


@dataclass(frozen=True, slots=True)
class Target:
    """A pixel to hover and click, and what the click must select."""

    label: str
    """The target's name in reports and file names."""
    uv: Float64[np.ndarray, "2"]
    """Its Rerun image position."""
    entity: str | None
    """The entity the click must select; ``None``: none of the fixtures."""
    instance: Instance
    """The instance the click must select."""


def deepest_pixel(lens: Lens, ref: Reference | None, margin: float) -> Float64[np.ndarray, "2"] | None:
    """The covered pixel centre farthest from every uncovered one (sampled), at least ``margin`` inside the image."""
    if ref is None or not ref.mask.any():
        return None
    inner: Float64[np.ndarray, "n 2"] = ref.centres(True)
    inner = inner[inside(inner, lens.size, margin)]
    if len(inner) == 0:
        return None
    sample: Float64[np.ndarray, "k 2"] = inner[:: max(1, len(inner) // 3000)]
    return sample[int(np.argmax(nearest(sample, ref.centres(False))))]


def hover_label(entity: str | None, instance: Instance) -> str | None:
    """What the hover popup names over a target: ``entity[i]`` for one instance, the entity for the whole of it."""
    if entity is None:
        return None
    return f"{entity}[{instance}]" if isinstance(instance, int) else entity


@dataclass(slots=True)
class PassResult:
    """One viewer pass: its settled screenshot, screen map, and the hovers and clicks of its targets."""

    shot: UInt8[np.ndarray, "h w 3"]
    """The settled full-window screenshot."""
    screen: ScreenMap
    """The screen map fitted on it."""
    away: UInt8[np.ndarray, "h w 3"] | None = None
    """The window with the pointer away from every fixture."""
    hovers: dict[str, UInt8[np.ndarray, "h w 3"]] = field(default_factory=dict)
    """The window with the pointer on each target, by label."""
    clicks: dict[str, list[tuple[str, int | None]]] = field(default_factory=dict)
    """The (entity, instance) selection after clicking each target, by label."""
