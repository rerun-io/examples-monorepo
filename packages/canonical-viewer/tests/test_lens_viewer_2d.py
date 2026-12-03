"""Stock 3D archetypes in a lens camera's 2D view go through the lens (plan 6B, synthetic goldens).

Each lens is one camera at the world origin (its 3D frame is the world frame), logged as a stock ``Pinhole`` plus the
simplecv lens components, with a dark grey image (value 25) under it and five white ``Points2D`` control dots. Every
pass is one 2D view whose origin is the pinhole entity (``/world/cam``), bounds = the full image, and whose 3D content
is drawn by the stock visualizers only (explicit ``rrb.Visualizer`` overrides). One viewer per lens; each pass opens its
own small recording in it and takes one full-window screenshot. The control dots fit ``screen = s * image + o`` per axis
(2D content is never warped), so every drawn pixel can be read back in Rerun image coordinates.

Lenses (``LENSES``): KB4 195 degrees (TartanAir fisheye numbers), Fisheye62 (UmeTrack cam_02 numbers), double sphere
about 205 degrees, Mei V3 about 196 degrees, Brown-Conrady with all 14 terms, and KB4 with anisotropic K and
``camera_xyz = RUB`` (case 11).

The oracle is written here in f64 (the ``Lens::project`` equivalent of ``lens-viewer/src/contract.rs``, +0.5 to Rerun
pixels). Solids are compared with an inverse-ray reference: each image pixel (4 x 4 subsamples) is unprojected through the
oracle (Newton on the forward map) and the ray is hit-tested against the analytic shape.

Set ``LENS_2D_EVIDENCE=<dir>`` to keep the scenes, screenshots and a JSON of every measurement under
``<dir>/<binary name>/``.
"""

import contextlib
import io
import json
import math
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Bool, Float64, UInt8
from PIL import Image

from canonical_viewer.pixels import ViewerUi, capture, spawn_viewer

pytestmark = pytest.mark.golden

MODEL = "simplecv.components.DistortionModel"
COEFFICIENTS = "simplecv.components.DistortionCoefficients"
CAMERA = "/world/cam"
IMAGE = f"{CAMERA}/image"
CONTROL = f"{CAMERA}/control"
IMAGE_GREY = 25
CONTROL_FRACTIONS = [(0.06, 0.06), (0.94, 0.06), (0.94, 0.94), (0.06, 0.94), (0.5, 0.04)]
RGB: dict[str, tuple[int, int, int]] = {
    "red": (255, 0, 0),
    "orange": (255, 128, 0),
    "yellow": (255, 255, 0),
    "green": (0, 255, 0),
    "cyan": (0, 255, 255),
    "blue": (0, 0, 255),
    "magenta": (255, 0, 255),
}
HUES: dict[str, float] = {"red": 0.0, "orange": 30.0, "yellow": 60.0, "green": 120.0, "cyan": 180.0, "blue": 240.0, "magenta": 300.0}


# ---------------------------------------------------------------------------------------------------------------- maths


def direction(theta_deg: float, phi_deg: float) -> Float64[np.ndarray, "3"]:
    """A unit ray in the camera's RDF frame, ``theta`` off the optical axis, ``phi`` around it (0 = +x, 90 = +y down)."""
    t, p = math.radians(theta_deg), math.radians(phi_deg)
    return np.array([math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)])


def axis_angle(axis: tuple[float, float, float], degrees: float) -> Float64[np.ndarray, "3 3"]:
    a = np.array(axis, dtype=np.float64) / np.linalg.norm(axis)
    t = math.radians(degrees)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * (k @ k)


def angular_peak(k: list[float], limit: float) -> float:
    """End of the increasing branch of ``theta (1 + k1 theta^2 + ...)`` (kornia-staging ``angular::peak``), at most
    ``limit``."""
    t: Float64[np.ndarray, " n"] = np.linspace(0.0, limit, 400001)[1:]
    slope = 1.0 + sum((2 * i + 3) * ki * t ** (2 * i + 2) for i, ki in enumerate(k))
    bad = np.nonzero(slope < 0.0)[0]
    return float(t[bad[0]]) if len(bad) else limit


def brown_fold(k: tuple[float, ...]) -> float | None:
    """Where Brown's radial map stops increasing or its denominator reaches zero (contract ``brown_radial_fold``), as a
    radius in the normalized undistorted plane; ``None`` when it increases everywhere."""
    k1, k2, k3, k4, k5, k6 = k[0], k[1], k[4], k[5], k[6], k[7]
    s: Float64[np.ndarray, " n"] = np.logspace(-6, 10, 800001)
    num = 1 + s * (k1 + s * (k2 + s * k3))
    den = 1 + s * (k4 + s * (k5 + s * k6))
    g = num * den + 2 * s * ((k1 + 2 * k2 * s + 3 * k3 * s * s) * den - num * (k4 + 2 * k5 * s + 3 * k6 * s * s))
    bad = np.nonzero((g <= 0) | (den <= 0))[0]
    return float(math.sqrt(s[bad[0]])) if len(bad) else None


def ray_of(w: Float64[np.ndarray, "n 2"]) -> Float64[np.ndarray, "n 3"]:
    """Angle-axis-style parameter (theta cos phi, theta sin phi) to a unit RDF ray; smooth through the axis."""
    t: Float64[np.ndarray, " n"] = np.hypot(w[:, 0], w[:, 1])
    s = np.sinc(t / math.pi)  # sin(t) / t
    return np.stack([s * w[:, 0], s * w[:, 1], np.cos(t)], axis=1)


@dataclass(frozen=True)
class Lens:
    """One logged camera and its f64 oracle."""

    name: str
    model: str
    coefficients: tuple[float, ...]
    size: tuple[int, int]
    k: tuple[float, float, float, float]
    """fx fy cx cy as logged (calibration convention: pixel centres at integers)."""
    points: tuple[tuple[float, float, float], ...]
    """(theta, phi, range) of the in-field points; one more at 600 m is added."""
    outside: tuple[float, float]
    """(theta, phi) of a point outside the lens's field (or its image)."""
    wide: float
    """The widest angle a solid fixture sits at."""
    camera_xyz: str = "RDF"
    passes: tuple[str, ...] = ("points", "lines", "boxes", "round", "arrows", "mesh", "mesh_behind", "occlusion", "labels3d", "labels2d", "hover_dot")

    @property
    def centre(self) -> Float64[np.ndarray, "2"]:
        return np.array([self.k[2] + 0.5, self.k[3] + 0.5])

    @property
    def kb4(self) -> bool:
        padded = (list(self.coefficients) + [0.0] * 8)[:8]
        return self.model == "kannala_brandt" and not any(padded[4:])

    @property
    def theta_max(self) -> float:
        padded = (list(self.coefficients) + [0.0] * 8)[:8]
        if self.kb4:
            return angular_peak(padded[:4], math.pi)
        return angular_peak(padded[:6], math.pi / 2)

    def to_logged(self, p: Float64[np.ndarray, "n 3"]) -> Float64[np.ndarray, "n 3"]:
        """Camera RDF to the frame the fixtures are logged in (the camera entity's own 3D frame)."""
        return p * np.array([1.0, -1.0, -1.0]) if self.camera_xyz == "RUB" else p

    def project(self, p: Float64[np.ndarray, "n 3"]) -> tuple[Float64[np.ndarray, "n 2"], Bool[np.ndarray, " n"]]:
        """``Lens::project`` in f64: camera RDF points to Rerun image positions, and whether each is in the domain."""
        fx, fy, cx, cy = self.k
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        c = list(self.coefficients)
        with np.errstate(all="ignore"):
            if self.model == "kannala_brandt" and self.kb4:
                k1, k2, k3, k4 = (c + [0.0] * 4)[:4]
                r = np.hypot(x, y)
                th = np.arctan2(r, z)
                t2 = th * th
                rt = ((((k4 * t2 + k3) * t2 + k2) * t2 + k1) * t2 + 1.0) * th
                s = np.where(r > 0, rt / np.where(r > 0, r, 1.0), 1.0 / np.where(z != 0, z, 1.0))
                mx, my = x * s, y * s
                valid = (th <= self.theta_max) & ~((r == 0) & (z <= 0))
            elif self.model == "kannala_brandt":
                k = (c + [0.0] * 8)[:8]
                px, py = k[6], k[7]
                a, b = x / z, y / z
                n = np.hypot(a, b)
                th = np.arctan(n)
                poly = 1.0 + sum(ki * th ** (2 * (i + 1)) for i, ki in enumerate(k[:6]))
                scale = np.where(n > 0, th / np.where(n > 0, n, 1.0), 1.0)
                qa, qb = poly * scale * a, poly * scale * b
                rr2 = qa * qa + qb * qb
                temp = 2 * (qa * px + qb * py)
                mx, my = qa + (temp * qa + rr2 * px), qb + (temp * qb + rr2 * py)
                valid = (z > 0) & (th < self.theta_max)
            elif self.model == "brown_conrady":
                k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tx, ty = (c + [0.0] * 14)[:14]
                a, b = x / z, y / z
                r = a * a + b * b
                radial = (1 + r * (k1 + r * (k2 + r * k3))) / (1 + r * (k4 + r * (k5 + r * k6)))
                q0 = a * radial + 2 * p1 * a * b + p2 * (r + 2 * a * a) + (s1 * r + s2 * r * r)
                q1 = b * radial + 2 * p2 * a * b + p1 * (r + 2 * b * b) + (s3 * r + s4 * r * r)
                sx, cxt = math.sin(tx), math.cos(tx)
                sy, cyt = math.sin(ty), math.cos(ty)
                aa = cyt * q1 - sy * sx * q0
                d = sy * q0 - cyt * sx * q1 + cyt * cxt
                mx, my = cxt * q0 / d, aa / d
                fold = brown_fold(tuple((c + [0.0] * 14)[:14]))
                valid = z >= 1.4901161193847656e-08
                if fold is not None:
                    valid &= r <= fold * fold
            elif self.model == "double_sphere":
                xi, alpha = c
                d1 = np.sqrt(x * x + y * y + z * z)
                kk = xi * d1 + z
                d2 = np.sqrt(x * x + y * y + kk * kk)
                n = alpha * d2 + (1 - alpha) * kk
                mx, my = x / n, y / n
                w1 = (1 - alpha) / alpha if alpha > 0.5 else alpha / (1 - alpha)
                w2 = (w1 + xi) / math.sqrt(2 * w1 * xi + xi * xi + 1)
                valid = (d1 > 0) & (z > -w2 * d1)
            elif self.model == "mei_v3":
                xi, half_field, k1, k2, k3, p1, p2 = c
                norm = np.sqrt(x * x + y * y + z * z)
                den = z + xi * norm
                ax, ay = x / den, y / den
                r2 = ax * ax + ay * ay
                gain = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
                mx = ax * gain + 2 * p1 * ax * ay + p2 * (r2 + 2 * ax * ax)
                my = ay * gain + p1 * (r2 + 2 * ay * ay) + 2 * p2 * ax * ay
                valid = (norm > 0) & (z >= norm * math.cos(half_field))
            else:
                raise AssertionError(self.model)
            uv = np.stack([fx * mx + cx, fy * my + cy], axis=1) + 0.5
        return uv, valid & np.isfinite(uv).all(axis=1)

    def pinhole(self, p: Float64[np.ndarray, "n 3"]) -> tuple[Float64[np.ndarray, "n 2"], Bool[np.ndarray, " n"]]:
        """Where stock Rerun draws a point: the plain pinhole of the same K."""
        fx, fy, cx, cy = self.k
        with np.errstate(all="ignore"):
            uv = np.stack([fx * p[:, 0] / p[:, 2] + cx, fy * p[:, 1] / p[:, 2] + cy], axis=1) + 0.5
        return uv, p[:, 2] > 0

    def unproject(self, uv: Float64[np.ndarray, "n 2"]) -> tuple[Float64[np.ndarray, "n 3"], Bool[np.ndarray, " n"]]:
        """Unit rays through Rerun image positions: Newton on the forward map from a radial first guess; ``False`` where
        it does not converge or the ray is outside the domain."""
        fx, fy, cx, cy = self.k
        mx: Float64[np.ndarray, " n"] = (uv[:, 0] - 0.5 - cx) / fx
        my: Float64[np.ndarray, " n"] = (uv[:, 1] - 0.5 - cy) / fy
        th_tab = np.linspace(0.0, math.pi, 6001)
        tab_uv, tab_ok = self.project(np.stack([np.sin(th_tab), np.zeros_like(th_tab), np.cos(th_tab)], axis=1))
        radius = (tab_uv[:, 0] - 0.5 - cx) / fx
        stop = len(th_tab)
        for i in range(1, len(th_tab)):
            if not tab_ok[i] or radius[i] <= radius[i - 1]:
                stop = i
                break
        th0 = np.interp(np.hypot(mx, my), radius[:stop], th_tab[:stop])
        phi = np.arctan2(my, mx)
        w = np.stack([th0 * np.cos(phi), th0 * np.sin(phi)], axis=1)
        h = 1e-7
        for _ in range(12):
            f0, _ = self.project(ray_of(w))
            fu, _ = self.project(ray_of(w + [h, 0.0]))
            fv, _ = self.project(ray_of(w + [0.0, h]))
            j = np.stack([(fu - f0) / h, (fv - f0) / h], axis=2)  # n x 2 (uv) x 2 (w)
            res = f0 - uv
            det = j[:, 0, 0] * j[:, 1, 1] - j[:, 0, 1] * j[:, 1, 0]
            with np.errstate(all="ignore"):
                dw0 = (j[:, 1, 1] * res[:, 0] - j[:, 0, 1] * res[:, 1]) / det
                dw1 = (-j[:, 1, 0] * res[:, 0] + j[:, 0, 0] * res[:, 1]) / det
            step = np.stack([dw0, dw1], axis=1)
            w = np.where(np.isfinite(step), w - np.clip(step, -0.2, 0.2), w)
        rays = ray_of(w)
        back, valid = self.project(rays)
        return rays, valid & (np.linalg.norm(back - uv, axis=1) < 1e-3)

    def inside(self, uv: Float64[np.ndarray, "n 2"], margin: float) -> Bool[np.ndarray, " n"]:
        w, h = self.size
        return (uv[:, 0] >= margin) & (uv[:, 0] <= w - margin) & (uv[:, 1] >= margin) & (uv[:, 1] <= h - margin)


KB4_F = 1000.0 / math.radians(195.0)
LENSES: dict[str, Lens] = {
    lens.name: lens
    for lens in [
        Lens(
            "kb4-195",
            "kannala_brandt",
            (0.0,) * 8,
            (1000, 1000),
            (KB4_F, KB4_F, 499.5, 499.5),
            points=((0, 0, 3), (25, 30, 3), (45, 120, 3), (70, 200, 3), (89, 300, 1), (91, 60, 1), (95, 160, 3)),
            outside=(110.0, 0.0),
            wide=69.0,
        ),
        Lens(
            "fisheye62",
            "kannala_brandt",
            (-0.0166551, 0.0859638, -0.0620953, 0.0152333, -0.00315647, 0.000653011, 0.00192903, -0.000241623),
            (636, 480),
            (238.429, 237.849, 317.186, 240.955),
            points=((0, 0, 2), (20, 30, 2), (35, 100, 2), (45, 200, 2), (55, 330, 2), (65, 0, 2), (65, 180, 2)),
            outside=(95.0, 0.0),
            wide=60.0,
        ),
        Lens(
            "double-sphere-205",
            "double_sphere",
            (-0.5, 0.6),
            (800, 800),
            (167.73, 167.73, 399.5, 399.5),
            points=((0, 0, 3), (25, 30, 3), (45, 120, 3), (70, 200, 3), (89, 300, 1), (91, 60, 1), (95, 160, 3)),
            outside=(110.0, 0.0),
            wide=69.0,
        ),
        Lens(
            "mei-196",
            "mei_v3",
            (0.9, math.radians(98.0), -0.02, 0.005, 0.0, 1e-4, -2e-4),
            (800, 800),
            (278.43, 278.43, 399.5, 399.5),
            points=((0, 0, 3), (25, 30, 3), (45, 120, 3), (70, 200, 3), (89, 300, 1), (91, 60, 1), (95, 160, 3)),
            outside=(100.0, 0.0),
            wide=69.0,
        ),
        Lens(
            "brown14",
            "brown_conrady",
            (-0.12, 0.03, 4e-4, -3e-4, -0.002, 0.05, 0.004, 0.0002, 1e-4, -5e-5, -1e-4, 6e-5, 0.002, -0.0015),
            (1280, 960),
            (420.0, 415.0, 645.2, 470.8),
            points=((0, 0, 3), (15, 30, 3), (30, 100, 3), (40, 200, 3), (50, 330, 3), (55, 0, 3), (55, 180, 3)),
            outside=(75.0, 0.0),
            wide=45.0,
        ),
        Lens(
            "kb4-aniso-rub",
            "kannala_brandt",
            (0.0,) * 4,
            (800, 600),
            (200.0, 160.0, 399.5, 299.5),
            points=((0, 0, 3), (25, 30, 3), (45, 120, 3), (70, 200, 3), (95, 0, 3), (95, 90, 3)),
            outside=(130.0, 0.0),
            wide=69.0,
            camera_xyz="RUB",
            passes=("points",),
        ),
    ]
}


# ------------------------------------------------------------------------------------------------------------- fixtures


@dataclass(frozen=True)
class Solid:
    """A solid fixture in the camera's RDF frame, with what is needed to cast rays at it."""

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

    def hit(self, d: Float64[np.ndarray, "n 3"]) -> Bool[np.ndarray, " n"]:
        """Analytic hits of rays from the camera centre (the origin) along ``d``, t > 0."""
        origin: Float64[np.ndarray, "3"] = np.zeros(3)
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
                e = self.rotation @ np.array([0.0, 0.0, self.length])
                w = origin - self.centre
                dd, ee, de = (d * d).sum(axis=1), float(e @ e), d @ e
                dw, ew = d @ w, float(e @ w)
                candidates: list[tuple[Any, Any]] = []
                for s_fixed in (0.0, 1.0):
                    t = np.maximum(0.0, (s_fixed * de - dw) / dd)
                    candidates.append((t, np.full(len(d), s_fixed)))
                candidates.append((np.zeros(len(d)), np.full(len(d), min(max(ew / ee, 0.0), 1.0))))
                den = dd * ee - de * de
                t_in = (de * ew - ee * dw) / den
                s_in = (dd * ew - de * dw) / den
                ok = (den > 1e-15) & (t_in >= 0) & (s_in >= 0) & (s_in <= 1)
                candidates.append((np.where(ok, t_in, 0.0), np.where(ok, s_in, 0.0)))
                best = np.full(len(d), np.inf)
                for t, s in candidates:
                    gap = w[None, :] + t[:, None] * d - s[:, None] * e[None, :]
                    best = np.minimum(best, np.linalg.norm(gap, axis=1))
                return best <= self.radius
            hit = np.zeros(len(d), dtype=bool)
            for v0, v1, v2 in self.triangles:
                e1, e2 = v1 - v0, v2 - v0
                pvec = np.cross(d, e2)
                det = pvec @ e1
                tvec = origin - v0
                u = (pvec @ tvec) / det
                qvec = np.cross(tvec, e1)
                v = (d @ qvec) / det
                t = float(e2 @ qvec) / det
                hit |= (np.abs(det) > 1e-12) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
            return hit

    def surface(self) -> Float64[np.ndarray, "n 3"]:
        """Points on the surface, to bound the shape's image."""
        g = np.linspace(-1.0, 1.0, 41)
        if self.kind in ("box", "ellipsoid"):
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
            else:
                golden = math.pi * (3.0 - math.sqrt(5.0))
                i = np.arange(6000)
                zs = 1.0 - 2.0 * (i + 0.5) / 6000
                unit = np.stack([np.sqrt(1 - zs * zs) * np.cos(golden * i), np.sqrt(1 - zs * zs) * np.sin(golden * i), zs], axis=1)
            return (unit * self.half) @ self.rotation.T + self.centre
        if self.kind == "capsule":
            s = np.linspace(-0.2, 1.2, 141) * self.length
            a = np.linspace(0, 2 * math.pi, 72)
            ss, aa = np.meshgrid(s, a)
            ring = np.stack([self.radius * np.cos(aa.ravel()), self.radius * np.sin(aa.ravel()), ss.ravel()], axis=1)
            return ring @ self.rotation.T + self.centre
        bary = [(i / 80, j / 80) for i in range(81) for j in range(81 - i)]
        return np.concatenate([np.array([v0 + a * (v1 - v0) + b * (v2 - v0) for a, b in bary]) for v0, v1, v2 in self.triangles])


def point_set(lens: Lens) -> tuple[Float64[np.ndarray, "n 3"], list[str]]:
    """The points pass: the lens's in-field points, one at 600 m (20 degrees), one outside the field (last)."""
    rows = [direction(t, p) * r for t, p, r in lens.points] + [direction(20.0, 250.0) * 600.0, direction(*lens.outside) * 3.0]
    names = [f"{t:g}deg@{p:g}" for t, p, _ in lens.points] + ["600m", "outside"]
    return np.array(rows), names


def hue_colour(i: int, n: int) -> tuple[int, int, int]:
    """A fully saturated colour; neighbours differ by more than 50 in one channel for n <= 28."""
    h: float = 6.0 * i / n
    sector, frac = int(h) % 6, h - int(h)
    up, down = round(255 * frac), round(255 * (1.0 - frac))
    return [(255, up, 0), (down, 255, 0), (0, 255, up), (0, down, 255), (up, 0, 255), (255, 0, down)][sector]


BAR = (np.array([-1.6, 0.5, 1.0]), np.array([1.6, 0.5, 1.0]))
RECEDING = (np.array([0.12, -0.08, 0.1]), np.array([1.5, -1.0, 20.0]))
THROUGH = (np.array([-0.35, -0.3, 2.0]), np.array([-0.35, -0.3, -2.0]))
LINES = [("bar", "green", BAR), ("receding", "orange", RECEDING), ("through", "magenta", THROUGH)]
ARROWS = [
    ("yellow", np.array([-0.5, -0.3, 1.0]), np.array([1.0, 0.0, 0.0])),
    ("cyan", np.array([-0.4, 0.45, 1.2]), np.array([0.9, -0.1, 0.3])),
]
ARROW_RADIUS = -2.5
"""UI points: a 5 px shaft; stock's head is 4 radii long and 2 radii wide on each side (10 px)."""


def box_solids(lens: Lens) -> list[Solid]:
    """Instance 0 at 30 degrees; instance 1 (the one picked) with a face at the lens's wide angle (69 degrees where the
    lens has it), turned 20 degrees; a wire box at 35 degrees."""
    wide = direction(lens.wide, 0.0) * 1.2
    return [
        Solid("/world/box_solid", "box", "green", direction(30.0, 135.0) * 1.5, np.eye(3), np.full(3, 0.12), instance=0),
        Solid("/world/box_solid", "box", "green", wide, axis_angle((0.0, 1.0, 0.0), 20.0), np.full(3, 0.12), instance=1),
        Solid("/world/box_wire", "box", "orange", direction(35.0, 250.0) * 1.5, np.eye(3), np.full(3, 0.15)),
    ]


def round_solids(lens: Lens) -> list[Solid]:
    """An ellipsoid and a long capsule (its axis spans about 74 degrees: its sides must bend)."""
    a, b = np.array([-0.6, 0.35, 0.8]), np.array([0.6, 0.35, 0.8])
    if lens.model == "brown_conrady" or lens.name == "fisheye62":
        a, b = np.array([-0.55, 0.3, 1.0]), np.array([0.55, 0.3, 1.0])
    return [
        Solid(
            "/world/ellipsoid", "ellipsoid", "magenta", direction(30.0, 200.0) * 1.5, axis_angle((0.0, 0.0, 1.0), 30.0), np.array([0.15, 0.1, 0.08])
        ),
        Solid("/world/capsule", "capsule", "cyan", a, axis_angle((0.0, 1.0, 0.0), 90.0), radius=0.05, length=float(np.linalg.norm(b - a))),
    ]


BIG_TRIANGLE = np.array([[[-0.7, -0.6, 1.2], [0.8, -0.4, 2.4], [-0.1, 0.7, 1.0]]])
BEHIND_TRIANGLE = np.array([[[0.55, 0.25, 0.9], [0.9, 0.0, 1.2], [0.7, 0.3, -0.8]]])
OCCLUDER_DIR = (25.0, 45.0)


def occluder() -> Solid:
    """A 0.8 m square at 2 m, square to the ray at 25 degrees."""
    centre = direction(*OCCLUDER_DIR) * 2.0
    n = centre / np.linalg.norm(centre)
    u = np.cross(n, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    c = [centre + 0.4 * (sx * u + sy * v) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    return Solid("/world/occluder", "triangles", "blue", triangles=np.array([[c[0], c[1], c[2]], [c[0], c[2], c[3]]]))


OCCLUSION_POINTS = np.array([direction(*OCCLUDER_DIR) * 1.2, direction(28.0, 40.0) * 3.0])
"""Instance 0 in front of the occluder (green), instance 1 behind it (red)."""
LABEL_TEXT = ["W0", "W1", "W2", "W3"]
"""One label per instance (a single label on a batch is drawn once, at the batch's centre)."""


def label_points(lens: Lens) -> tuple[Float64[np.ndarray, "n 3"], list[tuple[int, int, int]]]:
    """Three labelled points (30 degrees, the wide angle, 95 degrees or the outside point) and the outside one last."""
    far = 95.0 if lens.wide >= 69.0 else lens.wide + 10.0
    p = np.array([direction(30.0, 30.0) * 2.0, direction(lens.wide, 200.0) * 2.0, direction(far, 0.0) * 2.0, direction(*lens.outside) * 2.0])
    return p, [RGB["red"], RGB["green"], RGB["cyan"], RGB["yellow"]]


def hover_theta(lens: Lens) -> float:
    # Far enough off the axis that the lens and pinhole markers (each with its text) cannot overlap (Brown: 205 px).
    return 80.0 if lens.wide >= 69.0 else 60.0


# ----------------------------------------------------------------------------------------------------------- recording


def lens_batches(lens: Lens) -> list[rr.DescribedComponentBatch]:
    values: list[rr.AnyBatchValue] = [
        rr.AnyBatchValue(rr.ComponentDescriptor(MODEL, component_type=MODEL), pa.array([lens.model])),
        rr.AnyBatchValue(
            rr.ComponentDescriptor(COEFFICIENTS, component_type=COEFFICIENTS), pa.array([list(lens.coefficients)], type=pa.list_(pa.float32()))
        ),
    ]
    return [rr.DescribedComponentBatch(value, value.component_descriptor()) for value in values]


def grey_png(size: tuple[int, int]) -> bytes:
    data = io.BytesIO()
    Image.new("L", size, color=IMAGE_GREY).save(data, format="PNG")
    return data.getvalue()


def control_uv(lens: Lens) -> Float64[np.ndarray, "5 2"]:
    w, h = lens.size
    return np.array([[fx * w, fy * h] for fx, fy in CONTROL_FRACTIONS])


def log_pass(rec: rr.RecordingStream, lens: Lens, pass_name: str) -> dict[str, str]:
    """Log one pass's fixtures; return {entity: stock visualizer} for the view's overrides."""
    log = lens.to_logged
    if pass_name == "points":
        p, _ = point_set(lens)
        colours = [hue_colour(i, len(p)) for i in range(len(p))]
        rec.log("/world/points", rr.Points3D(log(p), colors=colours, radii=[-5.0]), static=True)
        return {"/world/points": "Points3D"}
    if pass_name == "lines":
        rec.log(
            "/world/lines",
            rr.LineStrips3D([np.array(seg) for _, _, seg in LINES], colors=[RGB[c] for _, c, _ in LINES], radii=[-1.0]),
            static=True,
        )
        return {"/world/lines": "Lines3D"}
    if pass_name == "boxes":
        solid, wire = box_solids(lens)[:2], box_solids(lens)[2]
        rec.log(
            "/world/box_solid",
            rr.Boxes3D(
                centers=[s.centre for s in solid],
                half_sizes=[s.half for s in solid],
                quaternions=[rr.Quaternion(xyzw=quat(s.rotation)) for s in solid],
                colors=[RGB["green"]],
                fill_mode="solid",
            ),
            static=True,
        )
        rec.log(
            "/world/box_wire",
            rr.Boxes3D(centers=[wire.centre], half_sizes=[wire.half], colors=[RGB["orange"]], radii=[-1.0], fill_mode="majorwireframe"),
            static=True,
        )
        return {"/world/box_solid": "Boxes3D", "/world/box_wire": "Boxes3D"}
    if pass_name == "round":
        ell, cap = round_solids(lens)
        rec.log(
            "/world/ellipsoid",
            rr.Ellipsoids3D(
                centers=[ell.centre],
                half_sizes=[ell.half],
                quaternions=[rr.Quaternion(xyzw=quat(ell.rotation))],
                colors=[RGB["magenta"]],
                fill_mode="solid",
            ),
            static=True,
        )
        rec.log(
            "/world/capsule",
            rr.Capsules3D(
                lengths=[cap.length],
                radii=[cap.radius],
                translations=[cap.centre],
                quaternions=[rr.Quaternion(xyzw=quat(cap.rotation))],
                colors=[RGB["cyan"]],
                fill_mode="solid",
            ),
            static=True,
        )
        return {"/world/ellipsoid": "Ellipsoids3D", "/world/capsule": "Capsules3D"}
    if pass_name == "arrows":
        rec.log(
            "/world/arrows",
            rr.Arrows3D(
                origins=[o for _, o, _ in ARROWS], vectors=[v for _, _, v in ARROWS], colors=[RGB[c] for c, _, _ in ARROWS], radii=[ARROW_RADIUS]
            ),
            static=True,
        )
        return {"/world/arrows": "Arrows3D"}
    if pass_name in ("mesh", "mesh_behind"):
        tri = BIG_TRIANGLE if pass_name == "mesh" else BEHIND_TRIANGLE
        entity = "/world/mesh_big" if pass_name == "mesh" else "/world/mesh_behind"
        colour = "magenta" if pass_name == "mesh" else "green"
        rec.log(entity, rr.Mesh3D(vertex_positions=tri[0], triangle_indices=[[0, 1, 2]], albedo_factor=[*RGB[colour], 255]), static=True)
        return {entity: "Mesh3D"}
    if pass_name == "occlusion":
        occ = occluder()
        verts = occ.triangles.reshape(-1, 3)
        rec.log(
            occ.entity, rr.Mesh3D(vertex_positions=verts, triangle_indices=[[0, 1, 2], [3, 4, 5]], albedo_factor=[*RGB["blue"], 255]), static=True
        )
        rec.log("/world/occ_points", rr.Points3D(OCCLUSION_POINTS, colors=[RGB["green"], RGB["red"]], radii=[-6.0]), static=True)
        return {occ.entity: "Mesh3D", "/world/occ_points": "Points3D"}
    if pass_name == "labels3d":
        p, colours = label_points(lens)
        rec.log("/world/labelled", rr.Points3D(p, colors=colours, radii=[-1.0], labels=LABEL_TEXT, show_labels=True), static=True)
        return {"/world/labelled": "Points3D"}
    if pass_name == "labels2d":
        p, colours = label_points(lens)
        uv, valid = lens.project(p)
        keep = valid & lens.inside(uv, 0.0)
        rec.log(
            f"{CAMERA}/labelled2d",
            rr.Points2D(
                uv[keep],
                colors=[c for c, k in zip(colours, keep, strict=True) if k],
                radii=[-1.0],
                labels=[t for t, k in zip(LABEL_TEXT, keep, strict=True) if k],
                show_labels=True,
            ),
            static=True,
        )
        return {}
    if pass_name == "hover_dot":
        rec.log("/world/hover_point", rr.Points3D([direction(hover_theta(lens), 0.0) * 1.5], colors=[RGB["orange"]], radii=[-8.0]), static=True)
        return {"/world/hover_point": "Points3D"}
    raise AssertionError(pass_name)


def quat(m: Float64[np.ndarray, "3 3"]) -> list[float]:
    """Rotation matrix to xyzw."""
    w = math.sqrt(max(0.0, 1.0 + m[0, 0] + m[1, 1] + m[2, 2])) / 2.0
    x = math.copysign(math.sqrt(max(0.0, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) / 2.0, m[2, 1] - m[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] + m[1, 1] - m[2, 2])) / 2.0, m[0, 2] - m[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1.0 - m[0, 0] - m[1, 1] + m[2, 2])) / 2.0, m[1, 0] - m[0, 1])
    return [x, y, z, w]


# --------------------------------------------------------------------------------------------------------- screen maps


@dataclass(frozen=True)
class ScreenMap:
    """Window pixel index = s * Rerun image coordinate + o, per axis (fitted on the 2D control points)."""

    sx: float
    ox: float
    sy: float
    oy: float
    residual_px: float
    """The largest control-point residual, window pixels."""

    def to_screen(self, uv: Float64[np.ndarray, "n 2"]) -> Float64[np.ndarray, "n 2"]:
        return np.stack([self.sx * uv[:, 0] + self.ox, self.sy * uv[:, 1] + self.oy], axis=1)

    def to_image(self, xy: Float64[np.ndarray, "n 2"]) -> Float64[np.ndarray, "n 2"]:
        return np.stack([(xy[:, 0] - self.ox) / self.sx, (xy[:, 1] - self.oy) / self.sy], axis=1)


def calibrate(shot: UInt8[np.ndarray, "h w 3"], lens: Lens, x_range: tuple[int, int] | None = None) -> ScreenMap:
    """Fit the screen map on the white control dots (round, 14 px) inside ``x_range`` (default: the whole window)."""
    q = shot.astype(np.int64)
    white: Bool[np.ndarray, "h w"] = (q.min(axis=2) >= 100) & (q.max(axis=2) - q.min(axis=2) <= 12)
    white[:70] = False
    white[-40:] = False
    x0, x1 = x_range or (0, shot.shape[1])
    white[:, :x0] = False
    white[:, x1:] = False
    ys, xs = np.nonzero(white)
    pts: Float64[np.ndarray, "n 2"] = np.stack([xs, ys], axis=1).astype(np.float64)
    clusters: list[Float64[np.ndarray, "2"]] = []
    while len(pts):
        near = np.linalg.norm(pts - pts[0], axis=1) < 25
        extent = np.ptp(pts[near], axis=0)
        if 60 <= near.sum() <= 600 and (extent >= 8).all() and (extent <= 20).all():
            clusters.append(pts[near].mean(axis=0))
        pts = pts[~near]
    want: Float64[np.ndarray, "5 2"] = control_uv(lens)
    if len(clusters) < 3 and lens.camera_xyz != "RDF":
        # Under a RUB pinhole the Points2D dots do not show (stock 1311012 too): fit on the image rectangle instead.
        return image_rect_map(shot, lens)
    assert len(clusters) >= 3, f"{lens.name}: {len(clusters)} control dots found"
    c = np.array(clusters)
    # First guess from the dots' extent (the four corner dots span 88 % of the image on both axes).
    sx0 = np.ptp(c[:, 0]) / (0.88 * lens.size[0])
    sy0 = np.ptp(c[:, 1]) / (0.88 * lens.size[1])
    s0 = max(sx0, sy0)
    guess = (want - want.mean(axis=0)) * s0 + c.mean(axis=0) if len(clusters) == 5 else None
    if guess is None:  # a stock build may draw over a dot: centre the guess on the view instead
        top, bottom = 65.0, shot.shape[0] - 45.0
        width = float(x1 - x0)
        s0 = min(width / lens.size[0], (bottom - top) / lens.size[1])
        guess = want * s0 + [x0 + (width - lens.size[0] * s0) / 2.0, top + (bottom - top - lens.size[1] * s0) / 2.0]
    matched, pairs = [], []
    for i, g in enumerate(guess):
        d = np.linalg.norm(c - g, axis=1)
        if d.min() < 40.0:
            matched.append(i)
            pairs.append(c[int(np.argmin(d))])
    assert len(matched) >= 3, f"{lens.name}: matched {len(matched)} of 5 control dots"
    want, found = want[matched], np.array(pairs)
    assert np.ptp(want[:, 0]) > 0 and np.ptp(want[:, 1]) > 0, f"{lens.name}: the matched control dots do not span both axes"
    sx, ox = np.polyfit(want[:, 0], found[:, 0], 1)
    sy, oy = np.polyfit(want[:, 1], found[:, 1], 1)
    residual = float(np.hypot(found[:, 0] - (sx * want[:, 0] + ox), found[:, 1] - (sy * want[:, 1] + oy)).max())
    # Pixel index i covers [i, i + 1]: the centroid of pixel indices sits half a pixel before the true centre.
    return ScreenMap(float(sx), float(ox + 0.5), float(sy), float(oy + 0.5), residual)


def image_rect_map(shot: UInt8[np.ndarray, "h w 3"], lens: Lens) -> ScreenMap:
    """Screen map from the grey image's edges: each edge column/row's grey coverage (0 black, 1 full grey) gives the edge
    to a fraction of a pixel. The residual is reported as 0.5 (the edge method's accuracy, not a fit)."""
    q = shot.astype(np.float64)
    grey = (np.abs(q - IMAGE_GREY) <= 1.0).all(axis=2)
    grey[:40] = False
    grey[-25:] = False
    rows = np.nonzero(grey.sum(axis=1) > 0.5 * grey.sum(axis=1).max())[0]
    cols = np.nonzero(grey.sum(axis=0) > 0.5 * grey.sum(axis=0).max())[0]
    mid_r, mid_c = rows[len(rows) // 2], cols[len(cols) // 2]
    # Partial coverage of the pixel just outside each edge, against the black view background.
    cover = np.clip(q.mean(axis=2) / IMAGE_GREY, 0.0, 1.0)
    x0 = cols.min() - cover[mid_r, max(cols.min() - 1, 0)]
    x1 = cols.max() + 1 + cover[mid_r, min(cols.max() + 1, shot.shape[1] - 1)]
    y0 = rows.min() - cover[max(rows.min() - 1, 0), mid_c]
    y1 = rows.max() + 1 + cover[min(rows.max() + 1, shot.shape[0] - 1), mid_c]
    sx, sy = (x1 - x0) / lens.size[0], (y1 - y0) / lens.size[1]
    return ScreenMap(float(sx), float(x0), float(sy), float(y0), 0.5)


def colour_mask(shot: UInt8[np.ndarray, "h w 3"], colour: tuple[int, int, int], tolerance: int = 25) -> Bool[np.ndarray, "h w"]:
    """Pixels of one point colour, shaded (the colour scaled down): compared after scaling the brightest channel to 255."""
    q = shot.astype(np.float64)
    top = q.max(axis=2, keepdims=True)
    scaled = q * 255.0 / np.maximum(top, 1.0)
    mask = (top[..., 0] >= 100) & (np.abs(scaled - np.array(colour)).max(axis=2) <= tolerance)
    mask[:70] = False
    mask[-40:] = False
    return mask


def hue_mask(shot: UInt8[np.ndarray, "h w 3"], name: str) -> Bool[np.ndarray, "h w"]:
    """Pixels of one flat colour, shaded or anti-aliased against the dark image (hue kept, value lowered)."""
    p = shot.astype(np.float64) / 255.0
    mx, mn = p.max(axis=2), p.min(axis=2)
    delta = mx - mn
    r, g, b = p[..., 0], p[..., 1], p[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        hue = np.where(mx == r, (60.0 * (g - b) / delta) % 360.0, np.where(mx == g, 60.0 * (b - r) / delta + 120.0, 60.0 * (r - g) / delta + 240.0))
        sat = np.where(mx > 0, delta / mx, 0.0)
    dh = np.abs((hue - HUES[name] + 180.0) % 360.0 - 180.0)
    mask = (dh <= 18.0) & (sat >= 0.5) & (mx >= 0.25)
    mask[:70] = False
    mask[-40:] = False
    return mask


def image_pixels(mask: Bool[np.ndarray, "h w"], screen: ScreenMap, lens: Lens) -> Float64[np.ndarray, "n 2"]:
    """Drawn pixels (their centres) as image coordinates, inside the image only."""
    ys, xs = np.nonzero(mask)
    uv = screen.to_image(np.stack([xs + 0.5, ys + 0.5], axis=1).astype(np.float64))
    return uv[lens.inside(uv, 0.0)]


def nearest(a: Float64[np.ndarray, "n 2"], b: Float64[np.ndarray, "m 2"]) -> Float64[np.ndarray, " n"]:
    """Distance from each row of ``a`` to the nearest row of ``b`` (chunked; ``inf`` when ``b`` is empty)."""
    if len(b) == 0:
        return np.full(len(a), np.inf)
    out = np.empty(len(a))
    for i in range(0, len(a), 2048):
        d = a[i : i + 2048, None, :] - b[None, :, :]
        out[i : i + 2048] = np.sqrt((d * d).sum(axis=2)).min(axis=1)
    return out


def sample_segment(
    lens: Lens, a: Float64[np.ndarray, "3"], b: Float64[np.ndarray, "3"], margin: float, upto: float = 1.0
) -> Float64[np.ndarray, "n 2"]:
    """The segment's image through the oracle, densely sampled, thinned to about 0.25 px spacing, inside the image."""
    t = np.linspace(0.0, upto, 40001)
    uv, valid = lens.project(a[None] + t[:, None] * (b - a)[None])
    uv = uv[valid & lens.inside(uv, margin)]
    if len(uv) == 0:
        return uv
    out = [uv[0]]
    for q in uv[1:]:
        if np.linalg.norm(q - out[-1]) >= 0.25:
            out.append(q)
    return np.array(out)


def curve_errors(drawn: Float64[np.ndarray, "n 2"], curve: Float64[np.ndarray, "m 2"], lens: Lens) -> tuple[float, float]:
    """(max distance from a curve sample at least 3 px inside the image to the nearest drawn pixel, max distance from a
    drawn pixel to the curve)."""
    inner = curve[lens.inside(curve, 3.0)] if len(curve) else curve
    to_drawn = float(nearest(inner, drawn).max()) if len(inner) else 0.0
    to_curve = float(nearest(drawn, curve).max()) if len(drawn) and len(curve) else (0.0 if not len(drawn) else math.inf)
    return to_drawn, to_curve


@dataclass(frozen=True)
class Reference:
    """A solid's inverse-ray coverage on the image pixel grid (4 x 4 subsamples per pixel) inside a box."""

    u0: int
    v0: int
    coverage: Float64[np.ndarray, "h w"]

    @property
    def mask(self) -> Bool[np.ndarray, "h w"]:
        return self.coverage >= 0.5


def reference(lens: Lens, solids: list[Solid]) -> Reference | None:
    """The union of ``solids``' inverse-ray coverage."""
    uv, valid = lens.project(np.concatenate([s.surface() for s in solids]))
    uv = uv[valid & lens.inside(uv, -50.0)]
    if len(uv) == 0:
        return None
    w, h = lens.size
    u0, v0 = max(int(math.floor(uv[:, 0].min())) - 4, 0), max(int(math.floor(uv[:, 1].min())) - 4, 0)
    u1, v1 = min(int(math.ceil(uv[:, 0].max())) + 4, w), min(int(math.ceil(uv[:, 1].max())) + 4, h)
    if u1 <= u0 or v1 <= v0:
        return None
    sub = (np.arange(4) + 0.5) / 4.0
    us = (np.arange(u0, u1)[:, None] + sub[None, :]).ravel()
    vs = (np.arange(v0, v1)[:, None] + sub[None, :]).ravel()
    uu, vv = np.meshgrid(us, vs)
    d, ok = lens.unproject(np.stack([uu.ravel(), vv.ravel()], axis=1))
    hit = ok.copy()
    any_hit = np.zeros(len(d), dtype=bool)
    for s in solids:
        any_hit |= s.hit(d)
    hit &= any_hit
    coverage = hit.reshape(len(vs), len(us)).reshape(v1 - v0, 4, u1 - u0, 4).mean(axis=(1, 3))
    return Reference(u0, v0, coverage)


def silhouette(shot: UInt8[np.ndarray, "h w 3"], screen: ScreenMap, lens: Lens, ref: Reference, colour: str) -> dict[str, Any]:
    """The drawn silhouette against the reference on the image pixel grid inside the reference box (2 px margin). A
    mismatched pixel's error is its distance to the nearest pixel on the other side of the reference edge, less half a
    pixel."""
    mask = ref.mask
    h, w = mask.shape
    vs, us = np.mgrid[0:h, 0:w]
    centres = np.stack([us.ravel() + ref.u0 + 0.5, vs.ravel() + ref.v0 + 0.5], axis=1).astype(np.float64)
    xy = np.floor(screen.to_screen(centres)).astype(int)
    sh, sw = shot.shape[:2]
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < sw) & (xy[:, 1] >= 0) & (xy[:, 1] < sh)
    drawn_screen = hue_mask(shot, colour)
    drawn = np.zeros(len(centres), dtype=bool)
    drawn[inside] = drawn_screen[xy[inside, 1], xy[inside, 0]]
    drawn = drawn.reshape(h, w)
    in_image = lens.inside(centres, 0.5).reshape(h, w)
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
        "spill_max_px": round(float(spill_err.max()), 3) if len(spill_err) else 0.0,
        "gap_max_px": round(float(gap_err.max()), 3) if len(gap_err) else 0.0,
        "mismatched_px": len(errors),
        "drawn_outside_box_px": int(drawn_screen.sum()) - int(drawn.sum()),
    }


# ------------------------------------------------------------------------------------------------------------- the runs


@dataclass(frozen=True)
class Target:
    """A pixel to hover and click, and what it must select (``instance`` "single": 0 or the whole entity)."""

    label: str
    uv: Float64[np.ndarray, "2"]
    entity: str | None
    instance: int | None | str


@dataclass
class PassResult:
    lens: Lens
    shot: UInt8[np.ndarray, "h w 3"]
    screen: ScreenMap
    away: UInt8[np.ndarray, "h w 3"] | None = None
    hovers: dict[str, UInt8[np.ndarray, "h w 3"]] = field(default_factory=dict)
    clicks: dict[str, list[tuple[str, int | None]]] = field(default_factory=dict)


class Runs:
    """One viewer per lens; each pass opens its own recording there and is run once, shared by the tests."""

    def __init__(self, binary: Path, root: Path, stack: contextlib.ExitStack) -> None:
        self.binary, self.root, self.stack = binary, root, stack
        self.viewers: dict[str, tuple[Any, ViewerUi]] = {}
        self.results: dict[tuple[str, str], PassResult] = {}
        self.report: dict[str, Any] = {"binary": str(binary)}

    def viewer(self, lens: Lens) -> tuple[Any, ViewerUi]:
        if lens.name not in self.viewers:
            viewer = self.stack.enter_context(spawn_viewer(self.binary, self.root / f"state-{lens.name}"))
            ui = self.stack.enter_context(ViewerUi(self.binary, viewer))
            self.viewers[lens.name] = (viewer, ui)
        return self.viewers[lens.name]

    def scene(self, lens: Lens, pass_name: str) -> Path:
        path = self.root / f"{lens.name}-{pass_name}.rrd"
        app = f"lens2d-{lens.name}-{pass_name}"
        rec = rr.RecordingStream(app, recording_id=app)
        rec.save(path)
        rec.log(
            CAMERA,
            rr.Pinhole(
                focal_length=[lens.k[0], lens.k[1]],
                principal_point=[lens.k[2], lens.k[3]],
                width=lens.size[0],
                height=lens.size[1],
                camera_xyz=getattr(rr.ViewCoordinates, lens.camera_xyz),
            ),
            static=True,
        )
        rec.log(CAMERA, lens_batches(lens), static=True)
        rec.log(IMAGE, rr.EncodedImage(contents=grey_png(lens.size), media_type="image/png"), static=True)
        rec.log(CONTROL, rr.Points2D(control_uv(lens), colors=[[255, 255, 255]], radii=[-7.0]), static=True)
        overrides = log_pass(rec, lens, pass_name)
        contents = [IMAGE, CONTROL, *overrides]
        if pass_name == "labels2d":
            contents.append(f"{CAMERA}/labelled2d")
        view2d = rrb.Spatial2DView(
            name=f"{lens.name}-{pass_name}",
            origin=CAMERA,
            contents=contents,
            background=[0, 0, 0],
            visual_bounds=rrb.VisualBounds2D(x_range=[0.0, float(lens.size[0])], y_range=[0.0, float(lens.size[1])]),
            overrides={entity: rrb.Visualizer(visualizer) for entity, visualizer in overrides.items()},
        )
        if pass_name == "hover_dot":
            view3d = rrb.Spatial3DView(
                origin="/world",
                contents=["/world/hover_point", CAMERA],
                background=[0, 0, 0],
                line_grid=rrb.LineGrid3D(visible=False),
                eye_controls=rrb.EyeControls3D(position=[0.3, -1.2, -1.5], look_target=[0.6, 0.0, 0.6], eye_up=[0.0, -1.0, 0.0]),
            )
            layout: Any = rrb.Horizontal(view3d, view2d)
        else:
            layout = view2d
        rec.send_blueprint(rrb.Blueprint(layout, collapse_panels=True))
        rec.flush()
        rec.disconnect()
        return path

    def run(self, lens: Lens, pass_name: str, targets: list[Target] | None = None) -> PassResult:
        key = (lens.name, pass_name)
        if key in self.results:
            return self.results[key]
        viewer, ui = self.viewer(lens)
        scene = self.scene(lens, pass_name)
        with contextlib.suppress(Exception):
            viewer.close("all")
        viewer.open(str(scene))
        shot_path = self.root / f"{lens.name}-{pass_name}.png"
        shot = capture(viewer, None, shot_path)
        half = shot.shape[1] // 2
        screen = calibrate(shot, lens, (half, shot.shape[1]) if pass_name == "hover_dot" else None)
        result = PassResult(lens, shot, screen)
        if targets:
            result.away = ui.hover(20.0, float(shot.shape[0] - 60), self.root / f"{lens.name}-{pass_name}-away.png")
            for target in targets:
                x, y = screen.to_screen(target.uv[None])[0]
                result.hovers[target.label] = ui.hover(float(x), float(y), self.root / f"{lens.name}-{pass_name}-hover-{target.label}.png")
                ui.tool("ui_press_key", {"key": "Escape"})
                ui.click(float(x), float(y), viewer, expect=hover_label(target.entity, target.instance))
                result.clicks[target.label] = [(str(i.entity_path), i.instance) for i in viewer.get_selection().items if hasattr(i, "entity_path")]
                ui.hover(20.0, float(shot.shape[0] - 60), self.root / "unhover.png")
        self.results[key] = result
        self.report.setdefault("calibration", {})[f"{lens.name}-{pass_name}"] = {
            "scale": [round(screen.sx, 5), round(screen.sy, 5)],
            "control_residual_px": round(screen.residual_px, 3),
        }
        return result


@pytest.fixture(scope="module")
def runs(canonical_viewer: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Runs]:
    evidence: str | None = os.environ.get("LENS_2D_EVIDENCE")
    root: Path = Path(evidence) / canonical_viewer.name if evidence else tmp_path_factory.mktemp("lens2d")
    root.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        state = Runs(canonical_viewer, root, stack)
        yield state
        (root / "measurements.json").write_text(json.dumps(state.report, indent=1, default=str))


def report(runs: Runs, case: str, lens: Lens, value: Any) -> None:
    runs.report.setdefault(case, {})[lens.name] = value


WIDE = ["kb4-195", "fisheye62", "double-sphere-205", "mei-196", "brown14"]


# ------------------------------------------------------------------------------------------------------------- targets


def point_targets(lens: Lens) -> list[Target]:
    p, _ = point_set(lens)
    uv, _ = lens.project(p)
    targets = [Target("point-1", uv[1], "/world/points", 1)]
    widest = int(np.argmax([t for t, _, _ in lens.points]))
    if widest != 1:
        targets.append(Target(f"point-{widest}", uv[widest], "/world/points", widest))
    # Where a stock pinhole would put the 45-degree-ish point (index 3): nothing of ours may be picked there.
    pin, ok = lens.pinhole(p[3:4])
    if ok[0] and lens.inside(pin, 20.0)[0] and nearest(pin, uv[:-1])[0] > 25.0:
        targets.append(Target("pinhole-position", pin[0], None, None))
    return targets


def line_targets(lens: Lens) -> list[Target]:
    a, b = RECEDING
    for t in (0.5, 0.3, 0.7):
        uv, ok = lens.project((a + t * (b - a))[None])
        if ok[0] and lens.inside(uv, 20.0)[0]:
            return [Target("receding-strip", uv[0], "/world/lines", 1)]
    return []


def solid_target(lens: Lens, label: str, solids: list[Solid], entity: str, instance: int | None | str) -> Target | None:
    """The reference pixel deepest inside the silhouette, at least 15 px inside the image."""
    ref = reference(lens, solids)
    if ref is None or not ref.mask.any():
        return None
    vs, us = np.nonzero(ref.mask)
    inner = np.stack([us + ref.u0 + 0.5, vs + ref.v0 + 0.5], axis=1).astype(np.float64)
    vo, uo = np.nonzero(~ref.mask)
    outer = np.stack([uo + ref.u0 + 0.5, vo + ref.v0 + 0.5], axis=1).astype(np.float64)
    keep = lens.inside(inner, 15.0)
    inner = inner[keep]
    if len(inner) == 0:
        return None
    sample = inner[:: max(1, len(inner) // 3000)]
    return Target(label, sample[int(np.argmax(nearest(sample, outer)))], entity, instance)


def box_targets(lens: Lens) -> list[Target]:
    solids = box_solids(lens)
    targets = [
        t
        for t in [solid_target(lens, "box-1", [solids[1]], "/world/box_solid", 1), solid_target(lens, "box-0", [solids[0]], "/world/box_solid", 0)]
        if t
    ]
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64) * solids[2].half + solids[2].centre
    edge = sample_segment(lens, corners[0], corners[4], 20.0)
    if len(edge):
        targets.append(Target("box-wire", edge[len(edge) // 2], "/world/box_wire", "single"))
    return targets


def round_targets(lens: Lens) -> list[Target]:
    ell, cap = round_solids(lens)
    return [
        t
        for t in [
            solid_target(lens, "ellipsoid", [ell], "/world/ellipsoid", "single"),
            solid_target(lens, "capsule", [cap], "/world/capsule", "single"),
        ]
        if t
    ]


def arrow_targets(lens: Lens) -> list[Target]:
    targets = []
    for i in (1, 0):
        _, o, v = ARROWS[i]
        uv, ok = lens.project((o + 0.4 * v)[None])
        if ok[0] and lens.inside(uv, 20.0)[0]:
            targets.append(Target(f"arrow-{i}", uv[0], "/world/arrows", i))
    return targets


def mesh_targets(lens: Lens) -> list[Target]:
    tri = Solid("/world/mesh_big", "triangles", "magenta", triangles=BIG_TRIANGLE)
    t = solid_target(lens, "mesh", [tri], "/world/mesh_big", None)
    return [t] if t else []


def occlusion_targets(lens: Lens) -> list[Target]:
    uv, _ = lens.project(OCCLUSION_POINTS[:1])
    return [Target("front-point", uv[0], "/world/occ_points", 0)]


# --------------------------------------------------------------------------------------------------------------- tests


def lens_params(names: list[str]) -> list[Any]:
    return [pytest.param(LENSES[n], id=n) for n in names]


@pytest.mark.parametrize("lens", lens_params([*WIDE, "kb4-aniso-rub"]))
def test_1_points_land_on_the_lens_pixel_and_outside_points_draw_nothing(runs: Runs, lens: Lens) -> None:
    """Case 1 (and 11 for kb4-aniso-rub, 12 for the 600 m point): each point's centroid within 0.5 px of the oracle,
    including 89, 91 and 95 degrees on the wide lenses; the point outside the field draws no pixel anywhere."""
    targets = point_targets(lens) if lens.name in WIDE else None
    result = runs.run(lens, "points", targets)
    p, names = point_set(lens)
    uv, valid = lens.project(p)
    rows: dict[str, Any] = {}
    failures: list[str] = []
    for i, name in enumerate(names):
        colour = hue_colour(i, len(p))
        ys, xs = np.nonzero(colour_mask(result.shot, colour))
        row: dict[str, Any] = {"expected_px": uv[i].round(2).tolist() if valid[i] else None, "drawn_px_count": len(xs)}
        if name == "outside":
            if len(xs):
                failures.append(f"outside point ({lens.outside[0]:g} deg): {len(xs)} px drawn")
        elif len(xs) < 10:
            failures.append(f"{name}: not drawn (expected at {uv[i].round(1).tolist()})")
        else:
            centre = result.screen.to_image(np.array([[xs.mean() + 0.5, ys.mean() + 0.5]]))[0]
            err = float(np.linalg.norm(centre - uv[i]))
            row.update(drawn_px=centre.round(3).tolist(), error_px=round(err, 3))
            # Under RUB the screen map comes from the image edges (about 0.5 px), not the control dots: 1 px there.
            if err > (0.5 if lens.camera_xyz == "RDF" else 1.0):
                failures.append(f"{name}: drawn at {centre.round(2).tolist()}, expected {uv[i].round(2).tolist()} ({err:.2f} px)")
        rows[name] = row
    report(runs, "1_points", lens, {"control_residual_px": result.screen.residual_px, "rows": rows})
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("lens", lens_params(WIDE))
def test_2_line_strips_follow_the_lens_curve_and_stop_at_the_field(runs: Runs, lens: Lens) -> None:
    """Case 2: two-vertex segments (a straight bar, a line receding from 0.1 m to 20 m, a line from 2 m in front to 2 m
    behind the camera). Every oracle sample has a drawn pixel within 1 px and every drawn pixel lies within 2.5 px of the
    curve (1 px, plus the line's 1 px half-width, plus one anti-aliased edge pixel): no straight chord, no streak toward the centre."""
    result = runs.run(lens, "lines", line_targets(lens))
    rows: dict[str, Any] = {}
    failures: list[str] = []
    for label, colour, (a, b) in LINES:
        curve = sample_segment(lens, a, b, -3.0)
        drawn = image_pixels(hue_mask(result.shot, colour), result.screen, lens)
        to_drawn, to_curve = curve_errors(drawn, curve, lens)
        rows[label] = {
            "samples": len(curve),
            "drawn_px": len(drawn),
            "sample_to_drawn_max_px": round(to_drawn, 3),
            "drawn_to_curve_max_px": round(to_curve, 3),
        }
        if len(curve) == 0 and len(drawn):
            failures.append(f"{label}: {len(drawn)} px drawn, the oracle has no visible part")
        if len(curve) and (to_drawn > 1.0 or to_curve > 2.5):
            failures.append(f"{label}: sample-to-drawn {to_drawn:.2f} px, drawn-to-curve {to_curve:.2f} px")
        if label == "through" and len(drawn):
            front, _ = lens.project(a[None])
            closest = float(np.linalg.norm(drawn - lens.centre, axis=1).min())
            front_r = float(np.linalg.norm(front[0] - lens.centre))
            rows[label].update(closest_to_centre_px=round(closest, 2), front_vertex_from_centre_px=round(front_r, 2))
            if closest < front_r - 1.5:
                failures.append(f"through: drawn {closest:.1f} px from the centre, its front vertex is at {front_r:.1f} px (a streak)")
    report(runs, "2_lines", lens, rows)
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("lens", lens_params(WIDE))
def test_3_boxes_wire_edges_and_solid_silhouettes_match_the_lens(runs: Runs, lens: Lens) -> None:
    """Case 3: the solid boxes' silhouettes (one with a face at the lens's wide angle) within 1 px of the inverse-ray
    reference; the wire box's 12 edges as for lines."""
    result = runs.run(lens, "boxes", box_targets(lens))
    solids = box_solids(lens)
    rows: dict[str, Any] = {}
    failures: list[str] = []
    ref = reference(lens, solids[:2])
    assert ref is not None and ref.mask.any(), f"{lens.name}: layout: no solid box in the image"
    row = silhouette(result.shot, result.screen, lens, ref, "green")
    rows["box_solid"] = row
    if row["max_error_px"] > 1.0 or row["drawn_px"] < 0.5 * row["reference_px"]:
        failures.append(f"box_solid: silhouette off by up to {row['max_error_px']} px ({row})")
    wire = solids[2]
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64) * wire.half + wire.centre
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]
    curve = np.concatenate([sample_segment(lens, corners[i], corners[j], -3.0) for i, j in edges])
    drawn = image_pixels(hue_mask(result.shot, "orange"), result.screen, lens)
    to_drawn, to_curve = curve_errors(drawn, curve, lens)
    rows["box_wire"] = {"edge_samples": len(curve), "sample_to_drawn_max_px": round(to_drawn, 3), "drawn_to_edge_max_px": round(to_curve, 3)}
    if to_drawn > 1.0 or to_curve > 2.5:
        failures.append(f"box_wire: edges sample-to-drawn {to_drawn:.2f} px, drawn-to-edge {to_curve:.2f} px")
    report(runs, "3_boxes", lens, rows)
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("lens", lens_params(WIDE))
def test_4_ellipsoid_and_long_capsule_silhouettes_bend_with_the_lens(runs: Runs, lens: Lens) -> None:
    """Case 4: a solid ellipsoid and a long solid capsule (the capsule's sides are lens curves) within 1 px of the
    inverse-ray reference."""
    result = runs.run(lens, "round", round_targets(lens))
    rows: dict[str, Any] = {}
    failures: list[str] = []
    for solid in round_solids(lens):
        ref = reference(lens, [solid])
        assert ref is not None and ref.mask.any(), f"{lens.name}: layout: {solid.entity} is not in the image"
        row = silhouette(result.shot, result.screen, lens, ref, solid.colour)
        rows[solid.entity] = row
        if row["max_error_px"] > 1.0 or row["drawn_px"] < 0.5 * row["reference_px"]:
            failures.append(f"{solid.entity}: silhouette off by up to {row['max_error_px']} px ({row})")
    report(runs, "4_round", lens, rows)
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("lens", lens_params(WIDE))
def test_5_each_arrow_has_one_head_and_its_tip_on_the_lens_pixel(runs: Runs, lens: Lens) -> None:
    """Case 5: an arrow cut into pieces for the lens keeps exactly one head (one place along the shaft where the drawing
    is wider than the shaft), and its tip is within 1 px of the oracle's end point."""
    result = runs.run(lens, "arrows", arrow_targets(lens))
    rows: dict[str, Any] = {}
    failures: list[str] = []
    for i, (colour, o, v) in enumerate(ARROWS):
        mask = hue_mask(result.shot, colour)
        tip_uv, ok = lens.project((o + v)[None])
        assert ok[0] and lens.inside(tip_uv, 10.0)[0], f"{lens.name}: layout: arrow {i}'s tip is not in the image"
        # Heads: drawn pixels 3.5 to 12 window px from the shaft's lens curve (wider than the 2.5 px half-shaft), grouped
        # by where along the shaft they sit (both sides of one head share a place). One head = one group.
        t = np.linspace(0.0, 1.0, 4001)
        curve_uv, curve_ok = lens.project(o[None] + t[:, None] * v[None])
        curve = result.screen.to_screen(curve_uv[curve_ok])
        ys, xs = np.nonzero(mask)
        px = np.stack([xs + 0.5, ys + 0.5], axis=1).astype(np.float64)
        dist = nearest(px, curve)
        wide = px[(dist > 3.5) & (dist < 12.0)]
        place = np.sort(np.array([int(np.argmin(np.linalg.norm(curve - q, axis=1))) for q in wide], dtype=np.int64))
        groups = np.split(place, np.nonzero(np.diff(place) > 40)[0] + 1) if len(place) else []
        heads = [g for g in groups if len(g) >= 3]
        drawn = image_pixels(mask, result.screen, lens)
        # Tip: the drawn pixel farthest along the curve's end tangent, among those near the end.
        near_end, _ = lens.project((o + 0.97 * v)[None])
        tangent = (tip_uv[0] - near_end[0]) / np.linalg.norm(tip_uv[0] - near_end[0])
        close = drawn[np.linalg.norm(drawn - tip_uv[0], axis=1) < 20.0]
        if len(close) == 0:
            failures.append(f"arrow {i}: nothing drawn near its tip {tip_uv[0].round(1).tolist()}")
            rows[f"arrow-{i}"] = {"heads": len(heads), "head_places": [int(g.mean()) for g in heads]}
            continue
        along = (close - tip_uv[0]) @ tangent
        apex = close[int(np.argmax(along))]
        tip_err = max(0.0, float(np.linalg.norm(apex - tip_uv[0])) - 0.5)
        rows[f"arrow-{i}"] = {
            "heads": len(heads),
            "head_places": [int(g.mean()) for g in heads],
            "tip_error_px": round(tip_err, 3),
            "apex_px": apex.round(2).tolist(),
            "expected_tip_px": tip_uv[0].round(2).tolist(),
        }
        if len(heads) != 1:
            failures.append(f"arrow {i}: {len(heads)} heads")
        if tip_err > 1.0:
            failures.append(f"arrow {i}: tip {tip_err:.2f} px from {tip_uv[0].round(1).tolist()}")
    report(runs, "5_arrows", lens, rows)
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("lens", lens_params(WIDE))
@pytest.mark.xfail(strict=True, reason="large Mesh3D triangles are not refined in lens views: phase 2 (plan section 4)")
def test_6a_a_big_slanted_triangle_matches_the_lens(runs: Runs, lens: Lens) -> None:
    """Case 6, first half: a big slanted triangle within 1 px of the inverse-ray reference (its edges are lens curves)."""
    big = runs.run(lens, "mesh", mesh_targets(lens))
    ref = reference(lens, [Solid("/world/mesh_big", "triangles", "magenta", triangles=BIG_TRIANGLE)])
    assert ref is not None
    row = silhouette(big.shot, big.screen, lens, ref, "magenta")
    report(runs, "6a_mesh_big", lens, row)
    assert row["max_error_px"] <= 1.0 and row["drawn_px"] >= 0.5 * row["reference_px"], (
        f"{lens.name}: mesh_big silhouette off by up to {row['max_error_px']} px ({row})"
    )


@pytest.mark.parametrize("lens", lens_params(WIDE))
def test_6b_a_triangle_with_a_corner_behind_the_camera_draws_no_shard(runs: Runs, lens: Lens) -> None:
    """Case 6, second half: a triangle with one corner behind the camera draws nothing more than 1.5 px (one
    anti-aliased pixel) outside its true visible region (no shard; missing parts are allowed: a triangle with a corner
    outside the lens's domain may vanish whole)."""
    behind = runs.run(lens, "mesh_behind")
    ref_b = reference(lens, [Solid("/world/mesh_behind", "triangles", "green", triangles=BEHIND_TRIANGLE)])
    drawn = image_pixels(hue_mask(behind.shot, "green"), behind.screen, lens)
    if ref_b is None or not ref_b.mask.any():
        spill = float("inf") if len(drawn) else 0.0
        row: dict[str, Any] = {"reference_px": 0, "drawn_px": len(drawn)}
    else:
        vs, us = np.nonzero(ref_b.mask)
        inside = np.stack([us + ref_b.u0 + 0.5, vs + ref_b.v0 + 0.5], axis=1).astype(np.float64)
        d = nearest(drawn, inside) - 0.5 if len(drawn) else np.zeros(0)
        spill = float(d.max()) if len(d) else 0.0
        covered = float((nearest(inside, drawn) < 1.0).mean()) if len(drawn) else 0.0
        row = {"reference_px": len(inside), "drawn_px": len(drawn), "spill_max_px": round(spill, 3), "covered_fraction": round(covered, 3)}
    report(runs, "6b_mesh_behind", lens, row)
    assert spill <= 1.5, f"{lens.name}: drawn up to {spill:.1f} px outside its visible region (a shard)"


@pytest.mark.parametrize("lens", lens_params(WIDE))
def test_7_a_point_in_front_of_a_mesh_shows_and_wins_the_click_a_point_behind_is_hidden(runs: Runs, lens: Lens) -> None:
    """Case 7: real 3D depth. The front point (1.2 m, green) is seen over the 2 m square and a click on it selects it;
    the back point (3 m, red) is hidden by the square."""
    result = runs.run(lens, "occlusion", occlusion_targets(lens))
    uv, _ = lens.project(OCCLUSION_POINTS)
    front = image_pixels(colour_mask(result.shot, RGB["green"]), result.screen, lens)
    back = image_pixels(colour_mask(result.shot, RGB["red"]), result.screen, lens)
    occluder_px = image_pixels(hue_mask(result.shot, "blue"), result.screen, lens)
    near_front = int((np.linalg.norm(front - uv[0], axis=1) <= 8).sum()) if len(front) else 0
    click = result.clicks.get("front-point", [])
    ours = [c for c in click if c[0].startswith("/world/")]
    report(runs, "7_occlusion", lens, {"front_px": near_front, "back_px": len(back), "occluder_px": len(occluder_px), "click": click})
    assert len(occluder_px) > 200, f"{lens.name}: the occluding square is not drawn"
    assert near_front >= 20, f"{lens.name}: the front point is not seen ({near_front} px at {uv[0].round(1).tolist()})"
    assert len(back) == 0, f"{lens.name}: the point behind the square shows {len(back)} px"
    assert ours == [("/world/occ_points", 0)], f"{lens.name}: clicking the front point selected {click}"


@pytest.mark.parametrize("lens", lens_params(WIDE))
def test_8_2d_content_is_not_moved(runs: Runs, lens: Lens) -> None:
    """Case 8: the Points2D control dots fit one affine map (residual 0.3 px), and the image's edges sit where that map
    puts (0, 0) and (W, H), within 1 px: 2D content is drawn as stock draws it, under the 3D content."""
    result = runs.run(lens, "points")
    q = result.shot.astype(np.int64)
    grey = (np.abs(q - IMAGE_GREY) <= 3).all(axis=2)
    grey[:40] = False
    grey[-25:] = False
    cols = np.nonzero(grey.sum(axis=0) > 0.5 * grey.sum(axis=0).max())[0]
    rows_ = np.nonzero(grey.sum(axis=1) > 0.5 * grey.sum(axis=1).max())[0]
    drawn = np.array([[cols.min(), rows_.min()], [cols.max() + 1, rows_.max() + 1]], dtype=np.float64)
    want = result.screen.to_screen(np.array([[0.0, 0.0], [float(lens.size[0]), float(lens.size[1])]]))
    err = float(np.abs(drawn - want).max())
    report(runs, "8_2d", lens, {"control_residual_px": round(result.screen.residual_px, 3), "image_edge_error_px": round(err, 3)})
    assert result.screen.residual_px <= 0.3, f"{lens.name}: the control dots do not fit one affine map ({result.screen.residual_px:.2f} px)"
    assert err <= 1.0, f"{lens.name}: the image edges are {err:.2f} px from where the control dots put them"


def label_boxes(
    shot: UInt8[np.ndarray, "h w 3"], screen: ScreenMap, anchors: Float64[np.ndarray, "n 2"], colours: list[tuple[int, int, int]]
) -> list[list[float] | None]:
    """Each label's text box (x0, y0, x1, y1, window px) in its colour, searched 3 to 40 px below its anchor."""
    out: list[list[float] | None] = []
    for anchor, colour in zip(screen.to_screen(anchors), colours, strict=True):
        mask = colour_mask(shot, colour, tolerance=60)
        x, y = int(round(anchor[0])), int(round(anchor[1]))
        region = np.zeros_like(mask)
        region[max(y + 3, 0) : y + 40, max(x - 60, 0) : x + 60] = True
        ys, xs = np.nonzero(mask & region)
        out.append([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] if len(xs) >= 5 else None)
    return out


@pytest.mark.parametrize("lens", lens_params(WIDE))
def test_9_labels_of_3d_points_sit_at_the_lens_pixel(runs: Runs, lens: Lens) -> None:
    """Case 9: each Points3D label's text box matches, within 1 px, the box of the same label on a Points2D at the
    oracle pixel (the stock 2D label rule); the label of the point outside the field is not drawn."""
    l3 = runs.run(lens, "labels3d")
    l2 = runs.run(lens, "labels2d")
    p, colours = label_points(lens)
    uv, valid = lens.project(p)
    keep = valid & lens.inside(uv, 0.0)
    boxes3 = label_boxes(l3.shot, l3.screen, uv[keep], [c for c, k in zip(colours, keep, strict=True) if k])
    boxes2 = label_boxes(l2.shot, l2.screen, uv[keep], [c for c, k in zip(colours, keep, strict=True) if k])
    rows: dict[str, Any] = {}
    failures: list[str] = []
    for i, (b3, b2) in enumerate(zip(boxes3, boxes2, strict=True)):
        assert b2 is not None, f"{lens.name}: label {i}: the 2D reference label was not found"
        err = None if b3 is None else float(np.abs(np.array(b3) - np.array(b2)).max())
        rows[f"label-{i}"] = {"box_3d": b3, "box_2d": b2, "error_px": err}
        if err is None or err > 1.0:
            failures.append(f"label {i}: 3D label box {b3}, 2D reference {b2}")
    outside_colour = colours[-1]
    stray = int(colour_mask(l3.shot, outside_colour, tolerance=60).sum())
    rows["outside_label_px"] = stray
    if not keep[-1] and stray:
        failures.append(f"the outside point's label is drawn ({stray} px)")
    report(runs, "9_labels", lens, rows)
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


def outline_change(result: PassResult, label: str, uv: Float64[np.ndarray, "2"]) -> int:
    """Pixels the hover changed within 14 px of the target, leaving out the pointer and the tooltip's quadrant."""
    assert result.away is not None
    x, y = (int(round(c)) for c in result.screen.to_screen(uv[None])[0])
    on = result.hovers[label].astype(int)[y - 14 : y + 15, x - 14 : x + 15]
    off = result.away.astype(int)[y - 14 : y + 15, x - 14 : x + 15]
    changed = np.abs(on - off).sum(axis=2) > 40
    changed[11:18, 11:18] = False
    changed[20:, 20:] = False
    return int(changed.sum())


@pytest.mark.parametrize("lens", lens_params(WIDE))
def test_10_hover_outlines_and_click_selects_entity_and_instance_for_every_archetype(runs: Runs, lens: Lens) -> None:
    """Case 10: hovering each archetype at its lens pixel outlines it, and a click selects the entity and instance
    (points, arrows, boxes and strips per instance, instance 1 included; Mesh3D the whole entity). A click where a stock
    pinhole would draw a point selects none of the fixtures."""
    plans = {
        "points": point_targets(lens),
        "lines": line_targets(lens),
        "boxes": box_targets(lens),
        "round": round_targets(lens),
        "arrows": arrow_targets(lens),
        "mesh": mesh_targets(lens),
    }
    rows: dict[str, Any] = {}
    failures: list[str] = []
    for pass_name, targets in plans.items():
        result = runs.run(lens, pass_name, targets)
        for target in targets:
            got = result.clicks.get(target.label, [])
            ours = [(path, inst) for path, inst in got if path.startswith("/world/") and not path.startswith(CAMERA)]
            outline = outline_change(result, target.label, target.uv) if target.label in result.hovers else 0
            rows[f"{pass_name}/{target.label}"] = {"want": [target.entity, target.instance], "got": got, "outline_px": outline}
            if target.entity is None:
                if ours:
                    failures.append(f"{target.label}: the click at the stock pinhole position selected {ours}")
                continue
            if target.instance == "single":
                good = ours in ([(target.entity, None)], [(target.entity, 0)])
            else:
                good = ours == [(target.entity, target.instance)]
            if not good:
                failures.append(f"{pass_name}/{target.label}: selected {got}, want {target.entity} instance {target.instance}")
            if outline <= 10:
                failures.append(f"{pass_name}/{target.label}: hovering changed {outline} px around it (no outline)")
    report(runs, "10_picking", lens, rows)
    assert rows, f"{lens.name}: nothing to click"
    assert not failures, f"{lens.name}:\n" + "\n".join(failures)


@pytest.mark.parametrize("lens", lens_params(WIDE))
def test_12_a_point_at_600_m_draws_over_the_image(runs: Runs, lens: Lens) -> None:
    """Case 12: the 600 m point (beyond the stock 2D view's 500 m image plane) is drawn over the image, at its pixel."""
    result = runs.run(lens, "points")
    p, names = point_set(lens)
    i = names.index("600m")
    uv, _ = lens.project(p[i : i + 1])
    ys, xs = np.nonzero(colour_mask(result.shot, hue_colour(i, len(p))))
    assert len(xs) >= 10, f"{lens.name}: the 600 m point is not drawn"
    centre = result.screen.to_image(np.array([[xs.mean() + 0.5, ys.mean() + 0.5]]))[0]
    err = float(np.linalg.norm(centre - uv[0]))
    report(runs, "12_600m", lens, {"error_px": round(err, 3)})
    assert err <= 0.5, f"{lens.name}: the 600 m point is {err:.2f} px from its lens pixel"


@pytest.mark.parametrize("lens", lens_params(WIDE))
def test_13_hovering_a_point_in_3d_puts_the_2d_hover_marker_at_the_lens_pixel(runs: Runs, lens: Lens) -> None:
    """Case 13: stock draws, in a 2D camera view, a marker (a dot with a "Depth: ..." text under it) where a point hovered
    in a 3D view projects. With a lens the text must appear under the lens pixel, not under the pinhole pixel."""
    result = runs.run(lens, "hover_dot")
    viewer, ui = runs.viewer(lens)
    shot = result.shot
    half = shot.shape[1] // 2
    mask = colour_mask(shot, RGB["orange"])
    mask[:, half:] = False
    ys, xs = np.nonzero(mask)
    assert len(xs) >= 5, f"{lens.name}: the point is not drawn in the 3D view"
    away = ui.hover(20.0, float(shot.shape[0] - 60), runs.root / f"{lens.name}-hover_dot-away.png").astype(int)
    changed = np.zeros(shot.shape[:2], dtype=bool)
    for attempt in range(4):  # the headless viewer's GPU pick lands a frame late: rest the pointer again until it hovers
        on = ui.hover(float(xs.mean()) + 0.5, float(ys.mean()) + 0.5, runs.root / f"{lens.name}-hover_dot-on.png").astype(int)
        changed = np.abs(on - away).sum(axis=2) > 40
        changed[:, : half + 5] = False
        if changed.sum() > 20 or attempt == 3:
            break
        ui.hover(20.0, float(shot.shape[0] - 60), runs.root / "unhover.png")
    p = direction(hover_theta(lens), 0.0)[None] * 1.5
    lens_uv, _ = lens.project(p)
    pin_uv, pin_ok = lens.pinhole(p)

    def text_change(uv: Float64[np.ndarray, "2"]) -> int:
        x, y = (int(round(c)) for c in result.screen.to_screen(uv[None])[0])
        if not (0 <= x < shot.shape[1] and 0 <= y < shot.shape[0]):
            return 0
        return int(changed[max(y + 9, 0) : y + 26, max(x - 25, 0) : x + 26].sum())

    at_lens = text_change(lens_uv[0])
    at_pin = text_change(pin_uv[0]) if pin_ok[0] and float(np.linalg.norm(pin_uv[0] - lens_uv[0])) > 40 else 0
    report(
        runs,
        "13_hover_dot",
        lens,
        {"lens_px": lens_uv[0].round(2).tolist(), "text_px_at_lens": at_lens, "text_px_at_pinhole": at_pin, "changed_px_in_2d": int(changed.sum())},
    )
    assert at_lens >= 15, f"{lens.name}: no hover marker under the lens pixel {lens_uv[0].round(1).tolist()} ({at_lens} px changed there)"
    assert at_pin == 0, f"{lens.name}: a hover marker appears under the stock pinhole pixel ({at_pin} px)"


def hover_label(entity: str | None, instance: int | str | None) -> str | None:
    """What the hover popup names over a target: ``entity[i]`` for one instance, the entity for the whole of it."""
    if entity is None:
        return None
    return f"{entity}[{instance}]" if isinstance(instance, int) else entity
