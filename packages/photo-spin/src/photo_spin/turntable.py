"""The control videos: a 3D body that turns once in the canvas of the video, as depth and as a DWPose-style skeleton. CPU.

The body turns about the vertical line through the middle of the canvas, where :func:`photo_spin.spin.place_figure` puts the
person, at constant speed. The last frame is the first one again.
"""

import colorsys
import math
from typing import Any, NamedTuple

import cv2
import numpy as np
import torch
from jaxtyping import Bool, Float32, Float64, UInt8
from numpy import ndarray
from simplecv.data.skeleton.mhr70 import MHR70_NAMES
from torch import Tensor

from photo_spin.body import Body
from photo_spin.h3 import NUM_FRAMES

BACK: float = 2.0
"""How many times farther away the camera stands than the body model's, at the same scale: its lens is wider than those that
H3 draws, and near limbs would swell and leave the canvas."""
CUT_BELOW: float = 0.04
"""The body ends where the photo does if it reaches this much lower than the person, as a fraction of the person's height."""
THREADS: int = 8
FAR_GREY: float = 0.35
"""Brightness of the point of the body that is ever farthest away; the nearest is 1 and the background 0."""
HIDDEN_M: float = 0.05
"""A face or finger joint this far behind the visible surface is hidden."""
BODY: tuple[str, ...] = (
    "nose", "neck", "right_shoulder", "right_elbow", "right_wrist", "left_shoulder", "left_elbow", "left_wrist", "right_hip", "right_knee",
    "right_ankle", "left_hip", "left_knee", "left_ankle", "right_eye", "left_eye", "right_ear", "left_ear",
)
"""OpenPose's 18 joints in DWPose's order."""
FACE: frozenset[str] = frozenset({"nose", "right_eye", "left_eye", "right_ear", "left_ear"})
LIMBS: tuple[tuple[int, int], ...] = (
    (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (1, 0), (0, 14), (14, 16), (0, 15), (15, 17),
)
COLOURS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
    (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85),
)
FINGERS: tuple[str, ...] = ("thumb", "forefinger", "middle_finger", "ring_finger", "pinky_finger")


def joint(joints: Float64[ndarray, "70 3"], name: str) -> Float64[ndarray, "3"]:
    """One joint by its name."""
    if name == "neck":  # OpenPose's neck is the middle of the shoulders
        return (joints[MHR70_NAMES.index("left_shoulder")] + joints[MHR70_NAMES.index("right_shoulder")]) / 2
    return joints[MHR70_NAMES.index(name)]


def hand_names(side: str) -> list[str]:
    """DWPose's 21 hand points: the wrist, then each finger from its root to its tip."""
    return [f"{side}_wrist"] + [f"{side}_{finger}{part}" for finger in FINGERS for part in ("_third_joint", "2", "3", "4")]


def draw_skeleton(
    joints: Float64[ndarray, "70 3"], depth: Float32[ndarray, "h w"], focal: float, floor_y: float
) -> UInt8[ndarray, "h w 3"]:
    """What DWPose draws for this view.

    Body joints stay when a limb hides them, as the detector guesses them too. Eyes, nose, ears and fingers go when the
    body hides them: that is how the detector's drawing tells a back from a front.
    """
    height, width = depth.shape
    unit: float = min(height, width) / 512  # DWPose draws at 512 px
    canvas: UInt8[ndarray, "h w 3"] = np.zeros((height, width, 3), dtype=np.uint8)

    def project(point: Float64[ndarray, "3"]) -> tuple[float, float]:
        return focal * point[0] / point[2] + width / 2, focal * point[1] / point[2] + height / 2

    def visible(point: Float64[ndarray, "3"]) -> bool:
        x, y = project(point)
        column, row = int(x), int(y)
        if not (0 <= column < width and 0 <= row < height):
            return False
        return not depth[row, column] < point[2] - HIDDEN_M

    points: list[Float64[ndarray, "3"] | None] = [
        point if point[1] <= floor_y and (name not in FACE or visible(point)) else None for name in BODY for point in [joint(joints, name)]
    ]
    for (a, b), colour in zip(LIMBS, COLOURS, strict=False):
        start, end = points[a], points[b]
        if start is None or end is None:
            continue
        (x0, y0), (x1, y1) = project(start), project(end)
        length: float = math.hypot(x1 - x0, y1 - y0)
        polygon = cv2.ellipse2Poly(
            (int((x0 + x1) / 2), int((y0 + y1) / 2)), (int(length / 2), round(4 * unit)), int(math.degrees(math.atan2(y1 - y0, x1 - x0))), 0, 360, 1
        )
        cv2.fillConvexPoly(canvas, np.asarray(polygon), colour)
    canvas = (canvas * 0.6).astype(np.uint8)
    for point, colour in zip(points, COLOURS, strict=True):
        if point is not None:
            x, y = project(point)
            cv2.circle(canvas, (int(x), int(y)), round(4 * unit), colour, -1)
    for side in ("left", "right"):
        hand: list[Float64[ndarray, "3"]] = [joint(joints, name) for name in hand_names(side)]
        shown: list[bool] = [visible(point) for point in hand]
        edges: list[tuple[int, int]] = [(0 if part == 0 else 4 * finger + part, 4 * finger + part + 1) for finger in range(5) for part in range(4)]
        for index, (a, b) in enumerate(edges):
            if shown[a] and shown[b]:
                red, green, blue = colorsys.hsv_to_rgb(index / len(edges), 1.0, 1.0)
                (x0, y0), (x1, y1) = project(hand[a]), project(hand[b])
                cv2.line(canvas, (int(x0), int(y0)), (int(x1), int(y1)), (int(red * 255), int(green * 255), int(blue * 255)), max(1, round(2 * unit)))
        for point, seen in zip(hand, shown, strict=True):
            if seen:
                x, y = project(point)
                cv2.circle(canvas, (int(x), int(y)), max(1, round(3 * unit)), (0, 0, 255), -1)
    return canvas


class Turntable(NamedTuple):
    """The two control videos."""

    depth: UInt8[Tensor, "n 3 h w"]
    """Near is bright, the background black."""
    skeleton: UInt8[Tensor, "n 3 h w"]


class Stage:
    """A body in front of the camera of the canvas."""

    def __init__(self, body: Body, size: tuple[int, int]) -> None:
        """Set the scene for a canvas of ``size`` (width, height)."""
        import open3d as o3d

        self.width, self.height = size
        vertices: Float64[ndarray, "v 3"] = body.vertices.astype(np.float64)
        triangles: Float64[ndarray, "f 3 3"] = vertices[body.faces]
        area: Float64[ndarray, "f"] = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
        middle: float = float((triangles.mean(axis=1)[:, 2] * area).sum() / area.sum())
        self.axis: Float64[ndarray, "3"] = np.array([0.0, 0.0, middle * BACK])
        shift: Float64[ndarray, "3"] = np.array([0.0, 0.0, middle * (BACK - 1)])
        self.vertices: Float64[ndarray, "v 3"] = vertices + shift
        self.joints: Float64[ndarray, "70 3"] = body.joints.astype(np.float64) + shift
        self.focal: float = body.focal_px * BACK
        self.faces: Any = o3d.core.Tensor(body.faces.astype(np.uint32))
        rays: Float32[ndarray, "h w 6"] = np.zeros((self.height, self.width, 6), dtype=np.float32)
        rays[..., 3] = (np.arange(self.width) + 0.5 - self.width / 2)[None] / self.focal
        rays[..., 4] = (np.arange(self.height) + 0.5 - self.height / 2)[:, None] / self.focal
        rays[..., 5] = 1.0  # so that the hit distance is the depth
        self.down: Float32[ndarray, "h w"] = rays[..., 4].copy()
        """How far a ray goes down for each metre of depth."""
        self.rays: Any = o3d.core.Tensor(rays)

    def turned(self, points: Float64[ndarray, "p 3"], turn: float) -> Float64[ndarray, "p 3"]:
        """The points after ``turn`` turns. The front goes to the right of the picture, so the person's right side comes first, as in the prompt."""
        angle: float = -2 * math.pi * turn
        cos, sin = math.cos(angle), math.sin(angle)
        return (points - self.axis) @ np.array([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]]).T + self.axis

    def depth(self, turn: float, floor_y: float = math.inf) -> Float32[ndarray, "h w"]:
        """Metres from the camera, infinite beside the body and below the level ``floor_y``."""
        import open3d as o3d

        scene: Any = o3d.t.geometry.RaycastingScene(nthreads=THREADS)
        scene.add_triangles(o3d.core.Tensor(self.turned(self.vertices, turn).astype(np.float32)), self.faces)
        depth: Float32[ndarray, "h w"] = scene.cast_rays(self.rays)["t_hit"].numpy()
        return np.where(np.isfinite(depth) & (depth * self.down <= floor_y), depth, np.float32(np.inf))

    def floor(self, outline: Bool[ndarray, "h w"], mask: Bool[ndarray, "h w"]) -> float:
        """The level at which the body ends: that of the person's lowest pixel if the photo cuts the legs off, else none.

        It is a level plane, so it turns into itself.
        """
        person, body = (np.nonzero(shape.any(axis=1))[0] for shape in (mask, outline))
        if body.max() - person.max() <= CUT_BELOW * (person.max() - person.min()):
            return math.inf
        return float((person.max() + 1 - self.height / 2) / self.focal * self.axis[2])

    def film(self, floor_y: float) -> Turntable:
        """One turn in ``NUM_FRAMES`` frames."""
        depths: Float32[ndarray, "n h w"] = np.empty((NUM_FRAMES, self.height, self.width), dtype=np.float32)
        film: Turntable = Turntable(*(torch.empty(NUM_FRAMES, 3, self.height, self.width, dtype=torch.uint8) for _ in range(2)))
        for index in range(NUM_FRAMES):
            turn: float = index / (NUM_FRAMES - 1)
            depths[index] = self.depth(turn, floor_y)
            skeleton: UInt8[ndarray, "h w 3"] = draw_skeleton(self.turned(self.joints, turn), depths[index], self.focal, floor_y)
            film.skeleton[index] = torch.from_numpy(skeleton).permute(2, 0, 1)
        near: float = float(depths.min())
        far: float = max(float(depth[np.isfinite(depth)].max()) for depth in depths)
        for index, depth in enumerate(depths):
            inverse: Float32[ndarray, "h w"] = (1 / depth - 1 / far) / (1 / near - 1 / far)
            grey: Float32[ndarray, "h w"] = np.where(np.isfinite(depth), 255 * (FAR_GREY + (1 - FAR_GREY) * inverse), 0)
            film.depth[index] = torch.from_numpy(grey.round().clip(0, 255).astype(np.uint8))
        return film
