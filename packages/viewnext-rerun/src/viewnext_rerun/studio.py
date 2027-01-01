"""Convert studio templates (`<name>.pctool.json`) into /v1/generate requests (OpenCV c2w in metres)."""

import base64
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
from jaxtyping import Float64

from viewnext_rerun.records import CameraInput, CamerasPayload, CameraTargets, KeyframePose, TargetPath

DEFAULT_PORT: int = 7871
Mode: TypeAlias = Literal["image", "video"]
Pose: TypeAlias = dict[str, Any]
GEOMETRY_MODELS: tuple[str, ...] = ("dmap", "loopmap", "mapanything")
"""The monopriors multi-view backends that the studio offers for several photos, in the order it shows them. Everything else
about them comes from monopriors. Its `vggt` and `g3t` are not here: "Make all views agree" sends up to 32 views, for which
they need more GPU memory than the render model can give up on a 32 GB card, and their cameras are less accurate than LoopMap's."""

FLIP: Float64[np.ndarray, "4 4"] = np.diag([1.0, -1.0, -1.0, 1.0])
ASPECTS: dict[str, tuple[int, int]] = {"16:9": (1280, 720), "9:16": (720, 1280), "4:3": (1024, 768), "3:4": (768, 1024), "1:1": (1024, 1024)}
MIN_FRAMES: int = 22
MAX_FRAMES: int = 145
MIN_VIEWS: int = 6
MAX_VIEWS: int = 16
MAX_REFS: int = 8
FPS: int = 24
CANVASES: dict[str, tuple[int, int]] = {"16:9": (1376, 768), "9:16": (768, 1376), "4:3": (1024, 768), "3:4": (768, 1024), "1:1": (768, 768)}
"""``width, height`` of the model's own pictures at 768p (``viewnext.cameras.CANVASES``): a photo of this size is neither cropped nor scaled."""
ARC_LENGTH_DIVISIONS: int = 200
CONVENTION: str = "OpenCV c2w (x right, y down, z forward); world = the first input view's camera frame; metres (MoGe metric scale)"


def photo_bytes(view: dict[str, Any]) -> bytes:
    """The encoded photo of a project view."""
    return base64.b64decode(view["dataURL"].split(",", 1)[1])


def watermark_box(canvas_wh: tuple[int, int]) -> tuple[int, int, int, int]:
    """``x0, y0, x1, y1`` of the white mark that the Space draws on every view of a 768p canvas: no use of a view may read these pixels."""
    return 23, canvas_wh[1] - 60, 249, canvas_wh[1] - 23


def js_round(x: float) -> int:
    return math.floor(x + 0.5)


@dataclass(frozen=True, slots=True)
class StudioRequest:
    images: list[bytes]
    """The visible input photos, as the template stores them."""
    cameras: CamerasPayload
    aspect_ratio: str


class CatmullRomCurve3:
    """three.js CatmullRomCurve3(points, closed=false, 'centripetal')."""

    def __init__(self, points: Float64[np.ndarray, "n 3"]) -> None:
        self.points: Float64[np.ndarray, "n 3"] = np.asarray(points, np.float64)
        self._lengths: Float64[np.ndarray, "d"] | None = None

    def point(self, t: float) -> Float64[np.ndarray, "3"]:
        points, count = self.points, len(self.points)
        p: float = (count - 1) * t
        seg: int = math.floor(p)
        w: float = p - seg
        if w == 0 and seg == count - 1:
            seg, w = count - 2, 1.0
        last: Float64[np.ndarray, "3"] = points[-1] + (points[-1] - points[-2])
        p0 = points[seg - 1] if seg > 0 else (last if count == 2 else points[0] + (points[0] - points[1]))
        p1, p2 = points[seg], points[seg + 1]
        p3 = points[seg + 2] if seg + 2 < count else last
        dt0, dt1, dt2 = (float(np.sum((b - a) ** 2)) ** 0.25 for a, b in ((p0, p1), (p1, p2), (p2, p3)))
        dt1 = dt1 if dt1 >= 1e-4 else 1.0
        dt0 = dt0 if dt0 >= 1e-4 else dt1
        dt2 = dt2 if dt2 >= 1e-4 else dt1
        t1 = ((p1 - p0) / dt0 - (p2 - p0) / (dt0 + dt1) + (p2 - p1) / dt1) * dt1
        t2 = ((p2 - p1) / dt1 - (p3 - p1) / (dt1 + dt2) + (p3 - p2) / dt2) * dt1
        return p1 + t1 * w + (-3 * p1 + 3 * p2 - 2 * t1 - t2) * w**2 + (2 * p1 - 2 * p2 + t1 + t2) * w**3

    def lengths(self) -> Float64[np.ndarray, "d"]:
        if self._lengths is None:
            samples = np.stack([self.point(p / ARC_LENGTH_DIVISIONS) for p in range(ARC_LENGTH_DIVISIONS + 1)])
            self._lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(samples, axis=0), axis=1))])
        return self._lengths

    def u_to_t(self, u: float) -> float:
        lengths = self.lengths()
        count, target, low, high = len(lengths), u * lengths[-1], 0, len(lengths) - 1
        while low <= high:
            i = (low + high) // 2
            if lengths[i] < target:
                low = i + 1
            elif lengths[i] > target:
                high = i - 1
            else:
                return i / (count - 1)
        return (high + (target - lengths[high]) / (lengths[high + 1] - lengths[high])) / (count - 1)


def as_pose(key: dict[str, Any]) -> Pose:
    return {"position": np.asarray(key["position"], np.float64), "quaternion": np.asarray(key["quaternion"], np.float64), "fov": float(key["fov"])}


def interpolate(keys: list[dict[str, Any]], n: int) -> tuple[list[Pose], list[int]]:
    poses: list[Pose] = [as_pose(k) for k in keys]
    if not poses:
        return [], []
    if len(poses) == 1:
        return [dict(poses[0]) for _ in range(n)], [0]
    count: int = len(poses)
    curve = CatmullRomCurve3(np.stack([p["position"] for p in poses]))
    quats: list[Float64[np.ndarray, "4"]] = [p["quaternion"].copy() for p in poses]
    for i in range(1, count):
        if float(np.dot(quats[i], quats[i - 1])) < 0:
            quats[i] = -quats[i]
    # Uniform Catmull-Rom on the quaternion components, then normalised; the end keys are repeated as outer control points.
    padded: list[Float64[np.ndarray, "4"]] = [quats[0], *quats, quats[-1]]
    frames: list[Pose] = []
    for f in range(n):
        t: float = curve.u_to_t(0.0 if n == 1 else f / (n - 1))
        seg: int = min(math.floor(t * (count - 1)), count - 2)
        loc: float = t * (count - 1) - seg
        a, b, c, d = padded[seg : seg + 4]
        q = 0.5 * (2 * b + (c - a) * loc + (2 * a - 5 * b + 4 * c - d) * loc**2 + (3 * b - a - 3 * c + d) * loc**3)
        frames.append({"position": curve.point(t), "quaternion": q / np.linalg.norm(q), "fov": (1 - loc) * poses[seg]["fov"] + loc * poses[seg + 1]["fov"]})
    lengths = curve.lengths()
    divisions, total = len(lengths) - 1, float(lengths[-1]) or 1.0
    key_frames: list[int] = []
    for i in range(count):
        pos: float = i / (count - 1) * divisions
        idx: int = min(math.floor(pos), divisions - 1)
        frac: float = pos - idx
        arc: float = lengths[idx] * (1.0 - frac) + lengths[idx + 1] * frac
        key_frames.append(js_round(arc / total * (n - 1)))
    return frames, key_frames


def image_targets(keys: list[dict[str, Any]], frames: list[Pose], key_frames: list[int], min_views: int = MIN_VIEWS) -> list[Pose]:
    poses: list[Pose] = [as_pose(k) for k in keys]
    if len(poses) >= min_views or len(frames) < 2:
        return poses
    chosen: list[int] = sorted(set(key_frames))
    while len(chosen) < min_views:
        best: int = max(range(max(1, len(chosen) - 1)), key=lambda i: chosen[i + 1] - chosen[i] if i + 1 < len(chosen) else -1)
        if chosen[best + 1] - chosen[best] < 2:
            break
        chosen.insert(best + 1, js_round((chosen[best] + chosen[best + 1]) / 2))
    return [poses[key_frames.index(f)] if f in key_frames else frames[f] for f in chosen]


def quaternion_matrix(quaternion: Float64[np.ndarray, "4"]) -> Float64[np.ndarray, "3 3"]:
    x, y, z, w = quaternion / np.linalg.norm(quaternion)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def cv_pose(position: Float64[np.ndarray, "3"], quaternion: Float64[np.ndarray, "4"]) -> Float64[np.ndarray, "4 4"]:
    pose: Float64[np.ndarray, "4 4"] = np.eye(4)
    pose[:3, :3], pose[:3, 3] = quaternion_matrix(quaternion), position
    return FLIP @ pose @ FLIP


def view_pose(elements: list[float | int]) -> Float64[np.ndarray, "4 4"]:
    m: Float64[np.ndarray, "4 4"] = np.asarray(elements, np.float64).reshape(4, 4).T
    scale: Float64[np.ndarray, "3"] = np.linalg.norm(m[:3, :3], axis=0)
    if np.linalg.det(m[:3, :3]) < 0:
        scale[0] = -scale[0]
    m[:3, :3] /= scale
    return FLIP @ m @ FLIP


def intrinsics(vfov_deg: float, width: int, height: int) -> list[list[float]]:
    f: float = height / 2 / math.tan(math.radians(vfov_deg) / 2)
    return [[f, 0.0, width / 2], [0.0, f, height / 2], [0.0, 0.0, 1.0]]


def rows(matrix: Float64[np.ndarray, "4 4"]) -> list[list[float]]:
    return np.asarray(matrix, np.float64).tolist()


def studio_request(project: dict[str, Any], mode: Mode, count: int | None = None) -> StudioRequest:
    settings: dict[str, Any] = project.get("settings", {})
    if settings.get("faceForward"):
        raise NotImplementedError("faceForward paths are not ported")
    keys: list[dict[str, Any]] = project["keys"]
    if count is None:
        count = int(settings.get("frames") or 97) if mode == "video" else max(MIN_VIEWS, len(keys))
    if mode == "video":
        if not MIN_FRAMES <= count <= MAX_FRAMES:
            raise ValueError(f"videos have {MIN_FRAMES} to {MAX_FRAMES} frames")
        targets, _ = interpolate(keys, count)
    else:
        if not MIN_VIEWS <= count <= MAX_VIEWS or len(keys) > count:
            raise ValueError(f"image mode renders {MIN_VIEWS} to {MAX_VIEWS} views, at least one per keyframe")
        path, key_frames = interpolate(keys, min(MAX_FRAMES, max(MIN_FRAMES, int(settings.get("frames") or 97))))
        targets = image_targets(keys, path, key_frames, min_views=count)
    aspect: str = settings.get("aspect", "4:3")
    width, height = ASPECTS[aspect]
    views: list[dict[str, Any]] = project["views"]
    chosen: list[int] = [i for i, v in enumerate(views) if v.get("visible", True)]
    if len(chosen) > MAX_REFS:
        raise NotImplementedError(f"more than {MAX_REFS} visible views: the studio's nearest-view choice is not ported")
    inputs: list[CameraInput] = [
        CameraInput(
            image=f"inputs/{i:02d}.png", name=v["name"], c2w=rows(view_pose(v["c2w"])), K=[[float(x) for x in row] for row in v["header"]["K"]],
            width=v["header"]["width"], height=v["header"]["height"], scale=None if v.get("scale") is None else float(v["scale"]), model=v["header"].get("model"),
        )
        for i, v in enumerate(views)
    ]
    path = TargetPath(
        kind="views", width=width, height=height,
        c2w=[rows(cv_pose(t["position"], t["quaternion"])) for t in targets],
        K=[intrinsics(t["fov"], width, height) for t in targets],
        guide=[f"guide/{i:04d}.png" for i in range(len(targets))],
    )
    keyframes: list[KeyframePose] = [KeyframePose(c2w=rows(cv_pose(p["position"], p["quaternion"])), vfov=p["fov"]) for p in map(as_pose, keys)]
    cameras = CamerasPayload(convention=CONVENTION, fps=FPS, inputs=[inputs[i] for i in chosen], targets=CameraTargets(path=path), keyframes=keyframes)
    return StudioRequest(images=[photo_bytes(views[i]) for i in chosen], cameras=cameras, aspect_ratio=aspect)


def space_dir() -> Path:
    return Path(sys.prefix) / "share" / "viewnext-space"
