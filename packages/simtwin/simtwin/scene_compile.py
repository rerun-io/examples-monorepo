"""Compile local meshes, refine horizontal poses and compare calibrated CPU views."""

import os
import subprocess
import tempfile
from dataclasses import dataclass, replace
from math import cos, sin
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from scipy.optimize import least_squares
from serde import serde
from serde.json import from_json, to_json

from simtwin.adapter_form_hoi import load_form_hoi_episode
from simtwin.types import CompiledObjectInstance, CompiledSceneManifest, RoomEvalReport, RoomInventory, load_json_record, save_json_record


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Spec:
    object_id: str
    design_id: str
    category: str
    pose_pos_m: tuple[float, float, float]
    yaw_rad: float
    movable: bool
    params: dict[str, Any]


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Specs:
    instances: tuple[Spec, ...]


@serde
@dataclass(frozen=True, slots=True)
class View:
    name: str
    transform: list[list[float]]
    intrinsics: tuple[float, float, float, float]


@serde
@dataclass(frozen=True, slots=True)
class Job:
    instances: tuple[Spec, ...]
    views: tuple[View, ...]
    audit: dict[str, str]


def merge_specs(root: Path) -> tuple[Spec, ...]:
    file = root / "scene_spec.json"
    paths = [root] if root.is_file() else [file] if file.exists() else sorted(root.glob("specs_*.json"))
    rows = tuple(s for p in paths for s in load_json_record(Specs, p).instances)
    if not rows or len({s.object_id for s in rows}) != len(rows):
        raise ValueError("Expected nonempty specs with unique instance IDs")
    if any(not s.object_id.isidentifier() or not s.design_id.isidentifier() for s in rows):
        raise ValueError("Invalid scene identifier")
    return rows


def refine(mesh: trimesh.Trimesh, points: np.ndarray, *, bounds: tuple[float, float, float] = (0.12, 0.12, 0.15)) -> np.ndarray:
    """Bounded point-to-plane ICP with Huber weights, rotating about local origin."""

    def inverse(delta):
        x, y, a = delta
        return (points - [x, y, 0]) @ np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])

    delta = np.zeros(3)
    limit = np.array(bounds)
    query = trimesh.proximity.ProximityQuery(mesh)
    before = np.inf
    for i in range(8):
        targets, dist, index = query.on_surface(inverse(delta))
        if i == 0:
            before = dist.mean()
        normals = mesh.face_normals[index]

        def residual(d, t=targets, n=normals):
            return ((inverse(d) - t) * n).sum(1)

        fit = least_squares(residual, delta, bounds=(-limit, limit), loss="huber", f_scale=0.02)
        change = np.linalg.norm(delta - fit.x)
        delta = fit.x
        if change < 0.0002:
            break
    after = query.on_surface(inverse(delta))[1].mean()
    print(f"mean surface distance {before:.5f} -> {min(before, after):.5f} m")
    return delta if after < before else np.zeros(3)


def scores(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """RGB PSNR and mean channel SSIM using an 11-pixel Gaussian window."""
    a = a.astype(float)
    b = b.astype(float)

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)

    x, y = blur(a), blur(b)
    c, d = 2.55**2, 7.65**2
    index = (2 * x * y + c) * (2 * (blur(a * b) - x * y) + d) / ((x * x + y * y + c) * (blur(a * a + b * b) - x * x - y * y + d))
    return float(10 * np.log10(255**2 / max(1e-12, np.mean((a - b) ** 2)))), float(index.mean())


def depth_errors(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    valid = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b)
    return np.abs(a[valid] - b[valid])


def compile_scene(scene: Path, out: Path, evidence: Path, blender: Path) -> CompiledSceneManifest:
    from simtwin.room_textures import bake

    out = out.resolve()
    cv2.setNumThreads(2)
    for folder in ("meshes", "colliders", "renders"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    specs = merge_specs(scene)
    root = scene.parent if scene.is_file() else scene
    inventory = load_json_record(RoomInventory, evidence / "inventory.json")
    episode = load_form_hoi_episode(inventory.episode_id)
    views = []
    for cam in episode.cameras:
        k = cam.K
        views.append(
            View(
                cam.name,
                (episode.room_frame.room_T_world @ cam.world_T_cam).tolist(),
                (
                    float(k[0, 0] * 768 / cam.width),
                    float(k[1, 1] * 576 / cam.height),
                    float(k[0, 2] * 768 / cam.width),
                    float(k[1, 2] * 576 / cam.height),
                ),
            )
        )
    points = trimesh.load(evidence / "room_cloud.ply")
    if not isinstance(points, trimesh.points.PointCloud):
        raise ValueError("Expected room point cloud")
    cloud = np.asarray(points.vertices)
    bake(specs, views, evidence, out / "textures", cloud)
    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp) / "job.json"

        def launch(data: Job) -> None:
            job.write_text(to_json(data))
            subprocess.run(
                [
                    "nice",
                    "-n",
                    "10",
                    str(blender),
                    "--background",
                    "--factory-startup",
                    "-t",
                    "2",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(Path(__file__).with_name("_blender_compile.py")),
                    "--",
                    str(root.resolve()),
                    str(out),
                    str(job),
                ],
                check=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2"),
            )

        launch(Job(specs, (), {}))
        records = from_json(list[CompiledObjectInstance], job.read_text())
        aligned = []
        instances = []
        vertices = []
        for obj, s in zip(records, specs, strict=True):
            for path in obj.collider_mesh_paths:
                hull = trimesh.load_mesh(path).convex_hull
                if not hull.is_volume or not hull.is_convex:
                    raise ValueError(path)
                hull.export(path)
            mesh = trimesh.load_mesh(obj.visual_mesh_path)
            mesh.apply_transform(trimesh.transformations.rotation_matrix(s.yaw_rad, [0, 0, 1]))
            # Keep calibrated support surfaces and their loads in the same frame.
            if s.movable and s.design_id in ("camera_tripod", "white_board"):
                local = cloud - s.pose_pos_m
                low, high = mesh.bounds
                near = local[((local > low - [0.12, 0.12, -0.025]) & (local < high + [0.12, 0.12, 0.04])).all(1)]
                if len(near) > 40:
                    print(s.object_id, flush=True)
                    dx, dy, da = refine(mesh, near[np.linspace(0, len(near) - 1, min(500, len(near)), dtype=int)])
                    x, y, z = s.pose_pos_m
                    s = replace(s, pose_pos_m=(float(x + dx), float(y + dy), z), yaw_rad=float(s.yaw_rad + da))
                    mesh.apply_transform(trimesh.transformations.rotation_matrix(da, [0, 0, 1]))
            aligned.append(s)
            vertices.append(mesh.vertices + s.pose_pos_m)
            instances.append(
                replace(
                    obj,
                    visual_mesh_path=str(Path(obj.visual_mesh_path).relative_to(out)),
                    collider_mesh_paths=tuple(str(Path(p).relative_to(out)) for p in obj.collider_mesh_paths),
                    pose_pos_m=s.pose_pos_m,
                    pose_quat_wxyz=(cos(s.yaw_rad / 2), 0.0, 0.0, sin(s.yaw_rad / 2)),
                )
            )
        renders = {name: f"renders/{name}.png" for name in [v.name for v in views] + ["overview"]}
        manifest = CompiledSceneManifest(inventory.episode_id, inventory.room_frame, tuple(instances), renders)
        save_json_record(manifest, out / "compiled_manifest.json")
        audit = {
            o.object_id: next(iter(o.crop_paths))
            for o in inventory.objects
            if (o.priority != "small" or o.design_id == "cardboard_box") and o.crop_paths and o.object_id in {s.object_id for s in specs}
        }
        launch(Job(tuple(aligned), tuple(views), audit))
        evaluate(manifest, views, cloud, np.vstack(vertices), evidence, out, job.parent)
        object_compare(inventory, audit, evidence, out / "renders")
    return manifest


def project(points: np.ndarray, view: View):
    """Project room points into the 192 by 144 depth buffer."""
    t = np.asarray(view.transform)
    x, y, z = ((points - t[:3, 3]) @ t[:3, :3]).T
    fx, fy, cx, cy = view.intrinsics
    u = np.floor((fx * x / np.maximum(z, 0.1) + cx) / 4).astype(int)
    v = np.floor((fy * y / np.maximum(z, 0.1) + cy) / 4).astype(int)
    valid = (z > 0.1) & (u >= 0) & (v >= 0) & (u < 192) & (v < 144)
    return valid, (v[valid], u[valid]), z[valid]


def evaluate(
    manifest: CompiledSceneManifest, views: list[View], cloud: np.ndarray, vertices: np.ndarray, evidence: Path, out: Path, tmp: Path
) -> None:
    errors = []
    medians: dict[str, float | None] = {}
    psnr: dict[str, float | None] = {}
    ssim: dict[str, float | None] = {}
    seen = np.zeros(len(vertices), bool)
    for view in views:
        name = view.name
        depth = np.fromfile(tmp / name, dtype=np.float32).reshape(144, 192)
        ref = np.full(depth.shape, np.inf)
        _, pixels, z = project(cloud, view)
        np.minimum.at(ref, pixels, z)
        diff = depth_errors(depth, ref)
        errors.append(diff)
        medians[name] = float(np.median(diff)) if diff.size else None
        mask, pixels, z = project(vertices, view)
        seen[mask] |= np.abs(depth[pixels] - z) < 0.05
        plate = cv2.imread(str(evidence / "plates" / f"{name}.png"))
        render = cv2.imread(str(out / manifest.render_paths[name]))
        if plate is None or render is None:
            raise ValueError(f"Missing image for {name}")
        plate = cv2.resize(plate, (768, 576), interpolation=cv2.INTER_AREA)
        # Report exposure and color bias without changing the scored pixels.
        bias_rgb = (render.mean(axis=(0, 1)) - plate.mean(axis=(0, 1)))[::-1]
        print(f"{name} mean sRGB difference (render minus plate) {bias_rgb.round(1)}")
        psnr[name], ssim[name] = scores(plate, render)
    all_errors = np.concatenate(errors)
    report = RoomEvalReport(
        manifest.episode_id,
        sum(o.design_id != "room_shell" for o in manifest.instances),
        sum(len(o.joints) for o in manifest.instances),
        float(np.median(all_errors)) if all_errors.size else None,
        float(all_errors.mean()) if all_errors.size else None,
        float(100 * np.mean(all_errors <= 0.05)) if all_errors.size else None,
        medians,
        psnr,
        ssim,
        float(seen.mean()),
        f"Nearest fused cloud vs mesh Z on {len(all_errors)} shared valid pixels at 192x144. Visibility counts exported vertices within 5 cm of mesh Z. Unmodeled details include floor cables, wall switches, blue door sign and loose papers.",
    )
    save_json_record(report, out / "room_eval.json")


def object_compare(inventory: RoomInventory, audit: dict[str, str], evidence: Path, renders: Path) -> None:
    """Pair capture crops with isolated off-axis Cycles renders from the same camera."""
    if not audit:
        return
    grid = np.full((((len(audit) + 2) // 3) * 248, 3 * 440, 3), 245, np.uint8)
    crops = {o.object_id: o.crop_paths for o in inventory.objects}
    for i, (name, view) in enumerate(audit.items()):
        x, y = i % 3 * 440, i // 3 * 248
        cv2.putText(grid, f"{name} / {view}", (x + 6, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 30), 1, cv2.LINE_AA)
        for j, path in enumerate((evidence / crops[name][view], renders / f"{name}.png")):
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED if j else cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(path)
            if image.ndim == 3 and image.shape[2] == 4:
                alpha = image[:, :, 3:].astype(np.float32) / 255
                image = (image[:, :, :3] * alpha + 220 * (1 - alpha)).astype(np.uint8)
            scale = 212 / max(image.shape[:2])
            tile = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            h, w = tile.shape[:2]
            left = x + 220 * j + (220 - w) // 2
            top = y + 28 + (220 - h) // 2
            grid[top : top + h, left : left + w] = tile
    if not cv2.imwrite(str(renders / "object_compare.png"), grid):
        raise OSError("Cannot write audit grid")
