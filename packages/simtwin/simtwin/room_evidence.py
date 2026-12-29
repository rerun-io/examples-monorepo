"""Reconstruct the main FORM-HOI lab and measure camera and background reuse."""

import subprocess
import warnings
from collections import Counter
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import Float32, Float64, UInt8
from numpy import ndarray
from scipy.spatial import cKDTree  # pyrefly: ignore[missing-module-attribute]  # Compiled SciPy export.

from simtwin.adapter_form_hoi import (
    FormHoiEpisodeData,
    iter_depth_frames_m,
    iter_rgb_frames,
    load_form_hoi_episode,
    read_form_hoi_cameras,
    read_form_hoi_metadata,
    read_h5_masks,
)
from simtwin.coords import depth_k_from_rgb_k
from simtwin.types import ObjectInventoryItem, PlaneFit, RoomInventory, RoomPlanes, RoomSharingReport, SurfaceOrigin, save_json_record

Depth = Float32[ndarray, "h w"]
RGB = UInt8[ndarray, "H W 3"]


def fuse_depth(stack: Float32[ndarray, "t h w"]) -> tuple[Depth, Depth]:
    valid = np.where((stack > 0) & (stack < 12), stack, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(valid, axis=0), np.nanstd(valid, axis=0)


def masks(e: FormHoiEpisodeData, v: str, ids: list[int]) -> dict[int, UInt8[ndarray, "H W"]]:
    h = read_h5_masks(e.human_mask_path(v), ids)
    o = read_h5_masks(e.object_mask_path(v), ids)
    return {i: cv2.dilate((h[i] | o[i]).astype(np.uint8), np.ones((27, 27), np.uint8)) for i in ids}


def fuse(e: FormHoiEpisodeData, v: str, count: int) -> tuple[RGB, Depth, Depth]:
    ids = np.linspace(0, e.frame_count - 1, count, dtype=int).tolist()
    excluded = masks(e, v, ids)
    frames = np.stack([rgb for _, rgb in iter_rgb_frames(e.video_path(v), set(ids))])
    mask = np.stack(list(excluded.values()))
    if len(frames) != count:
        raise ValueError(v)
    plate = fuse_rgb(frames, mask)
    print(v, "fill", 1 - mask.all(axis=0).mean(), flush=True)
    depths = []
    for i, d in iter_depth_frames_m(e.depth_mkv_path(v), set(ids)):
        d[cv2.resize(excluded[i], d.shape[::-1], interpolation=cv2.INTER_AREA) > 0] = np.nan
        depths.append(d)
    depth, std = fuse_depth(np.stack(depths))
    print(v, np.isfinite(depth).mean(), np.nanmedian(std), flush=True)
    return plate, depth, std


Points = Float64[ndarray, "n 3"]
Views = dict[str, tuple[RGB, Depth, Depth]]


Poses = Float64[ndarray, "4 4 4"]


def align_rig(reference: Poses, source: Poses) -> Poses:
    """Fit centres and symmetric unit axis endpoints with a proper rotation."""
    a, b = reference[:, :3, 3], source[:, :3, 3]
    covariance = 7 * (b - b.mean(0)).T @ (a - a.mean(0)) + 2 * (source[:, :3, :3] @ reference[:, :3, :3].transpose(0, 2, 1)).sum(0)
    u, _, vt = np.linalg.svd(covariance)
    transform = np.eye(4)
    rotation = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    transform[:3, :3] = rotation
    transform[:3, 3] = a.mean(0) - rotation @ b.mean(0)
    return transform @ source


def sharing(e: FormHoiEpisodeData, data: Views, out: Path, inventory_record: RoomInventory, shell_record: RoomPlanes) -> RoomSharingReport:
    roots = sorted(p.parent for p in e.root.parent.glob("*/hoi_metadata.yaml"))
    rigs: Counter[str] = Counter()
    cal: Counter[str] = Counter()
    distances = []
    residuals = []
    dates: dict[str, Path] = {}
    matches = 0
    ref = np.stack([c.world_T_cam for c in e.cameras])
    for root in roots:
        m = read_form_hoi_metadata(root)
        rigs[m.rig_name] += 1
        cal[m.calib_seq_name] += 1
        if m.calib_seq_name != e.metadata.calib_seq_name:
            dates.setdefault(m.calib_seq_name[:10], root)
        cameras = read_form_hoi_cameras(root / "edex")
        if [c.name for c in cameras] != [c.name for c in e.cameras]:
            raise ValueError(root)
        poses = np.stack([c.world_T_cam for c in cameras])
        distances.append(float(np.linalg.norm((ref - poses)[:, :3, 3], axis=1).max()))
        matches += int(
            distances[-1] <= 0.02 and all(np.trace(a[:3, :3].T @ b[:3, :3]) >= 1 + 2 * np.cos(np.deg2rad(1)) for a, b in zip(ref, poses, strict=True))
        )
        residuals.append(float(np.linalg.norm((ref - align_rig(ref, poses))[:, :3, 3], axis=1).max()))
    counts = [sum(x <= t for x in residuals) for t in (0.02, 0.05)]
    print(len(roots), matches, counts, len(dates), flush=True)
    selected = [dates[sorted(dates)[i]] for i in np.linspace(0, len(dates) - 1, min(30, len(dates)), dtype=int)]
    scores = []
    panels = []
    changes: dict[str, list[str]] = {o.object_id: [] for o in inventory_record.objects}
    changes.update({plane.name: [] for plane in shell_record.planes})
    stable: Counter[str] = Counter()
    rows = []
    plates = {v: cv2.resize(rgb, d.shape[::-1], interpolation=cv2.INTER_AREA) for v, (rgb, d, _) in data.items()}
    for index, root in enumerate(selected):
        sample = load_form_hoi_episode(root.name, e.root.parent)
        aligned = align_rig(ref, np.stack([c.world_T_cam for c in sample.cameras]))
        errors = []
        regions: dict[str, list[Depth]] = {name: [] for name in changes}
        for c, pose in zip(e.cameras, aligned, strict=True):
            v = c.name
            other = dict(front="back", back="front", left="right", right="left")[v]
            _, depth, std = data[v]
            _, rgb = next(iter_rgb_frames(sample.video_path(v), {0}))
            _, d = next(iter_depth_frames_m(sample.depth_mkv_path(v), {0}))
            size = d.shape[::-1]
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            d[cv2.resize(masks(sample, v, [0])[0], size, interpolation=cv2.INTER_AREA) > 0] = np.nan
            y, x = np.where((std < 0.06) & (depth > 0.25) & (depth < 10))
            xyz = (np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(depth_k_from_rgb_k(c.K)).T) * depth[y, x, None]
            relative = np.linalg.inv(pose) @ c.world_T_cam
            target = xyz @ relative[:3, :3].T + relative[:3, 3]
            uvz = target @ depth_k_from_rgb_k(sample.camera_by_name(v).K).T
            u, w = np.rint(uvz[:, :2] / uvz[:, 2:]).astype(int).T
            inside = (u >= 0) & (u < size[0]) & (w >= 0) & (w < size[1]) & (target[:, 2] > 0)
            u, w = u.clip(0, size[0] - 1), w.clip(0, size[1] - 1)
            zs = np.stack([depth[y, x], target[:, 2], data[other][1][y, x], depth[y, -1 - x], d[y, x], d[w, u]])
            valid = inside & ((zs > 0.25) & (zs < 10)).all(0)
            colors = np.stack([plates[v][y, x], plates[v][y, x], plates[other][y, x], plates[v][y, -1 - x]])
            mae = np.abs(colors.astype(np.float32) - np.stack([rgb[y, x], rgb[w, u], rgb[y, x], rgb[y, x]])).mean(2)
            dz = zs[[4, 5, 4, 4]] - zs[:4]
            if not valid.any():
                raise ValueError((root, v, "no common depth support"))
            errors.append(np.stack([mae[:, valid].mean(1), 100 * np.median(abs(dz[:, valid]), axis=1)]))
            t = e.room_frame.to_room_pose(c.world_T_cam)
            room = xyz @ t[:3, :3].T + t[:3, 3]
            visible = inside & (d[w, u] > 0.25) & (d[w, u] < 10)
            for plane in shell_record.planes:
                hit = visible & (abs(room @ np.asarray(plane.normal) + plane.offset) < 0.05)
                regions[plane.name].append(np.column_stack((mae[1, hit], dz[1, hit])).astype(np.float32))
            for obj in inventory_record.objects:
                if v in obj.visible_views:
                    hit = visible & ((room >= np.array(obj.bbox_min_m) - 0.05) & (room <= np.array(obj.bbox_max_m) + 0.05)).all(1)
                    regions[obj.object_id].append(np.column_stack((mae[1, hit], dz[1, hit])).astype(np.float32))
            if v == "front" and index in np.linspace(0, len(selected) - 1, 4, dtype=int):
                warped = np.zeros_like(plates[v])
                warped[y[visible], x[visible]] = rgb[w[visible], u[visible]]
                diff = np.zeros_like(warped)
                diff[y[visible], x[visible], 0] = np.clip(mae[1, visible] * 4, 0, 255).astype(np.uint8)
                diff[y[visible], x[visible], 1] = (abs(dz[1, visible]) > 0.2) * 220
                panels.append((root.name[:10], warped, diff))
        scores.append(np.mean(errors, axis=0))
        details = []
        for name, parts in regions.items():
            values = np.concatenate(parts)
            if len(values) < 100:
                continue
            color, delta = values.T
            fraction = float(((delta > 0.2) & (color > 20)).mean())
            if np.median(abs(delta)) < 0.10:
                stable[name] += 1
            if fraction >= 0.25:
                changes[name].append(root.name[:10])
            details.append(f"{name} {len(values)} {color.mean():.1f} {np.median(abs(delta)) * 100:.1f} {fraction:.3f}")
        rows.append(f"{root.name} {np.round(scores[-1], 2).tolist()} " + ", ".join(details))
        print(root.name, scores[-1], flush=True)
    metrics = np.stack(scores)
    similar = int(((metrics[:, 0, 1] < 20) & (metrics[:, 1, 1] < 5)).sum())
    draw_proof(out, plates["front"], panels, metrics)
    fixed = [name for name in changes if not changes[name] and stable[name] >= 0.8 * len(scores)]
    uncertain = [name for name in changes if not changes[name] and name not in fixed]
    summary = (
        f"{len(cal)} calibrations. Kabsch centres plus +/-1 m axes, max centre residual <=2/5 cm {counts} of {len(roots)} (position only, worst {max(residuals) * 1000:.2f} mm). "
        f"First episode per calibration day, evenly spaced day ranks excluding reference calibration. Frame zero vs stable reference depth (SD <6 cm), "
        "foreground masked. Raw pixels, aligned nearest 3D reprojection, opposite plate, mirrored plate. Common valid support per view. "
        f"Median across episodes of four-view means [RGB MAE /255, median absolute Z cm] {np.round(np.median(metrics, axis=0), 3).tolist()}. "
        f"{similar}/{len(scores)} aligned RGB <20 and Z <5 cm. "
        f"Stable geometry (median Z error <10 cm on >=80% of sample, no displacement flags) {fixed}. Inconclusive {uncertain}. Plane regions within 5 cm of fitted plane. "
        f"Possible displacement dates (>=25% of >=100 reference surface pixels in inventory AABB padded 5 cm recede >20 cm with RGB error >20, pooled visible views). {changes}. "
        "Empty lists do not establish immobility. Per episode metrics then object, pixels, RGB MAE, median absolute Z cm, displaced fraction.\n"
        + "\n".join(rows)
    )
    return RoomSharingReport(
        len(roots),
        rigs[e.metadata.rig_name],
        cal[e.metadata.calib_seq_name],
        matches,
        similar,
        len(scores),
        dict(rigs),
        dict(cal),
        float(np.median(distances)),
        summary,
    )


def remove_bystanders(data: Views) -> None:
    """Main episode only. Two stationary people at the far workstation lack masks."""
    plate, d, s = data["right"]
    mask = np.zeros(d.shape, np.uint8)
    for poly in (
        [(278, 248), (287, 232), (301, 232), (302, 252), (316, 265), (306, 273), (299, 269), (305, 323), (283, 328)],
        [(307, 266), (311, 251), (325, 250), (329, 268), (336, 282), (329, 303), (313, 293)],
    ):
        cv2.fillPoly(mask, [np.array(poly, np.int32)], 1)
    d[mask > 0] = np.nan
    s[mask > 0] = np.nan
    plate[:] = cv2.inpaint(plate, cv2.resize(mask, plate.shape[1::-1], interpolation=cv2.INTER_NEAREST), 5, cv2.INPAINT_NS)


def cloud(e: FormHoiEpisodeData, data: Views, out: Path) -> tuple[Points, UInt8[ndarray, "n 3"]]:
    points = []
    colors = []
    for c in e.cameras:
        rgb, d, s = data[c.name]
        stable = (s < 0.06) & (d > 0.25) & (d < 10)
        print(c.name, "weak fraction", 1 - stable.mean())
        y, x = np.where(stable)
        rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(depth_k_from_rgb_k(c.K)).T
        t = e.room_frame.to_room_pose(c.world_T_cam)
        points.append((rays * d[y, x, None]) @ t[:3, :3].T + t[:3, 3])
        colors.append(cv2.resize(rgb, d.shape[::-1], interpolation=cv2.INTER_AREA)[y, x])
    xyz = np.concatenate(points)
    _, idx = np.unique(np.floor(xyz / 0.02).astype(np.int32), axis=0, return_index=True)
    p = xyz[idx]
    rgb = np.concatenate(colors)[idx]
    dist, neighbors = cKDTree(p).query(p, k=12)
    keep = (dist[:, -1] < 0.085) & (p[:, 2] > -0.05) & (p[:, 2] < 3.1)
    p, rgb = p[keep], rgb[keep]
    local = xyz[idx][neighbors[keep]]
    local -= local.mean(axis=1, keepdims=True)
    normals = np.linalg.eigh(local.transpose(0, 2, 1) @ local)[1][:, :, 0]
    normals[((p - [0, 0, 1.4]) * normals).sum(axis=1) > 0] *= -1
    fields = ["x", "y", "z", "nx", "ny", "nz", "red", "green", "blue"]
    records = np.empty(len(p), dtype=list(zip(fields, ["<f4"] * 6 + ["u1"] * 3, strict=True)))
    for name, col in zip(fields, np.column_stack((p, normals, rgb)).T, strict=True):
        records[name] = col
    with (out / "room_cloud.ply").open("wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(p)}\n".encode())
        for i, name in enumerate(fields):
            kind = "float" if i < 6 else "uchar"
            f.write(f"property {kind} {name}\n".encode())
        f.write(b"end_header\n")
        records.tofile(f)
    print(len(p), "floor median", np.median(p[np.abs(p[:, 2]) < 0.08, 2]))
    return p, rgb


def axes(yaw: float) -> Float64[ndarray, "3 3"]:
    a, b = np.cos(yaw), np.sin(yaw)
    return np.array([[a, -b, 0], [b, a, 0], [0, 0, 1]])


def shell(e: FormHoiEpisodeData, p: Points) -> RoomPlanes:
    walls = p[(p[:, 2] > 0.35) & (p[:, 2] < 2.55)][::3]

    def score(theta: float) -> float:
        q = walls @ axes(theta)
        return sum(float(np.histogram(col, 240, (-6, 6))[0].max()) for col in q[:, :2].T)

    yaw = float(max(np.arange(-0.785, 0.786, 0.005).tolist(), key=score))
    basis = axes(yaw)
    q = p @ basis

    def peak(axis: int, low: float, high: float) -> float:
        values = q[:, axis] if axis == 2 else (walls @ basis)[:, axis]
        h, edges = np.histogram(values, bins=round((high - low) / 0.04), range=(low, high))
        center = edges[h.argmax()] + 0.02
        return float(np.median(values[np.abs(values - center) < 0.08]))

    height = peak(2, 2.65, 3.0)
    curtain = peak(0, -3.7, -3.1)
    lo = [curtain - 0.3, peak(1, -4, -3.4), 0.0]
    hi = [peak(0, 4.4, 5.3), peak(1, 3.8, 4.35), height]
    corners = np.array(list(product(*zip(lo, hi, strict=True)))) @ basis.T
    planes = []
    for name, i, sign, value in [
        ("floor", 2, 1, 0.0),
        ("ceiling", 2, -1, height),
        ("wall_east", 0, -1, hi[0]),
        ("wall_west", 0, 1, lo[0]),
        ("wall_south", 1, 1, lo[1]),
        ("wall_north", 1, -1, hi[1]),
        ("curtain", 0, 1, curtain),
    ]:
        normal = basis[:, i] * sign
        face = corners @ basis
        face[:, i] = value
        face = face @ basis.T
        delta = q[:, i] - value
        good = (abs(delta) < 0.06) & np.all((q >= np.array(lo) - 0.08) & (q <= np.array(hi) + 0.08), axis=1)
        support = delta[good]
        note = "ground_plane.json" if name == "floor" else "Robust mode of stable stereo points, 6 cm residual gate."
        origin: SurfaceOrigin = "observed"
        if i != 2:
            cells = np.unique(np.floor(q[good][:, [1 - i, 2]] / 0.25), axis=0)
            coverage = len(cells) * 0.0625 / ((hi[1 - i] - lo[1 - i]) * height)
            note += f" Supported 25 cm cells cover approximately {coverage:.0%}. Extrapolated across weak stereo and occlusions."
            origin = "mixed"
        if name == "wall_west":
            note = "Glass hidden behind curtain. Assumed 30 cm setback. No direct fit."
            origin = "inferred"
            support = support[:0]
        planes.append(
            PlaneFit(
                name,
                tuple(normal.tolist()),
                -sign * value,
                len(support),
                float(np.sqrt(np.mean(support**2))) if len(support) else None,
                origin,
                tuple(face.min(0).tolist()),
                tuple(face.max(0).tolist()),
                note,
            )
        )
    return RoomPlanes(
        e.episode_id, e.room_frame.to_record(), yaw, height, tuple(np.r_[corners.min(0)[:2], corners.max(0)[:2]].tolist()), tuple(planes)
    )


# Manual landmarks measured on the four depth maps, in the lab's wall-aligned
# frame (0.738 radians). Center XY, bottom Z, dimensions, unobstructed views.
LANDMARKS = [
    ("whiteboard", 0.95, 3.02, 0, 1.28, 0.50, 1.75, "fl"),
    ("door", 4.18, 4.19, 0, 1.15, 0.22, 2.15, "f"),
    ("curtain", -3.36, 0, 0, 0.14, 7.35, 2.48, "bl"),
    ("wall_table", -0.5, 3.74, 0, 1.55, 0.7, 0.76, "fl"),
    ("wall_table", 1.14, 3.74, 0, 1.73, 0.7, 0.76, "fl"),
    ("wall_table", 0.89, -3.33, 0, 1.8, 0.78, 0.75, "br"),
    ("workstation_desk", 4.47, 0.66, 0, 1.0, 2.32, 0.82, "fr"),
    ("workstation_desk", 3.99, -0.94, 0, 1.95, 0.85, 0.86, "fr"),
    ("workstation_desk", 3.38, -3.37, 0, 2.57, 0.85, 0.76, "r"),
    ("drawer_credenza", 4.19, 2.21, 0, 0.78, 0.67, 0.75, "f"),
    ("office_chair", 3.92, 1.23, 0, 0.72, 0.74, 1.12, "fr"),
    ("office_chair", 3.39, -0.10, 0, 0.75, 0.76, 1.08, "fr"),
    ("office_chair", 4.06, -1.79, 0, 0.74, 0.74, 1.10, "r"),
    ("office_chair", 3.46, -2.72, 0, 0.71, 0.71, 1.09, "r"),
    ("wood_chair", 4.07, 2.81, 0, 0.57, 0.60, 0.91, "f"),
    ("white_board", -0.68, -3.58, 0, 0.91, 0.27, 1.28, "br"),
    ("white_board", -1.62, -3.58, 0, 0.88, 0.27, 1.28, "br"),
    ("camera_tripod", 2.06, 2.22, 0, 1.05, 1.05, 1.45, "f"),
    ("camera_tripod", -2.07, -2.21, 0, 1.05, 1.05, 1.45, "b"),
    ("camera_tripod", 2.01, -2.21, 0, 1.05, 1.05, 1.45, "r"),
    ("camera_tripod", -2.01, 2.21, 0, 1.05, 1.05, 1.45, "l"),
    ("wet_floor_sign", 1.63, 3.02, 0, 0.33, 0.31, 0.68, "fl"),
    ("cardboard_box", -0.84, 3.58, 0.76, 0.75, 0.49, 0.23, "fl"),
    ("cardboard_box", -0.05, 3.68, 0.76, 0.59, 0.52, 0.4, "fl"),
    ("cardboard_box", -0.70, 3.65, 0, 0.69, 0.56, 0.44, "fl"),
    ("cardboard_box", -0.02, 3.57, 0, 0.65, 0.63, 0.43, "fl"),
    ("monitor", 4.76, 0.78, 0.82, 0.17, 0.69, 0.54, "fr"),
    ("monitor", 4.95, -2.39, 0.8, 0.39, 0.72, 0.47, "r"),
    ("monitor", 2.77, -3.48, 0.76, 0.63, 0.16, 0.46, "r"),
    ("pc_tower", 1.28, -3.08, 0, 0.3, 0.53, 0.57, "br"),
    ("pc_tower", 4.01, 0.67, 0, 0.47, 0.27, 0.59, "fr"),
    ("dumbbell", 3.14, -0.69, 0.84, 0.19, 0.39, 0.15, "fr"),
    ("kettle", 0.54, -3.11, 0.75, 0.22, 0.23, 0.23, "br"),
    ("bowl", 0.24, -3.14, 0.75, 0.28, 0.28, 0.1, "br"),
    ("bowl", 4.68, -0.84, 0.86, 0.23, 0.23, 0.11, "f"),
    ("bottle", 0.75, -3.12, 0.75, 0.1, 0.1, 0.29, "br"),
    ("bottle", 4.66, -0.60, 0.86, 0.08, 0.08, 0.25, "f"),
]


def inventory(e: FormHoiEpisodeData, data: Views, out: Path, p: Points) -> RoomInventory:
    items = []
    counts: Counter[str] = Counter()
    basis = axes(0.738)
    tree = cKDTree(p)
    for design, x, y, z, w, d, h, views in LANDMARKS:
        counts[design] += 1
        key = f"{design}_{counts[design]:02}"
        center = np.array([x, y, z + h / 2]) @ basis.T
        dims = np.array([w, d, h])
        corners = center + (np.array(list(product([-0.5, 0.5], repeat=3))) * dims) @ basis.T
        if design == "camera_tripod":
            camera = e.camera_by_name(dict(f="back", b="front", l="right", r="left")[views])
            position = e.room_frame.to_room_pose(camera.world_T_cam)[:2, 3]
            corners[:, :2] += position - center[:2]
            center[:2] = position
        paths: dict[str, str] = {}
        for c in e.cameras:
            if c.name[0] not in views:
                continue
            t = e.room_frame.to_room_pose(c.world_T_cam)
            uvw = (corners - t[:3, 3]) @ t[:3, :3] @ c.K.T
            if uvw[:, 2].min() <= 0:
                continue
            uv = uvw[:, :2] / uvw[:, 2:]
            u0, v0 = np.maximum(np.floor(uv.min(0)).astype(int) - 8, 0)
            u1, v1 = np.minimum(np.ceil(uv.max(0)).astype(int) + 8, [c.width, c.height])
            if u0 >= u1 or v0 >= v1:
                continue
            crop = data[c.name][0][v0:v1, u0:u1, ::-1]
            path = f"crops/{key}_{c.name}.png"
            if not crop.any() or not cv2.imwrite(str(out / path), crop):
                raise ValueError(path)
            paths[c.name] = path
        if not paths:
            raise ValueError(key)
        near = p[tree.query_ball_point(center, np.linalg.norm(dims) / 2)]
        support = int(np.all(abs((near - center) @ basis) <= dims / 2, axis=1).sum())
        priority: Literal["large", "medium", "small"] = (
            "large" if design in {row[0] for row in LANDMARKS[:21]} else "medium" if h >= 0.35 else "small"
        )
        hint = {
            "door": "sliding panel",
            "drawer_credenza": "sliding drawers",
            "office_chair": "swivel and casters",
            "whiteboard": "casters",
            "curtain": "sliding fabric",
            "wet_floor_sign": "folding hinge",
        }.get(design, "")
        items.append(
            ObjectInventoryItem(
                key,
                design,
                design,
                priority,
                tuple(corners.min(0).tolist()),
                tuple(corners.max(0).tolist()),
                tuple(center.tolist()),
                0.738,
                tuple(paths),
                paths,
                "mixed" if support else "inferred",
                design not in ("door", "curtain"),
                hint,
                f"Manual footprint, {support} cloud points inside including adjacent surfaces. Hidden extents estimated.",
            )
        )
    return RoomInventory(
        e.episode_id,
        e.room_frame.to_record(),
        {v: f"plates/{v}.png" for v in data},
        "room_cloud.ply",
        "room_evidence.rrd",
        {v: float(np.isfinite(d).mean()) for v, (_, d, _) in data.items()},
        {v: float(np.nanmedian(s)) for v, (_, _, s) in data.items()},
        tuple(items),
    )


def export(e: FormHoiEpisodeData, data: Views, out: Path) -> None:
    remove_bystanders(data)
    xyz, rgb = cloud(e, data, out)
    room = shell(e, xyz)
    inv = inventory(e, data, out, xyz)
    save_json_record(room, out / "room_planes.json")
    save_json_record(inv, out / "inventory.json")
    with TemporaryDirectory(dir=out) as tmp:
        raw = Path(tmp) / "static.rrd"
        rec = rr.RecordingStream("simtwin_room_evidence")
        rec.save(raw)
        panels = [
            rrb.Grid(*(rrb.Spatial2DView(origin=f"/{group}/{v}", name=v) for v in data), name=title, grid_columns=2)
            for group, title in (("plates", "RGB"), ("depth", "Depth"), ("std", "Temporal deviation"))
        ]
        rec.send_blueprint(rrb.Blueprint(rrb.Horizontal(rrb.Spatial3DView(origin="/room", name="Room"), rrb.Tabs(*panels)), collapse_panels=True))
        rec.log("room", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rec.log("room/cloud", rr.Points3D(xyz, colors=rgb, radii=0.011), static=True)
        for v, (plate, d, std) in data.items():
            if not cv2.imwrite(str(out / inv.plate_paths[v]), plate[:, :, ::-1]):
                raise OSError(v)
            rec.log(f"plates/{v}", rr.Image(plate), static=True)
            rec.log(f"depth/{v}", rr.DepthImage(d, meter=1.0), static=True)
            rec.log(f"std/{v}", rr.DepthImage(std, meter=1.0), static=True)
        for item in inv.objects:
            size = np.subtract(item.bbox_max_m, item.bbox_min_m)
            rec.log(
                "room/boxes/" + item.object_id,
                rr.Boxes3D(centers=[item.center_m], sizes=[size], fill_mode=rr.components.FillMode.MajorWireframe),
                static=True,
            )
        rec.flush()
        rec.disconnect()
        subprocess.run(["rerun", "rrd", "optimize", "--output", str(out / inv.evidence_rrd_path), str(raw)], check=True)


def fuse_rgb(frames: UInt8[ndarray, "t H W 3"], mask: UInt8[ndarray, "t H W"]) -> RGB:
    """Sort excluded pixels to the end, select upper median of valid samples in strips."""
    plate = np.empty_like(frames[0])
    holes = mask.all(axis=0)
    for y in range(0, len(plate), 32):
        sl = slice(y, y + 32)
        values = frames[:, sl].copy()
        values[mask[:, sl] > 0] = 255
        values.sort(axis=0)
        idx = ((len(frames) - mask[:, sl].sum(axis=0)) // 2).astype(int)
        plate[sl] = np.take_along_axis(values, idx[None, ..., None], axis=0)[0]
    plate = cv2.inpaint(plate, holes.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return plate


def draw_proof(out: Path, plate: RGB, panels: list[tuple[str, RGB, RGB]], metrics: Float64[ndarray, "n 2 4"]) -> None:
    canvas = np.full((940, 1900, 3), 24, np.uint8)

    def label(x: int, y: int, s: str, scale: float = 0.65) -> None:
        cv2.putText(canvas, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 240, 240), 1, cv2.LINE_AA)

    label(
        20,
        36,
        "FORM-HOI    /    Front camera in reference coordinates                                      "
        + str(len(metrics))
        + " calibration days    /    four views",
        0.85,
    )
    for i, (date, frame, diff) in enumerate([("2026-02-20   /   reference", plate, plate), *panels]):
        x = 10 + 380 * i
        label(x, 79, date)
        canvas[92:362, x : x + 360] = cv2.resize(frame, (360, 270))
        if i:
            canvas[372:642, x : x + 360] = cv2.resize(diff, (360, 270))
    for i, line in enumerate(
        ["Masked RGB-D residuals", "Red     RGB MAE x 4", "Green   depth > 20 cm", "Yellow  both", "Black   missing or low error"]
    ):
        label(18, 414 + i * 43, line)
    for k, title in enumerate(["RGB mean absolute error   /   255", "Median absolute depth error   /   cm"]):
        left = 20 + 945 * k
        label(left, 694, title + "      |      dots = days, bar = median")
        maximum = float(metrics[:, k].max()) or 1.0
        for j, name in enumerate(["Unwarped", "Aligned", "Opposite", "Mirrored"]):
            y = 744 + 53 * j
            label(left, y, name)
            values = metrics[:, k, j]
            positions = left + 150 + (values * 650 / maximum).astype(int)
            cv2.line(canvas, (left + 150, y - 6), (left + 800, y - 6), (75, 75, 75), 1)
            for i, x in enumerate(positions):
                cv2.circle(canvas, (int(x), y - 15 + i % 7 * 3), 4, (64, 215, 201) if j < 2 else (255, 161, 76), -1)
            mid = int(np.median(positions))
            cv2.line(canvas, (mid, y - 23), (mid, y + 10), (255, 255, 255), 3)
            label(left + 824, y, f"{np.median(values):.2f}")
    if not cv2.imwrite(str(out / "room_sharing_proof.png"), canvas[:, :, ::-1]):
        raise OSError(out)
