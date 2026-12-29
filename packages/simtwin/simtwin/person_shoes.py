"""Foot-local low-top loft and calibrated texture projection."""

import cv2
import h5py
import numpy as np
import trimesh
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import (
    ConvexHull,
)

from simtwin import person
from simtwin import person_eval as ev


def build_foot_last(
    local_foot_pts: np.ndarray,
    *,
    pad_xy: float = 0.003,
    pad_z: float = 0.003,
    sole_z: float = 0.0,
    collar_z: float = 0.078,
    n_theta: int = 48,
    n_rings: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a sleek watertight low-top sneaker last with a flat sole and low sloped toe box."""
    pts = local_foot_pts[local_foot_pts[:, 2] <= collar_z]
    if len(pts) < 20:
        raise ValueError("Insufficient low foot points")
    # Compute smooth 2D footprint contour r_base(theta) around the foot center.
    cx = float(0.5 * (pts[:, 0].min() + pts[:, 0].max()))
    cy = float(0.5 * (pts[:, 1].min() + pts[:, 1].max()))
    theta = np.arange(n_theta) * (2.0 * np.pi / n_theta) - np.pi
    theta = np.arctan2(np.sin(theta), 2.3 * np.cos(theta))
    hull = ConvexHull(pts[:, :2])
    normals = hull.equations[:, :2]
    distance = pad_xy - hull.equations[:, 2] - normals @ [cx, cy]
    rays = np.stack([np.cos(theta), np.sin(theta)])
    r_base = (distance[:, None] / np.maximum(normals @ rays, 1e-9)).min(0)
    zs = pts[:, 2]

    x_min, x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
    foot_len = max(x_max - x_min, 0.15)
    sole_h = 0.012

    def target_upper_height(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        # Normalized forward coordinate s in [0 (heel), 1 (toe tip)].
        s = np.clip((px - x_min) / foot_len, 0.0, 1.0)
        collar_curve = 0.022 + 0.055 / (1.0 + np.exp((s - 0.56) / 0.12))
        # Ensure strict clearance above actual foot points nearby.
        out_h = collar_curve.copy()
        for idx_p in range(len(px)):
            d2 = (pts[:, 0] - px[idx_p]) ** 2 + (pts[:, 1] - py[idx_p]) ** 2
            near = d2 < 0.019**2
            if near.any():
                out_h[idx_p] = max(out_h[idx_p], float(zs[near].max() + pad_z))
        return out_h

    # Ring 0 = bottom sole edge (z=sole_z), Ring 1 = top of flat rubber sole sidewall (z=sole_z + sole_h),
    # Rings 2..n_rings-1 = smooth curved upper dome tapering horizontally inward toward the collar/top spine!
    verts_rings = np.zeros((n_rings, n_theta, 3), dtype=np.float64)
    # Precompute upper peak height along each ray from perimeter to center.
    u_fracs = np.linspace(0.0, 1.0, n_rings - 1)  # 0 at sole sidewall top, 1 at top cap ring
    # Center of top collar sits over the ankle/instep (s ~ 0.30), not midfoot!
    ankle_x = x_min + 0.32 * foot_len
    ankle_y = cy
    rim_x = cx + r_base * np.cos(theta)
    rim_y = cy + r_base * np.sin(theta)

    # Ring 0: flat bottom sole perimeter.
    verts_rings[0, :, 0] = rim_x
    verts_rings[0, :, 1] = rim_y
    verts_rings[0, :, 2] = sole_z

    # Rings 1..n_rings-1: smooth curved dome from sole rim inward toward (ankle_x, ankle_y).
    for ri in range(1, n_rings):
        t = float(u_fracs[ri - 1])  # 0 at sole top -> 1 near top center
        # Horizontal contraction: stays full-width over the rounded toe box before curving smoothly into the vamp/collar.
        shrink = 1.0 - 0.85 * (t**9)
        px = ankle_x + shrink * (rim_x - ankle_x)
        py = ankle_y + shrink * (rim_y - ankle_y)
        h_local = target_upper_height(px, py)
        # Smooth dome vertical rise from sole_h up to h_local.
        z_rise = sole_z + sole_h + (h_local - (sole_z + sole_h)) * np.sin(0.5 * np.pi * t) ** 0.15
        verts_rings[ri, :, 0] = px
        verts_rings[ri, :, 1] = py
        verts_rings[ri, :, 2] = z_rise

    # Smooth upper rings slightly in 3D for sleek organic trainer curvature.
    for axis in range(3):
        verts_rings[2:, :, axis] = gaussian_filter(verts_rings[2:, :, axis], (0.5, 0.45), mode=("nearest", "wrap"))

    top_center = np.array([float(verts_rings[-1, :, 0].mean()), float(verts_rings[-1, :, 1].mean()), float(verts_rings[-1, :, 2].mean()) + 0.002])
    bot_center = np.array([cx, cy, sole_z])
    v = np.vstack([verts_rings.reshape(-1, 3), top_center[None, :], bot_center[None, :]]).astype(np.float64)

    j, i = np.indices((n_rings - 1, n_theta)).reshape(2, -1)
    a = j * n_theta + i
    b = j * n_theta + (i + 1) % n_theta
    col = np.arange(n_theta)
    nxt = (col + 1) % n_theta
    top_ring_start = (n_rings - 1) * n_theta
    top_c_idx = n_rings * n_theta
    bot_c_idx = top_c_idx + 1
    faces = np.vstack(
        [
            np.c_[a, b, b + n_theta],
            np.c_[a, b + n_theta, a + n_theta],
            np.c_[top_ring_start + col, top_ring_start + nxt, np.full(n_theta, top_c_idx)],
            np.c_[nxt, col, np.full(n_theta, bot_c_idx)],
        ]
    ).astype(np.int64)
    # Ensure strictly OUTWARD winding so vertex normals point outward (critical for texture projection!).
    if trimesh.Trimesh(v, faces, process=False).volume < 0:
        faces = faces[:, [0, 2, 1]]

    uv = np.empty((*faces.shape, 2), dtype=np.float64)
    uv[:, :, 0] = 0.01 + 0.98 * (faces % n_theta) / n_theta
    uv[:, :, 1] = 0.39 - 0.38 * (faces // n_theta) / n_rings
    seam = np.ptp(uv[:, :, 0], axis=1) > 0.5
    uv[:, :, 0][seam[:, None] & (faces % n_theta == 0)] = 0.99
    uv[-2 * n_theta : -n_theta, 2, 0] = 0.01 + 0.98 * (col + 0.5) / n_theta
    uv[-2 * n_theta : -n_theta, 2, 1] = 0.01
    uv[-n_theta:] = [0.5, 0.445] + (v[faces[-n_theta:], :2] - np.array([cx, cy])) * [1.3, 0.58]
    return v, faces, uv.astype(np.float32)


def observations(cache, frames, masks, cal, held_out_frames=ev.MAIN_HELD_OUT_FRAMES):
    if set(frames).intersection(held_out_frames):
        raise ValueError("Held-out frames cannot be used for shoe fitting")
    for c, cam in enumerate(cal.cameras):
        path = masks / f"{cam}.h5" if masks else None
        labels = {}
        if path and path.exists():
            with h5py.File(path) as h:
                labels = {int(t): h["labels"][i] == 5 for i, t in enumerate(h["frame_indices"][:]) if t in frames}
        for t in frames:
            key = cam, t
            rgb = cache.rgb[key]
            valid = cache.human_mask[key] & ~cache.object_mask[key]
            mask = valid & (labels[t] if t in labels else rgb.max(2) > 48)
            depth = cv2.resize(cache.depth_m[key], mask.shape[::-1], interpolation=cv2.INTER_NEAREST)
            yield t, cache.cam_poses[cam], cache.cam_K[cam], mask, depth, rgb, np.array(cal.gains[c]), np.array(cal.biases[c]), t in labels


def outside(points, vertices, faces):
    """Count vertical ray crossings, pruning triangle candidates along both horizontal axes."""
    tri = vertices[faces].astype(float)
    lo, hi = tri.min(1), tri.max(1)
    order = points[:, 0].argsort()
    x = points[order, 0]
    start = x.searchsorted(lo[:, 0])
    size = x.searchsorted(hi[:, 0], side="right") - start
    i = np.repeat(np.arange(len(tri)), size)
    j = order[np.arange(len(i)) + (start - size.cumsum() + size)[i]]
    keep = (points[j, 1] >= lo[i, 1]) & (points[j, 1] <= hi[i, 1])
    i, j = i[keep], j[keep]
    a, b, c = tri[i].transpose(1, 0, 2)
    u, v, q = b - a, c - a, points[j] - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (q[:, 0] * v[:, 1] - q[:, 1] * v[:, 0]) / det
        s = (u[:, 0] * q[:, 1] - u[:, 1] * q[:, 0]) / det
        hit = (r >= 0) & (s >= 0) & (r + s <= 1) & (r * u[:, 2] + s * v[:, 2] > q[:, 2])
    return np.bincount(j[hit], minlength=len(points)) % 2 == 0


def shoe(side, names, feet, body, frames, rest, held_out_frames):
    if set(frames).intersection(held_out_frames):
        raise ValueError("Held-out frames cannot be used for shoe fitting")
    bones = np.array([names.index(side + s) for s in ("Foot", "ToeBase", "ToeEnd", "Leg")])
    joints = rest.joints[0].numpy()[bones]
    forward = joints[1] - joints[0]
    forward[1] = 0
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 1.0, 0.0])
    axes = np.stack([forward, np.cross(up, forward), up])
    origin = joints[0].copy()
    xyz = rest.vertices[0].numpy()[feet]
    origin[1] = xyz[:, 1].min()
    pts = (xyz - origin) @ axes.T
    feet = feet[pts[:, 2] <= 0.078]
    pts = pts[pts[:, 2] <= 0.078]
    print(side, len(pts), pts.min(0), pts.max(0), flush=True)
    # Follow the aligned foot with a rigid basis so the outsole stays planar.
    world = body.verts[:, feet].astype(float)
    centers = world.mean(1, keepdims=True)
    u, _, vh = np.linalg.svd((pts - pts.mean(0)).T @ (world - centers))
    basis = u @ vh
    local = (world - centers) @ basis.transpose(0, 2, 1) + pts.mean(0)
    _, f, uv = build_foot_last(pts)
    track = np.empty((len(world), 962, 3), np.float32)
    for t, cloud in enumerate(local):
        v, _, _ = build_foot_last(cloud, pad_xy=0.0035, pad_z=0.006, sole_z=float(cloud[:, 2].min() - 0.012), collar_z=float(cloud[:, 2].max()))
        track[t] = (v - pts.mean(0)) @ basis[t] + centers[t]
    if not trimesh.Trimesh(track[0], f, process=False).is_volume:
        raise ValueError("Open shoe")
    counts = np.array([outside(p, v, f).sum() for p, v in zip(body.verts[:, feet], track, strict=True)])
    if counts.max():
        raise ValueError(f"{side} shoe leaves {counts.max()} vertices exposed in frame {counts.argmax()}")
    print(side, counts.max(), counts.sum(), flush=True)
    uv[:, :, 1] += 0.5 * int(side == "Right")
    return track, f, uv, counts


def paint(track, faces, uv, cache, frames, masks, cal, parts, held_out_frames):
    """Rasterize the UV grid once. Compare both shoes against the same camera depth buffer."""
    atlas = np.zeros((2048, 2048, 3), np.uint8)
    # Each UV pixel has just three nonzero weights. Apply them to camera-space
    # vertices before perspective division, including at the rear seam.
    y, x = np.mgrid[20:800, 20:2028].astype(np.float32)
    col = np.clip(((x + 0.5) / 2048 - 0.01) * 48 / 0.98, 0, 47.99999)
    row = np.clip((0.39 - (y + 0.5) / 2048) * 20 / 0.38, 0, 19.99999)
    i, j = col.astype(np.int32), row.astype(np.int32)
    u, w = (col - i).astype(np.float32), (row - j).astype(np.float32)
    a = j * 48 + i
    b = j * 48 + (i + 1) % 48
    mid = np.where(u > w, b, a + 48).clip(max=960)
    corners = np.stack([a, mid, (b + 48).clip(max=960)], 2)
    weights = np.stack([1 - np.maximum(u, w), abs(u - w), np.minimum(u, w)], 2)
    best = np.zeros((2, *x.shape), np.float32)
    total = np.zeros_like(best)
    colors = np.zeros((*best.shape, 3), np.float32)

    for accumulate in (False, True):
        for t, pose, k, mask, depth, rgb, gain, bias, labeled in observations(cache, frames, masks, cal, held_out_frames):
            part = ev.RenderPart("shoes", track[t], faces, uv, atlas)
            xy, _ = person.project(track[t], pose, k)
            left, top, width, h = cv2.boundingRect(xy.astype(np.float32))
            roi = (max(0, left - 2), max(0, top - 2), min(mask.shape[1], left + width + 2), min(mask.shape[0], top + h + 2))
            if roi[2] <= roi[0] or roi[3] <= roi[1]:
                continue
            _, _, buffer = ev.render_parts_roi([part, *parts[t]], pose, k, roi)
            valid = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            # Single coherent scalar sharpness per view-frame so stripes never fragment across adjacent texels.
            crop_lap = cv2.Laplacian(gray[max(0, roi[1]) : roi[3], max(0, roi[0]) : roi[2]], cv2.CV_32F)
            view_sharp = float(np.clip(np.mean(np.abs(crop_lap)), 2.0, 30.0)) ** 0.35
            for side in range(2):
                verts = track[t, side * 962 : (side + 1) * 962]
                camera = (verts - pose[:3, 3]) @ pose[:3, :3]
                normals = trimesh.Trimesh(verts, faces[:1920], process=False).vertex_normals
                ray = pose[:3, 3] - verts
                facing = ((normals * ray).sum(1) / np.linalg.norm(ray, axis=1)).astype(np.float32)
                for start in range(0, len(y), 100):
                    sl = slice(start, start + 100)
                    idx = corners[sl]
                    if facing[idx].max() <= 0:
                        continue
                    values = np.c_[camera @ k.T, facing, verts[:, 2]].astype(np.float32)
                    interp = np.einsum("ijk,ijkl->ijl", weights[sl], values[idx])
                    z = interp[:, :, 2]
                    px = interp[:, :, :2] / z[:, :, None]

                    visible = cv2.remap(valid, px, None, cv2.INTER_NEAREST) > 0
                    if not labeled:
                        raise ValueError("Missing shoe labels")
                    visible &= interp[:, :, 3] > 0.24
                    if not visible.any():
                        continue
                    front = cv2.remap(buffer, px - np.array(roi[:2], np.float32), None, cv2.INTER_NEAREST)
                    visible &= abs(front - z) < 0.008
                    score = view_sharp * (interp[:, :, 3].clip(0) ** 3) / np.maximum(z, 0.5) ** 2
                    observed = cv2.remap(depth, px, None, cv2.INTER_NEAREST)
                    residual = np.abs(observed - z)
                    visible &= (observed <= 0) | (residual < 0.055)
                    score *= np.where(observed > 0, 1 / (1 + (residual / 0.025) ** 2), 0.4)
                    peak = best[side, sl]
                    if not accumulate:
                        np.maximum(peak, score, out=peak, where=visible)
                        continue
                    update = visible & (peak > 0) & (score >= 0.72 * peak)
                    if update.any():
                        color = cv2.remap(rgb, px, None, cv2.INTER_LINEAR)
                        weight = (score[update] / peak[update]) ** 6
                        colors[side, sl][update] += weight[:, None] * (color[update] * gain + bias)
                        total[side, sl][update] += weight
    for side in range(2):
        region = atlas[20 + side * 1024 : 800 + side * 1024, 20:2028]
        missing = best[side] == 0
        region[~missing] = (colors[side][~missing] / total[side][~missing, None]).clip(0, 255)
        if missing.all():
            raise ValueError("No visible shoe texels")
        nearest = np.asarray(distance_transform_edt(missing, return_distances=False, return_indices=True))
        region[missing] = region[tuple(nearest[:, missing])]
        edge = region[-39:][~missing[-39:]]
        rubber = np.median(edge if len(edge) else region[~missing], axis=0)
        band = atlas[side * 1024 : (side + 1) * 1024]
        band[800:] = rubber
        band[:800] = np.pad(region, ((20, 0), (20, 20), (0, 0)), mode="edge")
    return atlas
