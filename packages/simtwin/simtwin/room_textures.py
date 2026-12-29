"""Rectify calibrated RGB plates into local metric surface maps."""

from pathlib import Path

import cv2
import numpy as np

from simtwin.scene_compile import Spec, View


def blend_floor(colors: np.ndarray, quality: np.ndarray, front: int) -> np.ndarray:
    """Match corresponding carpet texels, then feather coverage boundaries."""
    total = np.zeros_like(colors[front])
    weight = np.zeros_like(quality[front])
    reference = quality[front] > 0
    target = np.median(colors[front][reference], axis=0) if reference.any() else None
    for rgb, q in zip(colors, quality, strict=True):
        valid = q > 0
        overlap = valid & reference
        gain = np.ones(3, np.float32)
        if overlap.any():
            gain = np.median(colors[front][overlap] / np.maximum(rgb[overlap], 1), axis=0)
        corrected = rgb * gain
        valid &= (corrected.mean(2) > 44) & (corrected.mean(2) < 112)
        # Suppress broad lighting gradients while retaining the carpet weave.
        mask = valid.astype(np.float32)
        coverage = cv2.blur(mask, (101, 101))[:, :, None]
        local = cv2.blur(corrected * mask[:, :, None], (101, 101)) / np.maximum(coverage, 1e-6)
        if target is not None and overlap.any():
            corrected += 0.85 * (target - local)
        feather = np.minimum(cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3) / 120, 1)
        w = q**3 * feather**2
        total += corrected * w[:, :, None]
        weight += w
    return np.clip(total / np.maximum(weight[:, :, None], 1e-20), 0, 255).astype(np.uint8)


def bake(specs: tuple[Spec, ...], views: list[View], evidence: Path, out: Path, cloud: np.ndarray) -> None:
    out.mkdir(exist_ok=True)
    cameras = {}
    for v in views:
        plate = cv2.imread(str(evidence / "plates" / f"{v.name}.png"))
        if plate is None:
            raise FileNotFoundError(evidence / "plates" / f"{v.name}.png")
        fx, fy, cx, cy = v.intrinsics
        projection = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]) @ np.linalg.inv(v.transform)[:3]
        # Rasterize occluders in camera space, expanding sparse samples.
        above = cloud[cloud[:, 2] > 0.055]
        u, w, z = (above @ projection[:, :3].T + projection[:, 3]).T
        valid = (z > 0.1) & (u >= 0) & (u < 768 * z) & (w >= 0) & (w < 576 * z)
        depth = np.full((576, 768), 100, np.float32)
        np.minimum.at(depth, ((w[valid] / z[valid]).astype(int), (u[valid] / z[valid]).astype(int)), z[valid])
        cameras[v.name] = (
            plate,
            projection,
            np.array(v.transform)[:3, 3],
            cv2.erode(depth, np.ones((7, 7), np.uint8)),
        )
    for s in specs:
        floor = s.object_id == "room_floor"
        if floor:
            width, height, offset = 8.794319, 7.988176, 0.0
        elif s.design_id == "whiteboard":
            width, height, offset = 0.989, 1.161, -0.041
        else:
            continue
        cols, rows = (2048, 1860) if floor else (384, 384)
        output = np.zeros((rows, cols, 3), np.uint8)
        weight = np.zeros((rows, cols), np.float32)
        colors = np.zeros((len(cameras), rows, cols, 3), np.float32)
        weights = np.zeros(colors.shape[:3], np.float32)
        c, t = np.cos(s.yaw_rad), np.sin(s.yaw_rad)
        rot = np.array([[c, -t, 0], [t, c, 0], [0, 0, 1]])
        for start in range(0, rows, 128):
            sl = slice(start, min(rows, start + 128))
            y, x = np.mgrid[sl, :cols]
            x = ((x + 0.5) / cols - 0.5) * width
            y = (1 - (y + 0.5) / rows) * height
            local = np.stack(
                [x + 0.737098, y - height / 2 + 0.114983, x * 0]
                if floor
                else [x, x * 0 + offset, y + (0.4845 if s.design_id == "whiteboard" else 0)],
                axis=-1,
            )
            world = local @ rot.T + s.pose_pos_m
            for i, (name, (plate, P, origin, depth)) in enumerate(cameras.items()):
                if not floor and name not in ("front", "left"):
                    continue
                uvz = world @ P[:, :3].T + P[:, 3]
                z = uvz[:, :, 2]
                uv = (uvz[:, :, :2] / np.maximum(z[:, :, None], 0.01)).astype(np.float32)
                rgb = cv2.remap(plate, uv * 2, None, cv2.INTER_LINEAR)
                rays = origin - world
                quality = (rays @ (rot[:, 2] if floor else -rot[:, 1])) / np.maximum(np.linalg.norm(rays, axis=2), 0.1) ** 3
                keep = (quality > 0) & (z > 0.1) & (rgb.max(2) > 0)
                if floor:
                    keep &= (
                        (cv2.remap(depth, uv, None, cv2.INTER_NEAREST) > z - 0.07)
                        & (rgb.mean(2) > 24)
                        & (rgb.mean(2) < 128)
                        & (np.ptp(rgb, axis=2) < 26)
                    )
                    colors[i, sl] = rgb
                    weights[i, sl][keep] = quality[keep]
                    continue
                keep &= quality > weight[sl]
                output[sl][keep] = rgb[keep]
                weight[sl][keep] = quality[keep]
        good = weight > 0
        if floor:
            output = blend_floor(colors, weights, list(cameras).index("front"))
            # Undo the mean BGR lift measured under the calibrated Cycles lights.
            output = np.maximum(output.astype(np.int16) - [5, 4, 2], 0).astype(np.uint8)
            good = output.any(2)
            # Sparse wall depths leave stretched wall pixels beyond the carpet.
            # Exclude the strips beneath the tables and along the curtain.
            y, x = np.ogrid[:rows, :cols]
            east = x > cols - 580
            good &= (x > 148) & (x < cols - 455) & (y > 225) & (y < rows - 265)
            good &= ~east | ((y > 540) & (y < rows - 550))
            good &= (x > 380) | ((y > 500) & (y < rows - 460))
            # Reject wide blue spill from the window and dark furniture shadows.
            average = cv2.blur(output, (47, 47)).astype(np.float32)
            good &= (average[:, :, 0] < average[:, :, 2] + 14) & (average.mean(2) > 48) & (average.mean(2) < 102)
            good &= cv2.blur(good.astype(np.float32), (29, 29)) > 0.62
        if good.any():
            output[~good] = np.median(output[good], axis=0)
            if floor:
                # Restore weave contrast lost to plate resampling and Cycles pixel filtering.
                smooth = cv2.GaussianBlur(output, (19, 19), 4)
                output = cv2.addWeighted(output, 2.15, smooth, -1.15, 0)
                alpha = cv2.GaussianBlur(good.astype(np.float32), (61, 61), 14)[:, :, None]
                output = (output * alpha + np.median(output[good], axis=0) * (1 - alpha)).astype(np.uint8)
            cv2.imwrite(str(out / f"{s.object_id}_albedo.png"), output)
