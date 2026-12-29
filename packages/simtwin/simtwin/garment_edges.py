"""Open garment boundaries and mask-aware texture sampling."""

from dataclasses import replace

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from simtwin import person, person_align


def smooth_edges(track, faces):
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[count == 1]
    src, dst = np.concatenate([boundary, boundary[:, ::-1]]).T
    ring, inv, degree = np.unique(src, return_inverse=True, return_counts=True)
    for _ in range(3):
        total = np.zeros_like(track[:, ring])
        np.add.at(total.transpose(1, 0, 2), inv, track[:, dst].transpose(1, 0, 2))
        track[:, ring] = 0.35 * track[:, ring] + 0.65 * total / degree[None, :, None]
    return boundary


def extend_hems(track, faces, uv, boundary, groups, joints, base, hem_offset=-0.028):
    """Cut across both shins above the highest ragged edge, sharing intersections across UV seams."""
    height = base[0, :, 2]
    low = np.unique(boundary)
    low = low[height[low] < 0.25]
    if not len(low):
        return track, faces, uv
    plane = height[low].max() + 0.001
    inside = height > plane
    keep = inside[faces].all(1)
    triangles = faces[keep].tolist()
    coords = uv[keep].tolist()
    cuts = {}
    points = []
    for i in np.flatnonzero(~keep & inside[faces].any(1)):
        poly = []
        for k in range(3):
            a, b = faces[i, k - 1], faces[i, k]
            if inside[a] != inside[b]:
                edge = tuple(sorted((a, b)))
                w = (plane - height[a]) / (height[b] - height[a])
                if edge not in cuts:
                    cuts[edge] = track.shape[1] + len(points)
                    points.append(track[:, a] * (1 - w) + track[:, b] * w)
                poly.append((cuts[edge], uv[i, k - 1] * (1 - w) + uv[i, k] * w))
            if inside[b]:
                poly.append((b, uv[i, k]))
        for k in range(2, len(poly)):
            tri = [poly[0], poly[k - 1], poly[k]]
            triangles.append([x for x, _ in tri])
            coords.append([v for _, v in tri])
    ring = np.stack(points, axis=1)
    # Each crossing triangle contributes one edge to a closed cut loop.
    neighbours = [[] for _ in points]
    for tri in triangles:
        cut = [v - track.shape[1] for v in tri if v >= track.shape[1]]
        if len(cut) == 2:
            a, b = cut
            neighbours[a].append(b)
            neighbours[b].append(a)
    if any(len(pair) != 2 for pair in neighbours):
        raise ValueError("Ankle cut is not a closed loop")
    for _ in range(4):
        ring = 0.5 * ring + 0.5 * ring[:, neighbours].mean(axis=2)
    sides = np.array([groups[a] or groups[b] for a, b in cuts])
    for side, ankle in enumerate((69, 74), 1):
        m = sides == side
        if m.any():
            ring[:, m, 2] = np.maximum(0.05, joints[:, ankle, 2:3] + hem_offset)
    used, inverse = np.unique(np.asarray(triangles), return_inverse=True)
    return np.concatenate([track, ring], axis=1)[:, used], inverse.reshape(-1, 3), np.asarray(coords, dtype=uv.dtype)


def masked_texture(cache, track, faces, uv, frames, masks, pants, calibration, held_out_frames):
    if masks:
        label = 4 if pants else 3
        kernel = np.ones((5, 5), np.uint8)
        valid = {
            key: human & (cv2.erode((masks[key] == label).astype("uint8"), kernel) > 0) if key in masks else np.zeros_like(human)
            for key, human in cache.human_mask.items()
        }
        cache = replace(cache, human_mask=valid)
    tex, _ = person_align.bake(cache, track, faces, uv, frames, calibration, held_out_frames)
    holes = tex.max(axis=2) == 0
    if pants:
        red, green, blue = tex.astype(float).transpose(2, 0, 1)
        holes |= (red > green * 1.05) & (red > blue)
        if masks:
            # Match the capture black level before filling atlas padding. Camera
            # biases fitted on the whole person can clip dark cloth channels.
            samples = [cache.rgb[key][cache.human_mask[key] & ~cache.object_mask[key]][::16] for key in cache.human_mask]
            pixels = np.concatenate(samples)
            if len(pixels) and (~holes).any():
                source = np.percentile(tex[~holes], [25, 50, 75], axis=0)
                target = np.percentile(pixels, [25, 50, 75], axis=0)
                gain = ((target[2] - target[0]) / np.maximum(source[2] - source[0], 1)).clip(0.75, 2)
                tex[~holes] = np.rint((tex[~holes] - source[1]) * gain + target[1]).clip(0, 255)
    nearest = distance_transform_edt(holes, return_distances=False, return_indices=True)
    assert nearest is not None
    tex[holes] = tex[nearest[0][holes], nearest[1][holes]]
    return tex


def clear_ankles(row, body, normals, clearance):
    """Project shin contacts in XY only so the two open hems stay level."""
    from scipy.spatial import KDTree

    for _ in range(24):
        distance, nearest = KDTree(row).query(body)
        gap = ((row[nearest] - body) * normals).sum(1)
        bad = (gap < -0.00149) & (distance < 0.06)
        if not bad.any():
            break
        xy = normals[bad, :2]
        shift = xy * ((clearance - gap[bad]) / np.maximum((xy * xy).sum(1), 0.2))[:, None]
        indices, inv, count = np.unique(nearest[bad], return_inverse=True, return_counts=True)
        np.add.at(row[:, :2], indices[inv], shift.clip(-0.008, 0.008) / count[inv, None])


def fit_hem(cache, masks, joints):
    """Estimate collar height on the camera-facing side of each ankle."""
    heights = np.arange(-0.065, 0.081, 0.002)
    cuts = []
    for (cam, t), mask in masks.items():
        pose = cache.cam_poses[cam]
        for ankle in joints[t, [69, 74]]:
            direction = person.unit(pose[:2, 3] - ankle[:2])
            line = np.tile(ankle, (len(heights), 1))
            line[:, :2] += direction * 0.06
            line[:, 2] += heights
            xy, _ = person.project(line, pose, cache.cam_K[cam])
            x, y = xy.round().astype(int).T
            labels = mask[y.clip(0, mask.shape[0]-1), x.clip(0, mask.shape[1]-1)]
            if (labels == 4).sum() >= 6 and (labels == 5).sum() >= 6:
                score = np.cumsum((labels == 5).astype(int) - (labels == 4))
                cuts.append(heights[score.argmax()])
    return float(np.median(cuts)) if cuts else -0.028
