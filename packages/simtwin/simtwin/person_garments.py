"""Multi-view garment fitting on a connected SOMA mid surface."""

from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import KDTree

from simtwin import person, person_align
from simtwin import person_eval as ev
from simtwin import person_parts_io as io


def fit_frames(count: int, masks: Path | None = None, held_out_frames=ev.MAIN_HELD_OUT_FRAMES) -> list[int]:
    available = person_align.training_frames(range(count), held_out_frames)
    if masks and masks.is_dir():
        common = set(available)
        for cam in ev.VIEWS:
            path = masks / f"{cam}.h5"
            if not path.is_file():
                break
            with h5py.File(path) as src:
                common.intersection_update(src["frame_indices"][:].tolist())
        else:
            if len(common) >= 20:
                available = sorted(common)
    return [available[i] for i in np.linspace(0, len(available) - 1, 20, dtype=int)]


def radial_profile(height, angle, radius):
    """Smooth observations on a periodic grid of 24 rings with 32 angular bins."""
    index = (np.clip((height * 24).astype(int), 0, 23), (angle * 16 / np.pi).astype(int) % 32)
    bins = np.zeros((2, 24, 32))
    np.add.at(bins[0], index, radius)
    np.add.at(bins[1], index, 1)
    total, count = gaussian_filter(bins, (0, 1.3, 2), mode=("nearest", "nearest", "wrap"))
    return total[index] / count[index]


def observations(body, cache, frames, masks: Path | None, held_out_frames=ev.MAIN_HELD_OUT_FRAMES):
    if set(frames).intersection(held_out_frames):
        raise ValueError("holdout in training")
    v = body.verts[frames]
    n = np.stack([person.normals(row, body.faces) for row in v])

    samples = []
    residual = []
    labels = []
    masks_by_view = {}
    for cam in ev.VIEWS:
        path = masks / f"{cam}.h5" if masks else None
        pose = cache.cam_poses[cam]
        K = cache.cam_K[cam]
        for i, t in enumerate(frames):
            key = cam, t
            mask = cache.human_mask[key] & ~cache.object_mask[key]
            d = cache.depth_m[key]
            xy, z = person.project(v[i], pose, K)
            x, y = xy.round().astype(int).T
            x = x.clip(0, cache.width - 1)
            y = y.clip(0, cache.height - 1)
            cos = (person.unit(pose[:3, 3] - v[i]) * n[i]).sum(1)
            hit = mask[y, x] & (cos > 0.25)
            depth = cv2.resize(d, mask.shape[::-1], interpolation=0)[y, x]
            delta = (z - depth) * cos
            valid = hit & (abs(z - depth) < 0.105)
            samples.append(np.where(valid[:, None], cache.rgb[key][y, x], np.nan).astype("f"))
            residual.append(np.where(valid, delta, np.nan))
            label = np.zeros(len(x), int)
            if path and path.is_file():
                with h5py.File(path) as src:
                    row = np.flatnonzero(src["frame_indices"][:] == t)
                    if len(row):
                        image = src["labels"][row[0]]
                        masks_by_view[key] = image
                        label = image[y, x]
            labels.append(np.where(hit, label, 0))

    colors = np.stack(samples)
    color = np.nansum(colors, 0) / np.maximum(np.isfinite(colors).sum(0), 1)
    return color, np.stack(labels), np.stack(residual), masks_by_view


def stereo_fit(depth, labels, label, count):
    """Median normal displacement across cameras, with a temporal prior for missing views."""
    valid = np.where(labels == label, depth, np.nan).reshape(-1, count, depth.shape[-1])
    samples = np.ma.masked_invalid(valid)
    prior = np.ma.median(samples.reshape(-1, depth.shape[-1]), axis=0).filled(0.002)
    observed = np.ma.median(samples, axis=0).filled(np.nan)
    return np.where(np.isfinite(observed), observed, prior)


def cuff_position(along, labels, residual, length):
    """Find the cut that minimizes depth-supported skin inside and cloth outside."""
    valid = np.isfinite(residual)
    votes = ((labels == 3) & valid).sum(0) - ((labels == 1) & valid).sum(0)
    order = np.argsort(along)
    score = np.cumsum(votes[order])
    if not votes.any():
        return length / 2
    return np.clip(along[order[score.argmax()]], 0.1 * length, length)


def garment_regions(body, joint, color, labels, residual):
    z = body.verts[0, :, 2]
    j = body.joints[0, :, 2]
    arm = np.zeros_like(joint, dtype=bool)
    torso = (joint <= 5) | np.isin(joint, [11, 39])
    leg = np.isin(joint, [67, 68, 72, 73])
    seeds = [torso & (z > j[2]) & (z < j[4]), leg & (z < j[68]), np.isin(joint, [14, 42])]
    centers = np.stack([np.median(color[m], 0) for m in seeds])
    votes = np.stack([(labels == k).sum(0) for k in (3, 4, 1)])
    category = np.where(votes.sum(0) > 0, votes.argmax(0), np.linalg.norm(color[None] - centers[:, None], axis=2).argmin(0))
    waist = np.percentile(z[(torso | leg) & (category == 0)], 3)
    waist = np.clip(waist, j[67] - 0.07, j[1])
    for shoulder in (12, 40):
        start, elbow, wrist = body.joints[0, shoulder : shoulder + 3]
        upper, lower = elbow - start, wrist - elbow
        length = np.linalg.norm(upper) + np.linalg.norm(lower)
        points = body.verts[0] - elbow
        along = np.linalg.norm(upper) + np.where(joint == shoulder, points @ person.unit(upper), points @ person.unit(lower))
        side = np.isin(joint, [shoulder, shoulder + 1, shoulder + 2])
        cuff = cuff_position(along[side], labels[:, side], residual[:, side], length)
        print("sleeve", shoulder, cuff, length)
        # Allow one triangle row for the all-corners face selection.
        arm |= side & (along <= cuff + 0.012)
    hem = np.clip(np.percentile(z[leg & (category == 1)], 1), j[69] - 0.04, j[69] + 0.08)
    print("waist cuff hem", waist, cuff, hem, centers, flush=True)
    return (((torso | leg) & (z > waist) & (z < j[4] + 0.012)) | arm), ((leg | torso) & (z < waist + 0.055) & (z > hem - 0.025))


def build(ep, body, cache, frames, name, region, joint, labels, residual, out, masks, calibration, held_out_frames):
    import trimesh
    from PIL import Image

    keep = region[body.faces].all(1)
    ids, inv = np.unique(body.faces[keep], return_inverse=True)
    faces = inv.reshape(-1, 3).astype("int64")
    uv = body.uv_st2[keep].copy()
    uv[:, :, 1] = 1 - uv[:, :, 1]
    base = body.verts[:, ids]
    ref = base[0]
    pants = name == "trousers"
    clearance = 0.002
    normals = np.stack([person.normals(v, body.faces)[ids] for v in body.verts])
    folds = stereo_fit(residual[:, ids], labels[:, ids] if masks else np.full_like(labels[:, ids], 4 if pants else 3), 4 if pants else 3, len(frames))
    # Reject isolated stereo outliers before estimating the surface. Sparse
    # measurements near silhouettes need a stronger prior than the interior.
    support = np.isfinite(residual[:, ids])
    if masks:
        support &= labels[:, ids] == (4 if pants else 3)
    support = support.sum(0)
    confidence = support / (support + 4)
    median = np.median(folds, axis=0)
    distance = (clearance + confidence * (median - clearance)).clip(clearance, 0.028 if pants else 0.004)
    limit = np.full(len(ids), 0.004)
    groups = np.zeros(len(ids), int)
    if pants:
        for side, hip in enumerate([67, 72], 1):
            m = np.isin(joint[ids], [hip, hip + 1]) & (ref[:, 2] < body.joints[0, hip, 2])
            groups[m] = side
            path = body.joints[0, hip : hip + 3][::-1]
            z = ref[m, 2]
            center = np.stack([np.interp(z, path[:, 2], axis) for axis in path[:, :2].T], 1)
            delta = ref[m, :2] - center
            r = np.linalg.norm(delta, axis=1)
            profile = radial_profile((z - z.min()) / np.ptp(z), np.arctan2(delta[:, 1], delta[:, 0]), r + distance[m])
            flare = np.clip((body.joints[0, hip + 1, 2] - z) / 0.30, 0, 1)
            profile = np.maximum(profile, r + flare * distance[m])
            # A radial offset on the shin should stay perpendicular to the
            # moving bone, including when the knee bends.
            shin = m & (ref[:, 2] < body.joints[0, hip + 1, 2])
            knee = body.joints[:, hip + 1, None]
            axis = person.unit(body.joints[:, hip + 2, None] - knee)
            offset = base[:, shin] - knee
            normals[:, shin] = person.unit(offset - axis * (offset * axis).sum(2, keepdims=True))
            limit[m] += 0.024 * flare
            distance[m] = np.clip(profile - r, clearance, 0.004 + 0.024 * flare)
    distance = person.smooth(faces, distance, np.ones(len(ids)), pants).clip(clearance, 0.12)
    # Follow the corresponding body vertex even when a hand or sleeve is
    # closer to the waist than the underlying torso in the reference pose.
    track = (base + normals * distance[None, :, None]).astype("f")
    from simtwin.garment_edges import clear_ankles, extend_hems, fit_hem, masked_texture, smooth_edges

    boundary = smooth_edges(track, faces)
    correction = np.stack([person.smooth(faces, confidence * (f - distance), np.ones(len(ids))) for f in folds])
    correction = gaussian_filter1d(correction, 0.7, axis=0)
    shifts = interp1d(frames, correction, axis=0, bounds_error=False, fill_value=(correction[0], correction[-1]))(np.arange(len(track))).clip(
        -0.01, 0.015
    )
    covered = np.zeros(len(region), bool)
    covered[ids] = True
    worst = 0
    for t, row in enumerate(track):
        n = normals[t]
        gap = ((row - base[t]) * n).sum(1)
        row += n * (np.clip(gap + shifts[t], clearance, limit) - gap)[:, None]
        resolve_contacts(row, base[t], n, clearance)
    if pants:
        track, faces, uv = extend_hems(track, faces, uv, boundary, groups, body.joints, base, fit_hem(cache, masks, body.joints))
    for t, row in enumerate(track):
        full_normals = person.normals(body.verts[t], body.faces)
        if pants:
            clear_ankles(row, base[t], full_normals[ids], clearance)
        worst = max(worst, io.count_poke_through_vertices(body.verts[t], full_normals, covered, row))
    print(name, len(ids), worst, flush=True)
    tex = masked_texture(cache, track, faces, uv, frames, masks, pants, calibration, held_out_frames)
    # Reject warm skin samples from hands crossing the cloth.
    red, green, blue = tex.astype(float).transpose(2, 0, 1)
    skin = (red > green * 1.12) & (red > blue * 1.2) & (red > 22)
    tex[skin] = np.median(tex[(green > 0) & ~skin], axis=0)
    image = Image.fromarray(tex)
    image.save(out / f"{name}_tex.png")
    visual = trimesh.visual.TextureVisuals(uv=uv.reshape(-1, 2) * [1, -1] + [0, 1], image=image)
    trimesh.Trimesh(track[0, faces.ravel()], np.arange(faces.size).reshape(-1, 3), visual=visual, process=False).export(out / f"{name}.glb")
    io.save_part_track_rrd(out / f"{name}_track.rrd", ep, name, track, faces, uv, tex)
    spec = io.PersonPartSpec(
        name,
        f"{name}.glb",
        f"{name}_tex.png",
        None,
        f"{name}_track.rrd",
        track.shape[1],
        len(faces),
        2048,
        True,
        name,
        0.8 if pants else 0.6,
        350.0,
        0.5,
        worst,
        "Assumed fabric properties",
    )
    return spec, track, faces, uv, tex


def resolve_contacts(row, base, normal, clearance):
    """Pull penetrating folds back to the local clearance shell, retaining correspondence."""
    adjusted = np.zeros(len(row), bool)
    for _ in range(32):
        d, idx = KDTree(row).query(base)
        gap = ((row[idx] - base) * normal).sum(1)
        bad = (gap < -0.00149) & (d < 0.06)
        if not bad.any():
            return
        reset = bad & ~adjusted
        if reset.any():
            adjusted[reset] = True
            row[reset] = base[reset] + normal[reset] * clearance
            continue
        # At self-contact two surfaces can face opposite ways. Slide along
        # the tangent plane so the correction retains the local standoff.
        other = idx[bad]
        n = normal[other]
        delta = row[other] - base[bad]
        tangent = delta - (delta * n).sum(1, keepdims=True) * n
        direction = np.where(np.linalg.norm(tangent, axis=1, keepdims=True) > 1e-6, person.unit(tangent), n)
        shift = np.maximum(clearance + 0.0002 - d[bad], 0.001)
        np.add.at(row, other, direction * shift[:, None])
