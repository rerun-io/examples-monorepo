"""CPU reconstruction of the captured FORM-HOI subject."""

import subprocess
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from scipy import sparse
from scipy.spatial import KDTree
from serde import serde

from simtwin.adapter_form_hoi import FormHoiEpisodeData, iter_depth_frames_m, iter_rgb_frames, read_h5_masks
from simtwin.coords import depth_k_from_rgb_k
from simtwin.types import PersonEvalReport, save_json_record


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class SkinningInfo:
    joint_names: list[str]
    parent_ids: list[int]
    rest_joints_room: list[list[float]]
    link_pairs: list[tuple[int, int]]


def body(ep: FormHoiEpisodeData, assets: Path):
    import torch

    torch.set_num_threads(2)
    from soma.body import SOMALayer

    load = torch.load

    def compatible(*args, **kwargs):
        # SOMA temporarily installs a zero-argument validator. Torch 2.12 adds weights_only.
        with patch("torch._utils._validate_loaded_sparse_tensors", lambda *_a, **_kw: None):
            return load(*args, **kwargs)

    with patch.object(torch, "load", compatible):
        model = SOMALayer(data_root=assets, device="cpu", identity_model_type="mhr", lod="low")
    with torch.no_grad(), np.load(ep.soma_params_path) as d:
        names = list(model.public_joint_names)[1:]
        if names != d["joint_names"].tolist():
            raise ValueError("SOMA joint order mismatch")
        parents = [int(i) - 1 for i in model.output_joint_parent_ids.tolist()[1:]]
        model.prepare_identity(torch.Tensor(d["identity_coeffs"][:1]), torch.Tensor(d["scale_params"][:1]), repose_to_bind_pose=True)
        poses = torch.Tensor(d["poses"])
        trans = torch.Tensor(d["transl"])
        chunks = [
            model.pose(a, transl=b)
            for a, b in zip(torch.cat([poses, poses[:1] * 0]).split(64), torch.cat([trans, trans[:1] * 0]).split(64), strict=True)
        ]

        def room(key: str):
            x = np.concatenate([getattr(c, key).numpy() for c in chunks])
            return ep.room_frame.to_room_points(x.reshape(-1, 3) * [1, -1, -1]).reshape(x.shape).astype("f")

        v, j = room("vertices"), room("joints")
    if j.shape != (ep.frame_count + 1, 77, 3) or not np.isfinite(j).all():
        raise ValueError(j.shape)
    return v, j, model.faces.numpy().astype(int), SkinningInfo(names, parents, j[-1].tolist(), [(p, i) for i, p in enumerate(parents) if p >= 0])


def samples(ep: FormHoiEpisodeData, fit: set[int], evaluate: set[int]):
    data = []
    for cam in ep.cameras:
        name = cam.name
        ids = sorted(fit | evaluate)
        masks = read_h5_masks(ep.human_mask_path(name), ids)
        objects = read_h5_masks(ep.object_mask_path(name), ids)
        rgb = dict(iter_rgb_frames(ep.video_path(name), fit | {min(evaluate)}))
        for t, d in iter_depth_frames_m(ep.depth_mkv_path(name), set(ids)):
            size = d.shape[::-1]
            mask = cv2.resize((masks[t]).astype("uint8"), size, interpolation=cv2.INTER_NEAREST) > 0
            obj = cv2.resize(objects[t].astype("uint8"), size, interpolation=cv2.INTER_NEAREST) > 0
            safe = masks[t] & ~(cv2.dilate(objects[t].astype("uint8"), np.ones((13, 13), np.uint8)) > 0)
            data.append(
                (name, t, d, mask, rgb.get(t), ep.room_frame.to_room_pose(cam.world_T_cam), depth_k_from_rgb_k(cam.K, cam.depth_scale), obj, safe)
            )
        print(name, len(ids), flush=True)
    return data


def smooth(f, target, weight, loose=False):
    a, b, c = f.T
    adjacency = sparse.coo_matrix((np.ones(f.size), (f.ravel(), np.column_stack((b, c, a)).ravel())), shape=(len(target),) * 2).tocsr()
    lap = sparse.csgraph.laplacian(adjacency, symmetrized=True)
    return sparse.linalg.spsolve(
        sparse.diags(weight + 0.001) + sparse.diags(np.broadcast_to(np.where(loose, 0.024, 0.055), weight.shape)) @ lap, weight * target
    ).clip(-0.015, np.where(loose, 0.14, 0.08))


def raster(xy, z, f, shape):
    """Expand triangle bounding boxes and keep the closest reciprocal-depth sample."""
    h, w = shape
    tri = xy[f]
    lo = np.maximum(np.ceil(tri.min(1)).astype(int), 0)
    hi = np.minimum(np.floor(tri.max(1)).astype(int), [w - 1, h - 1])
    sizes = np.maximum(hi - lo + 1, 0)
    count = sizes.prod(1) * (z[f].min(1) > 0)
    i = np.repeat(np.arange(len(f)), count)
    k = np.arange(len(i)) - np.repeat(count.cumsum() - count, count)
    x = lo[i, 0] + k % sizes[i, 0]
    y = lo[i, 1] + k // sizes[i, 0]
    a, b, c = tri.transpose(1, 2, 0)
    u, v = b - a
    r, s = c - a
    det = u * s - v * r
    dx, dy = x - a[0, i], y - a[1, i]
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = (dx * s[i] - dy * r[i]) / det[i]
        gamma = (dy * u[i] - dx * v[i]) / det[i]
    weights = np.column_stack((1 - beta - gamma, beta, gamma))
    ok = (weights >= 0).all(1)
    idx = y[ok] * w + x[ok]
    faces = f[i[ok]]
    weights = weights[ok] / z[faces]
    inv = weights.sum(1)
    buf = np.zeros(h * w)
    np.maximum.at(buf, idx, inv)
    win = buf[idx] == inv
    ids = np.zeros((h * w, 3), int)
    bary = np.zeros((h * w, 3), "f")
    ids[idx[win]] = faces[win]
    bary[idx[win]] = weights[win] / inv[win, None]
    buf[idx] = 1 / buf[idx]
    return buf.reshape(shape), ids.reshape(h, w, 3), bary.reshape(h, w, 3)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def normals(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    n = np.zeros_like(v)
    np.add.at(n, f, np.cross(b - a, c - a)[:, None])
    return unit(n)


def project(v, pose, K):
    p = (v - pose[:3, 3]) @ pose[:3, :3] @ K.T
    return p[:, :2] / p[:, 2:], p[:, 2]


def fit_offsets(v, n, f, data, fit):
    observations = []
    height = np.median(v[:-1, :, 2], axis=0)
    legs = (height > 0.10) & (height < 0.87)
    loose = legs | (height > height.max() - 0.10)
    hull = []
    for _, t, d, m, _, pose, K, obj, _ in data:
        if t not in fit:
            continue
        m = m & ~obj
        xy, z = project(v[t], pose, K)
        x, y = xy.round().astype(int).T
        side = abs((unit(pose[:3, 3] - v[t]) * n[t]).sum(1)) < 0.4
        inside = side & (x >= 0) & (y >= 0) & (x < m.shape[1]) & (y < m.shape[0])
        i = np.flatnonzero(inside)
        i = i[~obj[y[i], x[i]]]
        # Distance to the closest silhouette boundary along a grazing surface.
        field = cv2.distanceTransform((m | obj).astype("uint8"), 2, 3) - cv2.distanceTransform((~m & ~obj).astype("uint8"), 2, 3)
        limit = np.full(len(x), np.inf)
        limit[i] = field[y[i], x[i]] * z[i] / K[0, 0]
        hull.append(limit)
        edge = cv2.morphologyEx(d, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        y, x = np.where(m & (d > 0) & (edge < 0.08))
        p = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(K).T * d[y, x, None] @ pose[:3, :3].T + pose[:3, 3]
        dist, i = KDTree(v[t]).query(p)
        signed = ((p - v[t, i]) * n[t, i]).sum(1)
        ok = (dist < 0.18) & (signed > -0.04) & ((unit(pose[:3, 3] - p) * n[t, i]).sum(1) > 0.15)
        observations.append(np.column_stack((i[ok], signed[ok])))
    obs = np.concatenate(observations)
    groups = np.split(obs[obs[:, 0].argsort(), 1], np.bincount(obs[:, 0].astype(int), minlength=v.shape[1]).cumsum()[:-1])
    target = np.array([np.quantile(g, 0.60 if legs[i] else 0.5) if len(g) else 0 for i, g in enumerate(groups)])
    weight = np.minimum(1, np.array(list(map(len, groups))) / np.where(legs, 22, 50))
    for i, row in enumerate(np.stack(hull).T):
        valid = row[np.isfinite(row)]
        if len(valid) >= 5:
            bound = np.quantile(valid, 0.25)
            if bound < target[i] or legs[i]:
                target[i] += 0.28 * (np.clip(bound, -0.015, 0.10) - target[i])
                weight[i] = max(weight[i], 0.28)
    return smooth(f, target, weight, loose)


def refine(ep, cloth, n, f, evaluate, offsets):
    """Track local garment motion with masked depth, interpolating across held-out frames."""
    from scipy.ndimage import gaussian_filter1d

    num = np.zeros(cloth[:-1].shape[:2], dtype="f")
    den = np.zeros_like(num)
    for cam in ep.cameras:
        pose = ep.room_frame.to_room_pose(cam.world_T_cam)
        K = depth_k_from_rgb_k(cam.K, cam.depth_scale)
        ids = set(range(ep.frame_count)) - evaluate
        batch = []
        masks, objects = {}, {}
        for t, d in iter_depth_frames_m(ep.depth_mkv_path(cam.name), ids):
            if t not in batch:
                batch = sorted(ids.intersection(range(t // 32 * 32, t // 32 * 32 + 32)))
                masks = read_h5_masks(ep.human_mask_path(cam.name), batch)
                objects = read_h5_masks(ep.object_mask_path(cam.name), batch)
            xy, z = project(cloth[t], pose, K)
            cosine = (unit(pose[:3, 3] - cloth[t]) * n[t]).sum(1)
            x, y = xy.round().astype(int).T
            i = np.flatnonzero((cosine > 0.38) & (x >= 0) & (y >= 0) & (x < d.shape[1]) & (y < d.shape[0]))
            u, w = (xy[i] * np.array(masks[t].shape[::-1]) / d.shape[::-1]).astype(int).T
            i = i[masks[t][w, u] & ~objects[t][w, u]]
            dz = np.nan_to_num(z[i] - d[y[i], x[i]], nan=1.0)
            weight = cosine[i] ** 3 * np.maximum(0, 1 - (dz / 0.09) ** 2)
            num[t, i] += weight * dz * cosine[i]
            den[t, i] += weight
        print("Tracking", cam.name, flush=True)
    edges = sparse.coo_matrix((np.ones(f.size, dtype="f"), (f.ravel(), np.roll(f, 1, axis=1).ravel())), shape=(len(offsets),) * 2).tocsr()
    transition = sparse.diags(1 / np.maximum(1, np.asarray(edges.sum(1)).ravel())) @ edges
    for table in (num, den):
        gaussian_filter1d(table, 1.3, axis=0, output=table)
        for _ in range(3):
            table[:] = 0.5 * (table + (transition @ table.T).T)
    delta = (num / (den + 0.04)).clip(-0.035, 0.035)
    # Interior depth observations constrain expansion better than silhouette shrinkage.
    delta *= np.where(delta < 0, 0.22, 0.65)
    cloth[:-1] += n[:-1] * np.minimum(delta, 0.14 - offsets)[:, :, None]


STEPS = 15
SIZE = 2048


def camera_gain(front, source):
    """Estimate exposure and white balance from co-visible, non-dark samples."""
    shared = (front.min(1) > 15) & (source.min(1) > 15)
    if not shared.any():
        return np.ones(3)
    return np.clip(np.median(front[shared] / source[shared], axis=0), 0.7, 1.45)


def match_skin(color, regions, front):
    """Match warm skin chromaticity to the captured face while retaining shading."""

    def skin(rgb):
        r, g, b = rgb.astype("f").T
        return (r > 65) & (r > g + 9) & (g > b) & (b > 0.35 * r)

    face = front[(regions == "Face") & skin(front)]
    if not len(face):
        return
    target = np.median(face / face.mean(1, keepdims=True), axis=0)
    for part in ("Hand", "Neck", "ForeArm", "Head"):
        rows = np.flatnonzero(np.char.find(regions, part) >= 0)
        pixels = color[rows].reshape(-1, 3)
        mask = skin(pixels)
        if not mask.any():
            continue
        rgb = pixels[mask]
        delta = target - np.median(rgb / rgb.mean(1, keepdims=True), axis=0)
        pixels[mask] = (rgb + rgb.mean(1, keepdims=True) * delta).round().clip(0, 255)
        color[rows] = pixels.reshape(len(rows), -1, 3)


def seam_weights(rest, f, labels, known, views):
    """Spread valid view votes over a 4 cm band in the bind pose."""
    distances = KDTree(rest).sparse_distance_matrix(KDTree(rest[f].mean(1)), 0.02, output_type="coo_matrix")
    distances.data = np.exp(-0.5 * (distances.data / 0.01) ** 2)
    votes = np.zeros((len(f), views), dtype="f")
    np.add.at(votes, (np.arange(len(f))[:, None], labels), known)
    return (distances @ votes).astype("f")


def bake(v, f, data, fit, info=None):
    # Sample a triangular lattice in each tile at full capture resolution.
    grid = np.array([(STEPS - x - y, x, y) for y in range(STEPS + 1) for x in range(STEPS + 1 - y)], dtype="f") / STEPS
    observations = []
    scores = []
    coverage = []
    center = np.argmin(np.linalg.norm(grid - 1 / 3, axis=1))
    cameras = []
    levels = {}
    for name, t, d, _, rgb, pose, K, _, safe in data:
        if t not in fit:
            continue
        mask = cv2.resize(safe.astype("uint8"), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
        if not mask.any():
            continue
        xy, z = project(v[t], pose, K)
        scale = np.array(rgb.shape[1::-1]) / d.shape[1::-1]
        xy = (xy + 0.5) * scale - 0.5
        origin = np.floor(xy.min(0)).astype(int)
        shape = tuple((np.ceil(xy.max(0)).astype(int) - origin + 1)[::-1])
        depth, _, _ = raster(xy - origin, z, f, shape)
        a, b, c = xy[f].transpose(1, 0, 2)
        area = abs(np.linalg.det(np.stack([b - a, c - a], axis=1)))
        facing = (unit(pose[:3, 3] - v[t]) * normals(v[t], f)).sum(1)[f].mean(1)
        speed = np.linalg.norm(v[min(t + 1, len(v) - 2)] - v[max(t - 1, 0)], axis=1)[f].mean(1)
        i = np.flatnonzero(facing > 0)
        lap = cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_32F)
        local = cv2.boxFilter(lap * lap, -1, (17, 17))
        cx, cy = xy[f[i]].mean(1).round().astype(int).T
        sharp = np.sqrt(1 + local[cy.clip(0, len(mask) - 1), cx.clip(0, mask.shape[1] - 1)])
        score = facing[i] ** 2 * area[i] * sharp / (1 + speed[i] / 0.04)
        zz = z[f[i]] @ grid.T
        pixels = (grid @ (xy * z[:, None])[f[i]]) / zz[:, :, None]
        x, y = pixels.round().astype(int).transpose(2, 0, 1)
        ok = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
        ok &= abs(depth[y - origin[1], x - origin[0]] - zz) < 0.009
        x, y = x.clip(0, mask.shape[1] - 1), y.clip(0, mask.shape[0] - 1)
        ok &= mask[y, x] > 0
        measured = d[(y / scale[1]).astype(int), (x / scale[0]).astype(int)]
        ok &= (measured > 0) & (abs(measured - zz) < 0.035)
        quality = np.zeros(len(f), dtype="f")
        quality[i] = score * ok.mean(1) ** 2
        coverage.append(np.bincount(i, weights=ok.mean(1), minlength=len(f)))
        scores.append(quality)
        samples_rgb = rgb[y, x]
        cameras.append(name)
        observations.append((i, ok, samples_rgb))
        # Compare the same lattice point in each triangle, across all poses.
        sums, counts = levels.setdefault(name, (np.zeros((len(f), 3)), np.zeros(len(f))))
        valid = ok[:, center]
        sums[i[valid]] += samples_rgb[valid, center]
        counts[i[valid]] += 1

    means = {name: sums / np.maximum(counts[:, None], 1) for name, (sums, counts) in levels.items()}
    gains = {name: camera_gain(means["front"], values) for name, values in means.items()}
    print("Camera gains", gains, flush=True)
    # Diffuse view scores over adjacent triangles, then favor a common
    # observation for each anatomical region. Invalid samples never vote.
    quality = np.stack(scores, axis=1)
    incidence = sparse.csr_matrix((np.ones(f.size, dtype="f"), (np.repeat(np.arange(len(f)), 3), f.ravel())))
    neighbors = incidence @ incidence.T
    transition = sparse.diags(1 / np.asarray(neighbors.sum(1)).ravel()) @ neighbors
    support = quality.copy()
    for _ in range(16):
        support = transition @ support
    priority = support * (quality / np.maximum(quality.max(1, keepdims=True), 1e-8)) ** 0.15
    regions = np.full(len(f), "Body")
    if info is not None:
        nearest = KDTree(info.rest_joints_room).query(v[-1, f].mean(1))[1]
        regions = np.array(
            [
                next((part for part in ("LeftHand", "RightHand", "LeftToe", "RightToe") if name.startswith(part)), name).replace("Toe", "Foot")
                if name not in {"HeadEnd", "Jaw", "LeftEye", "RightEye", "Neck2"}
                else "Head"
                for name in info.joint_names
            ]
        )[nearest]
        # In the SOMA bind pose the face points from the head toward the eyes.
        joints = np.array(info.rest_joints_room)
        head = joints[info.joint_names.index("Head")]
        eyes = joints[[info.joint_names.index(side + "Eye") for side in ("Left", "Right")]].mean(0)
        forward = eyes - head
        forward[2] = 0
        regions[(regions == "Head") & ((v[-1, f].mean(1) - head) @ unit(forward) > 0.035)] = "Face"
        visible = np.stack(coverage, axis=1)
        for part in np.unique(regions):
            rows = regions == part
            total = quality[rows].sum(0)
            if part == "Face" or part.endswith(("Hand", "Foot")):
                # Rank complete views first, then use the next view only in holes.
                rank = np.argsort(np.argsort(total**0.25 * visible[rows].sum(0) ** 2))
                priority[rows] = (rank + 1) * (quality[rows] > 0)
                continue
            priority[rows] *= (0.1 + total / max(total.max(), 1e-8)) ** 5
    best = np.zeros((len(f), len(grid)), dtype="f")
    color = np.zeros((*best.shape, 3), dtype="uint8")
    labels = np.zeros(best.shape, dtype=int)
    for k, (i, ok, rgb_samples) in enumerate(observations):
        r, col = np.where(ok & (priority[i, k, None] > best[i]))
        best[i[r], col] = priority[i[r], k]
        labels[i[r], col] = k
        color[i[r], col] = (rgb_samples[r, col] * gains[cameras[k]]).round().clip(0, 255)

    # Spread winning frame/camera votes to vertices within 2 cm, then
    # interpolate across each tile. Never blend hidden samples or fine features.
    rest = v[-1]
    weights = seam_weights(rest, f, labels, best > 0, len(observations))
    blend = np.zeros_like(color, dtype="f")
    total_weight = np.zeros_like(best)
    protect = (regions == "Face") | np.char.endswith(regions, "Foot")
    for k, (i, ok, rgb_samples) in enumerate(observations):
        use = (~protect[i]) & (weights[f[i], k].max(1) > 0)
        rows = i[use]
        w = (weights[f[rows], k] @ grid.T) * ok[use]
        total_weight[rows] += w
        blend[rows] += w[:, :, None] * rgb_samples[use] * gains[cameras[k]]
    valid = total_weight > 0
    color[valid] = (blend[valid] / total_weight[valid, None]).round().clip(0, 255)
    match_skin(color, regions, means["front"])
    known = best > 0
    print("Coverage", known.mean(), flush=True)
    if not known.any():
        raise ValueError("No visible texture samples")
    points = grid @ v[-1, f]
    color[~known] = color[known][KDTree(points[known]).query(points[~known])[1]]
    # Weld only coincident edge samples, leaving chart interiors untouched.
    edge = (grid == 0).any(1)
    _, groups = np.unique(np.round(points[:, edge].reshape(-1, 3), 5), axis=0, return_inverse=True)
    values = color[:, edge].reshape(-1, 3)
    sums = np.zeros((groups.max() + 1, 3))
    np.add.at(sums, groups, values)
    color[:, edge] = (sums / np.bincount(groups)[:, None])[groups].round().reshape(len(f), -1, 3)
    return atlas(f, color)


def atlas(f, color):
    # One padded tile per triangle. Shared endpoints interpolate identical colors on both sides.
    i = np.arange(len(f))
    origins = np.column_stack((i % 100, i // 100)) * 20
    uv = (origins[:, None, :] + np.array([[2.5, 2.5], [17.5, 2.5], [2.5, 17.5]])).reshape(-1, 2) / SIZE
    image = np.zeros((SIZE, SIZE, 3), np.uint8)
    grid = np.array([(x, y) for y in range(STEPS + 1) for x in range(STEPS + 1 - y)])
    if color.ndim == 2:
        color = np.einsum("ijk,lj->ilk", color[f], np.column_stack((STEPS - grid.sum(1), grid)) / STEPS).round()
    for y in range(20):
        for x in range(20):
            nearest = np.argmin(((grid - [x - 2, y - 2]) ** 2).sum(1))
            image[origins[:, 1] + y, origins[:, 0] + x] = color[:, nearest]
    return uv.astype("f"), cv2.copyMakeBorder(
        image[: ((len(f) + 99) // 100) * 20, :2000], 0, SIZE - ((len(f) + 99) // 100) * 20, 0, 48, cv2.BORDER_REPLICATE
    )


def mask_iou(pred, gt, obj):
    intersection, union = pred & gt, pred | gt
    return float((intersection & ~obj).sum() / max(1, (union & ~obj).sum())), float(intersection.sum() / max(1, union.sum()))


def evaluate_mesh(v, f, data, evaluate, color=None):
    scores = {}
    raw = {}
    errors = {}
    previews = []
    for name, t, d, m, rgb, pose, K, obj, _ in data:
        if t not in evaluate:
            continue
        depth, ids, bary = raster(*project(v[t], pose, K), f, d.shape)
        hit = depth > 0
        filtered, unfiltered = mask_iou(hit, m, obj)
        scores.setdefault(name, []).append(filtered)
        raw.setdefault(name, []).append(unfiltered)
        hit &= ~obj
        m = m & ~obj
        valid = hit & m & (d > 0) & np.isfinite(d)
        errors.setdefault(name, []).append(abs(depth[valid] - d[valid]) * 1000)
        if t == min(evaluate):
            capture = cv2.resize(rgb, d.shape[::-1])
            overlay = capture.copy()
            if color is None:
                overlay[hit] = [126, 173, 210]
            else:
                uv, image = color
                lookup = {tuple(face): i for i, face in enumerate(f)}
                face_ids = [lookup[tuple(face)] for face in ids[hit]]
                coords = (uv.reshape(-1, 3, 2)[face_ids] * bary[hit, :, None]).sum(1) * SIZE - 0.5
                overlay[hit] = image[tuple(coords.round().astype(int).T[::-1])]
            cv2.drawContours(overlay, cv2.findContours(m.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (255, 180, 0), 1)
            err = np.full_like(capture, 32)
            err[valid] = cv2.applyColorMap(np.clip(abs(depth - d) * 2500, 0, 255).astype("uint8"), cv2.COLORMAP_TURBO)[valid, ::-1]
            y, x = np.where(hit)
            region = np.s_[max(0, y.min() - 10) : y.max() + 11, max(0, x.min() - 10) : x.max() + 11]
            panels = [capture, overlay, err] if color is None else [overlay, err]
            previews.append(np.hstack([p[region] for p in panels]))
    iou = {k: float(np.mean(a)) for k, a in scores.items()}
    all_errors = np.concatenate([np.concatenate(a) for a in errors.values()])
    for k, a in errors.items():
        e = np.concatenate(a)
        print(k, iou[k], np.median(e), 100 * np.mean(e <= 50))
    return (
        iou,
        float(np.mean(list(iou.values()))),
        float(np.median(all_errors)),
        float(100 * np.mean(all_errors <= 50)),
        previews,
        {k: float(np.mean(a)) for k, a in raw.items()},
    )


def detail_strip(path, v, f, data, frame, uv, image):
    """Render held-out crops at capture resolution without silhouette overlays."""
    from PIL import Image

    panels = []
    lookup = {tuple(face): i for i, face in enumerate(f)}
    for name, t, d, _, rgb, pose, K, obj, _ in data:
        if t != frame or name not in {"front", "left"}:
            continue
        xy, z = project(v[t], pose, K)
        scale = np.array(rgb.shape[1::-1]) / d.shape[1::-1]
        xy = (xy + 0.5) * scale - 0.5
        lo = np.maximum(0, np.floor(xy.min(0)).astype(int) - 5)
        hi = np.minimum(rgb.shape[1::-1], np.ceil(xy.max(0)).astype(int) + 6)
        crop = np.s_[lo[1] : hi[1], lo[0] : hi[0]]
        capture = rgb[crop]
        depth, ids, bary = raster(xy - lo, z, f, capture.shape[:2])
        hit = (depth > 0) & (cv2.resize(obj.astype("uint8"), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST)[crop] == 0)
        render = np.full_like(capture, 32)
        faces = [lookup[tuple(face)] for face in ids[hit]]
        coords = (uv.reshape(-1, 3, 2)[faces] * bary[hit, :, None]).sum(1) * SIZE - 0.5
        render[hit] = image[tuple(coords.round().astype(int).T[::-1])]
        sections = [("Face and neckline", 0, 0.24), ("Hands", 0.44, 0.66)] if name == "front" else [("Trousers and shoes", 0.69, 1)]
        for title, start, end in sections:
            rows = slice(int(len(render) * start), int(len(render) * end))
            pair = np.hstack((capture[rows], render[rows]))
            panel = cv2.resize(pair, (1024, round(1024 * len(pair) / pair.shape[1])), interpolation=cv2.INTER_CUBIC)
            header = np.full((50, 1024, 3), 25, np.uint8)
            for x, label in [(12, title + " / Capture"), (524, "Clothed render / " + name)]:
                cv2.putText(header, label, (x, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 1, cv2.LINE_AA)
            panels.extend([header, panel])
    if panels:
        Image.fromarray(np.vstack(panels)).save(path)


def record(path, ep, v, j, f, info, cloth, uv, image):
    import rerun as rr

    rec = rr.RecordingStream("simtwin_person")
    temp = path.with_suffix(".raw.rrd")
    rec.save(temp)
    rec.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    bare = "person/bare/mesh"
    dressed = "person/clothed/mesh"
    joints = "person/joints"
    rec.log(bare, rr.Mesh3D.from_fields(triangle_indices=f), static=True)
    rec.log(
        dressed,
        rr.Mesh3D.from_fields(
            triangle_indices=np.arange(f.size).reshape(-1, 3),
            vertex_texcoords=uv,
            albedo_texture_buffer=image.tobytes(),
            albedo_texture_format=rr.encodings.ImageFormat(width=SIZE, height=SIZE, color_model="RGB", channel_datatype="U8"),
        ),
        static=True,
    )
    rec.log(joints, rr.AnyValues(joint_names=info.joint_names, parent_ids=info.parent_ids), static=True)
    for start in range(0, ep.frame_count, 32):
        sl = slice(start, min(start + 32, ep.frame_count))
        indexes = [
            rr.TimeColumn("frame_index", sequence=ep.frame_indices[sl]),
            rr.TimeColumn("video_time", duration=ep.times_ns[sl].astype("timedelta64[ns]")),
        ]
        for entity, points in [(bare, v[sl]), (dressed, cloth[sl][:, f.ravel()]), (joints, j[sl])]:
            columns = (
                rr.Points3D.columns(positions=points.reshape(-1, 3))
                if entity == joints
                else rr.Mesh3D.columns(vertex_positions=points.reshape(-1, 3))
            )
            rec.send_columns(entity, indexes=indexes, columns=columns.partition([points.shape[1]] * len(points)))
    rec.flush()
    rec.disconnect()
    subprocess.run(["rerun", "rrd", "optimize", "--output", str(path), str(temp)], check=True)
    temp.unlink()


def reconstruct(out, ep, v, j, f, info, fit, evaluate, data):
    import trimesh
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    n = np.stack([normals(a, f) for a in v])
    offsets = fit_offsets(v, n, f, data, fit)
    cloth = (v + n * offsets[None, :, None]).astype("f")
    refine(ep, cloth, n, f, evaluate, offsets)
    if not np.isfinite(cloth).all():
        raise ValueError("Nonfinite mesh")
    print("Lowest point", cloth[:-1, :, 2].min())
    uv, image = bake(cloth, f, data, fit, info)
    texture = out / "clothed_texture.png"
    template = out / "clothed_template.glb"
    track = out / "person_track.rrd"
    pic = Image.fromarray(image)
    pic.save(texture)
    visual = trimesh.visual.TextureVisuals(uv=uv * [1, -1] + [0, 1], image=pic)
    trimesh.Trimesh(cloth[-1, f.ravel()], np.arange(f.size).reshape(-1, 3), visual=visual, process=False).export(template)
    trimesh.Trimesh(v[-1], f, process=False).export(out / "bare_template.glb")
    save_json_record(info, out / "skinning_info.json")
    bi, bm, bd, bp, bare, br = evaluate_mesh(v, f, data, evaluate)
    ci, cm, cd, cp, dressed, cr = evaluate_mesh(cloth, f, data, evaluate, (uv, image))
    preview = np.full((1400, 1120, 3), 28, np.uint8)
    for i, (name, left, right) in enumerate(zip(bi, bare, dressed, strict=True)):
        panels = [*np.hsplit(left, 3), *np.hsplit(right, 2)]
        panels[2], panels[3] = panels[3], panels[2]
        for k, panel in enumerate(panels):
            x, y = 224 * k, 350 * i
            label = [name + " RGB", "Bare", "Clothed", "Error (bare)", "Error (clothed)"][k]
            cv2.putText(preview, label, (x + 10, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (230, 230, 230), 1, cv2.LINE_AA)
            scale = min(220 / panel.shape[1], 310 / panel.shape[0])
            resized = cv2.resize(panel, None, fx=scale, fy=scale)
            h, w = resized.shape[:2]
            x += (224 - w) // 2
            preview[y + 35 : y + 35 + h, x : x + w] = resized
    Image.fromarray(preview).save(out / "preview_compare.png")
    detail_strip(out / "face_hands_shoes_detail.png", cloth, f, data, min(evaluate), uv, image)
    record(track, ep, v, j, f, info, cloth, uv, image)
    report = PersonEvalReport(
        ep.episode_id,
        "SOMA-X low MHR CPU",
        ep.frame_count,
        v.shape[1],
        len(f),
        template.name,
        texture.name,
        track.name,
        True,
        len(evaluate),
        bm,
        cm,
        dict(bi),
        dict(ci),
        bd,
        cd,
        bp,
        cp,
        float(np.maximum(offsets, 0).mean() * 1000),
        float(offsets.max() * 1000),
        f"Visibility-filtered IoU bare {bm:.5f}, clothed {cm:.5f}. Raw IoU bare {np.mean(list(br.values())):.5f} {br}, clothed {np.mean(list(cr.values())):.5f} {cr}. Valid overlapping human depth within 5 cm, bare {bp:.4f}%, clothed {cp:.4f}%. Tracked normal offsets cannot swing or separate trouser hems. Dynamic cloth needs garment panels, seams, material parameters and a contact solver with body and self collision.",
    )
    save_json_record(report, out / "person_metrics.json")
