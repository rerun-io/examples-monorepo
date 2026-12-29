"""Capture-driven head accessories and skin."""

import cv2
import h5py
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree  # pyrefly: ignore[missing-module-attribute]  # compiled SciPy export
from trimesh.visual.material import PBRMaterial

from simtwin import person
from simtwin import person_align as align
from simtwin import person_eval as ev
from simtwin import person_parts_io as io


def training_ids(count: int, folder=None, held_out_frames=ev.MAIN_HELD_OUT_FRAMES) -> tuple[int, ...]:
    safe = align.training_frames(range(count), held_out_frames)
    labeled = set()
    if folder is not None:
        for c in ev.VIEWS:
            path = folder / f"{c}.h5"
            if path.is_file():
                with h5py.File(path) as h:
                    labeled.update(map(int, h["frame_indices"][:]))
    chosen = []
    for group in (sorted(labeled.intersection(safe)), sorted(set(safe) - labeled)):
        chosen.extend(group[i] for i in np.linspace(0, len(group) - 1, min(20 - len(chosen), len(group)), dtype=int))
    return tuple(sorted(chosen))


def has_glasses(pixels: dict[int, int]) -> bool:
    """Count each frontal training instant once, even if two cameras see the rims."""
    return sum(n >= 150 for n in pixels.values()) >= 3 and bool(np.median(list(pixels.values())) >= 150)


def has_rear_bun(rear_y: np.ndarray, scalp_y: float) -> bool:
    """Ignore isolated votes and short hair close to the occiput."""
    return len(rear_y) > 60 and bool(np.percentile(rear_y, 95) > max(0.136, scalp_y + 0.025))


def wire(path):
    tangent = person.unit(np.gradient(path, axis=0))
    u = person.unit(np.cross(tangent, [0, 1, 0] if np.ptp(path[:, 1]) < 0.001 else [0, 0, 1]))
    v = np.cross(tangent, u)
    a = np.arange(8)[:, None] * np.pi / 4
    points = path[:, None] + 0.00055 * (u[:, None] * np.cos(a) + v[:, None] * np.sin(a))
    i = np.arange((len(path) - 1) * 8)
    j = i // 8 * 8 + (i + 1) % 8
    return points.reshape(-1, 3), np.vstack([np.stack([i, j, i + 8], 1), np.stack([j, j + 8, i + 8], 1)])


def glasses(eyes, head):
    x, y, z = np.abs(eyes).mean(0)
    front = head[(abs(head[:, 0]) < 0.012) & (abs(head[:, 2] - z) < 0.009), 1].min() - 0.005
    a = np.linspace(0, 2 * np.pi, 57)
    paths = [np.array([[s * (x - 0.023), front, z] for s in [-1, 1]])]
    # Let rims curve back toward the temples while keeping the nose bridge clear.
    for s in [-1, 1]:
        rim_x = x * s + 0.023 * np.cos(a)
        rim_z = z + 0.01932 * np.sin(a)
        rim_y = np.full_like(a, front)
        if len(head) > 1:
            surface = head[head[:, 1] < 0]
            tree = cKDTree(surface[:, [0, 2]])
            _, nearest = tree.query(np.column_stack([rim_x, rim_z]), k=min(6, len(surface)))
            rim_y = surface[nearest.reshape(len(a), -1), 1].min(1) - 0.005
            rim_y = np.minimum(rim_y, front + 0.018 * np.clip((abs(rim_x) - 0.009) / 0.046, 0, 1))
        hinge = rim_y[0 if s > 0 else len(a) // 2]
        paths.extend(
            [
                np.stack([rim_x, rim_y, rim_z], 1),
                np.array([[s * (x + 0.023), hinge, z], [s * 0.071, hinge + 0.014, z], [s * 0.078, 0, z - 0.008], [s * 0.077, 0.016, z - 0.024]]),
            ]
        )
    pieces = [wire(p) for p in paths]
    return np.vstack([v for v, f in pieces]), np.vstack([f + sum(len(p[0]) for p in pieces[:i]) for i, (v, f) in enumerate(pieces)])


def labels_at(folder, c, t, held=ev.MAIN_HELD_OUT_FRAMES):
    if t in held:
        return None
    if folder is not None and (folder / f"{c}.h5").is_file():
        with h5py.File(folder / f"{c}.h5") as h:
            rows = np.flatnonzero(h["frame_indices"][:] == t)
            if len(rows):
                return h["labels"][int(rows[0])]
    return None


def skin_gate(labels, valid):
    support = valid if labels is None else valid & (labels == 1)
    return cv2.erode(support.astype("uint8"), np.ones((5, 5), "uint8")).astype(bool)


def fuse(cache, b, ids, cal, folder, origin, rot, segment, held):
    # Probe radial offsets and a rear volume in the moving head frame.
    local = (b.verts[ids[0]] - origin[ids[0]]) @ rot[ids[0]].T
    grid = np.mgrid[-0.09:0.091:0.006, 0.07:0.211:0.006, -0.05:0.191:0.006].reshape(3, -1).T
    scalp = np.unique(b.faces[np.isin(b.faces, segment).all(1)])
    offsets = np.linspace(0.006, 0.017, 12)
    rays = local[scalp, None] + person.normals(local, b.faces)[scalp, None] * offsets[:, None]
    grid = np.vstack([grid, rays.reshape(-1, 3)])
    best = 0.0
    detail = None
    # Preserve ink at camera resolution by selecting a single view per exposed triangle.
    arm_score = np.zeros(len(b.faces))
    arm_view = np.full(len(b.faces), -1)
    arm_xy = np.zeros((len(b.faces), 3, 2), "f")
    views = []
    hand_best = np.zeros(len(local))
    hand_rgb = np.zeros_like(local)
    depth_fit = np.zeros(rays.shape[:2])
    votes = np.zeros(len(grid))
    rgb = np.zeros_like(local)
    hair_rgb = np.zeros_like(local)
    hair_weight = np.zeros(len(local))
    weight = np.zeros(len(local))
    seen = np.zeros(len(local))
    skin = np.zeros(len(local))
    pixels = {}
    for t in ids:
        v = b.verts[t]
        n = person.normals(v, b.faces)
        for c in ev.VIEWS:
            pose = cache.cam_poses[c]
            key = c, t
            valid = cache.human_mask[key] & ~cache.object_mask[key]
            im = cache.rgb[key]
            labels = labels_at(folder, c, t, held)

            depth = cv2.resize(cache.depth_m[key], valid.shape[::-1], interpolation=cv2.INTER_NEAREST)

            def sample(points, pose=pose, c=c, valid=valid):
                xy, z = person.project(points, pose, cache.cam_K[c])
                x, y = xy.round().astype(int).T
                ok = (x >= 0) & (y >= 0) & (x < cache.width) & (y < cache.height)
                x = x.clip(0, cache.width - 1)
                y = y.clip(0, cache.height - 1)
                return x, y, z, ok & valid[y, x], xy

            x, y, z, ok, _ = sample(grid @ rot[t] + origin[t])
            dark = im[y, x].mean(1) < 85 if labels is None else labels[y, x] == 2
            d = depth[y, x]
            residual = abs(d - z)
            depth_fit += (ok * dark * np.exp(-residual / 0.012))[-scalp.size * len(offsets) :].reshape(rays.shape[:2])
            votes += ok * dark * (1.0 + 0.5 * (abs(d - z) < 0.025)) - 0.8 * (~ok) - 0.6 * ((d > z + 0.035) & (d < 6))
            x, y, z, ok, xy = sample(v)
            ok &= abs(person.raster(xy, z, b.faces, valid.shape)[0][y, x] - z) < 0.013
            angle = (n * person.unit(pose[:3, 3] - v)).sum(1).clip(0, 1)
            i = cal.cameras.index(c)
            col = im[y, x] * cal.gains[i] + cal.biases[i]
            gate = skin_gate(labels, valid)
            eligible = ok & (angle > 0.30) & gate[y, x]
            eligible &= abs(depth[y, x] - z) < 0.045
            quality = angle**3 * eligible * np.exp(-abs(depth[y, x] - z) / 0.04)
            if labels is not None:
                # Prefer one instant across the arm to keep line art continuous.
                score_arm = quality[b.faces].min(1)
                score_arm *= np.where(score_arm > 0.10, 1 + 8 * (t == ids[0]), 1)
                update = (score_arm > np.maximum(arm_score, 0.10)) & (local[b.faces, 2].max(1) < -0.14)
                if update.any():
                    arm_score[update] = score_arm[update]
                    arm_xy[update] = xy[b.faces[update]]
                    arm_view[update] = len(views)
                    views.append((im, gate, cal.gains[i], cal.biases[i]))
            better = quality > hand_best
            hand_rgb[better] = col[better]
            hand_best[better] = quality[better]
            hair_weight_view = angle**3 * ok * ((labels[y, x] == 2) if labels is not None else (col.mean(1) < 85))
            hair_rgb += col * hair_weight_view[:, None]
            hair_weight += hair_weight_view
            # Use one coherent frontal view for fine facial detail.
            look = person.unit(pose[:3, 3] - origin[t])
            frontal = max(0.0, -look @ rot[t, 1])
            if frontal > 0.55 and labels is not None:
                pixels[t] = max(pixels.get(t, 0), int(((labels == 6) & valid).sum()))
            upright = max(0.0, rot[t, 2, 2])
            face = (local[:, 1] < -0.075) & (abs(local[:, 0]) < 0.05) & (abs(local[:, 2] - 0.043) < 0.055)
            patch = im[y[face].min() : y[face].max() + 1, x[face].min() : x[face].max() + 1]
            sharp = cv2.Laplacian(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY), cv2.CV_32F).std()
            score = frontal**4 * upright**6 * sharp * eligible[face].mean()
            if score > best:
                print("frontal", t, c, frontal, upright, score)
                best = score
                # Bootstrap masks cover the eyes with the whole lens, including transparent pixels.
                lens_gate = gate if labels is None else skin_gate(np.isin(labels, [1, 6]), valid)
                detail = (xy, ok, im, cal.gains[i], cal.biases[i], lens_gate)
            w = angle**5 * eligible
            rgb += col * w[:, None]
            weight += w
            seen += ok & (angle > 0.4)
            skin += ok & (angle > 0.4) & ((labels[y, x] == 1) if labels is not None else ((col[:, 0] > 95) & (col[:, 0] > col[:, 2] * 1.18)))
    rgb /= np.maximum(weight[:, None], 1e-8)
    hands = (local[:, 2] < -0.14) & (hand_best > 0.1)
    rgb[hands] = 0.65 * rgb[hands] + 0.35 * hand_rgb[hands]
    hair_rgb /= np.maximum(hair_weight[:, None], 1e-8)
    sampled = hair_weight > 0.05
    if sampled.any():
        hair_rgb[~sampled] = hair_rgb[sampled][cKDTree(local[sampled]).query(local[~sampled])[1]]
    good = weight > 0.05
    rgb[~good] = rgb[good][cKDTree(local[good]).query(local[~good])[1]]
    votes /= len(ids) * 4
    cut = len(grid) - rays.shape[0] * len(offsets)
    radial = votes[cut:].reshape(-1, len(offsets))
    thickness = np.full(len(local), 0.009)
    thickness[scalp] = offsets[np.argmax(depth_fit + radial, axis=1)]
    crown = np.clip((local[:, 2] - 0.095) / 0.04, 0, 1)
    thickness = np.minimum(0.017, thickness + 0.006 * crown)
    temples = (abs(local[:, 0]) > 0.054) & (abs(local[:, 0]) < 0.09) & (local[:, 2] > -0.015) & (local[:, 1] > -0.09) & (local[:, 1] < 0.04)
    nape = (local[:, 1] > 0.05) & (local[:, 1] < 0.12) & (abs(local[:, 0]) < 0.075) & (local[:, 2] > -0.045)
    segment = np.union1d(segment, np.flatnonzero((temples | nape) & (hair_weight > 0.12 * np.maximum(seen, 1))))
    arms = arm_view, arm_xy, views
    return local, grid[:cut], votes[:cut], rgb, skin / np.maximum(seen, 1), pixels, thickness, hair_rgb, detail, segment, arms


def atlas(rgb, faces, uv, detail=None, arms=None):
    size = 4096 if detail is not None else 2048
    tex = np.zeros((size, size, 3), "uint8")
    for start in range(0, size, 128):
        depth, idx, bary = person.raster(
            uv.reshape(-1, 2) * size - [0.5, start + 0.5], np.ones(faces.size), np.arange(faces.size).reshape(-1, 3), (128, size)
        )
        mask = depth > 0
        corners = faces.ravel()[idx[mask]]
        weights = bary[mask, :, None]
        color = (rgb[corners] * weights).sum(1)
        if detail is not None:
            proj, blend, image, gain, bias, gate = detail
            coords = (proj[corners] * weights).sum(1)
            x, y = coords.round().astype(int).T
            fine = image[y.clip(0, len(image) - 1), x.clip(0, image.shape[1] - 1)] * gain + bias
            inside = gate[y.clip(0, len(image) - 1), x.clip(0, image.shape[1] - 1)]
            color += inside[:, None] * ((blend[corners, None] * weights).sum(1)) * (fine - color)
        if arms is not None:
            arm_view, arm_xy, views = arms
            tri = idx[mask, 0] // 3
            source = arm_view[tri]
            for view in np.unique(source[source >= 0]):
                rows = np.flatnonzero(source == view)
                image, gate, gain, bias = views[view]
                x, y = (arm_xy[tri[rows]] * weights[rows]).sum(1).round().astype(int).T
                valid = gate[y, x]
                # Match low-frequency illumination across views while keeping ink contrast.
                samples = image[y[valid], x[valid]] * gain + bias
                base = color[rows[valid]]
                contrast = np.clip((base.mean(1) - samples.mean(1)) / 32, 0, 1)
                color[rows[valid]] = base + (0.42 + 0.58 * contrast[:, None]) * (samples - base)
        tex[start : start + 128][mask] = color.clip(1, 255)
    hole = tex.max(2) == 0
    tex[hole] = cv2.dilate(tex, np.ones((5, 5), "uint8"))[hole]
    return tex


def hair(b, local, grid, votes, segment, rot, origin, ref, rgb, thickness, cache, folder, cal, held):
    selected = np.isin(b.faces, segment).all(1)
    indices, f = np.unique(b.faces[selected], return_inverse=True)
    f = f.reshape(-1, 3)
    normals = person.normals(local, b.faces)[indices]
    base = local[indices]
    rear = grid[(grid[:, 1] > 0.095) & (votes > 0.37)]
    print("rear", len(rear), np.percentile(rear, [5, 50, 95], axis=0) if len(rear) else None)
    offset = np.maximum(0.005, thickness[indices] - 0.004 * np.exp(-((base[:, 0] / 0.005) ** 2)))
    has_bun = has_rear_bun(rear[:, 1], float(base[:, 1].max()))
    print("rear bun", has_bun)
    if has_bun:
        # Allow for the hair above the fitted scalp at the crown and temples.
        lift = np.clip((base[:, 2] - 0.090) / 0.045, 0, 1)
        offset = np.maximum(0.005, offset - 0.002 * (1 - lift))
    else:
        wave = np.sin(180 * base[:, 0] + 2 * np.sin(95 * base[:, 1])) * np.cos(140 * base[:, 2])
        offset = np.clip(offset + 0.0018 * wave, 0.005, 0.017)
    mesh = trimesh.Trimesh(base + normals * offset[:, None], f, process=False).subdivide()
    trimesh.smoothing.filter_taubin(mesh, iterations=6)
    cap = np.asarray(mesh.vertices)
    uv = b.uv_st2[selected].copy()
    uv[:, :, 1] = 1 - uv[:, :, 1]
    a, d, e = uv.transpose(1, 0, 2)
    ad, de, ea = (a + d) / 2, (d + e) / 2, (e + a) / 2
    uv = np.stack([a, ad, ea, ad, d, de, ea, de, e, ad, de, ea], 1).reshape(-1, 3, 2) * 0.75
    colors = rgb[indices][cKDTree(base).query(cap)[1]]
    f = np.asarray(mesh.faces)
    if has_bun:
        lo, hi = np.percentile(rear, [8, 92], axis=0)
        center = (lo + hi) / 2
        center[0] += 0.0035  # Positive local X points to the wearer’s left.
        radius = ((hi - lo) / 2 + 0.006).clip(0.025, 0.047)
        center[1] = min(center[1], 0.083 + radius[1])
        bun = trimesh.creation.icosphere(subdivisions=3)
        unit = np.asarray(bun.vertices)
        uvb = np.stack([0.875 + 0.035 * np.arctan2(unit[:, 1], unit[:, 0]), 0.5 + 0.3 * np.arcsin(unit[:, 2])], 1)[bun.faces]
        seam = np.ptp(uvb[:, :, 0], axis=1) > 0.12
        uvb[:, :, 0] += (seam[:, None] & (uvb[:, :, 0] < 0.875)) * (0.07 * np.pi)
        uv = np.vstack([uv, uvb])
        f = np.vstack([f, bun.faces + len(cap)])
        cap = np.vstack([cap, center + unit * radius])
        colors = np.vstack([colors, colors[cKDTree(base).query(center + unit * radius)[1]]])
    # Project the actual shell, including the bun. Use the same instant for all four cameras.
    world = cap @ rot[ref] + origin[ref]
    normal = person.normals(world, f)
    accum = np.zeros_like(colors)
    total = np.zeros(len(world))
    for c in ev.VIEWS:
        pose = cache.cam_poses[c]
        xy, depth = person.project(world, pose, cache.cam_K[c])
        x, y = xy.round().astype(int).T
        valid = cache.human_mask[c, ref] & ~cache.object_mask[c, ref]
        labels = labels_at(folder, c, ref, held)
        if labels is not None:
            valid &= labels == 2
        x = x.clip(0, cache.width - 1)
        y = y.clip(0, cache.height - 1)
        visible = abs(person.raster(xy, depth, f, valid.shape)[0][y, x] - depth) < 0.012
        angle = (normal * person.unit(pose[:3, 3] - world)).sum(1).clip(0, 1)
        weight = angle**6 * visible * valid[y, x]
        i = cal.cameras.index(c)
        accum += weight[:, None] * (cache.rgb[c, ref][y, x] * cal.gains[i] + cal.biases[i])
        total += weight
    colors = (accum + 0.03 * colors) / (total[:, None] + 0.03)
    track = io.compute_local_frame_skinning(
        (cap @ rot[ref] + origin[ref]).astype("f"), b.verts[ref, indices], b.verts[:, indices], min_clearance_m=0.004
    )
    pokes = max(
        io.count_poke_through_vertices(v[indices], person.normals(v, b.faces)[indices], np.ones(len(indices), bool), g, margin_m=-0.003)
        for v, g in zip(b.verts, track, strict=True)
    )
    return track, f, uv.astype("f"), atlas(colors, f, uv), pokes


def build(ep, b, assets, cache, ids, cal, folder, held=ev.MAIN_HELD_OUT_FRAMES):
    if set(held).intersection(ids) or set(held).intersection(cal.training_ids):
        raise ValueError("Training data contains holdouts")
    model, *_ = align.layer(ep, assets, "mid")
    names = list(model.public_joint_names)[1:]
    bones = np.array(list(model.public_joint_names))[model.public_skinning_weights().numpy().argmax(1)]
    j = b.joints
    origin = j[:, names.index("Head")]
    eyes = j[:, [names.index("LeftEye"), names.index("RightEye")]]
    x = person.unit(eyes[:, 0] - eyes[:, 1])
    y = person.unit(np.cross(j[:, names.index("HeadEnd")] - origin, x))
    up = person.unit(np.cross(x, y))
    delta = eyes.mean(1) - origin
    forward = person.unit(delta - (delta * up).sum(1, keepdims=True) * up)
    if np.any((forward * y).sum(1) > -0.99):
        raise ValueError("Eye direction disagrees with head axes")
    print("Verified forward direction", len(delta), "frames")
    rot = np.stack([x, -forward, up], 1)
    ref = ids[0]
    with np.load(assets / "SOMA_neutral.npz") as asset:
        segment = np.union1d(asset["segment_hair"], asset["segment_haircap"])
    local, grid, votes, rgb, skin, pixels, thickness, hair_rgb, detail, segment, arms = fuse(cache, b, ids, cal, folder, origin, rot, segment, held)
    if detail is None:
        detail = (np.zeros((len(local), 2)), np.zeros(len(local), bool), np.zeros((1, 1, 3)), 1, 0, np.zeros((1, 1), bool))
    proj, ok, image, gain, bias, gate = detail
    distance = cv2.distanceTransform(gate.astype("uint8"), cv2.DIST_L2, 5)
    gate = 0.5 - 0.5 * np.cos(np.pi * np.minimum(distance / 16, 1))
    blend = ok * np.clip((-local[:, 1] - 0.036) / 0.043, 0, 1) * np.clip((0.078 - abs(local[:, 0])) / 0.043, 0, 1)
    blend *= (local[:, 2] > -0.055) & (local[:, 2] < 0.13)
    blend = 0.5 - 0.5 * np.cos(np.pi * blend)
    # Smooth only the multi-view jaw base, before adding the eye and mouth detail.
    jaw = (local[:, 1] < -0.025) & (abs(local[:, 2] - 0.015) < 0.07) & (abs(local[:, 0]) < 0.085)
    if jaw.sum() >= 16:
        neighbors = cKDTree(local[jaw]).query(local[jaw], k=16)[1]
        rgb[jaw] = 0.25 * rgb[jaw] + 0.75 * rgb[jaw][neighbors].mean(1)
    px, py = proj.round().astype(int).T
    match = (blend > 0.4) & (gate[py.clip(0, len(image) - 1), px.clip(0, image.shape[1] - 1)] > 0.65)
    if match.any():
        bias = rgb[match].mean(0) - (image[py[match], px[match]] * gain).mean(0)
    head = np.isin(bones, ["Head", "HeadEnd", "Jaw", "LeftEye", "RightEye", "Neck2", "Neck1"])
    visible = head | np.array(["Hand" in name for name in bones])
    for side in ["Left", "Right"]:
        arm = np.isin(bones, [side + "ForeArm", side + "Arm"])
        wrist = j[ref, names.index(side + "Hand")]
        dist = np.linalg.norm(b.verts[ref] - wrist, axis=1)
        reach = 0.025
        for r in np.arange(0.025, 0.48, 0.025):
            ring = skin[arm & (abs(dist - r) < 0.025)]
            if not len(ring) or ring.mean() < 0.28:
                break
            reach = r + 0.025
        visible |= arm & (dist < reach + (0.040 if reach < 0.15 else -0.027))
        print(side, reach)
    collar = np.isin(bones, ["Chest", "LeftShoulder", "RightShoulder"])
    visible |= collar & (cKDTree(local[head]).query(local)[0] < 0.025)
    keep = visible[b.faces].any(1)
    parts = {}
    for name, mask in [("body_skin", keep), ("body_collision", ~keep)]:
        indices, f = np.unique(b.faces[mask], return_inverse=True)
        f = f.reshape(-1, 3)
        uv = b.uv_st2[mask].copy()
        uv[:, :, 1] = 1 - uv[:, :, 1]
        tex = (
            atlas(rgb[indices], f, uv, (proj[indices], blend[indices], image, gain, bias, gate), (arms[0][mask], arms[1][mask], arms[2]))
            if name == "body_skin"
            else None
        )
        parts[name] = (b.verts[:, indices], f, uv, tex, 0)
    print("rim counts", pixels)
    if has_glasses(pixels):
        v, f = glasses((eyes[ref] - origin[ref]) @ rot[ref].T, local[head])
        parts["glasses"] = ((v @ rot + origin[:, None]).astype("f"), f, np.zeros((*f.shape, 2), "f"), np.full((8, 8, 3), [58, 50, 46], "uint8"), 0)
    parts["hair"] = hair(b, local, grid, votes, segment, rot, origin, ref, hair_rgb, thickness, cache, folder, cal, held)
    return names, parts


def export(ep, out, parts):
    specs = []
    for name, (track, f, uv, tex, pokes) in parts.items():
        print(name, track.shape, pokes)
        glb = out / f"{name}.glb"
        png = out / f"{name}_tex.png"
        rrd = out / f"{name}_track.rrd"
        pairs, index = np.unique(np.column_stack([f.ravel(), uv.reshape(-1, 2)]), axis=0, return_inverse=True)
        mesh = trimesh.Trimesh(track[0, pairs[:, 0].astype(int)], index.reshape(-1, 3), process=False)
        if tex is not None:
            im = Image.fromarray(tex)
            im.save(png)
            visual = trimesh.visual.TextureVisuals(uv=pairs[:, 1:] * [1, -1] + [0, 1], image=im)
            if name == "glasses":
                visual.material = PBRMaterial(baseColorTexture=im, metallicFactor=0.65, roughnessFactor=0.38)
            mesh.visual = visual
        else:
            mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=[140, 140, 140, 255])
        mesh.export(glb)
        io.save_part_track_rrd(rrd, ep, name, track, f, uv, tex)
        specs.append(
            io.PersonPartSpec(
                name,
                str(glb),
                str(png) if tex is not None else None,
                None,
                str(rrd),
                track.shape[1],
                len(f),
                len(tex) if tex is not None else 0,
                tex is not None,
                name,
                1.0,
                1000.0,
                0.5,
                pokes,
            )
        )
    return specs
