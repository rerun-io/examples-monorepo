"""CPU pose refinement in SOMA coordinates and radiometric calibration."""

from dataclasses import dataclass
from unittest.mock import patch

import cv2
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from serde import serde

from simtwin import person
from simtwin import person_eval as ev

EP2_HELD_OUT_FRAMES = (6, 20, 34, 48, 62, 76, 90, 104, 118, 132, 145, 157)
EP2_SHOWCASE = (6, 48, 90, 132, 157)


def training_frames(ids, held_out=ev.MAIN_HELD_OUT_FRAMES):
    return sorted(set(ids) - set(held_out))


def layer(ep, assets, lod):
    from soma.body import SOMALayer

    load = torch.load

    def compatible(*args, **kwargs):
        with patch("torch._utils._validate_loaded_sparse_tensors", lambda *_a, **_kw: None):
            return load(*args, **kwargs)

    with patch.object(torch, "load", compatible):
        model = SOMALayer(data_root=assets, device="cpu", identity_model_type="mhr", lod=lod)
    with torch.no_grad(), np.load(ep.soma_params_path) as d:
        if list(model.public_joint_names)[1:] != d["joint_names"].tolist():
            raise ValueError("joint order")
        model.prepare_identity(torch.Tensor(d["identity_coeffs"][:1]), torch.Tensor(d["scale_params"][:1]), repose_to_bind_pose=True)
        return model, torch.Tensor(d["poses"]), torch.Tensor(d["transl"])


def room(ep, x):
    a = torch.Tensor(ep.room_frame.room_T_world)
    return (x * x.new_tensor([1, -1, -1])) @ a[:3, :3].T + a[:3, 3]


def evidence(cache, key):
    mask = (cache.human_mask[key] & ~cache.object_mask[key]).astype("uint8")
    x, y, w, h = cv2.boundingRect(mask)
    x, y = max(0, x - 32), max(0, y - 32)
    roi = np.s_[y : y + h + 64, x : x + w + 64]
    m = mask[roi]
    sdf = cv2.distanceTransform(1 - m, 2, 3) - cv2.distanceTransform(m, 2, 3)
    gray = cv2.cvtColor(cache.rgb[key][roi], cv2.COLOR_RGB2GRAY)
    edge = cv2.distanceTransform((cv2.Canny(gray, 40, 90) == 0).astype("uint8"), 2, 3)
    d = cv2.resize(cache.depth_m[key], mask.shape[::-1], interpolation=cv2.INTER_NEAREST)[roi]
    return (x, y), np.stack(
        [sdf, edge, np.where((m > 0) & np.isfinite(d), d, 0), cv2.dilate(cache.object_mask[key][roi].astype("uint8"), np.ones((9, 9), "uint8"))]
    )


def refine(ep, cache, ids, model, p, t):
    """Fit axis-angle and translation increments. Interpolate corrections to preserve the source motion."""
    updates = []
    faces = model.faces.long()
    joint = model.public_skinning_weights().argmax(1)
    weight = torch.where(torch.isin(joint, torch.tensor([1, 7, 8, 68, 69, 73, 74])), 0.32, 1.0)
    for i in range(0, len(ids), 15):
        batch = ids[i : i + 15]
        maps = [evidence(cache, (c, f)) for f in batch for c in ev.VIEWS]
        origins = torch.Tensor([o for o, _ in maps])[:, None]
        h = max(m.shape[1] for _, m in maps)
        w = max(m.shape[2] for _, m in maps)
        fields = torch.zeros(len(maps), 4, h, w)
        for k, (_, m) in enumerate(maps):
            fields[k, :, : m.shape[1], : m.shape[2]] = torch.from_numpy(m)
        cams = torch.Tensor(np.stack([cache.cam_poses[c] for c in ev.VIEWS]))
        intr = torch.Tensor(np.stack([cache.cam_K[c] for c in ev.VIEWS]))
        delta = torch.zeros(len(batch), 234, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=0.12)
        for step in range(25):
            opt.zero_grad()
            out = model.pose(p[batch] + delta[:, 3:].reshape(-1, 77, 3) * 0.009, transl=t[batch] + delta[:, :3] * 0.009)
            v = room(ep, out.vertices)
            rel = v[:, None] - cams[None, :, None, :3, 3]
            proj = rel @ (cams[:, :3, :3] @ intr.transpose(1, 2))
            z = proj[..., 2].flatten(0, 1)
            xy = proj[..., :2].flatten(0, 1) / z[..., None] - origins
            grid = 2 * xy / torch.Tensor([w - 1, h - 1]) - 1
            sdf, edge, d, obj = torch.nn.functional.grid_sample(fields, grid[:, None], align_corners=True)[:, :, 0].unbind(1)
            with torch.no_grad():
                a, b, c = v[:, faces].unbind(2)
                fn = torch.linalg.cross(b - a, c - a)
                n = torch.zeros_like(v)
                for col in faces.T:
                    n.index_add_(1, col, fn)
                cos = (-torch.nn.functional.normalize(n, dim=-1)[:, None] * torch.nn.functional.normalize(rel, dim=-1)).sum(-1).flatten(0, 1)
                valid = (obj < 0.1) & (grid.abs().amax(-1) < 1)
                ix, iy = (xy.round().long() // 5).unbind(-1)
                index = (iy * (w // 5 + 1) + ix).clamp(0, (h // 5 + 1) * (w // 5 + 1) - 1)
                nearest = z.new_full((len(z), (h // 5 + 1) * (w // 5 + 1)), 100.0)
                nearest.scatter_reduce_(1, index, z, "amin")
                valid &= z < nearest.gather(1, index) + 0.035
                contour = valid & (cos.abs() < 0.23) & (sdf.abs() < 14)
                skin = valid & (cos > 0.45) & ((z - d).abs() < 0.065)
            # Allow two pixels inside clothing and 12 mm behind the observed surface.
            loss = (weight * (((sdf + 2).square() + 4).sqrt() + 0.24 * edge))[contour].mean() + 105 * (
                weight * ((z - d.detach() - 0.012).square() + 0.0001).sqrt()
            )[skin].mean()
            loss = (
                loss
                + 0.5 * delta.square().mean()
                + 0.55 * delta.diff(dim=0).square().mean()
                + 0.3 * delta.diff(n=2, dim=0).square().mean()
                + 5000 * torch.relu(-0.005 - v[:, :, 2].amin(1)).square().mean()
            )
            loss.backward()
            opt.step()
            if step == 15:
                opt.param_groups[0]["lr"] = 0.06
        print(i, loss.item(), flush=True)
        updates.append(delta.detach().numpy())
    change = gaussian_filter1d(PchipInterpolator(ids, np.concatenate(updates))(np.arange(len(p))), 2, axis=0)
    return p + torch.Tensor(change[:, 3:]).reshape_as(p) * 0.009, t + torch.Tensor(change[:, :3]) * 0.009


def mid_surface(model, assets):
    """Return indexed triangles, raw per-corner ST2 and UDIM ST, segments and weights including Root."""
    faces = model.faces.numpy().astype("int64")
    with np.load(assets / "SOMA_neutral.npz") as d:
        counts = d["face_vert_counts"].astype(int)
        starts = np.repeat(np.cumsum(counts) - counts, counts - 2)
        corners = starts[:, None, None] + np.arange(counts.max())
        poly = d["face_vert_indices"][corners.clip(max=len(d["face_vert_indices"]) - 1)]
        idx = starts[:, None] + (poly == faces[:, :, None]).argmax(-1)

        def uv(tile):
            return d["uv_coord_" + tile][d["uv_indices_" + tile][idx]].astype("f")

        return faces, uv("st2"), uv("st"), {k: d[k] for k in d.files if k.startswith("segment_")}, model.public_skinning_weights()


@torch.no_grad()
def forward(ep, model, p, t):
    vs, js = [], []
    for poses, trans in zip(p.split(32), t.split(32), strict=True):
        out = model.pose(poses, transl=trans)
        vs.append(room(ep, out.vertices).numpy())
        js.append(room(ep, out.joints).numpy())
    return np.concatenate(vs), np.concatenate(js)


def record(path, ep, v, j, faces, uv, p, t):
    """Keep seam UVs per triangle corner. A vertex UV would collapse distinct tiles."""
    import subprocess

    import rerun as rr

    path.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream("simtwin_align")
    raw = path.with_suffix(".raw.rrd")
    rec.save(raw)
    rec.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    mesh = "person_r2/body_mid/mesh"
    rec.log(mesh, rr.Mesh3D.from_fields(triangle_indices=faces), static=True)
    rec.log(mesh, rr.AnyValues(uv_coord_st2=uv.flatten()), static=True)
    rec.log("person_r2/body_mid/uv_coord_st2", rr.Tensor(uv), static=True)
    for i in range(len(v)):
        rec.set_time("frame_index", sequence=int(ep.frame_indices[i]))
        rec.set_time("video_time", duration=np.timedelta64(int(ep.times_ns[i]), "ns"))
        rec.log(mesh, rr.Mesh3D.from_fields(vertex_positions=v[i]))
        rec.log("person_r2/joints", rr.Points3D(j[i]))
        rec.log("person_r2/soma_params", rr.AnyValues(poses=p[i].numpy().flatten(), transl=t[i].numpy()))
    rec.flush()
    rec.disconnect()
    subprocess.run(["rerun", "rrd", "optimize", "--output", str(path), str(raw)], check=True)
    raw.unlink()


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Calibration:
    cameras: list[str]
    gains: list[list[float]]
    biases: list[list[float]]
    sh_rgb: list[list[float]]
    training_ids: list[int]
    before_mae: float
    after_mae: float


def calibrate(names, colors, normals, frames, held_out=ev.MAIN_HELD_OUT_FRAMES):
    """Affine RGB to consensus. SH is a first-order radiance proxy in room axes."""
    if frames != training_frames(frames, held_out):
        raise ValueError("invalid training split")
    i, j, k = np.where(
        np.triu(np.ones((len(names), len(names)), bool), 1)[:, :, None] & np.isfinite(colors[:, None, :, 0]) & np.isfinite(colors[None, :, :, 0])
    )
    gains = np.ones((len(names), 3))
    biases = np.zeros_like(gains)
    for ch in range(3):
        x, y = colors[i, k, ch], colors[j, k, ch]
        eye = np.eye(len(names))
        design = np.column_stack([eye[i] * x[:, None] - eye[j] * y[:, None], 30 * (eye[i] - eye[j])])
        design = design.reshape(len(k), 2, -1)
        design = (design - design.mean(2, keepdims=True)).reshape(len(k), -1)
        err = y - x
        for _ in range(5):
            wt = design.T / np.maximum(5, abs(err))
            sol = np.linalg.solve(wt @ design + np.eye(design.shape[1]) * len(k) * 0.2, wt @ (y - x))
            err = y - x - design @ sol
        g, b = np.split(sol, 2)
        gains[:, ch] += g
        biases[:, ch] = 30 * b
    corrected = colors * gains[:, None] + biases[:, None]
    valid = np.isfinite(colors[:, :, 0]).any(0)
    sh = np.linalg.lstsq(np.column_stack([np.ones(valid.sum()), normals[valid]]), np.nanmean(corrected[:, valid], 0), rcond=None)[0]

    def mae(c):
        return float(abs(c[i, k] - c[j, k]).mean())

    return Calibration(names, gains.tolist(), biases.tolist(), sh.tolist(), frames, mae(colors), mae(corrected))


def bake(cache, v, faces, uv, frames, calibration=None, held_out=ev.MAIN_HELD_OUT_FRAMES):
    if not frames or frames != training_frames(frames, held_out):
        raise ValueError("invalid training split")
    samples = []
    normals = []
    for t in frames:
        n = person.normals(v[t], faces)
        normals.append(n)
        row = []
        for c in ev.VIEWS:
            pose = cache.cam_poses[c]
            xy, z = person.project(v[t], pose, cache.cam_K[c])
            x, y = xy.round().astype(int).T
            hit = (x >= 0) & (x < cache.width) & (y >= 0) & (y < cache.height)
            x = x.clip(0, cache.width - 1)
            y = y.clip(0, cache.height - 1)
            hit &= (n * person.unit(pose[:3, 3] - v[t])).sum(1) > 0.32
            hit &= (cache.human_mask[c, t] & ~cache.object_mask[c, t])[y, x]
            depth = person.raster(xy, z, faces, (cache.height, cache.width))[0]
            hit &= abs(depth[y, x] - z) < 0.025
            row.append(np.where(hit[:, None], cache.rgb[c, t][y, x].astype("f"), np.nan))
        samples.append(row)
    colors = np.concatenate(samples, axis=1)
    cal = calibration or calibrate(list(ev.VIEWS), colors, np.concatenate(normals), frames, held_out)
    corrected = colors * np.array(cal.gains)[:, None] + np.array(cal.biases)[:, None]
    stack = corrected.reshape(-1, len(v[0]), 3)
    count = np.isfinite(stack[:, :, 0]).sum(0)
    rgb = np.nansum(stack, axis=0) / np.maximum(count[:, None], 1)
    if calibration is not None:
        center = np.ma.median(np.ma.masked_invalid(stack), axis=0).filled(0)
        weights = 1 / (1 + np.nansum((stack - center) ** 2, axis=2) / 400)
        weights[~np.isfinite(stack[:, :, 0])] = 0
        rgb = np.nansum(stack * weights[:, :, None], axis=0) / np.maximum(weights.sum(0)[:, None], 1e-8)
    from scipy.spatial import cKDTree  # pyrefly: ignore[missing-module-attribute]  # Compiled SciPy export.

    rgb[count == 0] = rgb[count > 0][cKDTree(v[frames[0], count > 0]).query(v[frames[0], count == 0])[1]]
    tex = np.zeros((2048, 2048, 3), "uint8")
    for start in range(0, 2048, 128):
        depth, idx, bary = person.raster(
            uv.reshape(-1, 2) * 2048 - [0.5, start + 0.5], np.ones(faces.size), np.arange(faces.size).reshape(-1, 3), (128, 2048)
        )
        mask = depth > 0
        tex[start : start + 128][mask] = (rgb[faces.ravel()[idx[mask]]] * bary[mask, :, None]).sum(1).clip(0, 255)
    hole = tex.max(2) == 0
    tex[hole] = cv2.dilate(tex, np.ones((5, 5), "uint8"))[hole]
    return tex, cal


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Evaluation:
    overall: ev.MetricTriple
    views: dict[str, ev.MetricTriple]
    crops: dict[str, ev.CropMetric]
    poses: dict[str, ev.MetricTriple]
    shifts: list[ev.PoseShiftStats]


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Report:
    aligned: Evaluation
    original: Evaluation
    camera_shift_xy: dict[str, list[float]]
    acceleration_mm: dict[str, list[float]]
    floor_min_m: float


def report(scores, cache, v, j, j0, faces, uv, tex, held_out=ev.MAIN_HELD_OUT_FRAMES):
    """Acceleration entries are mean joint second differences in mm/frame², all then held-out."""
    shifts = {}
    for c in ev.VIEWS:
        pairs = []
        for f in held_out:
            part = ev.RenderPart("body", v[f], faces, uv, tex)
            mask = cache.human_mask[c, f] & ~cache.object_mask[c, f]
            x, y, w, h = cv2.boundingRect(mask.astype("uint8"))
            roi = np.s_[y : y + h, x : x + w]
            rgb, cov, _ = ev.render_parts_roi([part], cache.cam_poses[c], cache.cam_K[c], (x, y, x + w, y + h), bilinear=True, ssaa=2)
            pairs.append(
                ev._estimate_shift_2d(rgb.round().clip(0, 255).astype("uint8"), cache.rgb[c, f][roi], mask[roi] & (cov >= 0.5), max_shift=12)
            )
        shifts[c] = np.mean(pairs, axis=0).tolist()
    acc = {}
    for name, track in [("original", j0), ("aligned", j)]:
        norm = np.linalg.norm(np.diff(track, n=2, axis=0), axis=2) * 1000
        acc[name] = [float(norm.mean()), float(norm[np.array(held_out) - 1].mean())]
    return Report(Evaluation(*scores[0]), Evaluation(*scores[1]), shifts, acc, float(v[:, :, 2].min()))
