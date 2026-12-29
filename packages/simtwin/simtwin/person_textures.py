import cv2
import h5py
import numpy as np

from simtwin import person
from simtwin.part_masks import NAMES
from simtwin.person_eval import MAIN_HELD_OUT_FRAMES


def training_ids(ids, excluded=(), held_out_frames=MAIN_HELD_OUT_FRAMES):
    return sorted(set(ids) - set(held_out_frames) - set(excluded))


def gated(labels, obj):
    k = np.ones((5, 5), np.uint8)
    valid = cv2.erode(labels, k) == cv2.dilate(labels, k)
    valid &= cv2.dilate(obj.astype(np.uint8), np.ones((11, 11), np.uint8)) == 0
    return labels * valid


def atlas(uv, size):
    # Rasterize in strips to bound temporary triangle buffers at 4K.
    xy = uv.reshape(-1, 2) * size - 0.5
    faces = np.arange(len(xy)).reshape(-1, 3)
    for y in range(0, size, 128):
        depth, ids, bary = person.raster(xy - [0, y], np.ones(len(xy)), faces, (min(128, size - y), size))
        i, j = np.nonzero(depth)
        yield (i + y) * size + j, ids[i, j, 0] // 3, bary[i, j]


def fill_holes(tex, valid):
    """Extend nearest colours across holes and the full gutter, preserving measured RGB."""
    if not valid.any():
        raise ValueError("No valid texture observations")
    _, idx = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    filled = tex.copy()
    filled[~valid] = tex[valid][idx[~valid] - 1]
    return filled


def fuse(count, observations):
    """Replay sparse batches to bound memory independently of the number of views."""
    total = np.zeros(count, "f")
    mean = np.zeros((count, 3), "f")
    for row, rgb, w, _ in observations():
        total[row] += w
        mean[row] += w[:, None] * rgb
    mean /= np.maximum(total[:, None], 1e-15)
    refined = np.zeros_like(mean)
    support = np.zeros_like(total)
    for row, rgb, w, cosine in observations():
        residual = np.abs(rgb - mean[row]).max(axis=1)
        robust = w * (cosine >= 0.3) * (residual <= 25) / np.maximum(1, residual / 12)
        support[row] += robust
        refined[row] += robust[:, None] * rgb
    # Retain consensus where no observation survived the second pass.
    np.divide(refined, support[:, None], out=mean, where=support[:, None] > 0)
    return mean, total > 0


def solve(name, tracks, cache, frames, cal, masks, size, proxy=False, excluded=(), delight_strength=0.05, *, held_out_frames=MAIN_HELD_OUT_FRAMES):
    """In smoke mode the aligned body represents the entire dressed person."""
    held_out_frames = (*held_out_frames, *excluded)
    if not frames or training_ids(frames, held_out_frames=held_out_frames) != frames or set(cal.training_ids).intersection(held_out_frames):
        raise ValueError("invalid training frames")
    if not 0 <= delight_strength <= 0.06:
        raise ValueError("delight_strength must be between 0 and 0.06")
    if name == "glasses":
        return np.full((size, size, 3), [58, 50, 46], np.uint8)
    uv = tracks[name][2]
    flat, tri, bary = (np.concatenate(a) for a in zip(*atlas(uv, size), strict=True))

    def observations():
        return sample_views(name, tracks, cache, frames, cal, masks, proxy, held_out_frames, delight_strength, tri, bary)

    if name == "body_skin" and not proxy:
        best = np.zeros(len(flat), "f")
        mean = np.zeros((len(flat), 3), "f")
        for rows, colors, weight, cosine in observations():
            keep = (cosine >= 0.3) & (weight > best[rows])
            best[rows[keep]] = weight[keep]
            mean[rows[keep]] = colors[keep]
        seen = best > 0
    else:
        mean, seen = fuse(len(flat), observations)
    tex = np.zeros((size * size, 3), np.uint8)
    valid = np.zeros(size * size, bool)
    tex[flat] = mean.round().clip(0, 255)
    valid[flat] = seen
    return fill_holes(tex.reshape(size, size, 3), valid.reshape(size, size))


def sample_views(name, tracks, cache, frames, cal, masks, proxy, held_out_frames, delight_strength, tri, bary):
    v, f, _ = tracks[name]
    part_id = NAMES.index("face_skin" if name == "body_skin" else name)
    sh = np.asarray(cal.sh_rgb, "f") @ np.array([0.213, 0.715, 0.072], "f")
    for t in frames:
        print(name, t, flush=True)
        n = person.normals(v[t], f)
        # The global lighting fit also captures material differences. Attenuate its directional term.
        shade = sh[0] + delight_strength * n @ sh[1:]
        shade = np.clip(shade / np.median(shade), 0.75, 1.35)
        prev = t - 1 if t and t - 1 not in held_out_frames else t
        speed = np.linalg.norm(v[t] - v[prev], axis=1)
        for ci, c in enumerate(cal.cameras):
            key = c, t
            pose, K = cache.cam_poses[c], cache.cam_K[c]
            shape = cache.height, cache.width
            buf = np.full(shape, np.inf, "f")
            for part, (verts, faces, _) in tracks.items():
                if part == "body_collision":
                    continue
                d = person.raster(*person.project(verts[t], pose, K), faces, shape)[0]
                np.minimum(buf, d, out=buf, where=d > 0)
            with h5py.File(masks / f"{c}.h5") as h:
                label = gated(h["labels"][h["frame_indices"][:].tolist().index(t)], cache.object_mask[key])
            depth = cv2.resize(cache.depth_m[key], shape[::-1], interpolation=cv2.INTER_NEAREST)
            rgb = cache.rgb[key]
            visible = label > 0 if proxy else label == part_id
            visible &= cache.human_mask[key]
            if not visible.any():
                continue
            lap = cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_32F)
            sharp = 1 + float(np.mean(np.abs(lap[visible])))
            # A shared score for all texels in each triangle favours a coherent detail view.
            group = None
            if name in ("body_skin", "shoes"):
                vertex_cos = (n * person.unit(pose[:3, 3] - v[t])).sum(1).clip(0)
                _, vertex_z = person.project(v[t], pose, K)
                score = vertex_cos**4 * K[0, 0] * K[1, 1] / vertex_z**2 * sharp / (1 + speed / 0.03)
                group = score[f].mean(axis=1)
            for start in range(0, len(tri), 131072):
                sl = slice(start, start + 131072)
                ids = f[tri[sl]]
                b = bary[sl]
                p = np.einsum("ij,ijk->ik", b, v[t, ids])
                xy, z = person.project(p, pose, K)
                x, y = xy.round().astype(int).T
                ok = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
                x = x.clip(0, shape[1] - 1)
                y = y.clip(0, shape[0] - 1)
                ok &= visible[y, x]
                ok &= (abs(depth[y, x] - z) < 0.035) & (abs(buf[y, x] - z) < 0.008)
                i = np.flatnonzero(ok)
                if not len(i):
                    continue
                a = ids[i]
                normal = person.unit(np.einsum("ij,ijk->ik", b[i], n[a]))
                cos = (normal * person.unit(pose[:3, 3] - p[i])).sum(1).clip(0)
                w = cos**4 * K[0, 0] * K[1, 1] / z[i] ** 2 * sharp / (1 + (speed[a] * b[i]).sum(1) / 0.03)
                if group is not None:
                    w *= group[tri[sl][i]]
                coords = xy[i].astype("f")
                sample = np.concatenate(
                    [cv2.remap(rgb, chunk[:, None], None, cv2.INTER_LINEAR)[:, 0] for chunk in np.array_split(coords, 1 + len(coords) // 32000)]
                )
                rgb_corrected = (sample * np.asarray(cal.gains[ci], "f") + np.asarray(cal.biases[ci], "f")) / (shade[a] * b[i]).sum(1)[:, None]
                yield start + i, rgb_corrected, w, cos


def read_tracks(manifest):
    """Undo the seam split using the original topology stored with each track."""
    import rerun as rr

    tracks = {}
    for part in manifest.parts:
        v = np.empty((manifest.num_frames, part.num_vertices, 3), "f")
        seen = set()
        fields = {}
        path = part.track_rrd_path
        reader = rr.chunk.RrdReader(path)
        for chunk in reader.stream():
            if str(chunk.entity_path).endswith("/topology"):
                batch = chunk.to_record_batch()
                for name in ("faces", "uv_per_face"):
                    if name in batch.schema.names:
                        fields[name] = batch.column(name)[0].values.to_numpy()
        f = fields["faces"].reshape(-1, 3).astype(np.int64)
        if len(np.unique(f)) != part.num_vertices:
            raise ValueError("Unreferenced track vertices")
        for chunk in rr.chunk.RrdReader(path).stream():
            if chunk.is_static or not str(chunk.entity_path).endswith("/mesh"):
                continue
            batch = chunk.to_record_batch()
            for k, t in enumerate(batch.column("frame_index").to_numpy()):
                v[t, f.ravel()] = batch.column("Mesh3D:vertex_positions")[k].values.flatten().to_numpy().reshape(-1, 3)
                seen.add(int(t))
        if len(seen) != manifest.num_frames:
            raise ValueError(f"Incomplete track {path}")
        tracks[part.part_name] = v, f, fields["uv_per_face"].astype("f").reshape(-1, 3, 2)
    return tracks
