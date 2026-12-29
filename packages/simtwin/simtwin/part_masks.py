"""Part masks at capture resolution. Pixel fractions are conditional on foreground."""

import resource
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import h5py
import numpy as np
from jaxtyping import Bool, Int32, UInt8
from serde import serde
from serde.json import to_json

from simtwin.adapter_form_hoi import VIEWS, iter_rgb_frames, load_form_hoi_episode, read_h5_masks
from simtwin.paths import MAIN_EPISODE, SECOND_EPISODE
from simtwin.person_eval import MAIN_HELD_OUT_FRAMES

NAMES = ["background", "face_skin", "hair", "top", "trousers", "shoes", "glasses"]
COLORS = np.array([[0, 0, 0], [255, 165, 90], [185, 70, 240], [30, 210, 145], [50, 135, 255], [255, 230, 40], [255, 35, 55]], np.uint8)


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Metadata:
    episode_id: str
    backend: str
    model_id: str
    device: str
    frames: list[int]
    class_names: list[str]
    per_class_pixel_frac: dict[str, float]
    runtime_s: float
    peak_mem_mb: float


def write_masks(path: Path, frames: list[int], labels: UInt8[np.ndarray, "n h w"]) -> None:
    if len(frames) != len(labels):
        raise ValueError("Frame count mismatch")
    tmp = path.with_suffix(".h5.tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("frame_indices", data=frames, dtype="i4", compression="gzip")
        f.create_dataset("labels", data=labels, dtype="u1", chunks=(1, *labels.shape[1:]), compression="gzip", compression_opts=1)
    tmp.replace(path)


def read_masks(path: Path) -> tuple[Int32[np.ndarray, "n"], UInt8[np.ndarray, "n h w"]]:
    with h5py.File(path) as f:
        return f["frame_indices"][:], f["labels"][:]


def combine(valid: Bool[np.ndarray, "h w"], parts: dict[int, Bool[np.ndarray, "h w"]]) -> UInt8[np.ndarray, "h w"]:
    labels = np.zeros(valid.shape, np.uint8)
    for i in (1, 3, 4, 5, 2, 6):
        if i in parts:
            labels[valid & parts[i]] = i
    seeds = labels > 0
    if not seeds.any():
        return valid.astype(np.uint8)
    holes = valid & ~seeds
    if holes.any():
        _, indices = cv2.distanceTransformWithLabels((~seeds).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        labels[holes] = labels[seeds][indices[holes] - 1]
    return labels


def overlay(rgb: UInt8[np.ndarray, "h w 3"], labels: UInt8[np.ndarray, "h w"]) -> UInt8[np.ndarray, "rows cols 3"]:
    right = cv2.addWeighted(rgb, 0.36, COLORS[labels], 0.64, 0)
    pair = np.hstack((rgb, right))
    result = cv2.copyMakeBorder(pair, 0, 54, 0, max(0, 420 - pair.shape[1]), cv2.BORDER_CONSTANT)
    for k, name in enumerate(NAMES[1:]):
        cv2.putText(
            result, name, (8 + 140 * (k % 3), len(rgb) + 20 + 25 * (k // 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[k + 1].tolist(), 1, cv2.LINE_AA
        )
    return result


def run(out: Path, predictor=None, episodes=("main", "transfer"), views=VIEWS, max_frames=None):
    cv2.setNumThreads(1)
    for episode in episodes:
        start = time.monotonic()
        ep = load_form_hoi_episode(MAIN_EPISODE if episode == "main" else SECOND_EPISODE)
        held = list(MAIN_HELD_OUT_FRAMES) if episode == "main" else []
        pool = np.setdiff1d(np.arange(ep.frame_count), held)
        frames = sorted(held + pool[np.linspace(0, len(pool) - 1, 48 if held else 32, dtype=int)].tolist())[:max_frames]
        root = out / ep.episode_id
        (root / "overlays").mkdir(parents=True, exist_ok=True)
        counts = np.zeros(7, np.int64)
        infer = predictor or Bootstrap(ep, frames)
        for view in views:
            human = read_h5_masks(ep.human_mask_path(view), frames)
            objects = read_h5_masks(ep.object_mask_path(view), frames)
            stack = []
            for t, rgb in iter_rgb_frames(ep.video_path(view), set(frames)):
                valid = human[t] & ~objects[t]
                x, y, w, h = cv2.boundingRect(human[t].astype(np.uint8))
                roi = np.s_[max(y - 64, 0) : y + h + 64, max(x - 64, 0) : x + w + 64]
                labels = np.zeros(valid.shape, np.uint8)
                if valid.any():
                    labels[roi] = combine(valid[roi], infer(rgb[roi], view, t, roi, valid[roi]))
                stack.append(labels)
                counts += np.bincount(labels[roi].ravel(), minlength=7)
                image = overlay(rgb[roi], labels[roi])
                if not cv2.imwrite(str(root / "overlays" / f"{view}_f{t:04d}.png"), image[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(root)
            if len(stack) != len(frames):
                raise ValueError(view)
            write_masks(root / f"{view}.h5", frames, np.stack(stack))
            counts[0] = 0
            fractions = dict(zip(NAMES, (counts / max(1, counts.sum())).tolist(), strict=True))
            meta = Metadata(
                ep.episode_id,
                type(infer).__name__,
                infer.model_id,
                infer.device,
                frames,
                NAMES,
                fractions,
                time.monotonic() - start,
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            )
            (root / "part_masks_meta.json").write_text(to_json(meta))
            print(view, meta, flush=True)


class Bootstrap:
    model_id = "nvidia/SOMA-X-mid"
    device = "cpu"

    def __init__(self, ep, frames):
        from unittest.mock import patch

        import torch
        from scipy.spatial import KDTree
        from soma.body import SOMALayer

        torch.set_num_threads(3)
        self.ep = ep
        assets = next((Path.home() / ".cache/huggingface/hub/models--nvidia--SOMA-X/snapshots").glob("*/SOMA_neutral.npz"))
        load = torch.load

        def compatible(*args, **kwargs):
            with patch("torch._utils._validate_loaded_sparse_tensors", lambda *_a, **_kw: None):
                return load(*args, **kwargs)

        with patch.object(torch, "load", compatible):
            model = SOMALayer(data_root=assets.parent, device="cpu", identity_model_type="mhr", lod="mid")
        with torch.no_grad(), np.load(ep.soma_params_path) as d:
            model.prepare_identity(torch.Tensor(d["identity_coeffs"][:1]), torch.Tensor(d["scale_params"][:1]), repose_to_bind_pose=True)
            posed = model.pose(torch.Tensor(d["poses"][frames]), transl=torch.Tensor(d["transl"][frames]))
            raw = posed.vertices.numpy()
            self.vertices = dict(zip(frames, ep.room_frame.to_room_points(raw.reshape(-1, 3) * [1, -1, -1]).reshape(raw.shape), strict=True))
            names = d["joint_names"].tolist()
            eyes = posed.joints[:, [names.index("LeftEye"), names.index("RightEye"), names.index("Head")]].numpy()
            self.eyes = dict(zip(frames, ep.room_frame.to_room_points(eyes.reshape(-1, 3) * [1, -1, -1]).reshape(eyes.shape), strict=True))
            nearest = KDTree(posed.joints[0].numpy()).query(raw[0])[1]
            self.ids = np.array(
                [
                    4
                    if any(s in names[i] for s in ("Shin", "Leg", "Hips", "Foot", "Toe"))
                    else 1
                    if any(s in names[i] for s in ("Hand", "Neck", "Head", "Eye", "Jaw"))
                    else 3
                    for i in nearest
                ],
                np.uint8,
            )
        with np.load(assets) as data:
            for key, i in (("torso", 3), ("feet", 5), ("head", 1), ("haircap", 2), ("hair", 2)):
                self.ids[data["segment_" + key]] = i

    def __call__(self, rgb, view, t, roi, valid):
        from simtwin.person import project

        cam = self.ep.camera_by_name(view)
        xy, z = project(self.vertices[t], self.ep.room_frame.to_room_pose(cam.world_T_cam), cam.K)
        x, y = np.rint(xy - [roi[1].start, roi[0].start]).astype(int).T
        h, w = valid.shape
        visible = np.flatnonzero((x >= 0) & (x < w) & (y >= 0) & (y < h) & (z > 0))
        # Splat far to near so the front surface wins at overlapping pixels.
        order = visible[np.argsort(-z[visible])]
        seeds = np.zeros_like(valid, dtype=np.uint8)
        seeds[y[order], x[order]] = self.ids[order]
        prior = combine(valid, {i: seeds == i for i in range(1, 6)})
        r, g, b = cv2.medianBlur(rgb, 5).astype(np.int16).transpose(2, 0, 1)
        skin = (r > g + 8) & (r > b + 12) & (r > 45)
        head = cv2.dilate((prior == 2).astype(np.uint8), np.ones((33, 33), np.uint8)) > 0
        hair = head & ~skin & (r < 85) & (g < 83)
        if self.ep.episode_id == MAIN_EPISODE:
            shirt = (g > r + 2) & (g > b + 1) & ((g > 24) | (prior == 3)) & (prior != 5)
        else:
            shirt = (r > 95) & (g > 95) & (b > 85) & (abs(r - g) < 15)
            skin |= (prior == 3) & ~shirt & (r > g + 4)
        foot = cv2.dilate((prior == 5).astype(np.uint8), np.ones((49, 49), np.uint8)) > 0
        shoes = foot & (r > (45 if self.ep.episode_id == MAIN_EPISODE else 62))
        labels = np.where(shirt, 3, 4).astype(np.uint8)
        labels[skin] = 1
        labels[shoes] = 5
        labels[hair] = 2
        labels = cv2.medianBlur(labels, 5)
        # Approximate the known glasses with the projected eye line on visible skin.
        if self.ep.episode_id == MAIN_EPISODE:
            uv, depth = project(self.eyes[t], self.ep.room_frame.to_room_pose(cam.world_T_cam), cam.K)
            if depth[:2].mean() < depth[2]:
                centers = np.rint(uv[:2] - [roi[1].start, roi[0].start]).astype(int)
                lenses = np.zeros_like(labels)
                cv2.line(lenses, tuple(centers[0]), tuple(centers[1]), 1, max(2, int(cam.K[0, 0] * 0.037 / depth[2])))
                labels[(lenses > 0) & (labels == 1)] = 6
        return {i: labels == i for i in range(1, 7)}
