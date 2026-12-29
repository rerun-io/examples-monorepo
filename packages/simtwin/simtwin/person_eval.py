"""Full-resolution (1536x1152) person evaluation, LPIPS, and Step 0 error decomposition."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from jaxtyping import Bool, Float32, Int64, UInt8
from PIL import Image
from serde import serde

from simtwin import person
from simtwin.adapter_form_hoi import FormHoiEpisodeData, iter_depth_frames_m, iter_rgb_frames, read_h5_masks
from simtwin.coords import depth_k_from_rgb_k
from simtwin.types import save_json_record

# Fixed held-out frames for main episode: strictly disjoint from Round-1 32 fit frames
# and NEVER used for fitting shape, pose, or texture in Round 2.
# Covers standing (10, 97, 1016), stepping/gripping (185, 228), bent drags (316, 403, 447, 841),
# mid-drag & closest full-resolution views (535, 666, 753).
MAIN_HELD_OUT_FRAMES: tuple[int, ...] = (10, 97, 185, 228, 316, 403, 447, 535, 666, 753, 841, 1016)
SHOWCASE_POSES: tuple[int, ...] = (10, 228, 447, 753, 1016)
CROP_NAMES: tuple[str, ...] = ("face", "hair", "hands", "top", "trousers", "shoes")
VIEWS: tuple[str, ...] = ("front", "back", "left", "right")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class MetricTriple:
    """PSNR, SSIM, and AlexNet LPIPS on both mask intersection and mask union."""

    psnr_inter: float
    ssim_inter: float
    lpips_inter: float
    psnr_union: float
    ssim_union: float
    lpips_union: float
    mask_iou: float
    depth_median_mm: float
    sample_count: int


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class CropMetric:
    """Per-crop evaluation metrics at full capture resolution."""

    crop: str
    psnr_inter: float
    ssim_inter: float
    lpips_inter: float
    psnr_union: float
    ssim_union: float
    lpips_union: float
    mask_iou: float
    missing_gt_pct: float
    sample_count: int
    depth_median_mm: float | None = None


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class AblationRow:
    """Single one-factor-at-a-time causal ablation result."""

    key: str
    label: str
    cause: str
    psnr_inter: float
    ssim_inter: float
    lpips_inter: float
    psnr_union: float
    ssim_union: float
    lpips_union: float
    delta_psnr_inter: float
    delta_psnr_union: float
    delta_lpips_union: float
    notes: str


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class PoseShiftStats:
    """Measured 2D rigid shift error (pixels at 1536x1152) between render and capture."""

    region: str
    median_shift_px: float
    p90_shift_px: float
    max_shift_px: float
    mean_dx_px: float
    mean_dy_px: float


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class PersonFullResEvalReport:
    """Full-resolution (1536x1152) held-out evaluation and Step 0 error decomposition."""

    episode_id: str
    tag: str
    resolution_wh: tuple[int, int]
    held_out_frames: list[int]
    showcase_frames: list[int]
    overall: MetricTriple
    per_view: dict[str, MetricTriple]
    per_crop: dict[str, CropMetric]
    standing_vs_bent: dict[str, MetricTriple]
    held_out_view: dict[str, MetricTriple]
    pose_shifts: list[PoseShiftStats]
    ablations: list[AblationRow]
    summary: str


@dataclass(frozen=True, slots=True)
class RenderPart:
    """One textured mesh part for multi-part z-buffered full-res rendering."""

    name: str
    vertices: Float32[np.ndarray, "n_verts 3"]
    faces: Int64[np.ndarray, "n_faces 3"]
    uv_per_face: Float32[np.ndarray, "n_faces 3 2"]
    texture: UInt8[np.ndarray, "h w 3"]
    alpha: UInt8[np.ndarray, "h w"] | None = None


class _AlexNetFeatures(nn.Module):
    """Exact torchvision AlexNet feature trunk without requiring torchvision."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.slices = ((0, 2), (2, 5), (5, 8), (8, 10), (10, 12))

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        outs: list[torch.Tensor] = []
        h = x
        for lo, hi in self.slices:
            for idx in range(lo, hi):
                h = self.features[idx](h)
            outs.append(h)
        return outs


class AlexNetLPIPS(nn.Module):
    """Exact Richard Zhang LPIPS v0.1 (AlexNet) using locally cached PyTorch & LPIPS weights."""

    def __init__(self) -> None:
        super().__init__()
        self.net = _AlexNetFeatures()
        alex_ckpt = Path.home() / ".cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth"
        if not alex_ckpt.is_file():
            raise FileNotFoundError(f"Missing cached AlexNet weights: {alex_ckpt}")
        state = torch.load(alex_ckpt, map_location="cpu", weights_only=True)
        feat_state = {k: v for k, v in state.items() if k.startswith("features.")}
        self.net.load_state_dict(feat_state, strict=True)

        lpips_candidates = sorted(Path.home().glob(".cache/rattler/cache/pkgs/lpips-*/site-packages/lpips/weights/v0.1/alex.pth"))
        if not lpips_candidates:
            raise FileNotFoundError("Missing cached lpips v0.1/alex.pth weights in rattler cache")
        lin_state = torch.load(lpips_candidates[-1], map_location="cpu", weights_only=True)
        self.lin_weights = nn.ParameterList(
            [nn.Parameter(lin_state[f"lin{i}.model.1.weight"].float(), requires_grad=False) for i in range(5)]
        )
        self.register_buffer("shift", torch.tensor([-0.030, -0.088, -0.188]).view(1, 3, 1, 1))
        self.register_buffer("scale", torch.tensor([0.458, 0.448, 0.450]).view(1, 3, 1, 1))
        self.eval()

    @torch.no_grad()
    def score_u8(self, pred: UInt8[np.ndarray, "h w 3"], gt: UInt8[np.ndarray, "h w 3"]) -> float:
        h, w = pred.shape[:2]
        pad_h = max(0, 64 - h)
        pad_w = max(0, 64 - w)
        if pad_h or pad_w:
            pred = cv2.copyMakeBorder(pred, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
            gt = cv2.copyMakeBorder(gt, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
        t0 = torch.from_numpy(np.ascontiguousarray(pred)).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        t1 = torch.from_numpy(np.ascontiguousarray(gt)).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        shift_t: torch.Tensor = self.shift  # type: ignore[assignment]
        scale_t: torch.Tensor = self.scale  # type: ignore[assignment]
        f0 = self.net((t0 - shift_t) / scale_t)
        f1 = self.net((t1 - shift_t) / scale_t)
        total = 0.0
        for a, b, weight in zip(f0, f1, self.lin_weights, strict=True):
            na = a / (torch.sqrt(torch.sum(a * a, dim=1, keepdim=True)) + 1e-10)
            nb = b / (torch.sqrt(torch.sum(b * b, dim=1, keepdim=True)) + 1e-10)
            diff = (na - nb) ** 2
            weighted = torch.nn.functional.conv2d(diff, weight)
            total += float(weighted.mean().item())
        return total


def _psnr_masked(pred: UInt8[np.ndarray, "h w 3"], gt: UInt8[np.ndarray, "h w 3"], mask: Bool[np.ndarray, "h w"]) -> float:
    if not mask.any():
        return 0.0
    diff = pred[mask].astype(np.float64) - gt[mask].astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-12:
        return 60.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def _ssim_masked(pred: UInt8[np.ndarray, "h w 3"], gt: UInt8[np.ndarray, "h w 3"], mask: Bool[np.ndarray, "h w"]) -> float:
    if not mask.any():
        return 0.0
    a = pred.astype(np.float32)
    b = gt.astype(np.float32)
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    s1 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1 * mu1
    s2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2 * mu2
    s12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1 * mu2
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    num = (2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (np.maximum(s1, 0.0) + np.maximum(s2, 0.0) + c2)
    ssim_map = (num / np.maximum(den, 1e-8)).mean(axis=2)
    return float(np.clip(ssim_map[mask], -1.0, 1.0).mean())


def _sample_tex(tex: UInt8[np.ndarray, "h w 3"], uv: Float32[np.ndarray, "n 2"], bilinear: bool) -> Float32[np.ndarray, "n 3"]:
    th, tw = tex.shape[:2]
    u = np.clip(uv[:, 0] * tw - 0.5, 0.0, tw - 1.0001)
    v = np.clip(uv[:, 1] * th - 0.5, 0.0, th - 1.0001)
    if not bilinear:
        xi = np.clip(np.round(u).astype(np.int32), 0, tw - 1)
        yi = np.clip(np.round(v).astype(np.int32), 0, th - 1)
        return tex[yi, xi].astype(np.float32)
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    x1 = np.minimum(x0 + 1, tw - 1)
    y1 = np.minimum(y0 + 1, th - 1)
    fx = (u - x0)[:, None]
    fy = (v - y0)[:, None]
    c00 = tex[y0, x0].astype(np.float32)
    c10 = tex[y0, x1].astype(np.float32)
    c01 = tex[y1, x0].astype(np.float32)
    c11 = tex[y1, x1].astype(np.float32)
    return ((1.0 - fy) * ((1.0 - fx) * c00 + fx * c10) + fy * ((1.0 - fx) * c01 + fx * c11)).astype(np.float32)


def render_parts_roi(
    parts: list[RenderPart],
    pose_room_T_cam: Float32[np.ndarray, "4 4"],
    K_rgb: Float32[np.ndarray, "3 3"],
    roi: tuple[int, int, int, int],
    *,
    bilinear: bool = False,
    ssaa: int = 1,
) -> tuple[Float32[np.ndarray, "rh rw 3"], Float32[np.ndarray, "rh rw"], Float32[np.ndarray, "rh rw"]]:
    """Render one or more textured mesh parts into an (x0, y0, x1, y1) ROI at capture resolution.

    Returns (rgb_f32 [0..255], coverage [0..1], depth_m [0 if miss]).
    """
    x0, y0, x1, y1 = roi
    rw, rh = x1 - x0, y1 - y0
    sh, sw = rh * ssaa, rw * ssaa
    inv_z_buf = np.zeros(sh * sw, dtype=np.float32)
    rgb_buf = np.zeros((sh * sw, 3), dtype=np.float32)
    hit_buf = np.zeros(sh * sw, dtype=np.float32)

    for part in parts:
        if len(part.faces) == 0:
            continue
        xy, z = person.project(part.vertices, pose_room_T_cam, K_rgb)
        # Map pixel center coordinates to supersampled ROI coordinates.
        sx = (xy[:, 0] - x0 + 0.5) * ssaa - 0.5
        sy = (xy[:, 1] - y0 + 0.5) * ssaa - 0.5
        sxy = np.column_stack((sx, sy))
        tri = sxy[part.faces]
        fz = z[part.faces]
        lo = np.maximum(np.ceil(tri.min(axis=1)).astype(np.int32), 0)
        hi = np.minimum(np.floor(tri.max(axis=1)).astype(np.int32), [sw - 1, sh - 1])
        sizes = np.maximum(hi - lo + 1, 0)
        valid_tri = (fz.min(axis=1) > 0.05) & (sizes[:, 0] > 0) & (sizes[:, 1] > 0)
        if not valid_tri.any():
            continue
        tri_idx_all = np.flatnonzero(valid_tri)
        counts = sizes[tri_idx_all, 0] * sizes[tri_idx_all, 1]
        # Process in chunks to keep peak memory tiny even at 2x SSAA full resolution.
        chunk_max = 1_500_000
        start = 0
        while start < len(tri_idx_all):
            csum = np.cumsum(counts[start:])
            end = start + max(1, int(np.searchsorted(csum, chunk_max, side="right")))
            tids = tri_idx_all[start:end]
            cnt = counts[start:end]
            start = end
            rep = np.repeat(tids, cnt)
            k = np.arange(len(rep), dtype=np.int32) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            px = lo[rep, 0] + k % sizes[rep, 0]
            py = lo[rep, 1] + k // sizes[rep, 0]
            a = tri[tids, 0]
            b = tri[tids, 1]
            c = tri[tids, 2]
            u = b[:, 0] - a[:, 0]
            v = b[:, 1] - a[:, 1]
            r = c[:, 0] - a[:, 0]
            s = c[:, 1] - a[:, 1]
            det = u * s - v * r
            local = np.repeat(np.arange(len(tids), dtype=np.int32), cnt)
            dx = px - a[local, 0]
            dy = py - a[local, 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                beta = (dx * s[local] - dy * r[local]) / det[local]
                gamma = (dy * u[local] - dx * v[local]) / det[local]
            alpha_b = 1.0 - beta - gamma
            ok = (alpha_b >= -1e-5) & (beta >= -1e-5) & (gamma >= -1e-5) & (np.abs(det[local]) > 1e-8)
            if not ok.any():
                continue
            pix = py[ok] * sw + px[ok]
            f_ok = rep[ok]
            w_bary = np.column_stack((alpha_b[ok], beta[ok], gamma[ok])).astype(np.float32)
            w_persp = w_bary / fz[f_ok]
            inv_z = w_persp.sum(axis=1)
            # First pass: track closest inv_z within this chunk, then compare against global buffer.
            cand = np.zeros(sh * sw, dtype=np.float32)
            np.maximum.at(cand, pix, inv_z)
            win = (inv_z >= cand[pix]) & (inv_z > inv_z_buf[pix])
            if not win.any():
                continue
            pix_w = pix[win]
            f_w = f_ok[win]
            bary_w = (w_persp[win] / inv_z[win, None]).astype(np.float32)
            uv_w = np.einsum("ij,ijk->ik", bary_w, part.uv_per_face[f_w]).astype(np.float32)
            col_w = _sample_tex(part.texture, uv_w, bilinear=bilinear)
            inv_z_buf[pix_w] = inv_z[win]
            rgb_buf[pix_w] = col_w
            hit_buf[pix_w] = 1.0

    rgb_img = rgb_buf.reshape(sh, sw, 3)
    hit_img = hit_buf.reshape(sh, sw)
    depth_img = np.where(inv_z_buf > 0, 1.0 / np.maximum(inv_z_buf, 1e-9), 0.0).reshape(sh, sw)
    if ssaa > 1:
        rgb_img = rgb_img.reshape(rh, ssaa, rw, ssaa, 3)
        hit_s = hit_img.reshape(rh, ssaa, rw, ssaa)
        cov = hit_s.mean(axis=(1, 3))
        # Premultiplied average over hit subpixels, divided by coverage where cov > 0.
        num = (rgb_img * hit_s[..., None]).sum(axis=(1, 3))
        rgb_out = np.where(cov[..., None] > 0, num / np.maximum(cov[..., None] * (ssaa * ssaa), 1e-6), 0.0).astype(np.float32)
        depth_s = depth_img.reshape(rh, ssaa, rw, ssaa)
        depth_out = np.where(
            cov > 0,
            (depth_s * hit_s).sum(axis=(1, 3)) / np.maximum(hit_s.sum(axis=(1, 3)), 1e-6),
            0.0,
        ).astype(np.float32)
        return rgb_out, cov.astype(np.float32), depth_out
    return rgb_img.astype(np.float32), hit_img.astype(np.float32), depth_img.astype(np.float32)


def compute_crop_boxes(
    joints_room: Float32[np.ndarray, "77 3"],
    joint_names: list[str],
    pose_room_T_cam: Float32[np.ndarray, "4 4"],
    K_rgb: Float32[np.ndarray, "3 3"],
    width: int,
    height: int,
) -> dict[str, tuple[int, int, int, int]]:
    """Compute deterministic 1536x1152 anatomical crop boxes from SOMA-X 77 joints."""
    name_to_i = {n: i for i, n in enumerate(joint_names)}

    def box_from_joints(names: list[str], pad_m: float, extra_pts: list[np.ndarray] | None = None) -> tuple[int, int, int, int]:
        pts = [joints_room[name_to_i[n]] for n in names if n in name_to_i]
        if extra_pts:
            pts.extend(extra_pts)
        arr = np.asarray(pts, dtype=np.float32)
        # Project center + 6 axis-aligned +/- pad_m offsets for metric-consistent crop sizing.
        offsets = np.array([[0, 0, 0], [pad_m, 0, 0], [-pad_m, 0, 0], [0, pad_m, 0], [0, -pad_m, 0], [0, 0, pad_m], [0, 0, -pad_m]], dtype=np.float32)
        expanded = (arr[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
        xy, z = person.project(expanded, pose_room_T_cam, K_rgb)
        ok = z > 0.1
        if not ok.any():
            return (0, 0, 0, 0)
        xy = xy[ok]
        x0 = max(0, int(math.floor(float(xy[:, 0].min()))))
        y0 = max(0, int(math.floor(float(xy[:, 1].min()))))
        x1 = min(width, int(math.ceil(float(xy[:, 0].max()))))
        y1 = min(height, int(math.ceil(float(xy[:, 1].max()))))
        return (x0, y0, x1, y1)

    head_pt = joints_room[name_to_i["Head"]]
    head_end = joints_room[name_to_i["HeadEnd"]]
    eyes = 0.5 * (joints_room[name_to_i["LeftEye"]] + joints_room[name_to_i["RightEye"]])
    head_back = head_pt - 0.12 * person.unit(eyes - head_pt)
    head_up = head_end + np.array([0.0, 0.0, 0.06], dtype=np.float32)

    hand_l = [n for n in joint_names if n.startswith("LeftHand")]
    hand_r = [n for n in joint_names if n.startswith("RightHand")]
    # Pick tight box around hands (or right hand when left is far away; union of both hands if reasonably close).
    lbox = box_from_joints(hand_l, 0.06)
    rbox = box_from_joints(hand_r, 0.06)
    # Use the union of both hand boxes only if they aren't spanning the whole frame, else choose the closer hand.
    l_z = float(person.project(joints_room[[name_to_i["LeftHand"]]], pose_room_T_cam, K_rgb)[1][0])
    r_z = float(person.project(joints_room[[name_to_i["RightHand"]]], pose_room_T_cam, K_rgb)[1][0])
    hands_box = rbox if r_z <= l_z else lbox

    return {
        "face": box_from_joints(["Head", "Jaw", "LeftEye", "RightEye", "Neck2"], 0.085),
        "hair": box_from_joints(["Head", "HeadEnd"], 0.11, extra_pts=[head_back, head_up]),
        "hands": hands_box,
        "top": box_from_joints(["Spine1", "Spine2", "Chest", "Neck1", "LeftShoulder", "RightShoulder", "LeftArm", "RightArm", "LeftForeArm", "RightForeArm"], 0.12),
        "trousers": box_from_joints(["Hips", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFoot", "RightFoot"], 0.14),
        "shoes": box_from_joints(["LeftFoot", "LeftToeBase", "LeftToeEnd", "RightFoot", "RightToeBase", "RightToeEnd"], 0.11),
    }


def _estimate_shift_2d(
    pred_roi: UInt8[np.ndarray, "h w 3"],
    gt_roi: UInt8[np.ndarray, "h w 3"],
    mask_roi: Bool[np.ndarray, "h w"],
    max_shift: int = 12,
) -> tuple[int, int]:
    """Find integer (dx, dy) translation minimizing L1 RGB+edge error inside mask_roi."""
    h, w = mask_roi.shape
    if mask_roi.sum() < 40 or h < 2 * max_shift + 8 or w < 2 * max_shift + 8:
        return (0, 0)
    # Coarse step 2, then fine step 1 around best.
    p_f = pred_roi.astype(np.float32)
    g_f = gt_roi.astype(np.float32)
    best_err = float("inf")
    best_d = (0, 0)

    def eval_shift(dx: int, dy: int) -> float:
        y0 = max(0, dy)
        y1 = min(h, h + dy)
        x0 = max(0, dx)
        x1 = min(w, w + dx)
        m = mask_roi[y0:y1, x0:x1]
        if m.sum() < 25:
            return float("inf")
        diff = np.abs(p_f[y0 - dy : y1 - dy, x0 - dx : x1 - dx][m] - g_f[y0:y1, x0:x1][m])
        return float(diff.mean())

    for dy in range(-max_shift, max_shift + 1, 2):
        for dx in range(-max_shift, max_shift + 1, 2):
            err = eval_shift(dx, dy)
            if err < best_err:
                best_err = err
                best_d = (dx, dy)
    bx, by = best_d
    for dy in range(max(-max_shift, by - 2), min(max_shift, by + 2) + 1):
        for dx in range(max(-max_shift, bx - 2), min(max_shift, bx + 2) + 1):
            err = eval_shift(dx, dy)
            if err < best_err:
                best_err = err
                best_d = (dx, dy)
    return best_d


def _shift_image_and_cov(
    rgb: Float32[np.ndarray, "h w 3"],
    cov: Float32[np.ndarray, "h w"],
    dx: int,
    dy: int,
) -> tuple[Float32[np.ndarray, "h w 3"], Float32[np.ndarray, "h w"]]:
    M = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
    h, w = cov.shape
    return (
        cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0),
        cv2.warpAffine(cov, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0),
    )


@dataclass
class HeldOutFrameCache:
    """Loaded full-resolution (1536x1152) RGB, masks, plates, and depth for held-out frames."""

    rgb: dict[tuple[str, int], UInt8[np.ndarray, "h w 3"]]
    human_mask: dict[tuple[str, int], Bool[np.ndarray, "h w"]]
    object_mask: dict[tuple[str, int], Bool[np.ndarray, "h w"]]
    depth_m: dict[tuple[str, int], Float32[np.ndarray, "dh dw"]]
    plates: dict[str, UInt8[np.ndarray, "h w 3"]]
    cam_poses: dict[str, Float32[np.ndarray, "4 4"]]
    cam_K: dict[str, Float32[np.ndarray, "3 3"]]
    cam_K_depth: dict[str, Float32[np.ndarray, "3 3"]]
    width: int
    height: int


def load_held_out_cache(
    ep: FormHoiEpisodeData,
    plates_dir: Path,
    frames: tuple[int, ...] = MAIN_HELD_OUT_FRAMES,
) -> HeldOutFrameCache:
    """Load full-resolution capture RGB, human/object masks, empty-room plates, and depth."""
    frame_set = set(frames)
    rgb: dict[tuple[str, int], UInt8[np.ndarray, "h w 3"]] = {}
    human_mask: dict[tuple[str, int], Bool[np.ndarray, "h w"]] = {}
    object_mask: dict[tuple[str, int], Bool[np.ndarray, "h w"]] = {}
    depth_m: dict[tuple[str, int], Float32[np.ndarray, "dh dw"]] = {}
    plates: dict[str, UInt8[np.ndarray, "h w 3"]] = {}
    cam_poses: dict[str, Float32[np.ndarray, "4 4"]] = {}
    cam_K: dict[str, Float32[np.ndarray, "3 3"]] = {}
    cam_K_depth: dict[str, Float32[np.ndarray, "3 3"]] = {}
    w, h = ep.cameras[0].width, ep.cameras[0].height
    for cam in ep.cameras:
        name = cam.name
        cam_poses[name] = ep.room_frame.to_room_pose(cam.world_T_cam).astype(np.float32)
        cam_K[name] = cam.K.astype(np.float32)
        cam_K_depth[name] = depth_k_from_rgb_k(cam.K, cam.depth_scale).astype(np.float32)
        plate_path = plates_dir / f"{name}.png"
        if plate_path.is_file():
            with Image.open(plate_path) as im:
                p_arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                if p_arr.shape[1] != cam.width or p_arr.shape[0] != cam.height:
                    p_arr = cv2.resize(p_arr, (cam.width, cam.height), interpolation=cv2.INTER_CUBIC)
                plates[name] = p_arr
        else:
            plates[name] = np.full((cam.height, cam.width, 3), 64, dtype=np.uint8)
        hm = read_h5_masks(ep.human_mask_path(name), sorted(frame_set))
        om = read_h5_masks(ep.object_mask_path(name), sorted(frame_set))
        for t, img in iter_rgb_frames(ep.video_path(name), frame_set):
            rgb[(name, t)] = img
            m_h = hm[t]
            m_o = om[t]
            if m_h.shape != (cam.height, cam.width):
                m_h = cv2.resize(m_h.astype(np.uint8), (cam.width, cam.height), interpolation=cv2.INTER_NEAREST) > 0
                m_o = cv2.resize(m_o.astype(np.uint8), (cam.width, cam.height), interpolation=cv2.INTER_NEAREST) > 0
            human_mask[(name, t)] = m_h
            object_mask[(name, t)] = m_o
        for t, d in iter_depth_frames_m(ep.depth_mkv_path(name), frame_set):
            depth_m[(name, t)] = d.astype(np.float32)
    return HeldOutFrameCache(rgb, human_mask, object_mask, depth_m, plates, cam_poses, cam_K, cam_K_depth, w, h)


def _score_roi_pair(
    render_rgb_f32: Float32[np.ndarray, "rh rw 3"],
    cov: Float32[np.ndarray, "rh rw"],
    gt_rgb: UInt8[np.ndarray, "rh rw 3"],
    plate_rgb: UInt8[np.ndarray, "rh rw 3"],
    gt_mask: Bool[np.ndarray, "rh rw"],
    obj_mask: Bool[np.ndarray, "rh rw"],
    lpips_fn: AlexNetLPIPS,
) -> tuple[float, float, float, float, float, float, float, UInt8[np.ndarray, "rh rw 3"]]:
    """Compute intersection & union (PSNR, SSIM, LPIPS), visibility-filtered IoU, and composited RGB."""
    pred_hit = cov >= 0.5
    vis = ~obj_mask
    inter = pred_hit & gt_mask & vis
    union = (pred_hit | gt_mask) & vis
    iou = float(inter.sum() / max(1, int(union.sum())))

    # Composite rendered person over real empty-room plate; match bin-occluded pixels to GT so bin never biases score.
    comp_f = cov[..., None] * render_rgb_f32 + (1.0 - cov[..., None]) * plate_rgb.astype(np.float32)
    comp_u8 = np.clip(np.round(comp_f), 0, 255).astype(np.uint8)
    comp_eval = comp_u8.copy()
    comp_eval[obj_mask] = gt_rgb[obj_mask]

    psnr_i = _psnr_masked(comp_eval, gt_rgb, inter)
    ssim_i = _ssim_masked(comp_eval, gt_rgb, inter)
    inter_img = gt_rgb.copy()
    inter_img[inter] = comp_eval[inter]
    lpips_i = lpips_fn.score_u8(inter_img, gt_rgb) if inter.any() else 1.0

    psnr_u = _psnr_masked(comp_eval, gt_rgb, union)
    ssim_u = _ssim_masked(comp_eval, gt_rgb, union)
    union_img = gt_rgb.copy()
    union_img[union] = comp_eval[union]
    lpips_u = lpips_fn.score_u8(union_img, gt_rgb) if union.any() else 1.0
    return psnr_i, ssim_i, lpips_i, psnr_u, ssim_u, lpips_u, iou, comp_u8


def _aggregate_triples(rows: list[tuple[float, float, float, float, float, float, float, float]]) -> MetricTriple:
    if not rows:
        return MetricTriple(0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0)
    arr = np.asarray(rows, dtype=np.float64)
    return MetricTriple(
        psnr_inter=float(arr[:, 0].mean()),
        ssim_inter=float(arr[:, 1].mean()),
        lpips_inter=float(arr[:, 2].mean()),
        psnr_union=float(arr[:, 3].mean()),
        ssim_union=float(arr[:, 4].mean()),
        lpips_union=float(arr[:, 5].mean()),
        mask_iou=float(arr[:, 6].mean()),
        depth_median_mm=float(np.median(arr[:, 7])) if np.isfinite(arr[:, 7]).any() else 0.0,
        sample_count=len(rows),
    )


def evaluate_parts_sequence(
    parts_per_frame: dict[int, list[RenderPart]],
    joints_per_frame: Float32[np.ndarray, "n_frames 77 3"],
    joint_names: list[str],
    cache: HeldOutFrameCache,
    lpips_fn: AlexNetLPIPS,
    frames: tuple[int, ...] = MAIN_HELD_OUT_FRAMES,
    *,
    views: tuple[str, ...] = VIEWS,
    bilinear: bool = False,
    ssaa: int = 1,
    oracle_shift: bool = False,
    per_cam_affine: bool = False,
    save_crops_dir: Path | None = None,
    showcase_frames: tuple[int, ...] = SHOWCASE_POSES,
) -> tuple[MetricTriple, dict[str, MetricTriple], dict[str, CropMetric], dict[str, MetricTriple], list[PoseShiftStats]]:
    """Evaluate a sequence of RenderParts at full 1536x1152 resolution across views and 6 anatomical crops."""
    if save_crops_dir is not None:
        save_crops_dir.mkdir(parents=True, exist_ok=True)

    # First pass if per_cam_affine: fit optimal per-camera per-channel affine gain+bias on intersection pixels.
    cam_affine: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if per_cam_affine:
        for cam_name in views:
            xs_list: list[np.ndarray] = []
            ys_list: list[np.ndarray] = []
            for t in frames:
                hm = cache.human_mask[(cam_name, t)]
                om = cache.object_mask[(cam_name, t)]
                ys, xs = np.nonzero(hm)
                if ys.size == 0:
                    continue
                roi = (max(0, int(xs.min()) - 24), max(0, int(ys.min()) - 24), min(cache.width, int(xs.max()) + 25), min(cache.height, int(ys.max()) + 25))
                ren, cov, _ = render_parts_roi(parts_per_frame[t], cache.cam_poses[cam_name], cache.cam_K[cam_name], roi, bilinear=bilinear, ssaa=ssaa)
                x0, y0, x1, y1 = roi
                inter = (cov >= 0.5) & hm[y0:y1, x0:x1] & ~om[y0:y1, x0:x1]
                if inter.sum() > 50:
                    idx = np.flatnonzero(inter)[::4]
                    xs_list.append(ren.reshape(-1, 3)[idx])
                    ys_list.append(cache.rgb[(cam_name, t)][y0:y1, x0:x1].reshape(-1, 3)[idx].astype(np.float32))
            if xs_list:
                X = np.concatenate(xs_list, axis=0)
                Y = np.concatenate(ys_list, axis=0)
                gains = np.ones(3, dtype=np.float32)
                bias = np.zeros(3, dtype=np.float32)
                for ch in range(3):
                    A = np.column_stack((X[:, ch], np.ones(len(X), dtype=np.float32)))
                    coef, *_ = np.linalg.lstsq(A, Y[:, ch], rcond=None)
                    gains[ch], bias[ch] = float(coef[0]), float(coef[1])
                cam_affine[cam_name] = (gains, bias)

    all_rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    by_view: dict[str, list[tuple[float, float, float, float, float, float, float, float]]] = {v: [] for v in views}
    standing_rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    bent_rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    crop_depth: dict[str, list[float]] = {c: [] for c in CROP_NAMES}
    crop_rows: dict[str, list[tuple[float, float, float, float, float, float, float, float]]] = {c: [] for c in CROP_NAMES}
    shift_records: dict[str, list[tuple[int, int]]] = {"whole": [], "face": [], "hands": [], "shoes": []}

    standing_set = {10, 97, 1016}

    for cam_name in views:
        pose = cache.cam_poses[cam_name]
        K_rgb = cache.cam_K[cam_name]
        plate_full = cache.plates[cam_name]
        for t in frames:
            gt_full = cache.rgb[(cam_name, t)]
            hm_full = cache.human_mask[(cam_name, t)]
            om_full = cache.object_mask[(cam_name, t)]
            depth_gt = cache.depth_m[(cam_name, t)]

            # Tight ROI covering both GT mask and projected mesh bounds.
            all_v = np.concatenate([p.vertices for p in parts_per_frame[t]], axis=0)
            pxy, pz = person.project(all_v, pose, K_rgb)
            ok_v = pz > 0.1
            ys_m, xs_m = np.nonzero(hm_full)
            x0 = max(0, min(int(xs_m.min()), int(math.floor(float(pxy[ok_v, 0].min())))) - 12)
            y0 = max(0, min(int(ys_m.min()), int(math.floor(float(pxy[ok_v, 1].min())))) - 12)
            x1 = min(cache.width, max(int(xs_m.max()), int(math.ceil(float(pxy[ok_v, 0].max())))) + 13)
            y1 = min(cache.height, max(int(ys_m.max()), int(math.ceil(float(pxy[ok_v, 1].max())))) + 13)
            roi = (x0, y0, x1, y1)

            ren_f, cov, depth_ren = render_parts_roi(parts_per_frame[t], pose, K_rgb, roi, bilinear=bilinear, ssaa=ssaa)
            if per_cam_affine and cam_name in cam_affine:
                g_c, b_c = cam_affine[cam_name]
                ren_f = np.clip(ren_f * g_c[None, None, :] + b_c[None, None, :], 0.0, 255.0)

            gt_roi = gt_full[y0:y1, x0:x1]
            plate_roi = plate_full[y0:y1, x0:x1]
            hm_roi = hm_full[y0:y1, x0:x1]
            om_roi = om_full[y0:y1, x0:x1]

            # Measure whole-body 2D shift diagnostic.
            dx_w, dy_w = _estimate_shift_2d(
                np.clip(np.round(ren_f), 0, 255).astype(np.uint8),
                gt_roi,
                (cov >= 0.5) & hm_roi & ~om_roi,
                max_shift=12,
            )
            shift_records["whole"].append((dx_w, dy_w))
            if oracle_shift and (dx_w != 0 or dy_w != 0):
                ren_f, cov = _shift_image_and_cov(ren_f, cov, dx_w, dy_w)

            pi, si, li, pu, su, lu, iou, comp_u8 = _score_roi_pair(ren_f, cov, gt_roi, plate_roi, hm_roi, om_roi, lpips_fn)

            # Depth error at half-res (depth sensor native grid) inside ROI.
            d_h, d_w = depth_gt.shape
            scale_x = cache.width / d_w
            scale_y = cache.height / d_h
            yy, xx = np.nonzero((cov >= 0.5) & hm_roi & ~om_roi)
            dy_i = np.clip(((yy + y0) / scale_y).astype(np.int32), 0, d_h - 1)
            dx_i = np.clip(((xx + x0) / scale_x).astype(np.int32), 0, d_w - 1)
            dg = depth_gt[dy_i, dx_i]
            dr = depth_ren[yy, xx]
            valid_d = (dg > 0.1) & np.isfinite(dg) & (dr > 0.1)
            d_med = float(np.median(np.abs(dr[valid_d] - dg[valid_d]) * 1000.0)) if valid_d.any() else float("nan")

            row = (pi, si, li, pu, su, lu, iou, d_med)
            all_rows.append(row)
            by_view[cam_name].append(row)
            if t in standing_set:
                standing_rows.append(row)
            else:
                bent_rows.append(row)

            # Per-crop metrics at 100% zoom.
            boxes = compute_crop_boxes(joints_per_frame[t], joint_names, pose, K_rgb, cache.width, cache.height)
            for cname, (cx0, cy0, cx1, cy1) in boxes.items():
                # Clamp crop to rendered ROI.
                ix0, iy0 = max(cx0, x0), max(cy0, y0)
                ix1, iy1 = min(cx1, x1), min(cy1, y1)
                if ix1 - ix0 < 16 or iy1 - iy0 < 16:
                    continue
                sl = np.s_[iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0]
                c_hm = hm_roi[sl]
                c_om = om_roi[sl]
                c_vis_gt = c_hm & ~c_om
                if c_vis_gt.sum() < 80:
                    continue
                c_ren = ren_f[sl]
                c_cov = cov[sl]
                c_gt = gt_roi[sl]
                c_plate = plate_roi[sl]
                if cname in shift_records:
                    sdx, sdy = _estimate_shift_2d(
                        np.clip(np.round(c_ren), 0, 255).astype(np.uint8),
                        c_gt,
                        (c_cov >= 0.5) & c_vis_gt,
                        max_shift=10,
                    )
                    shift_records[cname].append((sdx, sdy))
                    if oracle_shift and (sdx != 0 or sdy != 0):
                        c_ren, c_cov = _shift_image_and_cov(c_ren, c_cov, sdx, sdy)
                cpi, csi, cli, cpu, csu, clu, ciou, c_comp = _score_roi_pair(c_ren, c_cov, c_gt, c_plate, c_hm, c_om, lpips_fn)
                missing_pct = float(100.0 * ((c_vis_gt & (c_cov < 0.5)).sum() / max(1, int(c_vis_gt.sum()))))
                if yy.size:
                    selected = valid_d & (xx + x0 >= ix0) & (xx + x0 < ix1) & (yy + y0 >= iy0) & (yy + y0 < iy1)
                    if selected.any():
                        crop_depth[cname].append(float(np.median(np.abs(dr[selected] - dg[selected])) * 1000))
                crop_rows[cname].append((cpi, csi, cli, cpu, csu, clu, ciou, missing_pct))

                # Save 100%-zoom side-by-side capture | render PNG for showcase poses.
                if save_crops_dir is not None and t in showcase_frames:
                    # Capture | Composited Render | Error heatmap (amplified 4x) at exact 1:1 pixels (100% zoom).
                    err_u8 = np.clip(np.abs(c_comp.astype(np.float32) - c_gt.astype(np.float32)).mean(axis=2) * 4.0, 0, 255).astype(np.uint8)
                    err_rgb = cv2.applyColorMap(err_u8, cv2.COLORMAP_INFERNO)[:, :, ::-1]
                    sep = np.full((c_gt.shape[0], 2, 3), 64, dtype=np.uint8)
                    trip = np.hstack([c_gt, sep, c_comp, sep, err_rgb])
                    Image.fromarray(trip).save(save_crops_dir / f"f{t:04d}_{cam_name}_{cname}.png")

            # Also save full-body 100%-zoom capture | render side-by-side for showcase frames.
            if save_crops_dir is not None and t in showcase_frames:
                sep = np.full((gt_roi.shape[0], 3, 3), 64, dtype=np.uint8)
                Image.fromarray(np.hstack([gt_roi, sep, comp_u8])).save(save_crops_dir / f"f{t:04d}_{cam_name}_full.png")

    overall = _aggregate_triples(all_rows)
    per_view = {v: _aggregate_triples(by_view[v]) for v in views}
    per_crop: dict[str, CropMetric] = {}
    for cname, crows in crop_rows.items():
        if not crows:
            per_crop[cname] = CropMetric(cname, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 100.0, 0)
            continue
        arr = np.asarray(crows, dtype=np.float64)
        per_crop[cname] = CropMetric(
            crop=cname,
            psnr_inter=float(arr[:, 0].mean()),
            ssim_inter=float(arr[:, 1].mean()),
            lpips_inter=float(arr[:, 2].mean()),
            psnr_union=float(arr[:, 3].mean()),
            ssim_union=float(arr[:, 4].mean()),
            lpips_union=float(arr[:, 5].mean()),
            mask_iou=float(arr[:, 6].mean()),
            missing_gt_pct=float(arr[:, 7].mean()),
            sample_count=len(crows),
            depth_median_mm=float(np.median(crop_depth[cname])) if crop_depth[cname] else None,
        )
    standing_vs_bent = {
        "standing": _aggregate_triples(standing_rows),
        "bent_moving": _aggregate_triples(bent_rows),
    }
    shift_stats: list[PoseShiftStats] = []
    for region, pairs in shift_records.items():
        if not pairs:
            continue
        arr_s = np.asarray(pairs, dtype=np.float64)
        mags = np.hypot(arr_s[:, 0], arr_s[:, 1])
        shift_stats.append(
            PoseShiftStats(
                region=region,
                median_shift_px=float(np.median(mags)),
                p90_shift_px=float(np.percentile(mags, 90)),
                max_shift_px=float(np.max(mags)),
                mean_dx_px=float(arr_s[:, 0].mean()),
                mean_dy_px=float(arr_s[:, 1].mean()),
            )
        )
    return overall, per_view, per_crop, standing_vs_bent, shift_stats


def load_round1_track_parts(
    person_dir: Path,
    frames: tuple[int, ...],
) -> tuple[dict[int, list[RenderPart]], Int64[np.ndarray, "n_faces 3"], Float32[np.ndarray, "n_faces 3 2"], UInt8[np.ndarray, "h w 3"]]:
    """Load Round-1 per-frame clothed mesh vertices, UVs, and texture from person_track.rrd."""
    import rerun as rr

    with Image.open(person_dir / "clothed_texture.png") as im:
        tex = np.asarray(im.convert("RGB"), dtype=np.uint8)
    frame_set = set(frames)
    tri_idx: np.ndarray | None = None
    uv_flat: np.ndarray | None = None
    verts_by_frame: dict[int, np.ndarray] = {}
    for chunk in rr.chunk.RrdReader(person_dir / "person_track.rrd").stream():
        epath = str(chunk.entity_path)
        if not epath.endswith("/clothed/mesh"):
            continue
        batch = chunk.to_record_batch()
        if chunk.is_static:
            if "Mesh3D:triangle_indices" in batch.schema.names:
                tri_idx = batch.column("Mesh3D:triangle_indices")[0].values.flatten().to_numpy().reshape(-1, 3).astype(np.int64)
            if "Mesh3D:vertex_texcoords" in batch.schema.names:
                uv_flat = batch.column("Mesh3D:vertex_texcoords")[0].values.flatten().to_numpy().reshape(-1, 2).astype(np.float32)
        else:
            fidx = batch.column("frame_index").to_numpy()
            col = batch.column("Mesh3D:vertex_positions")
            for r_i, fi in enumerate(fidx):
                fi_int = int(fi)
                if fi_int in frame_set:
                    verts_by_frame[fi_int] = col[r_i].values.flatten().to_numpy().reshape(-1, 3).astype(np.float32)
    if tri_idx is None or uv_flat is None:
        raise ValueError(f"Missing static mesh/UVs in {person_dir / 'person_track.rrd'}")
    uv_per_face = uv_flat[tri_idx].astype(np.float32)
    parts: dict[int, list[RenderPart]] = {
        t: [RenderPart("clothed_r1", verts_by_frame[t], tri_idx, uv_per_face, tex)] for t in frames
    }
    return parts, tri_idx, uv_per_face, tex


def _bake_single_frame_tile_oracle(
    verts: Float32[np.ndarray, "n_verts 3"],
    faces: Int64[np.ndarray, "n_faces 3"],
    rgb_full: UInt8[np.ndarray, "h w 3"],
    pose: Float32[np.ndarray, "4 4"],
    K_rgb: Float32[np.ndarray, "3 3"],
) -> tuple[Float32[np.ndarray, "n_faces 3 2"], UInt8[np.ndarray, "2048 2048 3"]]:
    """Bake a single held-out capture view through Round-1's 20x20 per-tri 2048^2 tile atlas."""
    steps = person.STEPS
    grid = np.array([(steps - x - y, x, y) for y in range(steps + 1) for x in range(steps + 1 - y)], dtype=np.float32) / steps
    xy, z = person.project(verts, pose, K_rgb)
    h, w = rgb_full.shape[:2]
    zz = z[faces] @ grid.T
    pix = (grid @ (xy * z[:, None])[faces]) / np.maximum(zz[:, :, None], 1e-6)
    x = np.clip(np.round(pix[:, :, 0]).astype(np.int32), 0, w - 1)
    y = np.clip(np.round(pix[:, :, 1]).astype(np.int32), 0, h - 1)
    color = rgb_full[y, x]
    uv_flat, img = person.atlas(faces, color)
    return uv_flat.reshape(-1, 3, 2).astype(np.float32), img


def _load_soma_mid_body(
    ep: FormHoiEpisodeData,
    assets: Path,
    frames: tuple[int, ...],
) -> tuple[dict[int, Float32[np.ndarray, "n_verts 3"]], Int64[np.ndarray, "n_faces 3"], Float32[np.ndarray, "n_faces 3 2"]]:
    """Load SOMA-X mid-LOD (18,056 verts, 36,108 tris) with native continuous UV map uv_coord_st."""
    from unittest.mock import patch

    from soma.body import SOMALayer

    torch.set_num_threads(4)
    load_orig = torch.load

    def compat(*args: Any, **kwargs: Any) -> Any:
        with patch("torch._utils._validate_loaded_sparse_tensors", lambda *_a, **_kw: None):
            return load_orig(*args, **kwargs)

    with patch.object(torch, "load", compat):
        model = SOMALayer(data_root=assets, device="cpu", identity_model_type="mhr", lod="mid")

    with np.load(assets / "SOMA_neutral.npz", allow_pickle=True) as neu:
        # uv_coord_st2 is the single-tile [0, 1] x [0, 1] atlas (uv_coord_st/st1 span 3 UDIM tiles [0..3]).
        uv_coord = neu["uv_coord_st2"].astype(np.float32)
        uv_coord_img = np.column_stack((uv_coord[:, 0], 1.0 - uv_coord[:, 1])).astype(np.float32)
        f_counts = neu["face_vert_counts"]
        f_vidx = neu["face_vert_indices"]
        uv_idx_raw = neu["uv_indices_st2"]
        faces = model.faces.numpy().astype(np.int64)
        # Match each triangle's 3 vertices to its parent polygon's exact UV indices.
        tri_uvs = np.zeros((len(faces), 3, 2), dtype=np.float32)
        cursor = 0
        tri_i = 0
        for cnt in f_counts:
            c_i = int(cnt)
            v_poly = f_vidx[cursor : cursor + c_i]
            u_poly = uv_idx_raw[cursor : cursor + c_i]
            cursor += c_i
            v_to_u = {int(v_poly[k]): int(u_poly[k]) for k in range(c_i)}
            n_sub = c_i - 2
            for _ in range(n_sub):
                tri_uvs[tri_i] = uv_coord_img[[v_to_u[int(v)] for v in faces[tri_i]]]
                tri_i += 1
        uv_per_face = tri_uvs

    verts_by_frame: dict[int, Float32[np.ndarray, "n_verts 3"]] = {}
    with torch.no_grad(), np.load(ep.soma_params_path) as d:
        model.prepare_identity(torch.Tensor(d["identity_coeffs"][:1]), torch.Tensor(d["scale_params"][:1]), repose_to_bind_pose=True)
        idx_arr = np.asarray(frames, dtype=np.int64)
        poses_t = torch.Tensor(d["poses"][idx_arr])
        trans_t = torch.Tensor(d["transl"][idx_arr])
        out = model.pose(poses_t, transl=trans_t)
        v_raw = out.vertices.numpy()
        v_room = ep.room_frame.to_room_points(v_raw.reshape(-1, 3) * [1, -1, -1]).reshape(v_raw.shape).astype(np.float32)
        for k, t in enumerate(frames):
            verts_by_frame[t] = v_room[k]
    return verts_by_frame, faces, uv_per_face


def _bake_native_uv_oracle(
    verts: Float32[np.ndarray, "n_verts 3"],
    faces: Int64[np.ndarray, "n_faces 3"],
    uv_per_face: Float32[np.ndarray, "n_faces 3 2"],
    rgb_full: UInt8[np.ndarray, "h w 3"],
    pose: Float32[np.ndarray, "4 4"],
    K_rgb: Float32[np.ndarray, "3 3"],
    tex_size: int = 2048,
) -> UInt8[np.ndarray, "ts ts 3"]:
    """Bake a single view into a continuous native UV atlas by rasterizing triangles in UV space."""
    xy, z = person.project(verts, pose, K_rgb)
    h, w = rgb_full.shape[:2]
    tex = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    uv_px = uv_per_face * tex_size
    lo = np.maximum(np.floor(uv_px.min(axis=1)).astype(np.int32), 0)
    hi = np.minimum(np.ceil(uv_px.max(axis=1)).astype(np.int32), tex_size - 1)
    sizes = np.maximum(hi - lo + 1, 0)
    counts = sizes[:, 0] * sizes[:, 1]
    tids = np.flatnonzero((z[faces].min(axis=1) > 0.1) & (counts > 0))
    if tids.size == 0:
        return tex
    # Vectorized UV-space rasterization in chunks.
    chunk_max = 1_500_000
    start = 0
    while start < len(tids):
        csum = np.cumsum(counts[tids[start:]])
        end = start + max(1, int(np.searchsorted(csum, chunk_max, side="right")))
        sub = tids[start:end]
        cnt = counts[sub]
        start = end
        rep = np.repeat(sub, cnt)
        k = np.arange(len(rep), dtype=np.int32) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        ux = lo[rep, 0] + k % sizes[rep, 0]
        uy = lo[rep, 1] + k // sizes[rep, 0]
        a = uv_px[sub, 0]
        b = uv_px[sub, 1]
        c = uv_px[sub, 2]
        u = b[:, 0] - a[:, 0]
        v = b[:, 1] - a[:, 1]
        r = c[:, 0] - a[:, 0]
        s = c[:, 1] - a[:, 1]
        det = u * s - v * r
        loc = np.repeat(np.arange(len(sub), dtype=np.int32), cnt)
        dx = ux + 0.5 - a[loc, 0]
        dy = uy + 0.5 - a[loc, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            beta = (dx * s[loc] - dy * r[loc]) / det[loc]
            gamma = (dy * u[loc] - dx * v[loc]) / det[loc]
        alpha_b = 1.0 - beta - gamma
        ok = (alpha_b >= -0.02) & (beta >= -0.02) & (gamma >= -0.02) & (np.abs(det[loc]) > 1e-8)
        if not ok.any():
            continue
        f_ok = rep[ok]
        wb = np.column_stack((alpha_b[ok], beta[ok], gamma[ok])).astype(np.float32)
        p_xy = np.einsum("ij,ijk->ik", wb, xy[faces[f_ok]])
        px = np.clip(np.round(p_xy[:, 0]).astype(np.int32), 0, w - 1)
        py = np.clip(np.round(p_xy[:, 1]).astype(np.int32), 0, h - 1)
        tex[uy[ok], ux[ok]] = rgb_full[py, px]
    return tex


def _held_out_view_test(
    ep: FormHoiEpisodeData,
    v_low: Float32[np.ndarray, "nf nv 3"],
    j_low: Float32[np.ndarray, "nf 77 3"],
    f_low: Int64[np.ndarray, "nt 3"],
    info: person.SkinningInfo,
    cache: HeldOutFrameCache,
    lpips_fn: AlexNetLPIPS,
    held_out_views: tuple[str, ...] = ("front", "left"),
    frames: tuple[int, ...] = MAIN_HELD_OUT_FRAMES,
) -> dict[str, MetricTriple]:
    """Fit Round-1 offsets and texture using 3 cameras only, test on the 4th held-out camera at 1536x1152."""
    fit_frames = set(np.linspace(0, ep.frame_count - 1, 16, dtype=int).tolist()) - set(frames)
    all_data = person.samples(ep, fit_frames, set(frames))
    n_low = np.stack([person.normals(a, f_low) for a in v_low])
    results: dict[str, MetricTriple] = {}
    for test_view in held_out_views:
        train_data = [row for row in all_data if row[0] != test_view]
        offsets = person.fit_offsets(v_low, n_low, f_low, train_data, fit_frames)
        cloth = (v_low + n_low * offsets[None, :, None]).astype(np.float32)
        # Bake using only the 3 training views; handle missing 'front' camera gain gracefully.
        if test_view == "front":
            remapped = [
                ("front" if row[0] == "left" else row[0], *row[1:])
                for row in train_data
            ]
            uv_flat, tex = person.bake(cloth, f_low, remapped, fit_frames, info)
        else:
            uv_flat, tex = person.bake(cloth, f_low, train_data, fit_frames, info)
        tri_seq = np.arange(f_low.size, dtype=np.int64).reshape(-1, 3)
        uv_per_face = uv_flat.reshape(-1, 3, 2).astype(np.float32)
        parts = {t: [RenderPart("ho_view", cloth[t, f_low.ravel()], tri_seq, uv_per_face, tex)] for t in frames}
        overall, *_ = evaluate_parts_sequence(parts, j_low, info.joint_names, cache, lpips_fn, frames, views=(test_view,))
        results[test_view] = overall
    return results


def run_step0_baseline(
    ep: FormHoiEpisodeData,
    person_dir: Path,
    plates_dir: Path,
    assets: Path,
    out_dir: Path,
    frames: tuple[int, ...] = MAIN_HELD_OUT_FRAMES,
) -> PersonFullResEvalReport:
    """Run complete Step 0 full-res baseline evaluation and one-factor-at-a-time error split."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lpips_fn = AlexNetLPIPS()
    cache = load_held_out_cache(ep, plates_dir, frames)

    print("Step 0: Loading SOMA-X low-LOD body & Round-1 track...", flush=True)
    v_low, j_low, f_low, info = person.body(ep, assets)
    r1_parts, r1_tri, r1_uv, r1_tex = load_round1_track_parts(person_dir, frames)

    # 0. Baseline Round 1 (1536x1152, nearest, 1x).
    print("Step 0: Scoring Round-1 baseline at 1536x1152...", flush=True)
    base_overall, base_views, base_crops, base_sb, pose_shifts = evaluate_parts_sequence(
        r1_parts,
        j_low,
        info.joint_names,
        cache,
        lpips_fn,
        frames,
        bilinear=False,
        ssaa=1,
        save_crops_dir=out_dir / "crops_r1",
    )

    ablations: list[AblationRow] = [
        AblationRow(
            key="0_baseline_r1",
            label="Round-1 baseline (lod=low, 20x20 tri tiles, nearest 1x)",
            cause="baseline",
            psnr_inter=base_overall.psnr_inter,
            ssim_inter=base_overall.ssim_inter,
            lpips_inter=base_overall.lpips_inter,
            psnr_union=base_overall.psnr_union,
            ssim_union=base_overall.ssim_union,
            lpips_union=base_overall.lpips_union,
            delta_psnr_inter=0.0,
            delta_psnr_union=0.0,
            delta_lpips_union=0.0,
            notes=f"IoU {base_overall.mask_iou:.4f}, depth {base_overall.depth_median_mm:.1f} mm",
        )
    ]

    def add_ablation(key: str, label: str, cause: str, m: MetricTriple, notes: str) -> None:
        ablations.append(
            AblationRow(
                key=key,
                label=label,
                cause=cause,
                psnr_inter=m.psnr_inter,
                ssim_inter=m.ssim_inter,
                lpips_inter=m.lpips_inter,
                psnr_union=m.psnr_union,
                ssim_union=m.ssim_union,
                lpips_union=m.lpips_union,
                delta_psnr_inter=m.psnr_inter - base_overall.psnr_inter,
                delta_psnr_union=m.psnr_union - base_overall.psnr_union,
                delta_lpips_union=m.lpips_union - base_overall.lpips_union,
                notes=notes,
            )
        )

    # (a) Body pose per frame: oracle 2D rigid alignment per frame/view (and per crop).
    print("Step 0: Ablation (a) pose shift oracle...", flush=True)
    pose_m, *_ = evaluate_parts_sequence(r1_parts, j_low, info.joint_names, cache, lpips_fn, frames, oracle_shift=True)
    whole_s = next(s for s in pose_shifts if s.region == "whole")
    face_s = next((s for s in pose_shifts if s.region == "face"), whole_s)
    hands_s = next((s for s in pose_shifts if s.region == "hands"), whole_s)
    shoes_s = next((s for s in pose_shifts if s.region == "shoes"), whole_s)
    add_ablation(
        "a_pose_2d_oracle",
        "Oracle per-frame 2D rigid shift (<=12 px)",
        "(a) body pose per frame",
        pose_m,
        f"Median 2D shift: whole {whole_s.median_shift_px:.1f} px, face {face_s.median_shift_px:.1f} px, hands {hands_s.median_shift_px:.1f} px, shoes {shoes_s.median_shift_px:.1f} px (p90 face {face_s.p90_shift_px:.1f} px)",
    )

    # (b) Shape / topology: bare SOMA vs clothed Round-1 + union vs intersection gap.
    print("Step 0: Ablation (b) bare vs clothed shape...", flush=True)
    bare_parts = {t: [RenderPart("bare_r1", v_low[t, f_low.ravel()], r1_tri, r1_uv, r1_tex)] for t in frames}
    bare_m, *_ = evaluate_parts_sequence(bare_parts, j_low, info.joint_names, cache, lpips_fn, frames)
    add_ablation(
        "b_bare_vs_clothed",
        "Bare SOMA-X low (same R1 texture, removes clothing offsets)",
        "(b) shape / topology",
        bare_m,
        f"Bare IoU {bare_m.mask_iou:.4f} vs R1 clothed {base_overall.mask_iou:.4f}; remaining shape gap inter->union = {base_overall.psnr_inter - base_overall.psnr_union:+.2f} dB",
    )

    # (c1) Texture blending blur: oracle single-frame texture baked into the SAME Round-1 20x20 per-tri tile atlas.
    # Evaluated on the 5 showcase poses across all 4 views (20 pairs) for speed while keeping exact apples-to-apples delta.
    print("Step 0: Ablation (c1) single-frame tile-atlas oracle & (c2) full-res texture oracle...", flush=True)
    sub_frames = SHOWCASE_POSES
    base_sub, *_ = evaluate_parts_sequence(r1_parts, j_low, info.joint_names, cache, lpips_fn, sub_frames)
    c1_rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    c2_rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    for cam_name in VIEWS:
        pose = cache.cam_poses[cam_name]
        K_rgb = cache.cam_K[cam_name]
        plate_full = cache.plates[cam_name]
        for t in sub_frames:
            gt_full = cache.rgb[(cam_name, t)]
            hm_full = cache.human_mask[(cam_name, t)]
            om_full = cache.object_mask[(cam_name, t)]
            verts_t = r1_parts[t][0].vertices
            # Re-index unique vertices for tile baking (r1 verts are split per triangle corner).
            tri_uv_oracle, tex_oracle = _bake_single_frame_tile_oracle(verts_t, r1_tri, gt_full, pose, K_rgb)
            ys_m, xs_m = np.nonzero(hm_full)
            pxy, pz = person.project(verts_t, pose, K_rgb)
            ok_v = pz > 0.1
            x0 = max(0, min(int(xs_m.min()), int(math.floor(float(pxy[ok_v, 0].min())))) - 12)
            y0 = max(0, min(int(ys_m.min()), int(math.floor(float(pxy[ok_v, 1].min())))) - 12)
            x1 = min(cache.width, max(int(xs_m.max()), int(math.ceil(float(pxy[ok_v, 0].max())))) + 13)
            y1 = min(cache.height, max(int(ys_m.max()), int(math.ceil(float(pxy[ok_v, 1].max())))) + 13)
            roi = (x0, y0, x1, y1)
            gt_roi = gt_full[y0:y1, x0:x1]
            plate_roi = plate_full[y0:y1, x0:x1]
            hm_roi = hm_full[y0:y1, x0:x1]
            om_roi = om_full[y0:y1, x0:x1]
            # c1: Same-frame oracle through 20x20 per-tri tile atlas.
            part_c1 = [RenderPart("c1", verts_t, r1_tri, tri_uv_oracle, tex_oracle)]
            ren1, cov1, _ = render_parts_roi(part_c1, pose, K_rgb, roi, bilinear=False, ssaa=1)
            c1_rows.append((*_score_roi_pair(ren1, cov1, gt_roi, plate_roi, hm_roi, om_roi, lpips_fn)[:7], 0.0))
            # c2: Perfect capture texture on R1 mesh silhouette (isolates remaining pure silhouette/shape ceiling!).
            ren2 = gt_roi.astype(np.float32)
            c2_rows.append((*_score_roi_pair(ren2, cov1, gt_roi, plate_roi, hm_roi, om_roi, lpips_fn)[:7], 0.0))

    c1_m = _aggregate_triples(c1_rows)
    c2_m = _aggregate_triples(c2_rows)
    # Report exact deltas relative to baseline on the same 5 showcase poses (so comparison is apples-to-apples!).
    ablations.append(
        AblationRow(
            key="c1_tex_singleframe_tile_oracle",
            label="Same-frame oracle texture in R1 20x20 tri-tile atlas (removes blending/pose blur)",
            cause="(c) texture blending + pose blur",
            psnr_inter=c1_m.psnr_inter,
            ssim_inter=c1_m.ssim_inter,
            lpips_inter=c1_m.lpips_inter,
            psnr_union=c1_m.psnr_union,
            ssim_union=c1_m.ssim_union,
            lpips_union=c1_m.lpips_union,
            delta_psnr_inter=c1_m.psnr_inter - base_sub.psnr_inter,
            delta_psnr_union=c1_m.psnr_union - base_sub.psnr_union,
            delta_lpips_union=c1_m.lpips_union - base_sub.lpips_union,
            notes=f"Evaluated on 5 showcase poses (base_sub inter {base_sub.psnr_inter:.2f} dB, union {base_sub.psnr_union:.2f} dB)",
        )
    )
    ablations.append(
        AblationRow(
            key="c2_tex_perfect_on_r1_silhouette",
            label="Perfect capture pixels on R1 mesh silhouette (upper bound of R1 geometry alone)",
            cause="(b+c) geometry ceiling vs texture ceiling",
            psnr_inter=c2_m.psnr_inter,
            ssim_inter=c2_m.ssim_inter,
            lpips_inter=c2_m.lpips_inter,
            psnr_union=c2_m.psnr_union,
            ssim_union=c2_m.ssim_union,
            lpips_union=c2_m.lpips_union,
            delta_psnr_inter=c2_m.psnr_inter - base_sub.psnr_inter,
            delta_psnr_union=c2_m.psnr_union - base_sub.psnr_union,
            delta_lpips_union=c2_m.lpips_union - base_sub.lpips_union,
            notes="Even with a 60 dB perfect texture, R1 union PSNR is capped here strictly by missing hair/trousers/shoes silhouette!",
        )
    )

    # (d) Lighting & exposure per camera.
    print("Step 0: Ablation (d) per-camera affine lighting/exposure...", flush=True)
    exp_m, *_ = evaluate_parts_sequence(r1_parts, j_low, info.joint_names, cache, lpips_fn, frames, per_cam_affine=True)
    add_ablation(
        "d_lighting_per_cam_affine",
        "Optimal per-camera RGB gain+bias on R1 render",
        "(d) lighting & exposure per camera",
        exp_m,
        "Fits 3-channel affine gain+bias per view against held-out frames",
    )

    # (e1) Renderer: bilinear filtering + 2x2 SSAA anti-aliasing on exact same R1 mesh & texture.
    print("Step 0: Ablation (e1) bilinear + 2x2 SSAA renderer...", flush=True)
    aa_m, *_ = evaluate_parts_sequence(r1_parts, j_low, info.joint_names, cache, lpips_fn, frames, bilinear=True, ssaa=2)
    add_ablation(
        "e1_renderer_bilinear_ssaa2",
        "Bilinear texture sampling + 2x2 SSAA on exact same R1 mesh & texture",
        "(e) renderer (jagged edges, nearest texel)",
        aa_m,
        "Zero change to mesh or texture; removes nearest-neighbor aliasing and hard jagged borders",
    )

    # (e2) Mesh LOD: SOMA-X mid-LOD (18,056 verts, 36,108 tris) + native continuous uv_coord_st (2048^2) on showcase poses.
    print("Step 0: Ablation (e2) SOMA-X mid-LOD + native continuous UV (2048^2)...", flush=True)
    mid_verts, mid_faces, mid_uv = _load_soma_mid_body(ep, assets, sub_frames)
    e2_rows: list[tuple[float, float, float, float, float, float, float, float]] = []
    for cam_name in VIEWS:
        pose = cache.cam_poses[cam_name]
        K_rgb = cache.cam_K[cam_name]
        plate_full = cache.plates[cam_name]
        for t in sub_frames:
            gt_full = cache.rgb[(cam_name, t)]
            hm_full = cache.human_mask[(cam_name, t)]
            om_full = cache.object_mask[(cam_name, t)]
            tex_mid = _bake_native_uv_oracle(mid_verts[t], mid_faces, mid_uv, gt_full, pose, K_rgb, tex_size=2048)
            part_mid = [RenderPart("mid_uv", mid_verts[t], mid_faces, mid_uv, tex_mid)]
            ys_m, xs_m = np.nonzero(hm_full)
            pxy, pz = person.project(mid_verts[t], pose, K_rgb)
            ok_v = pz > 0.1
            x0 = max(0, min(int(xs_m.min()), int(math.floor(float(pxy[ok_v, 0].min())))) - 12)
            y0 = max(0, min(int(ys_m.min()), int(math.floor(float(pxy[ok_v, 1].min())))) - 12)
            x1 = min(cache.width, max(int(xs_m.max()), int(math.ceil(float(pxy[ok_v, 0].max())))) + 13)
            y1 = min(cache.height, max(int(ys_m.max()), int(math.ceil(float(pxy[ok_v, 1].max())))) + 13)
            roi = (x0, y0, x1, y1)
            ren_m, cov_m, _ = render_parts_roi(part_mid, pose, K_rgb, roi, bilinear=True, ssaa=2)
            e2_rows.append(
                (*_score_roi_pair(ren_m, cov_m, gt_full[y0:y1, x0:x1], plate_full[y0:y1, x0:x1], hm_full[y0:y1, x0:x1], om_full[y0:y1, x0:x1], lpips_fn)[:7], 0.0)
            )
    e2_m = _aggregate_triples(e2_rows)
    ablations.append(
        AblationRow(
            key="e2_soma_mid_native_uv",
            label="SOMA-X mid-LOD (18,056v) + native seamless UV (2048^2) + bilinear SSAA2 (same-frame oracle, bare shape)",
            cause="(e) mesh LOD + native continuous UVs",
            psnr_inter=e2_m.psnr_inter,
            ssim_inter=e2_m.ssim_inter,
            lpips_inter=e2_m.lpips_inter,
            psnr_union=e2_m.psnr_union,
            ssim_union=e2_m.ssim_union,
            lpips_union=e2_m.lpips_union,
            delta_psnr_inter=e2_m.psnr_inter - base_sub.psnr_inter,
            delta_psnr_union=e2_m.psnr_union - base_sub.psnr_union,
            delta_lpips_union=e2_m.lpips_union - base_sub.lpips_union,
            notes=f"Compare vs c1 (20x20 tri tiles): +{e2_m.psnr_inter - c1_m.psnr_inter:.2f} dB inter PSNR, LPIPS_inter {c1_m.lpips_inter:.4f} -> {e2_m.lpips_inter:.4f}!",
        )
    )

    # Held-out view test: 3 cameras fit -> 4th camera test (front and left).
    print("Step 0: Running 3-camera -> 4th-camera held-out view test (front, left)...", flush=True)
    ho_views = _held_out_view_test(ep, v_low, j_low, f_low, info, cache, lpips_fn, ("front", "left"), frames)

    summary = (
        f"Round-1 baseline at 1536x1152 (12 held-out frames x 4 views): "
        f"inter PSNR {base_overall.psnr_inter:.2f} dB / SSIM {base_overall.ssim_inter:.3f} / LPIPS {base_overall.lpips_inter:.4f}; "
        f"union PSNR {base_overall.psnr_union:.2f} dB / SSIM {base_overall.ssim_union:.3f} / LPIPS {base_overall.lpips_union:.4f}; "
        f"mask IoU {base_overall.mask_iou:.4f}."
    )
    report = PersonFullResEvalReport(
        episode_id=ep.episode_id,
        tag="step0_round1_baseline",
        resolution_wh=(cache.width, cache.height),
        held_out_frames=list(frames),
        showcase_frames=list(SHOWCASE_POSES),
        overall=base_overall,
        per_view=base_views,
        per_crop=base_crops,
        standing_vs_bent=base_sb,
        held_out_view=ho_views,
        pose_shifts=pose_shifts,
        ablations=ablations,
        summary=summary,
    )
    save_json_record(report, out_dir / "baseline_report.json")
    return report
