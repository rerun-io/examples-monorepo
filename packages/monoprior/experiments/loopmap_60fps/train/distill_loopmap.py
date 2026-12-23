"""Teacher-matching step distillation + FP8/NVFP4 (+ FP8 Attention) QAT for LoopMap.

Trains a W=8, L=1 student (initialized from official LoopMap or a Phase 1 checkpoint)
to match the frozen official W=8, L=4 @ 512 Teacher on strictly disjoint multi-domain
catalog clips (verified against both eval_manifest.json and hidden_manifest.json).
Zero ground-truth labels are read; checkpoints are saved strictly as standard
LoopMap .safetensors state dicts under NAS scratch.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

EVAL_DIR = Path(__file__).resolve().parents[1] / "eval"
sys.path.insert(0, str(EVAL_DIR))
from loader import load_clip, load_manifest  # noqa: E402


# --- Exact NVFP4 / FP8 STE fake quantization matching trtkit/nvfp4.py & onnx_qdq.py ---
_E2M1_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _fake_nvfp4_tensor(x: Tensor) -> Tensor:
    """Per-16 E2M1 + UE4M3 block fake quantization (matches trtkit.nvfp4 / TRT_FP4DynamicQuantize)."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if k % 16 != 0:
        return x
    xf = x.float().reshape(-1, k // 16, 16)
    g = (6.0 * 448.0) / xf.abs().amax().clamp(min=1e-12)
    bamax = xf.abs().amax(dim=-1)
    sb = (bamax / 6.0 * g).clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn).float()
    safe_sb = torch.where(sb == 0, torch.ones_like(sb), sb)
    scaled = xf * (g / safe_sb)[..., None]
    a = scaled.abs().clamp(max=6.0)
    code = torch.zeros_like(a, dtype=torch.long)
    code = torch.where(a > 0.25, 1, code)
    code = torch.where(a >= 0.75, 2, code)
    code = torch.where(a > 1.25, 3, code)
    code = torch.where(a >= 1.75, 4, code)
    code = torch.where(a > 2.5, 5, code)
    code = torch.where(a >= 3.5, 6, code)
    code = torch.where(a > 5.0, 7, code)
    grid = _E2M1_GRID.to(device=x.device, dtype=torch.float32)
    mag = grid[code]
    deq = torch.where(scaled < 0, -mag, mag) * (safe_sb / g)[..., None]
    deq = deq.reshape(orig_shape).to(x.dtype)
    return x + (deq - x).detach()


def _fake_fp8_tensor(x: Tensor, per_channel_0: bool = False, headroom: float = 1.0) -> Tensor:
    """E4M3FN fake quantization (per-output-channel for weights, per-tensor for activations)."""
    xf = x.float()
    if per_channel_0:
        amax = xf.abs().flatten(1).amax(dim=1).clamp(min=1e-12).reshape(-1, *([1] * (xf.ndim - 1)))
    else:
        amax = xf.abs().amax().clamp(min=1e-12) * headroom
    scale = amax / 448.0
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    q = q.to(x.dtype)
    return x + (q - x).detach()


class QatLinearWrapper(nn.Module):
    """Wraps an nn.Linear (including LinearKMaskedBias) with STE fake quantization."""

    def __init__(self, inner: nn.Linear, mode: str) -> None:
        super().__init__()
        self.inner = inner
        self.mode = mode
        self.in_features = inner.in_features
        self.out_features = inner.out_features

    def forward(self, x: Tensor) -> Tensor:
        w = self.inner.weight
        b = self.inner.bias
        bias_mask = self.inner._buffers.get("bias_mask")
        if b is not None and bias_mask is not None:
            b = b * bias_mask
        if self.mode == "nvfp4":
            xq = _fake_nvfp4_tensor(x)
            wq = _fake_nvfp4_tensor(w)
        elif self.mode == "fp8":
            xq = _fake_fp8_tensor(x, per_channel_0=False, headroom=2.0)
            wq = _fake_fp8_tensor(w, per_channel_0=True, headroom=1.0)
        else:
            xq, wq = x, w
        return F.linear(xq, wq, b)


def _fp8_attn_compute(module: Any, qkv: Tensor, attn_bias: Any = None, rope: Any = None) -> Tensor:
    """Drop-in compute_attention applying FP8 E4M3FN STE fake-quant to Q, K, V (matches trtkit Fp8Attention)."""
    B, N, _ = qkv.shape
    C = module.qkv.in_features
    qkv_r = qkv.reshape(B, N, 3, module.num_heads, C // module.num_heads)
    q, k, v = torch.unbind(qkv_r, 2)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if module.use_qk_norm:
        q = module.q_norm(q)
        k = module.k_norm(k)
    if rope is not None:
        q, k = module.apply_rope(q, k, rope)
    q = _fake_fp8_tensor(q, per_channel_0=False, headroom=1.25)
    k = _fake_fp8_tensor(k, per_channel_0=False, headroom=1.25)
    v = _fake_fp8_tensor(v, per_channel_0=False, headroom=1.25)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
    return out.transpose(1, 2).reshape(B, N, C)


def wrap_model_qat(
    model: nn.Module,
    qat_mode: str,
    encoder_qat_mode: str,
    fp8_head_blocks: int,
    fp8_tail_blocks: int,
    nvfp4_mlp_only: bool,
    qat_fp8_attn: bool,
) -> tuple[int, int]:
    """Wrap aggregator (and encoder) Linear layers + optional SelfAttention Q/K/V with STE fake-quant."""
    from loopmap.models.layers.attention import SelfAttention

    wrapped_lin = 0
    wrapped_attn = 0
    if qat_mode != "none":
        agg: Any = model.aggregator  # type: ignore[attr-defined]
        depth = int(agg.depth)
        for block_list_name in ("frame_blocks", "inter_frame_blocks"):
            blocks = getattr(agg, block_list_name)
            for idx, block in enumerate(blocks):
                remaining = depth - idx
                block_fp8 = qat_mode == "nvfp4" and (idx < fp8_head_blocks or remaining <= fp8_tail_blocks)
                for parent_name, parent in list(block.named_modules()):
                    for child_name, child in list(parent.named_children()):
                        if isinstance(child, nn.Linear) and child.in_features % 16 == 0:
                            is_mlp = "mlp" in parent_name or child_name in ("fc1", "fc2")
                            if block_fp8 or (qat_mode == "nvfp4" and nvfp4_mlp_only and not is_mlp):
                                lin_mode = "fp8"
                            else:
                                lin_mode = qat_mode
                            setattr(parent, child_name, QatLinearWrapper(child, lin_mode))
                            wrapped_lin += 1
                    if qat_fp8_attn and isinstance(parent, SelfAttention):
                        parent.compute_attention = partial(_fp8_attn_compute, parent)
                        wrapped_attn += 1

    if encoder_qat_mode != "none":
        enc: Any = model.image_encoder  # type: ignore[attr-defined]
        for _parent_name, parent in list(enc.named_modules()):
            for child_name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear) and child.in_features % 16 == 0:
                    setattr(parent, child_name, QatLinearWrapper(child, encoder_qat_mode))
                    wrapped_lin += 1
            if qat_fp8_attn and isinstance(parent, SelfAttention):
                parent.compute_attention = partial(_fp8_attn_compute, parent)
                wrapped_attn += 1

    return wrapped_lin, wrapped_attn


def unwrap_qat_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Export a clean standard LoopMap state_dict with any QatLinearWrapper stripped."""
    raw = model.state_dict()
    clean: dict[str, Tensor] = {}
    for k, v in raw.items():
        clean_k = k.replace(".inner.", ".")
        clean[clean_k] = v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return clean


def build_disjoint_train_specs(
    catalog_url: str,
    n_arkit: int = 24,
    n_euroc: int = 8,
    n_hilti: int = 10,
    n_tumvi: int = 8,
    frames_per_clip: int = 128,
) -> list[dict[str, Any]]:
    """Build a strictly disjoint multi-domain training clip list verified against eval + hidden manifests."""
    from rerun.catalog import CatalogClient

    forbidden: set[str] = set()
    for mf in ("eval_manifest.json", "hidden_manifest.json"):
        data = load_manifest(EVAL_DIR / mf)
        for clip in data.get("eval_clips", []):
            if "segment_id" in clip:
                forbidden.add(clip["segment_id"])
        if "speed_clip" in data and "segment_id" in data["speed_clip"]:
            forbidden.add(data["speed_clip"]["segment_id"])

    client = CatalogClient(catalog_url)
    specs: list[dict[str, Any]] = []

    def add_domain(
        dataset: str,
        count: int,
        video_entity: str,
        camera_entity: str,
        undistort: bool,
        start_frame: int,
        stride: int,
        domain_tag: str,
        step_pick: int = 1,
    ) -> None:
        ds = client.get_dataset(dataset)
        disjoint = [s for s in sorted(ds.segment_ids()) if s not in forbidden]
        picked = disjoint[:: max(1, step_pick)][:count]
        for seg in picked:
            assert seg not in forbidden, f"Overlap with eval/hidden: {seg}"
            specs.append(
                {
                    "name": seg,
                    "domain": domain_tag,
                    "source": "catalog",
                    "dataset": dataset,
                    "segment_id": seg,
                    "video_entity": video_entity,
                    "camera_entity": camera_entity,
                    "rig_entity": "/world/rig_00",
                    "timeline": "video_time",
                    "start_frame": start_frame,
                    "stride": stride,
                    "num_frames": frames_per_clip,
                    "undistort": undistort,
                }
            )

    add_domain(
        "dataforge.small.arkitscenes", n_arkit, "/world/rig_00/cam_00/pinhole/video", "/world/rig_00/cam_00",
        undistort=False, start_frame=0, stride=4, domain_tag="arkitscenes", step_pick=14,
    )
    add_domain(
        "dataforge.small.euroc", n_euroc, "/world/rig_00/cam_00/pinhole/video", "/world/rig_00/cam_00",
        undistort=True, start_frame=100, stride=1, domain_tag="euroc", step_pick=1,
    )
    add_domain(
        "dataforge.small.hilti2026", n_hilti, "/world/rig_00/cam_02/pinhole/video", "/world/rig_00/cam_02",
        undistort=False, start_frame=100, stride=2, domain_tag="hilti2026", step_pick=2,
    )
    add_domain(
        "dataforge.small.tum-vi", n_tumvi, "/world/rig_00/cam_00/pinhole/video", "/world/rig_00/cam_00",
        undistort=True, start_frame=100, stride=1, domain_tag="tum-vi", step_pick=3,
    )
    return specs


def preprocess_window_gpu(
    frames: list[np.ndarray], target_size: int, device: torch.device, patch_size: int = 16
) -> Tensor:
    """Batch GPU bicubic preprocess matching LoopMapTrtStreamer (crop mode)."""
    h, w = frames[0].shape[:2]
    height = round(h * (target_size / w) / patch_size) * patch_size
    width = target_size
    arr = np.stack(frames, axis=0)
    x = torch.from_numpy(arr).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, (height, width), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
    if height > target_size:
        top = (height - target_size) // 2
        x = x[:, :, top : top + target_size]
    return x.unsqueeze(0).contiguous()


def aggregator_forward_checkpointed(agg: Any, tokens: Tensor, patch_grid_hw: tuple[int, int]) -> list[Tensor | None]:
    """Run LoopMap Aggregator with per-block-pair activation checkpointing."""
    frame_rope = agg.patch_rope(patch_grid_hw, tokens.device)
    batch_size, num_frames, num_tokens, embed_dim = tokens.shape
    x = tokens.reshape(batch_size * num_frames, num_tokens, embed_dim)
    outputs: list[Tensor | None] = [None] * agg.depth
    for block_idx in range(agg.depth):
        need_cache = block_idx in agg.cached_layer_indices

        def run_pair(
            inp: Tensor, bidx: int = block_idx, cache_it: bool = need_cache
        ) -> tuple[Tensor, Tensor]:
            t, ft = agg._run_frame_block(inp, batch_size, num_frames, num_tokens, embed_dim, bidx, frame_rope)
            t = agg._run_inter_frame_attention_block(t, batch_size, num_frames, num_tokens, embed_dim, bidx)
            return (t, ft) if cache_it else (t, t.new_empty(0))

        x, frame_tokens = checkpoint(run_pair, x, use_reentrant=False)  # type: ignore[misc]
        if need_cache:
            outputs[block_idx] = torch.cat([frame_tokens, x], dim=-1)
    return outputs


def pose_enc_to_c2w_diff(pose_enc: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Differentiable decode of (1, V, 9) pose_enc -> (V, 3, 3) R_c2w, (V, 3) t_c2w, (V, 2) fov (frame-0 aligned)."""
    from loopmap.utils.camera import quat_to_mat

    p = pose_enc[0].float()
    t_w2c = p[:, :3]
    q = F.normalize(p[:, 3:7], dim=-1, eps=1e-6)
    fov = p[:, 7:9]
    R_w2c = quat_to_mat(q)
    R_c2w = R_w2c.transpose(-1, -2)
    t_c2w = -(R_c2w @ t_w2c.unsqueeze(-1)).squeeze(-1)
    R0_inv = R_c2w[0].transpose(-1, -2)
    t0 = t_c2w[0]
    R_rel = R0_inv.unsqueeze(0) @ R_c2w
    t_rel = (R0_inv.unsqueeze(0) @ (t_c2w - t0).unsqueeze(-1)).squeeze(-1)
    return R_rel, t_rel, fov


def compute_distillation_loss(
    pose_enc_s: Tensor,
    depth_s: Tensor,
    taps_special_s: list[Tensor],
    pose_enc_t: Tensor,
    depth_t: Tensor,
    taps_special_t: list[Tensor],
    same_origin: bool = True,
) -> tuple[Tensor, dict[str, float]]:
    """Sharp teacher-matching loss directly targeting sub-degree RPE_r, mm RPE_t, ATE, R/T AUC15, AbsRel, d1."""
    hs, ws = int(depth_s.shape[-2]), int(depth_s.shape[-1])
    dt = F.interpolate(depth_t.float(), size=(hs, ws), mode="bilinear", align_corners=False)
    ds = depth_s.float()
    valid = (dt > 1e-3) & torch.isfinite(dt) & (ds > 1e-4) & torch.isfinite(ds)
    med_d = dt[valid].median().clamp(min=0.1).detach() if valid.any() else dt.new_tensor(1.0)

    # 1. Pose encoding match (fov always matches; raw t/q match when student and teacher share frame-0 origin)
    ps = pose_enc_s[0].float()
    pt = pose_enc_t[0].float().detach()
    loss_fov = F.smooth_l1_loss(ps[:, 7:9], pt[:, 7:9], beta=0.005)
    if same_origin:
        qs = F.normalize(ps[:, 3:7], dim=-1, eps=1e-6)
        qt = F.normalize(pt[:, 3:7], dim=-1, eps=1e-6)
        q_sign = torch.where((qs * qt).sum(dim=-1, keepdim=True) < 0, -1.0, 1.0)
        loss_penc = (
            F.smooth_l1_loss(ps[:, :3] / med_d, pt[:, :3] / med_d, beta=0.005)
            + 2.0 * F.smooth_l1_loss(qs, qt * q_sign, beta=0.005)
            + loss_fov
        )
    else:
        loss_penc = loss_fov

    # 2. Pairwise relative rotation & translation (3x weight on adjacent pairs for RPE_r & RPE_t)
    Rs, ts, _ = pose_enc_to_c2w_diff(pose_enc_s)
    Rt, tt, _ = pose_enc_to_c2w_diff(pose_enc_t.detach())
    V = Rs.shape[0]
    R_ij_s = Rs.unsqueeze(1).transpose(-1, -2) @ Rs.unsqueeze(0)
    R_ij_t = Rt.unsqueeze(1).transpose(-1, -2) @ Rt.unsqueeze(0)
    rot_err = (R_ij_s - R_ij_t).square().sum(dim=(-1, -2)).add(1e-8).sqrt()
    idx = torch.arange(V, device=Rs.device)
    pair_w = torch.where((idx[None, :] - idx[:, None]).abs() == 1, 5.0, 1.0)
    pair_w = pair_w * (idx[None, :] != idx[:, None]).float()
    loss_rot = (rot_err * pair_w).sum() / pair_w.sum().clamp(min=1.0)

    t_ij_s = (Rs.unsqueeze(1).transpose(-1, -2) @ (ts.unsqueeze(0) - ts.unsqueeze(1)).unsqueeze(-1)).squeeze(-1) / med_d
    t_ij_t = (Rt.unsqueeze(1).transpose(-1, -2) @ (tt.unsqueeze(0) - tt.unsqueeze(1)).unsqueeze(-1)).squeeze(-1) / med_d
    loss_trans_vec = (
        F.smooth_l1_loss(t_ij_s, t_ij_t, beta=0.005, reduction="none").mean(dim=-1) * pair_w
    ).sum() / pair_w.sum().clamp(min=1.0)
    t_norm_t = t_ij_t.norm(dim=-1)
    dir_mask = (t_norm_t > 0.015) & (pair_w > 0)
    if dir_mask.any():
        cos_t = F.cosine_similarity(t_ij_s[dir_mask], t_ij_t[dir_mask], dim=-1, eps=1e-6)
        loss_trans_dir = (1.0 - cos_t).mean()
    else:
        loss_trans_dir = loss_trans_vec.new_zeros(())
    loss_trans = loss_trans_vec + 0.5 * loss_trans_dir

    # 3. Scale-consistent depth + spatial gradient loss across all 8 views
    if valid.any():
        log_ds = ds.clamp(min=1e-4).log()
        log_dt = dt.clamp(min=1e-4).log()
        l_log = (log_ds[valid] - log_dt[valid]).abs().mean()
        l_rel = ((ds[valid] - dt[valid]).abs() / dt[valid].clamp(min=1e-3)).clamp(max=5.0).mean()
        gx_s, gx_t = log_ds[..., :, 1:] - log_ds[..., :, :-1], log_dt[..., :, 1:] - log_dt[..., :, :-1]
        gy_s, gy_t = log_ds[..., 1:, :] - log_ds[..., :-1, :], log_dt[..., 1:, :] - log_dt[..., :-1, :]
        vx = valid[..., :, 1:] & valid[..., :, :-1]
        vy = valid[..., 1:, :] & valid[..., :-1, :]
        l_grad = (
            ((gx_s[vx] - gx_t[vx]).abs().mean() if vx.any() else ds.new_zeros(()))
            + ((gy_s[vy] - gy_t[vy]).abs().mean() if vy.any() else ds.new_zeros(()))
        )
        loss_depth = l_log + l_rel + 0.5 * l_grad
    else:
        loss_depth = loss_penc.new_zeros(())

    # 4. Multi-tap special token feature match (only valid when teacher and student share frame-0 origin!)
    loss_feat = loss_penc.new_zeros(())
    if same_origin:
        for fs_i, ft_i in zip(taps_special_s, taps_special_t, strict=True):
            fs = fs_i.float()
            ft = ft_i.float().detach()
            loss_feat = loss_feat + F.smooth_l1_loss(fs, ft, beta=0.05) + 0.5 * (1.0 - F.cosine_similarity(fs, ft, dim=-1).mean())
        loss_feat = loss_feat / max(1, len(taps_special_s))

    total = 1.5 * loss_penc + 18.0 * loss_rot + 12.0 * loss_trans + 2.0 * loss_depth + 0.30 * loss_feat
    stats = {
        "total": float(total.item()),
        "penc": float(loss_penc.item()),
        "rot": float(loss_rot.item()),
        "trans": float(loss_trans.item()),
        "depth": float(loss_depth.item()),
        "feat": float(loss_feat.item()),
    }
    return total, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Teacher-matching distillation + FP8/NVFP4 QAT for LoopMap W=8 L=1")
    parser.add_argument("--out-checkpoint", type=Path, required=True)
    parser.add_argument("--log-json", type=Path, required=True)
    parser.add_argument("--resume-checkpoint", type=Path, default=None)
    parser.add_argument("--keep-blocks", type=int, nargs="+", default=None)
    parser.add_argument("--register-blocks", type=int, nargs="+", default=[2, 6, 9, 14, 20])
    parser.add_argument("--cached-layers", type=int, nargs="+", default=[4, 11, 17, 23])
    parser.add_argument("--student-sizes", type=int, nargs="+", default=[384])
    parser.add_argument("--teacher-size", type=int, default=512)
    parser.add_argument("--teacher-loops", type=int, default=4)
    parser.add_argument("--teacher-window-size", type=int, default=8)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--window-offsets", type=int, nargs="+", default=None)
    parser.add_argument("--w8-teacher-prob", type=float, default=0.0)
    parser.add_argument("--anchor-window-prob", type=float, default=0.0)
    parser.add_argument("--qat", choices=["none", "fp8", "nvfp4"], default="fp8")
    parser.add_argument("--encoder-qat", choices=["none", "fp8", "nvfp4"], default="fp8")
    parser.add_argument("--qat-fp8-attn", action="store_true")
    parser.add_argument("--fp8-head-blocks", type=int, default=0)
    parser.add_argument("--fp8-tail-blocks", type=int, default=4)
    parser.add_argument("--nvfp4-mlp-only", action="store_true")
    parser.add_argument("--unfreeze-enc-blocks", type=int, default=8)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.2e-5)
    parser.add_argument("--enc-lr-scale", type=float, default=0.25)
    parser.add_argument("--warmup-steps", type=int, default=30)
    parser.add_argument("--max-minutes", type=float, default=22.0)
    parser.add_argument("--n-arkit", type=int, default=24)
    parser.add_argument("--n-euroc", type=int, default=8)
    parser.add_argument("--n-hilti", type=int, default=10)
    parser.add_argument("--n-tumvi", type=int, default=8)
    parser.add_argument("--frames-per-clip", type=int, default=128)
    parser.add_argument("--ema-decay", type=float, default=0.985)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    eval_m = load_manifest(EVAL_DIR / "eval_manifest.json")
    catalog_url: str = eval_m["catalog_url"]
    specs = build_disjoint_train_specs(
        catalog_url,
        n_arkit=args.n_arkit,
        n_euroc=args.n_euroc,
        n_hilti=args.n_hilti,
        n_tumvi=args.n_tumvi,
        frames_per_clip=args.frames_per_clip,
    )
    print(f"Loading {len(specs)} strictly disjoint training clips from {catalog_url}...")
    clips_by_domain: dict[str, list[tuple[str, list[np.ndarray]]]] = {}
    t_load = time.perf_counter()
    for spec in specs:
        try:
            clip = load_clip(spec, catalog_url=catalog_url, load_gt=False)
            if len(clip.rgb_frames) >= args.window_size + 4:
                clips_by_domain.setdefault(spec["domain"], []).append((spec["segment_id"], clip.rgb_frames))
        except Exception as exc:
            print(f"  Skipping {spec['segment_id']}: {exc}")
    domain_counts = {k: len(v) for k, v in clips_by_domain.items()}
    print(f"Loaded clips in {time.perf_counter() - t_load:.1f}s: {domain_counts}")
    assert clips_by_domain, "No training clips loaded!"

    from loopmap import LoopMapper
    from loopmap.models.loopmap import LoopMap
    from monopriors.models.multiview.multiview_predictor import LOOPMAP_CHECKPOINT_REVISION, LOOPMAP_REPO_ID

    print("Loading frozen Teacher (official LoopMap BF16/FP32)...")
    teacher_mapper = LoopMapper.from_pretrained(
        LOOPMAP_REPO_ID,
        revision=LOOPMAP_CHECKPOINT_REVISION,
        local_files_only=True,
        device=device,
        accelerate="off",
        memory_efficient="off",
    )
    teacher = teacher_mapper.model.to(device=device).eval().requires_grad_(False)
    teacher.image_encoder.to(dtype=torch.bfloat16)
    teacher.aggregator.to(dtype=torch.bfloat16)
    teacher.token_fusion.to(dtype=torch.float32)
    teacher.camera_head.to(dtype=torch.float32)
    teacher.dense_head.to(dtype=torch.float32)

    print("Loading Student...")
    student_depth = len(args.keep_blocks) if args.keep_blocks is not None else 24
    student_model_cfg = {
        "depth": student_depth,
        "register_attention_block_indices": tuple(args.register_blocks),
        "cached_layer_indices": tuple(args.cached_layers),
    }
    if args.resume_checkpoint is not None:
        student = LoopMap.from_checkpoint(args.resume_checkpoint, model_config=student_model_cfg, device=device)
        print(f"  Resumed student (depth={student_depth}) from {args.resume_checkpoint}")
    elif args.keep_blocks is not None:
        full_sd = {k: v.detach().cpu() for k, v in teacher.state_dict().items()}
        student = LoopMap(**student_model_cfg)
        new_sd: dict[str, Tensor] = {}
        for k, v in full_sd.items():
            if k.startswith("aggregator.frame_blocks.") or k.startswith("aggregator.inter_frame_blocks."):
                continue
            new_sd[k] = v
        for new_i, old_i in enumerate(args.keep_blocks):
            for kind in ("frame_blocks", "inter_frame_blocks"):
                old_p = f"aggregator.{kind}.{old_i}."
                new_p = f"aggregator.{kind}.{new_i}."
                for k, v in full_sd.items():
                    if k.startswith(old_p):
                        new_sd[new_p + k[len(old_p) :]] = v
        student.load_state_dict(new_sd, strict=True)
        student = student.to(device)
        print(f"  Initialized pruned student depth={student_depth} from blocks {args.keep_blocks} (reg={args.register_blocks}, cached={args.cached_layers})")
    else:
        student_mapper = LoopMapper.from_pretrained(
            LOOPMAP_REPO_ID,
            revision=LOOPMAP_CHECKPOINT_REVISION,
            local_files_only=True,
            device=device,
            accelerate="off",
            memory_efficient="off",
        )
        student = student_mapper.model

    # Freeze early image_encoder blocks in BF16; optionally unfreeze last N blocks in FP32
    student.image_encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    enc_trainable: list[nn.Parameter] = []
    if args.unfreeze_enc_blocks > 0:
        enc_blocks = student.image_encoder.patch_embed.blocks  # type: ignore[union-attr]
        n_total = len(enc_blocks)
        for b in enc_blocks[max(0, n_total - args.unfreeze_enc_blocks) :]:
            b.to(device=device, dtype=torch.float32).train().requires_grad_(True)
            enc_trainable.extend(p for p in b.parameters() if p.requires_grad)
        norm_mod = getattr(student.image_encoder.patch_embed, "norm", None)
        if norm_mod is not None:
            norm_mod.to(device=device, dtype=torch.float32).train().requires_grad_(True)
            enc_trainable.extend(p for p in norm_mod.parameters() if p.requires_grad)

    for part in (student.aggregator, student.camera_head, student.dense_head):
        part.to(device=device, dtype=torch.float32).train().requires_grad_(True)
    student.token_fusion.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    student.camera_token.data = student.camera_token.data.to(device=device, dtype=torch.float32)
    student.register_token.data = student.register_token.data.to(device=device, dtype=torch.float32)
    student.camera_token.requires_grad_(True)
    student.register_token.requires_grad_(True)

    n_lin, n_attn = wrap_model_qat(
        student,
        args.qat,
        args.encoder_qat,
        args.fp8_head_blocks,
        args.fp8_tail_blocks,
        args.nvfp4_mlp_only,
        args.qat_fp8_attn,
    )
    enc_ids = {id(p) for p in enc_trainable}
    main_trainable = [p for p in student.parameters() if p.requires_grad and id(p) not in enc_ids]
    all_trainable = main_trainable + enc_trainable
    print(
        f"Trainable params: main={sum(p.numel() for p in main_trainable) / 1e6:.1f}M, "
        f"enc={sum(p.numel() for p in enc_trainable) / 1e6:.1f}M | "
        f"QAT wrapped: {n_lin} linears, {n_attn} attentions (agg={args.qat}, enc={args.encoder_qat}, fp8_attn={args.qat_fp8_attn})"
    )

    param_groups: list[dict[str, Any]] = [{"params": main_trainable, "lr": args.lr}]
    if enc_trainable:
        param_groups.append({"params": enc_trainable, "lr": args.lr * args.enc_lr_scale})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4, betas=(0.9, 0.98))

    def lr_scale(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / max(1, args.warmup_steps)
        progress = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    # CPU EMA shadow dict for all trainable parameters (eliminates single-step noise & spikes!)
    ema_shadow: dict[str, Tensor] = {
        k: v.detach().to(device="cpu", dtype=torch.float32).clone()
        for k, v in student.named_parameters()
        if v.requires_grad
    }

    domains = list(clips_by_domain.keys())
    # Balanced sampling: 35% arkitscenes, 30% hilti2026, 20% euroc, 15% tum-vi
    w_map = {"arkitscenes": 0.35, "hilti2026": 0.30, "euroc": 0.20, "tum-vi": 0.15}
    domain_weights = [w_map.get(d, 0.20) for d in domains]
    strides_pool = [1, 2, 3, 4, 5, 6, 8]

    history: list[dict[str, Any]] = []
    t_train = time.perf_counter()
    deadline = t_train + args.max_minutes * 60.0
    optimizer.zero_grad(set_to_none=True)

    completed_steps = 0
    skipped_batches = 0
    for opt_step in range(1, args.steps + 1):
        if time.perf_counter() >= deadline:
            print(f"Reached time budget ({args.max_minutes} min) at step {opt_step - 1}; saving checkpoint.")
            break

        step_stats: dict[str, float] = {}
        valid_micro = 0
        for _ in range(args.grad_accum):
            dom = random.choices(domains, weights=domain_weights, k=1)[0]
            _seg_id, frames = random.choice(clips_by_domain[dom])
            sel_t_idx: list[int] | None = None
            if args.window_offsets is not None:
                # e.g. --window-offsets -6 -4 -2 -1 0 -> teacher runs 7 contiguous frames [0..6], student takes (0,2,4,5,6)
                span_offs = -args.window_offsets[0]
                t_win_sz = span_offs + 1
                sel_t_idx = [o + span_offs for o in args.window_offsets]
                max_stride = max(1, (len(frames) - 1) // span_offs)
                valid_strides = [s for s in strides_pool if s <= max_stride]
                stride = random.choice(valid_strides) if valid_strides else 1
                span = stride * span_offs
                start = random.randint(0, len(frames) - 1 - span)
                win_t = [frames[start + i * stride] for i in range(t_win_sz)]
                if random.random() < 0.5:
                    win_t = list(reversed(win_t))
                win_s = [win_t[i] for i in sel_t_idx]
            else:
                if args.w8_teacher_prob > 0.0 and random.random() < args.w8_teacher_prob:
                    t_win_sz = max(8, args.window_size)
                else:
                    t_win_sz = max(args.teacher_window_size, args.window_size)
                if args.anchor_window_prob > 0.0 and args.window_size == 6 and t_win_sz == 6 and random.random() < args.anchor_window_prob:
                    rel_offs = (0, 2, 4, 5, 6, 7)
                    max_stride = max(1, (len(frames) - 1) // rel_offs[-1])
                    valid_strides = [s for s in (1, 2, 3, 4, 5, 6) if s <= max_stride]
                    stride = random.choice(valid_strides) if valid_strides else 1
                    span = stride * rel_offs[-1]
                    start = random.randint(0, len(frames) - 1 - span)
                    win_t = [frames[start + o * stride] for o in rel_offs]
                else:
                    max_stride = max(1, (len(frames) - 1) // (t_win_sz - 1))
                    valid_strides = [s for s in strides_pool if s <= max_stride]
                    stride = random.choice(valid_strides) if valid_strides else 1
                    span = stride * (t_win_sz - 1)
                    start = random.randint(0, len(frames) - 1 - span)
                    win_t = [frames[start + i * stride] for i in range(t_win_sz)]
                if random.random() < 0.5:
                    win_t = list(reversed(win_t))
                win_s = win_t[-args.window_size :]
            student_size = random.choice(args.student_sizes)

            # Teacher forward (no grad, 4 loops @ 512 on full teacher window)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                img_t = preprocess_window_gpu(win_t, args.teacher_size, device)
                replay_t = teacher.initialize_latent_state(img_t)
                latent_t: Tensor | None = None
                layers_t: list[Tensor | None] = []
                start_idx_t = teacher.patch_token_start
                for _ in range(args.teacher_loops):
                    layers_t, start_idx_t, latent_t = teacher.refine_latent_once(img_t, replay_t, latent_t, retained_outputs="dense")
                pose_enc_t, depth_t = teacher.decode_refinement(img_t, layers_t, start_idx_t)
                if sel_t_idx is not None:
                    pose_enc_t = pose_enc_t[:, sel_t_idx]
                    depth_t = depth_t[:, sel_t_idx]
                    taps_special_t = [
                        layers_t[idx][:, sel_t_idx, :start_idx_t].detach()  # type: ignore[index]
                        for idx in teacher.aggregator.cached_layer_indices
                    ]
                else:
                    pose_enc_t = pose_enc_t[:, -args.window_size :]
                    depth_t = depth_t[:, -args.window_size :]
                    taps_special_t = [
                        layers_t[idx][:, -args.window_size :, :start_idx_t].detach()  # type: ignore[index]
                        for idx in teacher.aggregator.cached_layer_indices
                    ]
                del layers_t, latent_t, replay_t, img_t

            # Student forward (W=window_size, L=1 @ student_size)
            img_s = preprocess_window_gpu(win_s, student_size, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                if enc_trainable:
                    patches_s = student.image_encoder(img_s)
                else:
                    with torch.no_grad():
                        patches_s = student.image_encoder(img_s).detach()
                special_s = student.special_tokens(1, args.window_size).to(patches_s)
                tokens_s = torch.cat([special_s, patches_s], dim=1).unsqueeze(0)
                grid_hw = (img_s.shape[-2] // student.patch_size, img_s.shape[-1] // student.patch_size)
                layers_s = aggregator_forward_checkpointed(student.aggregator, tokens_s, grid_hw)
                pose_enc_s, depth_s = student.decode_refinement(img_s, layers_s, student.patch_token_start)
                taps_special_s = [
                    layers_s[idx][:, :, : student.patch_token_start]  # type: ignore[index]
                    for idx in student.aggregator.cached_layer_indices
                ]

            loss, st = compute_distillation_loss(
                pose_enc_s,
                depth_s,
                taps_special_s,
                pose_enc_t,
                depth_t,
                taps_special_t,
                same_origin=(sel_t_idx is not None or t_win_sz == args.window_size),
            )
            if not math.isfinite(st["total"]) or st["total"] > 6.0:
                skipped_batches += 1
                continue
            (loss / args.grad_accum).backward()
            valid_micro += 1
            for k, v in st.items():
                step_stats[k] = step_stats.get(k, 0.0) + v

        if valid_micro == 0:
            optimizer.zero_grad(set_to_none=True)
            continue
        for k in step_stats:
            step_stats[k] /= valid_micro
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, 1.0).item())
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        completed_steps = opt_step

        if args.ema_decay > 0.0:
            d_eff = min(args.ema_decay, (1.0 + opt_step) / (10.0 + opt_step))
            with torch.no_grad():
                for name, param in student.named_parameters():
                    if name in ema_shadow:
                        ema_shadow[name].mul_(d_eff).add_(param.detach().to(device="cpu", dtype=torch.float32), alpha=1.0 - d_eff)

        if opt_step == 1 or opt_step % 10 == 0 or opt_step == args.steps:
            elapsed = time.perf_counter() - t_train
            lr_now = scheduler.get_last_lr()[0]
            rec = {"step": opt_step, "elapsed_s": round(elapsed, 1), "lr": lr_now, "grad_norm": round(grad_norm, 3), "skipped": skipped_batches, **step_stats}
            history.append(rec)
            print(
                f"[step {opt_step:4d}/{args.steps}] t={elapsed:5.1f}s lr={lr_now:.2e} gnorm={grad_norm:.2f} skip={skipped_batches} | "
                f"tot={step_stats['total']:.4f} rot={step_stats['rot']:.4f} trans={step_stats['trans']:.4f} "
                f"depth={step_stats['depth']:.4f} penc={step_stats['penc']:.4f} feat={step_stats['feat']:.4f}",
                flush=True,
            )

    if args.ema_decay > 0.0 and completed_steps > 0:
        with torch.no_grad():
            for name, param in student.named_parameters():
                if name in ema_shadow:
                    param.data.copy_(ema_shadow[name].to(device=param.device, dtype=param.dtype))
        print(f"Applied EMA shadow weights (decay={args.ema_decay}, steps={completed_steps}).")

    args.out_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    clean_sd = unwrap_qat_state_dict(student)
    save_file(clean_sd, str(args.out_checkpoint))
    args.log_json.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "out_checkpoint": str(args.out_checkpoint),
        "completed_steps": completed_steps,
        "elapsed_s": time.perf_counter() - t_train,
        "peak_vram_gib": float(torch.cuda.max_memory_allocated() / (1024**3)),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "training_segments": {d: [seg for seg, _ in lst] for d, lst in clips_by_domain.items()},
        "history": history,
    }
    args.log_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {args.out_checkpoint} ({len(clean_sd)} tensors) and log {args.log_json}.")


if __name__ == "__main__":
    main()
