"""ZipDepth-backbone stereo architectures built for Booster K1 Hexagon HTP v73.

Reuses ``ZipDepthEncoder`` and ``QARepBlock`` from ``monopriors.third_party.zipdepth.architecture`` and
``CorrelationVolume4D`` / ``ContextUpsample3x3Conv`` from ``k1_stereo.htp_ops``. The stereo encoder matches
ZipDepth-base identically so pre-trained weights from ``pablovela5620/zipdepth`` load strictly with zero
missing or unexpected keys.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import torch
from jaxtyping import Float32
from k1_stereo.htp_ops import ContextUpsample3x3Conv, CorrelationVolume4D
from monopriors.models.relative_depth.zipdepth import download_zipdepth_checkpoint
from monopriors.models.zipdepth_checkpoint import load_zipdepth_state_dict
from monopriors.third_party.zipdepth.architecture import (
    MODEL_CONFIGS,
    ModelConfig,
    QARepBlock,
    ZipDepthEncoder,
)
from torch import Tensor, nn
from torch.nn import functional as F

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
"""Channel means matching ZipDepth and K1 ``--input-norm imagenet`` LUT."""
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
"""Channel standard deviations matching ZipDepth and K1 ``--input-norm imagenet`` LUT."""


@dataclass(frozen=True, slots=True)
class EncoderLoadReport:
    """Strict pre-trained weight load verification logged before training begins."""

    checkpoint: Path
    """Pre-trained ZipDepth checkpoint loaded."""
    loaded_tensors: tuple[str, ...]
    """Model parameter/buffer names populated from the pre-trained ZipDepth encoder."""
    new_tensors: tuple[str, ...]
    """Newly initialized stereo cost-volume, aggregation, and head tensors."""
    loaded_params: int
    """Total scalar elements loaded from the pre-trained ZipDepth encoder."""
    new_params: int
    """Total scalar elements newly initialized outside the encoder."""
    missing_encoder_keys: tuple[str, ...]
    """Expected encoder keys absent from the checkpoint (must be empty)."""
    unexpected_encoder_keys: tuple[str, ...]
    """Unexpected checkpoint encoder keys ignored (must be empty)."""

    def format_summary(self) -> str:
        """One-paragraph human-readable load verification summary."""
        total: int = self.loaded_params + self.new_params
        pct: float = 100.0 * self.loaded_params / max(total, 1)
        return (
            f"Pretrained ZipDepth encoder load report ({self.checkpoint.name}): "
            f"loaded={len(self.loaded_tensors)} tensors ({self.loaded_params:,} params, {pct:.1f}%), "
            f"new={len(self.new_tensors)} tensors ({self.new_params:,} params), "
            f"missing_encoder={len(self.missing_encoder_keys)}, unexpected_encoder={len(self.unexpected_encoder_keys)}"
        )


def _count_tensors(state: dict[str, Tensor], names: tuple[str, ...]) -> int:
    return sum(int(state[name].numel()) for name in names)


class _FusableConv1x1BN(nn.Module):
    """Signed linear 1x1 Conv+BN stereo feature projection that folds into a single Conv2d on export."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv: nn.Conv2d = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn: nn.BatchNorm2d = nn.BatchNorm2d(channels)
        self.fused: nn.Conv2d | None = None

    def fuse(self) -> None:
        if self.fused is not None:
            return
        w: Tensor = self.conv.weight.detach()
        assert self.bn.running_mean is not None and self.bn.running_var is not None
        scale: Tensor = self.bn.weight.detach() / torch.sqrt(self.bn.running_var.detach() + self.bn.eps)
        w_fused: Tensor = w * scale.view(-1, 1, 1, 1)
        b_fused: Tensor = self.bn.bias.detach() - self.bn.running_mean.detach() * scale
        fused: nn.Conv2d = nn.Conv2d(self.conv.in_channels, self.conv.out_channels, kernel_size=1, bias=True).to(w.device, w.dtype)
        fused.weight.data.copy_(w_fused)
        assert fused.bias is not None
        fused.bias.data.copy_(b_fused)
        self.fused = fused
        del self.conv
        del self.bn

    def forward(self, x: Float32[Tensor, "b c h w"]) -> Float32[Tensor, "b c h w"]:
        if self.fused is not None:
            return self.fused(x)
        return self.bn(self.conv(x))


class ZipDepthStereo(nn.Module):
    """Per-frame NPU-friendly stereo matcher with a shared pre-trained ZipDepth-base encoder.

    Inputs are ImageNet-normalized ``left_norm, right_norm`` of shape ``(B, 3, H, W)`` with ``H`` and ``W``
    divisible by 32 (544x448 on K1). Output is full-resolution pixel disparity in ``[0, max_disp]`` via
    ``Mul + ReduceSum`` soft-argmin, 3x3 convex context upsampling, and optional H/2 residual refinement
    (zero InstanceNorm, zero Unfold, zero 3D conv).
    """

    max_disp: int = 128

    def __init__(
        self,
        *,
        variant: str = "base",
        global_mode: str = "balanced",
        max_disp: int = 128,
        use_stereo_proj: bool = True,
        use_disp_refine: bool = True,
    ) -> None:
        super().__init__()
        if max_disp <= 0 or max_disp % 16 != 0:
            raise ValueError(f"max_disp must be a positive multiple of 16, got {max_disp}")
        if variant not in MODEL_CONFIGS:
            raise ValueError(f"Unknown ZipDepth variant {variant!r}; expected one of {sorted(MODEL_CONFIGS)}")
        self.variant: str = variant
        self.global_mode: str = global_mode
        self.max_disp: int = max_disp
        self.use_stereo_proj: bool = use_stereo_proj
        self.use_disp_refine: bool = use_disp_refine
        cfg: ModelConfig = MODEL_CONFIGS[variant]
        c1, c2, c3, c4 = cfg["dims"]
        c_half: int = c1 // 2

        # Exact ZipDepthEncoder module so pre-trained ZipDepth weights load strictly.
        self.encoder: ZipDepthEncoder = ZipDepthEncoder(
            in_ch=3,
            dims=cfg["dims"],
            depths=cfg["depths"],
            num_heads=cfg["heads"],
            use_global=cfg["use_global"] and global_mode != "none",
            global_mode=global_mode,
        )

        d4_bins: int = max_disp // 4
        d8_bins: int = max_disp // 8
        d16_bins: int = max_disp // 16

        # Signed 1x1 Conv+BN projections turning non-negative ReLU encoder features into discriminative stereo descriptors.
        self.stereo_proj4: _FusableConv1x1BN | None = _FusableConv1x1BN(c1) if use_stereo_proj else None
        self.stereo_proj8: _FusableConv1x1BN | None = _FusableConv1x1BN(c2) if use_stereo_proj else None
        self.stereo_proj16: _FusableConv1x1BN | None = _FusableConv1x1BN(c3) if use_stereo_proj else None

        # Multi-scale 4D correlation volumes (pure HTP-friendly ops from k1_stereo.htp_ops).
        self.corr4: CorrelationVolume4D = CorrelationVolume4D(c1, d4_bins)
        self.corr8: CorrelationVolume4D = CorrelationVolume4D(c2, d8_bins)
        self.corr16: CorrelationVolume4D = CorrelationVolume4D(c3, d16_bins)

        # Pure-2D QARepBlock U-Net cost aggregator with pre-trained left-view monocular context.
        self.agg4_in: nn.Sequential = nn.Sequential(QARepBlock(d4_bins + c1, 64), QARepBlock(64, 64))
        self.agg8_down: QARepBlock = QARepBlock(64, 64, stride=2)
        self.agg8_mid: nn.Sequential = nn.Sequential(QARepBlock(64 + d8_bins + c2, 96), QARepBlock(96, 96))
        self.agg16_down: QARepBlock = QARepBlock(96, 96, stride=2)
        self.agg16_mid: nn.Sequential = nn.Sequential(QARepBlock(96 + d16_bins + c3, 128), QARepBlock(128, 128))
        self.agg32_down: QARepBlock = QARepBlock(128, 128, stride=2)
        self.agg32_bot: QARepBlock = QARepBlock(128 + c4, 160)

        self.dec16: nn.Sequential = nn.Sequential(QARepBlock(160 + 128, 128), QARepBlock(128, 128))
        self.dec8: nn.Sequential = nn.Sequential(QARepBlock(128 + 96, 96), QARepBlock(96, 96))
        self.dec4: nn.Sequential = nn.Sequential(QARepBlock(96 + 64, 64), QARepBlock(64, 64))

        # Soft-argmin via Mul + ReduceSum (avoids int8 Conv1x1 quantization drift on HTP v73).
        self.cost_head: nn.Conv2d = nn.Conv2d(64, d4_bins, 1)
        self.disp_bins: Float32[Tensor, "1 d4 1 1"]
        self.register_buffer("disp_bins", (torch.arange(d4_bins, dtype=torch.float32) * 4.0).view(1, d4_bins, 1, 1))

        # High-res 3x3 convex context upsampling (zero Unfold) + optional H/2 sub-4px residual refinement.
        self.up_half: QARepBlock = QARepBlock(64 + c_half, 32)
        self.up_mask: nn.Sequential = nn.Sequential(QARepBlock(32, 24), nn.Conv2d(24, 9, 1))
        self.context: ContextUpsample3x3Conv = ContextUpsample3x3Conv()
        self.disp_refine: nn.Sequential | None = (
            nn.Sequential(QARepBlock(32, 16), nn.Conv2d(16, 1, 1), nn.Hardtanh(-4.0, 4.0)) if use_disp_refine else None
        )
        if self.disp_refine is not None:
            conv_ref: nn.Conv2d = self.disp_refine[1]  # type: ignore[assignment]
            nn.init.zeros_(conv_ref.weight)
            assert conv_ref.bias is not None
            nn.init.zeros_(conv_ref.bias)

    def load_pretrained_encoder(self, checkpoint: Path | None = None, *, npu: bool = True) -> EncoderLoadReport:
        """Strictly load pre-trained ZipDepth encoder weights and return a full verification report."""
        ckpt_path: Path = checkpoint if checkpoint is not None else download_zipdepth_checkpoint(npu=npu)
        raw_state: dict[str, Tensor] = load_zipdepth_state_dict(ckpt_path)
        encoder_state: dict[str, Tensor] = {
            key.removeprefix("encoder."): value for key, value in raw_state.items() if key.startswith("encoder.")
        }
        if not encoder_state:
            raise ValueError(f"{ckpt_path}: checkpoint contains no 'encoder.*' tensors")

        incompatible = self.encoder.load_state_dict(encoder_state, strict=False)
        missing: tuple[str, ...] = tuple(sorted(incompatible.missing_keys))
        unexpected: tuple[str, ...] = tuple(sorted(incompatible.unexpected_keys))
        if missing or unexpected:
            raise RuntimeError(
                f"{ckpt_path}: strict ZipDepth encoder load failed: missing={missing[:5]} ({len(missing)}), "
                f"unexpected={unexpected[:5]} ({len(unexpected)})"
            )

        full_state: dict[str, Tensor] = self.state_dict()
        loaded_keys: tuple[str, ...] = tuple(sorted(f"encoder.{k}" for k in encoder_state))
        loaded_set: set[str] = set(loaded_keys)
        new_keys: tuple[str, ...] = tuple(sorted(k for k in full_state if k not in loaded_set))
        return EncoderLoadReport(
            checkpoint=ckpt_path,
            loaded_tensors=loaded_keys,
            new_tensors=new_keys,
            loaded_params=_count_tensors(full_state, loaded_keys),
            new_params=_count_tensors(full_state, new_keys),
            missing_encoder_keys=missing,
            unexpected_encoder_keys=unexpected,
        )

    def fuse_for_inference(self) -> Self:
        """Permanently collapse all QARepBlock and 1x1 Conv+BN branches into single Conv2d layers."""
        self.eval()
        for module in list(self.modules()):
            if isinstance(module, (QARepBlock, _FusableConv1x1BN)):
                module.fuse()
        return self

    def encode_stereo(
        self, left_norm: Float32[Tensor, "b 3 h w"], right_norm: Float32[Tensor, "b 3 h w"]
    ) -> tuple[
        Float32[Tensor, "b c_half h2 w2"],
        Float32[Tensor, "b c1 h4 w4"],
        Float32[Tensor, "b c2 h8 w8"],
        Float32[Tensor, "b c3 h16 w16"],
        Float32[Tensor, "b c4 h32 w32"],
        Float32[Tensor, "b c1 h4 w4"],
        Float32[Tensor, "b c2 h8 w8"],
        Float32[Tensor, "b c3 h16 w16"],
    ]:
        """Run shared pre-trained ZipDepthEncoder on left (full pyramid) and right (stages 1-3)."""
        l_half, l_pyr = self.encoder(left_norm)
        l1, l2, l3, l4 = l_pyr[0], l_pyr[1], l_pyr[2], l_pyr[3]

        # Right view reuses exact same encoder weights up to stage 3 (skips stage4/spp/cross_scale).
        r_half: Float32[Tensor, "b c_half h2 w2"] = self.encoder.stem_half(right_norm)
        r_quarter: Float32[Tensor, "b c1 h4 w4"] = self.encoder.stem_quarter(r_half)
        r1: Float32[Tensor, "b c1 h4 w4"] = self.encoder.stage1(r_quarter)
        r2: Float32[Tensor, "b c2 h8 w8"] = self.encoder.stage2(self.encoder.down2(r1))
        r3: Float32[Tensor, "b c3 h16 w16"] = self.encoder.stage3(self.encoder.down3(r2))
        return l_half, l1, l2, l3, l4, r1, r2, r3

    def aggregate_features(
        self, left_norm: Float32[Tensor, "b 3 h w"], right_norm: Float32[Tensor, "b 3 h w"]
    ) -> tuple[Float32[Tensor, "b c_half h2 w2"], Float32[Tensor, "b 64 h4 w4"]]:
        """Compute half-res left stem and quarter-res aggregated stereo features."""
        if not torch.jit.is_tracing() and (left_norm.shape != right_norm.shape or left_norm.shape[-1] % 32 or left_norm.shape[-2] % 32):
            raise ValueError(f"Expected matching stereo tensors with H, W divisible by 32, got {left_norm.shape} vs {right_norm.shape}")

        l_half, l1, l2, l3, l4, r1, r2, r3 = self.encode_stereo(left_norm, right_norm)
        p_l1, p_r1 = (self.stereo_proj4(l1), self.stereo_proj4(r1)) if self.stereo_proj4 is not None else (l1, r1)
        p_l2, p_r2 = (self.stereo_proj8(l2), self.stereo_proj8(r2)) if self.stereo_proj8 is not None else (l2, r2)
        p_l3, p_r3 = (self.stereo_proj16(l3), self.stereo_proj16(r3)) if self.stereo_proj16 is not None else (l3, r3)
        c4_vol: Float32[Tensor, "b d4 h4 w4"] = self.corr4(p_l1, p_r1)
        c8_vol: Float32[Tensor, "b d8 h8 w8"] = self.corr8(p_l2, p_r2)
        c16_vol: Float32[Tensor, "b d16 h16 w16"] = self.corr16(p_l3, p_r3)

        f4: Float32[Tensor, "b 64 h4 w4"] = self.agg4_in(torch.cat((c4_vol, l1), dim=1))
        f8: Float32[Tensor, "b 96 h8 w8"] = self.agg8_mid(torch.cat((self.agg8_down(f4), c8_vol, l2), dim=1))
        f16: Float32[Tensor, "b 128 h16 w16"] = self.agg16_mid(torch.cat((self.agg16_down(f8), c16_vol, l3), dim=1))
        f32: Float32[Tensor, "b 160 h32 w32"] = self.agg32_bot(torch.cat((self.agg32_down(f16), l4), dim=1))

        d16: Float32[Tensor, "b 128 h16 w16"] = self.dec16(
            torch.cat((F.interpolate(f32, scale_factor=2.0, mode="bilinear", align_corners=False), f16), dim=1)
        )
        d8: Float32[Tensor, "b 96 h8 w8"] = self.dec8(
            torch.cat((F.interpolate(d16, scale_factor=2.0, mode="bilinear", align_corners=False), f8), dim=1)
        )
        d4: Float32[Tensor, "b 64 h4 w4"] = self.dec4(
            torch.cat((F.interpolate(d8, scale_factor=2.0, mode="bilinear", align_corners=False), f4), dim=1)
        )
        return l_half, d4

    def decode_disparity(
        self, l_half: Float32[Tensor, "b c_half h2 w2"], d4: Float32[Tensor, "b 64 h4 w4"]
    ) -> tuple[Float32[Tensor, "b 1 h w"], Float32[Tensor, "b 1 h4 w4"]]:
        """Regress quarter-res disparity via Mul+ReduceSum and context-upsample to full resolution."""
        prob: Float32[Tensor, "b d4 h4 w4"] = F.softmax(self.cost_head(d4), dim=1)
        disp4: Float32[Tensor, "b 1 h4 w4"] = (prob * self.disp_bins).sum(dim=1, keepdim=True)
        u2: Float32[Tensor, "b 32 h2 w2"] = self.up_half(
            torch.cat((F.interpolate(d4, scale_factor=2.0, mode="bilinear", align_corners=False), l_half), dim=1)
        )
        weights: Float32[Tensor, "b 9 h w"] = F.softmax(
            F.interpolate(self.up_mask(u2), scale_factor=2.0, mode="bilinear", align_corners=False), dim=1
        )
        patches: Float32[Tensor, "b 9 h w"] = F.interpolate(self.context(disp4), scale_factor=4.0, mode="nearest")
        disp_coarse: Float32[Tensor, "b 1 h w"] = (patches * weights).sum(dim=1, keepdim=True)
        if self.disp_refine is not None:
            delta_full: Float32[Tensor, "b 1 h w"] = F.interpolate(self.disp_refine(u2), scale_factor=2.0, mode="bilinear", align_corners=False)
            disp_full: Float32[Tensor, "b 1 h w"] = torch.clamp(disp_coarse + delta_full, 0.0, float(self.max_disp))
        else:
            disp_full = disp_coarse
        return disp_full, disp4

    def forward_with_aux(
        self, left_norm: Float32[Tensor, "b 3 h w"], right_norm: Float32[Tensor, "b 3 h w"]
    ) -> tuple[Float32[Tensor, "b 1 h w"], Float32[Tensor, "b 1 h4 w4"]]:
        """Training forward pass returning full-res disparity and quarter-res auxiliary disparity."""
        l_half, d4 = self.aggregate_features(left_norm, right_norm)
        return self.decode_disparity(l_half, d4)

    def forward(self, left_norm: Float32[Tensor, "b 3 h w"], right_norm: Float32[Tensor, "b 3 h w"]) -> Float32[Tensor, "b 1 h w"]:
        """Inference/export forward pass returning full-resolution pixel disparity."""
        disp_full, _ = self.forward_with_aux(left_norm, right_norm)
        return disp_full


class TemporalGatedFusion(nn.Module):
    """HTP-friendly identity-initialized gated recurrent Conv2d temporal stabilizer on quarter-res features."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.gate: nn.Conv2d = nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1)
        self.candidate: QARepBlock = QARepBlock(channels * 2, channels)
        self.residual_out: nn.Conv2d = nn.Conv2d(channels, channels, kernel_size=1)
        # Initialize gate bias negative (prev_weight ~ 0.12) and residual_out to zero so single-frame
        # accuracy starts identically equal to the trained per-frame model (zero degradation at step 0).
        assert self.gate.bias is not None and self.residual_out.bias is not None
        nn.init.constant_(self.gate.bias, -2.0)
        nn.init.zeros_(self.residual_out.weight)
        nn.init.zeros_(self.residual_out.bias)

    def forward(
        self, current: Float32[Tensor, "b c h4 w4"], prev_state: Float32[Tensor, "b c h4 w4"]
    ) -> Float32[Tensor, "b c h4 w4"]:
        cat: Float32[Tensor, "b c2 h4 w4"] = torch.cat((current, prev_state), dim=1)
        prev_weight: Float32[Tensor, "b c h4 w4"] = torch.sigmoid(self.gate(cat))
        delta: Float32[Tensor, "b c h4 w4"] = self.residual_out(self.candidate(cat))
        return (1.0 - prev_weight) * current + prev_weight * prev_state + delta


class ZipDepthStereoTemporal(nn.Module):
    """Stateful temporal variant (Stage c) wrapping ``ZipDepthStereo`` with an HTP-friendly gated fusion state."""

    def __init__(self, base: ZipDepthStereo | None = None, *, max_disp: int = 128) -> None:
        super().__init__()
        self.base: ZipDepthStereo = base if base is not None else ZipDepthStereo(max_disp=max_disp)
        self.temporal: TemporalGatedFusion = TemporalGatedFusion(channels=64)

    def fuse_for_inference(self) -> Self:
        """Fold all QARepBlock branches across both base and temporal fusion modules."""
        self.eval()
        self.base.fuse_for_inference()
        self.temporal.candidate.fuse()
        return self

    def forward_step_with_aux(
        self,
        left_norm: Float32[Tensor, "b 3 h w"],
        right_norm: Float32[Tensor, "b 3 h w"],
        prev_state: Float32[Tensor, "b 64 h4 w4"] | None = None,
    ) -> tuple[Float32[Tensor, "b 1 h w"], Float32[Tensor, "b 1 h4 w4"], Float32[Tensor, "b 64 h4 w4"]]:
        """Run one video step, returning full disparity, quarter-res disparity, and next recurrent state."""
        l_half, d4 = self.base.aggregate_features(left_norm, right_norm)
        state_in: Float32[Tensor, "b 64 h4 w4"] = d4 if prev_state is None else prev_state
        next_state: Float32[Tensor, "b 64 h4 w4"] = self.temporal(d4, state_in)
        disp_full, disp4 = self.base.decode_disparity(l_half, next_state)
        return disp_full, disp4, next_state

    def forward(
        self,
        left_norm: Float32[Tensor, "b 3 h w"],
        right_norm: Float32[Tensor, "b 3 h w"],
        prev_state: Float32[Tensor, "b 64 h4 w4"],
    ) -> tuple[Float32[Tensor, "b 1 h w"], Float32[Tensor, "b 64 h4 w4"]]:
        """Fixed-shape export signature: ``(left_norm, right_norm, prev_state) -> (disparity, next_state)``."""
        disp_full, _, next_state = self.forward_step_with_aux(left_norm, right_norm, prev_state)
        return disp_full, next_state
