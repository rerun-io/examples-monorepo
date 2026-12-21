"""Trainable quarter-resolution stereo student with a rank-four inference path."""

from typing import Self

import torch
from jaxtyping import Float32
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils import fuse_conv_bn_eval

from k1_stereo.htp_ops import ContextUpsample3x3Conv, CorrelationVolume4D


class QARepBlock(nn.Module):
    """ZipDepth-style dense block, using PyTorch's eval fusion without a monoprior dependency."""

    def __init__(self, channels_in: int, channels_out: int, stride: int = 1) -> None:
        super().__init__()
        self.spatial = nn.Conv2d(channels_in, channels_out, 3, stride, 1, bias=False)
        self.spatial_bn = nn.BatchNorm2d(channels_out)
        self.point = nn.Conv2d(channels_in, channels_out, 1, stride, bias=False)
        self.point_bn = nn.BatchNorm2d(channels_out)
        self.skip = channels_in == channels_out and stride == 1
        self.fused: nn.Conv2d | None = None

    def forward(self, x: Float32[Tensor, "b c h w"]) -> Float32[Tensor, "b out rows cols"]:
        if self.fused is not None:
            return F.relu(self.fused(x))
        y = self.spatial_bn(self.spatial(x)) + self.point_bn(self.point(x))
        return F.relu(y + x if self.skip else y)

    @torch.no_grad()
    def fuse(self) -> None:
        """Fold batch statistics and add both pointwise kernels at the centre."""
        if self.fused is not None:
            return
        spatial = fuse_conv_bn_eval(self.spatial, self.spatial_bn)
        point = fuse_conv_bn_eval(self.point, self.point_bn)
        assert spatial.bias is not None and point.bias is not None
        centre = spatial.weight[:, :, 1, 1]
        centre.add_(point.weight[:, :, 0, 0])
        if self.skip:
            centre.diagonal().add_(1.0)
        spatial.bias.add_(point.bias)
        self.fused = spatial
        del self.spatial, self.point, self.spatial_bn, self.point_bn


class ZipStereo(nn.Module):
    """Search 32 bins at stride four and regress disparity in full-resolution pixels."""

    max_disp: int = 128

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(QARepBlock(3, 16, 2), QARepBlock(16, 32, 2), QARepBlock(32, 32))
        self.volume = CorrelationVolume4D(32, self.max_disp // 4)
        self.entry = QARepBlock(32, 32)
        self.down = QARepBlock(32, 48, 2)
        self.bottom = nn.Sequential(QARepBlock(48, 64, 2), QARepBlock(64, 64))
        self.decode8 = QARepBlock(64 + 48, 48)
        self.decode4 = QARepBlock(48 + 32, 32)
        self.regress = nn.Conv2d(32, 1, 1)
        assert self.regress.bias is not None
        nn.init.ones_(self.regress.bias)
        self.mask = nn.Sequential(QARepBlock(32, 16), nn.Conv2d(16, 9, 1))
        self.context = ContextUpsample3x3Conv()

    def fuse_for_inference(self) -> Self:
        """Permanently collapse training branches in place."""
        self.eval()
        for module in list(self.modules()):
            if isinstance(module, QARepBlock):
                module.fuse()
        return self

    def forward(self, left: Float32[Tensor, "b 3 h w"], right: Float32[Tensor, "b 3 h w"]) -> Float32[Tensor, "b 1 h w"]:
        """Use rectified float32 RGB pairs [0,255] with height and width divisible by 16."""
        if not torch.jit.is_tracing() and (left.shape != right.shape or left.shape[-1] % 16 or left.shape[-2] % 16):
            raise ValueError("Expected matching stereo images with both dimensions divisible by 16")
        left_features = self.encoder(left / 255.0)
        right_features = self.encoder(right / 255.0)
        fine = self.entry(self.volume(left_features, right_features))
        middle = self.down(fine)
        coarse = self.bottom(middle)
        decoded = self.decode8(torch.cat((middle, F.interpolate(coarse, scale_factor=2)), dim=1))
        features = self.decode4(torch.cat((fine, F.interpolate(decoded, scale_factor=2)), dim=1))
        # Direct regression avoids a second softmax over the disparity axis.
        disparity = F.relu(self.regress(features)) * 4.0
        patches = F.interpolate(self.context(disparity), scale_factor=4)
        weights = F.interpolate(self.mask(left_features), scale_factor=4).softmax(1)
        return (patches * weights).sum(1, keepdim=True)


class ConvBNReLU(nn.Module):
    """Fusable Conv2d + BatchNorm2d + ReLU stem block for Hexagon HTP v73."""

    def __init__(self, channels_in: int, channels_out: int, kernel_size: int = 3, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels_in, channels_out, kernel_size, stride, kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm2d(channels_out)
        self.fused: nn.Conv2d | None = None

    def forward(self, x: Float32[Tensor, "b c h w"]) -> Float32[Tensor, "b out rows cols"]:
        if self.fused is not None:
            return F.relu(self.fused(x))
        return F.relu(self.bn(self.conv(x)))

    @torch.no_grad()
    def fuse(self) -> None:
        """Fold batch normalization into the convolution weights in place."""
        if self.fused is not None:
            return
        self.fused = fuse_conv_bn_eval(self.conv, self.bn)
        del self.conv, self.bn


class ZipStereoM(nn.Module):
    """Medium ZipDepth-style stereo matcher (1.46M params, batched L+R, multi-scale 4D correlation)."""

    max_disp: int = 128

    def __init__(self) -> None:
        super().__init__()
        self.stem_half = ConvBNReLU(3, 24, kernel_size=3, stride=2)
        self.stem_quarter = ConvBNReLU(24, 48, kernel_size=3, stride=2)
        self.stage1 = nn.Sequential(QARepBlock(48, 48), QARepBlock(48, 48))
        self.down2 = QARepBlock(48, 96, stride=2)
        self.stage2 = nn.Sequential(QARepBlock(96, 96), QARepBlock(96, 96))
        self.corr4 = CorrelationVolume4D(48, 32)
        self.corr8 = CorrelationVolume4D(96, 16)
        self.agg4_in = nn.Sequential(QARepBlock(32 + 48, 64), QARepBlock(64, 64))
        self.agg8_down = QARepBlock(64, 64, stride=2)
        self.agg8_mid = nn.Sequential(QARepBlock(64 + 16 + 96, 96), QARepBlock(96, 96))
        self.agg16_down = nn.Sequential(QARepBlock(96, 128, stride=2), QARepBlock(128, 128))
        self.dec8 = nn.Sequential(QARepBlock(128 + 96, 96), QARepBlock(96, 96))
        self.dec4 = nn.Sequential(QARepBlock(96 + 64, 64), QARepBlock(64, 64))
        self.cost_head = nn.Conv2d(64, 32, 1)
        self.disp_bins: Float32[Tensor, "1 32 1 1"]
        self.register_buffer("disp_bins", (torch.arange(32, dtype=torch.float32) * 4.0).view(1, 32, 1, 1))
        self.up_half = QARepBlock(64 + 24, 32)
        self.up_mask = nn.Sequential(QARepBlock(32, 24), nn.Conv2d(24, 9, 1))
        self.context = ContextUpsample3x3Conv()

    def fuse_for_inference(self) -> Self:
        """Permanently fold all QARepBlock and ConvBNReLU branches for HTP export."""
        self.eval()
        for module in list(self.modules()):
            if isinstance(module, (QARepBlock, ConvBNReLU)):
                module.fuse()
        return self

    def forward(
        self,
        left_norm: Float32[Tensor, "b 3 h w"],
        right_norm: Float32[Tensor, "b 3 h w"],
    ) -> Float32[Tensor, "b 1 h w"]:
        """Predict full-resolution pixel disparity from ImageNet-normalized rectified stereo pairs."""
        if not torch.jit.is_tracing() and (left_norm.shape != right_norm.shape or left_norm.shape[-1] % 16 or left_norm.shape[-2] % 16):
            raise ValueError("Expected matching stereo images with both dimensions divisible by 16")
        batch: int = left_norm.shape[0]
        both: Float32[Tensor, "b2 3 h w"] = torch.cat((left_norm, right_norm), dim=0)
        s_half: Float32[Tensor, "b2 24 h2 w2"] = self.stem_half(both)
        s1: Float32[Tensor, "b2 48 h4 w4"] = self.stage1(self.stem_quarter(s_half))
        s2: Float32[Tensor, "b2 96 h8 w8"] = self.stage2(self.down2(s1))
        l_half: Float32[Tensor, "b 24 h2 w2"] = s_half[:batch]
        l1: Float32[Tensor, "b 48 h4 w4"] = s1[:batch]
        r1: Float32[Tensor, "b 48 h4 w4"] = s1[batch:]
        l2: Float32[Tensor, "b 96 h8 w8"] = s2[:batch]
        r2: Float32[Tensor, "b 96 h8 w8"] = s2[batch:]
        c4: Float32[Tensor, "b 32 h4 w4"] = self.corr4(l1, r1)
        c8: Float32[Tensor, "b 16 h8 w8"] = self.corr8(l2, r2)
        f4: Float32[Tensor, "b 64 h4 w4"] = self.agg4_in(torch.cat((c4, l1), dim=1))
        f8: Float32[Tensor, "b 96 h8 w8"] = self.agg8_mid(torch.cat((self.agg8_down(f4), c8, l2), dim=1))
        f16: Float32[Tensor, "b 128 h16 w16"] = self.agg16_down(f8)
        d8: Float32[Tensor, "b 96 h8 w8"] = self.dec8(
            torch.cat((F.interpolate(f16, scale_factor=2.0, mode="bilinear", align_corners=False), f8), dim=1)
        )
        d4: Float32[Tensor, "b 64 h4 w4"] = self.dec4(
            torch.cat((F.interpolate(d8, scale_factor=2.0, mode="bilinear", align_corners=False), f4), dim=1)
        )
        # Elementwise Mul + ReduceSum avoids int8 Conv1x1 weight quantization on disparity bins.
        prob: Float32[Tensor, "b 32 h4 w4"] = F.softmax(self.cost_head(d4), dim=1)
        disp4: Float32[Tensor, "b 1 h4 w4"] = (prob * self.disp_bins).sum(dim=1, keepdim=True)
        u2: Float32[Tensor, "b 32 h2 w2"] = self.up_half(
            torch.cat((F.interpolate(d4, scale_factor=2.0, mode="bilinear", align_corners=False), l_half), dim=1)
        )
        weights: Float32[Tensor, "b 9 h w"] = F.softmax(
            F.interpolate(self.up_mask(u2), scale_factor=2.0, mode="bilinear", align_corners=False), dim=1
        )
        patches: Float32[Tensor, "b 9 h w"] = F.interpolate(self.context(disp4), scale_factor=4.0, mode="nearest")
        return (patches * weights).sum(dim=1, keepdim=True)
