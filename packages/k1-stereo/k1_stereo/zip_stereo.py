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
