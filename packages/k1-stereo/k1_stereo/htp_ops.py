"""Four-dimensional LiteAnyStereo V2 inference operators for HTP v73."""

import torch
from jaxtyping import Float
from torch import Tensor, nn
from torch.nn import functional as F


class DecomposedInstanceNorm2d(nn.Module):
    """Freeze an instance norm for export without QNN's fused normalization ops."""

    weight: Float[Tensor, "1 c 1 1"] | None
    bias: Float[Tensor, "1 c 1 1"] | None
    running_mean: Float[Tensor, "1 c 1 1"] | None
    running_var: Float[Tensor, "1 c 1 1"] | None

    def __init__(self, orig: nn.InstanceNorm2d) -> None:
        super().__init__()
        if orig.track_running_stats and orig.training:
            raise ValueError("Set InstanceNorm2d with running statistics to eval mode before export")
        self.eps: float = orig.eps
        for name, value in (("weight", orig.weight), ("bias", orig.bias), ("running_mean", orig.running_mean), ("running_var", orig.running_var)):
            self.register_buffer(name, None if value is None else value.detach().clone()[None, :, None, None])

    def forward(self, x: Float[Tensor, "b c h w"]) -> Float[Tensor, "b c h w"]:
        """Normalize each channel of x (Float[Tensor, "b c h w"]) independently."""
        if self.running_mean is None or self.running_var is None:
            # Keep the two reductions separate to prevent QNN RmsNorm fusion.
            mean: Float[Tensor, "b c 1 1"] = x.mean(dim=2, keepdim=True).mean(dim=3, keepdim=True)
            diff: Float[Tensor, "b c h w"] = x - mean
            var: Float[Tensor, "b c 1 1"] = (diff * diff).mean(dim=2, keepdim=True).mean(dim=3, keepdim=True)
        else:
            diff = x - self.running_mean
            var = self.running_var
        output: Float[Tensor, "b c h w"] = diff / torch.sqrt(var + self.eps)
        if self.weight is not None and self.bias is not None:
            output = output * self.weight + self.bias
        return output


def replace_instance_norms(module: nn.Module) -> int:
    """Replace all nested InstanceNorm2d layers in place and return their count."""
    replacements: dict[str, DecomposedInstanceNorm2d] = {
        name: DecomposedInstanceNorm2d(layer)
        for name, layer in module.named_modules(remove_duplicate=False)
        if name and isinstance(layer, nn.InstanceNorm2d)
    }
    for name, replacement in replacements.items():
        module.set_submodule(name, replacement)
    return len(replacements)


class CorrelationVolume4D(nn.Module):
    """LAS2 scalar correlation with disparities counted at feature resolution."""

    weight: Float[Tensor, "1 c 1 1"]

    def __init__(self, channels: int, max_disp: int) -> None:
        super().__init__()
        if channels <= 0 or max_disp <= 0:
            raise ValueError("Channel and disparity counts must be positive")
        self.max_disp: int = max_disp
        self.register_buffer("weight", torch.full((1, channels, 1, 1), 1.0 / channels, dtype=torch.float32))

    def forward(self, left: Float[Tensor, "b c h w"], right: Float[Tensor, "b c h w"]) -> Float[Tensor, "b d h w"]:
        """Compute channel means of left(x) times right(x - d) for increasing d.

        Args:
            left: Float[Tensor, "b c h w"] left features.
            right: Float[Tensor, "b c h w"] rectified right features.
        """
        if not torch.jit.is_tracing() and (left.shape != right.shape or left.shape[1] != self.weight.shape[1]):
            raise ValueError("Expected matching feature shapes with the configured channel count")
        padded: Float[Tensor, "b c h padded_w"] = F.pad(right, (self.max_disp - 1, 0, 0, 0))
        planes: list[Float[Tensor, "b 1 h w"]] = []
        for start in reversed(range(self.max_disp)):
            shifted: Float[Tensor, "b c h w"] = padded[:, :, :, start : start + left.shape[3]]
            planes.append(F.conv2d(left * shifted, self.weight))
        return torch.cat(planes, dim=1)


class ContextUpsample3x3Conv(nn.Module):
    """Gather the nine neighbours before nearest resize and convex weighting."""

    weight: Float[Tensor, "9 1 3 3"]

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("weight", torch.eye(9, dtype=torch.float32).view(9, 1, 3, 3))

    def forward(self, disp: Float[Tensor, "b 1 h w"]) -> Float[Tensor, "b 9 h w"]:
        """Gather row-major patches from disp (Float[Tensor, "b 1 h w"]) with zero padding."""
        return F.conv2d(disp, self.weight, padding=1)
