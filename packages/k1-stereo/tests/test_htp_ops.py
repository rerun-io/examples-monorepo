import pytest
from jaxtyping import Float32

pytest.importorskip("torch", reason="HTP export requires PyTorch")
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from k1_stereo.htp_ops import ContextUpsample3x3Conv, CorrelationVolume4D, DecomposedInstanceNorm2d, replace_instance_norms


@pytest.mark.parametrize("affine", [False, True])
def test_instance_norm(affine: bool) -> None:
    norm: nn.InstanceNorm2d = nn.InstanceNorm2d(3, affine=affine, eps=0.0001)
    if affine:
        nn.init.constant_(norm.weight, 1.5)
        nn.init.constant_(norm.bias, -0.25)
    x: Float32[Tensor, "b c h w"] = torch.randn(2, 3, 5, 7)
    expected: Float32[Tensor, "b c h w"] = norm(x)
    actual: Float32[Tensor, "b c h w"] = DecomposedInstanceNorm2d(norm)(x)
    assert (actual - expected).abs().max().item() < 1e-5


def test_replace_nested_norms() -> None:
    model: nn.Sequential = nn.Sequential(nn.InstanceNorm2d(3), nn.Sequential(nn.ReLU(), nn.InstanceNorm2d(3)))
    x: Float32[Tensor, "b c h w"] = torch.randn(2, 3, 4, 5)
    expected: Float32[Tensor, "b c h w"] = model(x)
    assert replace_instance_norms(model) == 2
    assert replace_instance_norms(model) == 0
    torch.testing.assert_close(model(x), expected)


@pytest.mark.parametrize("disparities", [1, 4, 9])
def test_correlation(disparities: int) -> None:
    left: Float32[Tensor, "b c h w"] = torch.randn(2, 6, 3, 7)
    right: Float32[Tensor, "b c h w"] = torch.randn_like(left)
    padded: Float32[Tensor, "b c h padded_w"] = F.pad(right, (disparities - 1, 0))
    windows: Float32[Tensor, "b c h d w"] = padded.unfold(3, 7, 1).flip(3)
    expected: Float32[Tensor, "b d h w"] = (left.unsqueeze(2) * windows.transpose(2, 3)).mean(dim=1)
    actual: Float32[Tensor, "b d h w"] = CorrelationVolume4D(6, disparities)(left, right)
    assert actual.shape == expected.shape
    assert (actual - expected).abs().max().item() < 1e-5


def test_context_gather() -> None:
    disp: Float32[Tensor, "b 1 h w"] = torch.randn(2, 1, 3, 7)
    expected: Float32[Tensor, "b 9 h w"] = F.unfold(disp, kernel_size=3, padding=1).unflatten(2, (3, 7))
    gather: ContextUpsample3x3Conv = ContextUpsample3x3Conv()
    assert not any(p.requires_grad for p in gather.parameters())
    assert (gather(disp) - expected).abs().max().item() < 1e-6


def test_running_statistics_for_export() -> None:
    norm: nn.InstanceNorm2d = nn.InstanceNorm2d(3, affine=True, track_running_stats=True)
    with pytest.raises(ValueError, match="eval"):
        DecomposedInstanceNorm2d(norm)
    x: Float32[Tensor, "b c h w"] = torch.randn(2, 3, 4, 5)
    norm(x + 3)
    norm.eval()
    torch.testing.assert_close(DecomposedInstanceNorm2d(norm)(x), norm(x))


def test_correlation_rejects_broadcasting() -> None:
    left: Float32[Tensor, "b c h w"] = torch.randn(2, 6, 3, 7)
    with pytest.raises(ValueError, match="shape"):
        CorrelationVolume4D(6, 3)(left, left[:1])
