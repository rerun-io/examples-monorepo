"""MXFP8 linear layers: the format's error bound, and the GPU path against the plain one."""

import pytest
import torch
from jaxtyping import Float, UInt8
from torch import Tensor

from trtkit.mxfp8 import Mxfp8Linear, dequantize, mxfp8_works, quantize, quantize_on_gpu, swizzle, unswizzle


@pytest.fixture
def mxfp8_gpu() -> None:
    """Skip without a GPU that multiplies MXFP8; a fixture, so that collecting the tests does not touch the GPU."""
    if not mxfp8_works():
        pytest.skip("needs a GPU that multiplies MXFP8 (Blackwell)")


def mixed_scales(rows: int, columns: int) -> Float[Tensor, "rows columns"]:
    """Normal noise whose blocks differ in size by a factor of a million, with one empty block."""
    generator: torch.Generator = torch.Generator().manual_seed(0)
    values: Float[Tensor, "rows columns"] = torch.randn(rows, columns, generator=generator)
    values *= torch.logspace(-3, 3, columns // 32).repeat_interleave(32)
    values[0, :32] = 0.0
    return values


@pytest.mark.parametrize("shape", [(5, 64), (130, 160)])
def test_values_survive_within_the_precision_of_the_format(shape: tuple[int, int]) -> None:
    values: Float[Tensor, "rows columns"] = mixed_scales(*shape)
    restored: Float[Tensor, "rows columns"] = dequantize(*quantize(values))
    largest: Float[Tensor, "rows columns"] = values.view(shape[0], -1, 32).abs().amax(-1).repeat_interleave(32, dim=1)
    # Three mantissa bits: half a step is 1/16 of the value; the smallest values round to steps of the block's scale.
    assert ((restored - values).abs() <= values.abs() / 16 + largest * 2.0**-16).all()


def test_eighths_are_exact() -> None:
    values: Float[Tensor, "rows columns"] = torch.tensor([1.0, -1.125, 0.5, 448.0] * 8).repeat(3, 2)
    torch.testing.assert_close(dequantize(*quantize(values)), values, rtol=0.0, atol=0.0)


def test_rows_must_divide_into_blocks() -> None:
    with pytest.raises(ValueError, match="multiple of 32"):
        quantize(torch.ones(2, 40))


@pytest.mark.parametrize("shape", [(37, 5), (128, 8), (260, 14)])
def test_scales_are_in_the_order_of_cublaslt(shape: tuple[int, int]) -> None:
    """The offset formula of cuBLASLt's 32x4x4 block layout, written out."""
    rows, blocks = shape
    scales: UInt8[Tensor, "rows blocks"] = torch.arange(rows * blocks, dtype=torch.uint8).view(rows, blocks)
    swizzled: UInt8[Tensor, "n"] = swizzle(scales)
    for row in (0, 1, 31, 32, rows - 1):
        for block in (0, 1, 3, blocks - 1):
            tile: int = (row // 128) * ((blocks + 3) // 4) + block // 4
            assert swizzled[tile * 512 + (row % 32) * 16 + (row % 128) // 32 * 4 + block % 4] == scales[row, block]
    assert torch.equal(unswizzle(swizzled, rows, blocks), scales)


@pytest.mark.parametrize("bias", [True, False])
def test_the_layer_stays_close_to_the_float_product(bias: bool) -> None:
    generator: torch.Generator = torch.Generator().manual_seed(0)
    weight: Float[Tensor, "64 128"] = torch.randn(64, 128, generator=generator)
    offset: Float[Tensor, "64"] | None = torch.randn(64, generator=generator) if bias else None
    x: Float[Tensor, "2 40 128"] = torch.randn(2, 40, 128, generator=generator)
    expected: Float[Tensor, "2 40 64"] = torch.nn.functional.linear(x, weight, offset)
    product: Float[Tensor, "2 40 64"] = Mxfp8Linear(weight, offset)(x.to(torch.bfloat16)).float()
    assert float((product - expected).norm() / expected.norm()) < 0.05


@pytest.mark.integration
@pytest.mark.usefixtures("mxfp8_gpu")
@pytest.mark.parametrize("shape", [(5, 64), (338, 3072)])
def test_the_gpu_kernel_gives_the_plain_quantization(shape: tuple[int, int]) -> None:
    values: Float[Tensor, "rows columns"] = mixed_scales(*shape).to("cuda", torch.bfloat16)
    plain: Float[Tensor, "rows columns"] = dequantize(*quantize(values))
    torch.testing.assert_close(dequantize(*quantize_on_gpu(values)), plain, rtol=0.0, atol=0.0)


@pytest.mark.integration
@pytest.mark.usefixtures("mxfp8_gpu")
def test_the_gpu_product_is_the_plain_product() -> None:
    generator: torch.Generator = torch.Generator().manual_seed(1)
    layer: Mxfp8Linear = Mxfp8Linear(torch.randn(320, 256, generator=generator), torch.randn(320, generator=generator))
    x: Float[Tensor, "2 135 256"] = torch.randn(2, 135, 256, generator=generator).to(torch.bfloat16)
    plain: Float[Tensor, "2 135 320"] = layer(x).float()
    product: Float[Tensor, "2 135 320"] = layer.to("cuda")(x.to("cuda")).float().cpu()
    assert float((product - plain).norm() / plain.norm()) < 0.01


def test_without_a_gpu_the_answer_is_no(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not mxfp8_works()
