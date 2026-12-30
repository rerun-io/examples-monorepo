"""The layers that make H3 and its prompt encoder small: NVFP4 and 8-bit weights, LoRAs beside them, a low-rank AdaLN."""

import torch
from jaxtyping import Float, Float32, Int, Int8, Shaped
from torch import Tensor
from trtkit.mxfp8 import Mxfp8Linear, unswizzle
from trtkit.nvfp4 import BLOCK, E2M1_GRID


class Nvfp4Linear(torch.nn.Module):
    """A linear layer whose weight is stored in ComfyUI's NVFP4 layout and unpacked at every call.

    The prompt encoder runs once per window, so a GPU kernel would save nothing. The file asks for this:
    ``"full_precision_matrix_mult": true``.
    """

    def __init__(self, in_features: int, out_features: int, smoothed: bool) -> None:
        super().__init__()
        self.in_features: int = in_features
        self.register_buffer("weight", torch.empty(out_features, in_features // 2, dtype=torch.uint8))
        self.register_buffer("weight_scale", torch.empty(out_features, in_features // BLOCK, dtype=torch.float8_e4m3fn))
        self.register_buffer("weight_scale_2", torch.empty(()))
        self.register_buffer("pre_quant_scale", torch.empty(in_features, dtype=torch.bfloat16) if smoothed else None)

    def unpacked(self) -> Float[Tensor, "out in"]:
        """The weight in float32. The even element is in the high half of a byte; the block scales are in cuBLASLt's order."""
        codes: Int[Tensor, "out in"] = torch.stack([self.weight >> 4, self.weight & 15], dim=-1).flatten(1).int()
        grid: Float[Tensor, "16"] = torch.cat([E2M1_GRID, -E2M1_GRID]).to(codes.device)
        scales: Float[Tensor, "out blocks"] = unswizzled_e4m3(self.weight_scale, codes.shape[0], self.in_features // BLOCK)
        return (grid[codes].unflatten(1, (-1, BLOCK)) * scales[..., None]).flatten(1) * self.weight_scale_2

    def forward(self, x: Float[Tensor, "*batch in"]) -> Float[Tensor, "*batch out"]:
        if self.pre_quant_scale is not None:
            x = x * self.pre_quant_scale.to(x.dtype)
        return torch.nn.functional.linear(x, self.unpacked().to(x.dtype))


def unswizzled_e4m3(scales: Shaped[Tensor, "..."], rows: int, blocks: int) -> Float[Tensor, "rows blocks"]:
    """NVFP4's block scales by row and block: the same cuBLASLt layout as MXFP8's, with another 8-bit type."""
    return unswizzle(scales.reshape(-1).view(torch.uint8), rows, blocks).contiguous().view(torch.float8_e4m3fn).float()


class Int8Embedding(torch.nn.Module):
    """The prompt encoder's token table: 8-bit integers with one scale per token."""

    def __init__(self, tokens: int, width: int) -> None:
        super().__init__()
        self.register_buffer("weight", torch.empty(tokens, width, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty(tokens, 1))

    def forward(self, ids: Int[Tensor, "b n"]) -> Float[Tensor, "b n width"]:
        rows: Int[Tensor, "b n"] = ids.to(self.weight.device)
        values: Int8[Tensor, "b n width"] = self.weight[rows]
        return (values.float() * self.weight_scale[rows]).to(ids.device, torch.bfloat16)


class LowRankLinear(torch.nn.Module):
    """A linear layer whose inputs all lie near a small subspace: ``(x @ basis) @ weight.T + bias``.

    H3's AdaLN projections see only embeddings of a time between 0 and 1. That curve needs 16 directions of 2688, so 0.5 GB
    per block become 7 MB, for any schedule. The error is smaller than that of the original's bf16 arithmetic.

    ``viewnext_rerun.runtime.adaln.LowRankLinear`` is its twin for ViewNeXt's blocks. It is made from a layer and returns the
    type of its input.
    """

    def __init__(self, basis: Float32[Tensor, "in r"], weight: Float32[Tensor, "out r"], bias: Float32[Tensor, "out"]) -> None:
        super().__init__()
        self.register_buffer("basis", basis)
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)

    @classmethod
    def of(cls, weight: Float[Tensor, "out in"], bias: Float[Tensor, "out"], basis: Float32[Tensor, "in r"]) -> "LowRankLinear":
        """The small form of a full layer."""
        return cls(basis, weight.float() @ basis, bias.float())

    def forward(self, x: Float[Tensor, "*batch in"]) -> Float[Tensor, "*batch out"]:
        return ((x.float() @ self.basis) @ self.weight.T + self.bias).to(torch.bfloat16)


class LoraLinear(torch.nn.Module):
    """An 8-bit layer with LoRAs beside it.

    Merging a LoRA into 8-bit weights would need a new 20 GB file for each LoRA and strength, and the rounding can make a tiny
    LoRA many times stronger. Beside the weight it is exact, costs a few percent of the layer's time, and can be switched off.
    """

    def __init__(self, base: Mxfp8Linear, pairs: list[tuple[Float[Tensor, "_ in"], Float[Tensor, "out _"], float]]) -> None:
        super().__init__()
        self.base: Mxfp8Linear = base
        self.active: bool = True
        # One pair with all ranks: its strength is in `up`, in float32, before the only rounding.
        self.register_buffer("down", torch.cat([down.float() for down, _, _ in pairs]).to(torch.bfloat16))
        self.register_buffer("up", torch.cat([up.float() * scale for _, up, scale in pairs], dim=1).to(torch.bfloat16))

    def forward(self, x: Float[Tensor, "*batch in"]) -> Float[Tensor, "*batch out"]:
        return self.base(x) + (x @ self.down.T) @ self.up.T if self.active else self.base(x)
