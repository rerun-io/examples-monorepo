"""W8A8 row-wise FP8 linears for the H3 DiT (`route="fp8"`)."""

import re
from dataclasses import dataclass
from typing import Any

import torch
from jaxtyping import BFloat16, Float, Float32

FP8_DTYPE: torch.dtype = torch.float8_e4m3fn
FP8_MAX: float = float(torch.finfo(FP8_DTYPE).max)
CHUNK_BUDGET_BYTES: int = 2**30
TINY_AMAX: float = 2.0**-100
EDGE_BLOCKS: int = 2
FP8_BLOCK_LINEAR: str = r"blocks\.(?P<block>\d+)\.(?:attn\.(?:qkv_proj|out_proj)|mlp\.(?:fc1|fc2))"


def is_fp8_target(name: str, num_blocks: int, edge_blocks: int = EDGE_BLOCKS) -> bool:
    m: re.Match[str] | None = re.fullmatch(FP8_BLOCK_LINEAR, name)
    return m is not None and edge_blocks <= int(m.group("block")) < num_blocks - edge_blocks


def quantize_rows(rows: Float[torch.Tensor, "m k"]) -> tuple[torch.Tensor, Float32[torch.Tensor, "m 1"]]:
    chunk: BFloat16[torch.Tensor, "m k"] = rows.to(torch.bfloat16)
    amax: Float32[torch.Tensor, "m 1"] = torch.linalg.vector_norm(chunk, ord=float("inf"), dim=-1, keepdim=True, dtype=torch.float32)
    inv: BFloat16[torch.Tensor, "m 1"] = (FP8_MAX / amax.clamp_(min=TINY_AMAX)).to(torch.bfloat16)
    return chunk.mul(inv).to(FP8_DTYPE), inv.float().reciprocal()


class Fp8RowwiseLinear(torch.nn.Module):
    def __init__(self, linear: torch.nn.Linear, *, chunk_budget_bytes: int = CHUNK_BUDGET_BYTES) -> None:
        super().__init__()
        w: torch.Tensor = linear.weight.detach()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        if self.in_features % 16 or self.out_features % 16:
            raise ValueError(f"FP8 GEMM needs dimensions divisible by 16, got {tuple(w.shape)}")
        scale: Float32[torch.Tensor, "n 1"] = w.float().abs().amax(dim=1, keepdim=True).clamp_(min=TINY_AMAX) / FP8_MAX
        self.register_buffer("weight", (w.float() / scale).to(FP8_DTYPE))
        self.register_buffer("weight_scale", scale.t().contiguous())
        self.register_buffer("bias", None if linear.bias is None else linear.bias.detach().to(torch.bfloat16))
        self.rows_per_chunk: int = max(16, chunk_budget_bytes // (3 * self.in_features))

    def forward(self, x: Float[torch.Tensor, "*batch k"]) -> BFloat16[torch.Tensor, "*batch n"]:
        rows: torch.Tensor = x.reshape(-1, self.in_features)
        out: BFloat16[torch.Tensor, "m n"] = torch.empty((rows.shape[0], self.out_features), dtype=torch.bfloat16, device=x.device)
        with torch.autocast(device_type=x.device.type, enabled=False):
            for start in range(0, rows.shape[0], self.rows_per_chunk):
                q, sa = quantize_rows(rows[start : start + self.rows_per_chunk])
                torch._scaled_mm(q, self.weight.t(), scale_a=sa, scale_b=self.weight_scale, bias=self.bias, out_dtype=torch.bfloat16, out=out[start : start + self.rows_per_chunk])
        return out.view(*x.shape[:-1], self.out_features)


@dataclass(frozen=True, slots=True)
class Fp8Report:
    modules: int
    fp8_bytes: int


def quantize_dit_fp8(dit: torch.nn.Module, device: str | torch.device, edge_blocks: int = EDGE_BLOCKS) -> Fp8Report:
    count = nbytes = 0
    dit_any: Any = dit
    blocks: Any = dit_any.blocks
    num_blocks: int = len(blocks)
    with torch.no_grad():
        for idx, block in enumerate(blocks):
            block.to(device)
            for name, mod in list(block.named_modules()):
                if isinstance(mod, torch.nn.Linear) and is_fp8_target(f"blocks.{idx}.{name}", num_blocks, edge_blocks):
                    p_name, _, child = name.rpartition(".")
                    q = Fp8RowwiseLinear(mod)
                    setattr(block.get_submodule(p_name), child, q)
                    count += 1
                    nbytes += q.weight.numel()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    return Fp8Report(modules=count, fp8_bytes=nbytes)
