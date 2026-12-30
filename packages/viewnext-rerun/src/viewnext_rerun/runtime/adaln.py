"""Rank-16 SVD reduction of H3 DiT block `adaln_proj.linear` (`LowRankLinear`)."""

import copy
from dataclasses import dataclass
from typing import Any

import torch
from jaxtyping import Float, Float32

from viewnext_rerun.runtime.memory import module_bytes

T_RANGE: tuple[float, float] = (0.0, 1.0)
CANDIDATE_RANKS: tuple[int, ...] = (8, 16, 32, 64)
TOLERANCE: float = 1e-4
CURVE_SAMPLES: int = 4097
PROBES: int = 1000
ROW_CHUNK: int = 8192


def sample_curve(time_embedder: torch.nn.Module, t: Float32[torch.Tensor, "s"]) -> Float32[torch.Tensor, "s d"]:
    embedder: torch.nn.Module = copy.deepcopy(time_embedder).to(device="cpu", dtype=torch.float32)
    with torch.no_grad():
        return embedder(t.to(device="cpu", dtype=torch.float32), dtype=torch.float32)


@dataclass(frozen=True, slots=True)
class RankChoice:
    rank: int
    error: float
    basis: Float32[torch.Tensor, "d r"]


def choose_rank(time_embedder: torch.nn.Module, candidates: tuple[int, ...] = CANDIDATE_RANKS, tolerance: float = TOLERANCE, samples: int = CURVE_SAMPLES, probes: int = PROBES) -> RankChoice:
    grid: Float32[torch.Tensor, "s"] = torch.linspace(*T_RANGE, samples)
    right: Float32[torch.Tensor, "k d"] = torch.linalg.svd(torch.nn.functional.silu(sample_curve(time_embedder, grid)), full_matrices=False).Vh
    probe_t: Float32[torch.Tensor, "p"] = torch.rand(probes, generator=torch.Generator().manual_seed(0)) * (T_RANGE[1] - T_RANGE[0]) + T_RANGE[0]
    probe: Float32[torch.Tensor, "p d"] = torch.nn.functional.silu(sample_curve(time_embedder, probe_t))
    errors: list[str] = []
    for rank in candidates:
        basis: Float32[torch.Tensor, "d r"] = right[:rank].T.contiguous()
        residual: Float32[torch.Tensor, "p d"] = probe - probe @ basis @ basis.T
        error: float = float((residual.norm(dim=1) / probe.norm(dim=1).clamp(min=1e-30)).max())
        if error <= tolerance:
            return RankChoice(rank=rank, error=error, basis=basis)
        errors.append(f"rank {rank}: {error:.2e}")
    raise ValueError(f"no AdaLN rank within {tolerance:.0e} relative ({', '.join(errors)})")


class LowRankLinear(torch.nn.Module):
    """`(W V)(V^T x) + b` in float32, returned in input dtype.

    `minimax_h3.layers.LowRankLinear` is its twin for H3's own blocks. It is made from tensors, not from a layer, and returns bf16.
    """

    def __init__(self, basis: Float32[torch.Tensor, "i r"], weight: Float32[torch.Tensor, "o r"], bias: Float32[torch.Tensor, "o"]) -> None:
        super().__init__()
        self.in_features, self.out_features = basis.shape[0], weight.shape[0]
        self.register_buffer("basis", basis)
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)

    @classmethod
    def from_linear(cls, linear: torch.nn.Linear, basis: Float32[torch.Tensor, "i r"]) -> "LowRankLinear":
        w: torch.Tensor = linear.weight.detach()
        proj: Float32[torch.Tensor, "o r"] = torch.empty(w.shape[0], basis.shape[1], dtype=torch.float32, device=w.device)
        on_dev: Float32[torch.Tensor, "i r"] = basis.to(w.device)
        for start in range(0, w.shape[0], ROW_CHUNK):
            proj[start : start + ROW_CHUNK] = w[start : start + ROW_CHUNK].float() @ on_dev
        bias: Float32[torch.Tensor, "o"] = torch.zeros(w.shape[0], dtype=torch.float32, device=w.device) if linear.bias is None else linear.bias.detach().float()
        return cls(on_dev.clone(), proj, bias.clone())

    def forward(self, x: Float[torch.Tensor, "m i"]) -> Float[torch.Tensor, "m o"]:
        return torch.addmm(self.bias, x.float() @ self.basis, self.weight.T).to(x.dtype)


@dataclass(frozen=True, slots=True)
class AdalnReport:
    rank: int
    error: float
    blocks: int
    freed_bytes: int


def reduce_adaln(dit: torch.nn.Module, candidates: tuple[int, ...] = CANDIDATE_RANKS, tolerance: float = TOLERANCE) -> AdalnReport:
    dit_any: Any = dit
    blocks: Any = dit_any.blocks
    choice: RankChoice = choose_rank(dit_any.time_embedder, candidates, tolerance)
    freed: int = 0
    with torch.no_grad():
        for block in blocks:
            proj: Any = block.adaln_proj
            dense: torch.nn.Linear = proj.linear
            freed += module_bytes(dense)
            proj.linear = LowRankLinear.from_linear(dense, choice.basis)
            del dense
    return AdalnReport(rank=choice.rank, error=choice.error, blocks=len(blocks), freed_bytes=freed)
