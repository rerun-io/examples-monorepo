"""What runs colsfm's learned-feature graphs, and where their tensors live.

The runtime is chosen once per run (`colsfm.run_config.PipelineOptions.inference_runtime`) and carried to stages 2, 4
and 5; anything that needs the device asks `runtime_device`. A leaf module (torch only), so any layer may import it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypeAlias

import torch

InferenceRuntime: TypeAlias = Literal["tensorrt", "onnxruntime"]
"""What runs the RaCo / LightGlue+ / FlexGlue graphs: TensorRT engines on the GPU (the default), or ONNX Runtime on the CPU
(`trtkit.OnnxDynamicRuntime`) on the same graphs, for machines and test lanes without an engine."""

ResolvedDevice: TypeAlias = Literal["cuda", "cpu"]
"""The device a stage really ran on."""


def runtime_device(runtime: InferenceRuntime) -> ResolvedDevice:
    """The device a runtime's tensors live on: the GPU for TensorRT engines, the CPU for ONNX Runtime."""
    return "cpu" if runtime == "onnxruntime" else "cuda"


def frames_device(runtime: InferenceRuntime) -> torch.device:
    """Where a runtime wants its frames decoded."""
    return torch.device(runtime_device(runtime))


def available_cuda_memory_bytes() -> tuple[int, int]:
    """Return `(available_bytes, total_bytes)` on the current CUDA device, counting reclaimable Linux page cache on integrated GPUs."""
    free, total = torch.cuda.mem_get_info()
    available: int = free
    if torch.cuda.get_device_properties(torch.cuda.current_device()).is_integrated:
        # On Linux unified-memory GPUs (e.g. GB10), cudaMemGetInfo can exclude clean file pages, including input videos.
        lines: list[str] = Path("/proc/meminfo").read_text().splitlines() if Path("/proc/meminfo").is_file() else []
        kib: int | None = next((int(line.split()[1]) for line in lines if line.startswith("MemAvailable:")), None)
        if kib is not None:
            available = max(free, min(total, kib * 1024))
    return available, total


def release_cuda_cache() -> None:
    """Return idle PyTorch CUDA caching-allocator blocks to the driver before TensorRT or CASPAR allocates."""
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
