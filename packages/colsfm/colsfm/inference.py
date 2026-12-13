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


def available_cuda_memory_bytes(device: torch.device | None = None) -> tuple[int, int]:
    """Return `(available_bytes, total_bytes)` on CUDA, counting reclaimable Linux page cache on integrated GPUs."""
    free, total = torch.cuda.mem_get_info() if device is None else torch.cuda.mem_get_info(device)
    available: int = free
    target: int | torch.device = torch.cuda.current_device() if device is None else device
    if torch.cuda.get_device_properties(target).is_integrated:
        # On Linux unified-memory GPUs (e.g. GB10), cudaMemGetInfo can exclude clean file pages, including input videos.
        meminfo: Path = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    available = max(free, min(total, int(line.split()[1]) * 1024))
                    break
    return available, total


def release_cuda_cache() -> None:
    """Return idle PyTorch CUDA caching-allocator blocks to the driver before TensorRT or CASPAR allocates."""
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
