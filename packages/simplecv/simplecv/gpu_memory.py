"""GPU memory that a process shares with other programs."""

import gc

import torch


def free_gpu() -> None:
    """Give what a finished run held back to other programs; models that wait in RAM stay there."""
    gc.collect()
    torch.cuda.empty_cache()


def free_gpu_gb() -> float:
    """GPU memory that this process can get: what is free and what its own allocator keeps."""
    return (torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2**30
