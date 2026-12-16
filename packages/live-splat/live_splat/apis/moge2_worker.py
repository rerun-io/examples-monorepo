"""Subprocess worker serving MoGe-2 depth predictions over the ``MOGE0001`` binary pipe.

Run inside the ``monoprior`` pixi environment so ``live-splat`` stays Rust-only and
free of Python/CUDA/PyTorch linkage.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import struct
import sys
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from jaxtyping import Bool, Float32, UInt8
from numpy import ndarray

MAGIC: bytes = b"MOGE0001"


@dataclass
class WorkerConfig:
    """Configuration for the MoGe-2 binary-pipe depth worker."""

    encoder: Literal["vits", "vitb", "vitl"] = "vits"
    """MoGe-2 backbone size (vits / vitb / vitl)."""
    backend: Literal["auto", "tensorrt", "torch"] = "auto"
    """Execution backend; auto prefers TensorRT when available."""
    min_depth_m: float = 0.2
    """Minimum valid metric depth in metres."""
    max_depth_m: float = 20.0
    """Maximum valid metric depth in metres."""


def _build_predictor(config: WorkerConfig) -> Any:
    moge_mod: Any = importlib.import_module("monopriors.models.moge_v2")
    has_trt: bool = importlib.util.find_spec("tensorrt") is not None and importlib.util.find_spec("trtkit") is not None
    use_trt: bool = config.backend == "tensorrt" or (config.backend == "auto" and has_trt)
    if use_trt:
        beartype_exc: tuple[type[Exception], ...] = (
            (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()
        )
        try:
            return moge_mod.MoGeV2TrtPredictor(encoder=config.encoder, heads="geometry")
        except beartype_exc:
            raise
        except Exception as exc:  # noqa: BLE001
            if config.backend == "tensorrt":
                raise
            print(f"[moge2-worker] TRT init fell back to torch: {exc}", file=sys.stderr, flush=True)
    return moge_mod.MoGeV2TorchPredictor(encoder=config.encoder, heads="geometry")


def main(config: WorkerConfig) -> None:
    """Serve ``MOGE0001`` depth requests on stdin/stdout until EOF."""
    # Keep fd 1 dedicated to the MOGE0001 binary protocol; send any third-party stdout noise to stderr.
    proto_fd: int = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    torch_mod: Any = importlib.import_module("torch")
    predictor: Any = _build_predictor(config)
    stdin = sys.stdin.buffer
    stdout = os.fdopen(proto_fd, "wb")
    device: str = "cuda" if torch_mod.cuda.is_available() else "cpu"
    header_fmt: str = "<8sIIf"
    header_size: int = struct.calcsize(header_fmt)

    while True:
        raw_hdr: bytes = stdin.read(header_size)
        if not raw_hdr:
            break
        if len(raw_hdr) != header_size:
            raise ValueError(f"truncated MOGE0001 header ({len(raw_hdr)} bytes)")
        hdr_fields: tuple[bytes, int, int, float] = struct.unpack(header_fmt, raw_hdr)
        magic: bytes = hdr_fields[0]
        width: int = hdr_fields[1]
        height: int = hdr_fields[2]
        fov_x: float = hdr_fields[3]
        if magic != MAGIC:
            raise ValueError(f"bad MOGE0001 magic: {magic!r}")
        rgb_bytes: bytes = stdin.read(width * height * 3)
        if len(rgb_bytes) != width * height * 3:
            raise ValueError("truncated MOGE0001 RGB payload")
        rgb: UInt8[ndarray, "h w 3"] = np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(height, width, 3).copy()
        rgb_t: Any = torch_mod.from_numpy(rgb).unsqueeze(0).to(device=device)
        with torch_mod.inference_mode():
            pred: Any = predictor.predict_geometry(rgb_t, fov_x=float(fov_x))
        depth_np: Float32[ndarray, "h w"] = pred.depth_bhw[0].detach().to(dtype=torch_mod.float32, device="cpu").numpy()
        mask_np: Bool[ndarray, "h w"] = pred.mask_bhw[0].detach().to(device="cpu").numpy() > 0.5
        valid: Bool[ndarray, "h w"] = mask_np & np.isfinite(depth_np) & (depth_np >= config.min_depth_m) & (depth_np <= config.max_depth_m)
        clean: Float32[ndarray, "h w"] = np.where(valid, depth_np, 0.0).astype(np.float32, copy=False)
        stdout.write(struct.pack("<8sII", MAGIC, width, height))
        stdout.write(clean.tobytes())
        stdout.flush()
