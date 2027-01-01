"""BiRefNet mattes through TensorRT: the fp16 snapshot exported once to ONNX and built into a cached, machine-local engine.

The engine takes the exact input of the torch model in ``masks.predict_mattes`` (ImageNet-normalised fp16 crops at
``MODEL_SIZE``), in chunks of ``MAX_BATCH`` (a shorter one is zero-padded: the engine is static), and returns the last
decoder logits, so the two are interchangeable there. ``load_matte_model`` builds the engine on first use, once per
machine (ONNX export ~50 s on the CPU, engine build ~80 s on an RTX 5090), as the monorepo's other trtkit models do: the
mattes then take 16 ms per frame instead of the torch model's 42 ms. When the engine cannot be built or loaded, the
mattes run in torch.

The snapshot's deformable convolutions (``torchvision.ops.deform_conv2d``, with a modulation mask) export as ONNX
``DeformConv`` (opset 19+), which the TensorRT ONNX parser maps onto its ``ModulatedDeformConv2d`` plugin.
The engine is static in the batch on purpose: an engine built from a dynamic-batch export (profile 1..8) gave the right
mattes at batch 8 but wrong ones (|p| differences up to 1.0 over ~70 % of pixels) at every other batch size.
"""

import functools
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import torch
from jaxtyping import Float16
from torch import Tensor

from open4dgs.masks import MODEL_SIZE, MatteNet, load_birefnet

if TYPE_CHECKING:
    import trtkit

BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()
MatteBackend: TypeAlias = Literal["auto", "torch"]
"""``auto``: the TensorRT engine on the current CUDA device, built on first use, and the torch model wherever the engine
cannot be built or loaded; ``torch``: the torch model only."""
MAX_BATCH: int = 8
"""The engine's batch (``predict_mattes``' default batch)."""
ONNX_OPSET: int = 20
"""ONNX ``DeformConv`` needs opset 19 or later."""
EXPORT_VERSION: int = 1
"""Bump with every change to the exported graph (``_Logits``, ``_deform_conv2d_onnx``): it names the ONNX file."""
DEFAULT_CACHE_DIR: Path = Path(os.environ.get("OPEN4DGS_CACHE_DIR", Path.home() / ".cache" / "open4dgs")) / "birefnet"
"""ONNX files here, engines under ``trt/`` (machine-local)."""


def snapshot_digest(model_dir: Path, cache_dir: Path = DEFAULT_CACHE_DIR) -> str:
    """Identity of a BiRefNet snapshot: the whole contents of its code, config and weight files (read once per file
    version: the digest record under ``cache_dir`` keeps it while the files keep their inode, size and mtime)."""
    from trtkit.trt_builder import files_content_hash

    names: tuple[str, ...] = ("birefnet.py", "BiRefNet_config.py", "config.json", "model.safetensors")
    return files_content_hash([model_dir / name for name in names], cache_dir=cache_dir / "trt")


def onnx_path(model_dir: Path, cache_dir: Path = DEFAULT_CACHE_DIR, model_size: int = MODEL_SIZE) -> Path:
    """Where the ONNX export of this snapshot lives (with its ``.data`` weights sidecar)."""
    digest: str = snapshot_digest(model_dir.expanduser().resolve(), cache_dir)[:12]
    return cache_dir / f"birefnet-{digest}_fp16_{model_size}_b{MAX_BATCH}_op{ONNX_OPSET}_v{EXPORT_VERSION}.onnx"


def engine_config() -> "trtkit.TrtBuildConfig":
    """The TensorRT build settings (part of the engine cache key): the static batch at the static crop size."""
    from trtkit import TrtBuildConfig

    return TrtBuildConfig(max_batch_size=MAX_BATCH, opt_batch_size=MAX_BATCH, builder_optimization_level=3, workspace_gib=8.0)


def _deform_conv2d_onnx(
    input: object,
    weight: object,
    offset: object,
    mask: object,
    bias: object,
    stride_h: int,
    stride_w: int,
    pad_h: int,
    pad_w: int,
    dil_h: int,
    dil_w: int,
    n_weight_grps: int,
    n_offset_grps: int,
    use_mask: bool,
) -> object:
    """``torchvision::deform_conv2d`` as ONNX ``DeformConv`` (same offset layout and modulation mask)."""
    from onnxscript import opset20 as op

    # The exporter passes onnxscript tensors whose dtype (fp16 here) the signature cannot state without narrowing it.
    return op.DeformConv(  # pyrefly: ignore[bad-specialization]
        input,
        weight,
        offset,
        bias,
        # Unmasked deformable convolution has no mask input; torchvision's placeholder is 2D, which DeformConv rejects.
        mask if use_mask else None,
        dilations=[dil_h, dil_w],
        group=n_weight_grps,
        offset_group=n_offset_grps,
        pads=[pad_h, pad_w, pad_h, pad_w],
        strides=[stride_h, stride_w],
    )


class _Logits(torch.nn.Module):
    """The exported graph: BiRefNet's last prediction only."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model: torch.nn.Module = model

    def forward(self, image: Tensor) -> Tensor:
        return self.model(image)[-1]


def export_onnx(model_dir: Path, cache_dir: Path = DEFAULT_CACHE_DIR, model_size: int = MODEL_SIZE) -> Path:
    """Export the snapshot to ONNX once (on the CPU: the dynamo exporter traces with fake tensors); published atomically."""
    from trtkit import export_onnx as export
    from trtkit.artifacts import build_once

    path: Path = onnx_path(model_dir, cache_dir, model_size=model_size)

    def build() -> None:
        export(
            _Logits(load_birefnet(model_dir, torch.device("cpu"))).eval(),
            (torch.zeros((MAX_BATCH, 3, model_size, model_size), dtype=torch.float16),),
            path,
            input_names=["image"],
            output_names=["logits"],
            opset_version=ONNX_OPSET,
            custom_translation_table={torch.ops.torchvision.deform_conv2d.default: _deform_conv2d_onnx},
        )

    return build_once(path, build)


@functools.cache
def register_plugins() -> None:
    """Load TensorRT's plugin library, once per process: the parser maps ``DeformConv`` onto its ``ModulatedDeformConv2d``
    plugin, and an engine holding that plugin deserialises only once the library is registered."""
    try:
        import tensorrt
    except ImportError as error:  # the wrapper is installed (tensorrt_available) but its compiled binding does not load
        raise RuntimeError(f"the TensorRT bindings do not import: {error}") from error

    trt: Any = tensorrt  # the compiled bindings have incomplete stubs (as in trtkit.trt_builder)
    if not trt.init_libnvinfer_plugins(trt.Logger(trt.Logger.WARNING), ""):
        raise RuntimeError("TensorRT's plugin library did not register (the BiRefNet engine needs ModulatedDeformConv2d)")


def build_engine(model_dir: Path, cache_dir: Path = DEFAULT_CACHE_DIR, model_size: int = MODEL_SIZE) -> Path:
    """Export (once) and build (once per machine) the engine; returns its path."""
    from trtkit import ensure_engine

    register_plugins()
    return ensure_engine(export_onnx(model_dir, cache_dir, model_size=model_size), engine_config(), cache_dir=cache_dir / "trt")


class BiRefNetTrt:
    """The engine behind the torch model's call: ``net(x)[-1]`` are the logits of the fp16 crops ``x``, a batch of any
    size (``trtkit.run_chunked`` feeds the static engine ``MAX_BATCH`` crops at a time)."""

    def __init__(self, engine: Path) -> None:
        from trtkit import TensorRtRuntime

        register_plugins()
        self.runtime = TensorRtRuntime(engine)

    def __call__(self, image: Float16[Tensor, "b 3 s s"]) -> list[Tensor]:
        from trtkit import run_chunked

        return [run_chunked(self.runtime, {"image": image.contiguous()})["logits"]]


def load_matte_model(
    model_dir: Path,
    device: torch.device,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    backend: MatteBackend = "auto",
    model_size: int = MODEL_SIZE,
) -> MatteNet:
    """This snapshot's TensorRT engine on the current CUDA device, built on first use; the torch model on ``device``
    with ``backend="torch"``, on another device (trtkit binds an engine to the current one), without TensorRT, or when
    the engine cannot be built or loaded (the reason is printed)."""
    from trtkit import tensorrt_available

    if backend == "torch" or device.type != "cuda" or not tensorrt_available() or device.index not in (None, torch.cuda.current_device()):
        return load_birefnet(model_dir, device)
    try:
        engine: Path = build_engine(model_dir, cache_dir) if model_size == MODEL_SIZE else build_engine(model_dir, cache_dir, model_size=model_size)
        return BiRefNetTrt(engine)
    except BeartypeException:
        raise
    except (RuntimeError, ValueError, OSError) as error:
        print(
            f"[open4dgs] the BiRefNet TensorRT engine failed ({type(error).__name__}: {error}); the mattes run in torch. "
            f"A damaged engine under {cache_dir / 'trt'} can be deleted to rebuild it; --person.matte-backend torch / "
            "--matte-backend torch skips TensorRT."
        )
    # Outside the handler: the exception's traceback, and the engine buffers its frames hold, are gone before torch
    # allocates on the same GPU.
    return load_birefnet(model_dir, device)
