"""PromptDA ONNX export beside the model-specific runtime adapter."""

from pathlib import Path
from typing import NamedTuple

import torch
from jaxtyping import Float32
from torch import Tensor, nn
from trtkit import files_content_hash

from monopriors.models.depth_completion.base_completion_depth import DEPTH_OUTPUT_NAME, IMAGE_INPUT_NAME, PROMPT_DEPTH_HW, PROMPT_INPUT_NAME
from monopriors.models.depth_completion.prompt_da import DEFAULT_PROMPTDA_CACHE_DIR, ModelType, load_promptda_network, promptda_checkpoint_path

DEFAULT_CACHE_DIR: Path = DEFAULT_PROMPTDA_CACHE_DIR
"""Compatibility name for the PromptDA artifact cache root."""
ONNX_EXPORT_VERSION: int = 6
"""PromptDA export recipe version used in cache identities."""


class ResolvedCheckpoint(NamedTuple):
    """The checkpoint file a graph is exported from, and the identity that names the graph and its engine."""

    path: Path
    """Checkpoint file."""
    identity: str
    """Hugging Face downloads: the snapshot revision (the names production caches already hold); a local file:
    ``sha`` plus 12 hex digits of its content's SHA-256."""


def resolve_checkpoint(model_type: ModelType, checkpoint_path: Path | None, cache_dir: Path = DEFAULT_CACHE_DIR) -> ResolvedCheckpoint:
    """Resolve the checkpoint of ``model_type`` (or the given local file) and its cache identity.

    The identity is chosen where it is known whether the file was downloaded: a local file is keyed by its content
    (trtkit's digest, recorded under ``cache_dir`` so an unchanged file is not reread), never by a directory name.

    Args:
        model_type: PromptDA checkpoint variant.
        checkpoint_path: Local upstream-format checkpoint, or ``None`` for the Hugging Face weights.
        cache_dir: Cache root keeping the content-digest records.

    Returns:
        The file and its identity.
    """
    path: Path = promptda_checkpoint_path(model_type, checkpoint_path)
    if checkpoint_path is None:
        return ResolvedCheckpoint(path=path, identity=_checkpoint_revision(path))
    return ResolvedCheckpoint(path=path, identity=f"sha{files_content_hash([path], cache_dir=cache_dir)[:12]}")


class _FusionBreakerOutputs(nn.Module):
    """Materialize prompt extrema to prevent a miscompiled TensorRT fusion."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model: nn.Module = model

    def forward(
        self,
        image: Float32[Tensor, "b 3 h w"],
        prompt_depth: Float32[Tensor, "b 1 192 256"],
    ) -> tuple[Float32[Tensor, "b 1 h w"], Float32[Tensor, "b 1 1 1"], Float32[Tensor, "b 1 1 1"]]:
        """Return depth plus the prompt range fusion barriers."""
        depth_bchw: Float32[Tensor, "b 1 h w"] = self.model(image, prompt_depth)
        min_val_b: Float32[Tensor, "b 1 1 1"] = prompt_depth.amin(dim=(1, 2, 3), keepdim=True)
        max_val_b: Float32[Tensor, "b 1 1 1"] = prompt_depth.amax(dim=(1, 2, 3), keepdim=True)
        return depth_bchw, min_val_b, max_val_b


def export_promptda_onnx(
    model_type: ModelType = "large",
    image_hw: tuple[int, int] = (756, 1008),
    cache_dir: Path = DEFAULT_CACHE_DIR,
    checkpoint_path: Path | None = None,
) -> Path:
    """Export PromptDA to a cached dynamic-batch ONNX graph.

    Args:
        model_type: PromptDA checkpoint variant.
        image_hw: Static image height and width, both divisible by 14.
        cache_dir: Cache root; the graph is stored below ``onnx``.
        checkpoint_path: Local upstream-format checkpoint (e.g. a distilled student) instead of the Hugging Face weights.

    Returns:
        Existing or newly exported ONNX graph path.
    """
    height, width = image_hw
    if height % 14 != 0 or width % 14 != 0:
        raise ValueError(f"PromptDA image size must be a multiple of the 14px patch size, got {image_hw}.")

    checkpoint: ResolvedCheckpoint = resolve_checkpoint(model_type, checkpoint_path, cache_dir)
    onnx_dir: Path = cache_dir / "onnx"
    onnx_path: Path = onnx_dir / f"promptda-{model_type}_{height}x{width}_v{ONNX_EXPORT_VERSION}_{checkpoint.identity}.onnx"
    if onnx_path.exists() and _external_data_present(onnx_path):
        return onnx_path

    print(f"[prompt-da] exporting ONNX (one-time, may take a minute): {onnx_path.name}")
    model: nn.Module = load_promptda_network(model_type, checkpoint.path).to("cuda")
    wrapper: nn.Module = _FusionBreakerOutputs(model).eval()

    from trtkit import export_onnx

    dummy_image_bchw: Float32[Tensor, "2 3 h w"] = torch.zeros((2, 3, height, width), dtype=torch.float32, device="cuda")
    dummy_prompt_bchw: Float32[Tensor, "2 1 192 256"] = torch.rand(
        (2, 1, *PROMPT_DEPTH_HW), dtype=torch.float32, device="cuda"
    ) + 0.5
    export_onnx(
        wrapper,
        (dummy_image_bchw, dummy_prompt_bchw),
        onnx_path,
        input_names=[IMAGE_INPUT_NAME, PROMPT_INPUT_NAME],
        output_names=[DEPTH_OUTPUT_NAME, "min_val", "max_val"],
        compute_dtype=torch.float16,
        dynamic_batch_max=64,
    )
    del wrapper, model
    torch.cuda.empty_cache()
    return onnx_path


def _external_data_present(onnx_path: Path) -> bool:
    """Whether every external-weights file the graph references exists (the protobuf alone is read, not the weights).

    Exports from before this check could lose their ``<name>.onnx.data`` sidecar to the old stale-file sweep; such a
    graph is exported again instead of failing later in the TensorRT parser.
    """
    import onnx

    model: onnx.ModelProto = onnx.load(str(onnx_path), load_external_data=False)
    locations: set[str] = {entry.value for tensor in model.graph.initializer for entry in tensor.external_data if entry.key == "location"}
    return all((onnx_path.parent / location).is_file() for location in locations)


def _checkpoint_revision(checkpoint_path: Path) -> str:
    """Return the short revision of a Hugging Face snapshot path (``.../snapshots/<revision>/model.ckpt``)."""
    parts: tuple[str, ...] = checkpoint_path.parts
    if "snapshots" in parts:
        return parts[parts.index("snapshots") + 1][:8]
    return f"size{checkpoint_path.stat().st_size}"


__all__ = (
    "DEFAULT_CACHE_DIR",
    "ONNX_EXPORT_VERSION",
    "PROMPT_DEPTH_HW",
    "ResolvedCheckpoint",
    "export_promptda_onnx",
    "resolve_checkpoint",
)
