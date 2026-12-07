"""Prompt Depth Anything model config and backend-neutral predictor."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, TypeAlias

import torch
from jaxtyping import Float32, UInt8
from torch import Tensor, nn
from trtkit import (
    BackendConfig,
    TensorRtBackendConfig,
    TensorRuntime,
    TensorSpec,
    TorchBackendConfig,
    TorchRuntime,
    create_runtime_from_onnx,
)

from monopriors.models.depth_completion.base_completion_depth import (
    DEPTH_OUTPUT_NAME,
    IMAGE_INPUT_NAME,
    PROMPT_DEPTH_HW,
    PROMPT_INPUT_NAME,
    BaseCompletionPredictor,
    preprocess_completion_batch,
)

ModelType: TypeAlias = Literal["large", "small", "small-transparent"]
EncoderName: TypeAlias = Literal["vitl", "vits"]
EnginePrecision: TypeAlias = Literal["fp16", "fp8"]

NAME_TO_HFNAME: dict[ModelType, str] = {
    "large": "depth-anything/prompt-depth-anything-vitl",
    "small": "depth-anything/prompt-depth-anything-vits",
    "small-transparent": "depth-anything/prompt-depth-anything-vits-transparent",
}

MODEL_TYPE_ENCODER: dict[ModelType, EncoderName] = {
    "large": "vitl",
    "small": "vits",
    "small-transparent": "vits",
}
"""DINOv2 backbone each checkpoint variant was trained with; the upstream loader does not infer it."""

DEFAULT_PROMPTDA_CACHE_DIR: Path = Path(os.environ.get("PROMPTDA_TRT_CACHE", "~/.cache/prompt-da")).expanduser()
"""Cache root for portable PromptDA ONNX graphs and machine-local engines."""


def promptda_checkpoint_path(model_type: ModelType, checkpoint_path: Path | None = None) -> Path:
    """Return the checkpoint file a PromptDA network loads.

    Args:
        model_type: Checkpoint variant; picks the Hugging Face weights when no local file is given.
        checkpoint_path: Local upstream-format checkpoint, for example a distilled student; it must match
            ``model_type``'s architecture.

    Returns:
        The local file, or the cached Hugging Face download of ``model_type``.
    """
    if checkpoint_path is not None:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"PromptDA checkpoint not found: {checkpoint_path}")
        return checkpoint_path
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=NAME_TO_HFNAME[model_type], repo_type="model", filename="model.ckpt"))


def load_promptda_network(model_type: ModelType, checkpoint_path: Path) -> nn.Module:
    """Build the PromptDA network of ``model_type`` on the CPU and load its weights.

    Args:
        model_type: Checkpoint variant; selects the DINOv2 backbone (ViT-L or ViT-S).
        checkpoint_path: Upstream-format checkpoint file (``{"state_dict": {"pipeline.<key>": ...}}``).

    Returns:
        The network in eval mode; loading fails on any missing or mis-shaped weight.
    """
    from monopriors.third_party.promptda.promptda import PromptDA

    return PromptDA(encoder=MODEL_TYPE_ENCODER[model_type], ckpt_path=str(checkpoint_path)).eval()


def ensure_multiple_of(x: float, multiple_of: int = 14) -> int:
    """Round a size down to the nearest model patch multiple.

    Args:
        x: Size to align.
        multiple_of: Required alignment.

    Returns:
        Largest aligned integer no greater than ``x``.
    """
    return int(x // multiple_of * multiple_of)


def network_image_hw(capture_hw: tuple[int, int], max_image_size: int) -> tuple[int, int]:
    """Scale a capture to the PromptDA limit and align both sides to 14.

    Args:
        capture_hw: Capture height and width.
        max_image_size: Longest allowed network side.

    Returns:
        Network height and width, each divisible by 14.
    """
    height, width = capture_hw
    longest: int = max(height, width)
    if longest > max_image_size:
        # Integer arithmetic: the float scale 672 / 1920 gave 1440 * 0.35 = 503.99..., which floored to 490, not 504.
        height, width = height * max_image_size // longest, width * max_image_size // longest
    return height // 14 * 14, width // 14 * 14


@dataclass(frozen=True, slots=True)
class PromptDAConfig:
    """Prompt Depth Anything model and runtime configuration."""

    model_type: ModelType = "large"
    """PromptDA checkpoint variant."""
    backend: BackendConfig = field(default_factory=TorchBackendConfig)
    """Backend running the network: torch, ONNX Runtime CUDA, or TensorRT."""
    image_height: int = 756
    """Static network image height; must be divisible by 14."""
    image_width: int = 1008
    """Static network image width; must be divisible by 14."""
    cache_dir: Path = field(default_factory=lambda: DEFAULT_PROMPTDA_CACHE_DIR)
    """Portable ONNX cache root; TensorRT uses the backend's engine cache."""
    checkpoint_path: Path | None = None
    """Local upstream-format checkpoint (e.g. a distilled ViT-S student, with ``model_type="small"``) replacing the
    Hugging Face weights; its content hash names the cached ONNX graph and engine."""
    precision: EnginePrecision = "fp16"
    """TensorRT engine precision: ``fp16`` (the export as is) or ``fp8`` (FP8 ViT linears and attention, head fp16;
    needs ``calibration_path``). The torch backend runs fp16/fp32 only."""
    calibration_path: Path | None = None
    """Activation maxima for ``precision="fp8"``: a ``prompt_da_quantize`` calibration recording of the same checkpoint
    and network size (refused otherwise); its content hash names the quantised graph and engine."""

    def setup(self) -> "PromptDAPredictor":
        """Build the selected runtime and return a ready predictor."""
        image_hw: tuple[int, int] = (self.image_height, self.image_width)
        image_spec = TensorSpec(IMAGE_INPUT_NAME, (3, *image_hw), torch.float32)
        prompt_spec = TensorSpec(PROMPT_INPUT_NAME, (1, *PROMPT_DEPTH_HW), torch.float32)
        depth_spec = TensorSpec(DEPTH_OUTPUT_NAME, (1, *image_hw), torch.float32)
        if self.precision == "fp8" and not isinstance(self.backend, TensorRtBackendConfig):
            raise ValueError("precision='fp8' needs the TensorRT backend.")
        if self.precision == "fp8" and self.calibration_path is None:
            raise ValueError("precision='fp8' needs a calibration_path (tools/promptda_calibrate.py writes one).")
        if isinstance(self.backend, TorchBackendConfig):
            model: nn.Module = load_promptda_network(self.model_type, promptda_checkpoint_path(self.model_type, self.checkpoint_path)).to("cuda")
            runtime: TensorRuntime = TorchRuntime(
                model,
                input_specs=(image_spec, prompt_spec),
                output_specs=(depth_spec,),
                max_batch_size=self.backend.max_batch_size,
                autocast_dtype=self.backend.autocast_dtype,
            )
        else:
            from monopriors.models.depth_completion.prompt_da_export import export_promptda_onnx, resolve_checkpoint

            onnx_path: Path = export_promptda_onnx(
                model_type=self.model_type, image_hw=image_hw, cache_dir=self.cache_dir, checkpoint_path=self.checkpoint_path
            )
            if self.precision == "fp8" and self.calibration_path is not None:
                from monopriors.models.depth_completion.prompt_da_quantize import quantize_promptda_onnx

                identity: str = resolve_checkpoint(self.model_type, self.checkpoint_path, self.cache_dir).identity
                onnx_path = quantize_promptda_onnx(onnx_path, self.calibration_path, identity, image_hw)
            runtime = create_runtime_from_onnx(onnx_path, self.backend)
        return PromptDAPredictor(runtime=runtime)


class PromptDAPredictor(BaseCompletionPredictor):
    """PromptDA completion through the shared batched GPU tensor contract."""


def preprocess_batch(
    rgb_bhwc: UInt8[Tensor, "b h w 3"],
    prompt_depth_bhw: Float32[Tensor, "b 192 256"],
    image_hw: tuple[int, int],
) -> tuple[Float32[Tensor, "b 3 nh nw"], Float32[Tensor, "b 1 192 256"]]:
    """Compatibility wrapper that retains the historical host-to-CUDA move."""
    return preprocess_completion_batch(
        rgb_bhwc.to("cuda", non_blocking=True),
        prompt_depth_bhw.to("cuda", non_blocking=True),
        image_hw,
    )


class PromptDATrtPredictor(PromptDAPredictor):
    """Compatibility constructor for a TensorRT PromptDA predictor."""

    def __init__(
        self,
        model_type: ModelType = "large",
        image_hw: tuple[int, int] = (756, 1008),
        batch_size: int = 8,
        cache_dir: Path = DEFAULT_PROMPTDA_CACHE_DIR,
        checkpoint_path: Path | None = None,
        precision: EnginePrecision = "fp16",
        calibration_path: Path | None = None,
    ) -> None:
        """Build or load the historical dynamic-batch TensorRT runtime.

        Args:
            model_type: PromptDA checkpoint variant.
            image_hw: Static network image height and width.
            batch_size: TensorRT profile maximum and optimum batch.
            cache_dir: PromptDA ONNX and engine cache root.
            checkpoint_path: Local upstream-format checkpoint replacing the Hugging Face weights of ``model_type``.
            precision: Engine precision, ``fp16`` or ``fp8`` (needs ``calibration_path``).
            calibration_path: Calibration recording for the FP8 engine.
        """
        configured: PromptDAPredictor = PromptDAConfig(
            model_type=model_type,
            backend=TensorRtBackendConfig(
                max_batch_size=batch_size,
                opt_batch_size=batch_size,
                cache_dir=cache_dir / "trt",
            ),
            image_height=image_hw[0],
            image_width=image_hw[1],
            cache_dir=cache_dir,
            checkpoint_path=checkpoint_path,
            precision=precision,
            calibration_path=calibration_path,
        ).setup()
        super().__init__(configured.runtime)


class PromptDATorchPredictor(PromptDAPredictor):
    """Compatibility constructor for an eager fp32 PromptDA predictor."""

    def __init__(
        self,
        model_type: ModelType = "large",
        image_hw: tuple[int, int] = (756, 1008),
    ) -> None:
        """Load the historical eager PromptDA baseline.

        Args:
            model_type: PromptDA checkpoint variant.
            image_hw: Static network image height and width.
        """
        configured: PromptDAPredictor = PromptDAConfig(
            model_type=model_type,
            backend=TorchBackendConfig(autocast="fp32"),
            image_height=image_hw[0],
            image_width=image_hw[1],
        ).setup()
        super().__init__(configured.runtime)


__all__ = (
    "DEFAULT_PROMPTDA_CACHE_DIR",
    "MODEL_TYPE_ENCODER",
    "EncoderName",
    "EnginePrecision",
    "ModelType",
    "NAME_TO_HFNAME",
    "PromptDAConfig",
    "PromptDAPredictor",
    "PromptDATorchPredictor",
    "PromptDATrtPredictor",
    "ensure_multiple_of",
    "load_promptda_network",
    "network_image_hw",
    "preprocess_batch",
    "promptda_checkpoint_path",
)
