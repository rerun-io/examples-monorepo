"""The control branch of MiniMax-H3-Fun-Controlnet-Union-2.0 on the transformer of :mod:`minimax_h3`, attached with hooks.

Ten control blocks run beside main blocks 0, 5, ..., 45. The control stream is the packed sequence with the control video
in the rows of the target video; each control block adds a skip to the output of its main block, except on the sound rows.
The rows of the reference picture get a zero control row, as in ComfyUI. The reference code is VideoX-Fun's
``minimax_h3_transformer3d_control.py``.

Precision: the blocks stay in the file's own bf16, the input projection in float32. Nothing is quantized. The AdaLN
projections (0.5 GB per block) become tables of their few outputs, because the schedule is fixed. They are made with the time
embedding rounded to bf16 *before* the activation: VideoX-Fun does that, and so the control weights were trained with it. The
other order changes the tables by 0.2 % and the first denoising step by 5 %.
"""

import copy
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3TransformerBlock
from jaxtyping import Float
from minimax_h3.weights import GPU
from safetensors.torch import load_file
from torch import Tensor
from trtkit.on_demand import HostSwap

PLACES: tuple[int, ...] = tuple(range(0, 50, 5))
STEPS: int = 1
"""The branch works in this many first steps. The first one decides the turn; later ones pull the clothes and the hair
towards the bare body."""
CONTROL_CHANNELS: int = 49
"""24 of the control video, 1 of an inpaint mask and 24 of the masked video; the last 25 stay zero."""


class TimestepTable(torch.nn.Module):
    """A linear layer that only ever sees a few known inputs, as the table of its outputs.

    The input selects the nearest known one, which is the same one again.
    """

    def __init__(self, inputs: Float[Tensor, "k in"], outputs: Float[Tensor, "k out"]) -> None:
        super().__init__()
        self.register_buffer("inputs", inputs)
        self.register_buffer("outputs", outputs)

    def forward(self, x: Float[Tensor, "t in"]) -> Float[Tensor, "t out"]:
        return self.outputs[torch.cdist(x.float(), self.inputs.float()).argmin(dim=1)]


class ControlBlock(MiniMaxH3TransformerBlock):
    """A main block with the projections in and out of the control stream."""

    def __init__(self, first: bool, **sizes: Any) -> None:
        super().__init__(**sizes)
        hidden: int = sizes["hidden_size"]
        if first:
            self.before_proj = torch.nn.Linear(hidden, hidden)
        self.after_proj = torch.nn.Linear(hidden, hidden)


@dataclass(slots=True)
class Control:
    """One control video."""

    rows: Float[Tensor, "n 96"]
    """The patchified latents of the control video (``minimax_h3.layout.video_tokens``)."""
    strength: float
    """Factor of the skips; 0 still computes the branch."""


@dataclass(slots=True)
class Request:
    """What the branch does in the next video."""

    controls: Sequence[Control] = ()
    """Several run one after the other, each with its own stream, and their skips add up. Empty: the branch is off."""
    steps: int = STEPS


class ControlBranch(torch.nn.Module):
    """The branch; its submodules have the names of the file."""

    def __init__(self, config: dict[str, Any], places: tuple[int, ...] = PLACES) -> None:
        super().__init__()
        names: tuple[str, ...] = ("hidden_size", "num_attention_heads", "attention_head_dim", "ffn_dim", "time_embed_dim", "norm_eps", "qk_norm_eps")
        patch: int = config["patch_size"][0] * config["patch_size"][1] * config["patch_size"][2]
        self.places: tuple[int, ...] = places
        self.control_proj_in = torch.nn.Linear(CONTROL_CHANNELS * patch, config["hidden_size"])
        self.control_blocks = torch.nn.ModuleList(ControlBlock(index == 0, **{name: config[name] for name in names}) for index in range(len(places)))
        self.request: Request = Request()
        self.step: int = 0
        self.streams: list[Tensor] = []
        self.video_indices: Tensor | None = None
        self.audio_indices: Tensor | None = None
        self.swap: HostSwap | None = None

    @property
    def active(self) -> bool:
        return bool(self.request.controls) and self.step <= self.request.steps

    def attach(self, transformer: torch.nn.Module) -> None:
        """Hook the branch to a transformer; register this after ``stream_model``."""
        transformer.register_forward_pre_hook(self._before, with_kwargs=True)
        transformer.register_forward_hook(self.leave_gpu, always_call=True)
        blocks: Any = transformer.transformer_blocks
        blocks[0].register_forward_pre_hook(self._start)
        for index, place in enumerate(self.places):
            blocks[place].register_forward_hook(self._skip(index))

    def pin(self) -> None:
        """Keep the weights in pinned RAM; they visit the GPU as a whole during each forward."""
        self.swap = HostSwap(self, on_device=lambda _t: True, to_device=lambda t: t.to(GPU, non_blocking=True), keep_host_copy=True, pack_pinned=True)
        self.swap.release()

    def leave_gpu(self, *_: object) -> None:
        """Hold nothing on the GPU: after every forward, and after a run that Ctrl-C ended, because PyTorch then calls no hook."""
        self.streams, self.video_indices, self.audio_indices = [], None, None
        if self.swap is not None and not self.swap.released:
            self.swap.release()

    def _before(self, _module: torch.nn.Module, _args: object, inputs: dict[str, Any]) -> None:
        self.step += 1
        self.video_indices, self.audio_indices = inputs["video_indices"], inputs["audio_indices"]
        if self.active and self.swap is not None:
            self.swap.restore()

    def _start(self, _block: torch.nn.Module, args: tuple[Any, ...]) -> None:
        """The control streams at the input of main block 0."""
        self.streams = []
        if not self.active:
            return
        packed: Float[Tensor, "1 s hidden"] = args[0]
        assert self.video_indices is not None
        first: Any = self.control_blocks[0]
        for control in self.request.controls:
            rows: Float[Tensor, "v 196"] = torch.zeros(len(self.video_indices), self.control_proj_in.in_features, device=packed.device)
            rows[len(rows) - len(control.rows) :, : control.rows.shape[1]] = control.rows.to(rows)  # reference rows come first and stay zero
            embedded: Tensor = self.control_proj_in(rows.to(self.control_proj_in.weight.dtype)).to(packed.dtype)
            self.streams.append(first.before_proj(packed.index_copy(1, self.video_indices, embedded[None])) + packed)

    def _skip(self, index: int) -> Callable[..., Tensor | None]:
        def hook(_block: torch.nn.Module, args: tuple[Any, ...], output: Tensor) -> Tensor | None:
            if not self.active:
                return None
            block: Any = self.control_blocks[index]
            for number, control in enumerate(self.request.controls):
                self.streams[number] = block(self.streams[number], *args[1:])
                skip: Float[Tensor, "1 s hidden"] = block.after_proj(self.streams[number])
                skip[:, self.audio_indices] = 0
                output = output + skip * control.strength
            return output

        return hook


@torch.no_grad()
def load_branch(transformer: Any, file: Path, known_times: Float[Tensor, "k"]) -> ControlBranch:
    """The branch with the released weights in pinned RAM, attached to the prepared transformer.

    Args:
        transformer: After ``stream_model``: the hooks of the branch must run between the streamer's.
        file: The released weights.
        known_times: Every time that the transformer sees in a run.

    Raises:
        RuntimeError: If the file and the branch do not have exactly the same tensors.
    """
    weights: dict[str, Tensor] = load_file(file)
    with torch.device("meta"):
        branch: ControlBranch = ControlBranch(dict(transformer.config))
    branch.load_state_dict(weights, strict=True, assign=True)
    branch.requires_grad_(False)
    del weights
    embedder: Any = copy.deepcopy(transformer.time_embedder).to(GPU)
    embedding: Float[Tensor, "k in"] = embedder(transformer.time_proj(known_times.to(GPU)).float())
    seen: Float[Tensor, "k in"] = torch.nn.functional.silu(embedding).cpu()  # what the layers are given
    rounded: Float[Tensor, "k in"] = torch.nn.functional.silu(embedding.to(torch.bfloat16))
    blocks: Any = branch.control_blocks
    for block in blocks:
        linear: Any = block.adaln_proj.linear
        table: Tensor = torch.nn.functional.linear(rounded, linear.weight.to(GPU), linear.bias.to(GPU))
        block.adaln_proj.linear = TimestepTable(seen.clone(), table.cpu())
    branch.pin()
    branch.attach(transformer)
    return branch


@contextmanager
def controlled(branch: ControlBranch, controls: Sequence[Control], steps: int = STEPS) -> Generator[None]:
    """The next video runs with these controls in its first ``steps`` steps."""
    branch.request, branch.step = Request(controls, steps), 0
    try:
        yield
    finally:
        branch.request = Request()
        branch.leave_gpu()
