"""The control branch on a small random model on the CPU, against the recipe of VideoX-Fun written out plainly."""

from typing import Any

import pytest
import torch
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from torch import Tensor

from photo_spin.control import Control, ControlBranch, controlled

PLACES: tuple[int, ...] = (0, 2, 4)
CONFIG: dict[str, Any] = {
    "num_attention_heads": 2, "attention_head_dim": 32, "hidden_size": 48, "num_layers": 6, "num_refiner_layers": 1, "ffn_dim": 64,
    "in_channels": 24, "audio_in_channels": 32, "patch_size": (1, 2, 2), "text_dim": 20, "freq_dim": 16, "time_embed_hidden_dim": 24,
    "time_embed_dim": 12, "rope_freq_dim": 4,
}  # fmt: skip
TEXT, REFERENCE, SOUND, TARGET = 4, 3, 5, 8


@pytest.fixture
def small() -> tuple[Any, ControlBranch, dict[str, Any]]:
    """The transformer with its branch, and the inputs of one step: text, reference picture, sound, video."""
    torch.manual_seed(0)
    transformer: Any = MiniMaxH3Transformer3DModel(**CONFIG).double().eval().requires_grad_(False)
    branch: ControlBranch = ControlBranch(dict(transformer.config), PLACES).double().requires_grad_(False)
    for parameter in [*transformer.parameters(), *branch.parameters()]:
        parameter.normal_(0, 0.2)
    branch.attach(transformer)
    rows: Tensor = torch.arange(TEXT + REFERENCE + SOUND + TARGET)
    inputs: dict[str, Any] = {
        "hidden_states": torch.randn(1, REFERENCE + TARGET, 96).double(),
        "audio_hidden_states": torch.randn(1, SOUND, 32).double(),
        "encoder_hidden_states": torch.randn(1, TEXT, 20).double(),
        "timestep": torch.tensor([0.3, 0.999]).double(),
        "timestep_indices": ((rows >= TEXT) & (rows < TEXT + REFERENCE)).long(),
        "token_tags": torch.tensor([1] * TEXT + [0] * REFERENCE + [2] * SOUND + [0] * TARGET),
        "position_ids": torch.randint(0, 9, (len(rows), 3)).double(),
        "video_indices": torch.cat([rows[TEXT : TEXT + REFERENCE], rows[-TARGET:]]),
        "audio_indices": rows[TEXT + REFERENCE : -TARGET],
        "text_indices": rows[:TEXT],
        "return_dict": False,
    }
    return transformer, branch, inputs


def plain_recipe(transformer: Any, branch: Any, inputs: dict[str, Any], controls: list[Control]) -> Tensor:
    """The whole branch first, then the main blocks with its skips, as in ``minimax_h3_transformer3d_control.py``."""
    seen: list[tuple[Any, ...]] = []
    handle = transformer.transformer_blocks[0].register_forward_pre_hook(lambda _block, args: seen.append(args))
    transformer(**inputs)
    handle.remove()
    packed, *rest = seen[0]
    skips: dict[int, Tensor] = {place: torch.zeros_like(packed) for place in PLACES}
    for control in controls:
        full: Tensor = torch.zeros(REFERENCE + TARGET, 196).double()
        full[REFERENCE:, :96] = control.rows
        stream: Tensor = packed.clone()
        stream[0, inputs["video_indices"]] = branch.control_proj_in(full)
        stream = branch.control_blocks[0].before_proj(stream) + packed
        for place, block in zip(PLACES, branch.control_blocks, strict=True):
            stream = type(transformer.transformer_blocks[0]).forward(block, stream, *rest)
            skip: Tensor = block.after_proj(stream)
            skip[0, inputs["audio_indices"]] = 0
            skips[place] += control.strength * skip
    hidden: Tensor = packed
    for index, block in enumerate(transformer.transformer_blocks):
        hidden = type(block).forward(block, hidden, *rest) + skips.get(index, 0)
    hidden = transformer.proj_out(transformer.norm_out(hidden, rest[0], inputs["timestep_indices"]))
    return hidden[:, inputs["video_indices"]]


def test_two_controls_give_what_the_reference_recipe_gives(small: tuple[Any, ControlBranch, dict[str, Any]]) -> None:
    transformer, branch, inputs = small
    controls: list[Control] = [Control(torch.randn(TARGET, 96).double(), 0.5), Control(torch.randn(TARGET, 96).double(), 0.3)]
    expected: Tensor = plain_recipe(transformer, branch, inputs, controls)
    plain: Tensor = transformer(**inputs)[0]
    with controlled(branch, controls):
        found: Tensor = transformer(**inputs)[0]
    assert (found - expected).norm() / expected.norm() < 1e-9
    assert (found - plain).norm() / plain.norm() > 1e-3


def test_strength_0_and_no_control_change_nothing(small: tuple[Any, ControlBranch, dict[str, Any]]) -> None:
    transformer, branch, inputs = small
    plain: Tensor = transformer(**inputs)[0]
    with controlled(branch, [Control(torch.randn(TARGET, 96).double(), 0.0)]):
        assert torch.equal(transformer(**inputs)[0], plain)
    assert torch.equal(transformer(**inputs)[0], plain)


def test_the_branch_works_only_in_the_first_steps_of_each_video(small: tuple[Any, ControlBranch, dict[str, Any]]) -> None:
    transformer, branch, inputs = small
    plain: Tensor = transformer(**inputs)[0]
    for _ in range(2):
        with controlled(branch, [Control(torch.randn(TARGET, 96).double(), 1.0)], steps=1):
            first, second = transformer(**inputs)[0], transformer(**inputs)[0]
        assert not torch.equal(first, plain) and torch.equal(second, plain)
        assert branch.video_indices is None and branch.audio_indices is None  # on the GPU they would stay there


def interrupted(transformer: Any, branch: ControlBranch, inputs: dict[str, Any]) -> None:
    """A step that Ctrl-C ends in the last block: PyTorch calls no hook after it."""

    def ctrl_c(*_: object) -> None:
        raise KeyboardInterrupt

    handle = transformer.transformer_blocks[-1].register_forward_pre_hook(ctrl_c)
    with pytest.raises(KeyboardInterrupt), controlled(branch, [Control(torch.randn(TARGET, 96).double(), 1.0)]):
        transformer(**inputs)
    handle.remove()


def test_ctrl_c_leaves_no_stream_behind(small: tuple[Any, ControlBranch, dict[str, Any]]) -> None:
    transformer, branch, inputs = small
    interrupted(transformer, branch, inputs)
    assert branch.streams == [] and branch.video_indices is None and branch.audio_indices is None


@pytest.mark.integration
def test_ctrl_c_takes_the_weights_off_the_gpu(small: tuple[Any, ControlBranch, dict[str, Any]]) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    transformer, branch, inputs = small
    transformer.cuda()
    inputs = {name: value.cuda() if isinstance(value, Tensor) else value for name, value in inputs.items()}
    branch.pin()
    with controlled(branch, []):
        transformer(**inputs)  # cuBLAS takes 32 MiB with the first product and keeps them
    before: int = torch.cuda.memory_allocated()
    interrupted(transformer, branch, inputs)
    assert torch.cuda.memory_allocated() == before
    with controlled(branch, [Control(torch.randn(TARGET, 96).double(), 1.0)]):
        transformer(**inputs)
    assert torch.cuda.memory_allocated() == before
