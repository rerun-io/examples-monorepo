"""What the prompt encoder reads. Needs H3's tokenizer and processor (22 MB)."""

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep
from diffusers.modular_pipelines.minimax_h3.references import MiniMaxH3AudioReference, MiniMaxH3ImageReference
from PIL import Image
from transformers import AutoTokenizer, Qwen3VLProcessor

from minimax_h3.model import present

pytestmark = pytest.mark.integration


def readers() -> tuple[Any, Any]:
    folder: Path = Path(os.environ.get("H3_MODELS", "")) / "MiniMax-H3"
    if not (folder / "tokenizer").is_dir():
        pytest.skip("needs $H3_MODELS/MiniMax-H3/{tokenizer,processor}")
    return AutoTokenizer.from_pretrained(folder / "tokenizer"), Qwen3VLProcessor.from_pretrained(folder / "processor")


def test_the_labels_and_vision_tokens_are_h3s() -> None:
    tokenizer, processor = readers()
    ids, tags, pixels = present(tokenizer, processor, "", [np.zeros((704, 1280, 3), dtype=np.uint8)], None)
    assert ids[:7] == [21604, 3826, 220, 16, 26818, 220, 151652]  # "<Picture 1>: ", then the start of the picture
    assert len(ids) == 6 + 1 + 40 * 22 + 1 and ids[-1] == 151653
    assert tags[:6].tolist() == [1] * 6 and not tags[6:].any()  # text, then the picture, which counts as video
    assert set(pixels) == {"pixel_values", "image_grid_thw"}

    ids, _, _ = present(tokenizer, processor, "Go.", [], np.zeros((22, 480, 832, 3), dtype=np.uint8))
    assert tokenizer.decode(ids[: ids.index(151652)]) == "<Video 1>: <0.2 seconds>"  # frames 0 and 12, one pair
    assert ids.count(151656) == 15 * 26 and tokenizer.decode(ids[-2:]) == "Go."


def test_a_sound_is_only_a_label_after_the_pictures() -> None:
    """photo-spin's request: one picture, one silent sound. The same ids and tags as diffusers' own presentation."""
    tokenizer, processor = readers()
    picture: np.ndarray = np.zeros((1344, 768, 3), dtype=np.uint8)
    ids, tags, _ = present(tokenizer, processor, "Turn.", [picture], None, sounds=1)
    references = [MiniMaxH3ImageReference(Image.fromarray(picture)), MiniMaxH3AudioReference(torch.zeros(2, 100))]
    expected_ids, expected_tags = MiniMaxH3Ref2VATextEncoderStep._build_presentation(tokenizer, "Turn.", references, [24 * 42], [], [])
    assert ids == expected_ids and tags.tolist() == expected_tags
    assert tokenizer.decode(ids[ids.index(151653) + 1 :]) == "<Audio 1>: Turn."
