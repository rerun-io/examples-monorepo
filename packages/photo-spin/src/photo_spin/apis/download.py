"""The weights (109 GB) and the example photos, each from a pinned commit."""

import urllib.request
from dataclasses import replace
from pathlib import Path

from minimax_h3.download import TRANSFORMERS, Snapshot, fetch
from simplecv.catalog_layers import atomic_write

REF2V_TURBO: Snapshot = Snapshot(
    "Minimax-h3-Turbo",
    "lightx2v/Minimax-h3-Turbo",
    "ff0edf44b7a96e1b1b4a0c84287dfe9f6a7d133e",
    ("minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors",),
)
"""The LoRA with which Ref2VA draws in 4 steps."""
SOUND_VAE: Snapshot = replace(TRANSFORMERS["ref2va"], patterns=("audio_vae/*",))
"""Encodes the silence that the prompt names."""
BIREFNET: Snapshot = Snapshot(
    "BiRefNet",
    "ZhengPeng7/BiRefNet",
    "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4",
    ("BiRefNet_config.py", "birefnet.py", "config.json", "model.safetensors"),
)
CONTROL: Snapshot = Snapshot(
    "MiniMax-H3-Fun-Controlnet-Union-2.0",
    "alibaba-pai/MiniMax-H3-Fun-Controlnet-Union-2.0",
    "7d2c95de2e351ed6a0b360af45f62daa04c26f88",
    ("MiniMax-H3-Fun-Controlnet-Union-2.0.safetensors",),
)
"""The control branch, with which the video follows a 3D body."""

EXAMPLES: dict[str, str] = {
    "dancer.jpg": "facebookresearch/sam-3d-body/184b11459dd1d14ca2fc037679766d2dc2f91ef7/notebook/images/dancing.jpg",
    "yoga.jpg": "rerun-io/sam3d-body-rerun/343f51a84616082a040a9697aeeb584ddbd0647a/data/example-data/yoga-example.jpg",
    "from-behind.jpg": "roboflow/inference/d47b246a4a211487aafe232d35efbf69bf029a41/tests/inference/models_predictions_tests/assets/person_image.jpg",
    "feet-cut-off.jpg": "hao-ai-lab/FastVideo/3d8ac9d14bd697a89ede8f170cbfbca012a9edcc/assets/images/80s_dance.jpg",
}
"""Example photos on raw.githubusercontent.com: two that work well, one from the back, one that is not full body."""
EXAMPLES_DIR: Path = Path(__file__).resolve().parents[3] / "data" / "examples"


def main() -> None:
    """Fetch the weights and the examples that are missing."""
    fetch("ref2va", [REF2V_TURBO, SOUND_VAE, BIREFNET, CONTROL])
    for name, source in EXAMPLES.items():
        if not (EXAMPLES_DIR / name).is_file():
            with atomic_write(EXAMPLES_DIR / name) as partial:
                urllib.request.urlretrieve(f"https://raw.githubusercontent.com/{source}", partial)
