"""Every upstream name that serve.py and the runtime patch exists, so `patch.object` cannot fail at start."""

import ast

import huggingface_hub
import pytest
import torch.hub
from diffsynth.diffusion.base_pipeline import BasePipeline
from diffsynth.models import minimax_h3_dit
from diffsynth.models.minimax_h3_video_vae import MiniMaxH3VideoVAE
from diffsynth.nvs.video import MiniMaxH3VideoNVSPipeline
from diffsynth.pipelines import minimax_h3_nvs

from viewnext_rerun.studio import space_dir

APP_NAMES: tuple[str, ...] = (
    "_embedding", "_render_gpu", "_window_gpu", "_lift_gpu", "_lift_multi_gpu", "_lift_posed_gpu", "_cache_get", "_cache_put", "_caption_view",
    "watermark", "NVS", "LIFTER", "MULTIVIEW", "MAX_PHOTOS", "MAX_POSED", "IMAGE_LIMIT_MB", "EMBEDDINGS", "DEFAULT_PROMPT", "ADAPTER_FILE", "PROFILE", "STARTUP", "app",
)


def top_level_names(source: str) -> set[str]:
    names: set[str] = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names |= {name.id for target in targets for name in ast.walk(target) if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)}
        elif isinstance(node, ast.ImportFrom):
            names |= {alias.asname or alias.name for alias in node.names}
    return names


@pytest.mark.parametrize("name", APP_NAMES)
def test_the_space_app_defines_the_names_serve_patches(name: str) -> None:
    assert name in top_level_names((space_dir() / "app.py").read_text())


def test_the_space_multiview_has_the_methods_serve_wraps() -> None:
    tree = ast.parse((space_dir() / "viewnext" / "multiview.py").read_text())
    (multiview,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MultiView"]
    assert {"__init__", "reconstruct", "reconstruct_posed"} <= {n.name for n in multiview.body if isinstance(n, ast.FunctionDef)}


@pytest.mark.parametrize(
    ("owner", "name"),
    [
        (huggingface_hub, "hf_hub_download"),
        (huggingface_hub, "snapshot_download"),
        (torch.hub, "load"),
        (MiniMaxH3VideoNVSPipeline, "from_pretrained"),
        (MiniMaxH3VideoNVSPipeline, "to"),
        (BasePipeline, "to"),
        (BasePipeline, "load_models_to_device"),
        (BasePipeline, "vae_output_to_image"),
        (minimax_h3_nvs, "decode_image_latent"),
        (minimax_h3_nvs.MiniMaxH3NVSPipeline, "generate"),
        (minimax_h3_dit, "set_single_sequence_attention"),
        (MiniMaxH3VideoVAE, "tiled_decode"),
        (MiniMaxH3VideoVAE, "_decode_temporal_streaming"),
    ],
)
def test_the_patched_library_names_exist(owner: object, name: str) -> None:
    assert hasattr(owner, name)
