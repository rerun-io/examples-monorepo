"""PromptDA network loading per model type, and the ONNX cache keeping every graph it exported."""

from pathlib import Path

import pytest
import torch

from monopriors.models.depth_completion.prompt_da import load_promptda_network


def _save_upstream_checkpoint(network: torch.nn.Module, path: Path) -> None:
    """Write ``network`` in the upstream PromptDA checkpoint layout (``state_dict`` keys prefixed ``pipeline.``)."""
    torch.save({"state_dict": {f"pipeline.{key}": value for key, value in network.state_dict().items()}}, path)


def test_small_model_type_loads_a_vits_network(tmp_path: Path) -> None:
    """``small`` must build the ViT-S architecture (embed dim 384) and load every weight of its checkpoint.

    catches: the upstream loader building ViT-L for every checkpoint (a ``small`` checkpoint failing to load or loading partly)."""
    from monopriors.third_party.promptda.promptda import PromptDA

    torch.manual_seed(3)
    source: torch.nn.Module = PromptDA(encoder="vits", ckpt_path="/nonexistent/promptda.ckpt")
    checkpoint_path: Path = tmp_path / "model.ckpt"
    _save_upstream_checkpoint(source, checkpoint_path)

    network: torch.nn.Module = load_promptda_network("small", checkpoint_path)

    assert network.pretrained.embed_dim == 384
    loaded: dict[str, torch.Tensor] = network.state_dict()
    for key, value in source.state_dict().items():
        assert torch.equal(loaded[key], value), key


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for the ONNX export")
def test_export_keeps_its_weights_and_repairs_a_graph_without_them(tmp_path: Path) -> None:
    """A fresh export keeps its external-weights sidecar, other sizes' graphs survive it, and a cached graph whose sidecar
    is gone (the old stale sweep deleted it) is exported again instead of being handed to TensorRT.

    catches: the export deleting the .onnx.data it just wrote or another size's graph; a weightless cached graph reused."""
    import onnx

    from monopriors.models.depth_completion.prompt_da_export import export_promptda_onnx

    cache_dir: Path = tmp_path / "cache"
    first: Path = export_promptda_onnx("small", (196, 252), cache_dir=cache_dir)
    second: Path = export_promptda_onnx("small", (196, 266), cache_dir=cache_dir)
    for onnx_path in (first, second):
        # Loading resolves every external initializer: it fails if a sidecar was swept.
        onnx.load(str(onnx_path), load_external_data=True)

    sidecars: list[Path] = [path for path in first.parent.iterdir() if path.name.startswith(first.name) and path != first]
    assert sidecars, "the export wrote no external-weights file; this test needs one"
    for sidecar in sidecars:
        sidecar.unlink()
    assert export_promptda_onnx("small", (196, 252), cache_dir=cache_dir) == first
    onnx.load(str(first), load_external_data=True)
