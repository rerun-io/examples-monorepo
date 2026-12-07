"""PromptDA network loading per model type, local checkpoints keyed by content, and the ONNX cache keeping every graph."""

from pathlib import Path

import pytest
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from monopriors.models.depth_completion.prompt_da import load_promptda_network
from monopriors.models.depth_completion.prompt_da_export import resolve_checkpoint


def _save_upstream_checkpoint(network: torch.nn.Module, path: Path) -> None:
    """Write ``network`` in the upstream PromptDA checkpoint layout (``state_dict`` keys prefixed ``pipeline.``)."""
    torch.save({"state_dict": {f"pipeline.{key}": value for key, value in network.state_dict().items()}}, path)


def test_small_model_type_loads_a_vits_network(tmp_path: Path) -> None:
    """``small`` must build the ViT-S architecture (embed dim 384) and load every weight of its checkpoint."""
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
    is gone (the old stale sweep deleted it) is exported again instead of being handed to TensorRT."""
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


@settings(max_examples=25, suppress_health_check=[HealthCheck.function_scoped_fixture], deadline=None)
@given(first=st.binary(min_size=1, max_size=64), second=st.binary(min_size=1, max_size=64))
def test_local_checkpoint_identity_is_its_content(tmp_path: Path, first: bytes, second: bytes) -> None:
    """Two local checkpoints share an identity (hence an ONNX graph and an engine) only when their bytes are equal."""
    second = (second * (len(first) // len(second) + 1))[: len(first)]  # equal sizes: a size tag would collide
    path_a: Path = tmp_path / "a" / "student.ckpt"
    path_b: Path = tmp_path / "b" / "student.ckpt"
    path_a.parent.mkdir(exist_ok=True)
    path_b.parent.mkdir(exist_ok=True)
    path_a.write_bytes(first)
    path_b.write_bytes(second)

    identity_a: str = resolve_checkpoint("small", path_a, tmp_path / "cache").identity
    identity_b: str = resolve_checkpoint("small", path_b, tmp_path / "cache").identity

    assert (identity_a == identity_b) == (first == second)


def test_local_checkpoints_in_a_snapshots_directory_are_keyed_by_content(tmp_path: Path) -> None:
    """A user path that happens to contain ``snapshots`` is not a Hugging Face download: two files there differ."""
    run_dir: Path = tmp_path / "experiment/snapshots/run"
    run_dir.mkdir(parents=True)
    (run_dir / "a.ckpt").write_bytes(b"weights a")
    (run_dir / "b.ckpt").write_bytes(b"weights b")

    identities: set[str] = {resolve_checkpoint("small", run_dir / name, tmp_path / "cache").identity for name in ("a.ckpt", "b.ckpt")}

    assert len(identities) == 2
    assert all(identity.startswith("sha") for identity in identities)


@pytest.mark.integration
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for the ONNX export")
def test_two_local_checkpoints_keep_both_graphs_and_get_two_engines(tmp_path: Path) -> None:
    """Exporting checkpoint B leaves checkpoint A's graph and weights loadable, and the two engine keys differ."""
    pytest.importorskip("tensorrt", reason="TensorRT bindings live in the CUDA envs")
    import onnx
    from trtkit import TrtBuildConfig, cached_engine_path

    from monopriors.models.depth_completion.prompt_da_export import export_promptda_onnx
    from monopriors.third_party.promptda.promptda import PromptDA

    image_hw: tuple[int, int] = (196, 252)
    onnx_paths: list[Path] = []
    for seed in (5, 6):
        torch.manual_seed(seed)
        checkpoint_path: Path = tmp_path / f"student_{seed}.ckpt"
        _save_upstream_checkpoint(PromptDA(encoder="vits", ckpt_path="/nonexistent/promptda.ckpt"), checkpoint_path)
        onnx_paths.append(export_promptda_onnx("small", image_hw, cache_dir=tmp_path / "cache", checkpoint_path=checkpoint_path))

    assert onnx_paths[0] != onnx_paths[1]
    for onnx_path in onnx_paths:  # both after the second export
        onnx.load(str(onnx_path), load_external_data=True)
    config = TrtBuildConfig(max_batch_size=2, opt_batch_size=2)
    engines: set[Path] = {cached_engine_path(path, config, cache_dir=tmp_path / "trt") for path in onnx_paths}
    assert len(engines) == 2
