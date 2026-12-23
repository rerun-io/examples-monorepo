from collections import deque
from functools import partial
from pathlib import Path
from typing import Literal
from unittest.mock import Mock

import numpy as np
import pytest
import torch

pytest.importorskip("loopmap", reason="requires monoprior-dev")
from loopmap import LoopMapper  # noqa: E402
from loopmap.models.layers.attention import LinearKMaskedBias  # noqa: E402
from loopmap.models.loopmap import LoopMap  # noqa: E402

from monopriors.models.multiview import loopmap_trt as trt  # noqa: E402
from monopriors.models.multiview.multiview_model import preprocess_images  # noqa: E402


@pytest.fixture
def model() -> LoopMap:
    torch.manual_seed(42)
    return (
        LoopMap(embed_dim=64, depth=4, num_heads=4, num_register_tokens=2, register_attention_block_indices=(1,), cached_layer_indices=(0, 1, 2, 3))
        .eval()
        .requires_grad_(False)
    )


def test_bake_masked_linears_parity(model: LoopMap) -> None:
    images = torch.rand(1, 2, 3, 32, 32)
    baked = trt.bake_masked_linears(model)
    assert any(isinstance(m, LinearKMaskedBias) for m in model.modules())
    assert not any(isinstance(m, LinearKMaskedBias) for m in baked.modules())
    expected, actual = model(images), baked(images)
    torch.testing.assert_close(actual.pose_enc, expected.pose_enc, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual.depth, expected.depth, atol=1e-5, rtol=1e-5)


def test_adapters_parity(model: LoopMap) -> None:
    images = torch.rand(1, 2, 3, 32, 32)
    patches = trt.ImageEncoderAdapter(model.image_encoder)(images[0])
    torch.testing.assert_close(patches, model.image_encoder(images), atol=1e-5, rtol=1e-5)
    tokens = torch.cat([model.special_tokens(1, 2), patches], 1)[None]
    layers = trt.AggregatorPassAdapter(model.aggregator, (2, 2), images.device)(tokens)
    expected = model.aggregator(tokens, (2, 2))
    torch.testing.assert_close(layers, tuple(expected), atol=1e-5, rtol=1e-5)
    pose, depth = model.decode_refinement(images, expected, 3)
    torch.testing.assert_close(trt.CameraHeadAdapter(model.camera_head)(layers[-1][:, :, :3]), pose, atol=1e-5, rtol=1e-5)
    fp32_cam = trt._Fp32CameraHeadRuntime(model.camera_head, (1, 2, 3, 128), torch.device("cpu"), use_cuda_graph=False)
    torch.testing.assert_close(fp32_cam({"special_tokens": layers[-1][:, :, :3]})["pose_enc"], pose, atol=1e-5, rtol=1e-5)
    fp32_cam.close()
    torch.testing.assert_close(trt.DenseHeadAdapter(model.dense_head, 32, 32, 3)(*layers), depth, atol=1e-5, rtol=1e-5)


def test_calibration_observer_and_rrd_roundtrip(model: LoopMap, tmp_path: Path) -> None:
    with trt.LoopMapActivationObserver(model) as observer:
        model(torch.rand(1, 2, 3, 32, 32))
    assert all(not m._forward_pre_hooks and "compute_attention" not in vars(m) for m in model.modules())
    cal = observer.to_calibration("tiny")
    assert "aggregator.frame_blocks.0.attn.qkv" in cal.input_amax
    assert "dense_head.projects.0" in cal.input_amax
    assert len(cal.attention_amax) == 24 + 8 + 4
    path = tmp_path / "ranges.rrd"
    trt.write_loopmap_calibration(path, cal)
    assert trt.read_loopmap_calibration(path) == cal


def test_onnx_export_and_qdq_plan(model: LoopMap, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import onnx
    from trtkit.onnx_export import export_onnx
    from trtkit.onnx_qdq import Fp8Attention, Fp8Linear, KeepPrecision, Nvfp4Linear, quantize_qdq

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    images = torch.rand(1, 2, 3, 32, 32)
    with trt.LoopMapActivationObserver(model) as observer:
        model(images)
    cal = observer.to_calibration("tiny")
    config = trt.LoopMapTrtConfig(fp8_tail_blocks=2, bf16_tail_blocks=1)
    for component, adapter, x, count in [
        ("aggregator", trt.AggregatorPassAdapter(model.aggregator, (2, 2), images.device), torch.rand(1, 2, 7, 64), 8),
        ("image_encoder", trt.ImageEncoderAdapter(model.image_encoder), images[:, 0], 24),
    ]:
        path = tmp_path / f"{component}.onnx"
        export_onnx(
            trt.bake_masked_linears(adapter),
            (x,),
            path,
            input_names=["x"],
            output_names=["patches"] if count == 24 else [f"c{i}" for i in range(4)],
            opset_version=23,
            # Without BF16 autocast, folding transposes removes the weight names trtkit needs.
            export_fn=partial(torch.onnx.export, optimize=False),
        )
        graph = onnx.load(path)
        plan = trt.build_qdq_plan(component, graph, cal, config)
        assert len(plan.attention) == count and all(isinstance(a, Fp8Attention) for a in plan.attention)
        assert any(isinstance(p, Nvfp4Linear) for p in plan.modules.values())
        if count == 8:
            for block in ("frame_blocks", "inter_frame_blocks"):
                assert isinstance(plan.modules[f"agg.{block}.2.attn.qkv"], Fp8Linear)
                assert isinstance(plan.modules[f"agg.{block}.3.attn.qkv"], KeepPrecision)
            mlp_only_plan = trt.build_qdq_plan(
                component, graph, cal, trt.LoopMapTrtConfig(precision="nvfp4", nvfp4_mlp_only=True, fp8_head_blocks=1)
            )
            assert isinstance(mlp_only_plan.modules["agg.frame_blocks.0.mlp.fc1"], Fp8Linear)
            assert isinstance(mlp_only_plan.modules["agg.frame_blocks.1.attn.qkv"], Fp8Linear)
            assert isinstance(mlp_only_plan.modules["agg.frame_blocks.1.mlp.fc1"], Nvfp4Linear)
        else:
            fp8_enc_plan = trt.build_qdq_plan(component, graph, cal, trt.LoopMapTrtConfig(precision="nvfp4", encoder_precision="fp8"))
            assert all(isinstance(p, Fp8Linear) for p in fp8_enc_plan.modules.values())
        quantize_qdq(graph, plan)
        ops = [node.op_type for node in graph.graph.node]
        assert ops.count("Attention") == count and "QuantizeLinear" in ops
        onnx.checker.check_model(graph)


@pytest.mark.parametrize("mode", ["crop", "pad"])
@pytest.mark.parametrize("shape", [(48, 80), (80, 48), (64, 64)])
def test_preprocess_rgb_gpu_parity(mode: Literal["crop", "pad"], shape: tuple[int, int]) -> None:
    rgb = np.random.default_rng(0).integers(256, size=(*shape, 3), dtype=np.uint8)
    expected = preprocess_images([rgb], mode=mode, target_size=32, patch_size=16).images
    actual = trt.preprocess_rgb_gpu(rgb, mode=mode, target_size=32, patch_size=16, device=torch.device("cpu"))
    torch.testing.assert_close(actual[0], expected, atol=0.04, rtol=0)
    assert (actual[0] - expected).abs().mean() < 0.003


def test_streamer_lifecycle_with_injected_runtimes(model: LoopMap) -> None:
    for kwargs in (
        dict(window_size=1),
        dict(loops=0),
        dict(input_size=15),
        dict(patch_size=0),
        dict(dpt_views=1),
        dict(fp8_tail_blocks=25),
        dict(bf16_tail_blocks=-1),
        dict(builder_optimization_level=6),
        dict(window_size=4, window_offsets=(-4, -2, 0)),
        dict(window_size=4, window_offsets=(-4, -2, -1, -1)),
        dict(align_recency_decay=-0.1),
    ):
        with pytest.raises(ValueError):
            trt.LoopMapTrtConfig(**kwargs)
    cfg = trt.LoopMapTrtConfig(window_size=4, loops=2, dpt_views=2, input_size=32, device="cpu")
    agg = trt.AggregatorPassAdapter(model.aggregator, (2, 2), torch.device("cpu"))
    dense = trt.DenseHeadAdapter(model.dense_head, 32, 32, 3)
    runtimes = {
        "encoder": Mock(side_effect=lambda x: {"patches": model.image_encoder(x["images"][None])}),
        "aggregator": Mock(side_effect=lambda x: {f"c{i}": c for i, c in enumerate(agg(x["tokens"]))}),
        "camera_head": Mock(side_effect=lambda x: {"pose_enc": trt.CameraHeadAdapter(model.camera_head)(x["special_tokens"])}),
        "dense_head": Mock(side_effect=lambda x: {"depth": dense(*x.values())}),
    }
    mapper = LoopMapper(model, device="cpu", accelerate="off", memory_efficient="off")
    stream = trt.LoopMapTrtStreamer(cfg, mapper=mapper, runtimes=runtimes)
    for i in range(8):
        result = stream.step(np.full((32, 32, 3), i, dtype=np.uint8))
        assert result.frame_index == i and result.window_size_used == min(i + 1, 4)
        assert torch.isfinite(result.depth).all() and result.depth.shape == (32, 32)
        for key, rt in runtimes.items():
            assert rt.call_count == max(i - 2, 0) * (2 if key == "aggregator" else 1)
    assert all(call.args[0]["c0"].shape[1] == 2 for call in runtimes["dense_head"].call_args_list)
    stream.reset()
    assert stream.runtimes is runtimes and not stream.window and not stream.overlap and stream.frame_index == 0
    stream.close()
    for rt in runtimes.values():
        rt.close.assert_called_once()


def test_alignment_uses_all_centers_and_only_trailing_depth() -> None:
    poses = torch.eye(4).repeat(4, 1, 1)
    poses[:, 0, 3] = torch.arange(4)
    previous = poses[:3].clone()
    previous[:, 0, 3] = torch.tensor([3.0, 2.0, 4.0])
    overlap = deque((pose, torch.full((16, 16), depth)) for pose, depth in zip(previous, [9.0, 9.0, 2.0], strict=True))
    aligned, depth, scale = trt._align_trt(poses, torch.ones(2, 16, 16), overlap)
    assert scale == 2.0 and aligned[0, 3] == 7.0
    torch.testing.assert_close(depth, torch.full_like(depth, 2.0))
    weighted = trt._align_pose_cpu(poses, list(previous), 2.0, weights=[0.0, 0.0, 1.0])
    assert weighted[0, 3].item() == pytest.approx(6.0)


@pytest.mark.parametrize("axis", [0.0, -1.0])
def test_alignment_preserves_proper_rotation(axis: float, monkeypatch: pytest.MonkeyPatch) -> None:
    poses = torch.eye(4).repeat(2, 1, 1)
    previous = torch.eye(4)
    previous[2, 2] = axis
    depths = torch.ones(2, 16, 16)
    # Even a singular cross matrix yields orthogonal SVD factors. Force the zero branch explicitly.
    with monkeypatch.context() as patch:
        if axis == 0.0:
            patch.setattr(torch.linalg, "det", lambda matrix: matrix.new_zeros(()))
        aligned, _, _ = trt._align_trt(poses, depths, deque([(previous, depths[0])]))
    rotation = aligned[:3, :3]
    torch.testing.assert_close(rotation.T @ rotation, torch.eye(3))
    torch.testing.assert_close(torch.linalg.det(rotation), torch.tensor(1.0))
