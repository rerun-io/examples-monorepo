from collections.abc import Iterator
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from jaxtyping import UInt8
from numpy import ndarray

pytest.importorskip("loopmap", reason="Requires the monoprior environment")
from loopmap import LoopMapper  # noqa: E402
from loopmap.models.adaptive_stopping import AdaptiveStoppingConfig  # noqa: E402
from loopmap.models.loopmap import LoopMap  # noqa: E402
from loopmap.utils.camera import encoding_to_camera  # noqa: E402

from monopriors.models.multiview.loopmap_kv import LoopMapKvConfig, LoopMapKvStreamer, _align  # noqa: E402
from monopriors.models.multiview.multiview_model import preprocess_images  # noqa: E402


@pytest.fixture
def mapper() -> Iterator[LoopMapper]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            model = LoopMap(
                embed_dim=64, depth=4, num_heads=4, num_register_tokens=2, register_attention_block_indices=(1,), cached_layer_indices=(0, 1, 2, 3)
            )
            model.token_fusion.reset_parameters()
            yield LoopMapper(model, device="cpu", accelerate="off", memory_efficient="off")
    finally:
        torch.set_num_threads(threads)


def frame(i: int) -> UInt8[ndarray, "32 32 3"]:
    return np.random.default_rng(i).integers(256, size=(32, 32, 3), dtype=np.uint8)


@torch.inference_mode()
def test_parity(mapper: LoopMapper) -> None:
    stream = LoopMapKvStreamer(LoopMapKvConfig(device="cpu", input_size=32, loops=2, compute_dtype="float32"), mapper=mapper)
    rgb = frame(0)
    image = preprocess_images([rgb], mode="crop", target_size=32, patch_size=16).images.unsqueeze(0)
    expected = mapper.model(image, AdaptiveStoppingConfig(max_steps=2, cutoff=0.0))
    _, intrinsics = encoding_to_camera(expected.pose_enc, (32, 32))
    intrinsics[..., :2, 2] += 0.5
    result = stream.step(rgb)
    torch.testing.assert_close(result.depth, expected.depth[0, 0], atol=1e-4, rtol=0)
    torch.testing.assert_close(result.intrinsics, intrinsics[0, 0], atol=1e-4, rtol=0)
    assert torch.equal(result.world_T_cam_cv, torch.eye(4))


@pytest.mark.parametrize("anchor", [True, False])
def test_ring(mapper: LoopMapper, anchor: bool) -> None:
    cfg = LoopMapKvConfig(
        device="cpu", input_size=32, max_keyframes=4, loops=2, keyframe_stride=2, keep_anchor=anchor, cast_weights=True, head_dtype="bfloat16"
    )
    stream = LoopMapKvStreamer(cfg, mapper=mapper)
    model = stream.model
    assert model.token_fusion.weight.dtype == torch.float32
    for component in (model.image_encoder, model.aggregator):
        assert all(m.weight.dtype == torch.bfloat16 for m in component.modules() if isinstance(m, torch.nn.Linear))
    previous: list[torch.Tensor] = []
    with patch.object(model.dense_head, "forward", wraps=model.dense_head.forward) as spy:
        for i in range(12):
            result = stream.step(frame(i))
            assert result.depth.dtype == torch.float32
            assert result.window_size_used == min(i + 1, 5)
            buffers = [b for cache in (stream.k_cache, stream.v_cache) for layers in cache for b in layers]
            if i == 0:
                pointers = [b.data_ptr() for b in buffers]
                first = stream.ctx_special_tokens[0, 0].clone()
                assert len(buffers) == 16
            assert [b.data_ptr() for b in buffers] == pointers
            for j, b in enumerate(buffers):
                assert b.shape == (1, 4, 15 if j % 4 == 1 else 35, 16)
                assert b.is_contiguous() and b.dtype == torch.bfloat16
                if i >= 4:
                    slots = b.chunk(5, dim=2)
                    slot = int(anchor) + (i // 2 - 2) % (4 - int(anchor))
                    for idx in range(4):
                        expected = slots[4] if i % 2 == 0 and idx == slot else previous[j].chunk(5, dim=2)[idx]
                        assert torch.equal(slots[idx], expected)
            previous = [b.clone() for b in buffers]
            if i >= 4:
                assert torch.equal(first, stream.ctx_special_tokens[0, 0]) == anchor
        assert [call.kwargs["images"].size(1) for call in spy.call_args_list] == [1] * 12


def test_causal_reset(mapper: LoopMapper) -> None:
    stream = LoopMapKvStreamer(LoopMapKvConfig(device="cpu", input_size=32, loops=1, align_mode="direct", compute_dtype="float32"), mapper=mapper)
    stream.step(frame(0))
    result = stream.step(frame(1))
    snapshot = (result.depth.clone(), result.world_T_cam_cv.clone(), result.intrinsics.clone())
    stream.step(frame(2))
    wide = frame(0)[:16]
    with pytest.raises(ValueError, match="resolution"):
        stream.step(wide)
    stream.reset()
    assert stream.step(frame(0)).frame_index == 0
    replay = stream.step(frame(1))
    stream.step(frame(3))
    for output in (result, replay):
        assert output.sim3_scale == 1.0
        for actual, expected in zip((output.depth, output.world_T_cam_cv, output.intrinsics), snapshot, strict=True):
            assert torch.equal(actual, expected)
    stream.reset()
    assert stream.step(wide).depth.shape == (16, 32)
    stream.close()
    assert not stream.k_cache and stream.active_count == 0


def test_alignment() -> None:
    poses = torch.eye(4).repeat(4, 1, 1)
    depth = torch.ones(2, 2)
    target = poses[:3].double()
    assert _align(poses, target, depth)[2] == 1.0
    poses[:, 0, 3] = torch.arange(4)
    target[:, 1, 3] = torch.arange(3) * 2 + 5
    target[:, :2, :2] = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    pose, scaled, scale = _align(poses, target, depth)
    assert scale == pytest.approx(2.0)
    torch.testing.assert_close(pose[:3, 3], torch.tensor([0.0, 11.0, 0.0]))
    torch.testing.assert_close(scaled, 2 * depth)
    target[:, 2, 2] = -1
    assert torch.linalg.det(_align(poses, target, depth)[0][:3, :3]).item() == pytest.approx(1.0)
    target[:, :3, :3] = 0
    assert torch.equal(_align(poses, target, depth)[0][:3, :3], torch.eye(3))


@pytest.mark.parametrize(
    ("field", "value"), [("loops", 0), ("max_keyframes", 1), ("keyframe_stride", 0), ("patch_size", 0), ("input_size", 0), ("input_size", 17)]
)
def test_validation(field: str, value: int) -> None:
    with pytest.raises(ValueError, match=field):
        replace(LoopMapKvConfig(), **{field: value})


def test_float16_hook_cleanup(mapper: LoopMapper) -> None:
    cfg = LoopMapKvConfig(device="cpu", input_size=32, loops=1, compute_dtype="float16", cast_weights=True, head_dtype="bfloat16")
    stream = LoopMapKvStreamer(cfg, mapper=mapper)
    linears = [m for m in stream.model.image_encoder.modules() if isinstance(m, torch.nn.Linear)]
    projection = stream.model.dense_head.proj
    assert linears and all(m.weight.dtype == torch.float16 and m._forward_pre_hooks for m in linears)
    assert projection._forward_hooks
    stream.step(frame(0))
    result = stream.step(frame(1))
    assert result.depth.dtype == torch.float32
    stream.close()
    assert all(not m._forward_pre_hooks for m in linears)
    assert not projection._forward_hooks
