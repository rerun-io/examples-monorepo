from pathlib import Path

import numpy as np
import pycolmap
import pytest
import torch

from colsfm.raco_export import BatchedLightGlue, CusfmLightGlue, ExportConfig


@pytest.mark.integration
@torch.inference_mode()
def test_batched_matches_independent_lightglue_pairs() -> None:
    if not (Path(torch.hub.get_dir()) / "checkpoints/raco_aliked_lightglue.pth").exists():
        pytest.skip("RaCo LightGlue+ weights absent")
    generator = torch.Generator().manual_seed(32)
    points = torch.rand(2, 128, 2, generator=generator)
    descriptors = torch.nn.functional.normalize(torch.randn(2, 128, 128, generator=generator), dim=-1)
    inputs = (points, points.flip(1), descriptors, descriptors.flip(1))
    reference = CusfmLightGlue(ExportConfig()).eval()
    matcher = BatchedLightGlue(ExportConfig()).eval()
    indices, scores = matcher(*inputs)
    assert torch.isfinite(scores).all()
    for i in range(2):
        expected, confidence = reference(*(arg[i : i + 1] for arg in inputs))
        keep = confidence > 0.3
        assert keep.any()
        torch.testing.assert_close(indices[i, keep], expected[keep, 0])
        torch.testing.assert_close(scores[i], confidence, atol=1e-4, rtol=1e-4)


@pytest.mark.integration
@torch.inference_mode()
def test_tensorrt_parity_on_raco_features() -> None:
    import os

    from colsfm.features import ImageFeatures, ResidentFeatureCache
    from colsfm.matching import MatchingOptions, verifier_inputs
    from colsfm.matching_raco_batched import GpuFeatureCache, batched_runtime, match_chunks

    path = Path(os.environ.get("COLSFM_RACO_DATABASE", ""))
    if not path.is_file() or not torch.cuda.is_available():
        pytest.skip("Requires CUDA and COLSFM_RACO_DATABASE with extracted features")
    with pycolmap.Database.open(path) as database:
        cameras, _ = verifier_inputs(database)
        ids = sorted(cameras)[:4]
        store = ResidentFeatureCache()
        for i in ids:
            descriptors = torch.nn.functional.normalize(torch.from_numpy(database.read_descriptors(i).to_float().data), dim=-1).half()
            store.images[i] = ImageFeatures(database.read_keypoints(i)[:, :2], descriptors, np.zeros(len(descriptors), np.float32))
        cache = GpuFeatureCache("lightglue", ids, cameras, store)
        pairs = [(ids[0], ids[1]), (ids[2], ids[3])]
        options = MatchingOptions(backend="hybrid")
        with batched_runtime() as runtime:
            batch = next(match_chunks(pairs, cache, options, {}, runtime))
            for pair, result in zip(pairs, batch, strict=True):
                single = next(match_chunks([pair], cache, options, {}, runtime))[0]
                expected = set(map(tuple, single.matches))
                assert expected
                assert len(expected.symmetric_difference(map(tuple, result.matches))) <= max(2, len(expected) * 0.01)


def test_dense_assignment_separates_pairs_and_removes_nonmutual_matches() -> None:
    from colsfm.raco_export import dense_assignment

    probabilities = torch.tensor([[[0.8, 0.6], [0.2, 0.1]], [[0.1, 0.4], [0.7, 0.2]]])
    indices, scores = dense_assignment(probabilities.log(), 0.1)
    assert indices.tolist() == [[0, 0], [1, 0]]
    torch.testing.assert_close(scores, torch.tensor([[0.8, 0.0], [0.7, 0.4]]))


def test_gpu_feature_cache_budget_bounds_large_captures() -> None:
    """GPU LRU slot count stays bounded by a fixed VRAM ceiling even on 18.6k- and 55k-image captures."""
    from colsfm.matching_raco_batched import HIGH_ROLL_TOP_K, MAX_GPU_FEATURE_CACHE_BYTES, MIN_GPU_FEATURE_SLOTS, gpu_feature_cache_slots

    slot_bytes = 2048 * (128 * 2 + 3 * 4) + 8
    for free in (28 << 30, 120 << 30):
        assert gpu_feature_cache_slots(55_000, 2048, 3, free) == MAX_GPU_FEATURE_CACHE_BYTES // slot_bytes
    assert gpu_feature_cache_slots(55_000, 2048, 3, 8 << 30) == (2 << 30) // slot_bytes
    slots_18k = gpu_feature_cache_slots(18_582, 2048, 3, 120 << 30)
    slots_55k = gpu_feature_cache_slots(55_000, 2048, 3, 120 << 30)
    assert slots_18k == slots_55k < 8_000
    # Tiny budget still keeps at least one mini-batch of slots.
    assert gpu_feature_cache_slots(1_000, 2048, 3, 4 << 20) == MIN_GPU_FEATURE_SLOTS
    # LightGlue+ top-K=512 slots are ~4x smaller than full 2048-point guided slots.
    assert gpu_feature_cache_slots(55_000, HIGH_ROLL_TOP_K, 2, 120 << 30) > 3 * slots_55k


def test_gpu_feature_cache_lru_eviction_preserves_exact_matches(tmp_path: Path) -> None:
    """Heavy LRU eviction produces bit-identical guided matches to an unbounded cache."""
    from colsfm.features import ImageFeatures, ResidentFeatureCache
    from colsfm.matching import MatchingOptions
    from colsfm.matching_raco_batched import GpuFeatureCache, match_chunks

    rng = np.random.default_rng(17)
    gen = torch.Generator().manual_seed(17)
    base_desc = torch.nn.functional.normalize(torch.randn(16, 128, generator=gen), dim=-1).half()
    base_xy = rng.uniform(100.0, 500.0, (16, 2)).astype(np.float32)

    cameras: dict[int, pycolmap.Camera] = {}
    poses: dict[int, pycolmap.Rigid3d] = {}
    store = ResidentFeatureCache()
    ids = list(range(1, 11))
    for idx, image_id in enumerate(ids):
        cameras[image_id] = pycolmap.Camera.create_from_model_name(image_id, "PINHOLE", 400.0, 640, 480)
        poses[image_id] = pycolmap.Rigid3d(pycolmap.Rotation3d(), np.array([0.05 * idx, 0.0, 0.0]))
        perm = rng.permutation(16)
        # Varying keypoint counts verify evicted slot tails are cleanly zeroed on reuse.
        n = 16 if idx % 2 == 0 else 12
        kept = perm[:n]
        store.images[image_id] = ImageFeatures(
            keypoints_xy=base_xy[kept].copy(),
            descriptors_fp16=base_desc[kept].contiguous().clone(),
            scores=np.linspace(1.0, 0.1, n, dtype=np.float32),
        )
    pairs = [(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, min(len(ids), i + 4))]
    options = MatchingOptions(backend="hybrid")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    full_cache = GpuFeatureCache("guided", ids, cameras, store, capacity=len(ids), device=device)
    tiny_cache = GpuFeatureCache("guided", ids, cameras, store, capacity=4, device=device)

    full_matches = {item.pair: item.matches for chunk in match_chunks(pairs, full_cache, options, poses, None) for item in chunk}
    tiny_matches = {item.pair: item.matches for chunk in match_chunks(pairs, tiny_cache, options, poses, None) for item in chunk}

    assert full_cache.evictions == 0
    assert tiny_cache.evictions > 0
    assert any(len(m) > 0 for m in full_matches.values())
    assert set(full_matches) == set(tiny_matches)
    for pair in pairs:
        np.testing.assert_array_equal(tiny_matches[pair], full_matches[pair])


def test_hybrid_anchor_dispatch(tmp_path: Path) -> None:
    from unittest.mock import MagicMock, patch

    from colsfm import matching_raco_batched as resident
    from colsfm.features import ResidentFeatureCache
    from colsfm.frames_meta import KeyframeMeta
    from colsfm.matching import MatchingOptions, MatchReport

    path = tmp_path / "features.db"
    with pycolmap.Database.open(path):
        pass
    turn = pycolmap.Rigid3d(pycolmap.Rotation3d(np.array([0.0, 0.0, np.pi / 2])), np.zeros(3))
    frames = {i: KeyframeMeta(i, i, i, str(i), turn if i == 3 else pycolmap.Rigid3d(), i, 0) for i in (1, 2, 3)}
    options = MatchingOptions(backend="hybrid", image_dir=tmp_path)
    calls = MagicMock()
    calls.chunks.return_value = []
    calls.flex.return_value = MatchReport()
    with (
        patch.object(resident, "read_frames_meta") as meta,
        patch.object(resident, "select_revisit_anchors", return_value=([(1, 3)], [(2, 3)])),
        patch.object(resident, "GpuFeatureCache", type("NoCache", (), {"__init__": lambda self, *args: None})),
        patch.object(resident, "batched_runtime"),
        patch.object(resident, "match_chunks", calls.chunks),
        patch("colsfm.flexglue_trt.match_pairs_flexglue", calls.flex),
    ):
        meta.return_value.keyframe_by_id.return_value = frames
        resident.match_resident(path, [(1, 2), (1, 3), (2, 3)], options, None, ResidentFeatureCache())
    assert [(name, args[1] if name == "flex" else args[0]) for name, args, _ in calls.method_calls] == [
        ("chunks", [(1, 2)]),
        ("chunks", [(2, 3)]),
        ("flex", [(1, 3)]),
    ]
