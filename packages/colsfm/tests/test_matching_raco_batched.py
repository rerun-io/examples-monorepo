from pathlib import Path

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

    import pycolmap

    from colsfm.matching import MatchingOptions, verifier_inputs
    from colsfm.matching_raco_batched import batched_runtime, load_features, match_chunks

    path = Path(os.environ.get("COLSFM_RACO_DATABASE", ""))
    if not path.is_file() or not torch.cuda.is_available():
        pytest.skip("Requires CUDA and COLSFM_RACO_DATABASE with extracted features")
    with pycolmap.Database.open(path) as database:
        cameras, _ = verifier_inputs(database)
        ids = sorted(cameras)[:4]
    features = load_features(path, ids, cameras, False)
    pairs = [(ids[0], ids[1]), (ids[2], ids[3])]
    options = MatchingOptions(backend="raco_batched")
    with batched_runtime() as runtime:
        batch = next(match_chunks(pairs, features, options, {}, runtime))
        for pair, result in zip(pairs, batch, strict=True):
            single = next(match_chunks([pair], features, options, {}, runtime))[0]
            expected = set(map(tuple, single.matches))
            assert expected
            assert len(expected.symmetric_difference(map(tuple, result.matches))) <= max(2, len(expected) * 0.01)


def test_dense_assignment_separates_pairs_and_removes_nonmutual_matches() -> None:
    from colsfm.raco_export import dense_assignment

    probabilities = torch.tensor([[[0.8, 0.6], [0.2, 0.1]], [[0.1, 0.4], [0.7, 0.2]]])
    indices, scores = dense_assignment(probabilities.log(), 0.1)
    assert indices.tolist() == [[0, 0], [1, 0]]
    torch.testing.assert_close(scores, torch.tensor([[0.8, 0.0], [0.7, 0.4]]))


def test_top_k_restores_both_database_indices_and_excludes_padding() -> None:
    import numpy as np

    from colsfm.matching_raco_batched import ranked_indices, restore_matches

    left = ranked_indices(np.array([0.1, 0.6, 0.9, 0.7], np.float32), 3)
    right = ranked_indices(np.array([0.3, 0.8], np.float32), 3)
    matches = restore_matches(np.array([1, 0, 2], np.int32), left, right)
    np.testing.assert_array_equal(matches, [[3, 1], [2, 0]])


@pytest.mark.parametrize("k", [0, 2049])
def test_hybrid_rejects_out_of_range_top_k(k: int) -> None:
    from colsfm.matching import GuidedOptions

    with pytest.raises(ValueError, match="high_roll_top_k"):
        GuidedOptions(high_roll_top_k=k)


def test_anchor_options() -> None:
    from colsfm.matching import GuidedOptions

    assert GuidedOptions().high_roll_backend == "flexglue_anchors"
    with pytest.raises(ValueError, match="rig_stride"):
        GuidedOptions(high_roll_flexglue_rig_stride=0)
    with pytest.raises(ValueError, match="min_per_camera_pair"):
        GuidedOptions(high_roll_flexglue_min_per_camera_pair=-1)


def test_hybrid_anchor_dispatch(tmp_path: Path) -> None:
    from unittest.mock import MagicMock, patch

    import numpy as np
    import pycolmap

    from colsfm import matching_raco_batched as resident
    from colsfm.frames_meta import KeyframeMeta
    from colsfm.matching import GuidedOptions, MatchingOptions, MatchReport

    path = tmp_path / "features.db"
    with pycolmap.Database.open(path):
        pass
    turn = pycolmap.Rigid3d(pycolmap.Rotation3d(np.array([0.0, 0.0, np.pi / 2])), np.zeros(3))
    frames = {i: KeyframeMeta(i, i, i, str(i), turn if i == 3 else pycolmap.Rigid3d(), i, 0) for i in (1, 2, 3)}
    options = MatchingOptions(backend="hybrid", image_dir=tmp_path, guided=GuidedOptions(high_roll_flexglue_min_per_camera_pair=0))
    calls = MagicMock()
    calls.chunks.return_value = []
    calls.flex.return_value = MatchReport()
    with (
        patch.object(resident, "read_frames_meta") as meta,
        patch.object(resident, "load_features", return_value=MagicMock(spec=resident.ResidentFeatures)),
        patch.object(resident, "batched_runtime"),
        patch.object(resident, "match_chunks", calls.chunks),
        patch("colsfm.flexglue_trt.match_pairs_flexglue", calls.flex),
    ):
        meta.return_value.keyframe_by_id.return_value = frames
        resident.match_resident(path, [(1, 2), (1, 3), (2, 3)], options, None)
    assert [(name, args[1] if name == "flex" else args[0]) for name, args, _ in calls.method_calls] == [
        ("chunks", [(1, 2)]), ("chunks", [(2, 3)]), ("flex", [(1, 3)])
    ]
