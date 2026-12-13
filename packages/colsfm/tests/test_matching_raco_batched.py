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
