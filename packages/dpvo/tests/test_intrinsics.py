"""MoGe-2 intrinsics for frames the TensorRT engine cannot run: it holds aspects 1:2 to 2:1, and KITTI is 3.3:1."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch", reason="DPVO requires PyTorch")
moge_v2 = pytest.importorskip("monopriors.models.moge_v2", reason="intrinsics without a calibration file need monopriors")

from torch import Tensor  # noqa: E402

from dpvo.api.inference import estimate_intrinsics  # noqa: E402


class _TorchPredictor:
    """Stands in for the torch model: normalized intrinsics fx 0.5, fy 1.5, a centred principal point."""

    def __init__(self, encoder: str, heads: str) -> None:
        assert (encoder, heads) == ("vitl", "geometry")

    def predict_geometry(self, rgb_bhw3: Tensor) -> SimpleNamespace:
        K_33 = torch.tensor([[0.5, 0.0, 0.5], [0.0, 1.5, 0.5], [0.0, 0.0, 1.0]])
        return SimpleNamespace(intrinsics_b33=K_33.expand(rgb_bhw3.shape[0], 3, 3))


def test_a_frame_wider_than_the_engine_runs_on_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(moge_v2, "MoGeV2TorchPredictor", _TorchPredictor)
    engine = moge_v2.MoGeV2TrtPredictor(encoder="vitl", heads="geometry")  # builds nothing until the first image it serves
    intrinsics = estimate_intrinsics(torch.zeros((2, 3, 368, 1232), dtype=torch.uint8), engine)
    assert intrinsics.tolist() == [616.0, 552.0, 616.0, 184.0]
