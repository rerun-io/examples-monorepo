import pytest

pytest.importorskip("torch", reason="ZipStereo requires PyTorch")
import torch

from k1_stereo.zip_stereo import ZipStereo


@torch.no_grad()
def test_zip_stereo_fusion() -> None:
    torch.manual_seed(0)
    model = ZipStereo().eval()
    left = torch.rand(2, 3, 64, 128) * 255
    right = torch.rand_like(left) * 255
    expected = model(left, right)
    assert expected.shape == (2, 1, 64, 128)
    assert not torch.equal(expected, model(left, left))
    actual = model.fuse_for_inference()(left, right)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
