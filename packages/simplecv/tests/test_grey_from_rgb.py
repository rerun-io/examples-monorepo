import torch


def test_rgb_frames_become_bt709_luma_and_grey_pixels_stay_unchanged() -> None:
    from simplecv.ops.gpu_image import grey_from_rgb

    rgb = torch.tensor([[[[0, 128, 255, 255]], [[0, 128, 255, 0]], [[0, 128, 255, 0]]]], dtype=torch.uint8)  # 1 x 3 x 1 x 4
    # Pure red: 0.2126 * 255 = 54.2.
    assert grey_from_rgb(rgb).tolist() == [[[0, 128, 255, 54]]]
