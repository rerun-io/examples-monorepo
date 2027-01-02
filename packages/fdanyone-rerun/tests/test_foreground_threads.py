"""BiRefNet's pre/post-processing on the clip's (GPU) frames gives the masks of the released PIL loop within the
resizes' one-level rounding (CPU, a stand-in model): torch's antialiased bilinear resize is PIL's filter, rounded differently."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image

from fdanyone import foreground


class _Model(torch.nn.Module):
    """A deterministic per-pixel 'segmentation': the BiRefNet output contract (a list whose last item is logits)."""

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        return [images[:, :1].float() * 3.0 - images[:, 1:2].float()]

    def half(self) -> "_Model":
        return self


def _released(frames: tuple[np.ndarray, ...], batch_size: int) -> np.ndarray:
    transform = transforms.Compose(
        [transforms.Resize((64, 48)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    )
    output: list[np.ndarray] = []
    for start in range(0, len(frames), batch_size):
        images = [Image.fromarray(frame, mode="RGB") for frame in frames[start : start + batch_size]]
        inputs = torch.stack([transform(image) for image in images]).to(dtype=torch.float16)
        predictions = _Model()(inputs)[-1].sigmoid().cpu()
        for image, prediction in zip(images, predictions, strict=True):
            output.append(np.asarray(to_pil_image(prediction).resize(image.size).convert("L"), dtype=np.uint8).copy())
    return np.stack(output)


def test_device_masks_match_the_released_pil_loop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import transformers

    monkeypatch.setattr(transformers.AutoModelForImageSegmentation, "from_pretrained", lambda *_a, **_k: _Model())
    monkeypatch.setattr(foreground, "FOREGROUND", type("F", (), {"image_size": (64, 48), "batch_size": 4})())
    generator = np.random.default_rng(0)
    # Smooth frames, as video is: pure noise would let the stand-in model (a linear map of the pixels) turn the two
    # resizers' +-1 rounding into several levels.
    coarse = torch.from_numpy(generator.integers(0, 256, (11, 3, 15, 9), dtype=np.uint8)).float()
    smooth = torch.nn.functional.interpolate(coarse, size=(150, 90), mode="bilinear", align_corners=False).round().to(torch.uint8)
    frames = tuple(np.ascontiguousarray(frame.permute(1, 2, 0).numpy()) for frame in smooth)
    pixels = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
    masks = foreground.predict_foreground_masks(pixels, tmp_path, batch_size=4)
    assert masks.shape == (11, 150, 90) and masks.dtype == torch.uint8 and masks.device == pixels.device
    difference = np.abs(masks.numpy().astype(np.int16) - _released(frames, 4).astype(np.int16))
    # The resizes agree within one level (two passes, rounded between, as Pillow); the stand-in's gain (3 / 0.229 + 1 / 0.224
    # per unit, ~4.4 output levels per input level at the sigmoid's steepest) turns that into a few output levels.
    assert difference.max() <= 6 and difference.mean() < 0.3, (difference.max(), difference.mean())


def test_open_foreground_model_reuses_one_load_across_clips(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import transformers

    loads: list[Path] = []

    def fake_load(path: str, **_kwargs: object) -> _Model:
        loads.append(Path(path))
        return _Model()

    monkeypatch.setattr(transformers.AutoModelForImageSegmentation, "from_pretrained", fake_load)
    monkeypatch.setattr(foreground, "FOREGROUND", type("F", (), {"image_size": (64, 48), "batch_size": 4})())
    generator = np.random.default_rng(1)
    first = torch.from_numpy(generator.integers(0, 256, (6, 3, 64, 48), dtype=np.uint8))
    second = torch.from_numpy(generator.integers(0, 256, (5, 3, 64, 48), dtype=np.uint8))

    with foreground.open_foreground_model(tmp_path, first.device) as loaded:
        m1 = foreground.predict_foreground_masks(first, tmp_path, model=loaded)
        m2 = foreground.predict_foreground_masks(second, tmp_path, model=loaded)

    # Exiting the context must release the underlying model reference even while the caller holds ``loaded``.
    with pytest.raises(RuntimeError, match="closed"):
        _ = loaded.model
    assert len(loads) == 1
    assert torch.equal(m1, foreground.predict_foreground_masks(first, tmp_path))
    assert torch.equal(m2, foreground.predict_foreground_masks(second, tmp_path))
