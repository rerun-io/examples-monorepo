"""``grey_from_rgb`` on the GPU at the size the NVDEC producers convert."""

import pytest
import torch
from jaxtyping import UInt8
from torch import Tensor

pytestmark = pytest.mark.integration


def test_rgb_to_grey_of_a_producer_slice_stays_small_on_the_gpu_and_within_a_level_of_the_exact_conversion() -> None:
    # Six camera threads each convert a 64-frame 1080p slice at once: a float copy of the whole slice (1.5 GiB each) filled the card.
    from simplecv.ops.gpu_image import BT709, grey_from_rgb

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    rgb: UInt8[Tensor, "n 3 h w"] = torch.randint(0, 256, (64, 3, 1080, 1920), dtype=torch.uint8, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before: int = torch.cuda.memory_allocated()
    grey: UInt8[Tensor, "n h w"] = grey_from_rgb(rgb)
    extra_gib: float = (torch.cuda.max_memory_allocated() - before) / 2**30
    assert extra_gib < 0.5, f"grey_from_rgb of 64 1080p frames allocated {extra_gib:.2f} GiB"
    whole: Tensor = torch.einsum("nchw,c->nhw", rgb.float(), torch.tensor(BT709, device="cuda")).round().clamp(0.0, 255.0).to(torch.uint8)
    # Within one level of the exact einsum, at the rate measured on random 1080p frames (391 of 133 M pixels).
    difference: Tensor = (grey.int() - whole.int()).abs()
    assert int(difference.max()) <= 1 and int((difference > 0).sum()) <= 1e-5 * difference.numel()
