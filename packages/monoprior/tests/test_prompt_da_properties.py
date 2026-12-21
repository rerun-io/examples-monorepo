"""PromptDA network size: patch-aligned, never upscaled, and the exact sizes the ARKit wide capture maps to."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from monopriors.models.depth_completion.prompt_da import network_image_hw


@settings(max_examples=60, deadline=None)
@given(capture_h=st.integers(100, 4000), capture_w=st.integers(100, 4000), max_image_size=st.integers(100, 2000))
def test_network_size_is_patch_aligned_and_never_upscales(capture_h: int, capture_w: int, max_image_size: int) -> None:
    """Both sides are multiples of 14, within the capture and within the limit.

    catches: a network side that is not a multiple of the 14 px ViT patch, or one larger than the capture or the limit."""
    network_h, network_w = network_image_hw((capture_h, capture_w), max_image_size)

    assert network_h % 14 == 0 and network_w % 14 == 0
    assert network_h <= capture_h and network_w <= capture_w
    assert max(network_h, network_w) <= max_image_size


@pytest.mark.parametrize(("max_image_size", "expected"), [(1008, (756, 1008)), (672, (504, 672)), (784, (588, 784))])
def test_arkit_wide_network_sizes(max_image_size: int, expected: tuple[int, int]) -> None:
    """The ARKit wide 1440x1920 capture maps to the network sizes the speed/accuracy lanes measured (672 gave 490x672).

    catches: float scaling flooring a side one patch short (``--max-image-size 672`` building 490x672, not 504x672)."""
    assert network_image_hw((1440, 1920), max_image_size) == expected
