"""Long videos through the VAE clip by clip, with a tiny VAE: the same numbers as in one piece."""

import pytest
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3

from minimax_h3.vae import VideoVae

PIXELS: torch.Tensor = torch.randint(0, 256, (39, 3, 64, 96), dtype=torch.uint8, generator=torch.Generator().manual_seed(0))


@pytest.fixture(scope="module")
def vae() -> VideoVae:
    torch.manual_seed(0)
    model: AutoencoderKLMiniMaxH3 = AutoencoderKLMiniMaxH3(
        block_out_channels=(8, 8, 8, 8, 8, 8), layers_per_block=1, norm_num_groups=4, decoder_num_layers=1, decoder_num_attention_heads=2, decoder_attention_head_dim=32
    )  # fmt: skip
    return VideoVae(model.eval().requires_grad_(False), device=torch.device("cpu"))


def whole(vae: VideoVae, pixels: torch.Tensor) -> torch.Tensor:
    """diffusers' own encode, in one piece."""
    mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    normal: torch.Tensor = (pixels.float() / 255 - mean[:, None, None]) / std[:, None, None]
    return vae.model.encode(normal.transpose(0, 1)[None], return_dict=False)[0].mode()[0]


def test_a_vae_that_does_not_fit_goes_back_to_ram(vae: VideoVae, monkeypatch: pytest.MonkeyPatch) -> None:
    moves: list[str] = []

    def full(_device: torch.device) -> None:
        moves.append("to")
        raise torch.OutOfMemoryError

    monkeypatch.setattr(vae.model, "to", full)
    monkeypatch.setattr(vae.model, "cpu", lambda: moves.append("cpu"))
    with pytest.raises(torch.OutOfMemoryError), vae.on_gpu():
        pass
    assert moves == ["to", "cpu"]


def test_encoding_by_clips_equals_diffusers_encode(vae: VideoVae) -> None:
    latents: torch.Tensor = vae.encode(PIXELS)
    assert latents.shape == (24, 12, 4, 6)
    assert torch.allclose(latents, whole(vae, PIXELS), atol=1e-5)


def test_frames_from_a_clip_border_have_the_same_latents(vae: VideoVae) -> None:
    assert torch.allclose(vae.encode(PIXELS[17:]), vae.encode(PIXELS)[:, 5:], atol=1e-5)
    # 17 whole frames are one clip: the five latents of a history, with none dropped
    assert torch.allclose(vae.encode(PIXELS[:17], drop_tail=False), vae.encode(PIXELS)[:, :5], atol=1e-5)


def test_a_picture_is_one_latent(vae: VideoVae) -> None:
    assert vae.encode(PIXELS[:1]).shape == (24, 1, 4, 6)


def test_decoding_by_clips_equals_diffusers_decode(vae: VideoVae) -> None:
    latents: torch.Tensor = vae.encode(PIXELS)
    mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    expected: torch.Tensor = vae.model.decode(latents[None], return_dict=False)[0][0].transpose(0, 1)
    clips: list[torch.Tensor] = list(vae.decode(latents))
    assert [len(clip) for clip in clips] == [17, 17, 5]
    assert torch.allclose(torch.cat(clips), (expected * std[:, None, None] + mean[:, None, None]).clamp(0, 1), atol=1e-5)


def test_the_new_part_of_a_window_takes_the_same_round_trip_as_the_whole(vae: VideoVae) -> None:
    """Only the latents after the overlap are new. Their round trip needs one clip before them, for the cross-fade."""
    latents: torch.Tensor = torch.randn(24, 17, 4, 6, generator=torch.Generator().manual_seed(1))
    decoded: torch.Tensor = torch.cat(list(vae.decode(latents)))
    everything: torch.Tensor = vae.encode(decoded)
    for first, frame in ((0, 0), (7, 17), (12, 34)):
        frames, again = vae.round_trip(latents, first)
        assert torch.allclose(frames, decoded[frame:], atol=1e-5)
        assert torch.allclose(again, everything[:, first:], atol=1e-5)
